"""Official-contract practice driver, oracle checker, and results/practice.json writer."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission  # noqa: E402

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


@dataclass
class _BaseState:
    request_id: str
    prompt: list[int]
    budget: int
    cursor: int = 0
    past: Any = None
    next_input: int | None = None
    emitted: int = 0


class ReferenceBaselineEngine:
    """Target-only reference engine specified in problem-statement.md / evaluation.md."""

    def __init__(self, context: Any) -> None:
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)
        self.waiting: list[_BaseState] = []
        self.active: list[_BaseState] = []

    def _forward(self, state: _BaseState, token_ids: list[int]) -> int:
        x = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            res = self.model(
                input_ids=x,
                past_key_values=state.past,
                use_cache=True,
                return_dict=True,
            )
        state.past = res.past_key_values
        return int(torch.argmax(res.logits[0, -1, :]).item())

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.pop(0))

    def step(self, arrivals: list[dict[str, Any]], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            self.waiting.append(
                _BaseState(
                    request_id=str(req["request_id"]),
                    prompt=[int(x) for x in req["prompt_ids"]],
                    budget=int(req["output_tokens"]),
                )
            )
        self._admit()

        survivors: list[_BaseState] = []
        for state in self.active:
            if state.next_input is None:
                survivors.append(state)
                continue
            tok = self._forward(state, [state.next_input])
            emit(state.request_id, tok)
            state.emitted += 1
            if state.emitted < state.budget:
                state.next_input = tok
                survivors.append(state)
        self.active = survivors
        self._admit()

        prefill = next((s for s in self.active if s.cursor < len(s.prompt)), None)
        if prefill is not None:
            end = min(prefill.cursor + 128, len(prefill.prompt))
            tok = self._forward(prefill, prefill.prompt[prefill.cursor : end])
            prefill.cursor = end
            if prefill.cursor == len(prefill.prompt):
                emit(prefill.request_id, tok)
                prefill.emitted = 1
                if prefill.emitted < prefill.budget:
                    prefill.next_input = tok
                else:
                    self.active = [s for s in self.active if s is not prefill]
        self._admit()


def nearest_rank_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = math.ceil(0.95 * len(s)) - 1
    idx = max(0, min(len(s) - 1, idx))
    return float(s[idx])


def compute_oracle(model: Any, device: str, requests: list[dict[str, Any]]) -> dict[str, list[int]]:
    oracle: dict[str, list[int]] = {}
    dev = torch.device(device)
    with torch.inference_mode():
        for req in requests:
            prompt = req["prompt_ids"]
            budget = int(req["output_tokens"])
            past = None
            out: list[int] = []
            for start in range(0, len(prompt), 128):
                chunk = prompt[start : start + 128]
                x = torch.tensor([chunk], dtype=torch.long, device=dev)
                res = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
                past = res.past_key_values
            tok = int(torch.argmax(res.logits[0, -1, :]).item())
            out.append(tok)
            for _ in range(1, budget):
                x = torch.tensor([[tok]], dtype=torch.long, device=dev)
                res = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
                past = res.past_key_values
                tok = int(torch.argmax(res.logits[0, -1, :]).item())
                out.append(tok)
            oracle[req["request_id"]] = out
    return oracle


def _build_engine(context: Any, variant: str) -> Any:
    if variant == "baseline":
        return ReferenceBaselineEngine(context)
    return submission.make_engine(context, variant)  # type: ignore[arg-type]


def warmup_engine(context: Any, variant: str) -> None:
    engine = _build_engine(context, variant)
    reqs = [
        {"request_id": "warmup-0", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "warmup-1", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    done = {"warmup-0": 0, "warmup-1": 0}

    def emit(rid: str, tok: int) -> None:
        done[rid] += 1

    engine.step(reqs, emit)
    while done["warmup-0"] < 3 or done["warmup-1"] < 3:
        engine.step([], emit)
    if torch.cuda.is_available() and context.device == "cuda":
        torch.cuda.synchronize()


def run_single_trial(
    context: Any,
    variant: str,
    workload_name: str,
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    is_cuda = torch.cuda.is_available() and context.device == "cuda"
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    engine = _build_engine(context, variant)

    # Separate initial / steady requests from delayed pressure requests
    if workload_name == "pressure":
        steady_reqs = [dict(r) for r in requests if r.get("steady")]
        delayed_reqs = [dict(r) for r in requests if not r.get("steady")]
    else:
        steady_reqs = [dict(r) for r in requests]
        delayed_reqs = []

    steady_reqs.sort(key=lambda r: (float(r["arrival_ms"]), requests.index(next(x for x in requests if x["request_id"] == r["request_id"]))))
    delayed_order = {r["request_id"]: idx for idx, r in enumerate(requests)}

    budgets = {r["request_id"]: int(r["output_tokens"]) for r in requests}
    token_ids: dict[str, list[int]] = {r["request_id"]: [] for r in requests}
    commit_ms: dict[str, list[float]] = {r["request_id"]: [] for r in requests}
    scheduled_arrival_ms: dict[str, float] = {}

    not_released: list[dict[str, Any]] = list(steady_reqs)
    trigger_fired = False
    active_released_ids: set[str] = set()

    t0 = time.perf_counter()

    def now_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    while len(scheduled_arrival_ms) < len(requests) or any(
        len(token_ids[rid]) < budgets[rid] for rid in budgets
    ):
        cur_ms = now_ms()

        # If no released request still has remaining tokens, sleep until next scheduled release
        released_unfinished = any(len(token_ids[rid]) < budgets[rid] for rid in active_released_ids)
        if not released_unfinished and not_released:
            next_t = float(not_released[0]["arrival_ms"])
            if next_t > cur_ms:
                time.sleep((next_t - cur_ms) / 1000.0)
                cur_ms = now_ms()

        arrivals: list[dict[str, Any]] = []
        while not_released and float(not_released[0]["arrival_ms"]) <= cur_ms:
            r = not_released.pop(0)
            rid = r["request_id"]
            scheduled_arrival_ms[rid] = float(r["arrival_ms"])
            active_released_ids.add(rid)
            arrivals.append(
                {
                    "request_id": rid,
                    "arrival_ms": float(r["arrival_ms"]),
                    "prompt_ids": list(r["prompt_ids"]),
                    "output_tokens": int(r["output_tokens"]),
                }
            )

        step_counts: dict[str, int] = {}

        def emit(rid: str, tok: int) -> None:
            nonlocal trigger_fired
            ts = now_ms()
            step_counts[rid] = step_counts.get(rid, 0) + 1
            if step_counts[rid] > 8:
                raise RuntimeError(f"Callback violation: >8 commits for {rid} in one step")
            token_ids[rid].append(int(tok))
            commit_ms[rid].append(ts)
            if (
                workload_name == "pressure"
                and not trigger_fired
                and any(r["request_id"] == rid for r in steady_reqs)
                and len(token_ids[rid]) == 4
            ):
                trigger_fired = True
                for dr in delayed_reqs:
                    dr_copy = dict(dr)
                    dr_copy["arrival_ms"] = ts + float(dr["arrival_ms"])
                    not_released.append(dr_copy)
                not_released.sort(key=lambda x: (float(x["arrival_ms"]), delayed_order[x["request_id"]]))

        engine.step(arrivals, emit)
        if now_ms() > 90_000.0:
            raise TimeoutError("Replay exceeded 90s deadline")

    if is_cuda:
        torch.cuda.synchronize()
        peak_mib = float(torch.cuda.max_memory_allocated() / (2**20))
    else:
        peak_mib = 0.0

    trial: dict[str, Any] = {"peak_allocated_mib": round(peak_mib, 3)}
    for r in requests:
        rid = r["request_id"]
        trial[rid] = {
            "token_ids": token_ids[rid],
            "scheduled_arrival_ms": round(scheduled_arrival_ms[rid], 4),
            "commit_ms": [round(t, 4) for t in commit_ms[rid]],
        }
    return trial


def summarize_trial(
    workload_name: str,
    requests: list[dict[str, Any]],
    trial: dict[str, Any],
    oracle: dict[str, list[int]],
) -> dict[str, float]:
    exact = sum(1 for r in requests if trial[r["request_id"]]["token_ids"] == oracle[r["request_id"]])
    exact_frac = exact / len(requests)

    ttfts: list[float] = []
    earliest_arr = min(trial[r["request_id"]]["scheduled_arrival_ms"] for r in requests)
    latest_commit = max(trial[r["request_id"]]["commit_ms"][-1] for r in requests)
    for r in requests:
        rec = trial[r["request_id"]]
        ttfts.append(rec["commit_ms"][0] - rec["scheduled_arrival_ms"])

    metrics: dict[str, float] = {
        "exact_frac": exact_frac,
        "makespan_ms": latest_commit - earliest_arr,
        "p95_ttft_ms": nearest_rank_p95(ttfts),
        "peak_mib": float(trial["peak_allocated_mib"]),
    }

    if workload_name == "pressure":
        steady_max_gaps: list[float] = []
        for r in requests:
            if r.get("steady"):
                commits = trial[r["request_id"]]["commit_ms"]
                gaps = [commits[i] - commits[i - 1] for i in range(1, len(commits))]
                steady_max_gaps.append(max(gaps) if gaps else 0.0)
        metrics["p95_worst_gap_ms"] = nearest_rank_p95(steady_max_gaps)

    return metrics


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    return s[len(s) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--mock", action="store_true", help="Run locally on CPU with TinyCausalLM")
    args = parser.parse_args()

    if args.mock:
        from tests.test_engine import TinyCausalLM  # type: ignore

        model = TinyCausalLM(vocab_size=256, hidden_size=64, num_layers=2, num_heads=4, num_kv_heads=2, seed=42)
        model.eval()
        device = "cpu"
        eos_id = 0
        gpu_name = "CPU-Mock"
        tf_ver = "mock"
        inputs = {
            "burst": [
                {
                    "request_id": f"b{i}",
                    "arrival_ms": float((i // 3) * 10),
                    "prompt_ids": [1, 2, 3, 4] * 8 + [10 + i] * 8,
                    "output_tokens": 12,
                    "steady": False,
                }
                for i in range(6)
            ],
            "pressure": [
                {
                    "request_id": f"s{i}",
                    "arrival_ms": 0.0,
                    "prompt_ids": [5, 6, 7, 8] * 8,
                    "output_tokens": 16,
                    "steady": True,
                }
                for i in range(4)
            ]
            + [
                {
                    "request_id": f"p{i}",
                    "arrival_ms": float(i * 10),
                    "prompt_ids": [1, 2, 3, 4] * 16 + [50 + i] * 8,
                    "output_tokens": 8,
                    "steady": False,
                }
                for i in range(4)
            ],
        }
    else:
        import transformers
        from transformers import AutoTokenizer, Qwen2ForCausalLM

        assert torch.cuda.is_available(), "CUDA GPU required for non-mock run"
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        tf_ver = transformers.__version__

        if not args.inputs.is_file():
            from benchmark.prepare_inputs import prepare

            tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
            manifest = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
            args.inputs.write_text(json.dumps(prepare(manifest, tok), indent=2) + "\n", encoding="utf-8")

        inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
        model = Qwen2ForCausalLM.from_pretrained(
            TARGET,
            revision=TARGET_REVISION,
            torch_dtype=torch.float16,
            device_map=None,
        ).to(device)
        model.eval()
        eos_id = int(model.config.eos_token_id)

    context = SimpleNamespace(target=model, device=device, eos_id=eos_id, max_active=8)

    output_doc: dict[str, Any] = {
        "environment": {
            "gpu": gpu_name,
            "torch": torch.__version__,
            "transformers": tf_ver,
            "target_revision": TARGET_REVISION,
        },
        "workloads": {},
    }

    summary_table: dict[str, dict[str, dict[str, float]]] = {}

    for wname in ("burst", "pressure"):
        reqs = inputs[wname]
        oracle = compute_oracle(model, device, reqs)
        output_doc["workloads"][wname] = {}
        summary_table[wname] = {}

        for variant in ("baseline", "optimized", "ablation"):
            warmup_engine(context, variant)
            trials = []
            summaries = []
            for _ in range(args.trials):
                trial = run_single_trial(context, variant, wname, reqs)
                trials.append(trial)
                summaries.append(summarize_trial(wname, reqs, trial, oracle))
            output_doc["workloads"][wname][variant] = {"trials": trials}
            summary_table[wname][variant] = {
                "exact_min": min(s["exact_frac"] for s in summaries),
                "makespan_med": _median([s["makespan_ms"] for s in summaries]),
                "p95_ttft_med": _median([s["p95_ttft_ms"] for s in summaries]),
                "p95_gap_med": _median([s.get("p95_worst_gap_ms", 0.0) for s in summaries]),
                "peak_mib_max": max(s["peak_mib"] for s in summaries),
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output_doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")

    # Print summary & official normalized score estimate on public workloads
    for wname in ("burst", "pressure"):
        print(f"\n=== {wname.upper()} ===")
        for variant, st in summary_table[wname].items():
            extra = f" | p95_gap={st['p95_gap_med']:.2f}ms" if wname == "pressure" else ""
            print(
                f"  {variant:10s} | exact={st['exact_min']:.3f} | "
                f"p95_ttft={st['p95_ttft_med']:.2f}ms{extra} | "
                f"makespan={st['makespan_med']:.2f}ms | peak={st['peak_mib_max']:.1f} MiB"
            )

    b_burst = summary_table["burst"]["baseline"]["p95_ttft_med"]
    o_burst = summary_table["burst"]["optimized"]["p95_ttft_med"]
    b_press = summary_table["pressure"]["baseline"]["p95_gap_med"]
    o_press = summary_table["pressure"]["optimized"]["p95_gap_med"]
    burst_pts = 20.0 * min(1.0, b_burst / (2.0 * max(0.001, o_burst)))
    press_pts = 20.0 * min(1.0, b_press / (2.0 * max(0.001, o_press)))
    print(f"\nEstimated Public Score (Latency): Burst={burst_pts:.2f}/20, Pressure={press_pts:.2f}/20")


if __name__ == "__main__":
    main()
