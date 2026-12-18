"""Temporary diagnostic script to inspect s0 divergence between baseline and ablation.

Captures:
1. Logits at the final prompt/prefill position and next-token position (plus first divergent position).
2. Top-5 token IDs and logit values for baseline vs ablation.
3. KV-cache position, sequence length, and attention mask details for s0 at those steps.
4. Verification of identical input token histories immediately before the divergent token.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission  # noqa: E402
from benchmark.run_practice import ReferenceBaselineEngine, TARGET, TARGET_REVISION  # noqa: E402


def _topk_summary(logits_1d: torch.Tensor, k: int = 5) -> list[dict[str, Any]]:
    vals, idxs = torch.topk(logits_1d.float(), k=min(k, logits_1d.numel()))
    return [{"token_id": int(i), "logit": float(v)} for v, i in zip(vals.tolist(), idxs.tolist())]


def _run_instrumented(
    model: Any,
    device: str,
    eos_id: int,
    requests: list[dict[str, Any]],
    variant: str,
    target_rid: str = "s0",
) -> dict[str, Any]:
    ctx = SimpleNamespace(target=model, device=device, eos_id=eos_id, max_active=8)
    engine = ReferenceBaselineEngine(ctx) if variant == "baseline" else submission.make_engine(ctx, "ablation")

    steady_reqs = [dict(r) for r in requests if r.get("steady")]
    delayed_reqs = [dict(r) for r in requests if not r.get("steady")]
    steady_reqs.sort(key=lambda r: float(r["arrival_ms"]))
    delayed_order = {r["request_id"]: idx for idx, r in enumerate(requests)}

    budgets = {r["request_id"]: int(r["output_tokens"]) for r in requests}
    token_ids: dict[str, list[int]] = {r["request_id"]: [] for r in requests}
    not_released = list(steady_reqs)
    trigger_fired = False
    active_released_ids: set[str] = set()

    # Diagnostic records per emitted token index of target_rid
    step_logs: list[dict[str, Any]] = []
    forward_captures: list[dict[str, Any]] = []

    orig_forward = model.forward

    def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        past_kv = kwargs.get("past_key_values")
        past_len_before = past_kv.get_seq_length() if past_kv is not None and hasattr(past_kv, "get_seq_length") else 0
        out = orig_forward(*args, **kwargs)
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        position_ids = kwargs.get("position_ids")
        attention_mask = kwargs.get("attention_mask")
        logits_to_keep = kwargs.get("logits_to_keep", 0)

        past_len_after = past_kv.get_seq_length() if past_kv is not None and hasattr(past_kv, "get_seq_length") else 0
        mask_tensor = attention_mask.get("full_attention") if isinstance(attention_mask, dict) else attention_mask

        mask_info: dict[str, Any] = {"type": type(mask_tensor).__name__ if mask_tensor is not None else "None"}
        if isinstance(mask_tensor, torch.Tensor):
            mask_info["shape"] = list(mask_tensor.shape)
            mask_info["dtype"] = str(mask_tensor.dtype)
            # Capture per-query attended key counts (first 12 queries max)
            if mask_tensor.ndim == 4 and mask_tensor.dtype == torch.bool:
                counts = mask_tensor[0, 0].sum(dim=-1).tolist()
                mask_info["attended_counts"] = counts[:12]

        forward_captures.append(
            {
                "input_ids": input_ids[0].tolist() if isinstance(input_ids, torch.Tensor) else None,
                "position_ids": position_ids[0].tolist() if isinstance(position_ids, torch.Tensor) else None,
                "past_seq_length_before": int(past_len_before),
                "past_seq_length_after": int(past_len_after),
                "logits_to_keep": logits_to_keep.tolist() if isinstance(logits_to_keep, torch.Tensor) else logits_to_keep,
                "mask_info": mask_info,
                "logits_last_dim": out.logits[0].detach().cpu(),
            }
        )
        return out

    model.forward = wrapped_forward
    t0 = time.perf_counter()

    def now_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    try:
        step_idx = 0
        while len(active_released_ids) < len(requests) or any(
            len(token_ids[rid]) < budgets[rid] for rid in budgets
        ):
            cur_ms = now_ms()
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
                active_released_ids.add(rid)
                arrivals.append(
                    {
                        "request_id": rid,
                        "arrival_ms": float(r["arrival_ms"]),
                        "prompt_ids": list(r["prompt_ids"]),
                        "output_tokens": int(r["output_tokens"]),
                    }
                )

            forward_captures.clear()

            def emit(rid: str, tok: int) -> None:
                nonlocal trigger_fired
                tok_idx = len(token_ids[rid])
                token_ids[rid].append(int(tok))

                if rid == target_rid:
                    # Find which forward capture produced this token
                    cap = forward_captures[-1] if forward_captures else {}
                    logits_mat = cap.get("logits_last_dim")
                    row_logits = None
                    if isinstance(logits_mat, torch.Tensor):
                        if variant == "baseline":
                            row_logits = logits_mat[-1]
                        else:
                            # In ablation, locate target_rid in active decode/prefill order
                            row_logits = logits_mat[0] if logits_mat.shape[0] == 1 else logits_mat
                            # Better: find exact row matching argmax == tok if multi-row
                            if logits_mat.ndim == 2 and logits_mat.shape[0] > 1:
                                argmaxes = torch.argmax(logits_mat, dim=-1).tolist()
                                for r_i, a in enumerate(argmaxes):
                                    if a == tok:
                                        row_logits = logits_mat[r_i]
                                        break
                    s0_state = None
                    if hasattr(engine, "active"):
                        s0_state = next((s for s in engine.active if s.request_id == target_rid), None)

                    step_logs.append(
                        {
                            "emit_index": tok_idx,
                            "step_idx": step_idx,
                            "emitted_token": int(tok),
                            "input_history_before": list(next(r for r in requests if r["request_id"] == target_rid)["prompt_ids"])
                            + list(token_ids[rid][:-1]),
                            "topk": _topk_summary(row_logits) if isinstance(row_logits, torch.Tensor) else [],
                            "forward_input_len": len(cap.get("input_ids") or []),
                            "forward_position_ids": cap.get("position_ids"),
                            "past_seq_length_before": cap.get("past_seq_length_before"),
                            "past_seq_length_after": cap.get("past_seq_length_after"),
                            "mask_info": cap.get("mask_info"),
                            "state_cursor": getattr(s0_state, "cursor", None),
                            "state_seq_pos": getattr(s0_state, "seq_pos", None),
                        }
                    )

                if (
                    not trigger_fired
                    and any(r["request_id"] == rid for r in steady_reqs)
                    and len(token_ids[rid]) == 4
                ):
                    trigger_fired = True
                    for dr in delayed_reqs:
                        dr_copy = dict(dr)
                        dr_copy["arrival_ms"] = now_ms() + float(dr["arrival_ms"])
                        not_released.append(dr_copy)
                    not_released.sort(key=lambda x: (float(x["arrival_ms"]), delayed_order[x["request_id"]]))

            engine.step(arrivals, emit)
            step_idx += 1
    finally:
        model.forward = orig_forward

    return {"tokens": token_ids[target_rid], "steps": step_logs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "ablation-diagnosis.json")
    parser.add_argument("--target-id", type=str, default="s0")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    if args.mock:
        from tests.test_engine import TinyCausalLM

        model = TinyCausalLM(vocab_size=256, hidden_size=64, num_layers=2, num_heads=4, num_kv_heads=2, seed=42)
        model.eval()
        device = "cpu"
        eos_id = 0
        pressure_reqs = [
            {"request_id": f"s{i}", "arrival_ms": 0.0, "prompt_ids": [5, 6, 7, 8] * 8, "output_tokens": 16, "steady": True}
            for i in range(4)
        ] + [
            {"request_id": f"p{i}", "arrival_ms": float(i * 10), "prompt_ids": [1, 2, 3, 4] * 16 + [50 + i] * 8, "output_tokens": 8, "steady": False}
            for i in range(4)
        ]
    else:
        from transformers import AutoTokenizer, Qwen2ForCausalLM

        assert torch.cuda.is_available(), "CUDA GPU required for non-mock run"
        device = "cuda"
        if not args.inputs.is_file():
            from benchmark.prepare_inputs import prepare

            tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
            manifest = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
            args.inputs.write_text(json.dumps(prepare(manifest, tok), indent=2) + "\n", encoding="utf-8")
        pressure_reqs = json.loads(args.inputs.read_text(encoding="utf-8"))["pressure"]
        model = Qwen2ForCausalLM.from_pretrained(
            TARGET, revision=TARGET_REVISION, torch_dtype=torch.float16, device_map=None
        ).to(device)
        model.eval()
        eos_id = int(model.config.eos_token_id)

    base_res = _run_instrumented(model, device, eos_id, pressure_reqs, "baseline", args.target_id)
    ablation_res = _run_instrumented(model, device, eos_id, pressure_reqs, "ablation", args.target_id)

    first_div = next(
        (i for i, (b, a) in enumerate(zip(base_res["tokens"], ablation_res["tokens"])) if b != a),
        None,
    )

    inspect_indices = sorted({0, 1} | ({first_div} if first_div is not None else set()))
    comparison: list[dict[str, Any]] = []
    for idx in inspect_indices:
        b_step = base_res["steps"][idx] if idx < len(base_res["steps"]) else None
        a_step = ablation_res["steps"][idx] if idx < len(ablation_res["steps"]) else None
        same_hist = (
            b_step is not None
            and a_step is not None
            and b_step["input_history_before"] == a_step["input_history_before"]
        )
        comparison.append(
            {
                "emit_index": idx,
                "identical_input_history_before": same_hist,
                "baseline": {k: v for k, v in (b_step or {}).items() if k != "input_history_before"},
                "ablation": {k: v for k, v in (a_step or {}).items() if k != "input_history_before"},
            }
        )

    report = {
        "target_request_id": args.target_id,
        "first_divergent_emit_index": first_div,
        "baseline_tokens": base_res["tokens"],
        "ablation_tokens": ablation_res["tokens"],
        "comparisons": comparison,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {args.out}")
    print(f"First divergence on {args.target_id}: {first_div}")
    for c in comparison:
        idx = c["emit_index"]
        b_top = c["baseline"].get("topk", [])[:3]
        a_top = c["ablation"].get("topk", [])[:3]
        print(f"  [emit {idx}] same_history={c['identical_input_history_before']}")
        print(f"    baseline tok={c['baseline'].get('emitted_token')} past_before={c['baseline'].get('past_seq_length_before')} top3={b_top}")
        print(f"    ablation tok={c['ablation'].get('emitted_token')} past_before={c['ablation'].get('past_seq_length_before')} mask={c['ablation'].get('mask_info')} top3={a_top}")


if __name__ == "__main__":
    main()
