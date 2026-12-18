"""Comprehensive correctness and contract test suite for submission.py."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission  # noqa: E402


class _SimpleDynamicCache:
    """Minimal Transformers-compatible DynamicCache for local CPU testing."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.key_cache):
            return 0
        return int(self.key_cache[layer_idx].shape[-2])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx < len(self.key_cache):
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        else:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class TinyCausalLM(nn.Module):
    """Miniature Qwen2-like causal LM with GQA, RoPE, SDPA, and logits_to_keep."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.num_kv_groups = num_heads // num_kv_heads

        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=self.head_dim,
            layer_types=["full_attention"] * num_layers,
            _attn_implementation="sdpa",
        )

        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.embed.weight.data.normal_(0, 0.2, generator=g)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.ModuleDict(
                {
                    "q": nn.Linear(hidden_size, num_heads * self.head_dim, bias=False),
                    "k": nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False),
                    "v": nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False),
                    "o": nn.Linear(num_heads * self.head_dim, hidden_size, bias=False),
                    "ff": nn.Linear(hidden_size, hidden_size, bias=False),
                }
            )
            for mod in layer.values():
                mod.weight.data.normal_(0, 0.15, generator=g)
            self.layers.append(layer)

        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight.data.normal_(0, 0.2, generator=g)

    def _apply_rope(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # x: [B, H, Q, D], position_ids: [B, Q]
        d = x.shape[-1]
        half = d // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half
        )
        angles = position_ids.float().unsqueeze(-1) * freqs  # [B, Q, half]
        cos = torch.cos(angles).unsqueeze(1).to(x.dtype)
        sin = torch.sin(angles).unsqueeze(1).to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        return_dict: bool = True,
        logits_to_keep: int | torch.Tensor = 0,
    ) -> SimpleNamespace:
        bsz, q_len = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = _SimpleDynamicCache()

        if position_ids is None:
            past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = (torch.arange(q_len, device=input_ids.device) + past_len).unsqueeze(0).expand(bsz, -1)

        mask_4d = None
        if isinstance(attention_mask, dict):
            attention_mask = attention_mask.get("full_attention")
        if attention_mask is not None and attention_mask.ndim == 4:
            mask_4d = attention_mask

        h = self.embed(input_ids)
        for layer_idx, layer in enumerate(self.layers):
            q = layer["q"](h).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = layer["k"](h).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = layer["v"](h).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = self._apply_rope(q, position_ids)
            k = self._apply_rope(k, position_ids)

            if past_key_values is not None:
                k, v = past_key_values.update(k, v, layer_idx)

            kv_len = k.shape[-2]
            if self.num_kv_groups > 1:
                k_rep = k.repeat_interleave(self.num_kv_groups, dim=1)
                v_rep = v.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                k_rep, v_rep = k, v

            if mask_4d is not None:
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask_4d, is_causal=False)
            elif q_len == 1:
                if attention_mask is not None and attention_mask.ndim == 2:
                    m = (attention_mask == 0).unsqueeze(1).unsqueeze(1)
                    attn_out = F.scaled_dot_product_attention(
                        q, k_rep, v_rep, attn_mask=torch.zeros_like(m, dtype=q.dtype).masked_fill(m, float("-inf"))
                    )
                else:
                    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
            else:
                # Causal mask over past + new tokens
                past_len = kv_len - q_len
                causal = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device).tril(diagonal=past_len)
                if attention_mask is not None and attention_mask.ndim == 2:
                    causal = causal.unsqueeze(0) & attention_mask[:, None, :].bool()
                    causal = causal.unsqueeze(1)
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=causal)

            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
            h = h + layer["o"](attn_out)
            h = h + layer["ff"](F.silu(h))

        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            h_out = h[:, -logits_to_keep:, :]
        elif isinstance(logits_to_keep, torch.Tensor):
            h_out = h[:, logits_to_keep, :]
        else:
            h_out = h
        logits = self.lm_head(h_out)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def oracle_generate(model: TinyCausalLM, prompt_ids: list[int], output_tokens: int, chunk_size: int = 128) -> list[int]:
    """Independent single-request oracle matching evaluation.md specification."""
    past = None
    out: list[int] = []
    with torch.inference_mode():
        for start in range(0, len(prompt_ids), chunk_size):
            chunk = prompt_ids[start : start + chunk_size]
            res = model(
                input_ids=torch.tensor([chunk], dtype=torch.long),
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = res.past_key_values
        tok = int(torch.argmax(res.logits[0, -1, :]).item())
        out.append(tok)
        for _ in range(1, output_tokens):
            res = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long),
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = res.past_key_values
            tok = int(torch.argmax(res.logits[0, -1, :]).item())
            out.append(tok)
    return out


def run_replay(
    model: Any,
    requests: list[dict[str, Any]],
    variant: str,
    eos_id: int = 0,
    max_active: int = 8,
) -> dict[str, list[int]]:
    ctx = SimpleNamespace(target=model, device="cpu", eos_id=eos_id, max_active=max_active)
    engine = submission.make_engine(ctx, variant)  # type: ignore[arg-type]

    # Sort requests by (arrival_ms, fixture_order)
    indexed = sorted(enumerate(requests), key=lambda x: (x[1]["arrival_ms"], x[0]))
    pending = [dict(r) for _, r in indexed]
    outputs: dict[str, list[int]] = {r["request_id"]: [] for r in requests}
    budgets: dict[str, int] = {r["request_id"]: int(r["output_tokens"]) for r in requests}

    # Simulate step-by-step delivery
    # Release initial wave at t=0, then release remaining waves as steps progress
    step_idx = 0
    cursor = 0
    while cursor < len(pending) or any(len(outputs[rid]) < budgets[rid] for rid in budgets):
        arrivals: list[dict[str, Any]] = []
        if cursor < len(pending):
            # Release one arrival batch per step (or all at arrival_ms <= step_idx * 10)
            target_t = pending[cursor]["arrival_ms"] if step_idx == 0 else step_idx * 10.0
            while cursor < len(pending) and pending[cursor]["arrival_ms"] <= target_t:
                req = pending[cursor]
                arrivals.append(
                    {
                        "request_id": req["request_id"],
                        "arrival_ms": req["arrival_ms"],
                        "prompt_ids": list(req["prompt_ids"]),
                        "output_tokens": req["output_tokens"],
                    }
                )
                cursor += 1

        step_counts: dict[str, int] = {}

        def emit(rid: str, tok: int) -> None:
            assert isinstance(rid, str), f"rid must be str, got {type(rid)}"
            assert isinstance(tok, int) and not isinstance(tok, bool), f"tok must be int, got {type(tok)}"
            step_counts[rid] = step_counts.get(rid, 0) + 1
            assert step_counts[rid] <= 8, f"Exceeded 8 commits/request/step for {rid}"
            outputs[rid].append(tok)
            assert len(outputs[rid]) <= budgets[rid], f"Exceeded budget for {rid}"

        engine.step(arrivals, emit)
        step_idx += 1
        assert step_idx < 5000, "Replay did not terminate within 5000 steps"

    for rid, b in budgets.items():
        assert len(outputs[rid]) == b, f"{rid}: expected {b} tokens, got {len(outputs[rid])}"
    return outputs


def test_adapter_canary() -> None:
    canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    logits_rows = canary["next_token_logits"]

    class CanaryModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                vocab_size=len(logits_rows[0]),
                hidden_size=4,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=4,
                layer_types=["full_attention"],
            )

        def __call__(self, input_ids, past_key_values=None, use_cache=True, return_dict=True, **kwargs):
            step = 0 if past_key_values is None else past_key_values
            row = torch.tensor(logits_rows[step], dtype=torch.float32).view(1, 1, -1)
            return SimpleNamespace(logits=row, past_key_values=step + 1)

    for variant in ("optimized", "ablation"):
        out = run_replay(CanaryModel(), [canary["request"]], variant=variant, eos_id=canary["eos_id"])
        assert out["adapter-canary"] == canary["expected_token_ids"], (
            f"{variant}: got {out['adapter-canary']} != {canary['expected_token_ids']}"
        )
    print("PASS: test_adapter_canary")


def test_edge_cases_and_exactness() -> None:
    model = TinyCausalLM(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=2, seed=7)
    model.eval()
    rng = random.Random(12345)

    shared_prefix_128 = [rng.randint(1, 63) for _ in range(128)]
    shared_prefix_256 = shared_prefix_128 + [rng.randint(1, 63) for _ in range(128)]

    lengths = [1, 2, 7, 31, 32, 33, 127, 128, 129, 255, 513, 768]
    requests: list[dict[str, Any]] = []
    for i, plen in enumerate(lengths):
        if i % 3 == 0 and plen >= 128:
            prompt = list(shared_prefix_128) + [rng.randint(1, 63) for _ in range(plen - 128)]
        elif i % 3 == 1 and plen >= 256:
            prompt = list(shared_prefix_256) + [rng.randint(1, 63) for _ in range(plen - 256)]
        else:
            prompt = [rng.randint(1, 63) for _ in range(plen)]
        requests.append(
            {
                "request_id": f"req-{i}",
                "arrival_ms": float((i % 4) * 20),
                "prompt_ids": prompt,
                "output_tokens": [1, 4, 16, 48, 64][i % 5],
            }
        )

    # Also add exact duplicate prompts and near-matching prompts (> 8 active total -> 16 requests)
    dup_prompt = list(shared_prefix_128) + [5, 6, 7, 8]
    for j in range(4):
        requests.append(
            {
                "request_id": f"dup-{j}",
                "arrival_ms": 0.0 if j < 2 else 30.0,
                "prompt_ids": dup_prompt if j < 3 else dup_prompt[:-1] + [9],
                "output_tokens": 12,
            }
        )

    expected = {r["request_id"]: oracle_generate(model, r["prompt_ids"], r["output_tokens"]) for r in requests}

    for variant in ("optimized", "ablation"):
        actual = run_replay(model, requests, variant=variant)
        for rid, exp in expected.items():
            assert actual[rid] == exp, f"{variant} mismatch on {rid}:\n  got={actual[rid]}\n  exp={exp}"
    print(f"PASS: test_edge_cases_and_exactness ({len(requests)} requests, lengths 1..768, budgets 1..64)")


if __name__ == "__main__":
    test_adapter_canary()
    test_edge_cases_and_exactness()
    print("ALL CORRECTNESS TESTS PASSED")
