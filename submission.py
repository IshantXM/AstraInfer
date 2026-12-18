from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, TypedDict

import torch


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Any
    device: str
    eos_id: int
    max_active: int


@dataclass
class _State:
    uid: int
    request_id: str
    prompt: list[int]
    budget: int
    cursor: int = 0
    past: Any = None
    next_input: int | None = None
    emitted: int = 0
    seq_pos: int = 0
    cached_blocks: int = 0


class _PackedReplayCache:
    """Pre-allocated contiguous KV buffer for packed multi-request forward passes.

    Layout: [2, num_layers, 1, num_kv_heads, capacity, head_dim]
    Index 0 = keys, Index 1 = values.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        capacity: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.capacity = capacity
        self.dtype = dtype
        self.device = device
        self.buf = torch.empty(
            (2, num_layers, 1, num_kv_heads, capacity, head_dim),
            dtype=dtype,
            device=device,
        )
        self.used = 0
        self.pending_new = 0
        self.owners: list[int] = []

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.used

    def _ensure_capacity(self, needed: int, live_uids: set[int]) -> None:
        if self.used + needed <= self.capacity:
            return
        self.compact(live_uids)
        if self.used + needed > self.capacity:
            new_cap = max(self.capacity * 2, self.used + needed + 256)
            new_buf = torch.empty(
                (2, self.num_layers, 1, self.num_kv_heads, new_cap, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            if self.used > 0:
                new_buf[:, :, :, :, : self.used, :].copy_(self.buf[:, :, :, :, : self.used, :])
            self.buf = new_buf
            self.capacity = new_cap

    def compact(self, live_uids: set[int]) -> None:
        if self.used == 0:
            return
        keep = [i for i, uid in enumerate(self.owners) if uid in live_uids]
        if len(keep) == self.used:
            return
        if not keep:
            self.used = 0
            self.owners.clear()
            return
        idx = torch.tensor(keep, dtype=torch.long, device=self.device)
        kept = self.buf[:, :, :, :, idx, :]
        self.used = len(keep)
        self.buf[:, :, :, :, : self.used, :].copy_(kept)
        self.owners = [self.owners[i] for i in keep]

    def append_prefix(self, uid: int, prefix_kv: torch.Tensor, live_uids: set[int]) -> None:
        plen = int(prefix_kv.shape[-2])
        self._ensure_capacity(plen, live_uids)
        self.buf[:, :, :, :, self.used : self.used + plen, :].copy_(prefix_kv)
        self.used += plen
        self.owners.extend([uid] * plen)

    def extract_uid_kv(self, uid: int, max_tokens: int | None = None) -> torch.Tensor:
        indices = [i for i, o in enumerate(self.owners) if o == uid]
        if max_tokens is not None:
            indices = indices[:max_tokens]
        idx = torch.tensor(indices, dtype=torch.long, device=self.device)
        return self.buf[:, :, :, :, idx, :].clone()

    def prepare_step(self, new_uids: list[int], live_uids: set[int]) -> None:
        n = len(new_uids)
        self._ensure_capacity(n, live_uids)
        self.pending_new = n
        self.owners.extend(new_uids)

    def commit_step(self) -> None:
        self.used += self.pending_new
        self.pending_new = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.used
        end = start + self.pending_new
        self.buf[0, layer_idx, :, :, start:end, :].copy_(key_states)
        self.buf[1, layer_idx, :, :, start:end, :].copy_(value_states)
        return (
            self.buf[0, layer_idx, :, :, :end, :],
            self.buf[1, layer_idx, :, :, :end, :],
        )


def _supports_packed_cache(model: Any) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    return (
        hasattr(cfg, "num_hidden_layers")
        and hasattr(cfg, "num_key_value_heads")
        and (hasattr(cfg, "head_dim") or (hasattr(cfg, "hidden_size") and hasattr(cfg, "num_attention_heads")))
        and (hasattr(model, "layers") or hasattr(model, "model"))
    )


class _FallbackEngine:
    """Compatibility engine for minimal synthetic mocks (e.g., adapter-canary.json)."""

    def __init__(self, context: Context, variant: Literal["optimized", "ablation"]) -> None:
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)
        self.variant = variant
        self.waiting: list[_State] = []
        self.active: list[_State] = []
        self._next_uid = 1

    def _forward(self, state: _State, token_ids: list[int]) -> int:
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

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            prompt = [int(x) for x in req["prompt_ids"]]
            if not prompt:
                raise ValueError("prompt_ids must be nonempty")
            budget = int(req["output_tokens"])
            if not 1 <= budget <= 64:
                raise ValueError("output_tokens must be in [1, 64]")
            self.waiting.append(_State(self._next_uid, str(req["request_id"]), prompt, budget))
            self._next_uid += 1

        self._admit()
        survivors: list[_State] = []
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
            decoding = any(s.next_input is not None for s in self.active)
            chunk_size = 48 if self.variant == "optimized" and decoding else 128
            end = min(prefill.cursor + chunk_size, len(prefill.prompt))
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


class _PackedHybridEngine:
    """AstraInfer packed hybrid engine: batched decode + chunked prefill + prefix cache."""

    PREFIX_BLOCK_SIZE = 16
    MAX_CACHED_TOKENS = 4096

    def __init__(self, context: Context, variant: Literal["optimized", "ablation"]) -> None:
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)
        self.variant = variant

        cfg = self.model.config
        num_layers = int(cfg.num_hidden_layers)
        num_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        try:
            dtype = next(self.model.parameters()).dtype
        except StopIteration:
            dtype = torch.float16

        cap = max(self.max_active * 1024, 2048)
        self.cache = _PackedReplayCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            capacity=cap,
            dtype=dtype,
            device=self.device,
        )
        self.arange_buf = torch.arange(cap, dtype=torch.long, device=self.device)

        self.waiting: list[_State] = []
        self.active: list[_State] = []
        self._next_uid = 1

        # Replay-local prefix cache: tuple(prefix_tokens) -> Tensor[2, L, 1, H_kv, P, D]
        self.prefix_cache: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        self.cached_tokens = 0

    def _live_uids(self) -> set[int]:
        return {s.uid for s in self.active}

    def _apply_prefix_cache(self, state: _State) -> None:
        if self.variant != "optimized" or len(state.prompt) <= 1:
            return
        max_prefix = len(state.prompt) - 1
        best_len = 0
        best_key: tuple[int, ...] | None = None
        for end in range((max_prefix // self.PREFIX_BLOCK_SIZE) * self.PREFIX_BLOCK_SIZE, 0, -self.PREFIX_BLOCK_SIZE):
            key = tuple(state.prompt[:end])
            if key in self.prefix_cache:
                best_len = end
                best_key = key
                break
        if best_key is not None:
            self.prefix_cache.move_to_end(best_key)
            self.cache.append_prefix(state.uid, self.prefix_cache[best_key], self._live_uids())
            state.cursor = best_len
            state.seq_pos = best_len
            state.cached_blocks = best_len // self.PREFIX_BLOCK_SIZE

    def _store_prefix_blocks(self, state: _State) -> None:
        if self.variant != "optimized":
            return
        max_prefix = min(state.cursor, len(state.prompt) - 1)
        aligned = (max_prefix // self.PREFIX_BLOCK_SIZE) * self.PREFIX_BLOCK_SIZE
        if aligned <= state.cached_blocks * self.PREFIX_BLOCK_SIZE or aligned == 0:
            return
        key = tuple(state.prompt[:aligned])
        if key in self.prefix_cache:
            self.prefix_cache.move_to_end(key)
            state.cached_blocks = aligned // self.PREFIX_BLOCK_SIZE
            return
        kv = self.cache.extract_uid_kv(state.uid, max_tokens=aligned)
        while self.cached_tokens + aligned > self.MAX_CACHED_TOKENS and self.prefix_cache:
            _, evicted = self.prefix_cache.popitem(last=False)
            self.cached_tokens -= int(evicted.shape[-2])
        if aligned <= self.MAX_CACHED_TOKENS:
            self.prefix_cache[key] = kv
            self.cached_tokens += aligned
        state.cached_blocks = aligned // self.PREFIX_BLOCK_SIZE

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            state = self.waiting.pop(0)
            self.active.append(state)
            self._apply_prefix_cache(state)

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            prompt = [int(x) for x in req["prompt_ids"]]
            if not prompt:
                raise ValueError("prompt_ids must be nonempty")
            budget = int(req["output_tokens"])
            if not 1 <= budget <= 64:
                raise ValueError("output_tokens must be in [1, 64]")
            self.waiting.append(_State(self._next_uid, str(req["request_id"]), prompt, budget))
            self._next_uid += 1

        self._admit()
        if not self.active:
            return

        # 1. Collect all decoding tokens (1 per decoding request)
        decode_states = [s for s in self.active if s.next_input is not None]
        prefill_states = [s for s in self.active if s.cursor < len(s.prompt)]

        # 2. Determine prefill chunk budget
        if self.variant == "optimized":
            if not decode_states:
                prefill_budget = 512
            elif len(prefill_states) >= 2:
                prefill_budget = 128
            else:
                prefill_budget = 96
        else:
            prefill_budget = 128

        # Build packed batch: [decode tokens..., prefill chunk tokens...]
        input_tokens: list[int] = []
        pos_ids: list[int] = []
        new_uids: list[int] = []
        keep_indices: list[int] = []
        emit_targets: list[tuple[_State, bool]] = []  # (state, is_prefill_finish)

        for s in decode_states:
            keep_indices.append(len(input_tokens))
            input_tokens.append(s.next_input)  # type: ignore[arg-type]
            pos_ids.append(s.seq_pos)
            new_uids.append(s.uid)
            s.seq_pos += 1
            emit_targets.append((s, False))

        # Pack prefill chunks up to prefill_budget
        rem_budget = prefill_budget
        prefill_used: list[tuple[_State, int]] = []
        # In optimized mode when no decode is active, shortest-remaining-prefill-first reduces max TTFT
        ordered_prefills = (
            sorted(prefill_states, key=lambda s: len(s.prompt) - s.cursor)
            if (self.variant == "optimized" and not decode_states)
            else prefill_states
        )
        for s in ordered_prefills:
            if rem_budget <= 0:
                break
            take = min(rem_budget, len(s.prompt) - s.cursor)
            chunk = s.prompt[s.cursor : s.cursor + take]
            start_pos = s.seq_pos
            for offset, tok_id in enumerate(chunk):
                input_tokens.append(tok_id)
                pos_ids.append(start_pos + offset)
                new_uids.append(s.uid)
            s.cursor += take
            s.seq_pos += take
            rem_budget -= take
            prefill_used.append((s, take))
            if s.cursor == len(s.prompt):
                keep_indices.append(len(input_tokens) - 1)
                emit_targets.append((s, True))
            if self.variant != "optimized":
                # Ablation processes at most one prefill request per step
                break

        if not input_tokens:
            return

        n_new = len(input_tokens)
        live = self._live_uids()
        self.cache.prepare_step(new_uids, live)
        past_len = self.cache.used
        total_kv = past_len + n_new

        # Fast-path: if only 1 request is in the entire cache, SDPA can use native is_causal=True
        if len(self.active) == 1 and past_len == len([o for o in self.cache.owners[:past_len] if o == self.active[0].uid]):
            attn_arg: dict[str, torch.Tensor | None] = {"full_attention": None}
        else:
            if total_kv > self.arange_buf.shape[0]:
                self.arange_buf = torch.arange(total_kv * 2, dtype=torch.long, device=self.device)
            all_owners = torch.tensor(self.cache.owners, dtype=torch.long, device=self.device)
            q_owners = all_owners[past_len:]
            q_idx = self.arange_buf[:n_new]
            k_idx = self.arange_buf[:total_kv]
            mask_2d = (q_owners[:, None] == all_owners[None, :]) & (k_idx[None, :] <= (past_len + q_idx)[:, None])
            attn_arg = {"full_attention": mask_2d.view(1, 1, n_new, total_kv)}

        x = torch.tensor([input_tokens], dtype=torch.long, device=self.device)
        p = torch.tensor([pos_ids], dtype=torch.long, device=self.device)
        keep_t = torch.tensor(keep_indices, dtype=torch.long, device=self.device) if keep_indices else None

        with torch.inference_mode():
            res = self.model(
                input_ids=x,
                attention_mask=attn_arg,
                position_ids=p,
                past_key_values=self.cache,
                use_cache=True,
                return_dict=True,
                logits_to_keep=keep_t if keep_t is not None else 1,
            )
        self.cache.commit_step()

        # Store newly completed prefix blocks
        for s, _ in prefill_used:
            self._store_prefix_blocks(s)

        if keep_indices:
            next_tokens = torch.argmax(res.logits[0], dim=-1).tolist()
            completed = False
            for (s, is_prefill_finish), tok in zip(emit_targets, next_tokens):
                tok_int = int(tok)
                emit(s.request_id, tok_int)
                s.emitted += 1
                if s.emitted < s.budget:
                    s.next_input = tok_int
                else:
                    s.next_input = None
                    completed = True
            if completed:
                self.active = [s for s in self.active if s.emitted < s.budget]
                self.cache.compact(self._live_uids())

        self._admit()


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unsupported variant: {variant}")
    if _supports_packed_cache(context.target):
        return _PackedHybridEngine(context, variant)
    return _FallbackEngine(context, variant)
