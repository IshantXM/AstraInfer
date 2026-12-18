from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Protocol, TypedDict, Any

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
    request_id: str
    prompt: list[int]
    budget: int
    cursor: int = 0
    past: Any = None
    next_input: int | None = None
    emitted: int = 0


class _Engine:
    """Per-request KV ownership with decode-first, bounded-chunk prefill.

    A request's cache is created on its first prefill and is never shared with
    another request. The last prompt chunk's final-position logits produce the
    first output token; later calls feed the previous committed token.
    """

    def __init__(self, context: Context, variant: Literal["optimized", "ablation"]):
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)
        self.variant = variant
        self.waiting: list[_State] = []
        self.active: list[_State] = []

    def _forward(self, state: _State, token_ids: list[int]) -> tuple[int, Any]:
        x = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            result = self.model(
                input_ids=x,
                past_key_values=state.past,
                use_cache=True,
                return_dict=True,
            )
        state.past = result.past_key_values
        # torch.argmax returns the lowest index when values are tied.
        token = int(torch.argmax(result.logits[0, -1, :]).item())
        return token, state.past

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
            self.waiting.append(_State(str(req["request_id"]), prompt, budget))

        self._admit()

        # Protect already-streaming requests before spending this step on prefill.
        survivors: list[_State] = []
        for state in self.active:
            if state.next_input is None:
                survivors.append(state)
                continue
            token, _ = self._forward(state, [state.next_input])
            emit(state.request_id, token)
            state.emitted += 1
            if state.emitted < state.budget:
                state.next_input = token
                survivors.append(state)
            # Completed requests release their cache immediately.
        self.active = survivors
        self._admit()

        # One prefill chunk per step bounds the pause imposed on active streams.
        prefill = next((s for s in self.active if s.cursor < len(s.prompt)), None)
        if prefill is not None:
            decoding = any(s.next_input is not None for s in self.active)
            chunk_size = 32 if self.variant == "optimized" and decoding else 128
            end = min(prefill.cursor + chunk_size, len(prefill.prompt))
            token, _ = self._forward(prefill, prefill.prompt[prefill.cursor:end])
            prefill.cursor = end
            if prefill.cursor == len(prefill.prompt):
                emit(prefill.request_id, token)
                prefill.emitted = 1
                if prefill.emitted < prefill.budget:
                    prefill.next_input = token
                else:
                    self.active = [s for s in self.active if s is not prefill]

        self._admit()


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unsupported variant: {variant}")
    return _Engine(context, variant)
