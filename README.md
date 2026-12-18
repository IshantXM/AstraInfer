# Drafts on Two Clocks — AstraInfer starter

## Current implementation

`submission.py` exports `make_engine(context, variant)` and implements a
correctness-first, per-request KV-cache engine.

- Each request owns its own Transformers cache; no prompt-derived state is
  shared across requests.
- Every `step()` advances each already-decoding request by one token before
  doing prefill work.
- Exactly one prefill chunk is processed per call. `optimized` uses 32-token
  chunks while any request is decoding, and 128-token chunks otherwise.
  `ablation` always uses 128-token chunks.
- The first output token is taken from the final prompt chunk's last-position
  logits. Subsequent calls feed the last committed token.
- `torch.argmax` supplies deterministic lowest-index tie breaking. EOS is
  treated as an ordinary generated token; the full output budget is emitted.

This is the first scheduling hypothesis, not a measured winning configuration.
The implementation deliberately uses the target model's normal forward path
rather than custom CUDA kernels, so correctness and cache behavior can be
validated before lower-level optimization.

## Run

Use the supplied Colab notebook or install the pinned environment:

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
```

The participant kit does not include the organizer's replay driver. A public
practice driver and three-trial results writer still need to be added and run
on a hosted Colab T4 before `results/practice.json` or performance claims can
be produced.

## Validation status

- Python syntax compilation: passed in the build environment.
- Transformers/Torch execution: not run here; those packages and an NVIDIA T4
  are not available in this build environment.
- Public trace exactness, latency, peak memory, and ablation measurements:
  pending T4 execution.
