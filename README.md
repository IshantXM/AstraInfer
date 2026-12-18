# AstraInfer — Drafts on Two Clocks

High-throughput, low-jitter LLM inference engine for **Qwen/Qwen2.5-1.5B (FP16)** on **NVIDIA T4**, implementing packed hybrid batching, pre-allocated contiguous KV caching, replay-local prefix caching, and adaptive chunked prefill.

## Architecture Overview

1. **Packed Hybrid Batching (`submission.py`)**:
   - Packs all active decode tokens (`1` per decoding stream) and chunked prefill tokens into a **single `[1, N]` forward pass**, reading the 3 GB FP16 model weights once per step instead of once per active request.
   - Uses a custom 4D causal + request-isolation attention mask (`attention_mask={"full_attention": mask}`) to skip Transformers' `create_causal_mask()` overhead, and `logits_to_keep` to compute `lm_head` only for tokens that emit a committed output.
   - Falls back to native `is_causal=True` SDPA (`attention_mask={"full_attention": None}`) when a single active request is running alone.
2. **Pre-Allocated Contiguous KV Cache (`_PackedReplayCache`)**:
   - Pre-allocates a single `[2, num_layers, 1, num_kv_heads, capacity, head_dim]` FP16 tensor on CUDA, eliminating per-step `torch.cat` allocations and memory fragmentation.
   - Compacts dead request tokens on request completion to keep active `kv_len` minimal.
3. **Replay-Local Prefix Cache (`OrderedDict`, `PREFIX_BLOCK_SIZE=16`)**:
   - Caches aligned 16-token KV prefix blocks seen within the current replay (capped at `MAX_CACHED_TOKENS=4096` with LRU eviction) and copies matching prefixes directly into newly admitted requests' KV slots.
   - Starts completely empty on every `make_engine(context, variant)` call.
4. **Adaptive Chunked Prefill & Ablation**:
   - `optimized`: Uses `512`-token packed prefill budget when no streams are decoding (shortest-remaining-prefill-first), and `96`–`128`-token prefill budget when streams are actively decoding, plus prefix caching.
   - `ablation`: Disables prefix caching and adaptive chunking (fixed `128`-token single-request prefill chunk) while keeping packed decode batching, isolating the effect of prefix reuse and adaptive chunking.

## Repository Layout

- `submission.py` — Judge adapter exporting `make_engine(context, variant)`
- `benchmark/run_practice.py` — Official-contract practice driver, baseline reference engine, oracle verifier, and `results/practice.json` generator
- `benchmark/prepare_inputs.py` — Tokenizes `public-workloads.json` with the pinned Qwen2.5-1.5B tokenizer
- `benchmark/setup_t4.py` — Installs and verifies the pinned Colab T4 environment (`torch==2.12.0+cu126`, `transformers==5.15.1`)
- `tests/test_engine.py` — Synthetic canary (`adapter-canary.json`) and edge-case exactness test suite
- `colab.ipynb` — Google Colab T4 notebook for setup and benchmark execution
- `requirements.txt` — Additional dependencies (none beyond the pinned kit environment)

## Reproduce `results/practice.json` (Colab T4)

After running `python benchmark/setup_t4.py` on a Google Colab **T4 GPU** runtime, run:

```bash
python benchmark/run_practice.py --inputs public-inputs.json --out results/practice.json
```

## Local CPU Verification

```bash
python tests/test_engine.py
python benchmark/run_practice.py --mock --trials 1 --out results/mock-practice.json
```
