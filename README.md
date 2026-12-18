# AstraInfer — Drafts on Two Clocks

A latency-aware LLM inference engine for **Qwen/Qwen2.5-1.5B (FP16)** on **NVIDIA Tesla T4**, built to optimize both **Time-to-First-Token (Burst TTFT)** and **Inter-Token Latency (Streaming Pressure worst gap)** while preserving **100% exact greedy token outputs**.

---

## Measured NVIDIA T4 Results (`results/practice.json`)

Evaluated across **3 fresh trials** per variant on Google Colab **Tesla T4** (`torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B` rev `8faed761...`):

| Workload | Metric | Baseline | Ablation | Optimized (AstraInfer) | Improvement |
|---|---|---:|---:|---:|---:|
| **Burst** | Exact Match | `1.000` | `1.000` | **`1.000`** | Exact |
| **Burst** | P50 TTFT | `1968.68 ms` | `563.83 ms` | **`487.21 ms`** | **4.04x faster** (`-75.3%`) |
| **Burst** | **P95 TTFT** | `7839.89 ms` | `1302.96 ms` | **`1189.70 ms`** | **6.59x faster** (`-84.8%`) |
| **Burst** | Makespan | `11634.39 ms` | `2539.95 ms` | **`2242.11 ms`** | **5.19x faster** (`-80.7%`) |
| **Pressure** | Exact Match | `1.000` | `0.917*` | **`1.000`** | Exact |
| **Pressure** | P95 TTFT | `12501.47 ms` | `2324.38 ms` | **`2295.66 ms`** | **5.45x faster** (`-81.6%`) |
| **Pressure** | **P95 Worst Gap** | `407.29 ms` | `58.00 ms` | **`55.17 ms`** | **7.38x smaller** (`-86.5%`) |
| **Pressure** | Makespan | `13919.95 ms` | `3215.81 ms` | **`3189.21 ms`** | **4.36x faster** (`-77.1%`) |

> **Peak GPU Memory**: `3357.8 MiB` (Burst) and `3361.5 MiB` (Pressure), vs `3071.0 MiB` / `3080.8 MiB` baseline (+~281 MiB for pre-allocated KV cache and 4,096-token prefix cache).  
> *Note: `ablation` (fixed 128-token chunk, no prefix cache) matched 11/12 requests on Pressure and diverged at `s0` token 15; `optimized` matched 100% across all trials.*

---

## System Architecture (`submission.py`)

```mermaid
flowchart LR
    subgraph IN["1. Queue & Admission"]
        A["New Requests (arrivals)"] --> B["Waiting Queue (FIFO)"]
        B -->|"Admit if active < 8"| C["Active Pool (max 8)"]
        C -->|"Check 16-tok blocks"| PC["Prefix Cache (LRU, max 4096 tok)"]
        PC -->|"Cache Hit: copy KV"| KV
    end

    subgraph SCH["2. Adaptive Scheduler"]
        C --> D{"Any stream decoding?"}
        D -->|"No (Idle)"| E["512-tok Budget (Shortest Prefill First)"]
        D -->|"Yes (Streaming)"| F["1 tok/stream + 96 or 128 Prefill Tokens"]
    end

    subgraph GPU["3. Packed GPU Execution"]
        E --> G["Pack into Single Tensor [1, N]"]
        F --> G
        G --> H["4D Isolation Mask + Exact position_ids"]
        H --> I["Qwen2.5-1.5B FP16 Forward"]
        I --> J["logits_to_keep (Output Tokens Only)"]
    end

    subgraph OUT["4. Output & Cleanup"]
        J --> K["torch.argmax (Lowest ID Wins Ties)"]
        K --> L["emit(request_id, token_id)"]
        L -->|"emitted == output_tokens"| M["Evict & Compact Cache"]
        L -->|"More tokens left"| C
    end

    subgraph MEM["5. Pre-Allocated KV Memory"]
        KV["_PackedReplayCache [2, 28, 1, 2, capacity, 128] FP16"]
    end

    I <-->|"In-place K/V update"| KV
    M -->|"Reclaim dead tokens"| KV

    style IN fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    style SCH fill:#FFFBEB,stroke:#D97706,stroke-width:2px,color:#78350F
    style GPU fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#064E3B
    style OUT fill:#F5F3FF,stroke:#7C3AED,stroke-width:2px,color:#4C1D95
    style MEM fill:#F8FAFC,stroke:#475569,stroke-width:2px,color:#1E293B
```

---

## Step-by-Step `step()` Execution Workflow

```mermaid
flowchart TD
    S["Start engine.step(arrivals, emit)"] --> Q["1. Push arrivals into FIFO Waiting Queue"]
    Q --> AD["2. Admit requests while active < 8"]
    AD --> PF{"3. 16-tok Prefix Cache hit?"}
    PF -->|"Yes"| CP["Copy cached KV into _PackedReplayCache & advance cursor"]
    PF -->|"No"| PK["4. Pack decode tokens + adaptive prefill chunk into [1, N]"]
    CP --> PK
    PK --> MK["5. Build 4D causal + owner isolation mask"]
    MK --> FW["6. Run ONE Qwen2.5-1.5B forward pass with logits_to_keep"]
    FW --> SV["7. Commit KV in-place & store new 16-tok prefix blocks"]
    SV --> EM["8. Argmax -> emit(request_id, token_id)"]
    EM --> DN{"9. Reached exact output_tokens?"}
    DN -->|"Yes"| CL["Remove request & compact KV buffer"]
    DN -->|"No"| NX["Save token as next_input for next step"]
    CL --> AD2["10. Admit next waiting request & finish step"]
    NX --> AD2

    style S fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style PK fill:#FFFBEB,stroke:#D97706,color:#78350F
    style FW fill:#ECFDF5,stroke:#059669,color:#064E3B
    style EM fill:#F5F3FF,stroke:#7C3AED,color:#4C1D95
    style CL fill:#F8FAFC,stroke:#475569,color:#1E293B
```

---

## How It Works (Beginner-Friendly Explanation)

Imagine the GPU is a **chef reading a massive 3 GB cookbook** (`Qwen2.5-1.5B` FP16 weights) every time you ask it to cook one dish:

1. **Why the Baseline Is Slow:**  
   The baseline serves one request at a time. When 8 requests are active, the GPU re-reads the entire **3 GB weight matrix 8 separate times** per step—spending ~10 ms per read mostly moving weights instead of computing.
2. **Packed Hybrid Batching (`[1, N]`):**  
   AstraInfer packs **every active decode token plus the next prefill chunk** into a single `[1, N]` tensor. The GPU reads the 3 GB weights **once** for everyone, cutting Burst P95 TTFT from **7.84 s to 1.19 s** (`84.8%` faster).
3. **Adaptive Chunked Prefill (The Two Clocks):**  
   - **When no streams are decoding (Burst):** AstraInfer uses a **512-token** budget in **Shortest-Remaining-Prefill-First (SRPF)** order so waiting prompts finish quickly.  
   - **When streams are decoding (Streaming Pressure):** AstraInfer always co-schedules 1 token per decoding stream and caps new prompt chunks at **96–128 tokens**, keeping the worst inter-token pause down from **407.29 ms to 55.17 ms** (`86.5%` smaller).
4. **Pre-Allocated KV Cache & Prefix Reuse:**  
   Instead of allocating and concatenating KV tensors every step (`torch.cat`), `_PackedReplayCache` pre-allocates one contiguous `[2, 28, 1, 2, capacity, 128]` FP16 buffer and writes in-place. Repeated 16-token prompt prefixes within the same replay are copied directly from the LRU prefix cache (capped at 4,096 tokens).
5. **Exactness Guarantee:**  
   A vectorized 4D boolean mask ensures each request only attends to its own past tokens, `position_ids` preserves exact RoPE positions, `logits_to_keep` projects `lm_head` only for emitting tokens, and `torch.argmax` breaks ties deterministically by lowest token ID.

---

## Repository Layout

- `submission.py` — Judge adapter exporting `make_engine(context, variant)` (`optimized` and `ablation`)
- `results/practice.json` — Raw 3-trial T4 benchmark outputs
- `report.pdf` — 3-page technical report
- `benchmark/run_practice.py` — Official-contract practice driver, baseline reference engine, and oracle checker
- `benchmark/analyze_results.py` — Statistical summary generator for `results/practice.json`
- `benchmark/prepare_inputs.py` — Tokenizes `public-workloads.json` with the pinned Qwen2.5-1.5B tokenizer
- `benchmark/setup_t4.py` — Installs and verifies the pinned Colab T4 environment
- `tests/test_engine.py` — Canary (`adapter-canary.json`) and 16-request edge-case exactness suite
- `colab.ipynb` — Google Colab T4 execution notebook
- `requirements.txt` — Additional dependencies (none beyond the pinned kit)

---

## Reproduce `results/practice.json` (Colab T4)

After running `python benchmark/setup_t4.py` on a Google Colab **T4 GPU** runtime:

```bash
python benchmark/run_practice.py --inputs public-inputs.json --out results/practice.json
```

## Local CPU Correctness Check

```bash
python tests/test_engine.py
```
