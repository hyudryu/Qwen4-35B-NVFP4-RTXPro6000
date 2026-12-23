# Qwen4-35B-NVFP4-RTXPro6000

Single-GPU (`TP=1`) serving recipe and SM120 fused kernels for [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) with vLLM on **1× NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB GDDR7) — full 1,048,576-token context, native NVFP4 KV cache + FP8 QSA indexer cache, RAM-pinned FP8 Engram/PLE, and MTP speculative decoding (`index_share_for_mtp_iteration=true`).

Built directly on top of the SM120 fused kernel stack developed in [`hyudryu/Qwen4-35B-FP8-RTXPro6000`](https://github.com/hyudryu/Qwen4-35B-FP8-RTXPro6000) (`recipes/vllm-v2`).

- **V1 SM120 Fused Kernels (1× GPU, TP1, RAM Engram):** [`recipes/vllm-v1/`](recipes/vllm-v1) — `vllm/vllm-openai:qwen4` (`v0.1.dev26393+gf247de72b`) with SM120 Split-K PDL Triton `hc_down_silu` (`4 <= M <= 64`), SM120 PDL `hc_up_gate_mix_triton` (`M >= 33`), SM120 `shared_expert_gate` `(1, 2048)` PDL Triton `gemv_n1`, `gdn_qkvz` cliff padding, `--moe-backend humming` (W4A16, default) or `flashinfer_cutlass` (W4A4), `--mamba-ssm-cache-dtype bfloat16` (FP32 recurrence), and lossless `draft_lm_head_quantization: "nvfp4"` (target `lm_head` remains BF16).

## Headline summary (1× 325 W Max-Q GPU, TP1, RAM Engram, NVFP4 KV)

All numbers below are measured on **ONE GPU ONLY** (NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 325 W power cap, `sm_120`, 96 GB GDDR7).

| Metric | **NVFP4 TP1 V1 (`Humming W4A16`)** | FP8 TP1 V2 (`Humming W8A16`, same 325 W GPU) | Delta |
|---|---:|---:|---:|
| **GPUs / Weight VRAM** | **1× (25.18 GiB weights)** | 1× (~45.5 GiB weights) | **−20.3 GiB** |
| **KV pool (1M concurrency)** | **59.41 GiB · 8.74M tok (8.34×)** | 45.0 GiB · 6.79M tok (6.47×) | **+28.7% KV** |
| **Step Matrix Mean C1 (1024t)** | **390.2 tok/s · 6.05 ms** | 345.4 tok/s · 6.52 ms *(512t)* | **+13.0%** |
| **Step Matrix Mean C8 (1024t)** | **1,959.5 tok/s · 9.83 ms** | 1,533.3 tok/s · 11.67 ms *(512t)* | **+27.8%** |
| **Step Matrix Mean C16 (1024t)** | **3,012.5 tok/s · 12.85 ms** | 2,381.1 tok/s · 15.09 ms *(512t)* | **+26.5%** |
| **Step Matrix Mean C32 (1024t)** | **4,816.8 tok/s · 16.13 ms** *(4,919.2 @ 512t)* | 3,728.1 tok/s · 19.30 ms *(512t)* | **+29–32%** |
| **Step Matrix Mean C64 (1024t)** | **6,309.9 tok/s · 24.54 ms** *(6,436.1 @ 512t)* | 5,072.0 tok/s · 28.19 ms *(512t)* | **+24–27%** |
| **Coding 1536t C1 (median)** | **378.4 tok/s** (`24.5 ms` TTFT) | — | — |
| **Coding 1536t C32 (median)** | **3,892.1 tok/s** (`132.6/u`) | — | — |
| **Prefill 1 × 64K** | **24,141 tok/s** | — | — |
| **Prefill C8 × 8K (agg)** | **25,461 tok/s** | — | — |

## Decode speeds — Coding 1,536t (`bench/coding.py`, 1× 325 W Max-Q, NVFP4 KV)

Each request has a ~255-token coding prompt and generates 1,536 tokens (temperature 0, thinking on, cold prefix verified). Aggregate = total completion tokens / batch wall time, median across 3 rounds.

| Concurrency | Aggregate (tok/s) | Per-user apparent decode | Median TTFT | Accepted / draft |
|---|---:|---:|---:|---:|
| **C1** | **378.4** *(peak 390.3)* | 380.7 tok/s | 24.5 ms | 1.31 |
| **C4** | **1,033.7** | 267.9 tok/s | 44.8 ms | 1.18 |
| **C8** | **1,677.7** | 218.4 tok/s | 80.7 ms | 1.17 |
| **C16** | **2,568.6** | 168.8 tok/s | 159.7 ms | 1.18 |
| **C32** | **3,892.1** *(peak 3,996.1)* | 132.6 tok/s | 294.3 ms | 1.19 |

## Decode matrix — Prose / Coding / Counting (`bench/step_matrix.py`, 1× 325 W Max-Q, 1,024 out tokens)

### Mean & per-workload breakdown (`Humming W4A16`, 1,024 out tokens)

| Concurrency | **Mean (agg · ms/step · tok/step)** | Prose | Coding | Counting |
|---|---|---|---|---|
| **C1** | **390.2 · 6.05 ms · 2.36** | 308.5 · 6.0 ms · 1.86 | 393.9 · 6.1 ms · 2.38 | 468.1 · 6.1 ms · 2.84 |
| **C2** | **710.8 · 6.83 ms · 2.43** | 560.9 · 6.8 ms · 1.91 | 740.3 · 6.9 ms · 2.55 | 831.3 · 6.8 ms · 2.83 |
| **C4** | **1,184.5 · 8.09 ms · 2.39** | 944.5 · 8.1 ms · 1.91 | 1,172.8 · 8.2 ms · 2.42 | 1,436.2 · 7.9 ms · 2.85 |
| **C8** | **1,959.5 · 9.83 ms · 2.40** | 1,556.0 · 9.8 ms · 1.91 | 1,891.1 · 10.2 ms · 2.42 | 2,431.4 · 9.4 ms · 2.87 |
| **C16** | **3,012.5 · 12.85 ms · 2.41** | 2,411.9 · 12.8 ms · 1.93 | 2,869.2 · 13.5 ms · 2.42 | 3,756.4 · 12.3 ms · 2.88 |
| **C32** | **4,816.8 · 16.13 ms · 2.42** | 3,845.3 · 16.0 ms · 1.92 | 4,581.4 · 17.1 ms · 2.45 | 6,023.7 · 15.3 ms · 2.88 |
| **C64** | **6,309.9 · 24.54 ms · 2.41** | 5,030.6 · 24.4 ms · 1.92 | 6,142.8 · 25.5 ms · 2.45 | 7,756.5 · 23.7 ms · 2.87 |

### MoE backend comparison: `Humming W4A16` vs `FlashInfer W4A4` (1× 325 W Max-Q, 512 out tokens)

| Concurrency | **Humming W4A16** (`--moe-backend humming`) | **FlashInfer W4A4** (`--moe-backend flashinfer_cutlass`) | Winner |
|---|---:|---:|---|
| **C1** | **388.8 tok/s (`6.06 ms`)** | 357.6 tok/s (`6.51 ms`) | Humming (+8.7%) |
| **C8** | **2,001.0 tok/s (`9.62 ms`)** | 1,905.4 tok/s (`10.09 ms`) | Humming (+5.0%) |
| **C16** | **3,084.8 tok/s (`12.44 ms`)** | 3,015.4 tok/s (`12.60 ms`) | Humming (+2.3%) |
| **C32** | 4,919.2 tok/s (`15.60 ms`) | **4,920.4 tok/s (`15.56 ms`)** | Tie |
| **C64** | 6,436.1 tok/s (`23.88 ms`) | **6,614.7 tok/s (`23.04 ms`)** | FlashInfer (+2.8%) |

`Humming W4A16` is the default in [`recipes/vllm-v1/serve.sh`](recipes/vllm-v1/serve.sh) because it wins C1–C16 by +2–9% and ties at C32 without quantizing activations. For sustained C64+ batching, set `MOE_BACKEND=flashinfer_cutlass`.

## Prefill speeds (`bench/prefill.py`, 1× 325 W Max-Q, NVFP4 KV)

| Workload | Throughput (tok/s) | Median TTFT |
|---|---:|---:|
| `1 × 1K` | 22,078 | 46.4 ms |
| `1 × 4K` | **25,151** | 162.9 ms |
| `1 × 16K` | **24,541** | 667.6 ms |
| `1 × 64K` | **24,141** | 2.71 s |
| `1 × 128K` | **23,561** | 5.56 s |
| `C1 × 8K` (agg) | **25,634** | 319.6 ms |
| `C4 × 8K` (agg) | **25,548** | 1.28 s |
| `C8 × 8K` (agg) | **25,461** | 2.57 s |

## Quick start (1× RTX PRO 6000)

```bash
./recipes/vllm-v1/serve.sh

# Or with FlashInfer W4A4 for C64+ batching:
MOE_BACKEND=flashinfer_cutlass ./recipes/vllm-v1/serve.sh
```

Full kernel patch notes, checkpoint quantization breakdown, and raw benchmark JSONs are in [`recipes/vllm-v1/README.md`](recipes/vllm-v1/README.md).
