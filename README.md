# Qwen4-35B-NVFP4-RTXPro6000

Single-GPU (`TP=1`) serving recipes and SM120 fused kernels for [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) with vLLM on **1× NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB GDDR7) — full 1,048,576-token context, native NVFP4 KV cache + FP8 QSA indexer cache, RAM-pinned FP8 Engram/PLE, and MTP speculative decoding (`index_share_for_mtp_iteration=true`).

Built on top of the SM120 fused kernel stack from [`hyudryu/Qwen4-35B-FP8-RTXPro6000`](https://github.com/hyudryu/Qwen4-35B-FP8-RTXPro6000) (`recipes/vllm-v2`).

- **V2 SM120 Lazy Rank-1 GDN + Block-FP8 Humming MTP MoE (Recommended — [`recipes/vllm-v2/`](recipes/vllm-v2)):** Adds a custom SM120 CUDA kernel (`qwen4_gdn_mtp_sm120.cu`, `80` regs, 0 spill, 3 CTAs/SM, PDL + `__stcs`) that eliminates 2 of 3 full `[32, 128, 128]` BF16 GDN SSM state writes per MTP step via lazy rank-1 `(decay, k, u)` delta records (**1.62–1.85×** faster GDN MTP decode inside CUDA graphs, saving **+5.16 to +10.60 ms/step** at `C128–C256`), a Triton 512-token prefix-cache boundary materializer in `mamba_utils.py` (`1 ULP` accuracy across block boundaries), online `128×128` Block-FP8 quantization of `mtp.layers.0.mlp.experts` onto `HummingIndexedExperts [w=float8e4m3, a=none]` (**+2.0 GiB** extra KV cache), FP8 `CutlassFP8ScaledMMLinearKernel` draft `lm_head`, and 1,024-token full CUDA graphs (`max_decode_cudagraph_capture_requests=336`). Reaches **8,574.5 tok/s** median *(peak **8,602.7 tok/s**)* on 1,536-token production coding tasks (`bench/coding.py`) and **11,082.2 tok/s** steady coding (**11,140.3 tok/s** 3-workload mean) on `bench/step_matrix.py` on **1× 325 W Max-Q GPU**.
- **V1 SM120 Fused Kernels ([`recipes/vllm-v1/`](recipes/vllm-v1)):** Baseline SM120 HyperConnection (`hc_down_silu` Split-K PDL, `hc_up_gate_mix_triton`), `shared_expert_gate` PDL `gemv_n1`, `gdn_qkvz` cliff padding, `--moe-backend humming` (W4A16), and BF16 GDN SSM cache (`7,693.7 tok/s` at `C256` on `bench/coding.py`).

## Headline summary — V2 vs V1 (1× 325 W Max-Q GPU ONLY, TP1, RAM Engram, NVFP4 KV)

All numbers below are measured on **ONE GPU ONLY** (NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 325 W power cap, `sm_120`, 96 GB GDDR7, second GPU idle).

| Metric | **NVFP4 TP1 V2 (`recipes/vllm-v2`)** | NVFP4 TP1 V1 (`recipes/vllm-v1`) | V2 vs V1 Delta |
|---|---:|---:|---:|
| **GPUs / Available KV Pool** | **1× GPU · 61.41 GiB KV (8.89M tok)** | 1× GPU · 59.41 GiB KV (8.74M tok) | **+2.00 GiB KV** |
| **Coding 1536t C16 (3-round median)** | **2,627.8 tok/s** (`172.5/u`) | 2,568.6 tok/s (`168.8/u`) | **+2.3%** |
| **Coding 1536t C32 (3-round median)** | **4,175.2 tok/s** *(peak 4,203.7 · `138.3/u`)* | 3,892.1 tok/s (`132.6/u`) | **+7.3%** |
| **Coding 1536t C64 (3-round median)** | **5,680.6 tok/s** *(peak 5,703.0 · `96.3/u`)* | 5,348.1 tok/s (`89.2/u`) | **+6.2%** |
| **Coding 1536t C128 (3-round median)** | **7,038.4 tok/s** *(pooled 7,240.6, peak 7,689.5 · `64.4/u`)* | 6,753.9 tok/s (`56.5/u`) | **+4.2% (+14.0%/u)** |
| **Coding 1536t C256 (3-round median)** | **8,574.5 tok/s** *(peak **8,602.7** · `38.1/u`)* | 7,693.7 tok/s (`32.0/u`) | **+11.4% (+19.1%/u)** |
| **Step Matrix Mean C32 (1024t)** | **4,981.7 tok/s · 15.57 ms** | 4,816.8 tok/s · 16.13 ms | **+3.4%** |
| **Step Matrix Mean C64 (1024t)** | **6,955.4 tok/s · 22.37 ms** | 6,309.9 tok/s · 24.54 ms | **+10.2%** |
| **Step Matrix Mean C128 (1024t)** | **9,406.9 tok/s · 32.97 ms** *(Coding **9,196.5**)* | — | — |
| **Step Matrix Mean C256 (1024t)** | **11,140.3 tok/s · 55.36 ms** *(Coding **11,082.2**, e2e **10,611.5**)* | — | — |
| **Prefill 1 × 64K / C8 × 8K** | **24,091 / 25,444 tok/s** | 24,141 / 25,461 tok/s | Parity |

## V2 Decode speeds — Actual Coding Tasks 1,536t (`bench/coding.py`, 1× 325 W Max-Q, TP1)

Each request solves a self-contained Python/TypeScript/Rust/Go concurrency engineering task + unit tests (~256 prompt tokens) and generates 1,536 tokens (`temperature=0`, thinking on, unique per-request `cache_salt`, `cached_tokens == 0` cold prefix verified). Aggregate = total completion tokens / simultaneous-batch wall time, median across 3 rounds.

| Concurrency | V2 Aggregate (tok/s) | V1 Aggregate (tok/s) | V2 Per-user apparent decode | Median TTFT | Accepted / draft (Accept %) |
|---|---:|---:|---:|---:|---:|
| **C1** | **350.9** *(peak 357.8)* | 378.4 | 352.8 tok/s | 26.7 ms | 1.28 (63.8%) |
| **C4** | **982.2** *(peak 990.5)* | 1,033.7 | 253.0 tok/s | 56.9 ms | 1.20 (59.9%) |
| **C8** | **1,684.8** *(peak 1,716.1)* | 1,677.7 | 221.5 tok/s | 74.4 ms | 1.20 (59.9%) |
| **C16** | **2,627.8** *(peak 2,651.9)* | 2,568.6 | 172.5 tok/s | 158.6 ms | 1.22 (60.8%) |
| **C32** | **4,175.2** *(peak 4,203.7)* | 3,892.1 | 138.3 tok/s | 299.9 ms | 1.20 (59.8%) |
| **C64** | **5,680.6** *(peak 5,703.0)* | 5,348.1 | 96.3 tok/s | 449.9 ms | 1.20 (59.9%) |
| **C128** | **7,038.4** *(pooled 7,240.6, peak 7,689.5)* | 6,753.9 | 64.4 tok/s | 1,033.4 ms | 1.17 (58.7%) |
| **C256** | **8,574.5** *(peak **8,602.7**)* | 7,693.7 | **38.1 tok/s** | 1,650.9 ms | 1.16 (57.9%) |

## V2 Decode matrix — Prose / Coding / Counting (`bench/step_matrix.py`, 1× 325 W Max-Q, 1,024 out tokens)

| Concurrency | **V2 Mean (agg · ms/step · tok/step)** | Prose | Coding | Counting |
|---|---|---|---|---|
| **C1** | **375.9 · 6.45 ms · 2.43** | 305.2 · 6.4 ms · 1.96 | 401.8 · 6.4 ms · 2.59 | 420.7 · 6.5 ms · 2.73 |
| **C2** | **684.4 · 7.16 ms · 2.45** | 546.5 · 7.1 ms · 1.95 | 704.4 · 7.2 ms · 2.53 | 802.3 · 7.1 ms · 2.87 |
| **C4** | **1,128.0 · 8.67 ms · 2.44** | 916.0 · 8.6 ms · 1.97 | 1,116.3 · 8.9 ms · 2.47 | 1,351.7 · 8.5 ms · 2.88 |
| **C8** | **1,963.3 · 9.91 ms · 2.43** | 1,580.2 · 9.9 ms · 1.95 | 1,893.0 · 10.3 ms · 2.44 | 2,416.7 · 9.6 ms · 2.89 |
| **C16** | **3,045.4 · 12.78 ms · 2.42** | 2,451.2 · 12.7 ms · 1.95 | 2,900.5 · 13.4 ms · 2.43 | 3,784.5 · 12.2 ms · 2.89 |
| **C32** | **4,981.7 · 15.57 ms · 2.41** | 4,000.4 · 15.5 ms · 1.93 | **4,730.8 · 16.4 ms · 2.42** | 6,213.8 · 14.9 ms · 2.89 |
| **C64** | **6,955.4 · 22.37 ms · 2.43** | 5,585.8 · 22.1 ms · 1.93 | **6,736.4 · 23.4 ms · 2.46** | 8,544.0 · 21.6 ms · 2.89 |
| **C128** | **9,406.9 · 32.97 ms · 2.42** | 7,613.4 · 32.6 ms · 1.94 | **9,196.5 · 34.1 ms · 2.45** *(e2e 8,748.2)* | 11,410.8 · 32.3 ms · 2.88 |
| **C256** | **11,140.3 · 55.36 ms · 2.41** | 9,019.7 · 54.9 ms · 1.93 | **11,082.2 · 56.3 ms · 2.44** *(e2e 10,611.5)* | **13,319.0 · 55.0 ms · 2.86** |

## V2 Prefill speeds (`bench/prefill.py`, 1× 325 W Max-Q, NVFP4 KV)

| Workload | Throughput (tok/s) | Median TTFT |
|---|---:|---:|
| `1 × 1K` | 22,057 | 46.4 ms |
| `1 × 4K` | **24,909** | 164.4 ms |
| `1 × 16K` | **24,464** | 669.7 ms |
| `1 × 64K` | **24,091** | 2.72 s |
| `1 × 128K` | **23,486** | 5.58 s |
| `C1 × 8K` (agg) | **25,653** | 319.3 ms |
| `C4 × 8K` (agg) | **25,484** | 1.29 s |
| `C8 × 8K` (agg) | **25,444** | 2.58 s |

## Quick start (1× RTX PRO 6000, TP1)

```bash
# Recommended V2 recipe (auto-compiles qwen4_gdn_mtp_sm120.cu on first start):
./recipes/vllm-v2/serve.sh

# Or point MODEL directly at a local checkpoint directory:
MODEL=/path/to/Qwen4-35B-A3B-NVFP4 ./recipes/vllm-v2/serve.sh
```

Full V2 CUDA kernel architecture, 512-token prefix-cache boundary design, online MTP Block-FP8 details, and raw JSON results are in [`recipes/vllm-v2/README.md`](recipes/vllm-v2/README.md) (V1 baseline details remain in [`recipes/vllm-v1/README.md`](recipes/vllm-v1/README.md)).
