# vLLM V1 — SM120 Fused Kernel Recipe for `nvidia/Qwen4-35B-A3B-NVFP4` (1× GPU, TP1)

Single-GPU (`TP=1`) serving recipe for [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB GDDR7) using `vllm/vllm-openai:qwen4` (`v0.1.dev26393+gf247de72b`).

## Checkpoint Quantization Layout (`hf_quant_config.json`)

`nvidia/Qwen4-35B-A3B-NVFP4` uses NVIDIA ModelOpt `MIXED_PRECISION`:
- **Routed MoE experts (`layers.0..39.mlp.experts`):** **NVFP4** (`group_size=16`, 4-bit weights, total GPU weight footprint **25.18 GiB** vs ~45.5 GiB for FP8).
- **PLE / Engram (`layers.1.ple...ngram_embedding`):** **FP8**, RAM-pinned (zero VRAM cost).
- **Dense backbone, HyperConnections, GDN/QSA attention, shared experts, MTP, and target `lm_head`:** **BF16** — meaning all SM120 fused kernels from [`Qwen4-35B-FP8-RTXPro6000` V2](https://github.com/hyudryu/Qwen4-35B-FP8-RTXPro6000/tree/main/recipes/vllm-v2) apply directly without modification.

## SM120 Fused Kernels & Runtime Optimizations

1. **SM120 Split-K PDL Triton `hc_down_silu` ([`hyperconnection.diff`](patch/diffs/hyperconnection.diff)):**
   - Routes `4 <= M <= 64` to a tuned SM120 Split-K PDL Triton kernel (`3.65–5.83 µs`), avoiding the SM100 CuTe-DSL MMA regression on SM120 (`M=24: 10.66 µs`, `M=48: 14.91 µs`), while keeping CuTe-DSL FMA for `M <= 3` and cuBLAS+SiLU for `M > 64`.
2. **SM120 PDL `hc_up_gate_mix_triton` ([`hyperconnection.diff`](patch/diffs/hyperconnection.diff)):**
   - Lowers SM120 Triton crossover to `M >= 33` with SM120-tuned PDL tiles (`bm=32, bn=128, bk=32` for `33 <= M <= 64`; `bm=64, bn=128, bk=64, nw=8` for `M > 64`).
3. **SM120 `shared_expert_gate` `(1, 2048)` PDL Triton `gemv_n1` + `gdn_qkvz` Cliff Padding ([`low_latency_gemm.diff`](patch/diffs/low_latency_gemm.diff)):**
   - Replaces `16.5 µs` cuBLAS `gemvx` across 40 layers with a 1-block PDL Triton GEMV (`0.93–1.28 µs`, `0.000000` exact).
   - Pads SM120 cuBLAS tile cliffs on `gdn_qkvz` (`(12288, 2048)` `65..127 -> 128`).
4. **Active-Row DeepGEMM SiLU+Quant ([`deep_gemm_moe.diff`](patch/diffs/deep_gemm_moe.diff)):**
   - Skips padded zero rows in MoE activation prep.
5. **16-bit GDN SSM State + Lossless NVFP4 Draft `lm_head`:**
   - `--mamba-ssm-cache-dtype bfloat16`: halves GDN MTP state bandwidth while keeping the in-kernel recurrence in FP32.
   - `draft_lm_head_quantization: "nvfp4"` in `--speculative-config`: shrinks the 2× MTP draft `lm_head` calls while keeping the target `lm_head` in full BF16 (lossless under rejection sampling).

## Correctness Verification

- **7K-token needle retrieval:** Exact needle (`591427`) retrieved verbatim on both `--moe-backend humming` (W4A16) and `--moe-backend flashinfer_cutlass` (W4A4) with NVFP4 KV + BF16 SSM cache + NVFP4 draft `lm_head`.

## Raw Benchmark Artifacts

All 1-GPU (325 W Max-Q) raw benchmark outputs are saved in [`results/maxq-325w-2026-12-22/`](results/maxq-325w-2026-12-22/):
- `step_matrix_humming_1024.json` — full `C1, C2, C4, C8, C16, C32, C64` @ 1,024 out tokens (`Humming W4A16`)
- `step_matrix_humming_512.json` & `step_matrix_flashinfer_512.json` — head-to-head `Humming W4A16` vs `FlashInfer W4A4` @ 512 out tokens
- `coding_humming_c1_c8.json` & `coding_humming_c16_c32.json` — `bench/coding.py` 1,536t (`C1, C4, C8, C16, C32`)
- `prefill_humming.json` — `bench/prefill.py` (`1K–128K` single + `C1, C4, C8 × 8K`)

## Quick Start

```bash
# Default: 1x RTX PRO 6000, Humming W4A16 (best C1-C32 latency & throughput)
./recipes/vllm-v1/serve.sh

# Optional: FlashInfer W4A4 (best at C64+ high concurrency)
MOE_BACKEND=flashinfer_cutlass ./recipes/vllm-v1/serve.sh
```
