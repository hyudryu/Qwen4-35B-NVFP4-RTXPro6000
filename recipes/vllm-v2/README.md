# vLLM V2 — SM120 Lazy Rank-1 GDN + Online Block-FP8 MTP MoE Recipe for `nvidia/Qwen4-35B-A3B-NVFP4` (1× GPU, TP1)

Single-GPU (`TP=1`) V2 serving recipe for [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) on **1× NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB GDDR7) using `vllm/vllm-openai:qwen4` (`v0.1.dev26393+gf247de72b`).

Reaches **8,574.5 tok/s** 3-round median *(peak **8,602.7 tok/s**)* on 1,536-token production coding tasks (`bench/coding.py`) and **11,082.2 tok/s** steady coding (**11,140.3 tok/s** 3-workload mean) on `bench/step_matrix.py` on **ONE 325 W Max-Q GPU (`TP=1`)**.

---

## Why V1 Bottlenecked Below 8K tok/s (`C128` Kernel Profile)

Steady-state PyTorch CUDA profiling of V1 on 1× 325 W Max-Q GPU (`C128`, `36.85 ms/step` across 30 decode steps) exposed three dominant bottlenecks:

1. **GDN Speculative State Bandwidth (`29.55%` of total step time — `10.89 ms/step` at `C128`, `~21.8 ms/step` at `C256`):**
   - With `num_speculative_tokens: 2` (`T = 3` verified tokens per step), stock `gdn_decode_16bit_kernel<__nv_bfloat16, 2, true>` reads 1 `[32, 128, 128]` BF16 state matrix (`1.00 MiB`) and materializes **3 full `[32, 128, 128]` BF16 state matrices (`3.00 MiB`)** to GDDR7 DRAM for every request across all 30 GDN layers (`4.00 MiB/req/layer` = `15.36 GiB/step` at `C128`, `30.72 GiB/step` at `C256`), even though 2 of the 3 speculative branches are never chosen on the next step.
2. **Unquantized `1.61 GiB` BF16 MTP Routed Experts (`mtp.layers.0.mlp.experts`):**
   - `nvidia/Qwen4-35B-A3B-NVFP4`'s `hf_quant_config.json` excludes `"mtp*"`, leaving `mtp.layers.0.mlp.experts` (`[256, 1024, 2048]` + `[256, 2048, 512]`) unquantized in BF16 on legacy `Fused_Moe_Kernel_sm80<bfloat16>`.
   - *(Note: uncalibrated RTN NVFP4 on MTP experts has `16.2%` relative L2 error vs BF16 and reduces MTP draft acceptance from `~60%` to `~49%`; online `128×128` Block-FP8 matches the official FP8 drafter precision while still halving MTP MoE footprint and running on SM120 `HummingIndexedExperts` W8A16.)*
3. **512-Token Default CUDA Graph Ceiling:**
   - Default `max_cudagraph_capture_size=512` caps MTP `K=2` full CUDA graphs at `168` requests (`512 // 3`), dropping `C256` (`768` tokens/step) back to eager launch overhead.

---

## What's New in V2 (`recipes/vllm-v2/patch/`)

### 1. SM120 Lazy Rank-1 Speculative GDN MTP CUDA Kernel ([`qwen4_gdn_mtp_sm120.cu`](patch/qwen4_gdn_mtp_sm120.cu) + [`qwen_gdn_linear_attn.diff`](patch/diffs/qwen_gdn_linear_attn.diff))
- **Mathematical observation:** Each GDN token recurrence step is a scalar decay plus a **rank-1 outer product**:
  $$H_t = \alpha_t H_{t-1} + u_t k_t^\top, \quad u_t = \beta_t (v_t - H_{t-1} k_t), \quad o_t = H_t q_t$$
- Instead of writing `3 × 1.00 MiB` full matrices per request per layer, `qwen4_lazy_gdn_mtp_sm120_kernel` (`__launch_bounds__(256, 3)`, `80` registers, `0` bytes stack/spill, Programmatic Dependent Launch + `__stcs` streaming stores):
  1. Reconstructs the accepted source state in registers if the previous step picked a speculative slot (`t >= 1`) by applying at most `1..2` stored rank-1 deltas onto `base_slot` (`slot 0` of the previous step).
  2. Computes all `T = 3` token recurrences and fused SiLU-gated RMSNorm outputs in registers/SMEM (`V = 128` processed in two 64-row chunks to hold register pressure at 80 regs / 3 CTAs per SM).
  3. Materializes **only `t = 0` (`dst_0`)** as a full `[128, 128]` BF16 matrix (`1.00 MiB`), and writes **compact `2.3 KiB` lazy delta records** (`{magic=0x7FC151577FC24744, base_slot=dst_0, n_deltas=t, decays, k_1..t, u_1..t}`) to speculative slots `t = 1, 2` — cutting GDN DRAM writes **~3×** (`3.00 MiB -> 1.00 MiB` per request per layer).
- **Measured cold-L2 CUDA-Graph replay speedup (`T = 3`, 30 GDN layers on 1× 325 W Max-Q):**
  - `B = 32`: `106.46 -> 65.54 µs/layer` (**1.62×**, saves **+1.23 ms/step**)
  - `B = 64`: `198.66 -> 120.83 µs/layer` (**1.64×**, saves **+2.33 ms/step**)
  - `B = 128`: `389.12 -> 217.12 µs/layer` (**1.79×**, saves **+5.16 ms/step**)
  - `B = 256`: `769.06 -> 415.78 µs/layer` (**1.85×**, saves **+10.60 ms/step**)

### 2. Prefix-Cache 512-Token Boundary Lazy GDN Materializer ([`mamba_utils.diff`](patch/diffs/mamba_utils.diff))
- With `--enable-prefix-caching`, vLLM's `postprocess_mamba_fused_kernel` and `precopy_mamba_align_fused_kernel` snapshot temporal GDN state across 512-token block boundaries — including self-copying speculative `bt[src_col + bias]` onto `bt[dst_col]` (`base_slot`) when an accepted draft token lands on a multiple of 512.
- `_copy_mamba_state_block` in `mamba_utils.py` detects `QWEN4_LAZY_GDN_MAGIC` (`0x7FC151577FC24744`) and reconstructs the materialized `[32, 128, 128]` BF16 state across `_TEMPORAL_TILES = 16` CTAs (iterating rows `127 -> 0` for in-place safety), guaranteeing every prefix-cached checkpoint block is 100% materialized (`<= 0.00195` max diff = `1 ULP` vs reference) and preserving full `~60%` MTP acceptance across arbitrarily long generations.
- Non-MTP prefill/chunked-recurrent entry points (`gather_initial_states`, `fused_recurrent_gated_delta_rule_packed_decode`, `fused_sigmoid_gating_delta_rule_update`) also materialize any active lazy slots automatically via `qwen4_materialize_lazy_gdn_slots_kernel`.

### 3. Online `128×128` Block-FP8 Humming MTP MoE + FP8 Draft `lm_head` ([`mtp.diff`](patch/diffs/mtp.diff))
- `_Qwen4MtpOnlineQuantConfig` wraps `draft_quant_config` (`draft_lm_head_quantization: "fp8"` -> `CutlassFP8ScaledMMLinearKernel`) and quantizes `Qwen4ExpMTP`'s `RoutedExperts` at load time to `128×128` Block-FP8 (`_Sm120Fp8MtpMoEMethod` -> `HummingIndexedExperts [w=float8e4m3, a=none]`), halving MTP MoE bandwidth, freeing **+2.00 GiB** extra KV cache (`59.41 -> 61.41 GiB`), and retaining full BF16-equivalent MTP draft acceptance (`~60%`).

### 4. Full 1,024-Token CUDA Graphs + V1 SM120 Backbone Kernels
- `--max-num-seqs 512 --compilation-config '{"max_cudagraph_capture_size":1024}'` extends full decode CUDA graphs up to `336` concurrent MTP requests (`768` tokens at `C256` stays inside `decoder_replay_trim_threshold=768`).
- Retains all V1 SM120 kernels ([`hyperconnection.diff`](patch/diffs/hyperconnection.diff), [`low_latency_gemm.diff`](patch/diffs/low_latency_gemm.diff), [`deep_gemm_moe.diff`](patch/diffs/deep_gemm_moe.diff)).

---

## Benchmark Results (1× 325 W Max-Q GPU ONLY, `TP=1`)

- **7K-token needle check ([`needle_7k_humming.json`](results/maxq-325w-v2-2026-12-23/needle_7k_humming.json)):** `7,162` prompt tokens (`cached_tokens: 0`), exact passkey `"591427"` retrieved (`exact_match: true`).
- **Actual Coding Tasks (`bench/coding.py`, 1,536t, 3 rounds, [`coding_humming_c1_c256_summary.json`](results/maxq-325w-v2-2026-12-23/coding_humming_c1_c256_summary.json)):**
  - `C1`: **350.9 tok/s** *(peak 357.8)* · `352.8/u` · `63.8%` accept
  - `C4`: **982.2 tok/s** *(peak 990.5)* · `253.0/u` · `59.9%` accept
  - `C8`: **1,684.8 tok/s** *(peak 1,716.1)* · `221.5/u` · `59.9%` accept
  - `C16`: **2,627.8 tok/s** *(peak 2,651.9)* · `172.5/u` · `60.8%` accept (**+2.3%** vs V1)
  - `C32`: **4,175.2 tok/s** *(peak 4,203.7)* · `138.3/u` · `59.8%` accept (**+7.3%** vs V1)
  - `C64`: **5,680.6 tok/s** *(peak 5,703.0)* · `96.3/u` · `59.9%` accept (**+6.2%** vs V1)
  - `C128`: **7,038.4 tok/s** *(pooled 7,240.6, peak 7,689.5)* · `64.4/u` · `58.7%` accept (**+14.0%/u** vs V1)
  - `C256`: **8,574.5 tok/s** *(peak **8,602.7**)* · **38.1/u** · `57.9%` accept (**+11.4% agg / +19.1%/u** vs V1)
- **Step Matrix (`bench/step_matrix.py`, 1,024t, [`step_matrix_humming_1024.json`](results/maxq-325w-v2-2026-12-23/step_matrix_humming_1024.json)):**
  - `C32` Mean **4,981.7 tok/s** (`15.57 ms/step`, Coding **4,730.8**)
  - `C64` Mean **6,955.4 tok/s** (`22.37 ms/step`, Coding **6,736.4**, **+10.2%** vs V1)
  - `C128` Mean **9,406.9 tok/s** (`32.97 ms/step`, Coding **9,196.5**)
  - `C256` Mean **11,140.3 tok/s** (`55.36 ms/step`, Coding **11,082.2** steady / **10,611.5** e2e, Counting **13,319.0**)
- **Prefill (`bench/prefill.py`, [`prefill_humming.json`](results/maxq-325w-v2-2026-12-23/prefill_humming.json)):** `24,909 tok/s` (`1 × 4K`), `24,091 tok/s` (`1 × 64K`), `25,653 tok/s` (`C1 × 8K`), `25,444 tok/s` (`C8 × 8K`).

---

## Quick Start & Environment Knobs

```bash
# Default: 1x GPU (GPU_ID=0, TP=1), auto-compiles libqwen4_gdn_mtp_sm120.so into ~/.cache/vllm-qwen4-jit/qwen4_v2/
./recipes/vllm-v2/serve.sh

# Point at a pre-downloaded local checkpoint directory:
MODEL=/path/to/Qwen4-35B-A3B-NVFP4 ./recipes/vllm-v2/serve.sh
```

Optional runtime overrides:
- `VLLM_QWEN4_LAZY_GDN=1` (`0` disables the custom SM120 Lazy Rank-1 GDN kernel and falls back to `torch.ops._C.fused_gdn_decode_post_conv_mtp`).
- `VLLM_QWEN4_MTP_MOE_QUANT=fp8` (`fp8` default, `nvfp4` for online NVFP4 MTP MoE, `bf16`/`0` to keep unquantized BF16 MTP MoE).
- `DRAFT_LM_HEAD_QUANT=fp8` (`fp8` default, or `nvfp4`).
