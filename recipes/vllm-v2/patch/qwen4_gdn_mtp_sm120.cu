#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

static constexpr uint64_t QWEN4_LAZY_GDN_MAGIC = 0x7FC151577FC24744ULL;
static constexpr int kMaxLazyDeltas = 8;
static constexpr int kMaxTokens = 8;

struct __align__(16) LazyGdnHeader {
    uint64_t magic;
    int32_t base_slot;
    int32_t n_deltas;
    float decays[kMaxLazyDeltas];
};

template <bool kEnablePdl, bool kSigmoidGate>
__global__ __launch_bounds__(256, 3)
void qwen4_lazy_gdn_mtp_sm120_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    const bool A_log_is_bf16,
    const bool dt_bias_is_bf16,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ output_gate,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    const int64_t stride_qkv_row,
    const int64_t stride_a_row,
    const int64_t stride_b_row,
    const int64_t stride_state_slot,
    const int64_t stride_indices_row,
    const int32_t num_indices_per_row,
    const int64_t stride_gate_row,
    const float scale,
    const float norm_eps,
    const int32_t H,
    const int32_t HV,
    const int32_t force_full_write
) {
    const int i_n = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane_k = tid & 15;
    const int row_grp = tid >> 4;
    const int k_base = lane_k * 8;
    const int i_h = i_hv / (HV / H);

    const int32_t bos = cu_seqlens[i_n];
    const int32_t num_tokens = cu_seqlens[i_n + 1] - bos;
    if (num_tokens <= 0 || num_tokens > kMaxTokens) return;

    const int32_t accepted = num_accepted_tokens[i_n];
    int32_t src = 0;
    if (accepted > 0 && accepted <= num_indices_per_row) {
        src = state_indices[i_n * stride_indices_row + (accepted - 1)];
    }

    if (src <= 0) {
        if constexpr (kEnablePdl) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
        for (int t = 0; t < num_tokens; ++t) {
            if (tid < 128) out[((int64_t)(bos + t) * HV + i_hv) * 128 + tid] = __float2bfloat16(0.0f);
        }
        return;
    }

    float neg_A = A_log_is_bf16
        ? -expf(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(A_log_ptr)[i_hv]))
        : -expf(A_log_ptr[i_hv]);
    float bias = dt_bias_is_bf16
        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr)[i_hv])
        : dt_bias_ptr[i_hv];

    const int64_t head_off = (int64_t)i_hv * (128 * 128);
    const __nv_bfloat16* src_head = state + (int64_t)src * stride_state_slot + head_off;

    __shared__ int32_t s_base_slot;
    __shared__ int32_t s_n_deltas;
    __shared__ float s_pre_decays[kMaxLazyDeltas];
    __shared__ float s_pre_k[kMaxLazyDeltas][128];
    __shared__ float s_pre_u[kMaxLazyDeltas][128];

    __shared__ float s_tok_q[kMaxTokens][128];
    __shared__ float s_tok_k[kMaxTokens][128];
    __shared__ float s_tok_v[kMaxTokens][128];
    __shared__ float s_tok_decay[kMaxTokens];
    __shared__ float s_tok_beta[kMaxTokens];
    __shared__ float s_new_u[kMaxTokens][128];
    __shared__ float s_o[kMaxTokens][128];
    __shared__ float s_warp_sq[4];

    if (tid == 0) {
        const LazyGdnHeader* hdr = reinterpret_cast<const LazyGdnHeader*>(src_head);
        if (hdr->magic == QWEN4_LAZY_GDN_MAGIC && hdr->base_slot > 0 && hdr->n_deltas > 0 && hdr->n_deltas <= kMaxLazyDeltas) {
            s_base_slot = hdr->base_slot;
            s_n_deltas = hdr->n_deltas;
            #pragma unroll
            for (int d = 0; d < kMaxLazyDeltas; ++d) {
                s_pre_decays[d] = (d < hdr->n_deltas) ? hdr->decays[d] : 1.0f;
            }
        } else {
            s_base_slot = src;
            s_n_deltas = 0;
        }
    }
    __syncthreads();

    const int32_t base_slot = s_base_slot;
    const int32_t n_pre = s_n_deltas;
    const uint8_t* src_bytes = reinterpret_cast<const uint8_t*>(src_head);
    for (int d = 0; d < n_pre; ++d) {
        const float* kd_ptr = reinterpret_cast<const float*>(src_bytes + 256 + d * 1024);
        if (tid < 128) s_pre_k[d][tid] = kd_ptr[tid];
        else s_pre_u[d][tid - 128] = kd_ptr[128 + (tid - 128)];
    }

    // Load FIRST half of base_head (rows 0..63) BEFORE PDL wait!
    const __nv_bfloat16* base_head = state + (int64_t)base_slot * stride_state_slot + head_off;
    float h0[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int v_row = r * 16 + row_grp;
        const uint4 packed = reinterpret_cast<const uint4*>(base_head + v_row * 128 + k_base)[0];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(b2[j]);
            h0[r][2 * j] = f2.x; h0[r][2 * j + 1] = f2.y;
        }
    }

    if constexpr (kEnablePdl) {
        cudaGridDependencySynchronize();
    }

    // Precompute normalized q_t, k_t, v_t, decay_t, beta_t once into SMEM for all t = 0..num_tokens-1!
    for (int t = 0; t < num_tokens; ++t) {
        const int64_t row = bos + t;
        const __nv_bfloat16* qkv_row = mixed_qkv + row * stride_qkv_row;
        if (row_grp == 0) {
            // Threads 0..15 normalize q_t
            float qt[8];
            const uint4 qp = reinterpret_cast<const uint4*>(qkv_row + i_h * 128 + k_base)[0];
            const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&qp);
            float q_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 qf = __bfloat1622float2(qb2[j]);
                qt[2*j] = qf.x; qt[2*j+1] = qf.y;
                q_sq += qf.x * qf.x + qf.y * qf.y;
            }
            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) q_sq += __shfl_xor_sync(0x0000ffff, q_sq, mask);
            float q_inv = rsqrtf(q_sq + 1e-6f) * scale;
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_tok_q[t][k_base + j] = qt[j] * q_inv;
        } else if (row_grp == 1) {
            // Threads 16..31 normalize k_t
            float kt[8];
            const uint4 kp = reinterpret_cast<const uint4*>(qkv_row + (H + i_h) * 128 + k_base)[0];
            const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kp);
            float k_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 kf = __bfloat1622float2(kb2[j]);
                kt[2*j] = kf.x; kt[2*j+1] = kf.y;
                k_sq += kf.x * kf.x + kf.y * kf.y;
            }
            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) k_sq += __shfl_xor_sync(0xffff0000, k_sq, mask);
            float k_inv = rsqrtf(k_sq + 1e-6f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_tok_k[t][k_base + j] = kt[j] * k_inv;
        } else if (tid >= 128) {
            const int v_idx = tid - 128;
            s_tok_v[t][v_idx] = __bfloat162float(qkv_row[2 * H * 128 + i_hv * 128 + v_idx]);
        }
        if (tid == 32 + t) {
            const float x_a = __bfloat162float(a_ptr[row * stride_a_row + i_hv]) + bias;
            const float sp = (x_a <= 20.0f) ? log1pf(expf(x_a)) : x_a;
            s_tok_decay[t] = expf(neg_A * sp);
            const float b_raw = __bfloat162float(b_ptr[row * stride_b_row + i_hv]);
            s_tok_beta[t] = 1.0f / (1.0f + expf(-b_raw));
        }
    }
    __syncthreads();

    const int32_t dst_0 = state_indices[i_n * stride_indices_row + 0];

    // Process V in 2 chunks of 64 rows (chunk 0 already in h0[4][8]!) -> cuts reg pressure to <=72 regs (3 CTAs/SM!)
    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int v_off = chunk * 64;
        if (chunk == 1) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int v_row = v_off + r * 16 + row_grp;
                const uint4 packed = reinterpret_cast<const uint4*>(base_head + v_row * 128 + k_base)[0];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(b2[j]);
                    h0[r][2 * j] = f2.x; h0[r][2 * j + 1] = f2.y;
                }
            }
        }

        // Apply pre-deltas in registers
        for (int d = 0; d < n_pre; ++d) {
            const float dec = s_pre_decays[d];
            float kd[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) kd[j] = s_pre_k[d][k_base + j];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float uv = s_pre_u[d][v_off + r * 16 + row_grp];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0[r][j] = __bfloat162float(__float2bfloat16(dec * h0[r][j] + uv * kd[j]));
                }
            }
        }

        // Run all tokens t = 0..num_tokens-1 for this 64-row V chunk!
        for (int t = 0; t < num_tokens; ++t) {
            const float decay = s_tok_decay[t];
            const float beta = s_tok_beta[t];
            float qt[8], kt[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qt[j] = s_tok_q[t][k_base + j];
                kt[j] = s_tok_k[t][k_base + j];
            }

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int v_row = v_off + r * 16 + row_grp;
                float hk = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0[r][j] *= decay;
                    hk += h0[r][j] * kt[j];
                }
                #pragma unroll
                for (int mask = 8; mask >= 1; mask >>= 1) hk += __shfl_xor_sync(0xffffffff, hk, mask);
                const float u_val = (s_tok_v[t][v_row] - hk) * beta;
                if (lane_k == 0 && t >= 1) s_new_u[t][v_row] = u_val;

                float hq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0[r][j] += u_val * kt[j];
                    hq += h0[r][j] * qt[j];
                }
                #pragma unroll
                for (int mask = 8; mask >= 1; mask >>= 1) hq += __shfl_xor_sync(0xffffffff, hq, mask);
                if (lane_k == 0) s_o[t][v_row] = __bfloat162float(__float2bfloat16(hq));
            }

            const int32_t dst = (t < num_indices_per_row) ? state_indices[i_n * stride_indices_row + t] : 0;
            const bool can_lazy = (!force_full_write) && (t >= 1) && (t <= kMaxLazyDeltas) && (dst_0 > 0) && (dst != dst_0);
            if (dst > 0 && !can_lazy) {
                __nv_bfloat16* dst_head = state + (int64_t)dst * stride_state_slot + head_off;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int v_row = v_off + r * 16 + row_grp;
                    uint4 packed;
                    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&packed);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        b2[j] = __floats2bfloat162_rn(h0[r][2 * j], h0[r][2 * j + 1]);
                    }
                    if (v_row == 0 && lane_k == 0 && *reinterpret_cast<uint64_t*>(&packed) == QWEN4_LAZY_GDN_MAGIC) {
                        reinterpret_cast<uint16_t*>(&packed)[0] ^= 1;
                    }
                    __stcs(reinterpret_cast<uint4*>(dst_head + v_row * 128 + k_base), packed);
                }
                if (t == 0 && !force_full_write) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) h0[r][j] = __bfloat162float(__float2bfloat16(h0[r][j]));
                    }
                }
            }
        }
    }
    __syncthreads();

    // Write lazy delta records for t >= 1 AND Gated RMSNorm outputs for all t = 0..num_tokens-1!
    const float nw_f = (tid < 128) ? __bfloat162float(norm_weight[tid]) : 0.0f;
    for (int t = 0; t < num_tokens; ++t) {
        const int64_t row = bos + t;
        if (tid < 128) {
            float val = s_o[t][tid];
            float sq = val * val;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, mask);
            if ((tid & 31) == 0) s_warp_sq[tid >> 5] = sq;
        }
        __syncthreads();
        const float rstd = rsqrtf((s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3]) * (1.0f / 128.0f) + norm_eps);
        if (tid < 128) {
            const float z_val = __bfloat162float(output_gate[row * stride_gate_row + i_hv * 128 + tid]);
            const float sig_z = 1.0f / (1.0f + expf(-z_val));
            const float gate = kSigmoidGate ? sig_z : (z_val * sig_z);
            out[(row * HV + i_hv) * 128 + tid] = __float2bfloat16(s_o[t][tid] * rstd * nw_f * gate);
        }

        const int32_t dst = (t < num_indices_per_row) ? state_indices[i_n * stride_indices_row + t] : 0;
        const bool can_lazy = (!force_full_write) && (t >= 1) && (t <= kMaxLazyDeltas) && (dst_0 > 0) && (dst != dst_0);
        if (dst > 0 && can_lazy) {
            uint8_t* dst_bytes = reinterpret_cast<uint8_t*>(state + (int64_t)dst * stride_state_slot + head_off);
            for (int d = 1; d <= t; ++d) {
                float* cur_k = reinterpret_cast<float*>(dst_bytes + 256 + (d - 1) * 1024);
                if (tid < 128) cur_k[tid] = s_tok_k[d][tid];
                else cur_k[128 + (tid - 128)] = s_new_u[d][tid - 128];
            }
            if (tid == 0) {
                LazyGdnHeader hdr;
                hdr.magic = QWEN4_LAZY_GDN_MAGIC;
                hdr.base_slot = dst_0;
                hdr.n_deltas = t;
                #pragma unroll
                for (int d = 0; d < kMaxLazyDeltas; ++d) hdr.decays[d] = (d < t) ? s_tok_decay[d + 1] : 1.0f;
                *reinterpret_cast<LazyGdnHeader*>(dst_bytes) = hdr;
            }
        }
        __syncthreads();
    }

    if constexpr (kEnablePdl) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

extern "C" int launch_qwen4_lazy_gdn_mtp_sm120(
    const void* mixed_qkv, const void* a_ptr, const void* b_ptr,
    const void* A_log_ptr, const void* dt_bias_ptr, int A_log_is_bf16, int dt_bias_is_bf16,
    const void* state_indices, const void* cu_seqlens, const void* num_accepted_tokens,
    void* state, const void* output_gate, const void* norm_weight, void* out,
    int64_t stride_qkv_row, int64_t stride_a_row, int64_t stride_b_row, int64_t stride_state_slot,
    int64_t stride_indices_row, int32_t num_indices_per_row, int64_t stride_gate_row,
    float scale, float norm_eps, int32_t num_requests, int32_t H, int32_t HV,
    int32_t is_sigmoid_gate, int32_t enable_pdl, int32_t force_full_write, cudaStream_t stream
) {
    if (num_requests <= 0) return 0;
    dim3 grid(num_requests, HV);
    dim3 block(256);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = enable_pdl ? attr : nullptr;
    cfg.numAttrs = enable_pdl ? 1 : 0;
    if (enable_pdl) {
        auto fn = is_sigmoid_gate ? qwen4_lazy_gdn_mtp_sm120_kernel<true, true> : qwen4_lazy_gdn_mtp_sm120_kernel<true, false>;
        return (int)cudaLaunchKernelEx(&cfg, fn,
            (const __nv_bfloat16*)mixed_qkv, (const __nv_bfloat16*)a_ptr, (const __nv_bfloat16*)b_ptr,
            (const float*)A_log_ptr, (const float*)dt_bias_ptr, (bool)A_log_is_bf16, (bool)dt_bias_is_bf16,
            (const int32_t*)state_indices, (const int32_t*)cu_seqlens, (const int32_t*)num_accepted_tokens,
            (__nv_bfloat16*)state, (const __nv_bfloat16*)output_gate, (const __nv_bfloat16*)norm_weight,
            (__nv_bfloat16*)out, stride_qkv_row, stride_a_row, stride_b_row, stride_state_slot,
            stride_indices_row, num_indices_per_row, stride_gate_row, scale, norm_eps, H, HV, force_full_write);
    } else {
        auto fn = is_sigmoid_gate ? qwen4_lazy_gdn_mtp_sm120_kernel<false, true> : qwen4_lazy_gdn_mtp_sm120_kernel<false, false>;
        return (int)cudaLaunchKernelEx(&cfg, fn,
            (const __nv_bfloat16*)mixed_qkv, (const __nv_bfloat16*)a_ptr, (const __nv_bfloat16*)b_ptr,
            (const float*)A_log_ptr, (const float*)dt_bias_ptr, (bool)A_log_is_bf16, (bool)dt_bias_is_bf16,
            (const int32_t*)state_indices, (const int32_t*)cu_seqlens, (const int32_t*)num_accepted_tokens,
            (__nv_bfloat16*)state, (const __nv_bfloat16*)output_gate, (const __nv_bfloat16*)norm_weight,
            (__nv_bfloat16*)out, stride_qkv_row, stride_a_row, stride_b_row, stride_state_slot,
            stride_indices_row, num_indices_per_row, stride_gate_row, scale, norm_eps, H, HV, force_full_write);
    }
}

__global__ void qwen4_materialize_lazy_gdn_slots_kernel(
    __nv_bfloat16* __restrict__ state,
    const int32_t* __restrict__ slot_indices,
    const int64_t stride_state_slot,
    const int32_t HV
) {
    const int i_idx = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int32_t slot = slot_indices[i_idx];
    if (slot <= 0) return;

    const int64_t head_off = (int64_t)i_hv * (128 * 128);
    __nv_bfloat16* dst_head = state + (int64_t)slot * stride_state_slot + head_off;
    const LazyGdnHeader* hdr = reinterpret_cast<const LazyGdnHeader*>(dst_head);
    if (hdr->magic != QWEN4_LAZY_GDN_MAGIC) return;

    const int32_t base_slot = hdr->base_slot;
    const int32_t n_deltas = hdr->n_deltas;
    if (base_slot <= 0 || n_deltas <= 0 || n_deltas > kMaxLazyDeltas) return;

    __shared__ float s_dec[kMaxLazyDeltas];
    __shared__ float s_k[kMaxLazyDeltas][128];
    __shared__ float s_u[kMaxLazyDeltas][128];
    if (tid < kMaxLazyDeltas) s_dec[tid] = hdr->decays[tid];
    const uint8_t* src_bytes = reinterpret_cast<const uint8_t*>(dst_head);
    for (int d = 0; d < n_deltas; ++d) {
        const float* kd_ptr = reinterpret_cast<const float*>(src_bytes + 256 + d * 1024);
        if (tid < 128) s_k[d][tid] = kd_ptr[tid];
        else s_u[d][tid - 128] = kd_ptr[128 + (tid - 128)];
    }
    __syncthreads();

    const int lane_k = tid & 15;
    const int row_grp = tid >> 4;
    const int k_base = lane_k * 8;
    const __nv_bfloat16* base_head = state + (int64_t)base_slot * stride_state_slot + head_off;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v_row = r * 16 + row_grp;
        const uint4 packed = reinterpret_cast<const uint4*>(base_head + v_row * 128 + k_base)[0];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
        float hr[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(b2[j]);
            hr[2 * j] = f2.x; hr[2 * j + 1] = f2.y;
        }
        for (int d = 0; d < n_deltas; ++d) {
            const float dec = s_dec[d];
            const float uv = s_u[d][v_row];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                hr[j] = __bfloat162float(__float2bfloat16(dec * hr[j] + uv * s_k[d][k_base + j]));
            }
        }
        uint4 out_p;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_p);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(hr[2 * j], hr[2 * j + 1]);
        }
        if (v_row == 0 && lane_k == 0 && *reinterpret_cast<uint64_t*>(&out_p) == QWEN4_LAZY_GDN_MAGIC) {
            reinterpret_cast<uint16_t*>(&out_p)[0] ^= 1;
        }
        reinterpret_cast<uint4*>(dst_head + v_row * 128 + k_base)[0] = out_p;
    }
}

extern "C" int launch_qwen4_materialize_lazy_gdn_slots(
    void* state,
    const void* slot_indices,
    int64_t stride_state_slot,
    int32_t num_slots_to_check,
    int32_t HV,
    cudaStream_t stream
) {
    if (num_slots_to_check <= 0) return 0;
    dim3 grid(num_slots_to_check, HV);
    dim3 block(256);
    qwen4_materialize_lazy_gdn_slots_kernel<<<grid, block, 0, stream>>>(
        (__nv_bfloat16*)state, (const int32_t*)slot_indices, stride_state_slot, HV
    );
    return (int)cudaGetLastError();
}
