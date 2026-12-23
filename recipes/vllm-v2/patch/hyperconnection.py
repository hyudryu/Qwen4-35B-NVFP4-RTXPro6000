# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — NVIDIA model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This NVIDIA variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu
from .ops.hc import (
    SM100_DOWN_MIN_M,
    BlockOutput,
    GatedSharedMoEOutput,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_sm100,
    hc_down_silu_sm100_supported,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_tcgen05_supported,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------

from vllm.triton_utils import tl as _tl, triton as _triton


@_triton.jit
def _hc_down_sm120_splitk_kernel(
    x_ptr, w_ptr, part_ptr,
    M,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    K: _tl.constexpr, N: _tl.constexpr,
    SPLIT_K: _tl.constexpr,
    BLOCK_M: _tl.constexpr, BLOCK_N: _tl.constexpr, BLOCK_K: _tl.constexpr,
    USE_PDL: _tl.constexpr,
):
    pid_m = _tl.program_id(0)
    pid_n = _tl.program_id(1)
    pid_k = _tl.program_id(2)

    rm = pid_m * BLOCK_M + _tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + _tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N

    k_per_split: _tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    rk = _tl.arange(0, BLOCK_K)

    if USE_PDL:
        _tl.extra.cuda.gdc_wait()

    acc = _tl.zeros((BLOCK_M, BLOCK_N), dtype=_tl.float32)
    for ko in range(0, k_per_split, BLOCK_K):
        k_idx = k_start + ko + rk
        a = _tl.load(x_ptr + rm[:, None] * stride_xm + k_idx[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
        b = _tl.load(w_ptr + rn[None, :] * stride_wn + k_idx[:, None] * stride_wk, mask=mask_n[None, :], other=0.0)
        acc = _tl.dot(a, b, acc)

    if USE_PDL:
        _tl.extra.cuda.gdc_launch_dependents()
    out_off = (pid_k * M + rm[:, None]) * N + rn[None, :]
    _tl.store(part_ptr + out_off, acc, mask=mask_m[:, None] & mask_n[None, :])


@_triton.jit
def _hc_down_sm120_reduce_silu_kernel(
    part_ptr, lr_ptr, inj_ptr,
    M,
    RANK: _tl.constexpr, HC: _tl.constexpr, N: _tl.constexpr,
    SPLIT_K: _tl.constexpr, BLOCK_N: _tl.constexpr,
    USE_PDL: _tl.constexpr,
):
    row = _tl.program_id(0)
    rn = _tl.arange(0, BLOCK_N)
    mask = rn < N
    if USE_PDL:
        _tl.extra.cuda.gdc_wait()
    acc = _tl.zeros((BLOCK_N,), dtype=_tl.float32)
    for sk in _tl.static_range(SPLIT_K):
        acc += _tl.load(part_ptr + (sk * M + row) * N + rn, mask=mask, other=0.0)
    val = acc.to(_tl.bfloat16)
    lr_mask = rn < RANK
    x = val.to(_tl.float32) / HC
    lr = (x * _tl.sigmoid(x)).to(_tl.bfloat16)
    if USE_PDL:
        _tl.extra.cuda.gdc_launch_dependents()
    _tl.store(lr_ptr + row * RANK + rn, lr, mask=lr_mask)
    inj_mask = (rn >= RANK) & (rn < RANK + HC)
    _tl.store(inj_ptr + row * HC + (rn - RANK), val, mask=inj_mask)


def _hc_down_silu_sm120_triton(
    xn: torch.Tensor, w_down: torch.Tensor, rank: int, hc: int
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = xn.shape
    N = rank + hc
    if M <= 16:
        split_k, bm, bn, bk = 32, 16, 64, 64
    elif M <= 24:
        split_k, bm, bn, bk = 32, 32, 64, 64
    elif M <= 32:
        split_k, bm, bn, bk = 32, 32, 32, 64
    elif M <= 64:
        split_k, bm, bn, bk = 16, 64, 64, 64
    else:
        split_k, bm, bn, bk = 32, 64, 32, 64
    part = torch.empty((split_k, M, N), device=xn.device, dtype=torch.float32)
    lr = torch.empty((M, rank), device=xn.device, dtype=xn.dtype)
    inj = torch.empty((M, hc), device=xn.device, dtype=xn.dtype)
    grid = (_triton.cdiv(M, bm), _triton.cdiv(N, bn), split_k)
    _hc_down_sm120_splitk_kernel[grid](
        xn, w_down, part, M,
        xn.stride(0), xn.stride(1), w_down.stride(0), w_down.stride(1),
        K=K, N=N, SPLIT_K=split_k, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        USE_PDL=True, num_warps=4, num_stages=3, launch_pdl=True,
    )
    _hc_down_sm120_reduce_silu_kernel[(M,)](
        part, lr, inj, M, RANK=rank, HC=hc, N=N,
        SPLIT_K=split_k, BLOCK_N=_triton.next_power_of_2(N),
        USE_PDL=True, num_warps=4, launch_pdl=True,
    )
    return lr, inj



@_triton.jit(do_not_specialize=["num_tokens"])
def _hc_up_sm120_triton_kernel(
    lowrank, weight, xn, output, num_tokens,
    stride_lowrank_m: _tl.constexpr, stride_lowrank_k: _tl.constexpr,
    stride_weight_n: _tl.constexpr, stride_weight_k: _tl.constexpr,
    stride_xn_m: _tl.constexpr, stride_xn_n: _tl.constexpr,
    HIDDEN: _tl.constexpr, RANK: _tl.constexpr, HC: _tl.constexpr,
    BLOCK_M: _tl.constexpr, BLOCK_N: _tl.constexpr, BLOCK_K: _tl.constexpr,
    USE_PDL: _tl.constexpr,
):
    GROUP_M: _tl.constexpr = 8
    tile = _tl.program_id(0)
    num_m = _tl.cdiv(num_tokens, BLOCK_M)
    num_h: _tl.constexpr = HIDDEN // (BLOCK_N // HC)
    first_m = tile // (GROUP_M * num_h) * GROUP_M
    group_m = _tl.minimum(num_m - first_m, GROUP_M)
    in_group = tile % (GROUP_M * num_h)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m

    rows = (tile_m * BLOCK_M + _tl.arange(0, BLOCK_M)).to(_tl.int64)
    cols = _tl.arange(0, BLOCK_N)
    features = tile_h * (BLOCK_N // HC) + cols % (BLOCK_N // HC)
    gate_cols = cols // (BLOCK_N // HC) * HIDDEN + features
    k = _tl.arange(0, BLOCK_K)
    if USE_PDL:
        _tl.extra.cuda.gdc_wait()
    acc = _tl.full((BLOCK_M, BLOCK_N), 0, _tl.float32)
    for block in range(RANK // BLOCK_K):
        offset = block * BLOCK_K + k
        a = _tl.load(lowrank + rows[:, None] * stride_lowrank_m + offset[None, :] * stride_lowrank_k,
                     rows[:, None] < num_tokens, other=0)
        w = _tl.load(weight + gate_cols[:, None] * stride_weight_n + offset[None, :] * stride_weight_k)
        acc = _tl.dot(a, _tl.trans(w), acc)

    gate = _tl.sigmoid(acc.to(output.dtype.element_ty).to(_tl.float32))
    x = _tl.load(xn + rows[:, None] * stride_xn_m + gate_cols[None, :] * stride_xn_n,
                 rows[:, None] < num_tokens, other=0).to(_tl.float32)
    gate = _tl.permute(_tl.reshape(gate, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    x = _tl.permute(_tl.reshape(x, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    g_even, g_odd = _tl.split(_tl.reshape(gate, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    x_even, x_odd = _tl.split(_tl.reshape(x, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    g0, g2 = _tl.split(g_even); g1, g3 = _tl.split(g_odd)
    x0, x2 = _tl.split(x_even); x1, x3 = _tl.split(x_odd)
    mixed = _tl.fma(g3, x3, _tl.fma(g2, x2, _tl.fma(g1, x1, g0 * x0))) / HC
    out_cols = tile_h * (BLOCK_N // HC) + _tl.arange(0, BLOCK_N // HC)
    if USE_PDL:
        _tl.extra.cuda.gdc_launch_dependents()
    _tl.store(output + rows[:, None] * HIDDEN + out_cols[None, :], mixed, rows[:, None] < num_tokens)


def _hc_up_gate_mix_sm120_triton(lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    M, D = xn.shape
    hidden, rank = D // 4, lowrank.shape[1]
    out = xn.new_empty(M, hidden)
    if M <= 64:
        bm, bn, bk, nw, ns = 32, 128, 32, 4, 4
    else:
        bm, bn, bk, nw, ns = 64, 128, 64, 8, 3
    grid = (_triton.cdiv(M, bm) * (D // bn),)
    _hc_up_sm120_triton_kernel[grid](
        lowrank, w_up, xn, out, M,
        *lowrank.stride(), *w_up.stride(), *xn.stride(),
        hidden, rank, 4, bm, bn, bk, True,
        num_warps=nw, num_stages=ns, launch_pdl=True,
    )
    return out


class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output, it fuses its
    residual combine with the RMSNorm. A missing injection selects unit-weight
    combine. Final mixers use `use_combine=False` and do not produce a new
    injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject).
    Eligible down+inject projections use the fused SiLU GEMM; other projections
    use their Linear module's GEMM dispatch.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows to ensure
        # good alignment and performant implementation chosen by CuBLAS heuristics.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
            weight = self.input_mix_weight_down_block_inject.weight
            self._use_hc_down_silu = (
                weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )
            self._use_hc_down_silu_sm100 = (
                not envs.VLLM_BATCH_INVARIANT
                and hc_down_silu_sm100_supported(weight, self.hc_lowrank, self.hc_count)
            )
        else:
            self._use_hc_down_silu_sm100 = False
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )
        w_up = self.input_mix_weight_up.weight
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        self._use_hc_up_gate_mix_small_m = not batch_invariant and (
            hc_up_gate_mix_small_m_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_tcgen05 = not batch_invariant and (
            hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_triton = not batch_invariant and (
            hc_up_gate_mix_triton_supported(w_up, self.hc_count)
        )
        self._sm100_down_min_m = SM100_DOWN_MIN_M.get(
            (self.hidden_size, self.hc_lowrank), 9
        )
        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(120)
        ):
            # CuTe DSL is imported only where the kernel can run.
            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

            # Covers M <= 64 on SM120 (and M <= 32 on SM90/SM100).
            hc_up_gate_mix_small_m.register_warmup(
                self.hidden_size,
                self.hc_lowrank,
                64 if current_platform.is_device_capability_family(120) else 32,
                w_up.dtype,
                # Processed-weight loading builds the model on meta.
                torch.accelerator.current_device_index(),
            )

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        num_tokens = xn.shape[0]
        use_sm100 = self._use_hc_down_silu_sm100 and isinstance(
            self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        )
        if use_sm100 and num_tokens >= self._sm100_down_min_m:
            return hc_down_silu_sm100(
                xn, self.input_mix_weight_down_block_inject.weight
            )
        sm120 = current_platform.is_device_capability_family(120)
        if (
            sm120
            and not envs.VLLM_BATCH_INVARIANT
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
            and xn.dtype == torch.bfloat16
            and xn.shape[1] % 2048 == 0
            and 4 <= num_tokens <= 64
        ):
            return _hc_down_silu_sm120_triton(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        cutedsl_max_m = (
            3 if sm120 else (self._sm100_down_min_m - 1 if use_sm100 else MAX_FUSED_M)
        )
        if (
            self._use_hc_down_silu
            and not envs.VLLM_BATCH_INVARIANT
            and 1 <= num_tokens <= cutedsl_max_m
        ):
            return hc_down_silu(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
        lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lowrank, self.hc_count), injection

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        """Up projection, sigmoid gate and gated mean over the HC streams."""
        num_tokens = xn.shape[0]
        w_up = self.input_mix_weight_up.weight
        # LoRA wraps the module after __init__; its delta must not be skipped.
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        sm100 = current_platform.is_device_capability_family(100)
        sm90 = current_platform.is_device_capability(90)
        sm120 = current_platform.is_device_capability_family(120)

        if not lora and sm100 and self._use_hc_up_gate_mix_tcgen05:
            if num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)

        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and sm120:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens >= 33:
                return _hc_up_gate_mix_sm120_triton(lowrank, xn, w_up)

        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection


    def ar_combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Fused TP2 PCIe P2P AllReduce + hc_combine_norm, then down+up mix."""
        from . import ar_hc_combine_norm

        if ar_hc_combine_norm.usable(
            prev_block_output, hidden_states, self.hc_norm.weight
        ):
            hidden_states, xn = ar_hc_combine_norm.run(
                prev_block_output,
                hidden_states,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
            )
            lowrank, injection = self._down_and_inject(xn)
            block_input = self._up_gate_mix(lowrank, xn)
            return hidden_states, block_input, injection

        from vllm.distributed import tensor_model_parallel_all_reduce

        if isinstance(prev_block_output, torch.Tensor):
            prev_block_output = tensor_model_parallel_all_reduce(prev_block_output)
        return self.combine_and_mix(hidden_states, prev_block_output, prev_injection)

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: BlockOutput,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GatedSharedMoEOutput",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
