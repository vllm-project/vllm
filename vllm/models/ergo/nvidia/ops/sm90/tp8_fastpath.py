# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 Pure TP8 fast path for Ergo MoE (`self.tp_experts=True`).

Eliminates the major Pure TP8 MoE tail bottlenecks on 8xH200:
  - `ERGO_TP8_SHARED_OVERLAP=1`: Overlap `shared_expert(x)` on `aux_stream`
    while routed experts execute on the main stream, syncing before pack.
  - `ERGO_TP8_ZEROCOPY_AR=1`: Pack routed + shared partials directly into
    `SymmMemCommunicator.buffer` and run `multimem_all_reduce_` in-place,
    removing redundant full-buffer HBM copies.
  - `ERGO_TP8_FUSED_FINALIZE_NORM=1`: Replace the serial post-expert finalize
    loop + separate `residual_norm` with:
      Stage 1 [(T, K+1)]: in-place BF16-rounded per-route & shared RMSNorm.
      Stage 2 [(T,)]:     fused weighted top-k sum + shared add + post_ffn_norm
                          + gated residual + next_norm (zero ffn_output HBM
                          round-trip, bit-compatible BF16 rounding boundaries).
  - `ERGO_TP8_SYM_FUSED_TAIL=1`: 1-launch SM90 CUDA fused tail replacing both
    Stage 1 and Stage 2 Triton kernels.
  - `ERGO_TP8_DIRECT_SYMM_OUT=1`: Direct zero-copy routed/shared output into
    the SymmMem split buffer, skipping the route-packing kernel.
  - Handles `permuted_idx=None` (`ERGO_DIRECT_ROUTE_MAJOR=1`) cleanly in both
    pack and fallback paths.

All optimizations are individually env-gated and fail-closed to stock behavior.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


def tp8_shared_overlap_enabled() -> bool:
    raw = os.environ.get("ERGO_TP8_SHARED_OVERLAP")
    if raw is not None:
        return raw == "1"
    return os.environ.get("ERGO_TP8_FASTPATH") == "1"


def tp8_zerocopy_ar_enabled() -> bool:
    return (
        os.environ.get("ERGO_TP8_FASTPATH") == "1"
        or os.environ.get("ERGO_TP8_ZEROCOPY_AR") == "1"
    )


def tp8_fused_finalize_norm_enabled() -> bool:
    return (
        os.environ.get("ERGO_TP8_FASTPATH") == "1"
        or os.environ.get("ERGO_TP8_FUSED_FINALIZE_NORM") == "1"
    )


def tp8_prefill_rs_ag_enabled() -> bool:
    return os.environ.get("ERGO_TP8_PREFILL_RS_AG", "0") == "1"


def tp8_direct_symm_out_enabled() -> bool:
    return (
        os.environ.get("ERGO_TP8_DIRECT_SYMM_OUT", "0") == "1"
        and os.environ.get("ERGO_TP8_SYM_FUSED_TAIL", "0") == "1"
        and os.environ.get("ERGO_DIRECT_ROUTE_MAJOR", "0") == "1"
        and os.environ.get("ERGO_TP8_MCAST_FINALIZE", "0") != "1"
    )


def _direct_symm_max_t() -> int:
    try:
        return min(512, max(1, int(os.environ.get("ERGO_TP8_DIRECT_SYMM_MAX_T", "64"))))
    except ValueError:
        return 64


_DIRECT_W2_OUT: torch.Tensor | None = None
_DIRECT_SYMM_LOGGED: bool = False
_PREQUANT_FP8: (
    tuple[int, tuple[int, ...], torch.device, torch.Tensor, torch.Tensor, bool] | None
) = None
_PREQUANT_FP8_LOGGED: bool = False


def set_prequant_fp8(
    src: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    use_ue8m0: bool = False,
) -> None:
    """Register a block-128 FP8 quantization produced in-register by the
    preceding attention Lamport boundary so MoE `_quantize_input` skips
    `per_token_group_quant_fp8` (CUDA-graph-safe static pointer match)."""
    global _PREQUANT_FP8
    _PREQUANT_FP8 = (
        int(src.data_ptr()),
        tuple(src.shape),
        src.device,
        q,
        scale,
        bool(use_ue8m0),
    )


def clear_prequant_fp8() -> None:
    global _PREQUANT_FP8
    _PREQUANT_FP8 = None


def consume_prequant_fp8(
    a1: torch.Tensor,
    quant_config,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return pre-computed `(a1q, a1q_scale)` if and only if `a1` and
    `quant_config` match the exact block-128 FP8 schema emitted by Lamport."""
    global _PREQUANT_FP8, _PREQUANT_FP8_LOGGED
    entry = _PREQUANT_FP8
    if entry is None:
        return None
    _PREQUANT_FP8 = None
    ptr, shape, dev, q, scale, use_ue8m0 = entry
    if (
        int(a1.data_ptr()) != ptr
        or tuple(a1.shape) != shape
        or a1.device != dev
        or not a1.is_contiguous()
    ):
        return None
    if (
        getattr(quant_config, "quant_dtype", None) != torch.float8_e4m3fn
        or getattr(quant_config, "per_act_token_quant", True)
        or getattr(quant_config, "use_nvfp4_w4a4", False)
        or getattr(quant_config, "a1_scale", None) is not None
        or getattr(quant_config, "is_scale_transposed", False)
    ):
        return None
    block_shape = getattr(quant_config, "block_shape", None)
    if block_shape is None or len(block_shape) != 2 or int(block_shape[1]) != 128:
        return None
    if not _PREQUANT_FP8_LOGGED:
        _PREQUANT_FP8_LOGGED = True
        logger.info(
            "ERGO_SM90_LAMPORT_FUSED_FP8_QUANT LIVE (shape=%s, ue8m0=%s)",
            repr(shape),
            use_ue8m0,
        )
    return q, scale


def set_direct_w2_out(buf: torch.Tensor | None) -> None:
    global _DIRECT_W2_OUT
    _DIRECT_W2_OUT = buf


def clear_direct_w2_out() -> None:
    global _DIRECT_W2_OUT
    _DIRECT_W2_OUT = None


def consume_direct_w2_out(
    rows: int, hidden_size: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor | None:
    global _DIRECT_W2_OUT
    buf = _DIRECT_W2_OUT
    _DIRECT_W2_OUT = None
    if (
        buf is not None
        and buf.shape == (rows, hidden_size)
        and buf.dtype == dtype
        and buf.device == device
        and buf.is_contiguous()
    ):
        return buf
    return None


def tp8_direct_symm_buffers(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return disjoint `(symm_routed [T*8, H], symm_shared [T, H])` views
    directly into the SymmMem buffer so W2 and `shared_expert.down_proj` write
    directly into NVLink SymmMem, eliminating `_pack_routes_to_buf_kernel`."""
    if not tp8_direct_symm_out_enabled():
        return None
    if top_k != 8 or hidden_size != 8192 or dtype != torch.bfloat16:
        return None
    if num_tokens < 1 or num_tokens > _direct_symm_max_t():
        return None
    if tp8_prefill_rs_ag_enabled() and num_tokens >= _prefill_rs_min_t():
        return None
    symm_comm, _ = get_eligible_symm_mem_comm(num_tokens, top_k, hidden_size, dtype)
    if symm_comm is None:
        return None
    buf = symm_comm.buffer
    if buf.data_ptr() % 32 != 0:
        return None
    routed_elems = num_tokens * top_k * hidden_size
    total_elems = (top_k + 1) * num_tokens * hidden_size
    symm_routed = buf[:routed_elems].view(num_tokens * top_k, hidden_size)
    symm_shared = buf[routed_elems:total_elems].view(num_tokens, hidden_size)
    return symm_routed, symm_shared


def _prefill_rs_min_t() -> int:
    try:
        return max(8, int(os.environ.get("ERGO_TP8_PREFILL_RS_MIN_T", "128")))
    except ValueError:
        return 128


def _prefill_rs_chunk_t(tp_size: int) -> int:
    try:
        raw = int(os.environ.get("ERGO_TP8_PREFILL_RS_CHUNK_T", "4096"))
    except ValueError:
        raw = 4096
    return max(tp_size, (raw // tp_size) * tp_size)


@triton.jit
def _pack_routes_to_buf_kernel(
    rows_ptr,
    idx_ptr,
    shared_ptr,
    out_ptr,
    num_tokens,
    K,
    H,
    idx_stride_t,
    HAS_IDX: tl.constexpr,
    HAS_TOPK_IDS: tl.constexpr,
    LAYOUT_TKH: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Pack routed [T*K, H] + shared [T, H] directly into a target buffer.

    LAYOUT_TKH=True  -> [T_pad, K + 1, H] (contiguous per token; used by fused
                        finalize+norm and prefill RS+AG; rows with t >= num_tokens
                        are zeroed).
    LAYOUT_TKH=False -> [K + 1, T, H] (contiguous shared slice at [K]; standalone
                        zero-copy all-reduce).
    When HAS_IDX=False and HAS_TOPK_IDS=True, idx_ptr carries topk_ids [T, K]
    and masks out padding routes (topk_ids < 0) without needing arange+masked_fill.
    """
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    mask = offs < H
    in_bounds = t < num_tokens
    if k < K:
        if HAS_IDX:
            row = tl.load(idx_ptr + t * idx_stride_t + k, mask=in_bounds, other=-1).to(
                tl.int64
            )
            valid = in_bounds & (row >= 0)
            safe_row = tl.where(valid, row, 0)
            x = tl.load(rows_ptr + safe_row * H + offs, mask=mask & valid, other=0.0)
        elif HAS_TOPK_IDS:
            eid = tl.load(idx_ptr + t * idx_stride_t + k, mask=in_bounds, other=-1).to(
                tl.int64
            )
            valid = in_bounds & (eid >= 0)
            safe_row = tl.where(valid, t * K + k, 0)
            x = tl.load(rows_ptr + safe_row * H + offs, mask=mask & valid, other=0.0)
        else:
            row = tl.where(in_bounds, t * K + k, 0)
            x = tl.load(rows_ptr + row * H + offs, mask=mask & in_bounds, other=0.0)
    else:
        safe_t = tl.where(in_bounds, t, 0)
        x = tl.load(shared_ptr + safe_t * H + offs, mask=mask & in_bounds, other=0.0)

    dst_row = t * (K + 1) + k if LAYOUT_TKH else k * num_tokens + t
    tl.store(out_ptr + dst_row * H + offs, x, mask=mask)


@triton.jit
def _tp8_local_finalize_branch_kernel(
    local_ptr,
    expert_norm_ptr,
    shared_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    branch_ptr,
    start_t,
    stride_ids,
    stride_tw,
    stride_w,
    H,
    eps,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass local finalize on rank's owned T_loc tokens [T_loc, K+1, H] ->
    [T_loc, H] BF16 branch = bf16(routed_sum + bf16(RMSNorm(shared) * scale)).

    Matches stock `fused_post_expert_finalize(..., round_routes=True)` followed
    by `_residual_norm_kernel`'s HAS_SHARED block bit-for-bit.
    """
    t_l = tl.program_id(0).to(tl.int64)
    t_g = start_t + t_l
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    mask = offs < H

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(K):
        slot = tl.load(topk_ids_ptr + t_g * stride_ids + k).to(tl.int64)
        valid = slot >= 0
        safe_slot = tl.where(valid, slot, 0)
        x = tl.load(
            local_ptr + (t_l * (K + 1) + k) * H + offs, mask=mask, other=0.0
        ).to(tl.float32)
        var = tl.sum(x * x, axis=0) / H
        w = tl.load(
            expert_norm_ptr + safe_slot * stride_w + offs,
            mask=mask & valid,
            other=0.0,
        ).to(tl.float32)
        y = tl.where(valid, x * tl.rsqrt(var + eps) * w, 0.0)
        y = y.to(branch_ptr.dtype.element_ty).to(tl.float32)
        tw = tl.load(topk_weights_ptr + t_g * stride_tw + k).to(tl.float32)
        acc += y * tw

    branch = acc.to(branch_ptr.dtype.element_ty).to(tl.float32)

    sh = tl.load(local_ptr + (t_l * (K + 1) + K) * H + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    sh_scale = tl.load(shared_scale_ptr + offs, mask=mask, other=0.0)
    sh_rms = tl.sqrt(tl.sum(sh * sh, axis=0) / H + eps)
    sh = (sh / sh_rms * sh_scale).to(tl.bfloat16).to(tl.float32)
    branch = (branch + sh).to(branch_ptr.dtype.element_ty)
    tl.store(branch_ptr + t_l * H + offs, branch, mask=mask)


@triton.jit
def _tp8_norm_routes_inplace_kernel(
    buf_ptr,
    expert_norm_ptr,
    shared_scale_ptr,
    topk_ids_ptr,
    stride_ids,
    stride_w,
    K,
    H,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Stage 1 [(T, K + 1)]: normalize every route row and the shared row
    in-place in symm_mem buffer [T, K + 1, H], preserving stock BF16 rounding."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    mask = offs < H
    row_ptr = buf_ptr + (t * (K + 1) + k) * H + offs
    x = tl.load(row_ptr, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    if k < K:
        slot = tl.load(topk_ids_ptr + t * stride_ids + k).to(tl.int64)
        valid = slot >= 0
        safe_slot = tl.where(valid, slot, 0)
        w = tl.load(
            expert_norm_ptr + safe_slot * stride_w + offs,
            mask=mask & valid,
            other=0.0,
        ).to(tl.float32)
        y = tl.where(valid, x * rstd * w, 0.0)
    else:
        w = tl.load(shared_scale_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
    tl.store(row_ptr, y.to(buf_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _tp8_combine_residual_norm_kernel(
    buf_ptr,
    tw_ptr,
    stride_twt,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    H,
    eps,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Stage 2 [(T,)]: weighted top-k sum of in-place normed BF16 routes in
    buf[t, 0..K-1, :] + normed shared buf[t, K, :] + post_ffn_norm + gated
    residual + next_norm, matching fused_post_expert_finalize + residual_norm."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    mask = offs < H
    base = buf_ptr + t * (K + 1) * H + offs

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(K):
        y = tl.load(base + k * H, mask=mask, other=0.0).to(tl.float32)
        tw = tl.load(tw_ptr + t * stride_twt + k).to(tl.float32)
        acc += y * tw

    # Match fused_post_expert_finalize BF16 output rounding + residual_norm add.
    branch = acc.to(tl.bfloat16).to(tl.float32)
    shared = tl.load(base + K * H, mask=mask, other=0.0).to(tl.float32)
    branch = (branch + shared).to(tl.bfloat16).to(tl.float32)

    post_weight = tl.load(post_weight_ptr + offs, mask=mask, other=0.0)
    rstd_b = tl.rsqrt(tl.sum(branch * branch, axis=0) / H + eps)
    branch = branch * rstd_b * post_weight

    res_offs = t * H + offs
    residual = tl.load(residual_ptr + res_offs, mask=mask, other=0.0)
    branch_coef = tl.load(branch_coef_ptr + offs, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + offs, mask=mask, other=0.0)
    residual = branch_coef * branch + residual_coef * residual
    tl.store(residual_out_ptr + res_offs, residual, mask=mask)

    next_weight = tl.load(next_weight_ptr + offs, mask=mask, other=0.0)
    rstd_r = tl.rsqrt(tl.sum(residual * residual, axis=0) / H + eps)
    tl.store(
        next_input_ptr + res_offs,
        (residual * rstd_r * next_weight).to(next_input_ptr.dtype.element_ty),
        mask=mask,
    )


def get_eligible_symm_mem_comm(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    dtype: torch.dtype,
):
    """Return (symm_mem_comm, use_multimem) if in-place SymmMem AR is eligible."""
    from vllm.distributed import get_tp_group

    tp_group = get_tp_group()
    dev_comm = getattr(tp_group, "device_communicator", None)
    symm_comm = getattr(dev_comm, "symm_mem_comm", None)
    if symm_comm is None or symm_comm.disabled:
        return None, False
    if dtype != symm_comm.dtype:
        return None, False
    total_bytes = (top_k + 1) * num_tokens * hidden_size * dtype.itemsize
    if total_bytes == 0 or total_bytes % 4 != 0 or total_bytes > symm_comm.max_size:
        return None, False
    if symm_comm.force_multimem is not None:
        use_multimem = bool(symm_comm.force_multimem)
    else:
        use_multimem = symm_comm.world_size in symm_comm._WORLD_SIZES_MULTIMEM.get(
            symm_comm.device_capability, ()
        )
    return symm_comm, use_multimem


def _inplace_symm_mem_allreduce(
    buf_1d: torch.Tensor, symm_comm, use_multimem: bool
) -> None:
    if use_multimem:
        torch.ops.symm_mem.multimem_all_reduce_(
            buf_1d, "sum", symm_comm.symm_mem_group.group_name
        )
    else:
        torch.ops.symm_mem.two_shot_all_reduce_(
            buf_1d, "sum", symm_comm.symm_mem_group.group_name
        )


def pack_routes_safe(
    rows: torch.Tensor,
    permuted_idx: torch.Tensor | None,
    shared: torch.Tensor,
    top_k: int,
    topk_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in replacement for ops.moe.pack_routes supporting permuted_idx=None."""
    num_tokens, hidden_size = shared.shape
    out = shared.new_empty(top_k + 1, num_tokens, hidden_size)
    if num_tokens:
        if permuted_idx is not None:
            use_idx = True
            use_ids = False
            idx_arg: torch.Tensor = permuted_idx
            idx_stride_t = permuted_idx.stride(0)
        elif topk_ids is not None:
            use_idx = False
            use_ids = True
            idx_arg = topk_ids
            idx_stride_t = topk_ids.stride(0)
        else:
            use_idx = False
            use_ids = False
            idx_arg = shared
            idx_stride_t = top_k
        _pack_routes_to_buf_kernel[(num_tokens, top_k + 1)](
            rows,
            idx_arg,
            shared,
            out,
            num_tokens,
            top_k,
            hidden_size,
            idx_stride_t,
            HAS_IDX=use_idx,
            HAS_TOPK_IDS=use_ids,
            LAYOUT_TKH=False,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return out


def tp8_zerocopy_ar_kth(
    routed: torch.Tensor,
    permuted_idx: torch.Tensor | None,
    shared: torch.Tensor,
    top_k: int,
    topk_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Standalone zero-copy all-reduce: pack into symm_mem.buffer as [K+1, T, H]
    and all-reduce in-place. Returns (routed_tkh_view, contiguous_shared) or None."""
    num_tokens, hidden_size = shared.shape
    if num_tokens == 0:
        return None
    symm_comm, use_multimem = get_eligible_symm_mem_comm(
        num_tokens, top_k, hidden_size, shared.dtype
    )
    if symm_comm is None:
        return None
    total_elems = (top_k + 1) * num_tokens * hidden_size
    buf_1d = symm_comm.buffer[:total_elems]
    if permuted_idx is not None:
        use_idx = True
        use_ids = False
        idx_arg: torch.Tensor = permuted_idx
        idx_stride_t = permuted_idx.stride(0)
    elif topk_ids is not None:
        use_idx = False
        use_ids = True
        idx_arg = topk_ids
        idx_stride_t = topk_ids.stride(0)
    else:
        use_idx = False
        use_ids = False
        idx_arg = shared
        idx_stride_t = top_k
    _pack_routes_to_buf_kernel[(num_tokens, top_k + 1)](
        routed,
        idx_arg,
        shared,
        buf_1d,
        num_tokens,
        top_k,
        hidden_size,
        idx_stride_t,
        HAS_IDX=use_idx,
        HAS_TOPK_IDS=use_ids,
        LAYOUT_TKH=False,
        BLOCK_H=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    _inplace_symm_mem_allreduce(buf_1d, symm_comm, use_multimem)
    rows = buf_1d.view(top_k + 1, num_tokens, hidden_size)
    return rows[:-1].transpose(0, 1), rows[-1]


def _tp8_prefill_rs_local_ag_residual_norm(
    routed: torch.Tensor,
    permuted_idx: torch.Tensor | None,
    shared: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    shared_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    block_h: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pure TP8 prefill collective reduction (ERGO_TP8_PREFILL_RS_AG=1).

    Replaces `[T, 9, H]` AllReduce (15.75*T*H NVLink wire bytes/GPU) with:
      1. ReduceScatter `[T_pad, 9, H]` -> `[T_loc, 9, H]` (7.875*T*H)
      2. Local single-pass per-route RMSNorm + top-k sum + shared RMSNorm + add
         on each rank's T_loc = T_pad/8 tokens -> `[T_loc, H]` (8x less HBM)
      3. AllGather `[T_loc, H]` -> `[T_pad, H]`[:T] (0.875*T*H)
      4. Local `residual_norm(branch, shared=None)`
    Total NVLink traffic: 8.75*T*H vs 15.75*T*H (1.80x / -44.4% fewer bytes),
    preserving exact stock BF16 rounding boundaries. Chunks large prefills at
    `ERGO_TP8_PREFILL_RS_CHUNK_T` (default 4096) to bound peak memory.
    """
    from vllm.distributed.parallel_state import get_tp_group

    from ..norm import residual_norm

    tp_group = get_tp_group()
    tp_size = tp_group.world_size
    if tp_size <= 1:
        return None
    tp_rank = tp_group.rank_in_group

    num_tokens, top_k = topk_ids.shape
    hidden_size = shared.shape[-1]
    use_idx = permuted_idx is not None
    chunk_cap = _prefill_rs_chunk_t(tp_size)

    def _run_rs_ag_slice(
        routed_s: torch.Tensor,
        idx_s: torch.Tensor,
        shared_s: torch.Tensor,
        tw_s: torch.Tensor,
        tids_s: torch.Tensor,
        c_len: int,
    ) -> torch.Tensor:
        t_pad = ((c_len + tp_size - 1) // tp_size) * tp_size
        t_loc = t_pad // tp_size
        packed = shared_s.new_empty((t_pad, top_k + 1, hidden_size))
        _pack_routes_to_buf_kernel[(t_pad, top_k + 1)](
            routed_s,
            idx_s,
            shared_s,
            packed,
            c_len,
            top_k,
            hidden_size,
            idx_s.stride(0),
            HAS_IDX=use_idx,
            HAS_TOPK_IDS=not use_idx,
            LAYOUT_TKH=True,
            BLOCK_H=block_h,
            num_warps=8,
        )
        local_9h = tp_group.reduce_scatter(packed, dim=0)
        del packed

        branch_local = shared_s.new_empty((t_loc, hidden_size))
        start_t = tp_rank * t_loc
        valid_loc = max(0, min(c_len, start_t + t_loc) - start_t)
        if valid_loc > 0:
            _tp8_local_finalize_branch_kernel[(valid_loc,)](
                local_9h,
                expert_norm_scale,
                shared_scale,
                tw_s,
                tids_s,
                branch_local,
                start_t,
                tids_s.stride(0),
                tw_s.stride(0),
                expert_norm_scale.stride(0),
                hidden_size,
                eps,
                K=top_k,
                BLOCK_H=block_h,
                num_warps=16,
            )
        del local_9h

        out_all = tp_group.all_gather(branch_local, dim=0)
        del branch_local
        return out_all[:c_len] if t_pad > c_len else out_all

    if num_tokens <= chunk_cap:
        idx_arg = permuted_idx if permuted_idx is not None else topk_ids
        branch_all = _run_rs_ag_slice(
            routed, idx_arg, shared, topk_weights, topk_ids, num_tokens
        )
    else:
        branch_all = shared.new_empty((num_tokens, hidden_size))
        routed_tkh = (
            None
            if permuted_idx is not None
            else routed.reshape(num_tokens, top_k, hidden_size)
        )
        for s in range(0, num_tokens, chunk_cap):
            e = min(num_tokens, s + chunk_cap)
            c_len = e - s
            if permuted_idx is not None:
                routed_s = routed
                idx_s = permuted_idx[s:e]
            else:
                assert routed_tkh is not None
                routed_s = routed_tkh[s:e].contiguous().reshape(-1, hidden_size)
                idx_s = topk_ids[s:e]
            shared_s = shared[s:e].contiguous()
            chunk_branch = _run_rs_ag_slice(
                routed_s,
                idx_s,
                shared_s,
                topk_weights[s:e],
                topk_ids[s:e],
                c_len,
            )
            branch_all[s:e].copy_(chunk_branch)
            del chunk_branch

    return residual_norm(
        branch_all,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        eps,
    )


def tp8_fused_ar_finalize_residual_norm(
    routed: torch.Tensor,
    permuted_idx: torch.Tensor | None,
    shared: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    shared_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Zero-copy pack [T, K+1, H] -> in-place multimem AR -> fused route+shared
    RMSNorm + combine + residual_norm. Returns (residual_out, next_input) or None.

    For prefill chunks (T >= ERGO_TP8_PREFILL_RS_MIN_T, default 128) when
    ERGO_TP8_PREFILL_RS_AG=1, routes through ReduceScatter [T, 9, H] ->
    local 1/8-token finalize -> AllGather [T/8, H] (1.80x fewer NVLink bytes).
    """
    num_tokens, top_k = topk_ids.shape
    hidden_size = shared.shape[-1]
    if num_tokens == 0 or top_k not in (1, 2, 4, 6, 8):
        return None
    block_h = triton.next_power_of_2(hidden_size)
    if block_h > 16384:
        return None
    if tp8_prefill_rs_ag_enabled() and num_tokens >= _prefill_rs_min_t():
        rs_out = _tp8_prefill_rs_local_ag_residual_norm(
            routed,
            permuted_idx,
            shared,
            expert_norm_scale,
            shared_scale,
            topk_weights,
            topk_ids,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            eps,
            block_h,
        )
        if rs_out is not None:
            return rs_out
    if os.getenv("ERGO_TP8_MCAST_FINALIZE") == "1":
        from .tp8_mcast_finalize import try_tp8_mcast_finalize_residual_norm

        mcast_out = try_tp8_mcast_finalize_residual_norm(
            routed,
            permuted_idx,
            shared,
            expert_norm_scale,
            shared_scale,
            topk_weights,
            topk_ids,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            eps,
        )
        if mcast_out is not None:
            return mcast_out
    symm_comm, use_multimem = get_eligible_symm_mem_comm(
        num_tokens, top_k, hidden_size, shared.dtype
    )
    if symm_comm is None:
        return None

    total_elems = (top_k + 1) * num_tokens * hidden_size
    buf_1d = symm_comm.buffer[:total_elems]

    # Zero-copy direct-to-SymmMem split layout ([T*K, H] routed + [T, H] shared).
    # When W2 wrote routed directly into buf_1d[:T*K*H] (and optionally shared_expert
    # wrote directly into buf_1d[T*K*H:]), skip _pack_routes_to_buf_kernel completely.
    routed_elems = num_tokens * top_k * hidden_size
    is_direct_split = (
        permuted_idx is None
        and top_k == 8
        and hidden_size == 8192
        and os.environ.get("ERGO_TP8_SYM_FUSED_TAIL", "0") == "1"
        and routed.is_contiguous()
        and routed.numel() == routed_elems
        and routed.data_ptr() == buf_1d.data_ptr()
    )
    if is_direct_split:
        shared_expected_ptr = buf_1d.data_ptr() + routed_elems * buf_1d.element_size()
        shared_in_place = (
            shared.is_contiguous()
            and shared.numel() == num_tokens * hidden_size
            and shared.data_ptr() == shared_expected_ptr
        )
        if not shared_in_place:
            buf_1d[routed_elems:total_elems].view(num_tokens, hidden_size).copy_(shared)
        global _DIRECT_SYMM_LOGGED
        if not _DIRECT_SYMM_LOGGED and (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        ):
            _DIRECT_SYMM_LOGGED = True
            logger.info(
                "ERGO_TP8_DIRECT_SYMM_OUT LIVE "
                "(zero-copy W2->SymmMem, shared_in_place=%s, T=%d)",
                shared_in_place,
                num_tokens,
            )
        # In-place NVLink multimem all-reduce directly on split layout.
        _inplace_symm_mem_allreduce(buf_1d, symm_comm, use_multimem)

        from .tp8_mcast_finalize import try_tp8_sym_fused_tail

        tail_out = try_tp8_sym_fused_tail(
            buf_1d,
            expert_norm_scale,
            shared_scale,
            topk_weights,
            topk_ids,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            eps,
            num_tokens,
            layout_split=1,
        )
        if tail_out is not None:
            return tail_out

        # Safety fallback if sym_fused_tail returned None: repack split -> [T, K+1, H]
        # via temporary copies so downstream Triton kernels receive [T, K+1, H].
        routed_tmp = buf_1d[:routed_elems].view(num_tokens, top_k, hidden_size).clone()
        shared_tmp = (
            buf_1d[routed_elems:total_elems].view(num_tokens, 1, hidden_size).clone()
        )
        buf_1d.view(num_tokens, top_k + 1, hidden_size)[:, :top_k, :].copy_(routed_tmp)
        buf_1d.view(num_tokens, top_k + 1, hidden_size)[:, top_k:, :].copy_(shared_tmp)
    else:
        # 1. Zero-copy pack directly into SymmMem buffer as contiguous [T, K+1, H].
        if permuted_idx is not None:
            use_idx = True
            idx_arg = permuted_idx
            idx_stride_t = permuted_idx.stride(0)
        else:
            use_idx = False
            idx_arg = topk_ids
            idx_stride_t = topk_ids.stride(0)
        _pack_routes_to_buf_kernel[(num_tokens, top_k + 1)](
            routed,
            idx_arg,
            shared,
            buf_1d,
            num_tokens,
            top_k,
            hidden_size,
            idx_stride_t,
            HAS_IDX=use_idx,
            HAS_TOPK_IDS=not use_idx,
            LAYOUT_TKH=True,
            BLOCK_H=block_h,
            num_warps=8,
        )

        # 2. In-place NVLink multimem all-reduce (zero copy-in, zero copy-out).
        _inplace_symm_mem_allreduce(buf_1d, symm_comm, use_multimem)

        # 2b. Opt-in 1-launch SM90 CUDA fused tail (norm_routes + combine_resnorm).
        if (
            os.environ.get("ERGO_TP8_SYM_FUSED_TAIL", "0") == "1"
            and top_k == 8
            and hidden_size == 8192
        ):
            from .tp8_mcast_finalize import try_tp8_sym_fused_tail

            tail_out = try_tp8_sym_fused_tail(
                buf_1d,
                expert_norm_scale,
                shared_scale,
                topk_weights,
                topk_ids,
                residual,
                post_weight,
                branch_coef,
                residual_coef,
                next_weight,
                eps,
                num_tokens,
            )
            if tail_out is not None:
                return tail_out

    # 3. Stage 1: (T, K+1) CTAs normalize all routed + shared rows in-place.
    _tp8_norm_routes_inplace_kernel[(num_tokens, top_k + 1)](
        buf_1d,
        expert_norm_scale,
        shared_scale,
        topk_ids,
        topk_ids.stride(0),
        expert_norm_scale.stride(0),
        top_k,
        hidden_size,
        eps,
        BLOCK_H=block_h,
        num_warps=8,
    )

    # 4. Stage 2: (T,) CTAs fuse weighted top-k sum + shared add + residual_norm.
    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(shared)
    _tp8_combine_residual_norm_kernel[(num_tokens,)](
        buf_1d,
        topk_weights,
        topk_weights.stride(0),
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        residual_out,
        next_input,
        hidden_size,
        eps,
        K=top_k,
        BLOCK_H=block_h,
        num_warps=16,
    )
    return residual_out, next_input
