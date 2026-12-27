# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm CDNA4 (gfx950) fused Split-K Triton LoRA kernels (BF16 + MXFP8)."""

from typing import NamedTuple

import torch

import vllm.envs as envs
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

SUPPORTED_RANKS = frozenset({8, 16, 32, 64})


class _ABMeta(NamedTuple):
    la_arg: torch.Tensor
    lb_arg: torch.Tensor
    lb_d0: int | torch.Tensor
    lb_d1: int | torch.Tensor
    slice_starts: torch.Tensor | None
    output_hs: torch.Tensor | None
    hs_list: tuple[int, ...]
    rank: int
    k_dim: int


@triton.jit
def _rocm_lora_shrink_kernel(
    x_ptr,
    xs_ptr,
    la_ptr,
    la1_ptr,
    partials_ptr,
    K,
    tok_idx_ptr,
    num_tok_ptr,
    start_loc_ptr,
    lora_ids_ptr,
    x_s0,
    xs_s0,
    la_s0,
    la_s1,
    p_s0,
    p_s1,
    RANK: tl.constexpr,
    RANK_TILE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SLICE_NUM: tl.constexpr,
    IS_MXFP8: tl.constexpr,
    MERGED2: tl.constexpr,
):
    """Split-K LoRA shrink supporting BF16, merged-2 BF16, and group-32 MXFP8."""
    pid_sk_m = tl.program_id(0)
    slice_id = 0 if MERGED2 else tl.program_id(1)
    lora_idx = tl.program_id(1) if MERGED2 else tl.program_id(2)
    lora_id = tl.load(lora_ids_ptr + lora_idx)
    if lora_id == -1:
        return
    lora_m_size = tl.load(num_tok_ptr + lora_idx)
    pid_sk, cta_m = pid_sk_m % SPLIT_K, (pid_sk_m // SPLIT_K) * BLOCK_M
    if cta_m >= lora_m_size:
        return

    offs_m = cta_m + tl.arange(0, BLOCK_M)
    m_mask = offs_m < lora_m_size
    start = tl.load(start_loc_ptr + lora_idx)
    tok_ids = tl.load(tok_idx_ptr + start + offs_m, mask=m_mask, other=0).to(tl.int64)
    offs_r = tl.arange(0, RANK_TILE)
    r_mask = offs_r < RANK
    lid_off = lora_id.to(tl.int64) * la_s0
    if MERGED2:
        la0_base, la1_base = la_ptr + lid_off, la1_ptr + lid_off
    elif SLICE_NUM == 2:
        cur = tl.where(
            slice_id == 0,
            la_ptr.to(tl.int64),
            la1_ptr.to(tl.int64),
        ).to(tl.pointer_type(tl.bfloat16))
        la0_base = cur + lid_off
    else:
        cur = (
            la_ptr
            if SLICE_NUM == 1
            else tl.load(la_ptr + slice_id).to(tl.pointer_type(tl.bfloat16))
        )
        la0_base = cur + lid_off

    acc0 = tl.zeros((BLOCK_M, RANK_TILE), dtype=tl.float32)
    if MERGED2:
        acc1 = tl.zeros((BLOCK_M, RANK_TILE), dtype=tl.float32)
    if IS_MXFP8:
        g_chunk = (K // 32) // SPLIT_K
        for g in range(pid_sk * g_chunk, (pid_sk + 1) * g_chunk):
            ok = g * 32 + tl.arange(0, 32)
            xp = x_ptr + tok_ids[:, None] * x_s0 + ok[None, :]
            x_c = tl.load(xp, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
            s_u8 = tl.load(xs_ptr + tok_ids * xs_s0 + g, mask=m_mask, other=0)
            x_s = (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            ap = la0_base + offs_r[None, :] * la_s1 + ok[:, None]
            a_t = tl.load(ap, mask=r_mask[None, :], other=0.0)
            acc0 += tl.dot(x_c, a_t) * x_s[:, None]
    else:
        k_begin = pid_sk * (K // SPLIT_K)
        k_end = k_begin + (K // SPLIT_K)
        for k0 in range(k_begin, k_end, BLOCK_K):
            ok = k0 + tl.arange(0, BLOCK_K)
            km, am = ok < k_end, (ok < k_end)[:, None] & r_mask[None, :]
            xp = x_ptr + tok_ids[:, None] * x_s0 + ok[None, :]
            x_t = tl.load(xp, mask=m_mask[:, None] & km[None, :], other=0.0)
            ao = offs_r[None, :] * la_s1 + ok[:, None]
            acc0 = tl.dot(x_t, tl.load(la0_base + ao, mask=am, other=0.0), acc0)
            if MERGED2:
                acc1 = tl.dot(x_t, tl.load(la1_base + ao, mask=am, other=0.0), acc1)

    st_mask = m_mask[:, None] & r_mask[None, :]
    p_off = pid_sk * p_s1 + tok_ids[:, None] * RANK + offs_r[None, :]
    if MERGED2:
        tl.store(partials_ptr + p_off, acc0, mask=st_mask)
        tl.store(partials_ptr + p_s0 + p_off, acc1, mask=st_mask)
    else:
        tl.store(partials_ptr + slice_id * p_s0 + p_off, acc0, mask=st_mask)


@triton.jit
def _rocm_lora_expand_kernel(
    in_ptr,
    lb_ptrs,
    lb1_ptr,
    out_ptr,
    M,
    MAX_N,
    tok_idx_ptr,
    num_tok_ptr,
    start_loc_ptr,
    lora_ids_ptr,
    slice_start_loc_ptr,
    output_hs_ptr,
    in_s0,
    in_s1,
    lb_d0_ptr,
    lb_d1_ptr,
    lb1_d0,
    lb1_d1,
    slice0_n,
    slice1_n,
    out_d0,
    scaling,
    RANK: tl.constexpr,
    RANK_TILE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
    SAME_STRIDE: tl.constexpr,
    SLICE_NUM: tl.constexpr,
):
    """Fused Split-K reduce + LoRA expand."""
    pid_mn, slice_id, lora_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lora_id = tl.load(lora_ids_ptr + lora_idx)
    if lora_id == -1:
        return
    lora_m_size = tl.load(num_tok_ptr + lora_idx)
    cta_m_num = tl.cdiv(M, BLOCK_M)
    cta_m = (pid_mn % cta_m_num) * BLOCK_M
    if cta_m >= lora_m_size:
        return
    if SLICE_NUM == 1:
        curr_n = MAX_N
    elif SLICE_NUM == 2:
        curr_n = MAX_N if SAME_STRIDE else tl.where(slice_id == 0, slice0_n, slice1_n)
    else:
        curr_n = MAX_N if SAME_STRIDE else tl.load(output_hs_ptr + slice_id)
    cta_n = (pid_mn // cta_m_num) * BLOCK_N
    if cta_n >= curr_n:
        return

    offs_m = cta_m + tl.arange(0, BLOCK_M)
    m_mask = offs_m < lora_m_size
    start = tl.load(start_loc_ptr + lora_idx)
    tok_ids = tl.load(tok_idx_ptr + start + offs_m, mask=m_mask, other=0).to(tl.int64)
    offs_r, offs_n = tl.arange(0, RANK_TILE), cta_n + tl.arange(0, BLOCK_N)
    r_mask, n_mask = offs_r < RANK, offs_n < curr_n
    mr_mask = m_mask[:, None] & r_mask[None, :]

    in_base = in_ptr + slice_id * in_s0 + tok_ids[:, None] * RANK + offs_r[None, :]
    h_acc = tl.load(in_base, mask=mr_mask, other=0.0)
    for sk in tl.static_range(1, SPLIT_K):
        h_acc += tl.load(in_base + sk * in_s1, mask=mr_mask, other=0.0)
    h_bf16 = (h_acc * scaling).to(tl.bfloat16)

    if SLICE_NUM == 1:
        cur_lb, lb_d0, lb_d1, slice_start = lb_ptrs, lb_d0_ptr, lb_d1_ptr, 0
    elif SLICE_NUM == 2:
        cur_lb = tl.where(
            slice_id == 0,
            lb_ptrs.to(tl.int64),
            lb1_ptr.to(tl.int64),
        ).to(tl.pointer_type(tl.bfloat16))
        lb_d0 = tl.where(slice_id == 0, lb_d0_ptr, lb1_d0)
        lb_d1 = tl.where(slice_id == 0, lb_d1_ptr, lb1_d1)
        slice_start = tl.where(slice_id == 0, 0, slice0_n)
    else:
        cur_lb = tl.load(lb_ptrs + slice_id).to(tl.pointer_type(tl.bfloat16))
        lb_d0, lb_d1 = tl.load(lb_d0_ptr + slice_id), tl.load(lb_d1_ptr + slice_id)
        slice_start = tl.load(slice_start_loc_ptr + slice_id)
    b_off = lora_id.to(tl.int64) * lb_d0 + offs_n[None, :] * lb_d1 + offs_r[:, None]
    b_t = tl.load(cur_lb + b_off, mask=r_mask[:, None] & n_mask[None, :], other=0.0)
    acc_y = tl.dot(h_bf16, b_t)
    out_ptrs = out_ptr + tok_ids[:, None] * out_d0 + (slice_start + offs_n[None, :])
    out_mask = m_mask[:, None] & n_mask[None, :]
    if ADD_INPUTS:
        acc_y += tl.load(out_ptrs, mask=out_mask, other=0.0).to(tl.float32)
    tl.store(out_ptrs, acc_y.to(tl.bfloat16), mask=out_mask)


_PTR_CACHE: dict[tuple, _ABMeta] = {}
_SCRATCH_POOLS: dict[tuple[str, int | None, int], list[torch.Tensor]] = {}
_SCRATCH_STREAM_SLOTS: dict[tuple[str, int | None, int], dict[int, int]] = {}
_NUM_SCRATCH_STREAMS = 6
# Retain replaced scratch tensors so captured HIP graphs never dereference freed HBM.
_PINNED_SCRATCH_HISTORY: list[torch.Tensor] = []


def _alloc_partials(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, cap: int
) -> torch.Tensor:
    alloc = (max(shape[0], 2), max(shape[1], 16), max(shape[2], cap), shape[3])
    return torch.empty(alloc, dtype=dtype, device=device)


def _get_scratch(
    kind: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    key = (kind, device.index, shape[-1])
    pool = _SCRATCH_POOLS.setdefault(key, [])
    smap = _SCRATCH_STREAM_SLOTS.setdefault(key, {})
    smap.setdefault(torch.cuda.default_stream(device).cuda_stream, 0)
    sid = torch.cuda.current_stream(device).cuda_stream
    slot = smap.get(sid)
    if slot is None:
        slot = len(smap)
        smap[sid] = slot
    buf = pool[slot] if slot < len(pool) else None
    if buf is None or any(b < s for b, s in zip(buf.shape, shape, strict=True)):
        assert not torch.cuda.is_current_stream_capturing(), (
            f"rocm_fused_lora {kind} scratch slot={slot} must be preallocated"
        )
        if buf is not None:
            _PINNED_SCRATCH_HISTORY.append(buf)
        cap = 32768 if slot == 0 else 4096
        while len(pool) <= slot:
            pool.append(_alloc_partials(shape, dtype, device, cap))
        buf = _alloc_partials(shape, dtype, device, cap)
        pool[slot] = buf
    return buf[tuple(slice(0, s) for s in shape)]


def preallocate_scratch(max_tokens: int, max_rank: int, device: torch.device) -> None:
    """Eagerly allocate per-stream scratch pool outside graph capture."""
    if max_rank in SUPPORTED_RANKS and device.type == "cuda":
        mt = max(max_tokens, 1)
        aux_mt = min(max(mt, 4096), 4096)
        key = ("partials", device.index, max_rank)
        default_sid = torch.cuda.default_stream(device).cuda_stream
        _SCRATCH_STREAM_SLOTS.setdefault(key, {}).setdefault(default_sid, 0)
        pool = _SCRATCH_POOLS.setdefault(key, [])
        full_shape = (2, 16, mt, max_rank)
        if not pool or any(
            b < s for b, s in zip(pool[0].shape, full_shape, strict=True)
        ):
            if pool:
                _PINNED_SCRATCH_HISTORY.append(pool[0])
            buf0 = _alloc_partials(full_shape, torch.float32, device, 32768)
            if pool:
                pool[0] = buf0
            else:
                pool.append(buf0)
        aux_shape = (2, 16, aux_mt, max_rank)
        while len(pool) < _NUM_SCRATCH_STREAMS:
            pool.append(_alloc_partials(aux_shape, torch.float32, device, 4096))


def _get_ab_meta(
    la: tuple[torch.Tensor, ...], lb: tuple[torch.Tensor, ...], device: torch.device
) -> _ABMeta:
    key = (len(la), tuple((w.data_ptr(), w.shape, w.stride()) for w in (*la, *lb)))
    if (cached := _PTR_CACHE.get(key)) is not None:
        return cached
    la0, lb0, hs = la[0], lb[0], tuple(w.shape[-2] for w in lb)
    if len(la) <= 2:
        # 1- and 2-slice layers pass pointers/strides directly (capture safe).
        la_a, lb_a, d0, d1, ss, oh = la0, lb0, lb0.stride(0), lb0.stride(-2), None, None
    else:
        assert not torch.cuda.is_current_stream_capturing(), (
            "rocm_fused_lora >2-slice pointer tables must be cached before capture"
        )
        i64 = lambda v: torch.tensor(v, dtype=torch.int64, device=device)  # noqa: E731
        la_a, lb_a = i64([w.data_ptr() for w in la]), i64([w.data_ptr() for w in lb])
        d0, d1 = i64([w.stride(0) for w in lb]), i64([w.stride(-2) for w in lb])
        ss, oh = i64([sum(hs[:i]) for i in range(len(hs))]), i64(hs)
    meta = _ABMeta(la_a, lb_a, d0, d1, ss, oh, hs, la0.shape[-2], la0.shape[-1])
    _PTR_CACHE[key] = meta
    return meta


def _choose_split_k(k_dim: int, m: int, is_mxfp8: bool, bi_mode: bool) -> int:
    """Pick Split-K dividing K cleanly; strictly M-independent under BI=1."""
    unit = 32 if is_mxfp8 else 64
    if bi_mode:
        target = 16 if k_dim >= 4096 else (8 if k_dim >= 1024 else 4)
    elif m <= 64:
        target = 16 if k_dim >= 4096 else 8
    elif m <= 2048:
        target = 16 if (is_mxfp8 and k_dim >= 6144) else 8
    else:
        target = 8 if (m <= 4096 and k_dim >= 2048) else 4
    return next(
        (sk for sk in (16, 8, 4, 2, 1) if sk <= target and k_dim % (sk * unit) == 0), 1
    )


def can_use_rocm_fused_lora(
    y: torch.Tensor | None,
    x_data: torch.Tensor,
    x_scale: torch.Tensor | None,
    la: tuple[torch.Tensor, ...],
    lb: tuple[torch.Tensor, ...],
    output_slices: tuple[int, ...] | None = None,
) -> bool:
    """Return True when inputs match the ROCm fused LoRA kernel contract."""
    if y is not None and not (
        y.is_cuda
        and y.is_contiguous()
        and y.dtype == torch.bfloat16
        and sum(b.shape[-2] for b in lb) == y.shape[-1]
    ):
        return False
    ok_w = (
        len(la) == len(lb)
        and x_data.is_contiguous()
        and la[0].dtype == torch.bfloat16
        and lb[0].shape[-1] in SUPPORTED_RANKS
        and all(a.shape[-2] == b.shape[-1] for a, b in zip(la, lb, strict=True))
        and (output_slices is None or tuple(b.shape[-2] for b in lb) == output_slices)
        and all(w.stride(-1) == 1 for w in (*la, *lb))
    )
    if not ok_w:
        return False
    if x_scale is None:
        return x_data.dtype == torch.bfloat16
    return (
        x_data.dtype == torch.float8_e4m3fn
        and x_scale.is_contiguous()
        and x_data.shape[-1] % 32 == 0
    )


def _launch_shrink(
    x_data, x_scale, la, ab, partials, meta_ptrs, num_active, m, split_k
):
    n_slices, is_mxfp8 = len(la), x_scale is not None
    merged2 = (not is_mxfp8) and n_slices == 2
    bm = 16 if m <= 16 else (32 if m <= 128 else 64)
    block_k = 32 if is_mxfp8 else (128 if (ab.k_dim // split_k) % 128 == 0 else 64)
    grid = (
        (split_k * triton.cdiv(m, bm), num_active)
        if merged2
        else (split_k * triton.cdiv(m, bm), n_slices, num_active)
    )
    _rocm_lora_shrink_kernel[grid](
        x_data,
        x_scale if is_mxfp8 else x_data,
        la[0] if (merged2 or n_slices == 2) else ab.la_arg,
        la[1] if (merged2 or n_slices == 2) else la[0],
        partials,
        ab.k_dim,
        *meta_ptrs,
        x_data.stride(0),
        x_scale.stride(0) if is_mxfp8 else 0,
        la[0].stride(0),
        la[0].stride(-2),
        partials.stride(0),
        partials.stride(1),
        RANK=ab.rank,
        RANK_TILE=max(16, ab.rank),
        BLOCK_M=bm,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        SLICE_NUM=n_slices,
        IS_MXFP8=is_mxfp8,
        MERGED2=merged2,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )


def _rocm_fused_lora_dispatch_impl(
    y: torch.Tensor,
    x_data: torch.Tensor,
    x_scale: torch.Tensor | None,
    lora_a_weights: list[torch.Tensor],
    lora_b_weights: list[torch.Tensor],
    tok_map: torch.Tensor,
    tok_idx: torch.Tensor,
    num_tok: torch.Tensor,
    start_loc: torch.Tensor,
    lora_ids: torch.Tensor,
    no_lora: torch.Tensor,
    num_active_t: torch.Tensor,
    scaling: float,
    add_inputs: bool,
) -> None:
    """Opaque custom-op body for ROCm CDNA4 Split-K shrink + fused expand."""
    del tok_map
    m = x_data.shape[0]
    if m == 0 or (not torch.cuda.is_current_stream_capturing() and no_lora.item()):
        return
    num_active = int(num_active_t.item())
    if num_active <= 0:
        return
    meta_ptrs = (tok_idx, num_tok, start_loc, lora_ids)
    la, lb = tuple(lora_a_weights), tuple(lora_b_weights)
    is_mxfp8 = x_scale is not None
    if is_mxfp8 and x_scale.dtype != torch.uint8:
        x_scale = x_scale.view(torch.uint8)
    ab = _get_ab_meta(la, lb, y.device)
    n_slices, max_n = len(la), max(ab.hs_list)
    bi_mode = bool(envs.VLLM_BATCH_INVARIANT)
    split_k = _choose_split_k(ab.k_dim, m, is_mxfp8, bi_mode)
    partials = _get_scratch(
        "partials", (n_slices, split_k, m, ab.rank), torch.float32, y.device
    )
    _launch_shrink(x_data, x_scale, la, ab, partials, meta_ptrs, num_active, m, split_k)
    bm_e = 16 if m <= 16 else (32 if m <= 32 else 64)
    bn_e = (
        256
        if (not bi_mode and max_n >= 2304 and m >= 768)
        else (128 if max_n >= 1024 else 64)
    )
    grid = (triton.cdiv(m, bm_e) * triton.cdiv(max_n, bn_e), n_slices, num_active)
    lb1 = lb[1] if n_slices == 2 else lb[0]
    _rocm_lora_expand_kernel[grid](
        partials,
        lb[0] if n_slices == 2 else ab.lb_arg,
        lb1,
        y,
        m,
        max_n,
        *meta_ptrs,
        ab.slice_starts if n_slices > 2 else y,
        ab.output_hs if n_slices > 2 else y,
        partials.stride(0),
        partials.stride(1),
        lb[0].stride(0) if n_slices == 2 else ab.lb_d0,
        lb[0].stride(-2) if n_slices == 2 else ab.lb_d1,
        lb1.stride(0),
        lb1.stride(-2),
        ab.hs_list[0],
        ab.hs_list[1] if n_slices == 2 else ab.hs_list[0],
        y.stride(0),
        scaling,
        RANK=ab.rank,
        RANK_TILE=max(16, ab.rank),
        BLOCK_M=bm_e,
        BLOCK_N=bn_e,
        SPLIT_K=split_k,
        ADD_INPUTS=add_inputs,
        SAME_STRIDE=all(h == ab.hs_list[0] for h in ab.hs_list),
        SLICE_NUM=n_slices,
        num_warps=8 if bn_e == 256 else 4,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )


try:
    direct_register_custom_op(
        op_name="rocm_fused_lora_dispatch",
        op_func=_rocm_fused_lora_dispatch_impl,
        mutates_args=["y"],
        fake_impl=lambda *_, **__: None,
    )
    _rocm_fused_lora_dispatch_op = eager_bypass_custom_op(
        "rocm_fused_lora_dispatch", _rocm_fused_lora_dispatch_impl
    )
except AttributeError:
    _rocm_fused_lora_dispatch_op = _rocm_fused_lora_dispatch_impl


def rocm_fused_lora_dispatch(
    y: torch.Tensor,
    x_data: torch.Tensor,
    x_scale: torch.Tensor | None,
    lora_a_weights: tuple[torch.Tensor, ...],
    lora_b_weights: tuple[torch.Tensor, ...],
    kernel_meta: LoRAKernelMeta,
    *,
    specialize_active_lora: bool = False,
    scaling: float = 1.0,
    add_inputs: bool = True,
) -> None:
    """ROCm CDNA4 Split-K Shrink + Fused Reduce-Expand LoRA dispatch."""
    _rocm_fused_lora_dispatch_op(
        y,
        x_data,
        x_scale,
        list(lora_a_weights),
        list(lora_b_weights),
        *kernel_meta.meta_args(x_data.shape[0], specialize_active_lora),
        float(scaling),
        add_inputs,
    )
