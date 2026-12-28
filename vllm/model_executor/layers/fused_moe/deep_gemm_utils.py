# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Taken from https://github.com/ModelTC/LightLLM/blob/8ed97c74c18f11505b048b1ba00ba5c0cef8bff6/lightllm/common/fused_moe/deepep_scatter_gather.py
and updated to fit vllm needs and terminology.
"""

import math

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.utils import count_expert_num_tokens
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import get_mk_alignment_for_contiguous_layout
from vllm.utils.math_utils import round_up


@triton.jit(do_not_specialize=["M"])
def _prepare_expanded_deepgemm_input(
    ids,
    scales,
    counts,
    expert_map,
    out_ids,
    out_scales,
    expert_ends,
    M,
    S: tl.constexpr,
    E: tl.constexpr,
    ID_STRIDE: tl.constexpr,
    SF_STRIDE_M: tl.constexpr,
    SF_STRIDE_K: tl.constexpr,
    COUNT_STRIDE: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    rows = offsets // S
    cols = offsets % S
    valid = rows < M
    expert = tl.load(ids + rows * ID_STRIDE, valid, other=-1)
    if HAS_EXPERT_MAP:
        expert = tl.load(expert_map + expert, valid & (expert >= 0), other=-1)
    sf = tl.load(
        scales + rows.to(tl.int64) * SF_STRIDE_M + cols * SF_STRIDE_K,
        valid,
        other=1,
    )
    sf = tl.where(expert >= 0, sf, 1)
    tl.store(out_scales + offsets.to(tl.int64), sf, valid)
    tl.store(out_ids + rows, expert, valid & (cols == 0))
    if tl.program_id(0) == 0:
        experts = tl.arange(0, EXPERT_BLOCK)
        n = tl.load(counts + experts * COUNT_STRIDE, experts < E, other=0).to(tl.int32)
        padded = tl.cdiv(n, ALIGNMENT) * ALIGNMENT
        ends = tl.cumsum(padded) - padded + n
        tl.store(expert_ends + experts, ends, experts < E)


def prepare_expanded_deepgemm_input(
    topk_ids: torch.Tensor,
    scales: torch.Tensor,
    counts: torch.Tensor,
    expert_map: torch.Tensor | None,
    alignment: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare safe scales and expert metadata without copying expanded activations."""
    assert topk_ids.ndim == 2 and topk_ids.shape[1] == 1
    M, S = scales.shape
    assert topk_ids.shape[0] == M and M > 0
    out_ids = torch.empty((M,), dtype=torch.int32, device=topk_ids.device)
    out_scales = torch.empty((M, S), dtype=scales.dtype, device=scales.device)
    expert_ends = torch.empty_like(counts, dtype=torch.int32)
    _prepare_expanded_deepgemm_input[(triton.cdiv(M * S, 1024),)](
        topk_ids,
        scales,
        counts,
        expert_map,
        out_ids,
        out_scales,
        expert_ends,
        M,
        S,
        counts.numel(),
        topk_ids.stride(0),
        scales.stride(0),
        scales.stride(1),
        counts.stride(0),
        alignment,
        expert_map is not None,
        1024,
        triton.next_power_of_2(counts.numel()),
        num_warps=4,
    )
    return out_scales, out_ids, expert_ends


def expert_num_tokens_round_up_and_sum(
    expert_num_tokens: torch.Tensor, alignment: int
) -> int:
    # Round up each element in expert_num_tokens to the nearest multiple of
    # alignment.
    ent = (expert_num_tokens.to(torch.int64) + (alignment - 1)) // alignment * alignment
    return torch.sum(ent).item()


def compute_aligned_M_and_alignment(
    M: int,
    num_topk: int,
    local_num_experts: int,
    alignment: int,
    expert_tokens_meta: mk.ExpertTokensMetadata | None,
) -> tuple[int, int]:
    """Return (M_sum, alignment_used).

    `alignment_used` may be smaller than the caller-supplied `alignment` on
    SM100/SM120 when DeepGEMM can JIT a smaller BLOCK_M for the per-call
    expected_m. Callers that index by block size (e.g. `M_sum // block_m`)
    or assert workspace alignment must use the returned `alignment_used`,
    not their original `alignment` argument.
    """
    if (expert_tokens_meta is not None) and (
        expert_tokens_meta.expert_num_tokens_cpu is not None
    ):
        return (
            expert_num_tokens_round_up_and_sum(
                expert_tokens_meta.expert_num_tokens_cpu, alignment=alignment
            ),
            alignment,
        )

    # expert_num_tokens not on cpu. Cap padding by min(M*num_topk,
    # local_num_experts) — at batch=1 decode only `num_topk` experts can be
    # active, so the worst-case `local_num_experts*(align-1)` is too loose.
    # Also shrink `alignment` to DeepGEMM's per-call theoretical BLOCK_M on
    # SM100/SM120 when smaller.
    expected_m = M * num_topk
    try:
        from vllm.utils.deep_gemm import (
            get_theoretical_mk_alignment_for_contiguous_layout,
        )

        # num_groups=local_num_experts so the helper recovers per-expert em;
        # omitting it over-picks BLOCK_M on SM120 (heuristic assumes em is
        # already per-expert).
        per_call_align = get_theoretical_mk_alignment_for_contiguous_layout(
            expected_m=expected_m,
            num_groups=local_num_experts,
        )
        if per_call_align and per_call_align <= alignment:
            alignment = per_call_align
    except Exception:
        pass

    max_active_experts = min(M * num_topk, local_num_experts)
    M_sum = (M * num_topk) + max_active_experts * (alignment - 1)
    M_sum = round_up(M_sum, alignment)
    return M_sum, alignment


@triton.jit
def apply_expert_map(expert_id, expert_map):
    if expert_id != -1:
        expert_id = tl.load(expert_map + expert_id).to(expert_id.dtype)
    return expert_id


@triton.jit
def _fwd_kernel_ep_scatter_1(
    num_recv_tokens_per_expert,
    expert_start_loc,
    m_indices,
    num_experts: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_EXPERT_NUM: tl.constexpr,
    ALIGN_M: tl.constexpr,
    USE_PSUM_LAYOUT: tl.constexpr,
):
    cur_expert = tl.program_id(0)

    offset_cumsum = tl.arange(0, BLOCK_EXPERT_NUM)
    tokens_per_expert = tl.load(
        num_recv_tokens_per_expert + offset_cumsum,
        mask=offset_cumsum < num_experts,
        other=0,
    )
    # Round up to ALIGN_M so cumsum matches the workspace's per-expert slices.
    tokens_per_expert = ((tokens_per_expert + ALIGN_M - 1) // ALIGN_M) * ALIGN_M
    cumsum = tl.cumsum(tokens_per_expert) - tokens_per_expert

    # Extract this block's offset from the register vector (warp shuffle,
    # no global memory round-trip) then write it once to expert_start_loc.
    cur_expert_start = tl.sum(
        tl.where(offset_cumsum == cur_expert, cumsum, tl.zeros_like(cumsum))
    )
    tl.store(expert_start_loc + cur_expert, cur_expert_start)
    cur_expert_token_num = tl.load(num_recv_tokens_per_expert + cur_expert)

    if USE_PSUM_LAYOUT:
        # Logical ends include preceding experts' alignment gaps.
        tl.store(m_indices + cur_expert, cur_expert_start + cur_expert_token_num)
    else:
        m_indices_start_ptr = m_indices + cur_expert_start
        off_expert = tl.arange(0, BLOCK_E)

        # Unwritten padding retains the -1 initialization.
        for start_m in tl.range(0, cur_expert_token_num, BLOCK_E):
            offs = start_m + off_expert
            mask = offs < cur_expert_token_num
            tl.store(
                m_indices_start_ptr + offs,
                cur_expert,
                mask=mask,
            )


@triton.jit
def _fwd_kernel_ep_scatter_2(
    total_token_num,
    expert_start_loc,
    recv_x,
    recv_x_stride0,
    recv_x_stride1,
    recv_x_scale,
    recv_x_scale_stride0,
    recv_x_scale_stride1,
    recv_topk,
    recv_topk_stride0,
    recv_topk_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    output_tensor_scale,
    output_tensor_scale_stride0,
    output_tensor_scale_stride1,
    output_index,
    output_index_stride0,
    output_index_stride1,
    topk_num: tl.constexpr,
    expert_map,
    HAS_EXPERT_MAP: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    HIDDEN_SIZE_PAD: tl.constexpr,
    SCALE_HIDDEN_SIZE: tl.constexpr,
    SCALE_HIDDEN_SIZE_PAD: tl.constexpr,
    PACK_UE8M0: tl.constexpr,
    SCALE_PACKED_SIZE: tl.constexpr,
    SCALE_PACKED_SIZE_PAD: tl.constexpr,
):
    start_token_id = tl.program_id(0)
    grid_num = tl.num_programs(0)

    offset_in = tl.arange(0, HIDDEN_SIZE_PAD)
    mask = offset_in < HIDDEN_SIZE

    output_tensor_stride0 = output_tensor_stride0.to(tl.int64)

    if PACK_UE8M0:
        # One int32 per 4 consecutive 32-wide UE8M0 groups, stored MN-major.
        offs_pk = tl.arange(0, SCALE_PACKED_SIZE_PAD)
        mask_pk = offs_pk < SCALE_PACKED_SIZE
    else:
        offset_in_s = tl.arange(0, SCALE_HIDDEN_SIZE_PAD)
        mask_s = offset_in_s < SCALE_HIDDEN_SIZE

    for token_id in range(start_token_id, total_token_num, grid_num):
        to_copy = tl.load(
            recv_x + token_id * recv_x_stride0 + offset_in * recv_x_stride1, mask=mask
        )

        if PACK_UE8M0:
            # Pack 4 UE8M0 bytes into one int32 (byte j = group 4*pk+j).
            base_s = recv_x_scale + token_id * recv_x_scale_stride0
            g0, g1 = offs_pk * 4, offs_pk * 4 + 1
            g2, g3 = offs_pk * 4 + 2, offs_pk * 4 + 3
            b0 = tl.load(
                base_s + g0 * recv_x_scale_stride1, mask=g0 < SCALE_HIDDEN_SIZE
            )
            b1 = tl.load(
                base_s + g1 * recv_x_scale_stride1, mask=g1 < SCALE_HIDDEN_SIZE
            )
            b2 = tl.load(
                base_s + g2 * recv_x_scale_stride1, mask=g2 < SCALE_HIDDEN_SIZE
            )
            b3 = tl.load(
                base_s + g3 * recv_x_scale_stride1, mask=g3 < SCALE_HIDDEN_SIZE
            )
            packed_s = (
                b0.to(tl.int32)
                | (b1.to(tl.int32) << 8)
                | (b2.to(tl.int32) << 16)
                | (b3.to(tl.int32) << 24)
            )
        else:
            to_copy_s = tl.load(
                recv_x_scale + token_id * recv_x_scale_stride0 + offset_in_s,
                mask=mask_s,
            )

        for topk_index in tl.range(0, topk_num, 1, num_stages=4):
            expert_id = tl.load(
                recv_topk
                + token_id * recv_topk_stride0
                + topk_index * recv_topk_stride1
            )

            if HAS_EXPERT_MAP:
                expert_id = apply_expert_map(expert_id, expert_map)

            if expert_id >= 0:
                dest_token_index = tl.atomic_add(expert_start_loc + expert_id, 1)
                dest_token_index_i64 = dest_token_index.to(tl.int64)
                tl.store(
                    output_index
                    + token_id * output_index_stride0
                    + topk_index * output_index_stride1,
                    dest_token_index,
                )
                output_tensor_ptr = (
                    output_tensor + dest_token_index_i64 * output_tensor_stride0
                )
                tl.store(
                    output_tensor_ptr + offset_in * output_tensor_stride1,
                    to_copy,
                    mask=mask,
                )

                output_tensor_scale_ptr = (
                    output_tensor_scale + dest_token_index * output_tensor_scale_stride0
                )
                if PACK_UE8M0:
                    tl.store(
                        output_tensor_scale_ptr + offs_pk * output_tensor_scale_stride1,
                        packed_s,
                        mask=mask_pk,
                    )
                else:
                    tl.store(
                        output_tensor_scale_ptr + offset_in_s, to_copy_s, mask=mask_s
                    )


@triton.jit
def _scatter_fp8_ue8m0(
    x,
    scales,
    ids,
    expert_map,
    starts,
    out,
    out_scales,
    inv,
    x_stride,
    scale_stride_m,
    scale_stride_k,
    id_stride,
    id_stride_k,
    out_stride,
    packed_stride,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUPS: tl.constexpr,
):
    """Scatter only local rows. Four E8M0 scale bytes form one MN-major word."""
    token = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    expert = tl.load(ids + token * id_stride + k * id_stride_k, k < K, -1)
    if expert_map is not None:
        expert = tl.load(expert_map + expert, expert >= 0, -1)
    local = expert >= 0
    dest = tl.atomic_add(starts + expert, 1, mask=local, sem="relaxed")
    dest = tl.where(local, dest, -1)
    row = tl.max(dest, axis=0)
    if row < 0:
        return
    tl.store(inv + token * K + k, dest, mask=local)

    col = tl.arange(0, GROUPS * 128)
    group = tl.arange(0, GROUPS)
    value = tl.load(
        x + token.to(tl.int64) * x_stride + col,
        col < H,
        0.0 if scales is None else None,
    )
    if scales is None:
        # Match per_token_group_quant_8bit_register_kernel's 128-wide groups.
        v = tl.reshape(value, (GROUPS, 128)).to(tl.float32)
        amax = tl.max(tl.abs(v), axis=1)
        scale = tl.maximum(tl.div_rn(amax, 448.0), 1e-10)
        bits = scale.to(tl.uint32, bitcast=True)
        exp = (bits + 0x7FFFFF) >> 23
        inv_scale = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        quant = tl.clamp(v * inv_scale[:, None], -448.0, 448.0)
        value = tl.reshape(quant.to(tl.float8e4nv), (GROUPS * 128,))
    else:
        scale = tl.load(
            scales + token * scale_stride_m + group * scale_stride_k,
            group < H // 128,
            0.0,
        )
        exp = scale.to(tl.uint32, bitcast=True) >> 23
    shifted = tl.where(group < H // 128, exp << (8 * (group % 4)), 0)
    packed = tl.sum(tl.reshape(shifted, (GROUPS // 4, 4)), axis=1)
    p = tl.arange(0, GROUPS // 4)
    while row >= 0:
        tl.store(out + row.to(tl.int64) * out_stride + col, value, col < H)
        tl.store(out_scales + row + p * packed_stride, packed, p * 512 < H)
        dest = tl.where(dest == row, -1, dest)
        row = tl.max(dest, axis=0)


@torch.no_grad()
def ep_scatter(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor | None,
    recv_topk: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    expert_map: torch.Tensor | None,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
    align_m: int = 128,
    block_size: int = 128,
    pack_ue8m0: bool = False,
    use_psum_layout: bool = False,
    pack_fp32_ue8m0: bool = False,
):
    # BLOCK_E is the m_indices fill-loop tile (masked), independent of align_m.
    BLOCK_E = 128
    BLOCK_D = block_size  # block size of activation-scale quantization
    num_warps = 8
    num_experts = num_recv_tokens_per_expert.shape[0]
    hidden_size = recv_x.shape[1]
    # grid = (triton.cdiv(hidden_size, BLOCK_D), num_experts)
    grid = num_experts

    if use_psum_layout:
        assert m_indices.shape == (num_experts,)
    else:
        assert m_indices.shape[0] % align_m == 0
    assert expert_start_loc.shape[0] == num_experts

    # pack_ue8m0: scatter packs 4 UE8M0 bytes per int32; else copies scales as-is.
    scale_hidden_size = hidden_size // BLOCK_D
    scale_packed_size = (scale_hidden_size + 3) // 4 if pack_ue8m0 else 1

    _fwd_kernel_ep_scatter_1[(grid,)](
        num_recv_tokens_per_expert,
        expert_start_loc,
        m_indices,
        num_experts=num_experts,
        num_warps=num_warps,
        BLOCK_E=BLOCK_E,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
        ALIGN_M=align_m,
        USE_PSUM_LAYOUT=use_psum_layout,
    )

    if pack_fp32_ue8m0:
        assert hidden_size % 128 == 0
        k = recv_topk.shape[1]
        _scatter_fp8_ue8m0[(recv_topk.shape[0],)](
            recv_x,
            recv_x_scale,
            recv_topk,
            expert_map,
            expert_start_loc,
            output_tensor,
            output_tensor_scale,
            output_index,
            recv_x.stride(0),
            *(recv_x_scale.stride() if recv_x_scale is not None else (0, 0)),
            *recv_topk.stride(),
            output_tensor.stride(0),
            output_tensor_scale.stride(1),
            hidden_size,
            k,
            triton.next_power_of_2(k),
            max(4, triton.next_power_of_2(scale_hidden_size)),
            num_warps=4,
        )
        return

    assert recv_x_scale is not None
    grid = min(recv_topk.shape[0], 1024 * 8)

    _fwd_kernel_ep_scatter_2[(grid,)](
        recv_topk.shape[0],
        expert_start_loc,
        recv_x,
        recv_x.stride(0),
        recv_x.stride(1),
        recv_x_scale,
        recv_x_scale.stride(0),
        recv_x_scale.stride(1),
        recv_topk,
        recv_topk.stride(0),
        recv_topk.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        output_tensor_scale,
        output_tensor_scale.stride(0),
        output_tensor_scale.stride(1),
        output_index,
        output_index.stride(0),
        output_index.stride(1),
        topk_num=recv_topk.shape[1],
        expert_map=expert_map,
        HAS_EXPERT_MAP=expert_map is not None,
        num_warps=num_warps,
        HIDDEN_SIZE=hidden_size,
        HIDDEN_SIZE_PAD=triton.next_power_of_2(hidden_size),
        SCALE_HIDDEN_SIZE=scale_hidden_size,
        SCALE_HIDDEN_SIZE_PAD=triton.next_power_of_2(scale_hidden_size),
        PACK_UE8M0=pack_ue8m0,
        SCALE_PACKED_SIZE=scale_packed_size,
        SCALE_PACKED_SIZE_PAD=triton.next_power_of_2(scale_packed_size),
    )
    return


@triton.jit
def _fwd_kernel_ep_gather(
    total_token_num,
    input_tensor,
    input_tensor_stride0,
    input_tensor_stride1,
    recv_topk_ids,
    recv_topk_ids_stride0,
    recv_topk_ids_stride1,
    recv_topk_weight,
    recv_topk_weight_stride0,
    recv_topk_weight_stride1,
    input_index,
    input_index_stride0,
    input_index_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    topk_num: tl.constexpr,
    expert_map,
    HAS_EXPERT_MAP: tl.constexpr,
    HAS_INPUT_INDEX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    cur_block = tl.program_id(0)
    start_cur_token = tl.program_id(1)
    grid_num = tl.num_programs(1)

    for cur_token in range(start_cur_token, total_token_num, grid_num):
        off_d = tl.arange(0, BLOCK_D)
        accumulator = tl.zeros([BLOCK_D], dtype=tl.float32)
        for topk_index in range(0, topk_num):
            expert_id = tl.load(
                recv_topk_ids + cur_token * recv_topk_ids_stride0 + topk_index
            )

            if HAS_EXPERT_MAP:
                expert_id = apply_expert_map(expert_id, expert_map)

            if expert_id >= 0:
                source_token_index = cur_token
                if HAS_INPUT_INDEX:
                    source_token_index = tl.load(
                        input_index + cur_token * input_index_stride0 + topk_index
                    )
                source_token_index_i64 = tl.cast(source_token_index, tl.int64)
                acc_weight = tl.load(
                    recv_topk_weight + cur_token * recv_topk_weight_stride0 + topk_index
                )
                tmp = tl.load(
                    input_tensor
                    + source_token_index_i64 * input_tensor_stride0
                    + cur_block * BLOCK_D
                    + off_d
                )
                accumulator += tmp.to(tl.float32) * acc_weight

        tl.store(
            output_tensor
            + tl.cast(cur_token, tl.int64) * output_tensor_stride0
            + cur_block * BLOCK_D
            + off_d,
            accumulator.to(output_tensor.dtype.element_ty),
        )


@torch.no_grad()
def ep_gather(
    input_tensor: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weight: torch.Tensor,
    input_index: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    output_tensor: torch.Tensor,
):
    if input_index is None:
        assert recv_topk_ids.size(1) == 1
        assert input_tensor.shape == output_tensor.shape
    num_warps = 2
    num_tokens = output_tensor.shape[0]
    hidden_size = input_tensor.shape[1]
    BLOCK_D = math.gcd(hidden_size, 1024)
    assert hidden_size % BLOCK_D == 0
    grid = (triton.cdiv(hidden_size, BLOCK_D), min(num_tokens, 1024))

    _fwd_kernel_ep_gather[grid](
        num_tokens,
        input_tensor,
        input_tensor.stride(0),
        input_tensor.stride(1),
        recv_topk_ids,
        recv_topk_ids.stride(0),
        recv_topk_ids.stride(1),
        recv_topk_weight,
        recv_topk_weight.stride(0),
        recv_topk_weight.stride(1),
        input_index,
        input_index.stride(0) if input_index is not None else 0,
        input_index.stride(1) if input_index is not None else 0,
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        topk_num=recv_topk_ids.shape[1],
        expert_map=expert_map,
        HAS_EXPERT_MAP=expert_map is not None,
        HAS_INPUT_INDEX=input_index is not None,
        num_warps=num_warps,
        BLOCK_D=BLOCK_D,
    )
    return


def deepgemm_moe_permute(
    aq: torch.Tensor,
    aq_scale: torch.Tensor | None,
    topk_ids: torch.Tensor,
    local_num_experts: int,
    expert_map: torch.Tensor | None,
    expert_tokens_meta: mk.ExpertTokensMetadata | None,
    aq_out: torch.Tensor | None = None,
    block_size: int | None = None,
    use_psum_layout: bool = False,
    pack_fp32_ue8m0: bool = False,
):
    assert aq.ndim == 2
    assert topk_ids.dtype.is_signed, "The kernel uses -1 to represent invalid topk_ids"
    H = aq.size(1)
    device = aq.device

    block_m, block_k = get_mk_alignment_for_contiguous_layout()
    # The activation-scale group size may differ from the M/K tile alignment
    # (e.g. MXFP8 uses a 32-element scale group while block_k stays 128).
    if block_size is not None:
        block_k = block_size

    M_sum, align_used = compute_aligned_M_and_alignment(
        M=topk_ids.size(0),
        num_topk=topk_ids.size(1),
        local_num_experts=local_num_experts,
        alignment=block_m,
        expert_tokens_meta=expert_tokens_meta,
    )

    expert_start_loc = torch.empty(
        (local_num_experts), device=device, dtype=torch.int32
    )

    assert aq_out is None or aq_out.shape == (M_sum, H)
    if aq_out is None:
        dtype = torch.float8_e4m3fn if aq_scale is None else aq.dtype
        aq_out = torch.empty((M_sum, H), device=device, dtype=dtype)

    # uint8 UE8M0 (MXFP8) -> scatter packs into DeepGEMM's int32 MN-major
    # TMA-aligned layout; float32 (FP8/FP4) scattered row-major as-is.
    pack_ue8m0 = aq_scale is not None and aq_scale.dtype == torch.uint8
    sf_k = H // block_k
    if pack_fp32_ue8m0:
        # Keep unwritten PSUM gaps finite (0xff is NaN in E8M0).
        aq_scale_out = torch.zeros(
            ((sf_k + 3) // 4, round_up(M_sum, 4)), device=device, dtype=torch.int32
        ).T[:M_sum]
    elif pack_ue8m0:
        packed_sf_k = (sf_k + 3) // 4
        tma_aligned_mn = round_up(M_sum, 4)
        aq_scale_out = torch.empty_strided(
            (M_sum, packed_sf_k),
            (1, tma_aligned_mn),
            device=device,
            dtype=torch.int32,
        )
    else:
        aq_scale_out = torch.zeros((M_sum, sf_k), device=device, dtype=torch.float32)

    if use_psum_layout:
        grouped_layout = torch.empty(
            (local_num_experts,), device=device, dtype=torch.int32
        )
    else:
        # Negative expert IDs mark padding for the contiguous scheduler.
        grouped_layout = torch.full(
            (M_sum,), fill_value=-1, device=device, dtype=torch.int32
        )
    inv_perm = torch.empty(topk_ids.shape, device=device, dtype=torch.int32)

    expert_num_tokens = None
    if expert_tokens_meta is not None:
        expert_num_tokens = expert_tokens_meta.expert_num_tokens
    if expert_num_tokens is None:
        # A DeepEP v2 cudagraph-decode carrier leaves expert_num_tokens None
        # (no CPU sync in that mode); count locally as in the meta-absent case.
        expert_num_tokens = count_expert_num_tokens(
            topk_ids, local_num_experts, expert_map
        )

    ep_scatter(
        recv_x=aq,
        recv_x_scale=aq_scale,
        recv_topk=topk_ids,
        num_recv_tokens_per_expert=expert_num_tokens,
        expert_start_loc=expert_start_loc,
        expert_map=expert_map,
        output_tensor=aq_out,
        output_tensor_scale=aq_scale_out,
        m_indices=grouped_layout,
        output_index=inv_perm,
        align_m=align_used,
        block_size=block_k,
        pack_ue8m0=pack_ue8m0,
        use_psum_layout=use_psum_layout,
        pack_fp32_ue8m0=pack_fp32_ue8m0,
    )

    return aq_out, aq_scale_out, grouped_layout, inv_perm, align_used


def deepgemm_unpermute_and_reduce(
    a: torch.Tensor,  # Grouped gemm output
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_perm: torch.Tensor,
    expert_map: torch.Tensor | None,
    output: torch.Tensor,
):
    return ep_gather(
        input_tensor=a,
        recv_topk_ids=topk_ids,
        recv_topk_weight=topk_weights,
        input_index=inv_perm,
        expert_map=expert_map,
        output_tensor=output,
    )
