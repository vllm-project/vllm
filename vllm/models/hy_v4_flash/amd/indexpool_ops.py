# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coarse IndexPool mathematics, independent of cache allocation."""

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

INDEX_DIM = 128


def fwht_quantize(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if vectors.ndim != 2 or vectors.shape[1] != INDEX_DIM:
        raise ValueError("IndexPool quantization requires [rows, 128] vectors")
    fp8_dtype = current_platform.fp8_dtype()
    fp8_max = torch.finfo(fp8_dtype).max
    x = vectors.float()
    stride = 1
    while stride < INDEX_DIM:
        pairs = x.reshape(-1, 2, stride)
        left, right = pairs[:, 0], pairs[:, 1]
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    x = x * INDEX_DIM**-0.5
    scale = torch.exp2(
        torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / fp8_max))
    )
    quant = (x / scale[:, None]).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return quant, scale


def gated_pool(values, gates, ape, norm_weight, eps):
    probabilities = (gates.float() + ape.float()).softmax(1)
    pooled = (values.float() * probabilities).sum(1)
    return F.rms_norm(pooled, (INDEX_DIM,), norm_weight.float(), eps)


def rope_inverse_frequencies(rope_dim, parameters, device=None):
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = parameters.get("rope_theta", 10000.0)
    return theta ** (
        -torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim
    )


def rotate_indexer(x, positions, rope_dim, parameters, inverse=None):
    if rope_dim == 0:
        return x
    if inverse is None:
        inverse = rope_inverse_frequencies(rope_dim, parameters, x.device)
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse
    else:
        section = parameters.get("mrope_section")
        if positions.shape[0] != 3 or section is None or sum(section) * 2 != rope_dim:
            raise ValueError("IndexPool requires valid three-axis MRoPE sections")
        planes = positions.float()[:, :, None] * inverse
        if parameters.get("mrope_interleaved", True):
            frequency = apply_interleaved_rope(planes, section)
        else:
            parts, offset = [], 0
            for axis, width in enumerate(section):
                parts.append(planes[axis, :, offset : offset + width])
                offset += width
            frequency = torch.cat(parts, -1)
    nope, pe = x.split((x.shape[-1] - rope_dim, rope_dim), dim=-1)
    pe = (
        pe.reshape(*pe.shape[:-1], rope_dim // 2, 2).transpose(-2, -1).reshape(pe.shape)
    )
    frequency = torch.cat((frequency, frequency), -1)
    if pe.ndim == 3:
        frequency = frequency[:, None]
    left, right = pe.float().chunk(2, dim=-1)
    rotated = (
        pe.float() * frequency.cos() + torch.cat((-right, left), -1) * frequency.sin()
    )
    return torch.cat((nope, rotated.to(x.dtype)), dim=-1)


@triton.jit(do_not_specialize=["groups"])
def _expand_groups_kernel(
    out_ptr,
    group_ids_ptr,
    positions_ptr,
    active_ptr,
    group_stride,
    out_stride,
    groups,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
):
    # One program per token: the members of its selected groups, then its current
    # partial group up to the position, packed to the front; the rest is -1.
    token = tl.program_id(0).to(tl.int64)
    position = tl.load(positions_ptr + token).to(tl.int64)
    live = position >= 0
    if HAS_ACTIVE:
        live = live & (tl.load(active_ptr + token) != 0)
    upper = tl.where(position >= 0, position // RATIO, -1)
    j = tl.arange(0, BLOCK).to(tl.int64)
    history_len = groups * RATIO
    in_history = j < history_len
    group = tl.load(
        group_ids_ptr + token * group_stride + j // RATIO, mask=in_history, other=-1
    ).to(tl.int64)
    history_ok = in_history & (group >= 0) & (group < upper) & live
    tail = upper * RATIO + (j - history_len)
    tail_ok = (j >= history_len) & (j < history_len + RATIO) & live & (tail <= position)
    valid = history_ok | tail_ok
    candidate = tl.where(history_ok, group * RATIO + j % RATIO, tail)
    destination = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    num_valid = tl.sum(valid.to(tl.int32), axis=0)
    tl.store(
        out_ptr + token * out_stride + destination, candidate.to(tl.int32), mask=valid
    )
    tl.store(
        out_ptr + token * out_stride + j,
        tl.full((BLOCK,), -1, tl.int32),
        mask=(j >= num_valid) & (j < history_len + RATIO),
    )


def expand_groups(group_ids, positions, ratio, active=None):
    # The kernel walks each row's groups and the per-token vectors with unit stride.
    group_ids, positions = group_ids.contiguous(), positions.contiguous()
    active = None if active is None else active.contiguous()
    rows, groups = group_ids.shape
    width = groups * ratio + ratio
    out = torch.empty((rows, width), dtype=torch.int32, device=group_ids.device)
    if rows:
        _expand_groups_kernel[(rows,)](
            out,
            group_ids,
            positions,
            positions if active is None else active,
            group_ids.stride(0),
            out.stride(0),
            groups,
            RATIO=ratio,
            BLOCK=triton.next_power_of_2(width),
            HAS_ACTIVE=active is not None,
        )
    return out


def select_groups(logits, upper, budget):
    columns = torch.arange(logits.shape[1], device=logits.device)
    scores = logits.masked_fill(columns[None] >= upper[:, None], -torch.inf)
    count = min(budget, logits.shape[1])
    values, indices = scores.topk(count, dim=-1)
    sentinel = torch.iinfo(torch.int32).max
    indices = torch.where(values != -torch.inf, indices, sentinel).int()
    indices = indices.sort(dim=-1).values
    indices.masked_fill_(indices == sentinel, -1)
    return F.pad(indices, (0, budget - count), value=-1)


_SELECT_BLOCK = 8192


# The width follows the context length in eager mode; keep it runtime.
@triton.jit(do_not_specialize=["width"])
def _select_groups_kernel(
    Out,
    OutScores,
    Scores,
    Columns,
    Upper,
    width,
    BUDGET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Keep each block's BUDGET highest scores above -inf, ties by lowest position.

    They fill the block's BUDGET output slots in position order; unused slots
    hold -1 and -inf.
    """
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    bound = width
    if Upper is not None:
        bound = tl.minimum(tl.load(Upper + row), width)
    index = block * BLOCK + tl.arange(0, BLOCK)
    score = tl.load(Scores + row * width + index, index < bound, float("-inf"))
    # Unsigned keys in the order of torch.topk: NaN above +inf, -0.0 below +0.0.
    bits = score.to(tl.uint32, bitcast=True)
    key = tl.where(bits >= 0x80000000, ~bits, bits | 0x80000000)
    key = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, key)
    neg_inf_key: tl.constexpr = 0x007FFFFF
    threshold = tl.full((), neg_inf_key, tl.uint32)
    ties_kept = tl.full((), 0, tl.int32)
    if tl.sum((key > neg_inf_key).to(tl.int32), 0) > BUDGET:
        threshold = tl.full((), 0, tl.uint32)
        above = tl.full((), 0, tl.int32)
        for shift in tl.static_range(31, -1, -1):
            candidate = threshold | (1 << shift)
            reaching = tl.sum((key >= candidate).to(tl.int32), 0)
            threshold = tl.where(reaching >= BUDGET, candidate, threshold)
            above = tl.where(reaching >= BUDGET, above, reaching)
        ties_kept = BUDGET - above
    tie = key == threshold
    keep = (key > threshold) | (tie & (tl.cumsum(tie.to(tl.int32), 0) <= ties_kept))
    slot = tl.cumsum(keep.to(tl.int32), 0) - 1
    kept = tl.sum(keep.to(tl.int32), 0)
    column = index
    if Columns is not None:
        column = tl.load(Columns + row * width + index, keep, -1)
    out = (row * tl.num_programs(1) + block) * BUDGET
    lane = tl.arange(0, BLOCK)
    unused = (lane >= kept) & (lane < BUDGET)
    tl.store(Out + out + slot, column, keep)
    tl.store(Out + out + lane, tl.full((BLOCK,), -1, tl.int32), unused)
    if OutScores is not None:
        tl.store(OutScores + out + slot, score, keep)
        tl.store(
            OutScores + out + lane,
            tl.full((BLOCK,), float("-inf"), tl.float32),
            unused,
        )


def select_groups_triton(logits, upper, budget):
    """`select_groups` in Triton launches, with equal scores kept by lowest column."""
    scores, upper = logits.contiguous(), upper.contiguous()
    rows = scores.shape[0]
    # Each pass must shrink the row, so a block holds at least two budgets.
    block = triton.next_power_of_2(max(_SELECT_BLOCK, 2 * budget))
    columns = None
    while True:
        width = scores.shape[1]
        blocks = max(1, triton.cdiv(width, block))
        kept = torch.empty(
            (rows, blocks * budget), dtype=torch.int32, device=scores.device
        )
        kept_scores = torch.empty_like(kept, dtype=scores.dtype) if blocks > 1 else None
        if rows:
            _select_groups_kernel[(rows, blocks)](
                kept,
                kept_scores,
                scores,
                columns,
                upper,
                width,
                BUDGET=budget,
                BLOCK=block,
            )
        if blocks == 1:
            return kept
        assert kept_scores is not None
        scores, columns, upper = kept_scores, kept, None


@triton.jit
def _scatter_rows(
    Dst,
    Src,
    Offsets,
    SRC_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offset = tl.load(Offsets + row)
    if offset >= 0:
        columns = tl.arange(0, BLOCK)
        value = tl.load(Src + row * SRC_STRIDE + columns, columns < WIDTH, 0)
        tl.store(Dst + offset + columns, value, columns < WIDTH)


def write_pool(cache, table, owners, groups, active, quant, scales):
    if groups.numel() == 0:
        return
    page_size = cache.shape[1]
    columns = (groups // page_size).clamp(0, table.shape[1] - 1)
    base = table[owners, columns].long() * cache.stride(0)
    row = groups % page_size
    _scatter_rows[(groups.numel(),)](
        cache,
        quant.view(torch.uint8),
        torch.where(active, base + row * INDEX_DIM, -1),
        quant.stride(0),
        INDEX_DIM,
        INDEX_DIM,
    )
    _scatter_rows[(groups.numel(),)](
        cache,
        scales.contiguous().view(torch.uint8),
        torch.where(active, base + page_size * INDEX_DIM + row * 4, -1),
        4,
        4,
        4,
    )
