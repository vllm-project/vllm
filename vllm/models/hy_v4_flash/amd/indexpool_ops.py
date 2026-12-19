# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coarse IndexPool mathematics, independent of cache allocation."""

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.triton_utils import tl, triton

INDEX_DIM = 128
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def fwht_quantize(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if vectors.ndim != 2 or vectors.shape[1] != INDEX_DIM:
        raise ValueError("IndexPool quantization requires [rows, 128] vectors")
    x = vectors.float()
    stride = 1
    while stride < INDEX_DIM:
        pairs = x.reshape(-1, 2, stride)
        left, right = pairs[:, 0], pairs[:, 1]
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    x = x * INDEX_DIM**-0.5
    scale = torch.exp2(
        torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / FP8_MAX))
    )
    quant = (x / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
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
    # One program per token: selected groups expand to their member tokens,
    # then the current partial group up to the position; live entries are
    # packed to the front and the rest of the row is -1.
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
    tl.store(out_ptr + token * out_stride + destination, candidate.to(tl.int32), mask=valid)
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
