# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-shape, device-only Ling CSA decode cache operations."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _hadamard_fp8_kernel(x, quant, scales, D: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, D)
    offset = row * D + lane
    value = tl.load(x + offset).to(tl.float32)
    for stage in tl.static_range(7):
        stride = 1 << stage
        partner = tl.gather(value, lane ^ stride, 0)
        value = tl.where((lane & stride) == 0, value + partner, partner - value)
    # Match the standalone rotation's BF16 rounding before deriving its scale.
    value = (value * 0.08838834764831845).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(value), 0)
    raw = tl.div_rn(tl.maximum(amax, 1e-4), 448.0)
    bits = raw.to(tl.uint32, bitcast=True)
    exp = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    tl.store(scales + row, scale)
    scaled = value / scale
    tl.store(quant + offset, tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv))


def hadamard_quant_128(x):
    x = x.contiguous()
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    _hadamard_fp8_kernel[(scales.numel(),)](x, q, scales, 128, num_warps=4)
    return q, scales


@triton.jit
def _csa_order_key(x):
    bits = x.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, ~bits, bits ^ (-2147483648))


@triton.jit
def _emit_csa_row(
    scores,
    dest,
    length,
    complete,
    R: tl.constexpr,
    K: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    t = tl.arange(0, OUT_BLOCK)
    if complete <= K:
        tl.store(dest + t, tl.where(t < length, t, -1), t < K * R + R - 1)
    else:
        # Find the Kth largest bit pattern, looking only at complete blocks.
        prefix = 0
        need = K
        bins = tl.arange(0, 256)
        lane = tl.arange(0, TILE)
        for digit in tl.static_range(4):
            shift = 24 - digit * 8
            mask = 0 if digit == 0 else -(1 << (shift + 8))
            hist = tl.full((256,), 0, tl.int32)
            for start in range(0, complete, TILE):
                col = start + lane
                v = tl.load(scores + col, col < complete, other=0.0)
                key = _csa_order_key(v)
                active = (col < complete) & ((key & mask) == prefix)
                bucket = 255 - ((key >> shift) & 255)
                counts = tl.histogram(tl.where(active, bucket, 0), 256)
                hist += tl.where(
                    bins == 0, counts - tl.sum((~active).to(tl.int32)), counts
                )
            cumulative = tl.cumsum(hist)
            selected = tl.min(tl.where(cumulative >= need, bins, 256))
            need -= tl.sum(tl.where(bins < selected, hist, 0))
            prefix |= (255 - selected) << shift

        # Emit in logical order. Among equal scores, earlier blocks win.
        written = 0
        for start in range(0, complete, TILE):
            col = start + lane
            key = _csa_order_key(tl.load(scores + col, col < complete, other=0.0))
            tied = (col < complete) & (key == prefix)
            take = (col < complete) & (
                ((key ^ (-2147483648)) > (prefix ^ (-2147483648)))
                | (tied & (tl.cumsum(tied.to(tl.int32)) <= need))
            )
            slot = written + tl.cumsum(take.to(tl.int32)) - 1
            for member in tl.static_range(R):
                tl.store(dest + slot * R + member, col * R + member, take)
            written += tl.sum(take.to(tl.int32))
            need -= tl.sum(tied.to(tl.int32))
        tail = tl.arange(0, triton.next_power_of_2(R))
        tl.store(
            dest + K * R + tail,
            tl.where(tail < length % R, complete * R + tail, -1),
            tail < R - 1,
        )


@triton.jit
def _select_decode_indices(
    scores,
    logical,
    valid,
    out,
    out_stride: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    length = tl.where(tl.load(valid + row), tl.load(logical + row) + 1, 0).to(tl.int32)
    complete = tl.minimum(length // R, N)
    dest = out + row * out_stride
    _emit_csa_row(scores + row * N, dest, length, complete, R, K, OUT_BLOCK, TILE)


def select_decode_indices(scores, logical, valid, output, ratio, budget):
    _select_decode_indices[(scores.shape[0],)](
        scores,
        logical,
        valid,
        output,
        output.stride(0),
        scores.shape[1],
        ratio,
        budget // ratio,
        triton.next_power_of_2(budget + ratio - 1),
        1024,
        num_warps=8,
    )


@triton.jit
def _update_ring(
    packed,
    positions,
    logical,
    requests,
    table,
    ring,
    pos_ring,
    grouped,
    anchors,
    valid_out,
    table_stride: tl.constexpr,
    ring_s0: tl.constexpr,
    ring_s1: tl.constexpr,
    pos_s0: tl.constexpr,
    pos_s1: tl.constexpr,
    R: tl.constexpr,
    RP: tl.constexpr,
    D: tl.constexpr,
    HAS_POS: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(requests + row)
    position = tl.load(logical + row)
    slot = tl.load(table + req * table_stride, req >= 0, other=0).to(tl.int64)
    valid = (req >= 0) & (position >= 0) & (slot > 0)
    offset = position % R
    channels = tl.arange(0, 2 * D)
    members = tl.arange(0, RP)
    new = tl.load(packed + row * (2 * D) + channels)
    old = tl.load(
        ring + slot * ring_s0 + members[:, None] * ring_s1 + channels[None, :],
        valid & (members[:, None] < R),
        other=0,
    )
    values = tl.where(members[:, None] == offset, new[None, :], old)
    tl.store(
        grouped + row * R * (2 * D) + members[:, None] * (2 * D) + channels[None, :],
        values,
        members[:, None] < R,
    )
    # Only incomplete groups occupy the ring; preserve the reference's spare row.
    tl.store(
        ring + slot * ring_s0 + offset * ring_s1 + channels,
        new,
        valid & (offset < R - 1),
    )
    axes = tl.arange(0, 4)
    if HAS_POS:
        current = tl.load(positions + row * 3 + axes, axes < 3, other=0)
        first = tl.load(pos_ring + slot * pos_s0 + axes, valid & (axes < 3), other=0)
        first = tl.where(offset == 0, current, first)
        tl.store(
            pos_ring + slot * pos_s0 + offset * pos_s1 + axes,
            current,
            valid & (axes < 3) & (offset < R - 1),
        )
    else:
        first = position - offset + tl.zeros((4,), tl.int64)
    tl.store(anchors + row * 3 + axes, tl.where(valid, first, 0), axes < 3)
    tl.store(valid_out + row, valid)


@triton.jit
def _store_completed(
    rows,
    logical,
    requests,
    valid,
    table,
    cache,
    table_stride: tl.constexpr,
    cache_s0: tl.constexpr,
    cache_s1: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    position = tl.load(logical + row)
    req = tl.load(requests + row)
    complete = tl.load(valid + row) & ((position + 1) % R == 0)
    group = position // R
    page = tl.load(table + req * table_stride + group // S, complete, other=0).to(
        tl.int64
    )
    offsets = tl.arange(0, BLOCK)
    values = tl.load(rows + row * WIDTH + offsets, offsets < WIDTH, other=0)
    tl.store(
        cache + page * cache_s0 + (group % S) * cache_s1 + offsets,
        values,
        complete & (page > 0) & (offsets < WIDTH),
    )


@triton.jit
def _score_paged_keys(
    query,
    weights,
    logical,
    requests,
    valid,
    table,
    keys,
    scales,
    out,
    query_s0: tl.constexpr,
    query_s1: tl.constexpr,
    query_s2: tl.constexpr,
    weight_s0: tl.constexpr,
    weight_s1: tl.constexpr,
    table_stride: tl.constexpr,
    key_s0: tl.constexpr,
    key_s1: tl.constexpr,
    scale_s0: tl.constexpr,
    scale_s1: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
    SKIP_UP_TO: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * TILE
    blocks = start + tl.arange(0, TILE)
    visible = (tl.load(logical + row) + 1) // R
    if SKIP_UP_TO:  # noqa: SIM102 - remove the metadata branch in score-only calls
        if visible <= SKIP_UP_TO or start >= visible or not tl.load(valid + row):
            return
    req = tl.load(requests + row)
    scores = tl.full((TILE,), 0, tl.float32)
    if tl.load(valid + row) & (req >= 0) & (start < visible):
        mask = (blocks < visible) & (blocks < N)
        pages = tl.load(table + req * table_stride + blocks // S, mask, other=0).to(
            tl.int64
        )
        mask = mask & (pages > 0)
        dim = tl.arange(0, D)
        heads = tl.arange(0, HEAD_TILE)
        q = tl.load(
            query
            + row * query_s0
            + heads[:, None] * query_s1
            + dim[None, :] * query_s2,
            heads[:, None] < H,
            other=0.0,
        )
        k = tl.load(
            keys
            + pages[:, None] * key_s0
            + (blocks % S)[:, None] * key_s1
            + dim[None, :],
            mask[:, None],
            other=0.0,
        )
        scale_ptr = scales + pages * scale_s0 + (blocks % S) * scale_s1
        # Every finite E4M3 input is exactly representable in BF16.
        dots = tl.dot(
            q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16)), out_dtype=tl.float32
        )
        gate = tl.load(
            weights + row * weight_s0 + heads * weight_s1, heads < H, other=0
        )
        scores = tl.sum(tl.maximum(dots, 0.0) * gate[:, None], axis=0)
        scores *= tl.load(scale_ptr, mask, other=0)
    tl.store(out + row * N + blocks, scores, blocks < N)


def update_decode_ring(packed, positions, metadata, ring, position_ring, ratio, dim):
    count = packed.shape[0]
    grouped = torch.empty(
        (count, ratio, 2 * dim), dtype=packed.dtype, device=packed.device
    )
    anchors = torch.empty((count, 3), dtype=torch.int64, device=packed.device)
    valid = torch.empty(count, dtype=torch.bool, device=packed.device)
    _update_ring[(count,)](
        packed,
        positions,
        metadata.logical_positions,
        metadata.token_to_req,
        metadata.block_table,
        ring,
        position_ring if position_ring is not None else anchors,
        grouped,
        anchors,
        valid,
        metadata.block_table.stride(0),
        ring.stride(0),
        ring.stride(1),
        position_ring.stride(0) if position_ring is not None else 0,
        position_ring.stride(1) if position_ring is not None else 0,
        ratio,
        triton.next_power_of_2(ratio),
        dim,
        position_ring is not None,
    )
    return grouped, anchors, valid


def store_decode_keys(cache, fp8, scales, raw, compressed, valid, ratio):
    rows = torch.cat(
        (fp8.view(torch.uint8), scales.reshape(-1, 1).view(torch.uint8)), dim=-1
    ).contiguous()
    _store_completed[(fp8.shape[0],)](
        rows,
        raw.logical_positions,
        raw.token_to_req,
        valid,
        compressed.block_table,
        cache,
        compressed.block_table.stride(0),
        cache.stride(0),
        cache.stride(1),
        ratio,
        compressed.storage_block_size,
        rows.shape[1],
        triton.next_power_of_2(rows.shape[1]),
    )


def score_decode_keys(
    query,
    weights,
    cache,
    logical_positions,
    token_to_req,
    compressed,
    valid,
    ratio,
    max_blocks,
    skip_up_to=0,
):
    count, heads, dim = query.shape
    keys = cache[..., :dim].view(torch.float8_e4m3fn)
    scales = cache[..., dim : dim + 4].view(torch.float32)
    scores = torch.empty((count, max_blocks), dtype=torch.float32, device=query.device)
    tile = 64
    _score_paged_keys[(count, triton.cdiv(max_blocks, tile))](
        query,
        weights,
        logical_positions,
        token_to_req,
        valid,
        compressed.block_table,
        keys,
        scales,
        scores,
        *query.stride(),
        *weights.stride(),
        compressed.block_table.stride(0),
        keys.stride(0),
        keys.stride(1),
        scales.stride(0),
        scales.stride(1),
        ratio,
        compressed.storage_block_size,
        dim,
        heads,
        max(16, triton.next_power_of_2(heads)),
        max_blocks,
        tile,
        skip_up_to,
    )
    return scores
