# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read committed carry before retaining new speculative IndexPool keys."""

import torch

from vllm.triton_utils import tl, triton


# Batch, token and slot counts change every step, so they stay runtime
# arguments instead of triggering a recompile per value.
@triton.jit(do_not_specialize=["BATCH"])
def _group_prefix(Starts, Lengths, Ends, BATCH, R: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.arange(0, BLOCK)
    start = tl.load(Starts + request, request < BATCH, 0)
    end = tl.load(Starts + request + 1, request < BATCH, 0)
    length = tl.load(Lengths + request, request < BATCH, 0)
    context = length - (end - start)
    live = (request < BATCH) & (end > start) & (context >= 0)
    count = tl.where(live, length // R - tl.maximum(context, 0) // R, 0)
    tl.store(Ends + request, tl.cumsum(count), request < BATCH)


@triton.jit(do_not_specialize=["BATCH", "TOKENS", "SLOTS", "POS_PLANE"])
def _gather_groups(
    Keys,
    Positions,
    Tail,
    Table,
    Starts,
    Lengths,
    Ends,
    Raw,
    XYZ,
    Requests,
    Groups,
    Live,
    BATCH,
    TOKENS,
    SLOTS,
    R: tl.constexpr,
    RING: tl.constexpr,
    KEY_ROW: tl.constexpr,
    KEY_COL: tl.constexpr,
    POS_PLANE,
    POS_TOKEN: tl.constexpr,
    THREE: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    TAIL_ROW: tl.constexpr,
    TABLE_ROW: tl.constexpr,
):
    slot = tl.program_id(0)
    lo, hi = 0, BATCH
    while lo < hi:
        mid = (lo + hi) // 2
        end_count = tl.load(Ends + mid, mid < BATCH, 2147483647)
        left = slot < end_count
        hi = tl.where(left, mid, hi)
        lo = tl.where(left, lo, mid + 1)
    live = lo < BATCH
    request = tl.minimum(lo, BATCH - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = tl.maximum(length - (end - start), 0)
    previous = tl.load(Ends + request - 1, request > 0, 0)
    group = context // R + slot - previous
    first = group * R
    block = tl.load(Table + request * TABLE_ROW, live, 0).to(tl.int64)
    member = first + tl.arange(0, R)
    channel = tl.arange(0, 128)
    old = member < context
    source = start + member - context
    retained = tl.load(
        Tail
        + block * TAIL_BLOCK
        + (member % RING)[:, None] * TAIL_ROW
        + channel[None, :],
        live & old[:, None],
        0,
    )
    current = tl.load(
        Keys + source[:, None] * KEY_ROW + channel[None, :] * KEY_COL,
        live & ~old[:, None] & (source[:, None] >= 0) & (source[:, None] < TOKENS),
        0,
    )
    tl.store(
        Raw + slot * R * 128 + tl.arange(0, R)[:, None] * 128 + channel[None, :],
        tl.where(old[:, None], retained, current),
    )
    axis = tl.arange(0, 4)
    retained_xyz = tl.load(
        Tail + block * TAIL_BLOCK + (first % RING) * TAIL_ROW + 128 + axis,
        live & (first < context) & (axis < 3),
        0,
    ).to(tl.int64)
    source_first = start + first - context
    if THREE:
        position = tl.load(
            Positions + axis * POS_PLANE + source_first * POS_TOKEN,
            live & (first >= context) & (axis < 3),
            0,
        ).to(tl.int64)
    else:
        position = tl.load(
            Positions + source_first * POS_TOKEN,
            live & (first >= context),
            0,
        ).to(tl.int64)
    coordinates = tl.where(first < context, retained_xyz, position)
    tl.store(XYZ + axis * SLOTS + slot, tl.where(live, coordinates, 0), axis < 3)
    tl.store(Requests + slot, request)
    tl.store(Groups + slot, group)
    tl.store(Live + slot, live)


@triton.jit(do_not_specialize=["BATCH", "TOKENS"])
def _query_metadata(
    Starts,
    Lengths,
    Table,
    Owner,
    Logical,
    Upper,
    ScoreLengths,
    TokenTable,
    Live,
    BATCH,
    TOKENS,
    TABLE_ROW,
    TABLE_COLS,
    SEARCH_STEPS: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), BATCH, tl.int32)
    for _ in range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        end = tl.load(Starts + mid + 1, mid < BATCH, 2147483647)
        left = token < end
        hi = tl.where(left, mid, hi)
        lo = tl.where(left, lo, mid + 1)
    request = tl.minimum(lo, BATCH - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = length - (end - start)
    live = (lo < BATCH) & (end > start) & (context >= 0)
    logical = tl.maximum(context, 0).to(tl.int64) + token - start
    upper = tl.where(live, logical // R, 0)
    valid = token < TOKENS
    tl.store(Owner + token, request, valid)
    tl.store(Logical + token, logical, valid)
    tl.store(Upper + token, upper, valid)
    tl.store(ScoreLengths + token, tl.maximum(upper, 1), valid)
    tl.store(Live + token, live, valid)
    source = Table + request.to(tl.int64)[:, None] * TABLE_ROW
    target = TokenTable + token.to(tl.int64)[:, None] * TABLE_COLS
    for begin in range(0, TABLE_COLS, COLS):
        column = begin + tl.arange(0, COLS)[None, :]
        mask = valid[:, None] & (column < TABLE_COLS)
        tl.store(target + column, tl.load(source + column, mask, 0), mask)


@triton.jit(do_not_specialize=["POS_PLANE"])
def _write_tails(
    Keys,
    Positions,
    Tail,
    Table,
    Starts,
    Lengths,
    RING: tl.constexpr,
    KEY_ROW: tl.constexpr,
    KEY_COL: tl.constexpr,
    POS_PLANE,
    POS_TOKEN: tl.constexpr,
    THREE: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    TAIL_ROW: tl.constexpr,
    TABLE_ROW: tl.constexpr,
):
    request, offset = tl.program_id(0), tl.program_id(1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = length - (end - start)
    token = length - RING + offset
    live = (end > start) & (context >= 0) & (token >= context)
    source = start + token - context
    block = tl.load(Table + request * TABLE_ROW, live, 0).to(tl.int64)
    channel = tl.arange(0, 256)
    key = tl.load(
        Keys + source * KEY_ROW + channel * KEY_COL,
        live & (channel < 128),
        0,
    ).to(tl.float32)
    if THREE:
        axis = tl.maximum(channel - 128, 0)
        position = tl.load(
            Positions + axis * POS_PLANE + source * POS_TOKEN,
            live & (channel >= 128) & (channel < 131),
            0,
        ).to(tl.float32)
    else:
        position = tl.load(Positions + source * POS_TOKEN, live, 0).to(tl.float32)
    tl.store(
        Tail + block * TAIL_BLOCK + (token % RING) * TAIL_ROW + channel,
        tl.where(channel < 128, key, position),
        live & (channel < 131),
    )


def prepare_groups(
    keys, positions, tail, table, pool_table, starts, lengths, tokens, ratio
):
    """Gather the groups to pool and the per-query scoring metadata.

    Raw group keys come back in FP32 for the key projections, and
    `pool_table` rows are gathered per query so paged MQA scoring can read
    them directly.
    """
    return (
        *prepare_pool_groups(
            keys, positions, tail, table, starts, lengths, tokens, ratio
        ),
        *prepare_query_metadata(pool_table, starts, lengths, tokens, ratio),
    )


def prepare_pool_groups(keys, positions, tail, table, starts, lengths, tokens, ratio):
    """Reserve bounded group slots and mask incomplete or padded groups on GPU."""
    batch, device = lengths.numel(), keys.device
    slots = (tokens + batch * (ratio - 1)) // ratio
    prefix = torch.empty(batch, dtype=torch.int32, device=device)
    raw = torch.empty((slots, ratio, 128), dtype=torch.float32, device=device)
    coordinates = torch.empty((3, slots), dtype=torch.int64, device=device)
    requests = torch.empty(slots, dtype=torch.int32, device=device)
    groups = torch.empty(slots, dtype=torch.int64, device=device)
    group_live = torch.empty(slots, dtype=torch.bool, device=device)
    if batch:
        _group_prefix[(1,)](
            starts, lengths, prefix, batch, ratio, triton.next_power_of_2(batch)
        )
    if slots:
        _gather_groups[(slots,)](
            keys,
            positions,
            tail,
            table,
            starts,
            lengths,
            prefix,
            raw,
            coordinates,
            requests,
            groups,
            group_live,
            batch,
            tokens,
            slots,
            ratio,
            tail.shape[1],
            keys.stride(0),
            keys.stride(1),
            positions.stride(0) if positions.ndim == 2 else 0,
            positions.stride(-1),
            positions.ndim == 2,
            tail.stride(0),
            tail.stride(1),
            table.stride(0),
        )
    group_positions = coordinates if positions.ndim == 2 else coordinates[0]
    return (
        raw,
        group_positions,
        requests,
        groups,
        group_live,
    )


def prepare_query_metadata(pool_table, starts, lengths, tokens, ratio):
    batch, device = lengths.numel(), lengths.device
    owner = torch.empty(tokens, dtype=torch.int32, device=device)
    logical = torch.empty(tokens, dtype=torch.int64, device=device)
    upper = torch.empty(tokens, dtype=torch.int32, device=device)
    score_lengths = torch.empty((tokens, 1), dtype=torch.int32, device=device)
    token_table = torch.empty(
        (tokens, pool_table.shape[1]), dtype=pool_table.dtype, device=device
    )
    token_live = torch.empty(tokens, dtype=torch.bool, device=device)
    if tokens:
        assert pool_table.stride(1) == 1
        _query_metadata[(triton.cdiv(tokens, 64),)](
            starts,
            lengths,
            pool_table,
            owner,
            logical,
            upper,
            score_lengths,
            token_table,
            token_live,
            batch,
            tokens,
            pool_table.stride(0),
            pool_table.shape[1],
            (batch + 1).bit_length(),
            ratio,
            64,
            64,
        )
    return (
        owner,
        logical,
        upper,
        score_lengths,
        token_table,
        token_live,
    )


def write_tails(keys, positions, tail, table, starts, lengths):
    if lengths.numel():
        _write_tails[(lengths.numel(), tail.shape[1])](
            keys,
            positions,
            tail,
            table,
            starts,
            lengths,
            tail.shape[1],
            keys.stride(0),
            keys.stride(1),
            positions.stride(0) if positions.ndim == 2 else 0,
            positions.stride(-1),
            positions.ndim == 2,
            tail.stride(0),
            tail.stride(1),
            table.stride(0),
        )
