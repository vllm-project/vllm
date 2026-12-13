# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bookkeeping of FlashInfer's GDP replay decode (`gdp_conv_replay`), enabled
with `--use-replayssm` on a Gated DeltaProduct model.

The op keeps, per mamba block, a checkpoint plus K / U / g history rings and
never advances its own cursors. The model keeps them in one
`GdpReplayTrackers`, shared by every GDP layer, one set per request:

- `base`: conv ring cursor; wraps at the ring's row count.
- `hist_len`: tokens replayed from the checkpoint; flushes at `FLUSH_MIN`.
- `ring_bank`: which half of the banked K / U / g rings holds the history.
- `prev_query_len`: tokens the request ran in its last replay step, 0 after a
  reset (new request or prefill), which marks "nothing to commit".

A request holds one mamba block in each KV-cache group, and every group sees
the same requests and tokens each step, so the cursors are the same in every
group. They are kept once, at the request's block in the first group (the
group of the model's first GDP layer); block ids are unique across groups, so
that column belongs to the request alone.

Each step, one kernel commits the previous step and plans this step's op
inputs for every group (`GdpReplayStep`). The model launches it at the start
of its forward, before any in_proj, so no layer's in_proj -> replay op PDL
chain has it in between; a GDP layer that runs without that plan makes it
itself. Every GDP layer reads its group's plan. The same launch draws the step's
stochastic-rounding seeds, one per GDP layer. The commit sits in the forward,
where the attention metadata carries the previous step's accepted counts, so
the bookkeeping stays inside a captured CUDA graph.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.mamba_utils import PrefixCachePublish, _memcpy_u64_tiled

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

# The op's default flush threshold: a step with hist_len >= FLUSH_MIN folds
# the history into the checkpoint.
FLUSH_MIN = 9

# Set on a step's attention metadata by the first GDP layer of its group to
# run, and the step's plan for the group.
_CLAIMED = "_gdp_replay_claimed"
_STEP = "_gdp_replay_step"

# Rows per program of the after-sampling commit.
_COMMIT_BLOCK = 128

# `gdp_conv_replay_materialize`'s selection, in order in one int32 buffer:
# src and dst block ids [layers, blocks], then ring start, prefix length, ring
# bank and the rows to publish [blocks], then their count [1].
_PUBLISH_BUFFERS = (
    "src", "dst", "ring_start", "prefix", "ring_bank", "active", "num_active"
)  # fmt: skip

# KV-cache groups one launch plans; more take a launch per chunk.
_GROUPS_PER_LAUNCH = 8

# Programs per replay state in the migration's copy, each a slice of the
# state's bytes, so even one moving request spreads over the GPU; and the
# 8-byte words each program copies per iteration.
_MIGRATE_TILES = 8
_MIGRATE_COPY_BLOCK = 1024


@dataclass
class GdpReplayStep:
    """One KV-cache group's `gdp_conv_replay` inputs for one step, `padded`
    rows each (live rows first, then padding rows the op skips)."""

    slots: torch.Tensor  # int32 block ids; NULL_BLOCK_ID on padding rows
    valid_len: torch.Tensor  # int32 tokens per row; 0 on padding rows
    base: torch.Tensor  # int32 cursors after the commit
    hist_len: torch.Tensor
    ring_bank: torch.Tensor
    batch: int  # live rows
    tokens: int  # window width per row
    padded: int
    dst: torch.Tensor | None = None
    """Where each ragged-window token goes in the `batch * tokens`
    rectangle; None when every window is full."""


@triton.jit
def _copy_slots(
    slots_ptr, slot_stride, rows, live, inside, out_ptr, NULL: tl.constexpr
):
    """A group's block-table column into its contiguous op input."""
    slot = tl.load(slots_ptr + rows * slot_stride, mask=live, other=NULL)
    tl.store(out_ptr + rows, slot.to(tl.int32), mask=inside)


# One compile for every batch size and window layout: Triton would otherwise
# specialize the counts and strides on == 1 and on divisibility by 16, and a
# step whose counts fall in a class warmup missed would compile mid-serving.
@triton.jit(
    do_not_specialize=[
        "st0", "st1", "st2", "st3", "st4", "st5", "st6", "st7",
        "out_stride", "batch", "padded", "write_dst",
    ]
)  # fmt: skip
def _commit_step_kernel(
    sp0, st0, sp1, st1, sp2, st2, sp3, st3,
    sp4, st4, sp5, st5, sp6, st6, sp7, st7,
    loc_ptr,
    accepted_ptr,
    base_ptr,
    hist_ptr,
    bank_ptr,
    prev_ptr,
    plan_ptr,
    slots_out_ptr,
    out_stride,
    dst_ptr,
    write_dst,
    rng_ptr,
    seeds_ptr,
    step_slots_ptr,
    step_batch_ptr,
    batch,
    padded,
    modulus,
    NUM_GROUPS: tl.constexpr,
    COMMIT: tl.constexpr,
    COMMIT_NOW: tl.constexpr,
    NUM_SEEDS: tl.constexpr,
    SEED_BLOCK: tl.constexpr,
    TOKENS: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    FLUSH_MIN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """`GdpReplayTrackers.commit` and the step's op inputs for up to 8
    KV-cache groups, whose slot columns are sp0..sp7 (strides st0..st7). With
    COMMIT (the first chunk of groups), it also commits the cursors at group
    0's slots, writes the shared plan rows (valid_len, base, hist_len,
    ring_bank) at plan_ptr, the ragged-window map if `write_dst`, and draws
    the step's NUM_SEEDS seeds. Group g's slots go to slots_out_ptr + g *
    out_stride. Without COMMIT_NOW the previous step was already committed
    after sampling (`commit_sampled`): it only plans, and records the step's
    rows for that commit at step_slots_ptr / step_batch_ptr."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < batch
    inside = rows < padded
    if COMMIT:
        if tl.program_id(0) == 0:
            # Fresh seeds every step: Philox of a per-process key at offsets
            # step * NUM_SEEDS + i, so no seed repeats across steps or layers.
            # Each goes to its own 16-B slot (the op's alignment).
            key = tl.load(rng_ptr)
            count = tl.load(rng_ptr + 1)
            tl.store(rng_ptr + 1, count + 1)
            i = tl.arange(0, SEED_BLOCK)
            seeds = tl.randint(key, count * NUM_SEEDS + i).to(tl.int64) & 0xFFFFFFFF
            tl.store(seeds_ptr + 2 * i, seeds, mask=i < NUM_SEEDS)
        start = tl.load(loc_ptr + rows, mask=live, other=0)
        valid = tl.load(loc_ptr + rows + 1, mask=live, other=0) - start
        if COMMIT_NOW:
            accepted = tl.load(accepted_ptr + rows, mask=live, other=0)
        slot = tl.load(sp0 + rows * st0, mask=live, other=NULL_BLOCK_ID).to(tl.int64)
        base = tl.load(base_ptr + slot, mask=live, other=0)
        hist = tl.load(hist_ptr + slot, mask=live, other=0)
        bank = tl.load(bank_ptr + slot, mask=live, other=0)
        if COMMIT_NOW:
            committed = tl.load(prev_ptr + slot, mask=live, other=0) > 0
            flush = committed & (hist >= FLUSH_MIN)
            base = tl.where(flush, (base + hist) % modulus, base)
            bank = tl.where(flush, bank ^ 1, bank)
            hist = tl.where(committed, tl.where(flush, 0, hist) + accepted, hist)
            tl.store(base_ptr + slot, base, mask=live)
            tl.store(hist_ptr + slot, hist, mask=live)
            tl.store(bank_ptr + slot, bank, mask=live)
        else:
            tl.store(step_slots_ptr + rows, slot.to(tl.int32), mask=live)
            if tl.program_id(0) == 0:
                tl.store(step_batch_ptr, batch)
        tl.store(prev_ptr + slot, valid, mask=live)
        tl.store(plan_ptr + rows, valid, mask=inside)
        tl.store(plan_ptr + out_stride + rows, base, mask=inside)
        tl.store(plan_ptr + 2 * out_stride + rows, hist, mask=inside)
        tl.store(plan_ptr + 3 * out_stride + rows, bank, mask=inside)
        # Ragged windows: token t of request r goes to row r * TOKENS + t of
        # the op's rectangle.
        t = tl.arange(0, TOKEN_BLOCK)[None, :]
        in_window = live[:, None] & (t < valid[:, None]) & (write_dst != 0)
        position = (rows[:, None] * TOKENS + t).to(tl.int64)
        tl.store(dst_ptr + start[:, None] + t, position, mask=in_window)
    _copy_slots(sp0, st0, rows, live, inside, slots_out_ptr, NULL_BLOCK_ID)
    if NUM_GROUPS > 1:
        _copy_slots(
            sp1, st1, rows, live, inside, slots_out_ptr + out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 2:
        _copy_slots(
            sp2, st2, rows, live, inside, slots_out_ptr + 2 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 3:
        _copy_slots(
            sp3, st3, rows, live, inside, slots_out_ptr + 3 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 4:
        _copy_slots(
            sp4, st4, rows, live, inside, slots_out_ptr + 4 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 5:
        _copy_slots(
            sp5, st5, rows, live, inside, slots_out_ptr + 5 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 6:
        _copy_slots(
            sp6, st6, rows, live, inside, slots_out_ptr + 6 * out_stride, NULL_BLOCK_ID
        )
    if NUM_GROUPS > 7:
        _copy_slots(
            sp7, st7, rows, live, inside, slots_out_ptr + 7 * out_stride, NULL_BLOCK_ID
        )


@triton.jit
def _commit_rows(
    rows,
    num_rows,
    step_batch,
    step_slots_ptr,
    num_sampled_ptr,
    trackers_ptr,
    capacity,
    modulus,
    FLUSH_MIN: tl.constexpr,
):
    """`GdpReplayTrackers.commit` of batch `rows` right after sampling: row r
    of the step's plan is batch row r (decoding rows come first), and kept
    max(num_sampled[r], 1) tokens. A block commits once: its prev_query_len
    is cleared. Returns which rows committed, their kept tokens and their
    cursors after the commit."""
    base_ptr, hist_ptr = trackers_ptr, trackers_ptr + capacity
    bank_ptr, prev_ptr = trackers_ptr + 2 * capacity, trackers_ptr + 3 * capacity
    live = (rows < num_rows) & (rows < step_batch)
    slot = tl.load(step_slots_ptr + rows, mask=live, other=0).to(tl.int64)
    committed = live & (tl.load(prev_ptr + slot, mask=live, other=0) > 0)
    accepted = tl.maximum(tl.load(num_sampled_ptr + rows, mask=committed, other=1), 1)
    base = tl.load(base_ptr + slot, mask=committed, other=0)
    hist = tl.load(hist_ptr + slot, mask=committed, other=0)
    bank = tl.load(bank_ptr + slot, mask=committed, other=0)
    flush = hist >= FLUSH_MIN
    base = tl.where(flush, (base + hist) % modulus, base)
    bank = tl.where(flush, bank ^ 1, bank)
    hist = tl.where(flush, 0, hist) + accepted
    tl.store(base_ptr + slot, base, mask=committed)
    tl.store(bank_ptr + slot, bank, mask=committed)
    tl.store(hist_ptr + slot, hist, mask=committed)
    tl.store(prev_ptr + slot, 0, mask=committed)
    return committed, accepted, base, hist, bank


# The after-sampling kernels launch every step on the host's critical path:
# each is compiled once (`GdpReplayTrackers._launcher`) and launched without
# Triton's JIT dispatch, so no argument may specialize the compiled code.
@triton.jit(
    do_not_specialize=[
        "num_sampled_ptr", "num_rows", "step_slots_ptr", "step_batch_ptr",
        "trackers_ptr", "capacity", "modulus",
    ]
)  # fmt: skip
def _commit_sampled_kernel(
    num_sampled_ptr,
    num_rows,
    step_slots_ptr,
    step_batch_ptr,
    trackers_ptr,
    capacity,
    modulus,
    FLUSH_MIN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The commit after sampling (`_commit_rows`), BLOCK rows per program."""
    _commit_rows(
        tl.program_id(0) * BLOCK + tl.arange(0, BLOCK),
        num_rows,
        tl.load(step_batch_ptr),
        step_slots_ptr,
        num_sampled_ptr,
        trackers_ptr,
        capacity,
        modulus,
        FLUSH_MIN,
    )


@triton.jit(
    do_not_specialize=[
        "num_sampled_ptr", "idx_mapping_ptr", "computed_ptr", "live_cols_ptr",
        "num_rows", "step_slots_ptr", "step_batch_ptr", "trackers_ptr",
        "tables_ptr", "layer_groups_ptr", "table_stride", "selection_ptr",
        "modulus", "num_layers", "capacity", "block_size",
    ]
)  # fmt: skip
def _commit_publish_kernel(
    num_sampled_ptr,
    idx_mapping_ptr,
    computed_ptr,
    live_cols_ptr,
    num_rows,
    step_slots_ptr,
    step_batch_ptr,
    trackers_ptr,
    tables_ptr,
    layer_groups_ptr,
    table_stride,
    selection_ptr,
    modulus,
    num_layers,
    capacity,
    block_size,
    FLUSH_MIN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The commit after sampling (`_commit_rows`), and the plan of
    `gdp_conv_replay_materialize` for the rows whose kept tokens crossed a
    block boundary, as Mamba-2's ReplaySSM postprocess does: the state at the
    boundary goes from the live block to the boundary's block, whose trackers
    then read zero (a canonical state). One program, so the rows to publish
    are listed in batch order, with their count. The selection
    (`_PUBLISH_BUFFERS`) is one buffer; its src / dst are [num_layers,
    capacity]: each layer takes its block ids from its group's block table
    (tables_ptr holds each group's address, layer_groups_ptr each layer's
    group); the cursors live in the first table, the first layer's group."""
    src_ptr = selection_ptr
    dst_ptr = src_ptr + num_layers * capacity
    ring_start_ptr = dst_ptr + num_layers * capacity
    prefix_ptr = ring_start_ptr + capacity
    ring_bank_ptr = prefix_ptr + capacity
    active_ptr = ring_bank_ptr + capacity
    num_active_ptr = active_ptr + capacity
    base_ptr, hist_ptr = trackers_ptr, trackers_ptr + capacity
    bank_ptr, prev_ptr = trackers_ptr + 2 * capacity, trackers_ptr + 3 * capacity
    step_batch = tl.load(step_batch_ptr)
    first_table = tl.load(tables_ptr).to(tl.pointer_type(tl.int32))
    published = tl.full((), 0, tl.int32)
    for start in range(0, num_rows, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        committed, accepted, base, hist, bank = _commit_rows(
            rows,
            num_rows,
            step_batch,
            step_slots_ptr,
            num_sampled_ptr,
            trackers_ptr,
            capacity,
            modulus,
            FLUSH_MIN,
        )
        request = tl.load(idx_mapping_ptr + rows, mask=committed, other=0)
        computed = tl.load(computed_ptr + request, mask=committed, other=0)
        # The last block boundary at or before the new token count, and
        # whether this step's kept tokens reached it.
        boundary = computed // block_size * block_size
        crossed = committed & (boundary > computed - accepted)
        row_start = rows.to(tl.int64) * table_stride
        dst_col = boundary // block_size - 1
        live_col = tl.load(live_cols_ptr + request, mask=crossed, other=0)
        dst = tl.load(
            first_table + row_start + dst_col, mask=crossed, other=NULL_BLOCK_ID
        )
        # The history entries up to the boundary; all of them when the
        # boundary block is the live one (an in-place publish).
        prefix = hist - (computed - boundary)
        publish = (
            crossed
            & (dst != NULL_BLOCK_ID)
            & ((live_col != dst_col) | (prefix == hist))
        )
        flags = publish.to(tl.int32)
        tl.store(
            active_ptr + published + tl.cumsum(flags, 0) - flags, rows, mask=publish
        )
        tl.store(ring_start_ptr + rows, base, mask=publish)
        tl.store(prefix_ptr + rows, prefix, mask=publish)
        tl.store(ring_bank_ptr + rows, bank, mask=publish)
        count = tl.sum(flags, 0)
        if count > 0:
            for layer in range(num_layers):
                group = tl.load(layer_groups_ptr + layer)
                table = tl.load(tables_ptr + group).to(tl.pointer_type(tl.int32))
                out = layer * capacity + rows
                tl.store(
                    src_ptr + out,
                    tl.load(table + row_start + live_col, mask=publish),
                    mask=publish,
                )
                tl.store(
                    dst_ptr + out,
                    tl.load(table + row_start + dst_col, mask=publish),
                    mask=publish,
                )
        # Zero after the commit's stores: an in-place publish leaves the live
        # block canonical too.
        published_block = dst.to(tl.int64)
        tl.store(base_ptr + published_block, 0, mask=publish)
        tl.store(bank_ptr + published_block, 0, mask=publish)
        tl.store(hist_ptr + published_block, 0, mask=publish)
        tl.store(prev_ptr + published_block, 0, mask=publish)
        published += count
    tl.store(num_active_ptr, published)


@triton.jit(
    do_not_specialize=[
        "idx_mapping_ptr", "num_rows", "src_cols_ptr", "dst_cols_ptr",
        "tables_ptr", "layer_groups_ptr", "table_stride", "trackers_ptr",
        "moves_ptr", "num_layers", "capacity",
    ]
)  # fmt: skip
def _migrate_select_kernel(
    idx_mapping_ptr,
    num_rows,
    src_cols_ptr,
    dst_cols_ptr,
    tables_ptr,
    layer_groups_ptr,
    table_stride,
    trackers_ptr,
    moves_ptr,
    num_layers,
    capacity,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Prefix caching's migration, first part, with the rule of Mamba-2's
    ReplaySSM `reset_new_slots`: a batch row whose request now runs in
    another block (columns src_cols_ptr -> dst_cols_ptr, per request, -1 for
    none) moves its cursors there in the first table (the first layer's
    group), or zeroes them there if it had no block (a new request). A row
    that moves from a block also carries its page: it is listed, in batch
    order, in moves_ptr's src and dst [num_layers, capacity] (each layer's
    block ids from its group's table), then their count. One program, as the
    publish."""
    src_ptr, dst_ptr = moves_ptr, moves_ptr + num_layers * capacity
    count_ptr = dst_ptr + num_layers * capacity
    first_table = tl.load(tables_ptr).to(tl.pointer_type(tl.int32))
    moved = tl.full((), 0, tl.int32)
    for start in range(0, num_rows, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        request = tl.load(idx_mapping_ptr + rows, mask=rows < num_rows, other=-1)
        live = request >= 0
        src_col = tl.load(src_cols_ptr + request, mask=live, other=-1)
        dst_col = tl.load(dst_cols_ptr + request, mask=live, other=-1)
        row_start = rows.to(tl.int64) * table_stride
        src = tl.load(
            first_table + row_start + src_col, mask=src_col >= 0, other=NULL_BLOCK_ID
        )
        dst = tl.load(
            first_table + row_start + dst_col, mask=dst_col >= 0, other=NULL_BLOCK_ID
        )
        has_src = src != NULL_BLOCK_ID
        moves = (dst != NULL_BLOCK_ID) & (~has_src | (src != dst))
        carries = moves & has_src
        for tracker in tl.static_range(4):
            row = trackers_ptr + tracker * capacity
            tl.store(row + dst, tl.load(row + src, mask=carries, other=0), mask=moves)
        flags = carries.to(tl.int32)
        count = tl.sum(flags, 0)
        if count > 0:
            entry = moved + tl.cumsum(flags, 0) - flags
            for layer in range(num_layers):
                group = tl.load(layer_groups_ptr + layer)
                table = tl.load(tables_ptr + group).to(tl.pointer_type(tl.int32))
                out = layer * capacity + entry
                tl.store(
                    src_ptr + out,
                    tl.load(table + row_start + src_col, mask=carries),
                    mask=carries,
                )
                tl.store(
                    dst_ptr + out,
                    tl.load(table + row_start + dst_col, mask=carries),
                    mask=carries,
                )
        moved += count
    tl.store(count_ptr, moved)


@triton.jit(
    do_not_specialize=[
        "moves_ptr", "num_layers", "capacity", "pages_ptr", "num_states",
    ]
)  # fmt: skip
def _migrate_copy_kernel(
    moves_ptr,
    num_layers,
    capacity,
    pages_ptr,
    num_states,
    NULL_BLOCK_ID: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    """The migration's second part: program (s, t) copies slice t of replay
    state s (a layer's conv ring, checkpoint, or K / U / g ring) of every
    listed row from its old block to its new one. pages_ptr is int64 [4,
    num_states]: each state's layer, address, block stride and bytes per
    block (its natural size, which a padded page stride can exceed)."""
    state = tl.program_id(0)
    tile = tl.program_id(1)
    layer = tl.load(pages_ptr + state)
    base = tl.load(pages_ptr + num_states + state)
    stride = tl.load(pages_ptr + 2 * num_states + state)
    size = tl.load(pages_ptr + 3 * num_states + state)
    src_ptr, dst_ptr = moves_ptr, moves_ptr + num_layers * capacity
    count_ptr = dst_ptr + num_layers * capacity
    for i in range(tl.load(count_ptr)):
        src = tl.load(src_ptr + layer * capacity + i).to(tl.int64)
        dst = tl.load(dst_ptr + layer * capacity + i).to(tl.int64)
        if (src != NULL_BLOCK_ID) & (dst != NULL_BLOCK_ID):
            _memcpy_u64_tiled(
                base + src * stride,
                base + dst * stride,
                size,
                tile,
                COPY_BLOCK_SIZE=COPY_BLOCK,
                NUM_TILES=TILES,
            )


_COMMIT_CONSTANTS = dict(FLUSH_MIN=FLUSH_MIN, BLOCK=_COMMIT_BLOCK)
_PUBLISH_CONSTANTS = dict(
    FLUSH_MIN=FLUSH_MIN, NULL_BLOCK_ID=NULL_BLOCK_ID, BLOCK=_COMMIT_BLOCK
)
_MIGRATE_CONSTANTS = dict(NULL_BLOCK_ID=NULL_BLOCK_ID, BLOCK=_COMMIT_BLOCK)
_COPY_CONSTANTS = dict(
    NULL_BLOCK_ID=NULL_BLOCK_ID, COPY_BLOCK=_MIGRATE_COPY_BLOCK, TILES=_MIGRATE_TILES
)


def _block_at(table: torch.Tensor, row: int, column: int) -> int:
    """The block id at `column` of `row`; the null block for column -1."""
    return int(table[row, column]) if column >= 0 else NULL_BLOCK_ID


def _same_blocks(
    old: Sequence[torch.Tensor] | None, new: Sequence[torch.Tensor]
) -> bool:
    """Whether `new` holds `old`'s states at the same addresses and block
    layout, in no more blocks."""
    return (
        old is not None
        and len(old) == len(new)
        and all(
            b.data_ptr() == a.data_ptr()
            and b.stride() == a.stride()
            and b.shape[1:] == a.shape[1:]
            and b.shape[0] <= a.shape[0]
            and b.dtype == a.dtype
            and b.device == a.device
            for a, b in zip(old, new)
        )
    )


def _capture(launch: Callable[[], None]) -> torch.cuda.CUDAGraph | None:
    """`launch` captured in a CUDA graph on a side stream, or None if it
    cannot be captured. Thread-local capture, so the engine's other threads
    are free to call CUDA meanwhile."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                launch()
            finally:
                graph.capture_end()
    except Exception:  # noqa: BLE001 (keep launching it eagerly)
        return None
    finally:
        torch.cuda.current_stream().wait_stream(stream)
    return graph


class GdpReplayTrackers:
    """The replay cursors of every request, sized when the cache binds, and
    the step's stochastic-rounding seeds, one per GDP layer."""

    def __init__(self, commit_after_sampling: bool = False) -> None:
        self.trackers = torch.empty(4, 0, dtype=torch.int32)
        """base, hist_len, ring_bank and prev_query_len, one row each, so a
        reset is one kernel."""
        self.base, self.hist_len, self.ring_bank, self.prev_query_len = self.trackers
        self.num_blocks = 0
        """The blocks of the cache's latest bind; the trackers may hold more."""
        self.seeds = torch.zeros(1, 2, dtype=torch.int64)
        """The step's stochastic-rounding seeds, one per GDP layer, each in
        its own 16-B slot (`[:, 0]`); drawn fresh every step (also under CUDA
        graph replay)."""
        self.rng = torch.zeros(2, dtype=torch.int64)
        """The seeds' source: a per-process Philox key and the number of steps
        drawn."""
        self.base_modulus = 0
        """The banked layout wraps `base` at the conv ring's row count."""
        self.layers: list[str] = []
        """The GDP layers sharing these trackers, in model order."""
        self._group_layers: list[str] | None = None
        """One layer per KV-cache group, the first layer's group first."""
        self._no_dst = torch.empty(1, dtype=torch.int64)
        self.commit_after_sampling = commit_after_sampling
        """Commit each step right after sampling (`commit_sampled`, called by
        the model runner) instead of at the start of the next forward, as
        prefix caching needs: its migration and publish read committed
        cursors. Otherwise the commit in the forward costs less: it runs in the
        step's CUDA graph, with no launch of its own."""
        self.step_slots = torch.zeros(0, dtype=torch.int32)
        """The last plan's slot per row (first group), for `commit_sampled`."""
        self.step_batch = torch.zeros(1, dtype=torch.int32)
        """The last plan's live rows."""
        self._compiled: dict[tuple, Any] = {}
        """The after-sampling kernels, compiled once per kernel and argument
        dtypes; False if unavailable."""
        self.pools: dict[int, tuple[torch.Tensor, ...]] = {}
        """Each GDP layer's replay page (`gdp_replay_state_shape` order), for
        prefix caching's publish and migration."""
        self.group_ids: list[int] = []
        """The GDP layers' KV-cache groups, the first layer's first."""
        self.layer_groups: list[int] = []
        """Per GDP layer: its group's index into `group_ids`."""
        self._layer_groups_device: torch.Tensor | None = None
        self._materialize_tables: tuple[torch.Tensor, ...] | None = None
        self._publish_selection: torch.Tensor | None = None
        """`gdp_conv_replay_materialize`'s selection (`_PUBLISH_BUFFERS`), at
        a fixed address."""
        self._publish_buffers: dict[str, torch.Tensor] = {}
        """Views of `_publish_selection`, by name."""
        self._publish_fixed: tuple[Any, tuple] | None = None
        """The publish's per-step-invariant arguments and the block tables
        they were built for."""
        self._migrate_moves: torch.Tensor | None = None
        """The migration's moving rows: src and dst block ids [layers,
        blocks] and their count [1], in one int32 buffer."""
        self._pages: torch.Tensor | None = None
        """Every replay state's layer, address, block stride and bytes per
        block, int64 [4, states], for the migration's copy."""
        self._block_table_ptrs: dict[tuple[int, ...], torch.Tensor] = {}
        self._materialize_graph: Any = None
        """`gdp_conv_replay_materialize`'s launch in a CUDA graph; False if it
        cannot be captured."""

    def register(self, layer: str) -> int:
        """Add a GDP layer; returns its index into the step's seeds. Every
        layer registers when the model is built, before the cache binds."""
        if self.base.numel() > 0:
            raise RuntimeError(
                f"GDP layer {layer} registered after the replay trackers bound "
                "the cache; the seed table has no slot for it"
            )
        self.layers.append(layer)
        return len(self.layers) - 1

    def bind(self, conv_state: torch.Tensor) -> None:
        """Size the trackers for a GDP layer's conv ring `[blocks, rows,
        channels]`. Every layer binds at start-up, and again when an extensible
        cache remaps after CUDA graph capture. The first bind allocates; later
        binds keep the addresses, which captured graphs and live requests hold,
        and so must fit."""
        num_blocks, rows = conv_state.shape[:2]
        if self.base.numel() > 0:
            if (
                self.base.numel() < num_blocks
                or self.base.device != conv_state.device
                or self.base_modulus != rows
            ):
                raise RuntimeError(
                    f"GDP replay trackers hold {self.base.numel()} blocks of "
                    f"{self.base_modulus} conv rows; a rebind to {num_blocks} "
                    f"blocks of {rows} rows on {conv_state.device} would drop "
                    "them"
                )
            self.num_blocks = num_blocks
            return

        device = conv_state.device
        self.trackers = torch.zeros(4, num_blocks, dtype=torch.int32, device=device)
        self.base, self.hist_len, self.ring_bank, self.prev_query_len = self.trackers
        num_seeds = max(1, len(self.layers))
        self.seeds = torch.zeros(num_seeds, 2, dtype=torch.int64, device=device)
        key = int(torch.randint(0, 2**31, (1,)))
        self.rng = torch.tensor([key, 0], dtype=torch.int64, device=device)
        self._no_dst = torch.empty(1, dtype=torch.int64, device=device)
        self.step_slots = torch.zeros(num_blocks, dtype=torch.int32, device=device)
        self.step_batch = torch.zeros(1, dtype=torch.int32, device=device)
        self.base_modulus = rows
        self.num_blocks = num_blocks

    def bind_pools(self, layer: int, kv_cache: Sequence[torch.Tensor]) -> None:
        """Record GDP layer `layer`'s replay page. What the migration and the
        publish built from the pools (the page metadata and the captured
        materialize launch) stays while every state keeps its address and
        block layout, as an extensible cache's rebind to its committed prefix
        does, so serving builds nothing warmup built; a moved pool drops it."""
        pools = tuple(kv_cache)
        if not _same_blocks(self.pools.get(layer), pools):
            self._materialize_tables = None
            self._materialize_graph = None
            self._pages = None
        self.pools[layer] = pools

    def initialize_kv_cache(self, kv_cache_config: "KVCacheConfig") -> None:
        """Record each GDP layer's KV-cache group, whose block table holds
        its blocks. The model runner calls this once the cache is laid out."""
        group_of = {
            name: group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        missing = [name for name in self.layers if name not in group_of]
        if missing:
            raise ValueError(f"GDP layers {missing} are in no KV-cache group")
        groups = [group_of[name] for name in self.layers]
        self.group_ids = list(dict.fromkeys(groups))
        self.layer_groups = [self.group_ids.index(group) for group in groups]
        self._layer_groups_device = None

    def block_copy_tensors(self) -> tuple[torch.Tensor, ...]:
        """The cursors, one tensor per tracker indexed by block, for the
        whole-block copies the scheduler asks for (a prefix-cache hit's
        copy-on-write); the replay pages are among the cache's tensors. Each
        spans the blocks of the latest bind, as the block copies require: an
        extensible cache rebinds fewer blocks than the trackers hold."""
        return tuple(self.trackers[:, : self.num_blocks])

    def seed(self, layer: int) -> torch.Tensor:
        """GDP layer `layer`'s stochastic-rounding seed this step, the op's
        16-B aligned int64 [1]."""
        return self.seeds[layer, :1]

    @staticmethod
    def claim(metadata: object) -> bool:
        """True for the first GDP layer of a KV-cache group to run this step.

        Every layer of a group gets the same attention metadata object, and
        the runner builds a new one each step, so the first layer to see it
        resets the group's prefilled blocks and the rest skip it."""
        if getattr(metadata, _CLAIMED, False):
            return False
        setattr(metadata, _CLAIMED, True)
        return True

    def group_metadata(
        self, context: Mapping[str, object] | None, metadata: object
    ) -> list[object]:
        """This step's attention metadata of every KV-cache group, the group
        of the model's first GDP layer first. Every layer of a group shares
        one metadata object, so the groups are the distinct objects; without
        a per-layer `context` (a standalone layer), `metadata` is the only
        group."""
        if context is None:
            return [metadata]
        if self._group_layers is None:
            missing = [name for name in self.layers if context.get(name) is None]
            if missing:
                raise RuntimeError(
                    f"GDP replay plans every GDP layer's group at once, but the "
                    f"step has no attention metadata for {missing}"
                )
            seen: set[int] = set()
            self._group_layers = []
            for name in self.layers:
                if id(context[name]) not in seen:
                    seen.add(id(context[name]))
                    self._group_layers.append(name)
        groups = [context[name] for name in self._group_layers]
        assert any(group is metadata for group in groups)
        return groups

    def reset(self, slots: torch.Tensor) -> None:
        """Zero the trackers of freshly prefilled blocks. Padding rows hold
        NULL_BLOCK_ID (0), a block no request owns, so writing it is harmless.
        Every group resets its own blocks; only the first group's are read,
        and the others' columns belong to no other request.
        `index_fill_`, not `tracker[index] = 0`: assigning a Python scalar
        copies it to the device with a blocking memcpy."""
        self.trackers.index_fill_(1, slots.long(), 0)

    def commit(
        self,
        slots: torch.Tensor,
        num_accepted: torch.Tensor,
        query_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the previous step's accepted counts at the requests' `slots`
        and record this step's query lengths. Returns this step's `base`,
        `hist_len` and `ring_bank` per row, the op's inputs. The PyTorch
        reference of `_commit_step_kernel`, and its CPU path.

        `num_accepted[r]` is the number of tokens row r kept from its previous
        step (accepted drafts plus the target token); it is ignored for blocks
        with nothing to commit.
        """
        index = slots.long()
        base = self.base[index]
        hist_len = self.hist_len[index]
        ring_bank = self.ring_bank[index]
        committed = self.prev_query_len[index] > 0

        flush = committed & (hist_len >= FLUSH_MIN)
        base = torch.where(flush, (base + hist_len) % self.base_modulus, base)
        ring_bank = ring_bank ^ flush.to(ring_bank.dtype)
        hist_len = torch.where(
            committed,
            torch.where(flush, 0, hist_len) + num_accepted.to(hist_len.dtype),
            hist_len,
        )

        self.base[index] = base
        self.hist_len[index] = hist_len
        self.ring_bank[index] = ring_bank
        self.prev_query_len[index] = query_lens.to(torch.int32)
        return base, hist_len, ring_bank

    def commit_step(
        self,
        metadatas: Sequence[object],
        slots: Sequence[torch.Tensor],
        query_start_loc: torch.Tensor,
        num_accepted: torch.Tensor,
        tokens: int,
        padded: int,
        num_rows: int,
    ) -> list[GdpReplayStep]:
        """Commit the previous step and plan this step's op inputs for every
        KV-cache group, `padded` rows of `tokens`-wide windows over `num_rows`
        scheduled tokens; group g's slots are `slots[g]` (the first group's
        hold the cursors). Called once per step, by the model's planning op or
        else the forward's first GDP layer; each group's plan is kept on its
        metadata for its layers."""
        num_groups = len(slots)
        batch = slots[0].size(0)
        loc = query_start_loc[: batch + 1].contiguous()
        num_accepted = num_accepted.contiguous()
        device = slots[0].device
        # valid_len, base, hist_len, ring_bank, then each group's slots: rows
        # of one allocation, each starting 16-B aligned as gdp_conv_replay
        # needs.
        row = -(-padded // 4) * 4
        out = torch.empty(4 + num_groups, row, dtype=torch.int32, device=device)
        ragged = num_rows != batch * tokens
        dst = (
            torch.empty(num_rows, dtype=torch.int64, device=device) if ragged else None
        )
        if device.type == "cuda":
            self._launch(slots, loc, num_accepted, out, row, dst, tokens, batch, padded)
        else:
            valid = (loc[1:] - loc[:-1]).to(torch.int32)
            if self.commit_after_sampling:
                index = slots[0].long()
                committed = (
                    self.base[index],
                    self.hist_len[index],
                    self.ring_bank[index],
                )
                self.prev_query_len[index] = valid
                self.step_slots[:batch] = slots[0]
                self.step_batch[0] = batch
            else:
                committed = self.commit(slots[0].contiguous(), num_accepted, valid)
            out.zero_()
            for tensor, live in zip(out[:4], (valid, *committed), strict=True):
                tensor[:batch] = live
            out[4:] = NULL_BLOCK_ID
            for group_slots, tensor in zip(slots, out[4:], strict=True):
                tensor[:batch] = group_slots
            self.seeds[:, 0] = torch.randint(0, 2**32, (self.seeds.size(0),))
            if dst is not None:
                repeats = (loc[1:] - loc[:-1]).long()
                request = torch.repeat_interleave(
                    torch.arange(batch), repeats, output_size=num_rows
                )
                start = torch.repeat_interleave(
                    loc[:batch].long(), repeats, output_size=num_rows
                )
                dst.copy_(request * tokens + torch.arange(num_rows) - start)
        valid_len, base, hist_len, ring_bank = out[:4, :padded]
        steps = []
        for metadata, group_slots in zip(metadatas, out[4:, :padded], strict=True):
            step = GdpReplayStep(
                slots=group_slots,
                valid_len=valid_len,
                base=base,
                hist_len=hist_len,
                ring_bank=ring_bank,
                batch=batch,
                tokens=tokens,
                padded=padded,
                dst=dst,
            )
            setattr(metadata, _STEP, step)
            steps.append(step)
        return steps

    def _launch(self, slots, loc, num_accepted, out, row, dst, tokens, batch, padded):
        """`_commit_step_kernel` over every group: one launch for up to 8
        groups, one more per further 8."""
        block = 128
        num_seeds = self.seeds.size(0)
        for first in range(0, len(slots), _GROUPS_PER_LAUNCH):
            chunk = slots[first : first + _GROUPS_PER_LAUNCH]
            pointers: list[object] = []
            for g in range(_GROUPS_PER_LAUNCH):
                # The kernel reads each group's slots with its stride: a
                # block-table column. Unused pointers repeat the last group.
                group_slots = chunk[min(g, len(chunk) - 1)]
                pointers += [group_slots, group_slots.stride(0)]
            _commit_step_kernel[(triton.cdiv(padded, block),)](
                *pointers,
                loc,
                num_accepted,
                self.base,
                self.hist_len,
                self.ring_bank,
                self.prev_query_len,
                out,
                out[4 + first],
                row,
                self._no_dst if dst is None else dst,
                0 if dst is None else 1,
                self.rng,
                self.seeds,
                self.step_slots,
                self.step_batch,
                batch,
                padded,
                self.base_modulus,
                NUM_GROUPS=len(chunk),
                COMMIT=first == 0,
                COMMIT_NOW=not self.commit_after_sampling,
                NUM_SEEDS=num_seeds,
                SEED_BLOCK=max(2, triton.next_power_of_2(num_seeds)),
                TOKENS=tokens,
                TOKEN_BLOCK=triton.next_power_of_2(tokens),
                FLUSH_MIN=FLUSH_MIN,
                NULL_BLOCK_ID=NULL_BLOCK_ID,
                BLOCK=block,
            )

    def commit_sampled(
        self,
        num_sampled: torch.Tensor,
        num_rows: int,
        publish: PrefixCachePublish | None = None,
    ) -> None:
        """Commit this step right after sampling. `num_sampled[r]` is the
        tokens batch row r kept; the model runner calls this once per step
        with the step's `num_rows` batch rows, as it does Mamba-2's ReplaySSM
        postprocess. Rows past the last plan's live rows, and blocks already
        committed (or reset by a prefill), are skipped.

        With `publish` (prefix caching), a row whose kept tokens reached a
        block boundary also publishes its state there into the boundary's
        block (`gdp_conv_replay_materialize`), whose trackers then read zero.
        Only after sampling are both the boundary and the committed trackers
        known; a commit in the next forward would also miss a finishing
        request's last step. On CPU (tests) it plans the publish only."""
        if publish is not None and not self.commit_after_sampling:
            raise RuntimeError(
                "GDP replay publishes prefix-cache states only when it commits "
                "after sampling (commit_after_sampling)"
            )
        if not self.commit_after_sampling or self.base.numel() == 0 or num_rows == 0:
            return
        if self.base.device.type != "cuda":
            self._commit_sampled_cpu(num_sampled, num_rows, publish)
            return
        if publish is None:
            self._launch_compiled(
                _commit_sampled_kernel,
                ("commit", num_sampled.dtype),
                (num_sampled, num_rows, *self._tracker_args()),
                (triton.cdiv(num_rows, _COMMIT_BLOCK), 1, 1),
                _COMMIT_CONSTANTS,
            )
            return
        # One program lists the rows to publish in batch order.
        self._launch_compiled(
            _commit_publish_kernel,
            (
                "publish",
                num_sampled.dtype,
                publish.idx_mapping.dtype,
                publish.num_computed_tokens.dtype,
                publish.live_cols.dtype,
            ),
            (
                num_sampled,
                publish.idx_mapping,
                publish.num_computed_tokens,
                publish.live_cols,
                num_rows,
                *self._publish_args(publish),
            ),
            (1, 1, 1),
            _PUBLISH_CONSTANTS,
        )
        self._materialize()

    def migrate(
        self,
        idx_mapping: torch.Tensor,
        src_cols: torch.Tensor,
        dst_cols: torch.Tensor,
        block_tables: Sequence[torch.Tensor],
        num_rows: int,
    ) -> None:
        """Prefix caching: before the forward, move every request whose step
        now runs in another block there, as vLLM's align precopy does for
        other Mamba layers (which skips GDP's). `src_cols` / `dst_cols` are,
        per request-state index, the block-table column of its last step's
        block (-1 for a new request) and of this step's; `block_tables` the
        step's, every KV-cache group's, rows in batch order (`idx_mapping`
        maps a batch row to its request; -1 for none). A request that moves
        takes its replay page (every GDP layer's, in its group's table) and
        its cursors along; a new one starts with zero cursors. Its block
        changes only when it crosses a block boundary, since a step's last
        token picks the block; a shorter step can move it back.

        Only with the commit after sampling: the previous step is committed,
        and vLLM resets a moving request's accepted count, which the commit
        in the forward would read. On CPU (tests), a PyTorch reference."""
        if not self.commit_after_sampling:
            raise RuntimeError(
                "GDP replay migrates prefix-cache states only when it commits "
                "after sampling (commit_after_sampling)"
            )
        if self.base.numel() == 0 or num_rows == 0:
            return
        tables = self._group_tables(block_tables)
        if self.base.device.type != "cuda":
            self._migrate_cpu(idx_mapping, src_cols, dst_cols, tables, num_rows)
            return
        moves = self._migrate_moves
        if moves is None:
            moves = self._migrate_moves = torch.full(
                (2 * len(self.layers) * self.base.numel() + 1,),
                NULL_BLOCK_ID,
                dtype=torch.int32,
                device=self.base.device,
            )
            moves[-1] = 0
        fixed = (len(self.layers), self.base.numel())
        self._launch_compiled(
            _migrate_select_kernel,
            ("migrate", idx_mapping.dtype, src_cols.dtype, dst_cols.dtype),
            (
                idx_mapping,
                num_rows,
                src_cols,
                dst_cols,
                *self._table_args(tables),
                self.trackers,
                moves,
                *fixed,
            ),
            (1, 1, 1),
            _MIGRATE_CONSTANTS,
        )
        pages = self._page_metadata()
        self._launch_compiled(
            _migrate_copy_kernel,
            ("copy",),
            (moves, *fixed, pages, pages.size(1)),
            (pages.size(1), _MIGRATE_TILES, 1),
            _COPY_CONSTANTS,
        )

    def _launch_compiled(self, kernel, key: tuple, args, grid, constants) -> None:
        """Launch `kernel` compiled once per `key` (kernel and argument
        dtypes), without Triton's JIT dispatch: about 6 us of host time per
        step instead of about 10. Through the JIT if this Triton cannot hand
        out its compiled kernel."""
        if key not in self._compiled:
            try:
                self._compiled[key] = kernel.warmup(*args, grid=grid, **constants)
            except Exception:  # noqa: BLE001 (any Triton without warmup)
                self._compiled[key] = False
        compiled = self._compiled[key]
        if compiled:
            compiled[grid](*args)
        else:
            kernel[grid](*args, **constants)

    def _group_tables(self, block_tables: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """The block tables of the GDP layers' groups, the first layer's
        first, out of every group's."""
        if not self.group_ids:
            raise RuntimeError(
                "GDP replay's prefix caching needs the GDP layers' KV-cache "
                "groups (initialize_kv_cache)"
            )
        return [block_tables[group] for group in self.group_ids]

    def _layer_groups_on_device(self) -> torch.Tensor:
        """`layer_groups`, int32 on the trackers' device."""
        if self._layer_groups_device is None:
            self._layer_groups_device = async_tensor_h2d(
                self.layer_groups, self.base.device, torch.int32
            )
        return self._layer_groups_device

    def _tracker_args(self) -> tuple:
        """The commit's arguments that every step shares, step_slots through
        modulus."""
        return (
            self.step_slots,
            self.step_batch,
            self.trackers,
            self.base.numel(),
            self.base_modulus,
        )

    def _table_args(self, tables: Sequence[torch.Tensor]) -> tuple:
        """Each group's block table address, each layer's group and the
        tables' row stride, as the publish and the migration take them."""
        return (
            self._block_table_pointers(tables),
            self._layer_groups_on_device(),
            tables[0].stride(0),
        )

    def _publish_args(self, publish: PrefixCachePublish) -> tuple:
        """`_commit_publish_kernel`'s arguments that every step shares,
        step_slots through block_size, built once per set of block tables."""
        key = publish.block_tables
        if self._publish_fixed is None or self._publish_fixed[0] is not key:
            step_slots, step_batch, trackers, capacity, modulus = self._tracker_args()
            self._publish_metadata()
            args = (
                step_slots,
                step_batch,
                trackers,
                *self._table_args(self._group_tables(key)),
                self._publish_selection,
                modulus,
                len(self.layers),
                capacity,
                publish.block_size,
            )
            self._publish_fixed = (key, args)
        return self._publish_fixed[1]

    def _commit_sampled_cpu(
        self,
        num_sampled: torch.Tensor,
        num_rows: int,
        publish: PrefixCachePublish | None,
    ) -> None:
        """The PyTorch reference of the after-sampling kernels."""
        batch = min(num_rows, int(self.step_batch[0]))
        index = self.step_slots[:batch].long()
        committed = self.prev_query_len[index] > 0
        rows = torch.arange(batch)[committed]
        index = index[committed]
        accepted = num_sampled[:batch][committed].clamp_min(1).to(torch.int32)
        hist_len = self.hist_len[index]
        flush = hist_len >= FLUSH_MIN
        base = torch.where(
            flush, (self.base[index] + hist_len) % self.base_modulus, self.base[index]
        )
        ring_bank = self.ring_bank[index] ^ flush.to(torch.int32)
        hist_len = torch.where(flush, 0, hist_len) + accepted
        self.base[index] = base
        self.ring_bank[index] = ring_bank
        self.hist_len[index] = hist_len
        self.prev_query_len[index] = 0
        if publish is None:
            return
        request = publish.idx_mapping[rows].long()
        computed = publish.num_computed_tokens[request].to(torch.int32)
        boundary = computed // publish.block_size * publish.block_size
        crossed = boundary > computed - accepted
        dst_col = (boundary // publish.block_size - 1).long()
        live_col = publish.live_cols[request].long()
        groups = self._group_tables(publish.block_tables)
        tables = [groups[group] for group in self.layer_groups]
        dst = torch.where(
            crossed, tables[0][rows, dst_col.clamp_min(0)], NULL_BLOCK_ID
        ).to(torch.int32)
        prefix = hist_len - (computed - boundary)
        go = (
            crossed
            & (dst != NULL_BLOCK_ID)
            & ((live_col != dst_col) | (prefix == hist_len))
        )
        buffers = self._publish_metadata()
        published = rows[go]
        buffers["active"][: published.numel()] = published.to(torch.int32)
        buffers["num_active"][0] = published.numel()
        buffers["ring_start"][published] = base[go]
        buffers["prefix"][published] = prefix[go]
        buffers["ring_bank"][published] = ring_bank[go]
        for layer, table in enumerate(tables):
            buffers["src"][layer, published] = table[published, live_col[go]]
            buffers["dst"][layer, published] = table[published, dst_col[go]]
        self.trackers[:, dst[go].long()] = 0

    def _migrate_cpu(
        self,
        idx_mapping: torch.Tensor,
        src_cols: torch.Tensor,
        dst_cols: torch.Tensor,
        tables: Sequence[torch.Tensor],
        num_rows: int,
    ) -> None:
        """The PyTorch reference of the migration's kernels."""
        for row in range(num_rows):
            request = int(idx_mapping[row])
            if request < 0:
                continue
            columns = int(src_cols[request]), int(dst_cols[request])
            src, dst = (_block_at(tables[0], row, column) for column in columns)
            if dst == NULL_BLOCK_ID or src == dst:
                continue
            if src == NULL_BLOCK_ID:
                self.trackers[:, dst] = 0
                continue
            self.trackers[:, dst] = self.trackers[:, src]
            for layer, pool in self.pools.items():
                table = tables[self.layer_groups[layer]]
                src, dst = (_block_at(table, row, column) for column in columns)
                if NULL_BLOCK_ID not in (src, dst):
                    for state in pool:
                        state[dst] = state[src]

    def _migrate_metadata(self) -> dict[str, torch.Tensor]:
        """Views of the migration's list of moving rows (one buffer, at a
        fixed address): src / dst block ids [layers, blocks] and their count
        [1]."""
        assert self._migrate_moves is not None, "no migration ran yet"
        num_ids = len(self.layers) * self.base.numel()
        src, dst, count = self._migrate_moves.split([num_ids, num_ids, 1])
        shape = (len(self.layers), self.base.numel())
        return {"src": src.view(shape), "dst": dst.view(shape), "count": count}

    def _page_metadata(self) -> torch.Tensor:
        """Every GDP layer's replay states, for the migration's copy: each
        state's layer, address, block stride and natural bytes per block, on
        the device; built again after a rebind of the pools."""
        if self._pages is None:
            layers, bases, strides, sizes = [], [], [], []
            for layer, pool in enumerate(self._layer_pools()):
                for state in pool:
                    if not state[0].is_contiguous():
                        raise ValueError(
                            f"GDP layer {self.layers[layer]}'s replay state "
                            f"{tuple(state.shape)} is not contiguous within a block"
                        )
                    width = state.element_size()
                    layers.append(layer)
                    bases.append(state.data_ptr())
                    strides.append(state.stride(0) * width)
                    sizes.append(state[0].numel() * width)
            self._pages = async_tensor_h2d(
                [*layers, *bases, *strides, *sizes], self.base.device, torch.int64
            ).view(4, -1)
        return self._pages

    def _layer_pools(self) -> list[tuple[torch.Tensor, ...]]:
        """Every GDP layer's replay page, in model order."""
        missing = [i for i in range(len(self.layers)) if i not in self.pools]
        if missing:
            raise RuntimeError(
                f"GDP layers {[self.layers[i] for i in missing]} bound no "
                "replay page, so prefix caching cannot move their states"
            )
        return [self.pools[i] for i in range(len(self.layers))]

    def _publish_metadata(self) -> dict[str, torch.Tensor]:
        """`gdp_conv_replay_materialize`'s selection, allocated once so its
        launch keeps its addresses: src / dst block ids [layers, blocks],
        ring_start, prefix length, ring bank and the rows to publish
        [blocks], and their count [1]. A step has fewer rows than the cache
        has blocks."""
        if self._publish_selection is None:
            capacity, layers = self.base.numel(), len(self.layers)
            self._publish_selection = torch.full(
                (2 * layers * capacity + 4 * capacity + 1,),
                NULL_BLOCK_ID,
                dtype=torch.int32,
                device=self.base.device,
            )
            sizes = [layers * capacity] * 2 + [capacity] * 4 + [1]
            views = self._publish_selection.split(sizes)
            self._publish_buffers = {
                name: view.view(layers, capacity) if name in ("src", "dst") else view
                for name, view in zip(_PUBLISH_BUFFERS, views, strict=True)
            }
        return self._publish_buffers

    def _block_table_pointers(
        self, block_tables: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Each group's block table address, int64 on the device, built once
        per set of addresses (the runner's tables sit at fixed ones)."""
        key = tuple(table.data_ptr() for table in block_tables)
        pointers = self._block_table_ptrs.get(key)
        if pointers is None:
            first = block_tables[0]
            if any(
                table.dtype != torch.int32
                or table.stride(-1) != 1
                or table.stride(0) != first.stride(0)
                or table.device != self.base.device
                for table in block_tables
            ):
                raise ValueError(
                    "GDP replay's prefix caching needs int32 block tables on "
                    "the trackers' device with contiguous rows of one stride"
                )
            pointers = async_tensor_h2d(list(key), self.base.device, torch.int64)
            self._block_table_ptrs[key] = pointers
        return pointers

    def _materialize(self) -> None:
        """Publish the planned rows into their blocks, every GDP layer in one
        `gdp_conv_replay_materialize` launch; a step that publishes nothing
        costs one launch whose CTAs exit at once. Every input sits at a fixed
        address, so the first call also captures the launch in a CUDA graph
        and later steps replay it: about 2 to 3 us of host time instead of
        the wrapper's 75 or so."""
        if self._materialize_graph:
            self._materialize_graph.replay()
            return
        launch = self._materialize_launch()
        launch()
        if self._materialize_graph is None:
            self._materialize_graph = _capture(launch) or False

    def _materialize_launch(self) -> Callable[[], None]:
        """`gdp_conv_replay_materialize` over this step's selection."""
        from flashinfer.gdp_conv_replay_decode import (
            gdp_conv_replay_materialize,
            gdp_conv_replay_materialize_tables,
        )

        if self._materialize_tables is None:
            conv, state, k_ring, u_ring, g_ring = zip(*self._layer_pools())
            self._materialize_tables = tuple(
                gdp_conv_replay_materialize_tables(state, k_ring, u_ring, g_ring, conv)
            )
        tables = self._materialize_tables
        buffers = self._publish_metadata()
        conv_state, state, k_ring = self.pools[0][:3]
        selection = [buffers[name] for name in ("src", "dst", "ring_start", "prefix")]
        options = dict(
            num_heads=state.size(1),
            hist_slots=k_ring.size(2),
            conv_rows=conv_state.size(1),
            state_dtype=state.dtype,
            hist_layout="banked",
            hist_bank=buffers["ring_bank"],
            null_block_id=NULL_BLOCK_ID,
            # The op's checkpoint rounding, with a seed fresh every step.
            seed=self.seed(0),
        )

        def launch() -> None:
            gdp_conv_replay_materialize(
                *tables,
                *selection,
                buffers["active"],
                buffers["num_active"],
                **options,
            )

        return launch

    @staticmethod
    def step_of(metadata: object) -> GdpReplayStep | None:
        """The plan of `metadata`'s group this step, if the model's planning
        op or the forward's first GDP layer has made it."""
        return getattr(metadata, _STEP, None)


def validate_gdp_replay(vllm_config: VllmConfig) -> None:
    """Reject configurations FlashInfer's `gdp_conv_replay` cannot run."""
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    config = model_config.hf_text_config
    if not current_platform.is_device_capability_family(100):
        raise ValueError("GDP replay runs on SM100-class GPUs only")
    geometry = (
        config.gdp_key_head_dim,
        config.gdp_head_dim,
        config.gdp_num_householder,
        config.gdp_conv_kernel,
    )
    if geometry != (128, 64, 3, 4):
        raise ValueError(
            "GDP replay supports key head dim 128, value head dim 64, 3 "
            "householder steps and conv width 4; got (key, value, "
            f"householder, conv) = {geometry}"
        )
    tp_size = parallel_config.tensor_parallel_size
    heads_per_rank, remainder = divmod(config.gdp_num_heads, tp_size)
    if remainder or heads_per_rank % 2:
        raise ValueError(
            "GDP replay needs an even number of GDP heads per TP rank; "
            f"{config.gdp_num_heads} heads at TP {tp_size}"
        )
    # Replay exists to roll back rejected drafts. Without spec decode it only
    # adds state, and a decode row could be routed to prefill.
    if not 1 <= vllm_config.num_speculative_tokens <= 7:
        raise ValueError(
            "GDP replay needs speculative decoding with 1 to 7 speculative "
            "tokens (at most 8 tokens per step); got "
            f"{vllm_config.num_speculative_tokens}"
        )
    # The op takes BF16 activations and a BF16 conv ring.
    if model_config.dtype != torch.bfloat16 or cache_config.mamba_cache_dtype not in (
        "auto",
        "bfloat16",
    ):
        raise ValueError(
            "GDP replay needs a bfloat16 model and conv cache; got model dtype "
            f"{model_config.dtype} and --mamba-cache-dtype "
            f"{cache_config.mamba_cache_dtype}"
        )
    # The trackers commit each step from the previous step's accepted counts,
    # inside one forward over the whole batch.
    if parallel_config.pipeline_parallel_size > 1:
        raise ValueError("GDP replay currently requires pipeline_parallel_size=1")
    if parallel_config.use_ubatching:
        raise ValueError("GDP replay does not support microbatching")
    speculative_config = vllm_config.speculative_config
    if (
        speculative_config is not None
        and speculative_config.enable_adaptive_verification
    ):
        raise ValueError("GDP replay does not support adaptive verification")
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
        # A transferred block arrives without a prefill here, so nothing would
        # reset its replay trackers.
        raise ValueError(
            "GDP replay does not support KV connectors (P/D disaggregation, "
            "KV cache offload) yet"
        )
