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
- `prev_query_len`: tokens the request ran in its last replay step, 0 once
  committed or reset (new request or prefill): "nothing to commit".

A request holds one mamba block in each KV-cache group, and every group sees
the same requests and tokens each step, so the cursors are the same in every
group. They are kept once, at the request's block in the first group (the
group of the model's first GDP layer); block ids are unique across groups, so
that column belongs to the request alone.

Each step, one kernel plans the op inputs for every group (`GdpReplayStep`)
and draws the step's stochastic-rounding seeds, one per GDP layer. The model
launches it at the start of its forward, before any in_proj, so no layer's
in_proj -> replay op PDL chain has it in between, and resets the cursors of
the blocks the step prefills. After sampling, the model runner commits
the step's accepted counts (`commit_sampled`) and, with prefix caching,
publishes states at block boundaries; before the next forward it moves
requests that changed blocks (`migrate`).
"""

import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, TypeVar

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import _gates_kernel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.mamba_utils import PrefixCachePublish, _memcpy_u64_tiled

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_gdp_gates_kernel = _gates_kernel()

# The op's default flush threshold: a step with hist_len >= FLUSH_MIN folds
# the history into the checkpoint.
FLUSH_MIN = 9

# The checkpoint fold's rounding: shared-seed (SS) stochastic rounding, with one
# fresh seed per step and layer (`GdpReplayTrackers.seed`). It does not follow
# --enable-mamba-cache-stochastic-rounding or --mamba-cache-philox-rounds.
GDP_REPLAY_ROUNDING = "shared_value"

# Rows per program of the after-sampling commit.
_COMMIT_BLOCK = 128

# `gdp_conv_replay_materialize`'s selection, in order in one int32 buffer:
# src and dst block ids [layers, blocks], then ring start, prefix length, ring
# bank and the rows to publish [blocks], then their count [1].
_PUBLISH_BUFFERS = (
    "src", "dst", "ring_start", "prefix", "ring_bank", "active", "num_active"
)  # fmt: skip

# Programs per replay state in the migration's copy, each a slice of the
# state's bytes, so even one moving request spreads over the GPU; and the
# 8-byte words each program copies per iteration.
_MIGRATE_TILES = 8
_MIGRATE_COPY_BLOCK = 1024


_T = TypeVar("_T")


class GdpReplayPage(NamedTuple, Generic[_T]):
    """One field order for the page's shapes, dtypes and bound tensor views."""

    conv: _T
    checkpoint: _T
    k_ring: _T
    u_ring: _T
    g_ring: _T


@dataclass(frozen=True)
class GdpReplayStorage:
    """Block-aligned tensors move together, including any checkpoint metadata."""

    page: GdpReplayPage[torch.Tensor]
    metadata: tuple[torch.Tensor, ...] = ()

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.page + self.metadata

    @property
    def fp8_scales(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.page.checkpoint.dtype != torch.float8_e4m3fn:
            return None
        state_scale, u_scale = self.metadata
        return state_scale, u_scale


@dataclass
class GdpReplayStep:
    """One KV-cache group's `gdp_conv_replay` inputs for one step, `padded`
    rows each (live rows first, then padding rows the op skips)."""

    slots: torch.Tensor  # int32 block ids; NULL_BLOCK_ID on padding rows
    valid_len: torch.Tensor  # int32 tokens per row; 0 on padding rows
    base: torch.Tensor  # int32 cursors, as the last commit left them
    hist_len: torch.Tensor
    ring_bank: torch.Tensor
    batch: int  # live rows
    tokens: int  # window width per row
    padded: int
    dst: torch.Tensor | None = None
    """Where each ragged-window token goes in the `batch * tokens`
    rectangle; None when every window is full."""
    rows_lead: bool = True
    """Whether the replay rows are the step's leading token rows; a short
    prefill chunk sorted among the spec requests makes the mixer gather them."""

    @property
    def num_rows(self) -> int:
        """The step's replay tokens."""
        return self.batch * self.tokens if self.dst is None else self.dst.numel()


@triton.jit
def _copy_slots(
    slots_ptr, slot_stride, rows, live, inside, out_ptr, NULL: tl.constexpr
):
    """A group's block-table column into its contiguous op input."""
    slot = tl.load(slots_ptr + rows * slot_stride, mask=live, other=NULL)
    tl.store(out_ptr + rows, slot.to(tl.int32), mask=inside)


def _jit_unspecialized(kernel: Callable) -> Any:
    """`triton.jit` that specializes none of `kernel`'s runtime arguments, so
    it compiles once per set of constexprs: Triton would otherwise specialize
    integers on == 1 and integers and pointers on divisibility by 16, and a
    step whose values fall in a class warmup missed would compile mid-serving."""
    runtime = [
        name
        for name, parameter in inspect.signature(kernel).parameters.items()
        if parameter.annotation is not tl.constexpr
    ]
    return triton.jit(do_not_specialize=runtime)(kernel)


_COMPILED: dict[tuple, Any] = {}


def _launch(kernel: Any, grid: tuple[int, ...], *args: Any, **constants: Any) -> None:
    """`kernel[grid](*args, **constants)` without Triton's JIT dispatch, which
    costs 2 to 5 us of host time per launch on GB300. `kernel` is
    `_jit_unspecialized`, so one binary per set of constexprs and argument
    types holds for every value; it is compiled once and launched directly."""
    key = (kernel, *constants.values(), *map(_arg_key, args))
    compiled = _COMPILED.get(key)
    if compiled is None:
        compiled = kernel.warmup(*args, grid=grid, **constants)
        _COMPILED[key] = compiled
    compiled[grid + (1,) * (3 - len(grid))](*args)


def _arg_key(arg: Any) -> Any:
    """What Triton types an argument by: a tensor's dtype, an integer's width
    (i32 or i64, by value), a tuple's elements."""
    if isinstance(arg, torch.Tensor):
        return arg.dtype
    if isinstance(arg, tuple):
        return tuple(map(_arg_key, arg))
    if isinstance(arg, int):
        return -(2**31) <= arg < 2**31
    return type(arg)


def _odd_encoded(values: Iterable[int]) -> tuple[int, ...]:
    """`values` (all positive) as tuple arguments in one specialization class.
    Triton specializes a tuple's elements whatever `do_not_specialize` says,
    on == 1 and on divisibility by 16, but 2 * v + 1 is odd and above 1. The
    kernel recovers v as `encoded >> 1`."""
    return tuple(2 * value + 1 for value in values)


@triton.jit
def _decoded_ptr(encoded):
    """An int32 pointer passed through `_odd_encoded`."""
    return (encoded >> 1).to(tl.pointer_type(tl.int32))


@_jit_unspecialized
def _prefill_gates_kernel(
    a,
    b,
    bias,
    neg_exp_a,
    g,
    beta,
    num_gates,
    a_stride,
    b_stride,
    g_clamp,
    pool,
    slot_stride,
    slots,
    index_stride,
    has_state,
    has_state_stride,
    indices,
    checkpoint,
    checkpoint_stride,
    state_scale,
    scale_stride,
    H: tl.constexpr,
    NH: tl.constexpr,
    BLOCK: tl.constexpr,
    STATE: tl.constexpr,
    NULL: tl.constexpr,
    FP8: tl.constexpr,
    K: tl.constexpr,
):
    # cuDNN uses the same indices for reading and writing. Alongside the
    # gates, initialize only the recycled slots starting a new sequence.
    # No state gather/scatter or extra launch for checkpoint preparation.
    pid = tl.program_id(0)
    gate_blocks = tl.cdiv(num_gates * NH, BLOCK)
    if pid < gate_blocks:
        _gdp_gates_kernel(
            a,
            bias,
            neg_exp_a,
            g,
            num_gates,
            b,
            beta,
            num_gates * NH,
            H,
            BLOCK,
            s_a=a_stride,
            s_b=b_stride,
            NBH=NH * H,
            g_clamp=g_clamp,
        )
    else:
        tiles = tl.cdiv(STATE, BLOCK)
        row = (pid - gate_blocks) // tiles
        tile = (pid - gate_blocks) % tiles
        slot = tl.load(slots + row * index_stride).to(tl.int64)
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        has_initial_state = tl.load(has_state + row * has_state_stride)
        if FP8:
            # The cuDNN pool has one FP16 slot per prefill row.
            if tile == 0:
                tl.store(indices + row, row)
            read = (slot != NULL) & has_initial_state & (offsets < STATE)
            codes = tl.load(
                checkpoint + slot * checkpoint_stride + offsets, read, other=0.0
            ).to(tl.float32)
            scales = tl.load(
                state_scale + slot * scale_stride + offsets // K, read, other=1
            )
            tl.store(
                pool + row * slot_stride + offsets, codes * scales, offsets < STATE
            )
        else:
            if tile == 0:
                tl.store(indices + row, slot.to(tl.int32))
            if (slot != NULL) & (has_initial_state == 0):
                tl.store(pool + slot * slot_stride + offsets, 0, offsets < STATE)


def prefill_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    neg_exp_a: torch.Tensor,
    g_clamp: float | None,
    pool: torch.Tensor,
    slots: torch.Tensor,
    has_state: torch.Tensor,
    gates: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    checkpoint: torch.Tensor | None = None,
    state_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare the cuDNN slots and any gates not produced by the fused conv."""
    tokens, heads = a.shape
    nh = b.shape[1] // heads
    if gates is None:
        g = torch.empty_like(
            a, dtype=torch.float32, memory_format=torch.contiguous_format
        )
        beta = torch.empty((tokens * nh, heads), device=b.device, dtype=torch.float32)
    else:
        g, beta = gates
    num_gates = a.numel() if gates is None else 0
    indices = torch.empty(slots.shape, dtype=torch.int32, device=slots.device)
    block = 1024
    state = pool[0].numel()
    grid = triton.cdiv(num_gates * nh, block) + slots.numel() * triton.cdiv(
        state, block
    )
    _prefill_gates_kernel[(grid,)](
        a,
        b,
        dt_bias,
        neg_exp_a,
        g,
        beta,
        num_gates,
        a.stride(0),
        b.stride(0),
        g_clamp,
        pool,
        pool.stride(0),
        slots,
        slots.stride(0),
        has_state,
        has_state.stride(0),
        indices,
        checkpoint,
        0 if checkpoint is None else checkpoint.stride(0),
        state_scale,
        0 if state_scale is None else state_scale.stride(0),
        H=heads,
        NH=nh,
        BLOCK=block,
        STATE=state,
        NULL=NULL_BLOCK_ID,
        FP8=state_scale is not None,
        K=pool.size(-1),
        enable_fp_fusion=True,
        enable_reflect_ftz=False,
    )
    return g, beta, indices


@triton.jit
def _store_prefill_fp8_kernel(
    state,
    checkpoint,
    checkpoint_stride,
    state_scale,
    scale_stride,
    slots,
    slot_stride,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    NULL: tl.constexpr,
):
    batch = tl.program_id(1)
    slot = tl.load(slots + batch * slot_stride).to(tl.int64)
    if slot != NULL:
        rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
        cols = tl.arange(0, K)
        indices = rows[:, None] * K + cols[None, :]
        x = tl.load(state + batch * ROWS * K + indices, rows[:, None] < ROWS, 0)
        x = x.to(tl.float32)
        # Match GDP replay's default norm-preserving E4M3 row quantizer.
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 448.0 * 2.0**-117)
        y = x * tl.div_rn(448.0, amax)[:, None]
        codes = tl.clamp(y, -448.0, 448.0).to(
            tl.float8e4nv, fp_downcast_rounding="rtne"
        )
        q = codes.to(tl.float32)
        q2 = tl.sum(q * q, axis=1)
        y2 = tl.sum(y * y, axis=1)
        fit = tl.sqrt_rn(
            tl.div_rn(tl.where(q2 > 0, y2, 1.0), tl.where(q2 > 0, q2, 1.0))
        )
        scale = tl.div_rn(amax, 448.0) * fit
        tl.store(
            checkpoint + slot * checkpoint_stride + indices, codes, rows[:, None] < ROWS
        )
        tl.store(state_scale + slot * scale_stride + rows, scale, rows < ROWS)


def store_prefill_fp8(
    state: torch.Tensor,
    checkpoint: torch.Tensor,
    state_scale: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Scatter the FP16 working state to the corresponding FP8 pages."""
    batch, heads, dv, dk = state.shape
    tile = 4
    _store_prefill_fp8_kernel[(triton.cdiv(heads * dv, tile), batch)](
        state,
        checkpoint,
        checkpoint.stride(0),
        state_scale,
        state_scale.stride(0),
        slots,
        slots.stride(0),
        ROWS=heads * dv,
        K=dk,
        TILE=tile,
        NULL=NULL_BLOCK_ID,
    )


@_jit_unspecialized
def _plan_step_kernel(
    slot_ptrs,
    slot_strides,
    loc_ptr,
    trackers_ptr,
    plan_ptr,
    slots_out_ptr,
    out_stride,
    dst_ptr,
    write_dst,
    rng_ptr,
    seeds_ptr,
    step_slots_ptr,
    step_rows_ptr,
    step_batch_ptr,
    batch_rows_ptr,
    gather_rows,
    batch,
    padded,
    NUM_SEEDS: tl.constexpr,
    SEED_BLOCK: tl.constexpr,
    TOKENS: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """The step's op inputs for every KV-cache group, whose int32 slot columns
    are at `slot_ptrs` with row strides `slot_strides` (tuples, `_odd_encoded`;
    the first group's slots hold the cursors): the shared plan rows
    (valid_len, base, hist_len, ring_bank) at plan_ptr, group g's slots at
    slots_out_ptr + g * out_stride, the ragged-window map if `write_dst`,
    and the step's NUM_SEEDS seeds. It records the step's rows at
    step_slots_ptr / step_rows_ptr / step_batch_ptr for the commit after
    sampling (`commit_sampled`): plan row r is batch row r, or
    batch_rows_ptr[r] if `gather_rows`."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < batch
    inside = rows < padded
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
    slot = tl.load(
        _decoded_ptr(slot_ptrs[0]) + rows * (slot_strides[0] >> 1),
        mask=live,
        other=NULL_BLOCK_ID,
    )
    slot = slot.to(tl.int64)
    cursor = trackers_ptr + 4 * slot
    base = tl.load(cursor, mask=live, other=0)
    hist = tl.load(cursor + 1, mask=live, other=0)
    bank = tl.load(cursor + 2, mask=live, other=0)
    tl.store(step_slots_ptr + rows, slot.to(tl.int32), mask=live)
    gather = live & (gather_rows != 0)
    batch_row = tl.load(batch_rows_ptr + rows, mask=gather, other=0)
    tl.store(step_rows_ptr + rows, tl.where(gather, batch_row, rows), mask=live)
    if tl.program_id(0) == 0:
        tl.store(step_batch_ptr, batch)
    tl.store(cursor + 3, valid, mask=live)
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
    for g in tl.static_range(len(slot_ptrs)):
        _copy_slots(
            _decoded_ptr(slot_ptrs[g]),
            slot_strides[g] >> 1,
            rows,
            live,
            inside,
            slots_out_ptr + g * out_stride,
            NULL_BLOCK_ID,
        )


@triton.jit
def _commit_rows(
    rows,
    num_rows,
    step_batch,
    step_slots_ptr,
    step_rows_ptr,
    num_sampled_ptr,
    trackers_ptr,
    modulus,
    FLUSH_MIN: tl.constexpr,
):
    """`GdpReplayTrackers.commit_sampled` of plan `rows`: plan row r is batch
    row b = step_rows[r], which kept max(num_sampled[b], 1) tokens. A block
    commits once: its prev_query_len is cleared. Returns which rows
    committed, their batch rows, kept tokens and cursors after the commit."""
    live = (rows < num_rows) & (rows < step_batch)
    slot = tl.load(step_slots_ptr + rows, mask=live, other=0).to(tl.int64)
    batch_row = tl.load(step_rows_ptr + rows, mask=live, other=0)
    live &= batch_row < num_rows
    cursor = trackers_ptr + 4 * slot
    committed = live & (tl.load(cursor + 3, mask=live, other=0) > 0)
    accepted = tl.load(num_sampled_ptr + batch_row, mask=committed, other=1)
    accepted = tl.maximum(accepted, 1)
    base = tl.load(cursor, mask=committed, other=0)
    hist = tl.load(cursor + 1, mask=committed, other=0)
    bank = tl.load(cursor + 2, mask=committed, other=0)
    flush = hist >= FLUSH_MIN
    base = tl.where(flush, (base + hist) % modulus, base)
    bank = tl.where(flush, bank ^ 1, bank)
    hist = tl.where(flush, 0, hist) + accepted
    tl.store(cursor, base, mask=committed)
    tl.store(cursor + 2, bank, mask=committed)
    tl.store(cursor + 1, hist, mask=committed)
    tl.store(cursor + 3, 0, mask=committed)
    return committed, batch_row, accepted, base, hist, bank


@_jit_unspecialized
def _commit_sampled_kernel(
    num_sampled_ptr,
    num_rows,
    step_slots_ptr,
    step_rows_ptr,
    step_batch_ptr,
    trackers_ptr,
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
        step_rows_ptr,
        num_sampled_ptr,
        trackers_ptr,
        modulus,
        FLUSH_MIN,
    )


@_jit_unspecialized
def _commit_publish_kernel(
    num_sampled_ptr,
    idx_mapping_ptr,
    computed_ptr,
    live_cols_ptr,
    num_rows,
    step_slots_ptr,
    step_rows_ptr,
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
    are listed in plan order, with their count; a row's request and block
    table are its batch row's. The selection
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
    step_batch = tl.load(step_batch_ptr)
    first_table = tl.load(tables_ptr).to(tl.pointer_type(tl.int32))
    published = tl.full((), 0, tl.int32)
    for start in range(0, num_rows, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        committed, batch_row, accepted, base, hist, bank = _commit_rows(
            rows,
            num_rows,
            step_batch,
            step_slots_ptr,
            step_rows_ptr,
            num_sampled_ptr,
            trackers_ptr,
            modulus,
            FLUSH_MIN,
        )
        request = tl.load(idx_mapping_ptr + batch_row, mask=committed, other=0)
        computed = tl.load(computed_ptr + request, mask=committed, other=0)
        # The last block boundary at or before the new token count, and
        # whether this step's kept tokens reached it.
        boundary = computed // block_size * block_size
        crossed = committed & (boundary > computed - accepted)
        row_start = batch_row.to(tl.int64) * table_stride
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
        cursor = trackers_ptr + 4 * dst.to(tl.int64)
        for field in tl.static_range(4):
            tl.store(cursor + field, 0, mask=publish)
        published += count
    tl.store(num_active_ptr, published)


@_jit_unspecialized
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
        src_cursor = trackers_ptr + 4 * src.to(tl.int64)
        dst_cursor = trackers_ptr + 4 * dst.to(tl.int64)
        for field in tl.static_range(4):
            value = tl.load(src_cursor + field, mask=carries, other=0)
            tl.store(dst_cursor + field, value, mask=moves)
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


@_jit_unspecialized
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

    def __init__(self, layers: Sequence[str] = ()) -> None:
        self.trackers = torch.empty(0, 4, dtype=torch.int32)
        """One contiguous 16-byte row per block so copying cursors with KV
        pages preserves the block copier's wide loads and stores."""
        self.base, self.hist_len, self.ring_bank, self.prev_query_len = self.trackers.T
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
        self.layers = list(layers)
        """The GDP layers sharing these trackers, in model order."""
        self._group_layers: list[str] | None = None
        """One layer per KV-cache group, the first layer's group first."""
        self._steps: dict[int, GdpReplayStep] = {}
        """This step's plan of each KV-cache group, by the id of the group's
        attention metadata, which every layer of the group shares; cleared at
        the start of every step (`begin_step`)."""
        self._no_dst = torch.empty(1, dtype=torch.int64)
        self.step_slots = torch.zeros(0, dtype=torch.int32)
        """The last plan's slot per row (first group), for `commit_sampled`."""
        self.step_rows = torch.zeros(0, dtype=torch.int32)
        """The last plan's batch row per row."""
        self.step_batch = torch.zeros(1, dtype=torch.int32)
        """The last plan's live rows."""
        self.pools: dict[int, GdpReplayStorage] = {}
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
        """Size the trackers for the first GDP layer's conv ring `[blocks,
        rows, channels]`. The first bind allocates them and the step's
        buffers, which captured graphs hold. A rebind that fits them (an
        extensible cache's remap after CUDA graph capture) keeps them; any
        other is a new cache (the real one after the memory profiler's) and
        starts over."""
        num_blocks, rows = conv_state.shape[:2]
        if self.base.numel() > 0:
            if (
                self.base.numel() >= num_blocks
                and self.base.device == conv_state.device
                and self.base_modulus == rows
            ):
                self.num_blocks = num_blocks
                return
            # Layers may bind their pools before the first layer binds this;
            # `bind_pools` drops what was built from pools that moved.
            pools = self.pools
            self.__init__(self.layers)  # type: ignore[misc]
            self.pools = pools

        device = conv_state.device
        self.trackers = torch.zeros(num_blocks, 4, dtype=torch.int32, device=device)
        self.base, self.hist_len, self.ring_bank, self.prev_query_len = self.trackers.T
        num_seeds = max(1, len(self.layers))
        self.seeds = torch.zeros(num_seeds, 2, dtype=torch.int64, device=device)
        key = int(torch.randint(0, 2**31, (1,)))
        self.rng = torch.tensor([key, 0], dtype=torch.int64, device=device)
        self._no_dst = torch.empty(1, dtype=torch.int64, device=device)
        self.step_slots = torch.zeros(num_blocks, dtype=torch.int32, device=device)
        self.step_rows = torch.zeros(num_blocks, dtype=torch.int32, device=device)
        self.step_batch = torch.zeros(1, dtype=torch.int32, device=device)
        self.base_modulus = rows
        self.num_blocks = num_blocks

    def bind_pools(
        self,
        layer: int,
        kv_cache: Sequence[torch.Tensor],
        *,
        checkpoint_metadata: tuple[torch.Tensor, ...] = (),
    ) -> GdpReplayPage[torch.Tensor]:
        """Record GDP layer `layer`'s replay page. What the migration and the
        publish built from the pools (the page metadata and the captured
        materialize launch) stays while every state keeps its address and
        block layout, as an extensible cache's rebind to its committed prefix
        does, so serving builds nothing warmup built; a moved pool drops it."""
        page_size = len(GdpReplayPage._fields)
        page = GdpReplayPage._make(kv_cache[:page_size])
        checkpoint_metadata = (*kv_cache[page_size:], *checkpoint_metadata)
        for tensor in checkpoint_metadata:
            if tensor.device != page.checkpoint.device or tensor.size(
                0
            ) != page.checkpoint.size(0):
                raise ValueError(
                    "GDP checkpoint metadata must share its device and block count"
                )
        storage = GdpReplayStorage(page, checkpoint_metadata)
        old = self.pools.get(layer)
        if old is None or not _same_blocks(old.tensors, storage.tensors):
            self._materialize_tables = None
            self._materialize_graph = None
            self._pages = None
        self.pools[layer] = storage
        return page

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
        """Only the blocks of the current bind, even after a cache shrink."""
        return (self.trackers[: self.num_blocks],)

    def seed(self, layer: int) -> torch.Tensor:
        """GDP layer `layer`'s stochastic-rounding seed this step, the op's
        16-B aligned int64 [1]."""
        return self.seeds[layer, :1]

    def begin_step(self) -> None:
        """Drop the last step's plans; the model's planning op calls this
        first every step."""
        self._steps.clear()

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
        """Zero the trackers of freshly prefilled blocks, the first group's.
        Padding rows hold NULL_BLOCK_ID (0), a block no request owns, so
        writing it is harmless.
        `index_fill_`, not `tracker[index] = 0`: assigning a Python scalar
        copies it to the device with a blocking memcpy."""
        self.trackers.index_fill_(0, slots.long(), 0)

    def plan_step(
        self,
        metadatas: Sequence[object],
        slots: Sequence[torch.Tensor],
        query_start_loc: torch.Tensor,
        tokens: int,
        padded: int,
        num_rows: int,
        batch_rows: torch.Tensor | None = None,
    ) -> list[GdpReplayStep]:
        """Plan this step's op inputs for every KV-cache group, `padded` rows
        of `tokens`-wide windows over `num_rows` scheduled tokens; group g's
        slots are `slots[g]` (the first group's hold the cursors). Row r is
        batch row `batch_rows[r]`, or batch row r if None (the replay rows
        lead the batch). Called once per step, by the model's planning op;
        each group's layers find its plan with `step_of`."""
        num_groups = len(slots)
        batch = slots[0].size(0)
        loc = query_start_loc[: batch + 1].contiguous()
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
        self._launch_plan(slots, loc, out, row, dst, batch_rows, tokens, batch, padded)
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
                rows_lead=batch_rows is None,
            )
            self._steps[id(metadata)] = step
            steps.append(step)
        return steps

    def _launch_plan(
        self, slots, loc, out, row, dst, batch_rows, tokens, batch, padded
    ):
        """`_plan_step_kernel` over every group, in one launch. Each group's
        slots are a block-table column, read with its row stride."""
        block = 128
        num_seeds = self.seeds.size(0)
        args = (
            _odd_encoded(group_slots.data_ptr() for group_slots in slots),
            _odd_encoded(group_slots.stride(0) for group_slots in slots),
            loc,
            self.trackers,
            out,
            out[4],
            row,
            self._no_dst if dst is None else dst,
            0 if dst is None else 1,
            self.rng,
            self.seeds,
            self.step_slots,
            self.step_rows,
            self.step_batch,
            self.step_rows if batch_rows is None else batch_rows,
            0 if batch_rows is None else 1,
            batch,
            padded,
        )
        constants = dict(
            NUM_SEEDS=num_seeds,
            SEED_BLOCK=max(2, triton.next_power_of_2(num_seeds)),
            TOKENS=tokens,
            TOKEN_BLOCK=triton.next_power_of_2(tokens),
            NULL_BLOCK_ID=NULL_BLOCK_ID,
            BLOCK=block,
        )
        grid = (triton.cdiv(padded, block),)
        _launch(_plan_step_kernel, grid, *args, **constants)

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
        block (`gdp_conv_replay_materialize`), whose trackers then read zero."""
        if self.base.numel() == 0 or num_rows == 0:
            return
        if publish is None:
            _launch(
                _commit_sampled_kernel,
                (triton.cdiv(num_rows, _COMMIT_BLOCK),),
                num_sampled,
                num_rows,
                *self._tracker_args(),
                **_COMMIT_CONSTANTS,
            )
            return
        # One program lists the rows to publish in plan order.
        _launch(
            _commit_publish_kernel,
            (1,),
            num_sampled,
            publish.idx_mapping,
            publish.num_computed_tokens,
            publish.live_cols,
            num_rows,
            *self._publish_args(publish),
            **_PUBLISH_CONSTANTS,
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
        token picks the block; a shorter step can move it back."""
        if self.base.numel() == 0 or num_rows == 0:
            return
        tables = self._group_tables(block_tables)
        moves = self._migrate_moves
        if moves is None:
            moves = self._migrate_moves = torch.full(
                (2 * len(self.layers) * self.base.numel() + 1,),
                NULL_BLOCK_ID,
                dtype=torch.int32,
                device=self.base.device,
            )
            moves[-1:].zero_()  # on the device: `moves[-1] = 0` syncs
        fixed = (len(self.layers), self.base.numel())
        _launch(
            _migrate_select_kernel,
            (1,),
            idx_mapping,
            num_rows,
            src_cols,
            dst_cols,
            *self._table_args(tables),
            self.trackers,
            moves,
            *fixed,
            **_MIGRATE_CONSTANTS,
        )
        pages = self._page_metadata()
        _launch(
            _migrate_copy_kernel,
            (pages.size(1), _MIGRATE_TILES),
            moves,
            *fixed,
            pages,
            pages.size(1),
            **_COPY_CONSTANTS,
        )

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
            self.step_rows,
            self.step_batch,
            self.trackers,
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
            *steps, modulus = self._tracker_args()
            self._publish_metadata()
            args = (
                *steps,
                *self._table_args(self._group_tables(key)),
                self._publish_selection,
                modulus,
                len(self.layers),
                self.base.numel(),
                publish.block_size,
            )
            self._publish_fixed = (key, args)
        return self._publish_fixed[1]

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
                for state in pool.tensors:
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

    def _layer_pools(self) -> list[GdpReplayStorage]:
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
            layers = self._layer_pools()
            if any(layer.metadata for layer in layers):
                raise ValueError(
                    "FlashInfer GDP publication cannot write checkpoint metadata"
                )
            pools = GdpReplayPage._make(
                zip(*(layer.page for layer in layers), strict=True)
            )
            # Once per set of pools (the first publish after they move):
            # FlashInfer builds the tables from host pointers.
            with gpu_sync_allowed():
                self._materialize_tables = tuple(
                    gdp_conv_replay_materialize_tables(
                        pools.checkpoint,
                        pools.k_ring,
                        pools.u_ring,
                        pools.g_ring,
                        pools.conv,
                    )
                )
        tables = self._materialize_tables
        buffers = self._publish_metadata()
        page = self.pools[0].page
        selection = [buffers[name] for name in ("src", "dst", "ring_start", "prefix")]
        options = dict(
            num_heads=page.checkpoint.size(1),
            hist_slots=page.k_ring.size(3),
            conv_rows=page.conv.size(1),
            state_dtype=page.checkpoint.dtype,
            hist_layout="banked",
            hist_bank=buffers["ring_bank"],
            null_block_id=NULL_BLOCK_ID,
            # The op's checkpoint rounding, with a seed fresh every step.
            rand_seed=self.seed(0),
            stochastic_rounding=GDP_REPLAY_ROUNDING,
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

    def step_of(self, metadata: object) -> GdpReplayStep | None:
        """This step's plan of `metadata`'s group; None for a step without
        replay rows."""
        return self._steps.get(id(metadata))


def validate_gdp_replay(vllm_config: VllmConfig) -> None:
    """Reject configurations FlashInfer's `gdp_conv_replay` cannot run, and
    warn about the Mamba rounding options it ignores."""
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
    # Pipeline parallelism: the model rejects it for every configuration.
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
        # The cursors live outside the KV cache, so a transferred block
        # arrives without them.
        raise ValueError(
            "GDP replay does not support KV connectors (P/D disaggregation, "
            "KV cache offload) yet"
        )
    fp8 = cache_config.mamba_ssm_cache_dtype == "fp8"
    if fp8 and cache_config.enable_prefix_caching:
        raise ValueError("FP8 GDP replay requires --no-enable-prefix-caching")
    mamba_config = vllm_config.mamba_config
    if (
        mamba_config.enable_stochastic_rounding
        or mamba_config.stochastic_rounding_philox_rounds
    ):
        logger.warning_once(
            "GDP replay rounds its %s checkpoint with a shared seed "
            "per layer per decode step. FP32 uses no stochastic rounding. "
            "--enable-mamba-cache-stochastic-rounding "
            "and --mamba-cache-philox-rounds do not affect this path.",
            "FP8" if fp8 else "FP16 or BF16",
            scope="global",
        )
