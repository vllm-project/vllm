# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Planning and kernels of the overlapped DCP KV gather: a wrong split reads rows
the chunk is still writing, and ranks that disagree wait on each other's barriers
forever."""

import inspect
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.attention import kv_ce_triton_launch as launch
from vllm.config import ParallelConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata
from vllm.v1.attention.ops import kv_ce_overlap
from vllm.v1.attention.ops.kv_ce_overlap import (
    DCPPrefillStep,
    KVCEOverlapPlan,
    LayerOrder,
    build_kv_ce_overlap_plan,
    dcp_min_shard_rows,
    dcp_shard_rows,
    shard_lens,
)


def _plan(**overrides):
    kwargs = {
        "num_chunks": 1,
        "num_entries": 1,
        "num_decode_tokens": 0,
        "shard_rows": 256_000,
        "context_start": 1_007_616,
        "dcp_size": 4,
        "interleave": 1,
        "shard_capacity": 524_288,
        "gathered_capacity": 1_048_576,
    }
    return build_kv_ce_overlap_plan(**{**kwargs, **overrides})


def _parallel_config(tp_size: int, pcp_size: int, dcp_size: int) -> ParallelConfig:
    return ParallelConfig(
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        dcp_kv_prefetch=True,
        distributed_executor_backend="mp",
    )


@pytest.mark.parametrize("tp_size, pcp_size, dcp_size", [(2, 1, 1), (2, 2, 1)])
def test_prefetch_requires_dcp(tp_size, pcp_size, dcp_size):
    with pytest.raises(ValueError, match="dcp_kv_prefetch requires"):
        _parallel_config(tp_size, pcp_size, dcp_size)


@pytest.mark.parametrize(
    "tp_size, pcp_size, dcp_size", [(2, 1, 2), (1, 2, 2), (2, 2, 4)]
)
def test_prefetch_allows_tp_dcp_and_pcp_dcp(tp_size, pcp_size, dcp_size):
    cfg = _parallel_config(tp_size, pcp_size, dcp_size)
    assert cfg.dcp_kv_prefetch is True


def _token_rows(
    tokens: np.ndarray, dcp_size: int, interleave: int, block_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """(DCP rank, shard row) of each token, by the slot mapping of the KV cache."""
    virtual = block_size * dcp_size
    offsets = tokens % virtual
    ranks = offsets // interleave % dcp_size
    rows = (
        tokens // virtual * block_size
        + offsets // (interleave * dcp_size) * interleave
        + offsets % interleave
    )
    return ranks, rows


@pytest.mark.parametrize("dcp_size", [2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 16, 64])
@pytest.mark.parametrize(
    "start, chunk",
    [(1_007_616, 16_384), (1_019_904, 4_096), (65_537, 4_097), (1_000, 3)],
)
def test_split_keeps_every_chunk_row_out_of_the_head(
    dcp_size, interleave, start, chunk
):
    """The head is read while the chunk writes its rows: it must hold only rows
    of tokens before the chunk, on every rank."""
    block_size = 64
    end = start + chunk
    ranks, rows = _token_rows(np.arange(end), dcp_size, interleave, block_size)
    shard_rows = int(np.bincount(ranks, minlength=dcp_size).max())
    plan, reason = _plan(
        shard_rows=shard_rows,
        context_start=start,
        dcp_size=dcp_size,
        interleave=interleave,
        shard_capacity=shard_rows,
        gathered_capacity=dcp_size * shard_rows,
    )
    assert reason == "planned"
    assert rows[start:].min() >= plan.head_rows
    old_lens = []
    for rank in range(dcp_size):
        old_rows = np.sort(rows[:start][ranks[:start] == rank])
        assert np.array_equal(old_rows, np.arange(old_rows.size))
        old_lens.append(old_rows.size)
    # As long as possible: on the shortest rank, the next row is the chunk's.
    assert plan.head_rows == min(old_lens)


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"num_chunks": 2}, "multiple_chunks_or_requests"),
        ({"num_entries": 2}, "multiple_chunks_or_requests"),
        ({"num_decode_tokens": 1}, "decode_rows"),
        ({"context_start": None}, "no_context"),
        ({"context_start": 0}, "no_context"),
        ({"context_start": 3}, "no_context"),
        ({"shard_capacity": 255_999}, "shard_capacity"),
        ({"gathered_capacity": 1_023_999}, "gathered_capacity"),
    ],
)
def test_ineligible_steps_stay_serial(overrides, reason):
    assert _plan(**overrides) == (None, reason)


def test_one_layer_of_a_full_context_fits_exactly():
    plan, reason = _plan(gathered_capacity=1_024_000)
    assert reason == "planned"
    assert plan == KVCEOverlapPlan(256_000, 251_904, 1_007_616)


def _forward(order: LayerOrder, names: str) -> list[tuple[int | None, str | None]]:
    """Position of each layer in one forward, and the layer the order expects
    next."""
    out = []
    for i, name in enumerate(names):
        position = order.advance(name, new_forward=i == 0)
        following = None
        if order.in_order and order.cursor < len(order.names):
            following = order.names[order.cursor]
        out.append((position, following))
    return out


ORDERED = [(0, "b"), (1, "c"), (2, "d"), (3, "e"), (4, None)]
UNKNOWN = [(None, None)] * 5


def test_layer_order_learns_and_resets_on_deviation():
    order = LayerOrder()
    assert _forward(order, "abcde") == UNKNOWN
    assert _forward(order, "abcde") == ORDERED
    for odd in ("abc", "bcde", "abcdef", "abde"):
        _forward(order, odd)
        assert _forward(order, "abcde") == UNKNOWN
        assert _forward(order, "abcde") == ORDERED
    dup = LayerOrder()
    assert _forward(dup, "abca") == [(None, None)] * 4
    assert _forward(dup, "abca") == [(None, None)] * 4


def _chunk(shard_rows: int, context_start: int | None):
    chunk_type = FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill.Chunk
    return chunk_type(
        tokens_slice=slice(0, 1),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        req_start_idx=0,
        workspace_starts=torch.zeros(1, dtype=torch.int32),
        chunk_tot_seqlen=shard_rows,
        context_start=context_start,
    )


def _pcp_restore(chunk: int, pcp: int) -> tuple[torch.Tensor, int]:
    """Gathered row of each chunk token under the load-balanced PCP split: rank
    `r` holds pieces `r` and `2 * pcp - 1 - r`, each rank padded to the largest
    share."""
    bounds = np.linspace(0, chunk, 2 * pcp + 1).astype(int)
    shares = [
        list(range(bounds[r], bounds[r + 1]))
        + list(range(bounds[2 * pcp - 1 - r], bounds[2 * pcp - r]))
        for r in range(pcp)
    ]
    padded = max(len(share) for share in shares)
    restore = torch.empty(chunk, dtype=torch.int64)
    for rank, share in enumerate(shares):
        restore[share] = rank * padded + torch.arange(len(share))
    return restore, pcp * padded


def stage_slot_map(
    context_start: int,
    seq_end: int,
    restore_idx: torch.Tensor | None,
    rows: int,
    dcp_size: int,
    interleave: int,
    per_rank: int,
) -> torch.Tensor:
    """The scratch slot of each new row: the reference of `kv_ce_rows.stage_slots`.

    Token `context_start + g` is row `restore_idx[g]` (or `g` when `restore_idx`
    is None). DCP rank `p`'s new rows go in token order to slots
    `[p * per_rank, p * per_rank + new_p - old_p)`; unmapped rows get -1.
    """
    device = restore_idx.device if restore_idx is not None else torch.device("cpu")
    tokens = torch.arange(context_start, seq_end, dtype=torch.int64, device=device)
    owner = tokens // interleave % dcp_size
    shard_row = tokens // (interleave * dcp_size) * interleave + tokens % interleave
    base = context_start // interleave // dcp_size * interleave
    remainder = context_start - base * dcp_size
    ranks = torch.arange(dcp_size, dtype=torch.int64, device=device)
    old = base + (remainder - ranks * interleave).clamp(0, interleave)
    slots = torch.full((rows,), -1, dtype=torch.int64, device=device)
    target = (
        restore_idx
        if restore_idx is not None
        else torch.arange(seq_end - context_start, dtype=torch.int64, device=device)
    )
    slots[target] = owner * per_rank + shard_row - old[owner]
    return slots


@pytest.mark.parametrize("dcp_size", [2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 16, 64])
@pytest.mark.parametrize(
    "start, chunk", [(1_007_616, 16_384), (1_019_904, 4_096), (65_537, 4_097)]
)
def test_staged_rows_land_where_the_serial_gather_puts_them(
    dcp_size, interleave, start, chunk
):
    """Quantize into the scratch by slot, upconvert each rank's range into its slot
    range: every new row ends where the rank-major gather of the shards has it."""
    block_size = 64
    end = start + chunk
    ranks, rows = _token_rows(np.arange(end), dcp_size, interleave, block_size)
    old, new = shard_lens(start, end, dcp_size, interleave)
    shard = max(new)
    restore, gathered_rows = _pcp_restore(chunk, dcp_size)
    per_rank = -(-max(n - o for n, o in zip(new, old)) // block_size) * block_size
    slots = stage_slot_map(
        start, end, restore, gathered_rows, dcp_size, interleave, per_rank
    )
    assert int((slots >= 0).sum()) == chunk
    # A gathered row holds its token id; padding rows hold -2.
    gathered = torch.full((gathered_rows,), -2, dtype=torch.int64)
    gathered[restore] = torch.arange(start, end)
    scratch = torch.full((dcp_size * per_rank,), -1, dtype=torch.int64)
    keep = slots >= 0
    scratch[slots[keep]] = gathered[keep]
    region = torch.full((dcp_size * shard,), -1, dtype=torch.int64)
    for rank in range(dcp_size):
        count = new[rank] - old[rank]
        start_row = rank * shard + old[rank]
        region[start_row : start_row + count] = scratch[
            rank * per_rank : rank * per_rank + count
        ]
    expected = torch.full((dcp_size * shard,), -1, dtype=torch.int64)
    tokens = np.arange(start, end)
    expected[torch.from_numpy(ranks[start:] * shard + rows[start:])] = torch.from_numpy(
        tokens
    )
    assert torch.equal(region, expected)


def test_copy_batch_and_head_chunks_submit_via_swap_blocks_batch(monkeypatch):
    """CopyBatch drops empty entries, head_chunks splits on whole rows within
    COPY_CHUNK_BYTES, and submission forwards CPU int64 tensors to
    `ops.swap_blocks_batch(..., is_src_access_order_any=False)`."""
    batch = kv_ce_overlap.make_copy_batch(
        [(0x100, 0x900, 32), (0x200, 0xA00, 0), (0x300, 0xB00, 8)]
    )
    assert (batch.count, batch.nbytes) == (2, 40)
    assert (
        batch.src_ptrs.device.type == "cpu"
        and batch.src_ptrs.dtype == torch.int64
        and batch.src_ptrs.tolist() == [0x900, 0xB00]
        and batch.dst_ptrs.tolist() == [0x100, 0x300]
        and batch.sizes.tolist() == [32, 8]
    )

    row = kv_ce_overlap.KV_ENTRY_BYTES
    per_chunk = kv_ce_overlap.COPY_CHUNK_BYTES // row
    copies = [(0x100, 1 << 40, (2 * per_chunk + 7) * row), (1 << 41, 1 << 42, row)]
    chunks = kv_ce_overlap.head_chunks(copies, row)
    assert len(chunks) == 3 and chunks[-1].count == 2
    assert all(c.nbytes <= kv_ce_overlap.COPY_CHUNK_BYTES for c in chunks)
    assert sum(c.nbytes for c in chunks) == sum(s for *_, s in copies)

    calls: list[tuple] = []

    def fake_swap(src_ptrs, dst_ptrs, sizes, is_src_access_order_any=False):
        assert is_src_access_order_any is False
        calls.append(
            tuple(zip(dst_ptrs.tolist(), src_ptrs.tolist(), sizes.tolist()))
        )

    monkeypatch.setattr(kv_ce_overlap.ops, "swap_blocks_batch", fake_swap)
    overlap = kv_ce_overlap.KVCEOverlap.__new__(kv_ce_overlap.KVCEOverlap)
    overlap._copy(chunks)
    assert calls == [
        tuple(zip(c.dst_ptrs.tolist(), c.src_ptrs.tolist(), c.sizes.tolist()))
        for c in chunks
    ]
    calls.clear()
    overlap._copy(kv_ce_overlap.head_chunks([(0, 8, 0)], row))
    assert calls == []


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_pull_order_is_conflict_free_across_all_ranks(world_size: int):
    """At every ring step, no two ranks pull from the same peer simultaneously."""
    orders = []
    for rank in range(world_size):
        ov = kv_ce_overlap.KVCEOverlap.__new__(kv_ce_overlap.KVCEOverlap)
        ov.world_size = world_size
        ov.rank = rank
        order = ov._pull_order()
        assert len(order) == world_size - 1
        assert rank not in order
        assert set(order) == set(range(world_size)) - {rank}
        orders.append(order)
    for step in range(world_size - 1):
        peers_at_step = [orders[r][step] for r in range(world_size)]
        assert len(set(peers_at_step)) == world_size


@pytest.mark.parametrize(
    "head_rows, expect_pipelined",
    [(1024, False), (kv_ce_overlap.PIPELINE_MIN_ROWS, True)],
)
def test_fp8_head_uses_multistream_copy_engine_and_staggered_pull_order(
    monkeypatch, head_rows: int, expect_pipelined: bool
):
    """Verify HEAD_READY precedes copy_ready and own upconvert, copies run on
    copy_stream via ops.swap_blocks_batch (switching streams once) in staggered
    pull_order, and long heads pipeline per-peer upconverts behind per-peer
    copy events into the single reused context region."""
    world, rank = 4, 1
    shard_rows = head_rows + 64
    ov = kv_ce_overlap.KVCEOverlap.__new__(kv_ce_overlap.KVCEOverlap)
    ov.world_size = world
    ov.rank = rank
    ov.wire_rows = shard_rows
    ov.wire_peers = [p for p in range(world) if p != rank]
    ov.pull_order = ov._pull_order()
    ov.wire_index = {p: i for i, p in enumerate(ov.wire_peers)}
    ov.stage_ptr = 0x10_0000_0000
    ov.remote_ptrs = [0x20_0000_0000 + p * 0x1_0000_0000 for p in range(world)]
    ov.own_wire = torch.zeros(
        (shard_rows, kv_ce_overlap.KV_ENTRY_BYTES), dtype=torch.uint8
    )
    ov.wire_cache = torch.zeros((1, 1, 1), dtype=torch.uint8)
    ov.wire_table = torch.zeros((len(ov.wire_peers), 1), dtype=torch.int32)
    ov.wire_part_table = [ov.wire_table[i : i + 1] for i in range(len(ov.wire_peers))]
    ov.wire_zero = torch.zeros(1, dtype=torch.int32)
    ov.wire_bounds = torch.tensor([0, 2**31 - 1], dtype=torch.int32)
    ov.slot_starts = torch.zeros(world, dtype=torch.int32)
    ov.peer_new = torch.full((world,), shard_rows, dtype=torch.int32)
    ov.gathered = torch.zeros((world * shard_rows, 4), dtype=torch.bfloat16)
    ov.gathered_ptr = ov.gathered.data_ptr()
    ov.row_bytes = 4 * 2
    ov.side = SimpleNamespace(cuda_stream=101)
    ov.side_handle = 101
    ov.copy_stream = SimpleNamespace(cuda_stream=202)
    ov.copy_handle = 202
    ov.copy_ready = 900
    ov.peer_events = [901, 902, 903]

    events: list[tuple] = []
    active_stream = [101]
    stream_switches: list[int] = []

    def fake_set_stream(stream):
        active_stream[0] = stream.cuda_stream
        stream_switches.append(stream.cuda_stream)

    def fake_swap(src_ptrs, dst_ptrs, sizes, is_src_access_order_any=False):
        assert is_src_access_order_any is False
        assert (
            src_ptrs.device.type == "cpu"
            and src_ptrs.dtype == torch.int64
            and dst_ptrs.dtype == torch.int64
            and sizes.dtype == torch.int64
        )
        peers = [
            (src - 0x20_0000_0000) // 0x1_0000_0000 for src in src_ptrs.tolist()
        ]
        events.append(("copy", active_stream[0], tuple(peers)))

    class _FakeDriver:
        def record(self, ev, stream):
            events.append(("record", ev, stream))

        def wait_event(self, stream, ev):
            events.append(("wait", stream, ev))

    ov.driver = _FakeDriver()
    ov._head_ready = lambda: events.append(("head_ready",))  # type: ignore[method-assign]

    monkeypatch.setattr(torch.cuda, "set_stream", fake_set_stream)
    monkeypatch.setattr(kv_ce_overlap.ops, "swap_blocks_batch", fake_swap)
    monkeypatch.setattr(
        kv_ce_overlap.ops,
        "cp_gather_cache",
        lambda *a, **kw: events.append(("pack_own",)),
    )
    monkeypatch.setattr(
        kv_ce_overlap.ops,
        "cp_gather_and_upconvert_fp8_kv_cache",
        lambda src, dst, *a, **kw: events.append(
            (
                "upconvert_own" if src is not ov.wire_cache else "upconvert_peer",
                dst.shape[0],
            )
        ),
    )

    plan = KVCEOverlapPlan(
        shard_rows=shard_rows,
        head_rows=head_rows,
        context_start=head_rows * world,
        old_lens=(head_rows,) * world,
        new_lens=(shard_rows,) * world,
        seq_end=shard_rows * world,
    )
    chunk = _chunk(shard_rows, plan.context_start)
    ov.step = kv_ce_overlap._Step(plan, [chunk], ov.gathered_ptr)
    ov._fp8_head(torch.zeros((1, 1, 1), dtype=torch.uint8), chunk, plan)

    assert ov.step.head is not None
    assert ov.step.head.pipelined is expect_pipelined
    # Stream switches once to copy_stream and once back to side.
    assert stream_switches == [202, 101]
    # Order invariant: pack -> head_ready -> copy_ready fork -> copy_stream pulls
    # -> own upconvert -> wait peer event(s) -> peer upconvert(s).
    idx_pack = events.index(("pack_own",))
    idx_ready = events.index(("head_ready",))
    idx_fork = events.index(("record", 900, 101))
    idx_own_up = events.index(("upconvert_own", head_rows))
    assert idx_pack < idx_ready < idx_fork < idx_own_up

    copy_events = [e for e in events if e[0] == "copy"]
    assert all(e[1] == 202 for e in copy_events)
    copied_peers = [p for e in copy_events for p in e[2]]
    # Deduplicate consecutive chunks of the same peer while preserving order.
    dedup_peers = [
        p for i, p in enumerate(copied_peers) if i == 0 or p != copied_peers[i - 1]
    ]
    assert dedup_peers == [2, 3, 0]  # staggered pull_order for rank=1, world=4

    if expect_pipelined:
        peer_upconverts = [e for e in events if e[0] == "upconvert_peer"]
        assert len(peer_upconverts) == 3
        for ev_id in ov.peer_events:
            assert ("record", ev_id, 202) in events
            assert ("wait", 101, ev_id) in events
    else:
        assert ("record", 901, 202) in events
        assert ("wait", 101, 901) in events
        # 2 contiguous runs for rank=1 in world=4: [0] and [2, 3]
        assert len([e for e in events if e[0] == "upconvert_peer"]) == 2


def _layer(name: str = "a") -> SimpleNamespace:
    """A layer whose cache holds raw `fp8_ds_mla` rows."""
    cache = torch.zeros((1, 2, kv_ce_overlap.KV_ENTRY_BYTES), dtype=torch.uint8)
    return SimpleNamespace(layer_name=name, kv_cache=cache)


def _planner(world: int, names: tuple[str, ...] = ("a",)):
    """A `KVCEOverlap` that can plan steps of layers `names` without a device; the
    batches of stream memory operations it issues are recorded."""
    overlap = kv_ce_overlap.KVCEOverlap.__new__(kv_ce_overlap.KVCEOverlap)
    overlap.world_size = world
    overlap.shard_capacity = 1 << 20
    overlap.gathered_capacity = 4 * world * (1 << 20)
    overlap.wire_rows = 1 << 20
    overlap.order = LayerOrder()
    for _ in range(2):
        for name in names:
            overlap.order.advance(name, name == names[0])
    overlap.layers = {name: _layer(name) for name in names}
    overlap.plan = overlap.step = overlap.pending = overlap.forward = None
    overlap.position = None
    overlap.plan_count = overlap.plan_seq = 0
    overlap.interleave, overlap.restore_idx = 1, None
    overlap.gathered_ptr, overlap.row_bytes = 1 << 30, 1152
    writes: list = []

    def writer(slot: int) -> SimpleNamespace:
        def write(stream, start, values):
            writes.append((slot, stream, start, list(values)))

        return SimpleNamespace(write=write)

    writers: list = [writer(s) for s in range(kv_ce_overlap.PLAN_SLOTS)]
    overlap.table_writers, overlap.table_writer = writers, writers[0]
    return overlap, writes


def _mock_stream(monkeypatch) -> None:
    stream = SimpleNamespace(cuda_stream=7)
    monkeypatch.setattr(kv_ce_overlap, "current_stream", lambda: stream)


def _step_info(start: int, end: int, with_restore: bool = True) -> DCPPrefillStep:
    restore = torch.zeros(end - start, dtype=torch.int64) if with_restore else None
    return DCPPrefillStep(start, end, restore)


def _prefill_of(chunk):
    prefill = SimpleNamespace(chunks=[chunk])
    return lambda name: prefill


@pytest.mark.parametrize("with_restore", [True, False])
def test_a_step_is_planned_from_the_schedule_without_asking_a_rank(
    monkeypatch, with_restore
):
    """The plan follows from `DCPPrefillStep` (with PCP `restore_idx` or without
    it for TP+DCP identity order). Its tables go out in one batch with the plan
    word, and consecutive plans alternate between the two words."""
    world, start, end = 4, 1_007_616, 1_024_000
    overlap, writes = _planner(world)
    _mock_stream(monkeypatch)
    shard = dcp_shard_rows(end, world, 0, 1)
    chunk = _chunk(shard, start)
    overlap._derive_plan(
        "a", _prefill_of(chunk), 0, 1, _step_info(start, end, with_restore)
    )
    plan = overlap.plan
    assert plan is not None
    assert (plan.shard_rows, plan.context_start, plan.seq_end) == (shard, start, end)
    assert plan.head_rows == dcp_min_shard_rows(start, world, 1)
    assert plan.old_lens == tuple(dcp_shard_rows(start, world, r, 1) for r in range(4))
    assert (overlap.restore_idx is not None) is with_restore
    step = overlap.step
    assert step.plan is plan and step.chunks == [chunk] and not step.checked
    low, high = kv_ce_overlap.plan_hash(plan.digest())
    tables = [plan.head_rows, *(p * shard for p in range(world)), *plan.new_lens]
    assert writes == [(1, 7, -2, [low, high, *tables])] and step.slot == 1
    del writes[:]
    overlap._derive_plan(
        "a",
        _prefill_of(_chunk(shard, start)),
        0,
        1,
        _step_info(start, end, with_restore),
    )
    assert overlap.step.slot == 0 and writes[0][0] == 0


@pytest.mark.parametrize(
    "field", ["chunks", "entries", "decode_tokens", "shard_rows", "context_start"]
)
def test_a_rank_whose_metadata_contradicts_the_schedule_raises(monkeypatch, field):
    """Staying serial alone would leave the peers waiting at their barriers."""
    world, start, end = 4, 4096, 8192
    overlap, writes = _planner(world)
    _mock_stream(monkeypatch)
    shard = dcp_shard_rows(end, world, 0, 1)
    chunk = _chunk(shard, start)
    prefill = SimpleNamespace(chunks=[chunk])
    decode_tokens = 0
    if field == "chunks":
        prefill.chunks.append(chunk)
    elif field == "entries":
        chunk.block_table = torch.zeros(2, 1, dtype=torch.int32)
    elif field == "decode_tokens":
        decode_tokens = 1
    elif field == "shard_rows":
        chunk.chunk_tot_seqlen = shard + 1
    else:
        chunk.context_start = start - 1
    with pytest.raises(RuntimeError, match="implies"):
        overlap._derive_plan(
            "a", lambda name: prefill, decode_tokens, 1, _step_info(start, end)
        )
    assert overlap.plan is None and writes == []


def test_a_dummy_batch_pays_no_barrier(monkeypatch):
    """A capture or warmup forward runs on every rank alike with a batch the
    scheduler did not make: an owed HEAD_DONE stays owed until the next scheduled
    step, and nothing is packed before it."""
    overlap = kv_ce_overlap.KVCEOverlap.__new__(kv_ce_overlap.KVCEOverlap)
    barriers: list = []
    overlap.handle = SimpleNamespace(
        barrier=lambda channel, timeout_ms: barriers.append(channel)
    )
    vars(overlap)["_wait"] = lambda waiter, signaler: barriers.append("wait")
    overlap.head_done_owed = True
    overlap._serial(scheduled=False)
    assert barriers == [] and overlap.head_done_owed
    monkeypatch.setattr(kv_ce_overlap, "current_stream", lambda: None)
    overlap.side = None
    overlap._serial(scheduled=True)
    assert barriers == ["wait", kv_ce_overlap.CHANNEL_HEAD_DONE]
    assert not overlap.head_done_owed


def test_flashmla_sparse_starts_next_after_attention_and_handles_serial_fallback(
    monkeypatch,
):
    """Sparse MLA starts the next layer's prefetch strictly after attention so
    the single gathered context region can be reused safely, and falls back to
    the shared workspace when a multi-request serial chunk exceeds that single
    region."""
    from vllm.v1.attention.backends.mla import flashmla_sparse as sparse_mod

    events: list[tuple] = []
    dcp, shard_rows, q_dim, kv_dim, heads = 4, 16, 8, 4, 4
    joined = torch.zeros((dcp * shard_rows, q_dim), dtype=torch.bfloat16)

    def _rec(ev, ret=None):
        events.append(ev)
        return ret

    stub_overlap = SimpleNamespace(
        gathered_capacity=dcp * shard_rows,
        begin_layer=lambda *a, **kw: events.append(("begin_layer",)),
        shard_view=lambda n: torch.zeros((n, q_dim), dtype=torch.bfloat16),
        join=lambda chunk, scheduled=True: _rec(("join", scheduled), joined),
        start_next=lambda: events.append(("start_next",)),
        serial_region=lambda chunk: _rec(
            ("serial_region", int(chunk.chunk_tot_seqlen)),
            torch.zeros(
                (dcp * int(chunk.chunk_tot_seqlen), q_dim), dtype=torch.bfloat16
            ),
        ),
    )

    impl = object.__new__(sparse_mod.FlashMLASparseImpl)
    impl.kv_ce_overlap = stub_overlap
    impl.index_group = None
    impl.pcp_dcp_kv_gather = True
    impl.dcp_world_size = dcp
    impl.kv_cache_dtype = "fp8_ds_mla"
    impl.prefill_padding = 4
    impl.kv_lora_rank = kv_dim
    impl.workspace_specs = ()

    padded_out = torch.zeros((2 * heads * kv_dim,), dtype=torch.bfloat16)
    compact_out = torch.zeros((2, heads, kv_dim), dtype=torch.bfloat16)
    ws_gathered = torch.zeros((2 * dcp * shard_rows, q_dim), dtype=torch.bfloat16)
    fake_ws = SimpleNamespace(
        get_simultaneous=lambda *specs: (
            None,
            torch.zeros((shard_rows, q_dim), dtype=torch.bfloat16),
            ws_gathered,
            padded_out,
            compact_out,
        )
    )
    monkeypatch.setattr(sparse_mod, "current_workspace_manager", lambda: fake_ws)
    monkeypatch.setattr(
        sparse_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata={})
    )
    monkeypatch.setattr(
        sparse_mod,
        "_pcp_dcp_prefill_step",
        lambda: (DCPPrefillStep(64, 128, None), True),
    )
    monkeypatch.setattr(
        impl,
        "_convert_prefill_topk",
        lambda chunk, topk, meta, prefill: (topk, torch.ones(2, dtype=torch.int32)),
    )
    monkeypatch.setattr(
        impl,
        "_bf16_flash_mla_kernel",
        lambda q, kv, topk, topk_len, out: _rec(
            ("attention", kv.data_ptr() == joined.data_ptr()),
            (torch.ones((q.shape[0], heads, kv_dim), dtype=torch.bfloat16), None),
        ),
    )

    chunk = _chunk(shard_rows, 64)
    chunk.tokens_slice = slice(0, 2)
    fp8_meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode(
        num_prefills=1,
        num_prefill_tokens=2,
        prefill=FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill(
            request_ids=torch.zeros(2, dtype=torch.int32),
            workspace_starts=torch.zeros(1, dtype=torch.int32),
            chunks=[chunk],
        ),
    )
    attn_meta = SimpleNamespace(
        block_size=64,
        num_decode_tokens=0,
        cp_kv_cache_interleave_size=1,
        fp8_extra_metadata=fp8_meta,
    )
    q = torch.zeros((2, heads, q_dim), dtype=torch.bfloat16)
    kv_cache = torch.zeros((1, 64, 1), dtype=torch.uint8)
    topk = torch.zeros((2, 4), dtype=torch.int32)
    layer = SimpleNamespace(layer_name="layer.1")

    impl._forward_fp8_kv_separate_prefill_decode(q, kv_cache, topk, attn_meta, layer)
    assert events == [
        ("begin_layer",),
        ("join", True),
        ("attention", True),
        ("start_next",),
    ]

    # Serial all-gather uses single overlap region when it fits, and shared
    # workspace when a multi-request serial chunk exceeds it.
    all_gathers: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        sparse_mod, "get_dcp_group", lambda: SimpleNamespace(device_group=None)
    )
    monkeypatch.setattr(
        sparse_mod.dist,
        "all_gather_into_tensor",
        lambda dst, src, group=None: all_gathers.append(
            (dst.shape[0], dst.data_ptr() == ws_gathered.data_ptr())
        ),
    )
    events.clear()
    small_chunk = _chunk(shard_rows, None)
    impl._gather_prefill_chunk(
        small_chunk,
        torch.zeros((shard_rows, q_dim), dtype=torch.bfloat16),
        topk,
        attn_meta,
        fp8_meta.prefill,
        joined_kv=None,
    )
    assert events == [("serial_region", shard_rows)]
    assert all_gathers == [(dcp * shard_rows, False)]

    events.clear()
    all_gathers.clear()
    big_chunk = _chunk(shard_rows + 4, None)
    impl._gather_prefill_chunk(
        big_chunk,
        torch.zeros((shard_rows + 4, q_dim), dtype=torch.bfloat16),
        topk,
        attn_meta,
        fp8_meta.prefill,
        joined_kv=None,
    )
    assert events == []
    assert all_gathers == [(dcp * (shard_rows + 4), True)]


STAGE_SCRIPT = r"""
import torch
from vllm.v1.attention.ops import kv_ce_rows
from vllm.v1.attention.ops.kv_ce_overlap import dcp_shard_rows

STAGE_SLOT_MAP

# The slots of every gathered row (both PCP restore_idx and TP+DCP identity order).
g = torch.Generator().manual_seed(0)
for start, new, dcp, interleave, pad in (
    (1_007_616, 16_384, 4, 1, 0),
    (4_096, 4_096, 8, 1, 16),
    (130_001, 4_099, 4, 64, 8),
    (7, 1, 4, 16, 0),
    (2**33 + 5, 2_050, 8, 256, 4),
):
    rows = new + pad
    restore = torch.randperm(rows, generator=g)[:new]
    counts = [
        dcp_shard_rows(start + new, dcp, r, interleave)
        - dcp_shard_rows(start, dcp, r, interleave)
        for r in range(dcp)
    ]
    per_rank = -(-max(counts) // 64) * 64
    want = stage_slot_map(start, start + new, restore, rows, dcp, interleave, per_rank)
    slots = torch.full((rows,), -1, dtype=torch.int64)
    stage_slots(restore, slots, start, interleave, dcp, per_rank)
    assert torch.equal(slots, want), (start, new, dcp, interleave)
    # Identity order (restore_idx=None, e.g. TP + DCP without PCP reordering).
    want_id = stage_slot_map(start, start + new, None, rows, dcp, interleave, per_rank)
    slots_id = torch.full((rows,), -1, dtype=torch.int64)
    stage_slots(None, slots_id, start, interleave, dcp, per_rank, new_rows=new)
    assert torch.equal(slots_id, want_id), ("identity", start, new, dcp, interleave)

# Every rank's staged entries, upconverted into its rows of the region.
ENTRY, ROW = kv_ce_rows.FP8_ENTRY, kv_ce_rows.ROW_DIM
entries = 96
raw = torch.empty((entries, ENTRY), dtype=torch.uint8)
values = (torch.randn(entries, 512, generator=g) * 50).clamp(-448, 448)
raw[:, :512] = values.to(torch.float8_e4m3fn).view(torch.uint8)
scales = 2.0 ** torch.randint(-3, 4, (entries, 4), generator=g).float()
raw[:, 512:528] = scales.view(torch.uint8).view(entries, 16)
rope = torch.randn(entries, 64, generator=g).to(torch.bfloat16)
raw[:, 528:] = rope.view(torch.uint8).view(entries, 128)
nope = raw[:, :512].view(torch.float8_e4m3fn).float()
full = torch.cat(
    [(nope * scales.repeat_interleave(128, dim=1)).to(torch.bfloat16), rope], dim=1
)
i32 = torch.int32
sources = torch.tensor([0, 32, 64, 80], dtype=i32)
targets = torch.tensor([5, 60, 100, 170], dtype=i32)
counts = torch.tensor([17, 0, 16, 9], dtype=i32)
region = torch.full((200, ROW), 3.0, dtype=torch.bfloat16)
cache = raw.view(-1, 16, ENTRY)
stage_rows(cache, sources, targets, counts, region, 17)
want = torch.full((200, ROW), 3.0, dtype=torch.bfloat16)
for s, t, c in zip(sources.tolist(), targets.tolist(), counts.tolist()):
    want[t : t + c] = full[s : s + c]
assert torch.equal(region.view(torch.int16), want.view(torch.int16))
print("ok")
"""


def test_the_staging_kernels_place_every_ranks_new_rows():
    """Run under the Triton interpreter: no GPU needed."""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            inspect.getsource(launch)
            + STAGE_SCRIPT.replace("STAGE_SLOT_MAP", inspect.getsource(stage_slot_map)),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-3000:]


PLAN_CHECK_SCRIPT = r"""
import torch
from vllm.v1.attention.ops import kv_ce_rows

words = torch.zeros(4 * 8, dtype=torch.int64)
deltas = torch.arange(4, dtype=torch.int64) * 64
for slot in (0, 1):
    words[slot::8] = 0x1234_5678_9ABC_DEF0 + slot
    plan_check(words, deltas, slot)
print("ok")
"""


def test_the_plan_check_kernel_reads_every_ranks_plan_word():
    """Run under the Triton interpreter: no GPU needed."""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(
        [sys.executable, "-c", inspect.getsource(launch) + PLAN_CHECK_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-3000:]


PLAN_TRAP_SCRIPT = r"""
import sys
import torch
from vllm.v1.attention.ops import kv_ce_rows

device = torch.device("cuda", 0)
words = torch.zeros(4 * 8, dtype=torch.int64, device=device)
deltas = torch.arange(4, dtype=torch.int64, device=device) * 64
words[1::8] = 77
kernel = kv_ce_rows.plan_check_kernel(4)
assert kernel is not None, "the plan check cannot be launched directly"
launch = kernel.bind(words_ptr=words.data_ptr(), deltas_ptr=deltas.data_ptr(), slot=1)
side = torch.cuda.Stream(device=device)
torch.accelerator.synchronize()
launch(side.cuda_stream, 1)
torch.accelerator.synchronize()
print("equal words pass", flush=True)
if sys.argv[1] == "differ":
    words[8 * 3 + 1] = 78
    torch.accelerator.synchronize()
    launch(side.cuda_stream, 1)
    try:
        torch.accelerator.synchronize()
    except RuntimeError as error:
        print("trapped:", str(error).splitlines()[0], flush=True)
        raise SystemExit(3)
    raise SystemExit("differing plan words passed")
"""


@pytest.mark.skipif(
    not (current_platform.is_cuda() and torch.cuda.is_available()),
    reason="needs a CUDA GPU",
)
@pytest.mark.parametrize("how", ["equal", "differ"])
def test_a_rank_whose_peer_planned_another_step_traps(how):
    """On the device: a peer's differing plan word triggers a device assertion."""
    result = subprocess.run(
        [sys.executable, "-c", PLAN_TRAP_SCRIPT, how],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "equal words pass" in result.stdout, result.stderr[-3000:]
    if how == "equal":
        assert result.returncode == 0, result.stderr[-3000:]
    else:
        assert result.returncode == 3 and "trapped" in result.stdout, (
            result.stdout[-2000:] + result.stderr[-3000:]
        )
