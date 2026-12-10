# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for FileSystemTierManager.

These tests use real disk I/O to verify the filesystem tier implementation.
The tier manager writes KV cache blocks to disk and reads them back, verifying
data integrity throughout the process.
"""

import errno
import mmap
import os
import signal
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.conftest import TEST_HASH_ALGO
from tests.v1.kv_offload.tiering.conftest import (
    make_gqa_offloading_spec,
    run_eviction_and_cross_tp_restart_promotion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import canonical_mapping
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingKVEventsConfig,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import ParentContext, TransferJob
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import (
    FileSystemTierManager,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool, JobState
from vllm.v1.kv_offload.tiering.hints import (
    TierStoreDecision,
    parse_tier_store_actions,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    JobKind,
    TieringOffloadingManager,
    TieringTransferJob,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NUM_BLOCKS = 8
_BLOCK_ELEMENTS = 128 * mmap.PAGESIZE  # 2MB per block for pagesize 4096.
_DTYPE: torch.dtype = torch.float32
_CTX = ReqContext(req_id="test")


def _parent_ctx(view, lock=None):
    return ParentContext(lock or threading.Lock(), view)


def _make_offloading_spec(
    enable_kv_cache_events: bool = False,
    *,
    tp_size: int = 1,
    rank: int = 0,
    world_size: int | None = None,
    replicated_layout: bool = False,
    is_parallelism_agnostic: bool = False,
) -> MagicMock:
    """Mock spec with an explicit global KV events flag."""
    if world_size is None:
        world_size = tp_size
    spec = MagicMock()
    spec.config = OffloadingConfig(
        groups=(),
        worker_kv_bytes_per_block=0,
        enable_kv_cache_events=enable_kv_cache_events,
        extra_config={},
        engine_id="test-engine",
        model=OffloadingModelConfig(name="test-model", dtype="float32"),
        cache=OffloadingCacheConfig(
            tokens_per_hash=16, blocks_per_chunk=1, hash_algo=TEST_HASH_ALGO
        ),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=world_size,
            local_world_size=world_size,
            tp_size=tp_size,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=is_parallelism_agnostic,
        ),
        replicated_layout=replicated_layout,
        kv_cache_layout="LBNHC",
    )
    spec.blocks_per_chunk = 1
    spec.kv_events_config = OffloadingKVEventsConfig(
        enable_kv_cache_events=enable_kv_cache_events,
        self_describing_kv_events=False,
    )
    return spec


_MOCK_OFFLOADING_SPEC = _make_offloading_spec(enable_kv_cache_events=False)


def key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(8, "big"), 0)


def make_job(
    job_id: int,
    keys: list[OffloadKey],
    chunk_ids: list[int] | None = None,
    is_promotion: bool = False,
    req_context: ReqContext = _CTX,
    positions: dict[OffloadKey, int] | None = None,
) -> TransferJob:
    if chunk_ids is None:
        chunk_ids = list(range(len(keys)))
    if is_promotion:
        chunk_ids_list = list(chunk_ids)
        return TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=job_id,
            req_context=req_context,
            keys=keys,
            alloc_fn=lambda k, _positions, ctx: (
                list(k),
                np.array(chunk_ids_list, dtype=np.int32),
            ),
        )
    return TieringTransferJob(
        kind=JobKind.STORE,
        job_id=job_id,
        keys=keys,
        chunk_ids=np.array(chunk_ids, dtype=np.int64),
        req_context=req_context,
        positions=positions,
    )


def drain(tier: FileSystemTierManager) -> list:
    """Block until all in-flight jobs finish, then collect results.
    Waits on the pool directly: drain_jobs() may drop loads that have not
    started yet.
    """
    tier._pool.wait_idle()
    return list(tier.get_finished_jobs())


def lookup_and_wait(
    tier: FileSystemTierManager,
    keys: list[OffloadKey],
    ctx: ReqContext = _CTX,
    timeout: float = 1.0,
) -> list[LookupResult]:
    """Perform a full async lookup cycle and return resolved results."""
    tier.lookup(keys, ctx)
    tier.on_schedule_end(
        ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not tier._lookup_manager._pending_results.empty():
            break
        time.sleep(0.01)
    return list(tier.lookup(keys, ctx))


def _page_aligned_zero_tensor(
    num_blocks: int, block_elements: int, dtype: torch.dtype = _DTYPE
) -> torch.Tensor:
    page_size = mmap.PAGESIZE
    dtype_num_bytes = torch.tensor([], dtype=dtype).element_size()

    num_bytes = num_blocks * block_elements * dtype_num_bytes
    num_bytes_aligned = num_bytes + page_size
    t = torch.zeros(num_bytes_aligned, dtype=torch.uint8)

    ptr = t.data_ptr()
    alignment_offset = ptr % page_size
    # Move tensor to next page regardless.
    shift = page_size - alignment_offset
    t = t[shift : shift + num_bytes]
    return t.view(dtype).view(num_blocks, block_elements)


def _page_aligned_rand_tensor(
    num_blocks: int, block_elements: int, dtype: torch.dtype = _DTYPE
) -> torch.Tensor:
    rand_tensor = _page_aligned_zero_tensor(num_blocks, block_elements)
    rand_tensor[:] = torch.rand(num_blocks, block_elements, dtype=dtype)
    return rand_tensor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fs_tier(tmp_path):
    tensor = _page_aligned_zero_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    mock_view = memoryview(tensor.numpy())
    tier = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(mock_view),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=4,
        n_write_threads=4,
    )
    yield tier, tensor
    tier.shutdown()


@pytest.fixture
def fs_tier_with_events(tmp_path):
    tensor = _page_aligned_zero_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    mock_view = memoryview(tensor.numpy())
    tier = FileSystemTierManager(
        offloading_spec=_make_offloading_spec(enable_kv_cache_events=True),
        parent_ctx=_parent_ctx(mock_view),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=4,
        n_write_threads=4,
        enable_kv_events=True,
        locality=Locality.LOCAL,
    )
    yield tier
    tier.shutdown()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_lookup_empty_tier(fs_tier):
    tier, _ = fs_tier
    results = lookup_and_wait(tier, [key(1), key(2)])
    assert results == [LookupResult.MISS, LookupResult.MISS]


def test_store_creates_file_and_lookup_succeeds(fs_tier):
    tier, _ = fs_tier
    job = make_job(1, [key(1)], [0])
    tier.submit_store(job)
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    assert lookup_and_wait(tier, [key(1)]) == [LookupResult.HIT]
    dest = tier.file_mapper.get_file_name(key(1))
    assert os.path.exists(dest), f"Expected file at {dest}"


def test_store_result_reports_when_the_job_finished(fs_tier):
    """Backpressure latency must end when the store finished, not when the
    scheduler polled it."""
    tier, _ = fs_tier
    jobs = [
        make_job(1, [key(1), key(2), key(3)], [0, 1, 2]),
        make_job(2, [key(4), key(5), key(6)], [3, 4, 5]),
    ]
    for job in jobs:
        tier.submit_store(job)
    tier._pool.wait_idle()
    polled_at = time.monotonic()
    results = {r.job_id: r for r in tier.get_finished_jobs()}
    for job in jobs:
        finished_at = results[job.job_id].finished_at
        assert finished_at is not None
        assert job.submit_time <= finished_at <= polled_at


def test_store_marks_a_cached_miss_present(fs_tier):
    tier, _ = fs_tier
    block_key = key(1)
    assert lookup_and_wait(tier, [block_key]) == [LookupResult.MISS]

    tier.submit_store(make_job(1, [block_key], [0]))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    assert lookup_and_wait(tier, [block_key]) == [LookupResult.HIT]


def test_store_accepts_block_published_by_another_writer(fs_tier, monkeypatch):
    """Losing the race to publish a block must not fail the store job.

    Another engine instance sharing the same root_dir can publish the block
    between the existence check and the rename, and some shared filesystems
    report that as EEXIST instead of replacing. Block file names are content
    hashes, so the file already in place holds the same data and the job has
    nothing left to do.
    """
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    # Python path only: EEXIST cannot be injected into the C extension.
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", False)
    tier, tensor = fs_tier
    dest = tier.file_mapper.get_file_name(key(1))

    tier.submit_store(make_job(1, [key(1)], [0]))
    assert all(r.success for r in drain(tier))
    with open(dest, "rb") as f:
        published = f.read()

    real_exists = os.path.exists
    real_replace = os.replace

    def racing_replace(src: str, dst: str) -> None:
        if dst == dest:
            raise FileExistsError(errno.EEXIST, "File exists", dst)
        real_replace(src, dst)

    # Hide the published block from the check, then lose the rename to it.
    monkeypatch.setattr(
        io_mod.os.path, "exists", lambda p: False if p == dest else real_exists(p)
    )
    monkeypatch.setattr(io_mod.os, "replace", racing_replace)

    # Distinct bytes, so the comparison below fails if the loser overwrites.
    tensor[1] = 1.0
    tier.submit_store(make_job(2, [key(1)], [1]))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    # The bytes were written before the rename lost, so they count.
    assert results[0].transfer_bytes == tier._block_size
    assert os.listdir(os.path.dirname(dest)) == [os.path.basename(dest)]
    with open(dest, "rb") as f:
        assert f.read() == published


def test_store_then_load_roundtrip(fs_tier):
    tier, _ = fs_tier
    job_s = make_job(1, [key(1), key(2)], [0, 1])
    tier.submit_store(job_s)
    store_results = drain(tier)
    assert all(r.success for r in store_results)

    assert lookup_and_wait(tier, [key(1), key(2)]) == [
        LookupResult.HIT,
        LookupResult.HIT,
    ]

    job_l = make_job(2, [key(1), key(2)], [2, 3], is_promotion=True)
    tier.submit_load(job_l)
    load_results = drain(tier)
    assert all(r.success for r in load_results)
    # A successful load must NOT touch the file: the delete path fires only on
    # a provable short read, so a good block stays on disk (guards against an
    # over-eager delete regressing to upstream's delete-on-any-error).
    for k in (key(1), key(2)):
        assert os.path.exists(tier.file_mapper.get_file_name(k))
    # Blocks stay on disk after load
    assert lookup_and_wait(tier, [key(1), key(2)]) == [
        LookupResult.HIT,
        LookupResult.HIT,
    ]


def test_invalid_path_raises_at_construction():
    """Construction must fail immediately when the config file cannot be written."""
    tensor = _page_aligned_zero_tensor(32, _BLOCK_ELEMENTS)
    mock_view = memoryview(tensor.numpy())

    with pytest.raises(OSError):
        FileSystemTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(mock_view),
            tier_type="fs",
            root_dir="/dev/null/invalid_path",
        )


@pytest.mark.parametrize("locality", ["local", ""])
def test_invalid_locality_raises_at_construction(tmp_path, locality):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)

    with pytest.raises(ValueError, match="Locality"):
        FileSystemTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
            tier_type="fs",
            root_dir=str(tmp_path),
            locality=locality,
        )


def test_factory_forwards_locality_to_fs_tier(tmp_path):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    tier = SecondaryTierFactory.create_secondary_tier(
        {
            "type": "fs",
            "root_dir": str(tmp_path),
            "n_read_threads": 1,
            "n_write_threads": 1,
            "locality": "LOCAL",
        },
        _parent_ctx(memoryview(tensor.numpy())),
        _MOCK_OFFLOADING_SPEC,
    )
    try:
        assert isinstance(tier, FileSystemTierManager)
        assert tier.locality is Locality.LOCAL
    finally:
        tier.shutdown()


@pytest.mark.parametrize(
    "access_mode, can_read, can_write",
    [
        (None, True, True),
        ("readwrite", True, True),
        ("read", True, False),
        ("write", False, True),
        # The configured value is parsed, so case and padding are accepted.
        (" READ ", True, False),
    ],
)
def test_access_mode_sets_can_read_and_can_write(
    tmp_path, access_mode, can_read, can_write
):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    kwargs = {} if access_mode is None else {"access_mode": access_mode}
    tier = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=1,
        n_write_threads=1,
        **kwargs,
    )
    try:
        assert tier.access_mode.can_read is can_read
        assert tier.access_mode.can_write is can_write
    finally:
        tier.shutdown()


@pytest.mark.parametrize("access_mode", ["both", "ro", ""])
def test_invalid_access_mode_raises_at_construction(tmp_path, access_mode):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)

    with pytest.raises(ValueError, match="Invalid access_mode"):
        FileSystemTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
            tier_type="fs",
            root_dir=str(tmp_path),
            access_mode=access_mode,
        )


def test_factory_forwards_access_mode_to_fs_tier(tmp_path):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    tier = SecondaryTierFactory.create_secondary_tier(
        {
            "type": "fs",
            "root_dir": str(tmp_path),
            "n_read_threads": 1,
            "n_write_threads": 1,
            "access_mode": "read",
        },
        _parent_ctx(memoryview(tensor.numpy())),
        _MOCK_OFFLOADING_SPEC,
    )
    try:
        assert isinstance(tier, FileSystemTierManager)
        assert tier.access_mode.can_read
        assert not tier.access_mode.can_write
    finally:
        tier.shutdown()


def test_read_access_mode_writes_nothing_and_serves_a_shared_cache(tmp_path):
    """`read` creates no files but reads blocks written by another instance."""
    root = str(tmp_path)
    writer_tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    expected = writer_tensor[0].clone()
    writer = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(writer_tensor.numpy())),
        tier_type="fs",
        root_dir=root,
        n_read_threads=1,
        n_write_threads=1,
    )
    try:
        writer.submit_store(make_job(1, [key(7)], [0]))
        assert all(r.success for r in drain(writer))
    finally:
        writer.shutdown()
    stored_path = writer.file_mapper.get_file_name(key(7))
    config_path = writer.file_mapper.get_config_file_path()

    # The reader gets a fresh directory, so anything present afterwards was
    # created by the read-only tier itself.
    read_root = str(tmp_path / "read_only")
    os.makedirs(read_root)
    reader_tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    reader = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(reader_tensor.numpy())),
        tier_type="fs",
        root_dir=read_root,
        n_read_threads=1,
        n_write_threads=1,
        access_mode="read",
    )
    try:
        assert not os.path.exists(reader.file_mapper.get_config_file_path())
        assert os.listdir(read_root) == []
    finally:
        reader.shutdown()

    # Sharing the writer's root_dir: the block written elsewhere is readable.
    reader_tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    reader = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(reader_tensor.numpy())),
        tier_type="fs",
        root_dir=root,
        n_read_threads=1,
        n_write_threads=1,
        access_mode="read",
    )
    try:
        assert reader.file_mapper.get_file_name(key(7)) == stored_path
        assert lookup_and_wait(reader, [key(7)]) == [LookupResult.HIT]
        reader.submit_load(make_job(2, [key(7)], [1], is_promotion=True))
        assert all(r.success for r in drain(reader))
        assert torch.allclose(reader_tensor[1], expected)
        # Reading does not create the config file the writer already made.
        assert os.path.exists(config_path)
    finally:
        reader.shutdown()


def test_failed_load_missing_file(fs_tier):
    """Test that loading a block whose file does not exist results in a failed job."""
    tier, _ = fs_tier
    job = make_job(1, [key(99)], [0], is_promotion=True)
    tier.submit_load(job)
    results = drain(tier)
    assert len(results) == 1
    assert not results[0].success


def test_multiple_jobs_tracked_independently(fs_tier):
    tier, _ = fs_tier
    job1 = make_job(1, [key(1)], [0])
    job2 = make_job(2, [key(2)], [1])
    tier.submit_store(job1)
    tier.submit_store(job2)
    results = drain(tier)
    job_ids = {r.job_id for r in results}
    assert job_ids == {1, 2}
    assert lookup_and_wait(tier, [key(1), key(2)]) == [
        LookupResult.HIT,
        LookupResult.HIT,
    ]


def test_multi_block_job_partial_failure(fs_tier):
    """A load job where one block file is missing yields a single failed JobResult."""
    tier, _ = fs_tier
    # Store two of three keys
    tier.submit_store(make_job(1, [key(10), key(11)], [0, 1]))
    assert all(r.success for r in drain(tier))

    # Load all three — key(99) was never stored
    tier.submit_load(
        make_job(2, [key(10), key(11), key(99)], [0, 1, 2], is_promotion=True)
    )
    results = drain(tier)

    assert len(results) == 1
    assert results[0].job_id == 2
    assert not results[0].success


def test_shutdown_discards_pending_tasks(fs_tier):
    """Shutdown clears both queues and stops all worker threads without draining."""
    tier, _ = fs_tier
    # Submit many tasks to ensure some remain pending
    for i in range(10):
        tier.submit_store(make_job(i, [key(i)], [i % 4]))

    # Shutdown immediately without draining
    tier.shutdown()

    # Verify queues are cleared and threads stopped
    assert len(tier._pool._load_q) == 0
    assert len(tier._pool._store_q) == 0
    assert all(not t.is_alive() for t in tier._pool._threads)


@pytest.mark.parametrize("batch_size", [0, 1, 2, 5])
@pytest.mark.parametrize("use_c_ext", [True, False])
def test_store_load_data_integrity(fs_tier, monkeypatch, use_c_ext, batch_size):
    """Data written by store must be exactly recovered by load, for batches
    of any size -- including the empty batch."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, tensor = fs_tier
    # Populate tensor with random data
    tensor[:] = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)

    keys = [key(i) for i in range(batch_size)]
    store_chunk_ids = list(range(batch_size))
    load_chunk_ids = list(range(_NUM_BLOCKS - batch_size, _NUM_BLOCKS))
    expected = tensor[:batch_size].clone()

    tier.submit_store(make_job(1, keys, store_chunk_ids))
    store_results = drain(tier)
    assert len(store_results) == 1
    assert store_results[0].success
    assert all(os.path.exists(tier.file_mapper.get_file_name(k)) for k in keys)

    # reset tensor to prove data is read from disk
    tensor[:] = 0.0

    # Load into a range disjoint by index from the store ids, to also
    # exercise loading a chunk into a different id than it was stored from.
    tier.submit_load(make_job(2, keys, load_chunk_ids, is_promotion=True))
    load_results = drain(tier)
    assert len(load_results) == 1
    assert load_results[0].success
    assert load_results[0].transfer_bytes == len(keys) * tier._block_size

    for i, cid in enumerate(load_chunk_ids):
        assert torch.allclose(tensor[cid], expected[i]), (
            f"Chunk {cid} data mismatch after store+load"
        )


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_store_reports_only_newly_written_blocks(fs_tier, monkeypatch, use_c_ext):
    """transfer_bytes counts the blocks a job wrote, not those already on disk."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, tensor = fs_tier
    tensor[:] = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    published = tier.file_mapper.get_file_name(key(2))

    tier.submit_store(make_job(1, [key(1), key(2)], [0, 1]))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    assert results[0].transfer_bytes == 2 * tier._block_size
    with open(published, "rb") as f:
        published_bytes = f.read()

    # Change block 2's source so a rewrite would show on disk.
    tensor[1] = 1.0
    tier.submit_store(make_job(2, [key(2), key(3)], [1, 2]))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    assert results[0].transfer_bytes == tier._block_size
    with open(published, "rb") as f:
        assert f.read() == published_bytes
    assert os.path.exists(tier.file_mapper.get_file_name(key(3)))

    # Re-storing a published prefix writes nothing.
    tier.submit_store(make_job(3, [key(1), key(2)], [0, 1]))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    assert results[0].transfer_bytes == 0
    assert tier._job_records == {}


def test_tmp_suffix_ignores_global_seed():
    """Engines reseed `random` to `--seed`, so temp names must not come from it."""
    import random

    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    state = random.getstate()
    out = []
    try:
        for _ in range(2):
            random.seed(0)
            t = threading.Thread(target=lambda: out.append(io_mod._get_tmp_suffix()))
            t.start()
            t.join()
    finally:
        random.setstate(state)
    assert out[0] != out[1]


def test_store_load_roundtrip_without_o_direct(tmp_path, monkeypatch):
    """Buffered fallback must round-trip data when O_DIRECT is unsupported.

    Simulates filesystems (e.g. overlayfs, some NFS) that reject O_DIRECT by
    forcing the capability probe to report it unavailable.
    """
    monkeypatch.setattr(
        "vllm.v1.kv_offload.tiering.fs.manager.probe_o_direct",
        lambda _dir: False,
    )
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    tier = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=4,
        n_write_threads=4,
    )
    try:
        assert tier._use_o_direct is False

        keys = [key(0), key(1)]
        expected = tensor[:2].clone()
        tier.submit_store(make_job(1, keys, [0, 1]))
        assert all(r.success for r in drain(tier))

        tensor[:2] = 0.0
        tier.submit_load(make_job(2, keys, [2, 3], is_promotion=True))
        assert all(r.success for r in drain(tier))

        for i, bid in enumerate([2, 3]):
            assert torch.allclose(tensor[bid], expected[i])
    finally:
        tier.shutdown()


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_store_short_write_names_likely_cause(tmp_path, monkeypatch, use_c_ext):
    """A store that runs out of space partway through a block raises an error
    that says it was a short write and may mean a full filesystem, instead of
    EIO, which reads as a device error.

    A soft RLIMIT_FSIZE below the block size makes write(2) return a short
    count, as a nearly full filesystem does. The hard limit is left alone, so
    the soft limit can be restored afterwards.
    """
    resource = pytest.importorskip("resource")
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    block = 192 * 1024
    dest = tmp_path / "block.bin"
    buf = memoryview(bytearray(block))
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    old_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024, hard))
    try:
        with pytest.raises(OSError) as exc_info:
            io_mod.batch_store_block([str(dest)], buf, [0], block, use_o_direct=False)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, old_handler)

    assert exc_info.value.errno is None
    assert str(exc_info.value) == (
        f"Encountered short-write error when writing {dest}. This could be a "
        "hardware error or the filesystem may be full (ENOSPC)"
    )
    # Neither the block nor its temp file is left behind.
    assert os.listdir(tmp_path) == []


def test_wait_idle_blocks_until_tasks_complete(monkeypatch):
    """wait_idle must not return while a task is still in flight."""
    pool = DualQueueThreadPool(n_read_threads=1, n_write_threads=1)
    worker_notify_all = MagicMock(wraps=pool._condition.notify_all)
    monkeypatch.setattr(pool._condition, "notify_all", worker_notify_all)
    gate = threading.Event()
    pool.enqueue_store(job_id=1, n_tasks=1, tasks=[lambda: gate.wait(timeout=5.0)])

    waiter = threading.Thread(target=pool.wait_idle)
    waiter.start()
    try:
        waiter.join(timeout=0.2)
        assert waiter.is_alive(), "wait_idle returned before task completed"
        gate.set()
        waiter.join(timeout=5.0)
        assert not waiter.is_alive(), "wait_idle did not unblock"
        worker_notify_all.assert_not_called()
    finally:
        gate.set()
        pool.shutdown(wait=True)
        waiter.join(timeout=5.0)


@pytest.mark.parametrize(
    ("task_times", "transfer_time", "finished_at"),
    [
        pytest.param([(3.0, 7.0)], 4.0, 7.0, id="single-task"),
        pytest.param(
            [(1.0, 10.0), (5.0, 15.0), (25.0, 30.0)], 29.0, 30.0, id="overlap-and-gap"
        ),
        pytest.param([(2.0, 4.0), (0.0, 10.0)], 10.0, 10.0, id="nested-intervals"),
        pytest.param(
            [(5.0, 10.0), (0.0, 5.0)], 10.0, 10.0, id="out-of-order-completions"
        ),
        pytest.param([(6.0, 7.0), (5.0, 6.0), (7.0, 8.0)], 3.0, 8.0, id="extending"),
    ],
)
def test_transfer_time_is_job_wall_time(
    task_times: list[tuple[float, float]], transfer_time: float, finished_at: float
) -> None:
    """Test that JobState used by the fs-tier measures the job transfer-time as the
    time between the earliest task start to the latest task end. finished_at must be
    the latest task end time.
    Wall span keeps overlapping tasks from being double-counted.
    """
    job = JobState(job_id=1, n_tasks=len(task_times))
    for start, end in task_times:
        job.task_done(True, start, end)

    result = job.as_finished_job()

    assert result.transfer_time == transfer_time
    assert result.finished_at == finished_at


def test_finished_at_is_each_jobs_last_task():
    """Each job is stamped when its own last task finishes, not its first
    task and not another job's."""
    pool = DualQueueThreadPool(n_read_threads=0, n_write_threads=2)
    gate = threading.Event()
    pool.enqueue_store(job_id=1, n_tasks=2, tasks=[lambda: None, gate.wait])
    pool.enqueue_store(job_id=2, n_tasks=1, tasks=[lambda: None])
    finished = {}
    try:
        deadline = time.monotonic() + 5.0
        while 2 not in finished and time.monotonic() < deadline:
            finished.update((f.job_id, f) for f in pool.get_finished())
            time.sleep(0.001)
        assert set(finished) == {2}
        gate_opened_at = time.monotonic()
        gate.set()
        pool.wait_idle()
        finished.update((f.job_id, f) for f in pool.get_finished())
    finally:
        gate.set()
        pool.shutdown(wait=True)
    assert finished[2].finished_at < gate_opened_at < finished[1].finished_at


def test_batch_lookup_c_extension(tmp_path):
    """Validates batch_lookup_C: empty, single, all-existing, all-missing,
    mixed ordering, and input type validation."""
    try:
        from vllm.fs_io_C import batch_lookup as batch_lookup_C
    except ImportError:
        pytest.skip("fs_io_C extension not built")

    # Setup
    all_exist = [str(tmp_path / f"e{i}.bin") for i in range(3)]
    for p in all_exist:
        open(p, "w").close()
    all_missing = [str(tmp_path / f"m{i}.bin") for i in range(3)]

    # Empty list
    assert batch_lookup_C([]) == []

    # Single existing / missing
    assert batch_lookup_C([all_exist[0]]) == [True]
    assert batch_lookup_C([all_missing[0]]) == [False]

    # All existing / all missing
    assert batch_lookup_C(all_exist) == [True, True, True]
    assert batch_lookup_C(all_missing) == [False, False, False]

    # Mixed — verifies index ordering is preserved
    paths = [val for pair in zip(all_exist, all_missing) for val in pair]
    assert batch_lookup_C(paths) == [True, False, True, False, True, False]

    # Input validation: non-list argument
    with pytest.raises(TypeError):
        batch_lookup_C(("/tmp/foo",))
    with pytest.raises(TypeError):
        batch_lookup_C(None)

    # Input validation: non-str elements in list
    with pytest.raises(TypeError):
        batch_lookup_C([None])
    with pytest.raises(TypeError):
        batch_lookup_C([b"/tmp/foo"])
    with pytest.raises(TypeError):
        batch_lookup_C([42])
    with pytest.raises(TypeError):
        batch_lookup_C([all_exist[0], None])  # valid first, invalid mid-list


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_batch_lookup_dispatch(fs_tier, monkeypatch, use_c_ext):
    import vllm.v1.kv_offload.fs.lookup as lookup_mod

    if use_c_ext and not lookup_mod._HAS_BATCH_LOOKUP_C:
        pytest.skip("fs_io_C extension not built")

    monkeypatch.setattr(lookup_mod, "_HAS_BATCH_LOOKUP_C", use_c_ext)

    tier, _ = fs_tier
    tier.submit_store(make_job(1, [key(1)], [0]))
    assert all(r.success for r in drain(tier))

    results = lookup_and_wait(tier, [key(1), key(2)])
    assert results == [LookupResult.HIT, LookupResult.MISS]


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_out_of_bounds_block_id_smoke(fs_tier, monkeypatch, use_c_ext):
    """Smoke test: a block id beyond the primary tensor's block count must
    fail the job, for both the C extension and the Python fallback."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, tensor = fs_tier
    out_of_bounds_bid = tensor.shape[0]  # one past the last valid block

    tier.submit_store(make_job(1, [key(1)], [out_of_bounds_bid]))
    store_results = drain(tier)
    assert len(store_results) == 1
    assert not store_results[0].success

    tier.submit_load(make_job(2, [key(1)], [out_of_bounds_bid], is_promotion=True))
    load_results = drain(tier)
    assert len(load_results) == 1
    assert not load_results[0].success


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_failed_load_corrects_verdict_and_removes_corrupt_file(
    fs_tier, monkeypatch, use_c_ext
):
    """Failed-load livelock regression, covering the whole contract.

    A successful promotion leaves the cached HIT and the on-disk block intact.
    A promotion that short-reads a truncated (corrupt) block fails, and in
    get_finished_jobs() the tier removes the corrupt file (stores are atomic,
    so a too-short file is genuine corruption) and marks the cached verdict
    False. The SAME request's next lookup is then a MISS served from cache with
    NO re-probe, so the scheduler cannot re-issue the doomed promotion.
    """
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, _ = fs_tier
    tier.submit_store(make_job(1, [key(1)], [0]))
    assert all(r.success for r in drain(tier))
    path = tier.file_mapper.get_file_name(key(1))

    ctx = ReqContext(req_id="livelock-req")
    assert lookup_and_wait(tier, [key(1)], ctx=ctx) == [LookupResult.HIT]

    # A successful promotion must NOT touch the verdict or the file.
    tier.submit_load(make_job(2, [key(1)], [0], is_promotion=True))
    results = drain(tier)
    assert len(results) == 1 and results[0].success
    assert tier.lookup([key(1)], ctx)[0] == LookupResult.HIT
    assert os.path.exists(path)

    # Truncate below block_size so the next promotion short-reads.
    with open(path, "wb") as f:
        f.write(b"x" * 10)
    tier.submit_load(make_job(3, [key(1)], [0], is_promotion=True))
    results = drain(tier)  # get_finished_jobs() marks the verdict False here
    assert len(results) == 1 and not results[0].success

    # Corrupt file removed; the SAME request now misses from cache, no re-probe.
    assert not os.path.exists(path)
    lm = tier._lookup_manager
    assert tier.lookup([key(1)], ctx)[0] == LookupResult.MISS
    assert lm._lookup_batch == []

    # A FRESH request re-probes the tier (no cached verdict) and misses too,
    # since the corrupt file is gone -- the real batch_lookup re-probe path.
    fresh = ReqContext(req_id="fresh-after-short-read")
    assert lookup_and_wait(tier, [key(1)], ctx=fresh) == [LookupResult.MISS]


def test_failed_load_after_abort_does_not_break_newer_probe(fs_tier):
    """A promotion for request A fails after A was aborted and request B
    re-probed the same key. The failure must not flip B's in-flight probe:
    B's next lookup drains its own result (MISS: the file is gone) instead of
    asserting on the scheduler thread."""
    tier, _ = fs_tier
    k = key(1)
    tier.submit_store(make_job(1, [k], [0]))
    assert all(r.success for r in drain(tier))
    ctx_a, ctx_b = ReqContext(req_id="A"), ReqContext(req_id="B")
    assert lookup_and_wait(tier, [k], ctx=ctx_a) == [LookupResult.HIT]

    os.remove(tier.file_mapper.get_file_name(k))
    tier.submit_load(make_job(2, [k], [1], is_promotion=True))
    tier.on_request_finished(ctx_a)

    assert tier.lookup([k], ctx_b)[0] == LookupResult.RETRY
    tier.on_schedule_end(
        ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
    )
    deadline = time.monotonic() + 1.0
    while tier._lookup_manager._pending_results.empty():
        assert time.monotonic() < deadline
        time.sleep(0.01)

    assert [r.success for r in drain(tier)] == [False]
    assert tier.lookup([k], ctx_b)[0] == LookupResult.MISS


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_batched_partial_load_failure_keeps_loaded_blocks(
    fs_tier, monkeypatch, use_c_ext
):
    """A batched promotion stops at the first bad block and reports how many
    loaded before it (#50321). Corrupt the LAST block: the earlier blocks load
    fine, so the job reports successful_keys for them and marks only the failed
    tail a miss. The earlier keys stay HIT — including for the same request —
    while the corrupt block stays a MISS (its file was removed)."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, _ = fs_tier
    keys = [key(1), key(2), key(3)]  # last one is the "bad" block
    tier.submit_store(make_job(1, keys, [0, 1, 2]))
    assert all(r.success for r in drain(tier))
    bad_path = tier.file_mapper.get_file_name(key(3))

    ctx = ReqContext(req_id="batch-req")
    assert lookup_and_wait(tier, keys, ctx=ctx) == [LookupResult.HIT] * 3

    # Corrupt only the last block, then load the whole batch as one job.
    with open(bad_path, "wb") as f:
        f.write(b"x" * 10)
    tier.submit_load(make_job(2, keys, [0, 1, 2], is_promotion=True))
    results = drain(tier)
    # (a) the job fails but reports the two blocks that loaded before the bad one.
    assert len(results) == 1 and not results[0].success
    assert tuple(results[0].successful_keys) == (key(1), key(2))

    # (b) Only the failed tail is a miss; the loaded blocks stay HIT on the same
    # request, and nothing was re-probed.
    lm = tier._lookup_manager
    assert list(tier.lookup(keys, ctx)) == [
        LookupResult.HIT,
        LookupResult.HIT,
        LookupResult.MISS,
    ]
    assert lm._lookup_batch == []

    # (c) A fresh request re-probes: the loaded blocks are still on disk (HIT),
    # only the corrupt block was removed (MISS).
    tier.on_request_finished(ctx)
    fresh = ReqContext(req_id="fresh-batch-req")
    assert lookup_and_wait(tier, keys, ctx=fresh) == [
        LookupResult.HIT,
        LookupResult.HIT,
        LookupResult.MISS,
    ]


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_batched_load_first_block_fails_marks_whole_batch(
    fs_tier, monkeypatch, use_c_ext
):
    """When the FIRST block fails, nothing loaded before it: the job reports no
    successful_keys (None) and the whole batch is marked a miss for the
    request."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, _ = fs_tier
    keys = [key(1), key(2), key(3)]  # first one is the "bad" block
    tier.submit_store(make_job(1, keys, [0, 1, 2]))
    assert all(r.success for r in drain(tier))

    ctx = ReqContext(req_id="batch-first-fail")
    assert lookup_and_wait(tier, keys, ctx=ctx) == [LookupResult.HIT] * 3

    with open(tier.file_mapper.get_file_name(key(1)), "wb") as f:
        f.write(b"x" * 10)
    tier.submit_load(make_job(2, keys, [0, 1, 2], is_promotion=True))
    results = drain(tier)
    assert len(results) == 1 and not results[0].success
    # Nothing loaded before the failure -> no partial success reported.
    assert results[0].successful_keys is None
    # The whole batch is a miss for this request.
    assert list(tier.lookup(keys, ctx)) == [LookupResult.MISS] * 3


@pytest.mark.parametrize("use_c_ext", [True, False])
def test_transient_load_failure_leaves_file(fs_tier, monkeypatch, use_c_ext):
    """A transient host error (here ELOOP on open) is NOT a short read: the job
    fails but the block file must survive untouched, on both the C and Python
    paths. Deleting on a transient error would turn a passing hiccup into
    permanent data loss."""
    import vllm.v1.kv_offload.tiering.fs.io as io_mod

    if use_c_ext and not io_mod._HAS_FSIO_C:
        pytest.skip("fs_io_C extension not built")
    monkeypatch.setattr(io_mod, "_HAS_FSIO_C", use_c_ext)

    tier, _ = fs_tier
    tier.submit_store(make_job(1, [key(1)], [0]))
    assert all(r.success for r in drain(tier))
    path = tier.file_mapper.get_file_name(key(1))
    with open(path, "rb") as f:
        original = f.read()

    # Make open() fail with ELOOP (fd < 0) without truncating the block. Not
    # chmod 000: CI runs as root, which bypasses permission bits, so open()
    # would succeed and the load would not fail at all.
    saved = path + ".saved"
    loop = path + ".loop"
    os.rename(path, saved)
    os.symlink(loop, path)
    os.symlink(path, loop)

    tier.submit_load(make_job(2, [key(1)], [0], is_promotion=True))
    results = drain(tier)
    assert len(results) == 1 and not results[0].success

    # The path is left alone: a non-short-read error must not unlink.
    assert os.path.lexists(path)

    os.unlink(path)
    os.unlink(loop)
    os.rename(saved, path)
    with open(path, "rb") as f:
        assert f.read() == original


# ---------------------------------------------------------------------------
# KV events
# ---------------------------------------------------------------------------


def test_successful_store_emits_stored_event(fs_tier_with_events):
    """A completed store job emits one stored event with the job's keys."""
    tier = fs_tier_with_events
    keys = [key(1), key(2)]
    ctx = ReqContext(req_id="fs-writer")
    positions = {keys[0]: 16, keys[1]: 32}
    tier.submit_store(make_job(1, keys, [0, 1], req_context=ctx, positions=positions))
    assert all(r.success for r in drain(tier))

    events = list(tier.take_events())
    assert len(events) == 1
    assert events[0].keys == keys
    assert events[0].medium == Medium.STORAGE
    assert events[0].locality is Locality.LOCAL
    assert not events[0].removed
    assert events[0].req_id == "fs-writer"
    assert events[0].positions == [16, 32]
    # take_events drains the buffer.
    assert list(tier.take_events()) == []

    tier.submit_store(make_job(2, [key(3)], [2]))
    assert all(r.success for r in drain(tier))
    [unpositioned] = list(tier.take_events())
    assert unpositioned.req_id == _CTX.req_id
    assert unpositioned.positions == [None]


@pytest.mark.parametrize("locality", [None, Locality.REMOTE])
def test_store_event_uses_configured_locality(tmp_path, locality):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    tier = FileSystemTierManager(
        offloading_spec=_make_offloading_spec(enable_kv_cache_events=True),
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        enable_kv_events=True,
        locality=locality,
    )
    try:
        tier.submit_store(make_job(1, [key(1)], [0]))
        assert all(r.success for r in drain(tier))

        events = list(tier.take_events())
        assert len(events) == 1
        assert events[0].locality is locality
    finally:
        tier.shutdown()


def test_load_job_emits_no_event(fs_tier_with_events):
    tier = fs_tier_with_events
    tier.submit_store(make_job(1, [key(1)], [0]))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    list(tier.take_events())

    tier.submit_load(make_job(2, [key(1)], [1], is_promotion=True))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    assert list(tier.take_events()) == []


def test_mixed_job_results_emit_event_only_for_successful_job(
    fs_tier_with_events, monkeypatch
):
    """With a failed and a successful store job in flight, exactly one event
    is emitted and its keys belong to the successful job."""
    import vllm.v1.kv_offload.tiering.fs.manager as mgr_mod

    tier = fs_tier_with_events
    failing_path = tier.file_mapper.get_file_name(key(1))
    original_batch_store_block = mgr_mod.batch_store_block

    def flaky_batch_store_block(paths, *args, **kwargs):
        if failing_path in paths:
            raise OSError("injected store failure")
        return original_batch_store_block(paths, *args, **kwargs)

    monkeypatch.setattr(mgr_mod, "batch_store_block", flaky_batch_store_block)

    tier.submit_store(make_job(1, [key(1)], [0]))
    tier.submit_store(make_job(2, [key(2)], [1]))
    results = drain(tier)
    assert len(results) == 2
    by_id = {r.job_id: r for r in results}
    assert not by_id[1].success
    assert by_id[2].success

    events = list(tier.take_events())
    assert len(events) == 1
    assert events[0].keys == [key(2)]


def test_partially_failed_store_emits_no_event(fs_tier_with_events, monkeypatch):
    """A store job with any failed block emits no event for the whole job."""
    import vllm.v1.kv_offload.tiering.fs.manager as mgr_mod

    tier = fs_tier_with_events
    failing_path = tier.file_mapper.get_file_name(key(2))
    original_batch_store_block = mgr_mod.batch_store_block

    def flaky_batch_store_block(paths, *args, **kwargs):
        if failing_path in paths:
            raise OSError("injected store failure")
        return original_batch_store_block(paths, *args, **kwargs)

    monkeypatch.setattr(mgr_mod, "batch_store_block", flaky_batch_store_block)

    tier.submit_store(make_job(1, [key(1), key(2)], [0, 1]))
    results = drain(tier)
    assert len(results) == 1
    assert not results[0].success
    assert list(tier.take_events()) == []
    assert tier._job_records == {}


def test_events_disabled_by_default(fs_tier):
    tier, _ = fs_tier
    tier.submit_store(make_job(1, [key(1)], [0]))
    results = drain(tier)
    assert len(results) == 1
    assert results[0].success
    assert tier.events is None
    assert tier._job_records == {}
    assert list(tier.take_events()) == []


def test_cascade_store_emits_fs_event_through_tiering_manager(tmp_path, manager_lock):
    """A GPU->CPU->fs cascade surfaces the tier-owned FS stored event via the
    TieringOffloadingManager's aggregated take_events()."""
    from vllm.v1.kv_offload.tiering.manager import (
        CPUPrimaryTierOffloadingManager,
        TieringOffloadingManager,
    )

    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    mock_region = MagicMock()
    mock_region.create_kv_memoryview.return_value = view
    primary = CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=mock_region)
    tier = FileSystemTierManager(
        offloading_spec=_make_offloading_spec(enable_kv_cache_events=True),
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
        tier_type="fs",
        root_dir=str(tmp_path),
        enable_kv_events=True,
    )
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=[tier], lock=manager_lock
    )
    try:
        keys = [key(1), key(2)]
        req_ctx = ReqContext(req_id="cascade")
        positions = [16, 32]
        manager.on_new_request(req_ctx)
        assert (
            manager.prepare_store(
                keys, positions, req_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            keys, positions, req_ctx, trigger=StoreTrigger.ON_COMPUTE
        )  # cascades to the fs tier

        events: list[OffloadingEvent] = []
        ctx = ScheduleEndContext(
            new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not events:
            manager.on_schedule_end(ctx)
            events.extend(manager.take_events())
            time.sleep(0.01)

        fs_events = [e for e in events if e.medium == Medium.STORAGE]
        assert len(fs_events) == 1
        assert fs_events[0].keys == keys
        assert not fs_events[0].removed
        assert fs_events[0].req_id == "cascade"
        assert fs_events[0].positions == [16, 32]
    finally:
        tier.shutdown()


def _canonical_gqa_spec(tp_size: int, layout: str = "LBNHC") -> TieringOffloadingSpec:
    # Larger than the platform alignment, so padding cannot hide duplicate heads.
    return make_gqa_offloading_spec(tp_size, canonical=True, layout=layout)


@pytest.mark.parametrize(
    "canonical,writer_tp,reader_tp", [(False, 2, 4), (True, 1, 2), (True, 2, 1)]
)
def test_fs_tier_cross_tp_round_trip(tmp_path, canonical, writer_tp, reader_tp):
    """Independent FS readers restore replicated MLA or canonical GQA bytes."""

    def spec(tp):
        if canonical:
            return _canonical_gqa_spec(tp)
        return _make_offloading_spec(
            tp_size=tp, world_size=tp, rank=tp - 1, replicated_layout=True
        )

    writer_spec, reader_spec = spec(writer_tp), spec(reader_tp)
    writer_size = writer_spec.kv_bytes_per_chunk if canonical else _BLOCK_ELEMENTS
    reader_size = reader_spec.kv_bytes_per_chunk if canonical else _BLOCK_ELEMENTS
    writer_tensor = _page_aligned_zero_tensor(4, writer_size, torch.uint8)
    # Independent K/V and block patterns, without consulting the calculated size.
    payload_size = 2 * 64 * 128 * 2 if canonical else _BLOCK_ELEMENTS
    expected = torch.arange(2 * payload_size, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 251) + 1).to(torch.uint8)
    writer_tensor[:2, :payload_size] = expected
    keys = [key(7), key(8)]
    writer = FileSystemTierManager(
        offloading_spec=writer_spec,
        parent_ctx=_parent_ctx(memoryview(writer_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=2,
        n_write_threads=2,
    )
    try:
        writer.submit_store(make_job(1, keys, [0, 1]))
        results = drain(writer)
        assert len(results) == 1 and results[0].success
        paths = [writer.file_mapper.get_file_name(k) for k in keys]
    finally:
        writer.shutdown()

    reader_tensor = _page_aligned_zero_tensor(4, reader_size, torch.uint8)
    reader = FileSystemTierManager(
        offloading_spec=reader_spec,
        parent_ctx=_parent_ctx(memoryview(reader_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=2,
        n_write_threads=2,
    )
    try:
        assert [reader.file_mapper.get_file_name(k) for k in keys] == paths
        assert lookup_and_wait(reader, keys) == [LookupResult.HIT] * 2
        reader.submit_load(make_job(2, keys, [3, 2], is_promotion=True))
        results = drain(reader)
        assert len(results) == 1 and results[0].success
        assert torch.equal(reader_tensor[[3, 2]], expected)
        assert [Path(p).read_bytes() for p in paths] == [
            row.numpy().tobytes() for row in expected
        ]
    finally:
        reader.shutdown()


@pytest.mark.parametrize(
    "layout,family",
    [("LBNHC", "nhd"), ("LBHNC", "hnd"), ("BLHNC", "blhnc"), ("BLNHC", "blnhc")],
)
def test_canonical_fs_upgrade_isolates_legacy_files(
    tmp_path, monkeypatch, layout, family
):
    """Rolling-upgrade peers cannot overwrite or delete the other format's files."""
    new_spec = _canonical_gqa_spec(2, layout)
    old_spec = _canonical_gqa_spec(2, layout)
    tensors = [
        _page_aligned_zero_tensor(4, spec.kv_bytes_per_chunk, torch.uint8)
        for spec in (old_spec, new_spec)
    ]
    tensors[0][0].fill_(17)
    tensors[1][0].fill_(93)
    tiers = []
    try:
        versions = (2, canonical_mapping.CANONICAL_FORMAT_VERSION)
        for version, spec, tensor in zip(versions, (old_spec, new_spec), tensors):
            with monkeypatch.context() as patch:
                patch.setattr(canonical_mapping, "CANONICAL_FORMAT_VERSION", version)
                tiers.append(
                    FileSystemTierManager(
                        offloading_spec=spec,
                        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
                        tier_type="fs",
                        root_dir=str(tmp_path),
                    )
                )
        old, new = tiers
        # Each reader misses the other version's key; both files remain intact.
        for i, tier in enumerate(tiers):
            tier.submit_store(make_job(i, [key(i)], [0]))
            results = drain(tier)
            assert len(results) == 1 and results[0].success
            assert lookup_and_wait(tiers[1 - i], [key(i)]) == [LookupResult.MISS]
        for i, tier in enumerate(tiers):
            # Write the same logical key into the other namespace, too.
            tier.submit_store(make_job(10 + i, [key(1 - i)], [0]))
            results = drain(tier)
            assert len(results) == 1 and results[0].success
            tier.submit_load(make_job(20 + i, [key(i)], [1], is_promotion=True))
            results = drain(tier)
            assert len(results) == 1 and results[0].success
            assert torch.equal(tensors[i][1], tensors[i][0])
        for i, tier in enumerate(tiers):
            for k in (key(0), key(1)):
                assert Path(tier.file_mapper.get_file_name(k)).read_bytes() == (
                    tensors[i][0].numpy().tobytes()
                )
        assert old.file_mapper.fields["canonical_format"] == f"v2-{family}"
        assert new.file_mapper.fields["canonical_format"] == f"v3-{family}"
        assert old.file_mapper.base_path != new.file_mapper.base_path
    finally:
        for tier in tiers:
            tier.shutdown()


def test_direct_head_sharded_fs_misses_across_tp_sizes(tmp_path):
    """Direct head-sharded blocks hit at the same TP size and miss at another,
    and never collide with canonical-layout namespaces."""
    tp1_spec = make_gqa_offloading_spec(1, canonical=False, total_kv_heads=4)
    tp2_spec = make_gqa_offloading_spec(2, canonical=False, total_kv_heads=4)
    canonical_spec = make_gqa_offloading_spec(1, canonical=True, total_kv_heads=4)
    # Same total chunk size across TP=1 and TP=2, so only namespace isolation
    # prevents cross-TP reads from silently returning wrong head offsets.
    chunk_bytes = tp1_spec.kv_bytes_per_chunk
    assert tp2_spec.kv_bytes_per_chunk == chunk_bytes

    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 251) + 1).to(torch.uint8)
    keys = [key(10), key(11)]

    writer_tensor = _page_aligned_zero_tensor(4, chunk_bytes, torch.uint8)
    writer_tensor[:2] = expected
    writer = FileSystemTierManager(
        offloading_spec=tp1_spec,
        parent_ctx=_parent_ctx(memoryview(writer_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    try:
        writer.submit_store(make_job(1, keys, [0, 1]))
        results = drain(writer)
        assert len(results) == 1 and results[0].success
        writer_base = writer.file_mapper.base_path
    finally:
        writer.shutdown()

    # Same-input control: a fresh direct TP=1 reader hits and restores bytes.
    control_tensor = _page_aligned_zero_tensor(4, chunk_bytes, torch.uint8)
    control = FileSystemTierManager(
        offloading_spec=tp1_spec,
        parent_ctx=_parent_ctx(memoryview(control_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    tp2_tensor = _page_aligned_zero_tensor(4, chunk_bytes, torch.uint8)
    tp2_reader = FileSystemTierManager(
        offloading_spec=tp2_spec,
        parent_ctx=_parent_ctx(memoryview(tp2_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    canon_tensor = _page_aligned_zero_tensor(4, chunk_bytes, torch.uint8)
    canon_reader = FileSystemTierManager(
        offloading_spec=canonical_spec,
        parent_ctx=_parent_ctx(memoryview(canon_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    try:
        assert control.file_mapper.base_path == writer_base
        assert lookup_and_wait(control, keys) == [LookupResult.HIT] * 2
        control.submit_load(make_job(2, keys, [2, 3], is_promotion=True))
        results = drain(control)
        assert len(results) == 1 and results[0].success
        assert torch.equal(control_tensor[[2, 3]], expected)

        assert tp2_reader.file_mapper.base_path != writer_base
        assert tp2_reader.file_mapper.get_run_config()["tp_size"] == 2
        assert lookup_and_wait(tp2_reader, keys) == [LookupResult.MISS] * 2

        assert canon_reader.file_mapper.base_path != writer_base
        assert lookup_and_wait(canon_reader, keys) == [LookupResult.MISS] * 2
    finally:
        control.shutdown()
        tp2_reader.shutdown()
        canon_reader.shutdown()


@pytest.mark.parametrize(
    ("writer_layout", "other_layout"),
    [("LBNHC", "LBHNC"), ("BLHNC", "LBHNC"), ("BLNHC", "LBNHC")],
)
def test_canonical_fs_isolates_incompatible_kv_layouts(
    tmp_path, writer_layout, other_layout
):
    """Canonical FS hits across TP for the same layout family and misses when
    the KV cache layout family differs (including packed vs layer-outermost)."""
    writer_spec = make_gqa_offloading_spec(
        1, canonical=True, layout=writer_layout, total_kv_heads=4
    )
    same_layout_spec = make_gqa_offloading_spec(
        2, canonical=True, layout=writer_layout, total_kv_heads=4
    )
    other_layout_spec = make_gqa_offloading_spec(
        2, canonical=True, layout=other_layout, total_kv_heads=4
    )
    chunk_bytes = writer_spec.kv_bytes_per_chunk
    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 239) + 3).to(torch.uint8)
    keys = [key(20), key(21)]

    writer_tensor = _page_aligned_zero_tensor(4, chunk_bytes, torch.uint8)
    writer_tensor[:2] = expected
    writer = FileSystemTierManager(
        offloading_spec=writer_spec,
        parent_ctx=_parent_ctx(memoryview(writer_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    try:
        writer.submit_store(make_job(1, keys, [0, 1]))
        results = drain(writer)
        assert len(results) == 1 and results[0].success
    finally:
        writer.shutdown()

    same_tensor = _page_aligned_zero_tensor(4, chunk_bytes, torch.uint8)
    same_reader = FileSystemTierManager(
        offloading_spec=same_layout_spec,
        parent_ctx=_parent_ctx(memoryview(same_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    other_tensor = _page_aligned_zero_tensor(4, chunk_bytes, torch.uint8)
    other_reader = FileSystemTierManager(
        offloading_spec=other_layout_spec,
        parent_ctx=_parent_ctx(memoryview(other_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    try:
        assert lookup_and_wait(same_reader, keys) == [LookupResult.HIT] * 2
        same_reader.submit_load(make_job(2, keys, [1, 0], is_promotion=True))
        results = drain(same_reader)
        assert len(results) == 1 and results[0].success
        assert torch.equal(same_tensor[[1, 0]], expected)

        assert other_reader.file_mapper.base_path != same_reader.file_mapper.base_path
        assert (
            other_reader.file_mapper.fields["canonical_format"]
            != same_reader.file_mapper.fields["canonical_format"]
        )
        assert lookup_and_wait(other_reader, keys) == [LookupResult.MISS] * 2
    finally:
        same_reader.shutdown()
        other_reader.shutdown()


def test_canonical_fs_eviction_and_cross_tp_restart_promotion(
    tmp_path, manager_lock, cross_tp_restart
):
    """Canonical blocks cascaded to FS survive CPU eviction (promoted back on
    the same engine) and a restart under a different TP size."""
    writer, reader, target_keys = cross_tp_restart
    chunk_bytes = writer.kv_bytes_per_chunk
    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 241) + 5).to(torch.uint8)

    run_eviction_and_cross_tp_restart_promotion(
        make_tier_fn=lambda spec, view, lock: FileSystemTierManager(
            offloading_spec=spec,
            parent_ctx=_parent_ctx(view, lock),
            tier_type="fs",
            root_dir=str(tmp_path),
            n_read_threads=2,
            n_write_threads=2,
        ),
        alloc_tensor_fn=lambda n, size: _page_aligned_zero_tensor(n, size, torch.uint8),
        writer_spec=writer,
        reader_spec=reader,
        manager_lock=manager_lock,
        target_keys=target_keys,
        evict_keys=[key(32), key(33)],
        expected=expected,
    )


@pytest.mark.parametrize(
    "already_stored, expected_blocks",
    [
        pytest.param(False, 2, id="write-new-blocks"),
        pytest.param(True, 0, id="skip-existing-blocks"),
    ],
)
def test_fs_finished_store_results(fs_tier, already_stored, expected_blocks):
    tier, _ = fs_tier
    keys = [key(1), key(2)]
    if already_stored:
        tier.submit_store(make_job(1, keys))
        (seed_result,) = drain(tier)
        assert seed_result.success
        assert all(os.path.isfile(tier.file_mapper.get_file_name(k)) for k in keys)

    tier.submit_store(make_job(2, keys))
    (result,) = drain(tier)
    assert result.job_id == 2
    assert result.success is True
    assert result.successful_keys is None
    assert result.transfer_bytes == expected_blocks * tier._block_size
    assert list(tier.get_finished_jobs()) == []


@pytest.mark.parametrize(
    "allocated_ids, success, successful_ids, expected_blocks",
    [
        pytest.param([1, 2], True, None, 2, id="read-all-blocks"),
        pytest.param([], True, None, 0, id="all-blocks-in-primary"),
        pytest.param(None, True, None, None, id="allocation-failed"),
        pytest.param([3], False, None, 0, id="failed-load"),
        pytest.param([1, 2, 3], False, (1, 2), 2, id="partial-read"),
    ],
)
def test_fs_finished_load_results(
    fs_tier, allocated_ids, success, successful_ids, expected_blocks
):
    tier, _ = fs_tier
    tier.submit_store(make_job(1, [key(1), key(2)]))
    (seed_result,) = drain(tier)
    assert seed_result.success

    allocation = None
    if allocated_ids is not None:
        allocation = (
            [key(i) for i in allocated_ids],
            np.arange(len(allocated_ids), dtype=np.int32),
        )
    job = TieringTransferJob(
        job_id=2,
        req_context=_CTX,
        kind=JobKind.PROMOTION,
        keys=[key(i) for i in (allocated_ids or [1, 2])],
        alloc_fn=lambda _keys, _positions, _ctx: allocation,
    )
    tier.submit_load(job)
    (result,) = drain(tier)
    assert result.job_id == 2
    assert result.success is success
    expected_keys = None if successful_ids is None else tuple(map(key, successful_ids))
    assert result.successful_keys == expected_keys
    expected_transfer_bytes = (
        expected_blocks * tier._block_size if expected_blocks is not None else None
    )
    assert result.transfer_bytes == expected_transfer_bytes
    assert list(tier.get_finished_jobs()) == []


def test_load_materialize_raises_surfaces_original_error(fs_tier):
    tier, _ = fs_tier
    go = threading.Event()

    def alloc_fn(_keys, _positions, _ctx):
        go.wait(5)
        raise RuntimeError("alloc fail")

    tier.submit_load(
        TieringTransferJob(
            job_id=7,
            req_context=_CTX,
            kind=JobKind.PROMOTION,
            keys=[key(1)],
            alloc_fn=alloc_fn,
        )
    )

    # Force the interleaving: let the worker fail and finish the job after
    # get_finished_jobs() has checked _job_errors, before it polls the pool.
    orig_get_finished = tier._pool.get_finished

    def get_finished_after_job_done():
        go.set()
        tier._pool.wait_idle()
        return orig_get_finished()

    tier._pool.get_finished = get_finished_after_job_done
    try:
        results = list(tier.get_finished_jobs())
    finally:
        tier._pool.get_finished = orig_get_finished

    assert [(r.job_id, r.success) for r in results] == [(7, False)]
    assert tier._job_records == {}
    # The original allocation error surfaces on the next poll.
    with pytest.raises(RuntimeError, match="alloc fail"):
        tier.get_finished_jobs()


def test_canonical_fs_cross_dcp_restart_promotion_and_chunk_isolation(
    tmp_path, manager_lock
):
    """Canonical blocks written at TP=4, DCP=2 (block_size=32) promote cleanly
    after restart at TP=2, DCP=1 (block_size=64), while a DCP=1 engine using
    block_size=32, blocks_per_chunk=2 stays isolated."""
    dcp2_spec = make_gqa_offloading_spec(
        4, dcp_size=2, canonical=True, total_kv_heads=2, block_size=32
    )
    dcp1_spec = make_gqa_offloading_spec(
        2, dcp_size=1, canonical=True, total_kv_heads=2, block_size=64
    )
    chunk2_spec = make_gqa_offloading_spec(
        2,
        dcp_size=1,
        blocks_per_chunk=2,
        canonical=True,
        total_kv_heads=2,
        block_size=32,
    )
    chunk_bytes = dcp2_spec.kv_bytes_per_chunk
    assert chunk2_spec.kv_bytes_per_chunk == chunk_bytes
    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 239) + 7).to(torch.uint8)
    target_keys = [key(40), key(41)]

    run_eviction_and_cross_tp_restart_promotion(
        make_tier_fn=lambda spec, view, lock: FileSystemTierManager(
            offloading_spec=spec,
            parent_ctx=_parent_ctx(view, lock),
            tier_type="fs",
            root_dir=str(tmp_path),
            n_read_threads=2,
            n_write_threads=2,
        ),
        alloc_tensor_fn=lambda n, size: _page_aligned_zero_tensor(n, size, torch.uint8),
        writer_spec=dcp2_spec,
        reader_spec=dcp1_spec,
        manager_lock=manager_lock,
        target_keys=target_keys,
        evict_keys=[key(42), key(43)],
        expected=expected,
    )

    chunk2_tensor = _page_aligned_zero_tensor(2, chunk_bytes, torch.uint8)
    chunk2_reader = FileSystemTierManager(
        offloading_spec=chunk2_spec,
        parent_ctx=_parent_ctx(memoryview(chunk2_tensor.numpy())),
        tier_type="fs",
        root_dir=str(tmp_path),
    )
    try:
        assert chunk2_reader.file_mapper.fields["blocks_per_file"] == 2
        assert lookup_and_wait(chunk2_reader, target_keys) == [LookupResult.MISS] * 2
    finally:
        chunk2_reader.shutdown()


class TestFSPromotion:
    """Test deferred promotion. FS tier defers allocation by default."""

    def test_submit_load_rejects_materialized_promotion_job(self, fs_tier):
        """A promotion job materialized on the scheduler thread is a bug: the
        FS tier defers allocation, so the second materialize() in load_task is
        a double call. The worker stashes the error and get_finished_jobs()
        re-raises it on the polling (scheduler) thread."""
        tier, _ = fs_tier
        tier.submit_store(make_job(1, [key(1)], [0]))
        drain(tier)

        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=2,
            req_context=_CTX,
            keys=[key(1)],
            alloc_fn=lambda k, _positions, ctx: (
                [key(1)],
                np.array([0], dtype=np.int32),
            ),
        )
        job.materialize()  # Simulates allocation on the scheduler thread
        tier.submit_load(job)

        with pytest.raises(AssertionError, match="materialized more than once"):
            drain(tier)

    def test_promotion_allocation_failure(self, fs_tier):
        """alloc_fn returning None → materialize() redeems to None and the job
        finishes with zero keys."""
        tier, _ = fs_tier
        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=42,
            req_context=_CTX,
            keys=[key(1), key(2)],
            alloc_fn=lambda keys, _positions, ctx: None,
        )
        tier.submit_load(job)
        results = drain(tier)

        # The claim was never acquired; the job finishes with zero keys.
        assert not job.is_materialized()

        assert len(results) == 1
        result = results[0]
        assert result.job_id == 42
        assert result.success
        assert result.successful_keys is None

    def test_promotion_primary_key_availability(self, fs_tier):
        """alloc_fn controls which subset of requested keys are loaded from FS.

        Three sub-cases exercised in sequence,
          - None cached:  alloc returns all 4 keys → all 4 loaded
          - Half cached:  alloc returns 2 keys     → only those 2 loaded
          - All cached:   alloc returns 0 keys     → no FS reads, job still succeeds.
        """
        tier, _ = fs_tier
        all_keys = [key(1), key(2), key(3), key(4)]

        # Store all four files on disk so every sub-case can request any key.
        tier.submit_store(make_job(1, all_keys, [0, 1, 2, 3]))
        drain(tier)

        # None cached
        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=10,
            req_context=_CTX,
            keys=all_keys,
            alloc_fn=lambda req_keys, _positions, ctx: (
                list(req_keys),
                np.array([0, 1, 2, 3], dtype=np.int32),
            ),
        )
        tier.submit_load(job)
        result = drain(tier)[0]
        assert result.success is True
        assert set(job.keys) == set(all_keys)
        assert list(job.chunk_ids) == [0, 1, 2, 3]

        # Half cached
        uncached = all_keys[2:]
        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=11,
            req_context=_CTX,
            keys=all_keys,
            alloc_fn=lambda req_keys, _positions, ctx: (
                list(uncached),
                np.array([0, 1], dtype=np.int32),
            ),
        )
        tier.submit_load(job)
        result = drain(tier)[0]
        assert result.success is True
        assert set(job.keys) == set(uncached)
        assert list(job.chunk_ids) == [0, 1]

        # All cached
        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=12,
            req_context=_CTX,
            keys=all_keys,
            alloc_fn=lambda req_keys, _positions, ctx: (
                [],
                np.array([], dtype=np.int32),
            ),
        )
        tier.submit_load(job)
        result = drain(tier)[0]
        assert result.success is True
        assert len(list(job.keys)) == 0
        assert len(list(job.chunk_ids)) == 0

    def test_promotion_fs_file_availability(self, fs_tier):
        """FS file availability determines promotion success and partial-success
        reporting.

        Three sub-cases, each using its own keys and non-overlapping chunk slots:
          - All files present:  full success, successful_keys is None.
          - Half files present: partial failure, successful_keys holds the loaded half.
          - No files present:   immediate failure, successful_keys is None.
        """
        tier, _ = fs_tier

        # All files present → full success
        all_keys = [key(1), key(2), key(3), key(4)]
        tier.submit_store(make_job(1, all_keys, [0, 1, 2, 3]))
        drain(tier)

        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=20,
            req_context=_CTX,
            keys=all_keys,
            alloc_fn=lambda req_keys, _positions, ctx: (
                list(req_keys),
                np.array([0, 1, 2, 3], dtype=np.int32),
            ),
        )
        tier.submit_load(job)
        result = drain(tier)[0]
        assert result.success is True
        assert result.successful_keys is None  # all loaded; no partial set reported
        assert set(job.keys) == set(all_keys)
        assert list(job.chunk_ids) == [0, 1, 2, 3]

        # Half files deleted; partial failure
        # Delete files for key(3) and key(4); key(1) and key(2) remain on disk.
        for k in all_keys[2:]:
            path = tier.file_mapper.get_file_name(k)
            if os.path.exists(path):
                os.remove(path)

        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=21,
            req_context=_CTX,
            keys=all_keys,
            alloc_fn=lambda req_keys, _positions, ctx: (
                list(req_keys),
                np.array([0, 1, 2, 3], dtype=np.int32),
            ),
        )
        tier.submit_load(job)
        result = drain(tier)[0]
        assert result.success is False
        assert result.successful_keys is not None
        assert set(result.successful_keys) == {key(1), key(2)}
        # The claim reflects the full originally-requested set, not just what
        # loaded
        assert set(job.keys) == set(all_keys)
        assert list(job.chunk_ids) == [0, 1, 2, 3]

        # All files deleted → nothing loaded
        for k in all_keys[:2]:
            path = tier.file_mapper.get_file_name(k)
            if os.path.exists(path):
                os.remove(path)

        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=22,
            req_context=_CTX,
            keys=all_keys,
            alloc_fn=lambda req_keys, _positions, ctx: (
                list(req_keys),
                np.array([0, 1, 2, 3], dtype=np.int32),
            ),
        )
        tier.submit_load(job)
        result = drain(tier)[0]
        assert result.success is False
        assert result.successful_keys is None  # nothing loaded before the first failure
        # The claim still reflects the full originally-requested set
        assert set(job.keys) == set(all_keys)
        assert list(job.chunk_ids) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# KV-hint-driven store admission tests
# ---------------------------------------------------------------------------


def _make_envelope(
    *actions: tuple[str, str, str],
    protocol_version: str = "0.1",
):
    return KvHintsEnvelope(
        protocol_version=protocol_version,
        message_id="msg-1",
        actions=[
            KvHintAction(
                action_id=aid,
                action_type=atype,
                action_version=aver,
                payload={},
            )
            for aid, atype, aver in actions
        ],
    )


class TestFSStoreAdmissionHints:
    """Tests for `fs.store` / `fs.skip_store` KV hints and `store_admission`."""

    def test_parse_fs_actions_cases(self):
        # Empty and non-fs actions default
        assert (
            parse_tier_store_actions(_make_envelope(), "fs")
            == TierStoreDecision.DEFAULT
        )
        assert (
            parse_tier_store_actions(
                _make_envelope(("a1", "obj.skip_store", "1.0")), "fs"
            )
            == TierStoreDecision.DEFAULT
        )
        assert (
            parse_tier_store_actions(_make_envelope(("a1", "cpu.retain", "1.0")), "fs")
            == TierStoreDecision.DEFAULT
        )

        # Valid fs.store / fs.skip_store
        assert (
            parse_tier_store_actions(_make_envelope(("a1", "fs.store", "1.0")), "fs")
            == TierStoreDecision.STORE
        )
        assert (
            parse_tier_store_actions(
                _make_envelope(("a1", "fs.skip_store", "1.2")), "fs"
            )
            == TierStoreDecision.SKIP
        )

        # Precedence: skip_store wins regardless of ordering
        assert (
            parse_tier_store_actions(
                _make_envelope(
                    ("a1", "fs.store", "1.0"), ("a2", "fs.skip_store", "1.0")
                ),
                "fs",
            )
            == TierStoreDecision.SKIP
        )
        assert (
            parse_tier_store_actions(
                _make_envelope(
                    ("a1", "fs.skip_store", "1.0"), ("a2", "fs.store", "1.0")
                ),
                "fs",
            )
            == TierStoreDecision.SKIP
        )

        # Fail-open on bad protocol, bad major version, unknown fs verb, duplicate id
        assert (
            parse_tier_store_actions(
                _make_envelope(("a1", "fs.skip_store", "1.0"), protocol_version="9.9"),
                "fs",
            )
            == TierStoreDecision.DEFAULT
        )
        assert (
            parse_tier_store_actions(
                _make_envelope(("a1", "fs.skip_store", "2.0")), "fs"
            )
            == TierStoreDecision.DEFAULT
        )
        assert (
            parse_tier_store_actions(_make_envelope(("a1", "fs.unknown", "1.0")), "fs")
            == TierStoreDecision.DEFAULT
        )
        # Duplicate action_id ignores the second action
        assert (
            parse_tier_store_actions(
                _make_envelope(
                    ("dup", "fs.store", "1.0"), ("dup", "fs.skip_store", "1.0")
                ),
                "fs",
            )
            == TierStoreDecision.STORE
        )

    @pytest.mark.parametrize("bad_value", ["none", "opt_in", "", 123])
    def test_invalid_store_admission_raises(self, tmp_path, bad_value):
        tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
        with pytest.raises(ValueError, match="store_admission"):
            FileSystemTierManager(
                offloading_spec=_MOCK_OFFLOADING_SPEC,
                parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
                tier_type="fs",
                root_dir=str(tmp_path),
                store_admission=bad_value,
            )

    def test_factory_forwards_store_admission(self, tmp_path):
        tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
        tier = SecondaryTierFactory.create_secondary_tier(
            {
                "type": "fs",
                "root_dir": str(tmp_path),
                "n_read_threads": 1,
                "n_write_threads": 1,
                "store_admission": "hint_only",
            },
            _parent_ctx(memoryview(tensor.numpy())),
            _MOCK_OFFLOADING_SPEC,
        )
        try:
            assert isinstance(tier, FileSystemTierManager)
            assert tier.on_new_request(ReqContext(req_id="r0")).receives_stores is False
            ctx_store = ReqContext(
                req_id="r1", kv_hints=_make_envelope(("a1", "fs.store", "1.0"))
            )
            assert tier.on_new_request(ctx_store).receives_stores is True
        finally:
            tier.shutdown()

    def test_read_access_mode_overrides_fs_store_hint(self, tmp_path):
        tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
        tier = FileSystemTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
            tier_type="fs",
            root_dir=str(tmp_path),
            n_read_threads=1,
            n_write_threads=1,
            access_mode="read",
            store_admission="hint_only",
        )
        try:
            ctx = ReqContext(
                req_id="r1", kv_hints=_make_envelope(("a1", "fs.store", "1.0"))
            )
            assert tier.on_new_request(ctx).receives_stores is False
        finally:
            tier.shutdown()

    @pytest.mark.parametrize("store_admission", ["all", "hint_only"])
    def test_tiering_manager_hint_driven_cascade_and_cpu_orthogonality(
        self, tmp_path, store_admission
    ):
        """Verify end-to-end TieringOffloadingManager cascade opt-out/opt-in
        and orthogonality with `cpu.retain`."""
        lock = threading.Lock()
        chunk_bytes = _BLOCK_ELEMENTS * torch.tensor([], dtype=_DTYPE).element_size()
        region = SharedOffloadRegion(
            engine_id="fs-hints-test",
            num_chunks=8,
            rank=None,
            kv_bytes_per_chunk=chunk_bytes,
            cpu_page_size=mmap.PAGESIZE,
            populate=False,
            unlink_owner=True,
            mmap_path=str(tmp_path / "primary.mmap"),
        )
        primary = CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=region)
        fs_tier = FileSystemTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=ParentContext(lock, region.create_kv_memoryview()),
            tier_type="fs",
            root_dir=str(tmp_path / "fs"),
            n_read_threads=1,
            n_write_threads=1,
            store_admission=store_admission,
        )
        mgr = TieringOffloadingManager(
            lock=lock, primary_tier=primary, secondary_tiers=[fs_tier]
        )

        def store_and_drain(req_ctx: ReqContext, keys: list[OffloadKey]) -> None:
            positions = list(range(len(keys)))
            mgr.on_new_request(req_ctx)
            res = mgr.prepare_store(
                keys, positions, req_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            assert res is not None
            mgr.complete_store(
                keys,
                positions,
                req_ctx,
                trigger=StoreTrigger.ON_COMPUTE,
                success=True,
            )
            mgr.on_request_finished(req_ctx)
            mgr.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(req_ctx.req_id,),
                    preempted_req_ids=(),
                    live_plan_req_ids=(),
                )
            )
            fs_tier.drain_jobs()
            mgr.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                )
            )

        try:
            k_default = make_offload_key(b"k_default", 0)
            k_skip_retain = make_offload_key(b"k_skip_retain", 0)
            k_store = make_offload_key(b"k_store", 0)

            # 1. Untagged request
            store_and_drain(ReqContext(req_id="req_default"), [k_default])
            # 2. Combined cpu.retain + fs.skip_store (must keep in CPU, skip FS)
            combo_hints = KvHintsEnvelope(
                protocol_version="0.1",
                message_id="msg-combo",
                actions=[
                    KvHintAction(
                        action_id="r1",
                        action_type="cpu.retain",
                        action_version="1.0",
                        payload={"lease_id": "sess-1", "ttl_s": 60.0},
                    ),
                    KvHintAction(
                        action_id="f1",
                        action_type="fs.skip_store",
                        action_version="1.0",
                        payload={},
                    ),
                ],
            )
            store_and_drain(
                ReqContext(req_id="req_skip", kv_hints=combo_hints),
                [k_skip_retain],
            )
            # 3. Explicit fs.store request
            store_and_drain(
                ReqContext(
                    req_id="req_store",
                    kv_hints=_make_envelope(("f2", "fs.store", "1.0")),
                ),
                [k_store],
            )

            # All three must be cached in CPU DRAM via public lookup API
            probe = ReqContext(req_id="probe")
            assert primary.lookup([k_default, k_skip_retain, k_store], probe) == [
                LookupResult.HIT,
                LookupResult.HIT,
                LookupResult.HIT,
            ]

            # Verify cpu.retain took effect via public eviction behavior:
            # fill remaining 5 slots + 2 more -> k_default & k_store evict
            # before the retained k_skip_retain.
            filler_keys = [make_offload_key(f"fill_{i}".encode(), 0) for i in range(7)]
            store_and_drain(
                ReqContext(
                    req_id="req_fill",
                    kv_hints=_make_envelope(("f3", "fs.skip_store", "1.0")),
                ),
                filler_keys,
            )
            assert primary.lookup([k_skip_retain, k_default], probe) == [
                LookupResult.HIT,
                LookupResult.MISS,
            ]

            # Disk persistence depends strictly on (store_admission, hint)
            f_default = fs_tier.file_mapper.get_file_name(k_default)
            f_skip = fs_tier.file_mapper.get_file_name(k_skip_retain)
            f_store = fs_tier.file_mapper.get_file_name(k_store)

            assert not os.path.exists(f_skip), "fs.skip_store must never write to disk"
            assert os.path.exists(f_store), "fs.store must write to disk"
            if store_admission == "all":
                assert os.path.exists(f_default), "untagged must write in 'all' mode"
            else:
                assert not os.path.exists(f_default), (
                    "untagged must skip disk in 'hint_only' mode"
                )
        finally:
            mgr.shutdown()
