# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import mmap
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np
import pytest
import torch

import vllm.v1.attention.backends.mla.index_group as index_group_module
import vllm.v1.hisparse.runtime as hisparse_runtime_module
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CacheConfig, CUDAGraphMode
from vllm.config.mamba import MambaBackendEnum, MambaConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import (
    worker as hisparse_worker_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
    _flatten_row_mirrors,
    _select_written_row_mirrors,
    _SlotMappingStaging,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadata,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.platforms import current_platform
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import MemorySnapshot
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.hisparse.backend import CUDAHiSparseBackend, HiSparseBackend
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.hisparse.types import SparseKVPageTransfer, SparseKVRowMirror
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.worker.replayssm_utils import (
    get_replayssm_block_copy_tensors,
    initialize_replayssm_ring_trackers,
)
from vllm.v1.worker.utils import (
    allocate_kv_cache,
    bind_kv_cache,
    bind_kv_cache_to_layers,
    clear_layer_kv_caches,
    copy_kv_cache_blocks_inplace,
    request_memory,
)


@pytest.mark.parametrize("packed_bytes", [False, True])
def test_hisparse_resident_gather_preserves_stride_and_payload(packed_bytes):
    # Include a gap between physical pages and select reordered/repeated rows.
    backing = torch.arange(24, dtype=torch.float32)
    source = backing.as_strided((2, 2, 4), (12, 4, 1))
    expected = torch.stack([backing[16:20], backing[0:4], backing[12:16], backing[0:4]])
    if packed_bytes:
        source = source.view(torch.uint8)
    destination = torch.empty((4, 4), dtype=torch.float32)

    HiSparseBackend().gather_resident_rows(
        source, destination, torch.tensor([3, 0, 2, -1])
    )

    torch.testing.assert_close(destination, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "tokens,decode_tokens,requests,query_len,max_rows,expected",
    [
        (4, 4, 4, 1, 8, True),
        (8, 8, 2, 4, 8, True),
        (4, 4, 1, 4, 8, True),
        (8, 4, 2, 4, 8, False),
        (9, 9, 3, 3, 8, False),
        (0, 0, 0, 1, 8, False),
        (4, 4, 0, 4, 8, False),
        (4, 4, 1, 0, 8, False),
    ],
)
def test_hisparse_group_prefetch_requires_bounded_decode_only(
    tokens, decode_tokens, requests, query_len, max_rows, expected
):
    metadata = SparseMLACommonMetadata(
        num_reqs=requests,
        max_query_len=query_len,
        max_seq_len=128,
        num_actual_tokens=tokens,
        query_start_loc=torch.zeros(requests + 1, dtype=torch.int32),
        slot_mapping=torch.arange(tokens, dtype=torch.int64),
        block_table=torch.zeros((requests, 2), dtype=torch.int32),
        req_id_per_token=torch.zeros(tokens, dtype=torch.int32),
        num_decodes=requests,
        num_decode_tokens=decode_tokens,
        num_prefills=0,
    )

    assert (
        hisparse_runtime_module.is_hisparse_group_prefetch_batch(metadata, max_rows)
        is expected
    )
    assert not hisparse_runtime_module.is_hisparse_group_prefetch_batch(None, max_rows)


def _make_hisparse_worker() -> HiSparseConnectorWorker:
    worker = object.__new__(HiSparseConnectorWorker)
    worker.backend = CUDAHiSparseBackend()
    worker._in_step = True
    worker._slot_mapping_staging = None
    worker._row_mirror_num_rows = 0
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    worker._draft_layers = ()
    worker._draft_mirror_pending = False
    worker._pending_dma_descriptors = deque()
    worker._dma_free_descriptors = []
    worker.host_write_events = (MagicMock(), MagicMock())
    worker.host_write_event = worker.host_write_events[1]
    worker._next_host_write_event = 0
    worker.dma_stream = None
    worker.shared_host_region = None
    worker._completed_host_copy_dst_ids = []
    worker._metrics_calls = 0
    worker._metrics_event = MagicMock()
    worker._metrics_pending = False
    worker.leader_runtimes = []
    worker._invalidate_written_slots = MagicMock()
    return worker


def _as_cache_handles(*handles: SimpleNamespace) -> list[HiSparseCacheHandle]:
    """Hand the worker SimpleNamespace stand-ins for its cache handles.

    Each stand-in carries only the HiSparseCacheHandle fields its test's code
    path reads, so reading any other field still raises AttributeError.
    """
    return [*handles]  # type: ignore[list-item]  # SimpleNamespace stand-ins


def test_hisparse_worker_get_kv_connector_stats_reads_completed_snapshot(monkeypatch):
    worker = _make_hisparse_worker()
    worker._metrics_calls = hisparse_worker_module._METRICS_INTERVAL - 1
    worker._metrics_pending = False
    worker._metrics_event = MagicMock()
    worker._metrics_event.query.return_value = True
    compute_stream = MagicMock()
    group = SimpleNamespace(
        swap_stats=torch.tensor([12, 4], dtype=torch.uint64),
        swap_stats_host=torch.empty(2, dtype=torch.uint64),
        stats_row_bytes=16,
        copy_stream=MagicMock(),
    )
    worker.leader_runtimes = [SimpleNamespace(index_group=group)]  # type: ignore[list-item]  # runtime stand-in
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute_stream)

    assert worker.get_kv_connector_stats() is None
    compute_stream.wait_stream.assert_called_once_with(group.copy_stream)
    group.copy_stream.wait_stream.assert_called_once_with(compute_stream)
    worker._metrics_event.record.assert_called_once_with()
    assert group.swap_stats.tolist() == [0, 0]

    stats = worker.get_kv_connector_stats()
    assert stats is not None
    assert stats.data == {
        "cache_hits": [12],
        "cache_misses": [4],
        "host_to_device_bytes": [64],
        "host_cache_usage_perc": [],
        "pending_page_transfers": [],
        "host_block_lifetime_seconds": [],
        "host_block_idle_before_evict_seconds": [],
        "host_block_reuse_gap_seconds": [],
    }


def test_hisparse_row_mirrors_follow_runner_request_order():
    first = SparseKVRowMirror((1,), 10, 1)
    second = SparseKVRowMirror((2,), 20, 1)
    row_mirrors = {"first": (first,), "second": (second,)}

    assert _flatten_row_mirrors(row_mirrors, ["second", "first"]) == (
        second,
        first,
    )


def test_hisparse_gpu_slots_select_written_rows_from_async_envelope():
    """Rejected speculative rows must never become durable host KV."""
    candidates = (
        SparseKVRowMirror((100, 500), 1000, 4),
        SparseKVRowMirror((20, 300), 2000, 4),
    )
    source_slots = np.array([102, 103, -1, 21, 22, 23], dtype=np.int64)

    assert _select_written_row_mirrors(candidates, source_slots, 0) == (
        SparseKVRowMirror((102, 502), 1002, 2),
        SparseKVRowMirror((21, 301), 2001, 3),
    )


def test_hisparse_written_rows_preserve_scheduler_page_boundaries():
    candidates = (
        SparseKVRowMirror((0,), 100, 4),
        SparseKVRowMirror((4,), 104, 4),
    )

    assert _select_written_row_mirrors(
        candidates, np.array([2, 3, 4, 5], dtype=np.int64), 0
    ) == (
        SparseKVRowMirror((2,), 102, 2),
        SparseKVRowMirror((4,), 104, 2),
    )


def test_hisparse_written_rows_without_host_destinations_are_skipped():
    assert (
        _select_written_row_mirrors((), np.array([100, 101], dtype=np.int64), 0) == ()
    )


def test_hisparse_appends_reference_slots_within_a_mirror_phase(monkeypatch):
    """Separate context and query writes must share one mirror phase."""
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    state = _SlotMappingStaging(
        MagicMock(), MagicMock(), torch.empty(4, dtype=torch.int64)
    )
    worker._slot_mapping_staging = state
    handle = SimpleNamespace(runtime=SimpleNamespace(resident_source_index=1))
    worker.cache_handles = _as_cache_handles(handle)
    worker._row_mirror_num_rows = 1
    worker._submitted_mirror_layers = set()
    main_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: main_stream)

    handle.slot_mapping = torch.tensor([7, 8], dtype=torch.int64)
    worker._stage_row_mirror_mapping(2)
    handle.slot_mapping = torch.tensor([9, 10], dtype=torch.int64)
    worker._stage_row_mirror_mapping(2)

    torch.testing.assert_close(state.slots, torch.tensor([7, 8, 9, 10]))
    assert state.stream.wait_stream.call_args_list == [call(main_stream)] * 2
    assert state.event.record.call_args_list == [call(state.stream)] * 2
    assert state.num_tokens == 4
    assert state.source_index == 1


@pytest.mark.parametrize(
    ("mode", "expected_calls"),
    [(CUDAGraphMode.PIECEWISE, 1), (CUDAGraphMode.FULL, 0)],
)
def test_hisparse_submits_layer_mirror_at_replayed_attention_boundary(
    monkeypatch, mode, expected_calls
):
    """Piecewise replay must pipeline DMA; FULL replay uses the batch fallback."""
    handle = object.__new__(hisparse_runtime_module.HiSparseCacheHandle)
    handle.dummy_batch = False
    handle.decode_batch = False
    handle.submit_layer_mirror = MagicMock()
    monkeypatch.setattr(
        hisparse_runtime_module,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
    )

    handle.finish_kv_update()

    assert handle.submit_layer_mirror.call_count == expected_calls


def _hisparse_parallel_config(**overrides):
    values = {
        "tensor_parallel_size": 2,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "world_size": 2,
        "distributed_executor_backend": "mp",
        "local_world_size": 2,
        "data_parallel_index": 3,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_hisparse_shares_host_pool_only_for_tp(monkeypatch):
    monkeypatch.setattr(
        hisparse_runtime_module, "get_hisparse_backend", CUDAHiSparseBackend
    )
    config = SimpleNamespace(parallel_config=_hisparse_parallel_config())

    assert hisparse_runtime_module.use_shared_hisparse_host_pool(config)
    config.parallel_config = _hisparse_parallel_config(
        tensor_parallel_size=8, world_size=8, local_world_size=4
    )
    assert hisparse_runtime_module.use_shared_hisparse_host_pool(config)

    unsupported = (
        {"tensor_parallel_size": 1, "world_size": 1},
        {"pipeline_parallel_size": 2, "world_size": 4},
        {"prefill_context_parallel_size": 2, "world_size": 4},
        {"decode_context_parallel_size": 2},
        {"world_size": 4},
        {"distributed_executor_backend": "ray"},
    )
    for overrides in unsupported:
        config.parallel_config = _hisparse_parallel_config(**overrides)
        assert not hisparse_runtime_module.use_shared_hisparse_host_pool(config)


def test_hisparse_host_leader_is_each_nodes_lowest_tp_rank(monkeypatch):
    config = SimpleNamespace(
        parallel_config=_hisparse_parallel_config(
            tensor_parallel_size=4, world_size=4, local_world_size=2
        )
    )
    leaders = []
    for tp_rank in range(4):
        monkeypatch.setattr(
            hisparse_runtime_module,
            "get_tensor_model_parallel_rank",
            lambda r=tp_rank: r,
        )
        leaders.append(hisparse_runtime_module.get_hisparse_host_leader_rank(config))

    assert leaders == [0, 0, 2, 2]


def test_hisparse_host_events_come_from_node_leader(monkeypatch):
    gathered = [("a0", "b0"), None, ("a2", "b2"), None]
    gathered_inputs = []

    def all_gather_object(out, obj, group):
        gathered_inputs.append(obj)
        out[:] = gathered

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(
        hisparse_worker_module,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=4, cpu_group=object()),
    )
    backend = MagicMock()
    backend.import_event.side_effect = lambda device, handle: handle
    monkeypatch.setattr(hisparse_worker_module, "get_hisparse_backend", lambda: backend)

    events = hisparse_worker_module._create_hisparse_host_events(
        object(), False, 2, torch.device("cpu")
    )

    assert events == ("a2", "b2")
    assert gathered_inputs == [None]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "tp_rank, local_world_size, leader_rank, populate_shard",
    [(1, 2, 0, (1, 2)), (5, 4, 4, (1, 4))],
)
def test_hisparse_shared_host_pool_uses_one_replicated_mmap(
    monkeypatch, tp_rank, local_world_size, leader_rank, populate_shard
):
    page = mmap.PAGESIZE
    tp_group = MagicMock(rank_in_group=tp_rank, world_size=8)
    monkeypatch.setattr(hisparse_runtime_module, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        hisparse_runtime_module, "get_tensor_model_parallel_rank", lambda: tp_rank
    )

    class FakeSharedOffloadRegion:
        BLOCK_SIZE_ALIGNMENT = page

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.total_size_bytes = kwargs["num_chunks"] * kwargs["kv_bytes_per_chunk"]
            self.base_tensor = torch.empty(self.total_size_bytes, dtype=torch.int8)
            self.is_pinned = False
            self.pinned_addresses = []
            kwargs["barrier"]()

        def cleanup(self):
            pass

    monkeypatch.setattr(
        hisparse_runtime_module, "SharedOffloadRegion", FakeSharedOffloadRegion
    )
    registration_ranges = MagicMock(return_value=((0, page), (page, 4 * page)))
    monkeypatch.setattr(
        hisparse_runtime_module,
        "host_registration_ranges",
        registration_ranges,
    )
    pinned: list[torch.Tensor] = []

    def pin_tensor(tensor):
        tp_group.barrier.assert_called_once_with()
        pinned.append(tensor)

    monkeypatch.setattr(hisparse_runtime_module, "pin_tensor", pin_tensor)
    config = SimpleNamespace(
        instance_id="instance",
        parallel_config=_hisparse_parallel_config(local_world_size=local_world_size),
    )

    pinned_pools, region = hisparse_runtime_module.allocate_hisparse_host_pools(
        config,
        [24, 40],
        num_blocks=4,
        host_block_stride=page,
    )

    assert isinstance(region, FakeSharedOffloadRegion)
    assert [t.data_ptr() for t in pinned_pools] == [t.data_ptr() for t in pinned]
    assert region.kwargs == {
        "engine_id": f"hisparse_instance_dp3_tp{leader_rank}",
        "num_chunks": 1,
        "rank": 0,
        "kv_bytes_per_chunk": 4 * page,
        "cpu_page_size": 64,
        "barrier": tp_group.barrier,
        "creator_memory_check": hisparse_runtime_module.check_hisparse_host_memory,
        "populate_shard": populate_shard,
        "num_segments": hisparse_runtime_module.REGION_SEGMENTS,
    }
    registration_ranges.assert_called_once_with([24, 40], 4, 4 * page)
    assert [
        (tensor.data_ptr() - region.base_tensor.data_ptr(), tensor.nbytes)
        for tensor in pinned
    ] == [(0, page), (page, 3 * page)]
    assert not region.is_pinned


@pytest.mark.parametrize("fail_registration", [None, 1, 2])
def test_shared_host_pool_tracks_successful_registrations(
    monkeypatch, fail_registration
):
    """Only successful registrations may be unpinned on allocation failure."""
    monkeypatch.setattr(
        hisparse_runtime_module, "get_hisparse_backend", CUDAHiSparseBackend
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    page = mmap.PAGESIZE
    tp_group = MagicMock(rank_in_group=0, world_size=2)
    monkeypatch.setattr(hisparse_runtime_module, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        hisparse_runtime_module, "get_tensor_model_parallel_rank", lambda: 0
    )
    backing = torch.empty(3 * page, dtype=torch.uint8)
    region = MagicMock(base_tensor=backing, pinned_addresses=[], is_pinned=False)
    monkeypatch.setattr(
        hisparse_runtime_module, "SharedOffloadRegion", lambda **kw: region
    )
    monkeypatch.setattr(
        hisparse_runtime_module,
        "host_registration_ranges",
        lambda *args: ((0, page), (page, 3 * page)),
    )
    cudart = MagicMock()
    cudart.cudaHostRegister.side_effect = [
        SimpleNamespace(value=int(fail_registration == i)) for i in (1, 2)
    ]
    cudart.cudaHostUnregister.return_value = SimpleNamespace(value=0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    config = SimpleNamespace(
        instance_id="test",
        parallel_config=SimpleNamespace(data_parallel_index=0, local_world_size=1),
    )
    context = (
        pytest.raises(RuntimeError, match="cudaHostRegister failed")
        if fail_registration
        else nullcontext()
    )
    result = None
    with context:
        result = hisparse_runtime_module.allocate_hisparse_host_pools(
            config, [3 * page], 3, page
        )
    successful = 2 if fail_registration is None else fail_registration - 1
    pinned_ptrs = [backing.data_ptr() + i * page for i in range(successful)]
    attempts = 2 if fail_registration is None else fail_registration
    assert (
        cudart.cudaHostRegister.call_args_list
        == [
            call(backing.data_ptr(), page, 0),
            call(backing.data_ptr() + page, 2 * page, 0),
        ][:attempts]
    )
    assert region.pinned_addresses == []
    assert not region.is_pinned
    if fail_registration is None:
        assert result is not None
        assert [t.data_ptr() for t in result[0]] == pinned_ptrs
        cudart.cudaHostUnregister.assert_not_called()
        region.cleanup.assert_not_called()
    else:
        assert cudart.cudaHostUnregister.call_args_list == [
            call(ptr) for ptr in reversed(pinned_ptrs)
        ]
        region.cleanup.assert_called_once_with()


def test_shared_host_pool_registers_layer_spans_in_one_backing(monkeypatch):
    """Aliased tensor configs must not count the shared backing once per view."""
    region = SimpleNamespace(base_tensor=torch.empty(64, dtype=torch.int8))
    allocate = MagicMock(return_value=([], region))
    monkeypatch.setattr(
        hisparse_runtime_module, "allocate_hisparse_host_pools", allocate
    )
    config = SimpleNamespace(
        hisparse_shared_host_pool=True,
        hisparse_host_num_blocks=4,
        hisparse_host_block_stride=16,
        kv_cache_tensors=[
            SimpleNamespace(
                host_resident=True,
                layers=["a", "b"],
                offset=0,
                layer_stride=12,
                size=44,
            ),
            SimpleNamespace(
                host_resident=True, layers=["c"], offset=24, layer_stride=20, size=44
            ),
        ],
    )
    vllm_config = SimpleNamespace()
    pool = hisparse_runtime_module.HiSparseHostPool(vllm_config, config)
    backing = pool.allocate(44)
    allocate.assert_called_once_with(vllm_config, [12, 12, 20], 4, 16)
    assert backing.numel() == 44
    assert backing.data_ptr() == region.base_tensor.data_ptr()
    assert pool.registered is region.base_tensor


@pytest.mark.parametrize(
    ("page_size", "split"),
    [(mmap.PAGESIZE, (12 << 20) - 65536), (2 << 20, 6 << 20)],
)
def test_hisparse_registration_chunks_end_between_host_blocks(page_size, split):
    """Registrations must cover whole backing pages and whole host blocks."""
    ranges = hisparse_runtime_module.host_registration_ranges(
        tensor_sizes=[6 << 20, 10 << 20],
        num_blocks=32,
        total_size=16 << 20,
        max_chunk_bytes=12 << 20,
        page_size=page_size,
    )

    assert ranges == ((0, split), (split, 16 << 20))


def test_copy_cpu_kv_cache_logical_blocks_ignores_storage_padding():
    backing = torch.full((10, 2, 3), -1, dtype=torch.float32)
    cache = backing[1:9]
    cache[2:4] = 7
    cache[6:8] = 11

    copy_kv_cache_blocks_inplace(
        [cache],
        num_blocks=4,
        kv_cache_block_copies=[
            KVCacheBlockCopy(1, 0),
            KVCacheBlockCopy(3, 2),
        ],
    )

    torch.testing.assert_close(cache[0:2], torch.full_like(cache[0:2], 7))
    torch.testing.assert_close(cache[4:6], torch.full_like(cache[4:6], 11))
    assert (backing[0] == -1).all()
    assert (backing[9] == -1).all()


def test_bind_kv_cache_keeps_scheduler_block_views_for_runner():
    """Block copies index scheduler blocks, so the runner keeps the unmapped
    views while a packed layer is bound with kernel blocks."""

    class _Layer:
        def bind_kv_cache(self, kv_cache):
            self.kv_cache = kv_cache

    num_blocks, row = 4, 64
    storage = torch.zeros(num_blocks * row)
    # Two layers packed into one block row: an 8x4 page, then a 4x2 page
    # split into two 2-row kernel blocks.
    mla = storage.as_strided((num_blocks, 8, 4), (row, 4, 1))
    indexer = storage.as_strided((num_blocks, 1, 4, 2), (row, 8, 2, 1), 40)
    # The indexer in 2-row kernel blocks: block b's kernel block j is b * 16 + j.
    mapped = indexer.as_strided((50, 1, 2, 2), (4, 8, 2, 1))
    kv_caches = {"layers.0.attn": mla, "layers.1.indexer": indexer}
    ctx = {name: _Layer() for name in kv_caches}
    runner_kv_caches: list[torch.Tensor] = []

    bind_kv_cache(
        kv_caches,
        ctx,
        runner_kv_caches,
        layer_kv_caches={**kv_caches, "layers.1.indexer": mapped},
    )

    assert ctx["layers.1.indexer"].kv_cache is mapped
    assert runner_kv_caches == [mla, indexer]
    copies = [KVCacheBlockCopy(1, 3)]
    with pytest.raises(AssertionError, match="not divisible"):
        copy_kv_cache_blocks_inplace([mapped], num_blocks, copies)
    storage[row : 2 * row] = 7
    copy_kv_cache_blocks_inplace(runner_kv_caches, num_blocks, copies)
    assert (mla[3] == 7).all() and (indexer[3] == 7).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_copy_kv_cache_blocks_inplace_cuda_skips_gather_temporary():
    """Gathering the source blocks into a temporary needs as much free memory
    as the copies span, which a copy-on-write wave over large state blocks may
    not have, so GPU copies must go straight between blocks."""
    num_blocks = 8
    cache = torch.randn(num_blocks, 256, 1024, device="cuda")
    expected = cache.clone()
    expected[4:] = cache[:4]

    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    allocated = torch.accelerator.memory_allocated()
    copy_kv_cache_blocks_inplace(
        [cache], num_blocks, [KVCacheBlockCopy(i, i + 4) for i in range(4)]
    )

    assert torch.accelerator.max_memory_allocated() - allocated < cache[0].nbytes
    torch.testing.assert_close(cache, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_copy_kv_cache_blocks_inplace_cuda_unaligned_blocks():
    """Blocks whose bytes are not 8-byte aligned are copied in narrower words."""
    cache = torch.arange(8 * 3, dtype=torch.uint8, device="cuda").view(8, 3)
    expected = cache.clone()
    expected[4:] = cache[:4]

    copy_kv_cache_blocks_inplace(
        [cache], 8, [KVCacheBlockCopy(i, i + 4) for i in range(4)]
    )

    torch.testing.assert_close(cache, expected)


@pytest.mark.parametrize("shared,rank", [(False, 0), (True, 0), (True, 1)])
@pytest.mark.parametrize("has_copies", [False, True])
def test_hisparse_host_copy_waits_for_writes_on_writer_only(
    monkeypatch, shared, rank, has_copies
):
    """Host CoW must read completed writes; shared non-writers only barrier."""
    worker = _make_hisparse_worker()
    cache = torch.zeros((2, 1, 1))
    worker.host_caches = [cache]
    worker.host_num_blocks = 2
    worker.shared_host_region = object() if shared else None
    worker.is_host_writer = not shared or rank == 0
    event = MagicMock()
    event.synchronize.side_effect = lambda: cache[0].fill_(7)
    barrier = MagicMock()
    monkeypatch.setattr(
        hisparse_worker_module, "get_tp_group", lambda: SimpleNamespace(barrier=barrier)
    )
    copies = [KVCacheBlockCopy(0, 1)] if has_copies else []

    worker._copy_host_blocks(copies, event)

    writes = has_copies and (not shared or rank == 0)
    assert cache[1].item() == (7 if writes else 0)
    assert event.synchronize.call_count == int(writes)
    assert barrier.call_count == int(shared and has_copies)
    assert worker._completed_host_copy_dst_ids == ([1] if has_copies else [])


def test_hisparse_worker_updates_request_state_mapping_in_place(monkeypatch):
    worker = _make_hisparse_worker()
    worker.request_state_indices = torch.arange(4, dtype=torch.int32)
    worker._pending_invalid_block_ids = [5]
    invalidations = []
    monkeypatch.setattr(
        worker,
        "invalidate_blocks",
        lambda blocks, states: invalidations.append((blocks.copy(), states.clone())),
    )
    original_ptr = worker.request_state_indices.data_ptr()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    worker.set_request_state_indices(torch.tensor([3, 1], dtype=torch.int32))

    assert worker.request_state_indices.data_ptr() == original_ptr
    assert worker.request_state_indices.tolist() == [3, 1, -1, -1]
    assert len(invalidations) == 1
    assert invalidations[0][0] == [5]
    torch.testing.assert_close(
        invalidations[0][1], torch.tensor([3, 1], dtype=torch.int32)
    )
    assert worker._pending_invalid_block_ids == []


def test_hisparse_transfer_builds_page_descriptors(monkeypatch):
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.kernel_block_size = 2
    source = torch.empty((3, 2, 4), dtype=torch.uint8)
    destination = torch.empty((6, 4), dtype=torch.uint8)
    worker.resident_caches = (source,)
    worker.host_caches = (destination,)
    worker.cache_handles = _as_cache_handles(
        SimpleNamespace(runtime=SimpleNamespace(resident_source_index=0))
    )
    worker._dma_free_descriptors = []
    submit_dma_descriptors = MagicMock()
    monkeypatch.setattr(worker, "_submit_dma_descriptors", submit_dma_descriptors)

    worker._enqueue_transfers([SparseKVPageTransfer(7, 2, (1,))])

    descriptors, count = submit_dma_descriptors.call_args.args
    assert count == 1
    assert descriptors.src[:count].tolist() == [
        source.data_ptr() + source.stride(0) * source.element_size()
    ]
    assert descriptors.dst[:count].tolist() == [destination.data_ptr() + 4 * 4]
    assert descriptors.sizes[:count].tolist() == [2 * 4]
    assert submit_dma_descriptors.call_args.kwargs["transfer_ids"] == (7,)


def test_hisparse_eager_mirror_records_transfer_without_page_copy(monkeypatch):
    worker = _make_hisparse_worker()
    worker.cache_handles = _as_cache_handles(
        SimpleNamespace(runtime=SimpleNamespace(eager_host_mirror=True))
    )
    record_transfer_completion = MagicMock()
    enqueue_transfers = MagicMock()
    monkeypatch.setattr(
        worker, "_record_transfer_completion", record_transfer_completion
    )
    monkeypatch.setattr(worker, "_enqueue_transfers", enqueue_transfers)
    transfers = [SparseKVPageTransfer(7, 2, (1,))]

    worker._submit_transfers(transfers)

    record_transfer_completion.assert_called_once_with(transfers)
    enqueue_transfers.assert_not_called()


@pytest.mark.parametrize("is_host_writer", [False, True])
# Restores are one batched driver copy (cuMemcpyBatchAsync), so they need a device.
@pytest.mark.parametrize("device", ["cuda"])
def test_hisparse_tail_restore_preserves_imported_rows(
    monkeypatch, request, is_host_writer, device
):
    """Restore externally pinned host rows on every rank under sync checking."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for the device copy check")
    monkeypatch.setattr(
        hisparse_runtime_module, "get_hisparse_backend", CUDAHiSparseBackend
    )
    worker = _make_hisparse_worker()
    worker.is_host_writer = is_host_writer
    worker.kernel_block_size = 4
    worker.host_caches = tuple(
        torch.arange(24, dtype=torch.float32).reshape(12, 2) + layer * 100
        for layer in range(2)
    )
    if device == "cuda":
        # Match production's cudaHostRegister pool, which torch.is_pinned()
        # does not recognize, rather than torch's caching pinned allocator.
        host_pool, registered = hisparse_runtime_module.allocate_pinned_host_pool(
            sum(cache.nbytes for cache in worker.host_caches)
        )
        request.addfinalizer(
            lambda: hisparse_runtime_module.release_pinned_state([registered])
        )
        host_caches = host_pool.view(torch.float32).view(2, 12, 2).unbind()
        for destination, source in zip(host_caches, worker.host_caches):
            destination.copy_(source)
        worker.host_caches = host_caches
    worker.resident_caches = tuple(
        torch.full((4, 4, 2), -1.0, device=device) for _ in range(2)
    )
    worker.cache_handles = _as_cache_handles(
        *(
            SimpleNamespace(
                runtime=SimpleNamespace(resident_source_index=i, eager_host_mirror=True)
            )
            for i in range(2)
        )
    )
    record_transfer_completion = MagicMock()
    monkeypatch.setattr(
        worker, "_record_transfer_completion", record_transfer_completion
    )
    stream = torch.cuda.current_stream() if device == "cuda" else MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
    transfer = SparseKVPageTransfer(7, 2, (1, 3), restore=True)

    restore_pages = worker._restore_pages
    if device == "cuda":
        import vllm.utils.gpu_sync_debug as gpu_sync_debug

        monkeypatch.setattr(gpu_sync_debug, "_SYNC_CHECK_MODE", "error")
        monkeypatch.setattr(gpu_sync_debug, "_sync_check_enabled", False)
        gpu_sync_debug.enable_gpu_sync_check()
        restore_pages = gpu_sync_debug.with_gpu_sync_check(restore_pages)
    restore_pages([transfer])

    # Appending into unused capacity must preserve every imported prompt row.
    for cache, host, block in zip(
        worker.resident_caches, worker.host_caches, transfer.resident_block_ids
    ):
        assert torch.equal(cache[block].cpu(), host[8:12])
        cache[block, 2:] = 999
        assert torch.equal(cache[block, :2].cpu(), host[8:10])
        assert torch.all(cache[0] == -1)
    record_transfer_completion.assert_called_once_with([transfer], stream=stream)


def test_hisparse_lazy_mirror_copies_transfer_pages(monkeypatch):
    worker = _make_hisparse_worker()
    worker.cache_handles = _as_cache_handles(
        SimpleNamespace(runtime=SimpleNamespace(eager_host_mirror=False))
    )
    record_transfer_completion = MagicMock()
    enqueue_transfers = MagicMock()
    monkeypatch.setattr(
        worker, "_record_transfer_completion", record_transfer_completion
    )
    monkeypatch.setattr(worker, "_enqueue_transfers", enqueue_transfers)
    transfers = [SparseKVPageTransfer(7, 2, (1,))]

    worker._submit_transfers(transfers)

    enqueue_transfers.assert_called_once_with(transfers)
    record_transfer_completion.assert_not_called()


def test_hisparse_dma_row_mirror_builds_descriptors(monkeypatch):
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.kernel_block_size = 2
    source = torch.empty((3, 2, 4), dtype=torch.uint8)
    destination = torch.empty((6, 4), dtype=torch.uint8)
    worker.resident_caches = (source,)
    worker.host_caches = (destination,)
    worker.cache_handles = _as_cache_handles(
        SimpleNamespace(
            runtime=SimpleNamespace(resident_source_index=0), decode_batch=True
        )
    )
    worker.dma_stream = MagicMock()
    worker.host_write_event = MagicMock()
    worker._dma_free_descriptors = []
    worker._pending_dma_descriptors = deque()
    worker._pending_transfer_events = deque()
    worker._enqueued_transfer_ids = []
    worker._dma_submitted = False
    current_stream = MagicMock()
    event = MagicMock()
    swap_blocks_batch = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch, "Event", lambda: event)
    monkeypatch.setattr(worker.backend, "swap_blocks_batch", swap_blocks_batch)

    worker._set_row_mirrors((SparseKVRowMirror((3,), 4, 1),))
    worker._enqueue_row_dma(range(1))

    src_ptrs, dst_ptrs, sizes = swap_blocks_batch.call_args.args
    assert src_ptrs.tolist() == [source.data_ptr() + 3 * 4]
    assert dst_ptrs.tolist() == [destination.data_ptr() + 4 * 4]
    assert sizes.tolist() == [4]
    worker.dma_stream.wait_stream.assert_called_once_with(current_stream)
    worker.host_write_event.record.assert_called_once_with(worker.dma_stream)
    event.record.assert_called_once_with(worker.dma_stream)
    assert worker._dma_submitted


def test_hisparse_row_dma_uses_resident_spans(monkeypatch):
    worker = _make_hisparse_worker()
    source = torch.empty((2, 2, 4), dtype=torch.uint8)
    destination = torch.empty((12, 4), dtype=torch.uint8)
    worker.is_host_writer = True
    worker.kernel_block_size = 2
    worker.resident_caches = (source,)
    worker.host_caches = (destination,)
    worker.cache_handles = _as_cache_handles(
        SimpleNamespace(
            runtime=SimpleNamespace(resident_source_index=0), decode_batch=True
        )
    )
    worker._set_row_mirrors(
        (
            SparseKVRowMirror((0,), 4, 2),
            SparseKVRowMirror((2,), 9, 1),
        )
    )
    worker._dma_free_descriptors = []
    submit_dma_descriptors = MagicMock()
    monkeypatch.setattr(worker, "_submit_dma_descriptors", submit_dma_descriptors)

    worker._enqueue_row_dma(range(1))

    descriptors, count = submit_dma_descriptors.call_args.args
    assert count == 2
    assert descriptors.src[:count].tolist() == [
        source.data_ptr(),
        source.data_ptr() + 2 * 4,
    ]
    assert descriptors.dst[:count].tolist() == [
        destination.data_ptr() + 4 * 4,
        destination.data_ptr() + 9 * 4,
    ]
    assert descriptors.sizes[:count].tolist() == [2 * 4, 4]


def test_hisparse_finish_forward_mirrors_all_layers_once(monkeypatch):
    dst_slots = torch.tensor([7, 8, 9], dtype=torch.int64)
    req_ids = torch.tensor([0, 1, 2], dtype=torch.int32)
    leader = SimpleNamespace(
        eager_host_mirror=True,
        is_group_leader=True,
    )
    follower = SimpleNamespace(
        eager_host_mirror=True,
        is_group_leader=False,
    )
    handles = [
        SimpleNamespace(
            runtime=runtime,
            decode_batch=True,
            host_mirror_required=True,
            num_actual_tokens=3,
            num_decode_tokens=2,
            req_id_per_token=req_ids,
            mirror_slot_mapping=dst_slots,
        )
        for runtime in (leader, follower)
    ]
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.cache_handles = handles
    worker._set_row_mirrors((SparseKVRowMirror((0, 0), 7, 3),))
    worker._dma_submitted = False
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    worker._post_forward_transfers = []
    enqueue_row_dma = MagicMock()
    monkeypatch.setattr(worker, "_enqueue_row_dma", enqueue_row_dma)
    invalidate_written_slots = MagicMock()
    monkeypatch.setattr(worker, "_invalidate_written_slots", invalidate_written_slots)
    worker.host_write_event = MagicMock()
    worker._forward_ready_event = MagicMock()
    current_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: current_stream)

    worker.finish_forward()

    worker._forward_ready_event.record.assert_called_once_with()
    enqueue_row_dma.assert_called_once_with(
        (0, 1), ready_event=worker._forward_ready_event
    )
    invalidate_written_slots.assert_called_once()
    leaders, written_slots, _ = invalidate_written_slots.call_args.args
    assert leaders == [leader]
    torch.testing.assert_close(written_slots, dst_slots)
    worker.host_write_event.record.assert_called_once_with(current_stream)


def test_hisparse_finish_forward_does_not_repeat_per_layer_mirrors(monkeypatch):
    slots = torch.tensor([7, 8], dtype=torch.int64)
    runtime = SimpleNamespace(
        eager_host_mirror=False,
        is_group_leader=False,
    )
    handles = [
        SimpleNamespace(
            runtime=runtime,
            decode_batch=False,
            host_mirror_required=True,
            num_actual_tokens=2,
            num_decode_tokens=0,
            req_id_per_token=torch.empty(0, dtype=torch.int32),
            mirror_slot_mapping=slots,
        )
        for _ in range(2)
    ]
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.cache_handles = handles
    worker._set_row_mirrors((SparseKVRowMirror((0, 0), 7, 2),))
    worker._per_layer_mirrored = {0, 1}
    worker._submitted_mirror_layers = {0, 1}
    enqueue_row_dma = MagicMock()
    monkeypatch.setattr(worker, "_enqueue_row_dma", enqueue_row_dma)

    worker._enqueue_host_mirror()

    enqueue_row_dma.assert_not_called()


def test_hisparse_skips_layer_mirrors_outside_a_step(monkeypatch):
    """CUDA graph warmup and capture run forwards with no step; mirroring
    their dummy rows would fail as a duplicate mirror of the next forward."""
    worker = _make_hisparse_worker()
    worker._in_step = False
    monkeypatch.setattr(
        worker,
        "cache_handles",
        [SimpleNamespace(host_mirror_required=True)],
        raising=False,
    )
    enqueue_row_dma = MagicMock()
    monkeypatch.setattr(worker, "_enqueue_row_dma", enqueue_row_dma)

    worker._enqueue_layer_mirror(0)
    worker._enqueue_layer_mirror(0)

    enqueue_row_dma.assert_not_called()


def test_hisparse_prefill_mirrors_source_groups_and_flushes_partial_group(
    monkeypatch,
):
    slots = torch.tensor([7, 8], dtype=torch.int64)
    source_indices = [0, 0, 1, 1, 1, 1, 2]
    handles = [
        SimpleNamespace(
            runtime=SimpleNamespace(
                eager_host_mirror=False,
                is_group_leader=False,
                resident_source_index=source_index,
            ),
            decode_batch=False,
            host_mirror_required=layer_index < 5,
            num_actual_tokens=2 if layer_index < 5 else 0,
            num_decode_tokens=0,
            req_id_per_token=torch.empty(0, dtype=torch.int32),
            mirror_slot_mapping=slots,
        )
        for layer_index, source_index in enumerate(source_indices)
    ]
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.cache_handles = handles
    worker._set_row_mirrors((SparseKVRowMirror((0, 0, 0), 7, 2),))
    worker._per_layer_mirrored = set()
    worker._in_step = True
    worker._submitted_mirror_layers = set()
    worker._layer_ready_events = tuple(MagicMock() for _ in handles)
    enqueue_row_dma = MagicMock()
    monkeypatch.setattr(worker, "_enqueue_row_dma", enqueue_row_dma)

    for layer_index in range(5):
        worker._enqueue_layer_mirror(layer_index)

    enqueue_row_dma.assert_called_once_with(
        (0, 1), ready_event=worker._layer_ready_events[1]
    )
    worker._enqueue_host_mirror(ready_event=worker._layer_ready_events[-1])
    assert enqueue_row_dma.call_args_list[1].args == ((2, 3, 4),)
    assert enqueue_row_dma.call_args_list[1].kwargs == {
        "ready_event": worker._layer_ready_events[-1]
    }


def test_hisparse_finish_forward_rejects_partial_per_layer_mirror(monkeypatch):
    slots = torch.tensor([7, 8], dtype=torch.int64)
    runtime = SimpleNamespace(
        eager_host_mirror=False,
        is_group_leader=False,
    )
    handles = [
        SimpleNamespace(
            runtime=runtime,
            decode_batch=False,
            host_mirror_required=True,
            num_actual_tokens=2,
            num_decode_tokens=0,
            req_id_per_token=torch.empty(0, dtype=torch.int32),
            mirror_slot_mapping=slots,
        )
        for _ in range(2)
    ]
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.cache_handles = handles
    worker._set_row_mirrors((SparseKVRowMirror((0, 0), 7, 2),))
    worker._per_layer_mirrored = {0}
    worker._submitted_mirror_layers = set()
    monkeypatch.setattr(worker, "_enqueue_row_dma", MagicMock())

    with pytest.raises(RuntimeError, match="did not mirror every active layer"):
        worker._enqueue_host_mirror()


def test_hisparse_finish_forward_orders_next_forward_after_dma(monkeypatch):
    current_stream = MagicMock()
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker._dma_submitted = True
    worker.host_write_event = MagicMock()
    worker.cache_handles = _as_cache_handles(
        SimpleNamespace(
            runtime=SimpleNamespace(eager_host_mirror=True), num_actual_tokens=0
        )
    )
    worker._post_forward_transfers = []
    worker._pending_dma_descriptors = deque()
    worker._dma_free_descriptors = []
    worker._forward_ready_event = MagicMock()
    monkeypatch.setattr(worker, "_finish_mirror_phase", MagicMock())
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: current_stream)

    worker.finish_forward()

    current_stream.wait_event.assert_called_once_with(worker.host_write_event)
    assert not worker._dma_submitted


def test_hisparse_finish_forward_mirrors_standalone_mtp_cache(monkeypatch):
    dst_slots = torch.tensor([7, 8], dtype=torch.int64)
    runtime = SimpleNamespace(
        eager_host_mirror=True,
        is_group_leader=False,
    )
    inactive = SimpleNamespace(
        runtime=runtime,
        decode_batch=False,
        host_mirror_required=False,
        num_actual_tokens=0,
        num_decode_tokens=0,
        req_id_per_token=None,
        mirror_slot_mapping=dst_slots,
    )
    mtp = SimpleNamespace(
        runtime=runtime,
        decode_batch=True,
        host_mirror_required=True,
        num_actual_tokens=2,
        num_decode_tokens=2,
        req_id_per_token=torch.tensor([0, 1], dtype=torch.int32),
        mirror_slot_mapping=dst_slots,
    )
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.cache_handles = _as_cache_handles(inactive, mtp)
    worker._set_row_mirrors((SparseKVRowMirror((0,), 7, 2),))
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    enqueue_row_dma = MagicMock()
    monkeypatch.setattr(worker, "_enqueue_row_dma", enqueue_row_dma)

    worker._enqueue_host_mirror()

    enqueue_row_dma.assert_called_once_with((1,), ready_event=None)


def test_hisparse_shared_host_reader_skips_mirror(monkeypatch):
    """A non-writer TP rank must not mirror rows into the shared host pool."""
    dst_slots = torch.tensor([7, 8], dtype=torch.int64)
    leader = SimpleNamespace(
        eager_host_mirror=True,
        is_group_leader=True,
    )
    handle = SimpleNamespace(
        runtime=leader,
        decode_batch=True,
        host_mirror_required=True,
        num_actual_tokens=2,
        num_decode_tokens=1,
        req_id_per_token=torch.tensor([0], dtype=torch.int32),
        mirror_slot_mapping=dst_slots,
    )
    worker = _make_hisparse_worker()
    worker.is_host_writer = False
    worker.cache_handles = _as_cache_handles(handle)
    worker._set_row_mirrors((SparseKVRowMirror((0,), 7, 2),))
    worker._per_layer_mirrored = set()
    enqueue_row_dma = MagicMock()
    monkeypatch.setattr(worker, "_enqueue_row_dma", enqueue_row_dma)
    invalidate_written_slots = MagicMock()
    monkeypatch.setattr(worker, "_invalidate_written_slots", invalidate_written_slots)

    worker._enqueue_host_mirror()

    enqueue_row_dma.assert_not_called()
    invalidate_written_slots.assert_called_once()
    assert invalidate_written_slots.call_args.args[0] == [leader]


def test_hisparse_shared_host_reader_skips_transfer_completion():
    """A non-writer TP rank must not acknowledge host writes."""
    worker = _make_hisparse_worker()
    worker.is_host_writer = False
    worker.kernel_block_size = 1
    worker._enqueued_transfer_ids = []
    worker._pending_transfer_events = []

    worker._record_transfer_completion([SparseKVPageTransfer(1, 2, (3,))])

    assert worker._enqueued_transfer_ids == []
    assert worker._pending_transfer_events == []


def test_hisparse_writer_records_transfer_completion_after_dma(monkeypatch):
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.dma_stream = MagicMock()
    worker._enqueued_transfer_ids = []
    worker._pending_transfer_events = deque()
    event = MagicMock()
    monkeypatch.setattr(torch, "Event", lambda: event)

    worker._record_transfer_completion(
        [
            SparseKVPageTransfer(3, 2, (1,)),
            SparseKVPageTransfer(7, 4, (5,)),
        ]
    )

    event.record.assert_called_once_with(worker.dma_stream)
    assert worker._enqueued_transfer_ids == [3, 7]
    assert worker._pending_transfer_events == deque([(event, (3, 7))])


@pytest.mark.parametrize("is_host_writer", [False, True])
def test_hisparse_step_waits_for_previous_host_write(monkeypatch, is_host_writer):
    worker = _make_hisparse_worker()
    worker.is_host_writer = is_host_writer
    host_write_events = (MagicMock(), MagicMock())
    worker.host_write_events = host_write_events
    worker.host_write_event = host_write_events[1]
    worker._next_host_write_event = 0
    worker.host_caches = ()
    worker.host_num_blocks = 1
    worker._post_forward_transfers = []
    worker._pending_invalid_block_ids = []
    worker.cache_handles = _as_cache_handles(
        SimpleNamespace(
            runtime=SimpleNamespace(eager_host_mirror=True),
            decode_batch=False,
            host_mirror_required=False,
            num_actual_tokens=0,
            num_decode_tokens=0,
            req_id_per_token=None,
        )
    )
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)

    worker.start_step(
        SimpleNamespace(
            host_block_copies=[],
            command=None,
            source_block_ids=[],
            row_mirrors={},
            all_context_pages_resident=True,
            row_mirrors_from_resident=False,
            residency_updates={},
        ),
        None,
    )
    worker.start_step(
        SimpleNamespace(
            host_block_copies=[],
            command=None,
            source_block_ids=[],
            row_mirrors={},
            all_context_pages_resident=True,
            row_mirrors_from_resident=False,
            residency_updates={},
        ),
        None,
    )

    assert stream.wait_event.call_args_list == [
        call(host_write_events[1]),
        call(host_write_events[0]),
    ]
    assert worker.host_write_event is host_write_events[1]


@pytest.mark.parametrize("tp_rank, expected_copies", [(0, 1), (1, 0)])
def test_hisparse_shared_host_block_copy_has_one_writer(
    monkeypatch, tp_rank, expected_copies
):
    worker = _make_hisparse_worker()
    worker.shared_host_region = object()
    worker.is_host_writer = tp_rank == 0
    worker.host_caches = (torch.empty(4, 1),)
    worker.host_num_blocks = 4
    previous_event = MagicMock()
    copies = (KVCacheBlockCopy(0, 1),)
    copy_blocks = MagicMock()
    tp_group = MagicMock()
    monkeypatch.setattr(hisparse_worker_module, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        hisparse_worker_module, "copy_kv_cache_blocks_inplace", copy_blocks
    )

    worker._copy_host_blocks(copies, previous_event)

    assert copy_blocks.call_count == expected_copies
    tp_group.barrier.assert_called_once_with()
    assert worker.take_completed_host_copies() == [1]
    assert worker.take_completed_host_copies() == []


def test_hisparse_empty_step_does_not_replay_stale_host_mirror(monkeypatch):
    handle = SimpleNamespace(
        runtime=SimpleNamespace(eager_host_mirror=True),
        decode_batch=True,
        num_actual_tokens=2,
        num_decode_tokens=2,
        req_id_per_token=torch.tensor([0, 1]),
        mirror_slot_mapping=torch.tensor([4, 5]),
    )
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker.host_write_event = MagicMock()
    worker._forward_ready_event = MagicMock()
    worker.host_caches = ()
    worker.host_num_blocks = 1
    worker.cache_handles = _as_cache_handles(handle)
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    worker._post_forward_transfers = []
    worker._pending_invalid_block_ids = []
    enqueue_host_mirror = MagicMock(wraps=worker._enqueue_host_mirror)
    monkeypatch.setattr(worker, "_enqueue_host_mirror", enqueue_host_mirror)
    stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)

    worker.start_step(
        SimpleNamespace(
            host_block_copies=[],
            command=None,
            source_block_ids=[],
            row_mirrors={},
            all_context_pages_resident=True,
            row_mirrors_from_resident=False,
            residency_updates={},
        ),
        None,
    )
    worker.finish_forward()

    enqueue_host_mirror.assert_called_once_with(worker._forward_ready_event)
    assert handle.num_actual_tokens == 0
    torch.testing.assert_close(handle.mirror_slot_mapping, torch.tensor([4, 5]))


def test_hisparse_layer_mirror_only_inside_connector_step(monkeypatch):
    """Layers mirror between start_step and finish_forward only: graph-capture
    forwards run outside connector steps and must not mirror."""
    handle = SimpleNamespace(
        runtime=SimpleNamespace(eager_host_mirror=False, resident_source_index=0),
        decode_batch=False,
        host_mirror_required=False,
        num_actual_tokens=0,
        num_decode_tokens=0,
        req_id_per_token=None,
        mirror_slot_mapping=torch.empty(0, dtype=torch.int64),
    )
    worker = _make_hisparse_worker()
    worker.is_host_writer = True
    worker._forward_ready_event = MagicMock()
    worker._layer_ready_events = (MagicMock(),)
    worker.host_caches = ()
    worker.host_num_blocks = 1
    worker.cache_handles = _as_cache_handles(handle)
    worker._post_forward_transfers = []
    worker._pending_invalid_block_ids = []
    enqueue_row_dma = MagicMock()
    monkeypatch.setattr(worker, "_enqueue_row_dma", enqueue_row_dma)
    monkeypatch.setattr(torch.accelerator, "current_stream", MagicMock)

    worker.start_step(
        SimpleNamespace(
            host_block_copies=[],
            command=None,
            source_block_ids=[],
            row_mirrors={},
            all_context_pages_resident=True,
            row_mirrors_from_resident=False,
            residency_updates={},
        ),
        None,
    )
    handle.host_mirror_required = True
    worker._enqueue_layer_mirror(0)
    enqueue_row_dma.assert_called_once_with(
        (0,), ready_event=worker._layer_ready_events[0]
    )
    worker.finish_forward()

    enqueue_row_dma.reset_mock()
    handle.host_mirror_required = True
    worker._enqueue_layer_mirror(0)
    worker._enqueue_layer_mirror(0)
    enqueue_row_dma.assert_not_called()


def test_hisparse_cache_handles_join_index_groups_during_construction(monkeypatch):
    """Followers must not allocate duplicate runtime state before profiling."""
    monkeypatch.setattr(
        hisparse_runtime_module, "get_hisparse_backend", CUDAHiSparseBackend
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=2,
            max_num_batched_tokens=2,
            async_scheduling=False,
        ),
        speculative_config=None,
        kv_transfer_config=None,
    )
    resolved = hisparse_runtime_module.ResolvedHiSparseConfig(
        top_k=4,
        device_buffer_size=8,
        max_union_rows=8,
    )
    monkeypatch.setattr(CUDAHiSparseBackend, "check_available", lambda self: None)
    monkeypatch.setattr(
        hisparse_runtime_module.ResolvedHiSparseConfig,
        "from_vllm_config",
        classmethod(lambda cls, vllm_config, model_top_k: resolved),
    )
    shared_states: list[object] = []
    streams: list[object] = []

    def create_shared_state(_device, _max_rows, _top_k):
        shared_states.append(object())
        return shared_states[-1]

    def create_stream(_device):
        streams.append(object())
        return streams[-1]

    monkeypatch.setattr(
        hisparse_runtime_module, "_create_shared_topk_state", create_shared_state
    )
    monkeypatch.setattr(hisparse_runtime_module, "_create_copy_stream", create_stream)
    monkeypatch.setattr(
        torch,
        "Stream",
        lambda device: object(),
    )
    monkeypatch.setattr(
        torch,
        "Event",
        lambda: object(),
    )
    index_group_builder = index_group_module.SparseMLAIndexGroupBuilder(
        torch.empty((2, 4), dtype=torch.int32)
    )

    def make_cache_handle(is_leader: bool):
        index_group, _ = index_group_builder.register_layer(is_leader)
        cache_handle = hisparse_runtime_module.create_hisparse_cache_handle(
            config,
            model_top_k=4,
            is_index_group_leader=is_leader,
            row_width=8,
            kv_dtype=torch.float32,
            index_group=index_group,
            device="cpu",
        )
        assert cache_handle is not None
        return cache_handle

    first_leader = make_cache_handle(True)
    first_index_group = index_group_builder.current_group
    first_follower = make_cache_handle(False)
    second_leader = make_cache_handle(True)
    second_index_group = index_group_builder.current_group
    second_follower = make_cache_handle(False)

    assert first_index_group is not None
    assert second_index_group is not None
    assert first_follower.runtime.index_group is first_leader.runtime.index_group
    assert second_follower.runtime.index_group is second_leader.runtime.index_group
    assert first_leader.runtime.index_group is not second_leader.runtime.index_group
    assert first_leader.runtime.index_group.copy_stream is first_index_group.side_stream
    assert (
        first_leader.runtime.index_group.logical_topk_ready
        is first_index_group.logical_topk_ready
    )
    assert (
        second_leader.runtime.index_group.copy_stream is second_index_group.side_stream
    )
    assert (
        second_leader.runtime.index_group.logical_topk_ready
        is second_index_group.logical_topk_ready
    )
    assert len(shared_states) == 2
    assert streams == []


def test_hisparse_worker_shutdown_releases_pinned_state(monkeypatch):
    worker = object.__new__(HiSparseConnectorWorker)
    worker._initialized = True
    worker._slot_mapping_staging = None
    worker.dma_stream = None
    worker.cache_handles = []
    worker.pinned_host_pools = []
    worker.shared_host_region = object()
    worker.vllm_config = SimpleNamespace(instance_id="shutdown")
    pool = hisparse_runtime_module.get_hisparse_host_pool(worker.vllm_config, None)
    released = False

    def release_pinned_state(pinned_host_pools, shared_host_region):
        nonlocal released
        assert pinned_host_pools == []
        assert shared_host_region is worker.shared_host_region
        released = True

    monkeypatch.setattr(
        hisparse_worker_module, "release_pinned_state", release_pinned_state
    )

    worker.shutdown()

    assert released
    new_pool = hisparse_runtime_module.get_hisparse_host_pool(worker.vllm_config, None)
    assert new_pool is not pool
    hisparse_runtime_module.drop_hisparse_host_pool(worker.vllm_config)


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLHNC])
@pytest.mark.parametrize("runner", ["cpu", "gpu"])
@pytest.mark.parametrize("num_blocks", [1, 3])
def test_gdn_runtime_states_alias_planned_pages(layout, runner, num_blocks):
    from tests.v1.attention.utils import CheckpointingMambaLayer
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.worker.cpu import attn_utils as cpu_attn_utils
    from vllm.v1.worker.gpu import attn_utils as gpu_attn_utils
    from vllm.v1.worker.utils import AttentionGroup

    spec = MambaSpec(
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        shapes=((3, 2), (2, 2, 2)),
        dtypes=(torch.bfloat16, torch.float32),
        state_alignment=16,
        page_size_padded=64,
    )
    page_size = spec.page_size_bytes
    layer_stride, block_stride = (
        (num_blocks * page_size, page_size)
        if layout.is_layer_compact
        else (page_size, 2 * page_size)
    )
    tensor = KVCacheTensor(
        size=16 + 2 * num_blocks * page_size,
        layers=["a", "b"],
        offset=16,
        layer_stride=layer_stride,
        block_stride=block_stride,
    )
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.cache_config.kv_cache_layout = layout.name
    layer = CheckpointingMambaLayer(None)
    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[tensor],
        kv_cache_groups=[new_kv_cache_group(tensor.layers, spec)],
    )
    attn_utils = cpu_attn_utils if runner == "cpu" else gpu_attn_utils
    caches = attn_utils.init_kv_cache(
        {"b": layer},
        kv_config,
        torch.device("cpu"),
        [],
        config,
        attn_groups=[AttentionGroup(GDNAttentionBackend, ["b"], spec, 0)],
    )
    raw = torch.empty(0, dtype=torch.int8).set_(caches["b"].untyped_storage())
    assert caches["b"].data_ptr() == raw.data_ptr() + tensor.offset + layer_stride
    conv, recurrent = layer.kv_cache

    expected = torch.zeros_like(raw)
    for state, shape, dtype, offset in zip(
        (conv, recurrent), spec.shapes, spec.dtypes, (0, 16), strict=True
    ):
        assert state.stride(0) * state.element_size() == block_stride
        assert state.shape == (num_blocks, *shape)
        assert state.dtype == dtype
        for block in range(num_blocks):
            state[block].fill_(block + 1)
            start = tensor.offset + layer_stride + block * block_stride + offset
            payload = torch.full(shape, block + 1, dtype=dtype).view(torch.int8)
            expected[start : start + payload.numel()] = payload.flatten()
    assert torch.equal(raw, expected)


@pytest.mark.parametrize("layout", list(KVCacheLayout))
@pytest.mark.parametrize("blocks,heads", [(1, 1), (3, 2)])
@pytest.mark.parametrize(
    "backend_name,k_width,v_width,fp8",
    [
        ("FLASH_ATTN", 64, 64, False),
        ("FLASHINFER", 64, 64, False),
        ("FLASHINFER", 64, 64, True),
        ("TRITON_ATTN", 64, 64, False),
        ("TRITON_ATTN", 64, 64, True),
        ("TRITON_FLASH_ATTN", 256, 256, True),
        ("FLASH_ATTN_DIFFKV", 192, 128, False),
        ("TRITON_ATTN_DIFFKV", 192, 128, False),
        ("FLASH_ATTN_DIFFKV", 64, 128, True),
        ("TRITON_ATTN_DIFFKV", 64, 128, True),
    ],
)
def test_bound_packed_and_kv_views(
    layout, blocks, heads, backend_name, k_width, v_width, fp8
):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    rows = 16
    spec = AttentionSpec(
        block_size=rows,
        num_kv_heads=heads,
        head_size=k_width,
        head_size_v=v_width,
        dtype=torch.uint8 if fp8 else torch.bfloat16,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR if fp8 else KVQuantMode.NONE,
    )
    shape = (2, blocks, heads, rows, k_width + v_width)
    order = layout.stride_order
    raw = torch.zeros(
        16 + 2 * blocks * heads * rows * (k_width + v_width), dtype=spec.dtype
    )
    pages = (
        raw[16:]
        .view(tuple(shape[i] for i in order))
        .permute(tuple(order.index(i) for i in range(5)))
    )
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    if backend_name == "FLASHINFER":
        pytest.importorskip("flashinfer")
    layer.attn_backend = AttentionBackendEnum[backend_name].get_class()
    page = pages[1]
    layer.bind_kv_cache(page, spec=spec, layout=layout)
    assert isinstance(layer.kv_cache, tuple)
    packed, k, v = layer.kv_cache
    assert packed is page
    typed_page = (
        page.view(current_platform.fp8_dtype())
        if fp8 and backend_name != "FLASHINFER"
        else page
    )
    expected_k, expected_v = typed_page.transpose(1, 2).split(
        (k_width, v_width), dim=-1
    )
    for bound, previous in zip((k, v), (expected_k, expected_v)):
        if backend_name.startswith("FLASH_ATTN") or backend_name == "TRITON_FLASH_ATTN":
            previous = canonicalize_singleton_dim_strides(previous)
        assert bound.dtype == previous.dtype
        assert bound.shape == previous.shape
        assert bound.stride() == previous.stride()
        assert bound.data_ptr() == previous.data_ptr()

    payload = (
        torch.arange(page.numel()).reshape(page.shape).remainder(97).to(spec.dtype)
    )
    packed.copy_(payload)
    ctx = ForwardContext(
        no_compile_layers={"layer": layer},
        attn_metadata={"layer": None},
        slot_mapping={},
    )
    with override_forward_context(ctx):
        _, _, bound_cache, _ = get_attention_context("layer")
    assert bound_cache is layer.kv_cache
    assert torch.equal(k.view(spec.dtype), payload[..., :k_width].transpose(1, 2))
    assert torch.equal(v.view(spec.dtype), payload[..., k_width:].transpose(1, 2))
    assert not pages[0].any()


@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
@pytest.mark.parametrize(
    "mode_name", ["int4_per_token_head", "int8_per_token_head", "fp8_per_token_head"]
)
def test_triton_per_token_head_binding(layout, mode_name):
    from vllm.model_executor.layers.attention import Attention
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    heads, rows, head_size, blocks = 2, 16, 64, 3
    mode = get_kv_quant_mode(mode_name)
    dtype = STR_DTYPE_TO_TORCH_DTYPE[mode_name]
    spec = TritonAttentionBackend.customize_spec(
        AttentionSpec(
            block_size=rows,
            head_size=head_size,
            num_kv_heads=heads,
            dtype=dtype,
            kv_quant_mode=mode,
        )
    )
    payload = head_size // 2 if mode_name == "int4_per_token_head" else head_size
    half = payload + 4
    page = heads * rows * 2 * half
    placement = KVCacheTensor(
        size=2 * blocks * page,
        layers=["a", "b"],
        layer_stride=page,
        block_stride=2 * page,
    )
    config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[placement],
        kv_cache_groups=[new_kv_cache_group(placement.layers, spec)],
    )
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.attn_backend = TritonAttentionBackend
    for scale in (2.0, 3.0):
        caches = allocate_kv_cache(config, torch.device("cpu"), layout, [rows])
        packed = caches["b"]
        layer.bind_kv_cache(packed, spec=spec, layout=layout)
        assert isinstance(layer.kv_cache, tuple)
        source, key, key_scale, value, value_scale = layer.kv_cache
        assert source is packed
        for side, (data, scales) in enumerate(((key, key_scale), (value, value_scale))):
            assert data.shape == (blocks, rows, heads, half)
            assert data.dtype == (
                current_platform.fp8_dtype()
                if mode_name == "fp8_per_token_head"
                else dtype
            )
            assert data.data_ptr() == packed.data_ptr() + side * half
            assert data.stride() == (
                packed.stride(0),
                packed.stride(2),
                packed.stride(1),
                1,
            )
            assert scales.dtype == torch.float32
            assert scales.shape == (blocks, rows, heads)
            assert tuple(s * 4 for s in scales.stride()) == data.stride()[:3]
            assert scales.data_ptr() == data.data_ptr() + payload
            scales.fill_(scale + side)
            scale_bytes = packed[..., side * half + payload : (side + 1) * half]
            assert torch.all(scale_bytes.view(torch.float32) == scale + side)
        assert not caches["a"].any()


@pytest.mark.parametrize("layout", ["LBHNC", "BLHNC", "LBNHC", "BLNHC"])
@pytest.mark.parametrize("num_blocks,num_heads", [(1, 1), (3, 2)])
def test_flashinfer_nvfp4_components_alias_planned_pages(layout, num_blocks, num_heads):
    pytest.importorskip("flashinfer")
    from vllm.utils.torch_utils import nvfp4_split_data_scale
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend
    from vllm.v1.attention.backends.utils import get_flashinfer_layout_string
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    layout = KVCacheLayout[layout]
    rows, width = 16, 72
    logical = (2, num_blocks, 2 * num_heads, rows, width)
    order = layout.stride_order
    raw = torch.zeros(
        16 + 2 * num_blocks * 2 * num_heads * rows * width, dtype=torch.uint8
    )
    layers = raw[16:].view(tuple(logical[i] for i in order))
    cache = layers.permute(tuple(order.index(i) for i in range(5)))[1]
    pages = cache.permute(layout.layer_view_order)
    kv_layout = get_flashinfer_layout_string(layout)
    spec = AttentionSpec(
        block_size=rows,
        num_kv_heads=num_heads,
        head_size=128,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
    )
    bound = FlashInferBackend.get_runtime_views(cache, spec, layout)
    assert bound is not None
    packed, *actual = bound
    assert packed is cache

    dims = (num_heads, rows) if kv_layout == "HND" else (rows, num_heads)
    expected = []
    for side in pages.view(num_blocks, 2, *dims, width).unbind(1):
        side = side.as_strided(side.shape, (cache.stride(0), *side.stride()[1:]))
        expected.extend(nvfp4_split_data_scale(side))
    for view, reference in zip(actual, expected, strict=True):
        assert view.dtype == reference.dtype
        assert view.shape == reference.shape
        assert view.stride() == reference.stride()
        assert view.data_ptr() == reference.data_ptr()


class _TestReplaySSMMixer(MambaMixer2):
    def __init__(self, backend: MambaBackendEnum = MambaBackendEnum.FLASHINFER):
        torch.nn.Module.__init__(self)
        self.use_replayssm = True
        self.use_flashinfer_replayssm = backend == MambaBackendEnum.FLASHINFER
        self.use_replayssm_trackers = self.use_flashinfer_replayssm
        self.state_alignment = 16
        self.mamba_config = MambaConfig(backend=backend)
        self.cache_config = SimpleNamespace(enable_prefix_caching=True)
        self._replayssm_ring_start = torch.empty(0, dtype=torch.int32)
        self._replayssm_prev_num_accepted = torch.empty(0, dtype=torch.int32)

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return ((2,), (3,), (4,), (5,), (6,))

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return (torch.float32,) * 5


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLHNC])
def test_bind_and_copy_replayssm_cache_by_group(monkeypatch, layout):
    monkeypatch.setattr(
        "vllm.v1.worker.utils.async_tensor_h2d",
        lambda array, *, device, **_: torch.from_numpy(array).to(device),
    )
    mixers = [_TestReplaySSMMixer() for _ in range(3)]
    names = [f"layers.{i}.mixer" for i in range(3)]
    ctx = dict(zip(names, mixers))
    spec = MambaSpec(
        block_size=16,
        shapes=mixers[0].get_state_shape(),
        dtypes=mixers[0].get_state_dtype(),
        page_size_padded=128,
        state_alignment=16,
        block_stride_alignment=16,
    )
    groups = [
        new_kv_cache_group([names[0], names[2]], spec),
        new_kv_cache_group([names[1]], spec),
    ]
    config = SimpleNamespace(
        cache_config=CacheConfig(),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    config.cache_config.kv_cache_layout = layout.name
    kv_config = get_kv_cache_config_from_groups(config, groups, num_blocks=4)
    assert kv_config.num_blocks == 4
    pages = allocate_kv_cache(kv_config, torch.device("cpu"), layout)
    pages = {name: pages[name] for name in reversed(names)}
    runner_pages: list[torch.Tensor] = []
    bind_kv_cache(pages, ctx, runner_pages)
    initialize_replayssm_ring_trackers(kv_config, ctx)
    # ROCm rounds the shared allocation up to a 4 KiB RDMA page.
    expected_storage_size = 4096 if current_platform.is_rocm() else 4 * 256
    assert pages[names[0]].untyped_storage().nbytes() == expected_storage_size
    for mixer in mixers:
        assert len(mixer.kv_cache) == 5
    assert mixers[0]._replayssm_ring_start is mixers[2]._replayssm_ring_start
    assert (
        mixers[0]._replayssm_prev_num_accepted is mixers[2]._replayssm_prev_num_accepted
    )
    assert mixers[0]._replayssm_ring_start is not mixers[1]._replayssm_ring_start
    extra = get_replayssm_block_copy_tensors(ctx)
    assert len({tensor.data_ptr() for tensor in extra}) == 4
    assert all(tensor.is_contiguous() and tensor.shape == (4,) for tensor in extra)
    assert all(torch.count_nonzero(tensor) == 0 for tensor in extra)

    # Group A owns block 1; group B owns block 2 in the same backing storage.
    for state in mixers[1].kv_cache:
        state[2].fill_(99)
    states = (*mixers[0].kv_cache, *mixers[2].kv_cache)
    for index, state in enumerate(states, start=1):
        state[1].fill_(index)
    for index, state in enumerate(states, start=1):
        assert torch.all(state[1] == index)
    assert all(torch.all(state[2] == 99) for state in mixers[1].kv_cache)
    for index, tensor in enumerate(
        (mixers[0]._replayssm_ring_start, mixers[0]._replayssm_prev_num_accepted),
        start=7,
    ):
        tensor[1] = index
    before = {name: page.clone() for name, page in pages.items()}
    copy_kv_cache_blocks_inplace([*runner_pages, *extra], 4, [KVCacheBlockCopy(1, 3)])
    for name, page in pages.items():
        assert torch.equal(page[3], before[name][1])
        assert torch.equal(page[:3], before[name][:3])
    assert mixers[2]._replayssm_ring_start[3] == 7
    assert mixers[2]._replayssm_prev_num_accepted[3] == 8
    assert torch.count_nonzero(mixers[1]._replayssm_ring_start) == 0
    assert torch.count_nonzero(mixers[1]._replayssm_prev_num_accepted) == 0

    clear_layer_kv_caches(mixers)
    for mixer in mixers:
        assert not mixer.kv_cache
        assert mixer._replayssm_ring_start.numel() == 0
        assert mixer._replayssm_prev_num_accepted.numel() == 0


def test_rebind_kv_cache_keeps_replayssm_trackers():
    """Cache resizing preserves the tracker addresses captured by CUDA graphs."""
    mixers = [_TestReplaySSMMixer() for _ in range(2)]
    names = [f"layers.{i}.mixer" for i in range(2)]
    ctx = dict(zip(names, mixers))
    spec = MambaSpec(
        block_size=16,
        shapes=mixers[0].get_state_shape(),
        dtypes=mixers[0].get_state_dtype(),
        page_size_padded=128,
        state_alignment=16,
    )
    config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(names, spec)],
    )
    pages = {name: torch.zeros((9, 1, 1, 128), dtype=torch.int8) for name in names}

    def bind(num_blocks):
        config.num_blocks = num_blocks
        bind_kv_cache_to_layers(
            {n: page[:num_blocks] for n, page in pages.items()}, ctx
        )
        initialize_replayssm_ring_trackers(config, ctx)

    bind(8)
    ring_start = mixers[0]._replayssm_ring_start
    prev_accepted = mixers[0]._replayssm_prev_num_accepted
    ring_start[3] = 7
    prev_accepted[3] = 2
    for num_blocks in (8, 5):
        bind(num_blocks)
        for mixer in mixers:
            for actual, original in (
                (mixer._replayssm_ring_start, ring_start),
                (mixer._replayssm_prev_num_accepted, prev_accepted),
            ):
                assert actual.data_ptr() == original.data_ptr()
                assert actual.shape == (num_blocks,)
                assert torch.equal(actual, original[:num_blocks])
        assert mixers[0]._replayssm_ring_start is mixers[1]._replayssm_ring_start
        assert (
            mixers[0]._replayssm_prev_num_accepted
            is mixers[1]._replayssm_prev_num_accepted
        )

    bind(9)
    assert mixers[0]._replayssm_ring_start.data_ptr() != ring_start.data_ptr()
    assert mixers[0]._replayssm_prev_num_accepted.data_ptr() != prev_accepted.data_ptr()
    assert all(
        tensor.shape == (9,) and torch.count_nonzero(tensor) == 0
        for tensor in get_replayssm_block_copy_tensors(ctx)
    )


def test_triton_replayssm_plans_in_first_layer_of_each_group():
    mixers = [_TestReplaySSMMixer(MambaBackendEnum.TRITON) for _ in range(3)]
    names = [f"layers.{i}.mixer" for i in range(3)]
    ctx = dict(zip(names, mixers))
    spec = MambaSpec(
        block_size=16,
        shapes=mixers[0].get_state_shape(),
        dtypes=mixers[0].get_state_dtype(),
        page_size_padded=128,
        state_alignment=16,
    )
    # Group order differs from execution order.
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([names[2], names[0]], spec),
            new_kv_cache_group([names[1]], spec),
        ],
    )
    bind_kv_cache_to_layers(
        {name: torch.zeros((4, 1, 1, 128), dtype=torch.int8) for name in names}, ctx
    )
    initialize_replayssm_ring_trackers(config, ctx)

    assert mixers[0]._replayssm_ring_start is mixers[2]._replayssm_ring_start
    assert mixers[0]._replayssm_ring_start is not mixers[1]._replayssm_ring_start
    assert mixers[0]._replayssm_ring_start.shape == (4,)
    assert [m._plans_replayssm_decode for m in mixers] == [True, True, False]
    assert get_replayssm_block_copy_tensors(ctx) == []


def test_bind_kv_cache(default_vllm_config):
    from vllm.model_executor.layers.attention import Attention

    ctx = {
        "layers.0.self_attn": Attention(32, 128, 0.1, prefix="layers.0.self_attn"),
        "layers.1.self_attn": Attention(32, 128, 0.1, prefix="layers.1.self_attn"),
        "layers.2.self_attn": Attention(32, 128, 0.1, prefix="layers.2.self_attn"),
        "layers.3.self_attn": Attention(32, 128, 0.1, prefix="layers.3.self_attn"),
    }
    kv_cache = {
        "layers.0.self_attn": torch.zeros((1,)),
        "layers.1.self_attn": torch.zeros((1,)),
        "layers.2.self_attn": torch.zeros((1,)),
        "layers.3.self_attn": torch.zeros((1,)),
    }
    runner_kv_caches: list[torch.Tensor] = []
    bind_kv_cache(kv_cache, ctx, runner_kv_caches)
    assert ctx["layers.0.self_attn"].kv_cache is kv_cache["layers.0.self_attn"]
    assert ctx["layers.1.self_attn"].kv_cache is kv_cache["layers.1.self_attn"]
    assert ctx["layers.2.self_attn"].kv_cache is kv_cache["layers.2.self_attn"]
    assert ctx["layers.3.self_attn"].kv_cache is kv_cache["layers.3.self_attn"]

    assert runner_kv_caches[0] is kv_cache["layers.0.self_attn"]
    assert runner_kv_caches[1] is kv_cache["layers.1.self_attn"]
    assert runner_kv_caches[2] is kv_cache["layers.2.self_attn"]
    assert runner_kv_caches[3] is kv_cache["layers.3.self_attn"]


def test_bind_kv_cache_non_attention(default_vllm_config):
    from vllm.model_executor.layers.attention import Attention

    # attention layers of a hybrid model on one PP rank
    ctx = {
        "model.layers.20.attn": Attention(32, 128, 0.1, prefix="model.layers.20.attn"),
        "model.layers.28.attn": Attention(32, 128, 0.1, prefix="model.layers.28.attn"),
    }
    kv_cache = {
        "model.layers.20.attn": torch.zeros((1,)),
        "model.layers.28.attn": torch.zeros((1,)),
    }

    runner_kv_caches: list[torch.Tensor] = []
    bind_kv_cache(kv_cache, ctx, runner_kv_caches)

    assert ctx["model.layers.20.attn"].kv_cache is kv_cache["model.layers.20.attn"]
    assert ctx["model.layers.28.attn"].kv_cache is kv_cache["model.layers.28.attn"]

    assert runner_kv_caches[0] is kv_cache["model.layers.20.attn"]
    assert runner_kv_caches[1] is kv_cache["model.layers.28.attn"]


def test_bind_kv_cache_draft_model(default_vllm_config):
    from vllm.model_executor.layers.attention import Attention

    layer_names = [
        "model.layers.0.attn",
        "model.layers.1.attn",
        "draft_model.layers.0.attn",
        "draft_model.layers.1.attn",
    ]
    ctx = {
        layer_name: Attention(32, 128, 0.1, prefix=layer_name)
        for layer_name in layer_names
    }
    kv_cache = {layer_name: torch.zeros((1,)) for layer_name in layer_names}
    runner_kv_caches: list[torch.Tensor] = []
    bind_kv_cache(kv_cache, ctx, runner_kv_caches)

    assert ctx["model.layers.0.attn"].kv_cache is kv_cache["model.layers.0.attn"]
    assert ctx["model.layers.1.attn"].kv_cache is kv_cache["model.layers.1.attn"]
    assert (
        ctx["draft_model.layers.0.attn"].kv_cache
        is kv_cache["draft_model.layers.0.attn"]
    )
    assert (
        ctx["draft_model.layers.1.attn"].kv_cache
        is kv_cache["draft_model.layers.1.attn"]
    )

    # caches are ordered by layer_index, interleaving target and draft model
    assert runner_kv_caches[0] is kv_cache["model.layers.0.attn"]
    assert runner_kv_caches[1] is kv_cache["draft_model.layers.0.attn"]
    assert runner_kv_caches[2] is kv_cache["model.layers.1.attn"]
    assert runner_kv_caches[3] is kv_cache["draft_model.layers.1.attn"]


def _memory_snapshot(total_gib: int, free_gib: int) -> MemorySnapshot:
    return MemorySnapshot(
        free_memory=free_gib * GiB_bytes,
        total_memory=total_gib * GiB_bytes,
        device="cpu",
        auto_measure=False,
    )


def test_request_memory_charges_external_weights():
    """Externally held weights are charged against the utilization budget;
    the engine is granted only the remainder."""
    cache_config = CacheConfig(gpu_memory_utilization=0.9)
    # 70 GiB of a 100 GiB device is held externally before the worker starts.
    snapshot = _memory_snapshot(total_gib=100, free_gib=30)

    with pytest.raises(ValueError, match="less than desired"):
        request_memory(snapshot, cache_config)

    # 90 GiB budget - 70 GiB external = 20 GiB for the engine.
    assert request_memory(snapshot, cache_config, 70 * GiB_bytes) == 20 * GiB_bytes

    # The external weights alone exceed the utilization budget.
    with pytest.raises(ValueError, match="exceed the desired"):
        request_memory(snapshot, cache_config, 95 * GiB_bytes)

    # Other tenants squeeze free memory below the engine's remainder.
    with pytest.raises(ValueError, match="less than the engine's budget"):
        request_memory(
            _memory_snapshot(total_gib=100, free_gib=10), cache_config, 70 * GiB_bytes
        )
