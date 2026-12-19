# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import (
    worker as worker_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
    HiSparseConnectorMetadata,
    HiSparseConnectorScheduler,
    HiSparseConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.hisparse import runtime as runtime_module
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    update_hisparse_residency,
)
from vllm.v1.hisparse.types import (
    HiSparsePageTransfer,
    HiSparseResidencyUpdate,
    HiSparseRowMirror,
    HiSparseTransferCommand,
)
from vllm.v1.metrics.stats import KVCacheEvictionEvent
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector


@pytest.mark.parametrize("nested", [False, True])
def test_cache_manager_binding_preserves_hisparse_and_legacy_pool_hooks(
    nested, monkeypatch: pytest.MonkeyPatch
):
    """Composite binding must reach HiSparse and existing pool-only connectors."""
    hisparse = object.__new__(HiSparseConnector)
    hisparse._role = KVConnectorRole.SCHEDULER
    hisparse._vllm_config = SimpleNamespace(num_reprefillable_tokens=0)
    hisparse.connector_scheduler = HiSparseConnectorScheduler(async_speculative=False)
    legacy = object.__new__(ExampleConnector)
    monkeypatch.setattr(legacy, "bind_gpu_block_pool", MagicMock())
    connector = object.__new__(MultiConnector)
    connector._connectors = [hisparse, legacy]
    if nested:
        parent = object.__new__(MultiConnector)
        parent._connectors = [connector]
        connector = parent
    from tests.v1.core.test_prefix_caching import make_hisparse_kv_cache_manager

    manager = make_hisparse_kv_cache_manager(16, 16)

    connector.bind_kv_cache_manager(manager)

    assert hisparse.connector_scheduler.coordinator is get_hisparse_coordinator(manager)
    assert isinstance(legacy.bind_gpu_block_pool, MagicMock)
    legacy.bind_gpu_block_pool.assert_called_once_with(manager.block_pool)


@pytest.mark.parametrize(("use_mla", "layout"), [(True, "BLHNC"), (False, "BLNHC")])
def test_hisparse_requires_block_outermost_device_layout(use_mla, layout):
    config = MagicMock()
    config.model_config.use_mla = use_mla
    assert HiSparseConnector.get_required_kvcache_layout(config) == layout


@pytest.mark.parametrize(("use_mla", "layout"), [(True, "BLHNC"), (False, "BLNHC")])
def test_offloading_matches_hisparse_layout(use_mla, layout):
    """OffloadingConnector must request the same layout as HiSparseConnector,
    or a MultiConnector combining both fails with a layout mismatch."""
    config = MagicMock()
    config.model_config.use_mla = use_mla
    config.attention_config.hisparse_config = object()
    assert OffloadingConnector.get_required_kvcache_layout(config) == layout
    assert HiSparseConnector.get_required_kvcache_layout(config) == layout


def test_scheduler_stats_report_host_pool_usage():
    """The scheduler-side stats sample the coordinator's host pool level."""
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)

    manager = make_hisparse_kv_cache_manager(32, host_num_blocks=8)
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(get_hisparse_coordinator(manager))
    coordinator = scheduler.coordinator
    assert coordinator is not None
    assert coordinator.host_manager is not None

    stats = scheduler.get_kv_connector_stats()
    assert stats is not None
    assert stats.data["host_cache_usage_perc"] == [0.0]
    assert stats.data["pending_page_transfers"] == [0]

    request = make_request(
        "request", list(range(4 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert manager.allocate_slots(request, num_new_tokens=64) is not None
    host_blocks = coordinator.host_manager.req_to_blocks[request.request_id]
    num_used = sum(not block.is_null for block in host_blocks)

    # The pool reserves the null block, so 8 configured blocks yield 7 usable.
    expected = pytest.approx(num_used / 7)
    assert 0 < num_used <= 7
    for _ in range(2):
        stats = scheduler.get_kv_connector_stats()
        assert stats is not None
        assert stats.data["host_cache_usage_perc"] == [expected]


def test_hisparse_host_residency_reported_as_hisparse_metrics():
    """Host blocks sample into HiSparse's own residency metrics."""
    from tests.v1.core.test_prefix_caching import (
        make_hisparse_kv_cache_config,
        make_kv_cache_manager,
    )
    from tests.v1.core.utils import create_requests

    collector = KVCacheMetricsCollector(sample_rate=1.0)
    manager = make_kv_cache_manager(
        make_hisparse_kv_cache_config(2, 2),
        max_model_len=128,
        enable_caching=True,
        hash_block_size=16,
        metrics_collector=collector,
    )
    coordinator = get_hisparse_coordinator(manager)
    assert coordinator.host_manager is not None
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(coordinator)
    device = manager.block_pool
    host = coordinator.host_manager.block_pool
    request = create_requests(1, num_tokens=16)[0]
    for pool, birth in ((device, 1), (host, 2)):
        with patch("time.monotonic_ns", return_value=birth * 10**9):
            block = pool.get_new_blocks(1)[0]
            assert block.block_id == 1
            pool.cache_full_blocks(request, [block], 0, 1, 16, 0)
    with patch("time.monotonic_ns", return_value=4_000_000_000):
        host.free_blocks([host.blocks[1]])
        host.evict_blocks({1})
    with patch("time.monotonic_ns", return_value=6_000_000_000):
        device.evict_blocks({1})

    assert collector.drain_events() == [KVCacheEvictionEvent(5.0, 5.0, ())]
    stats = scheduler.get_kv_connector_stats()
    assert stats is not None
    assert stats.data["host_block_lifetime_seconds"] == [2.0]
    assert stats.data["host_block_idle_before_evict_seconds"] == [2.0]


def test_no_forward_enqueues_deferred_hisparse_transfers(
    monkeypatch: pytest.MonkeyPatch,
):
    """A zero-token step must still enqueue deferred post-forward transfers."""
    connector = object.__new__(ActiveKVConnector)
    connector._disabled = False
    connector._polls = False
    monkeypatch.setattr(connector, "pre_forward", MagicMock())
    monkeypatch.setattr(connector, "finish_forward", MagicMock())
    monkeypatch.setattr(connector, "post_forward", MagicMock(return_value=None))

    scheduler_output = SimpleNamespace(finished_req_ids=set())
    connector.no_forward(scheduler_output)

    assert isinstance(connector.pre_forward, MagicMock)
    assert isinstance(connector.finish_forward, MagicMock)
    connector.pre_forward.assert_called_once_with(scheduler_output)
    connector.finish_forward.assert_called_once_with()


@pytest.mark.parametrize("microbatched", [False, True])
def test_full_graph_step_prepares_host_mirror_outside_model(
    monkeypatch: pytest.MonkeyPatch, microbatched: bool
):
    """Graph replay must restore host-mirror state cleared at step start.

    A DBO step has no step-wide metadata and must give the same whole-step view.
    """
    runtime = SimpleNamespace(
        is_group_leader=True,
        eager_host_mirror=True,
        begin_forward=MagicMock(),
    )
    handle = HiSparseCacheHandle(runtime)
    handle.mirror_slot_mapping = torch.tensor([4, 5])
    worker = object.__new__(HiSparseConnectorWorker)
    worker.cache_handles = [handle]
    worker._group_leaders = (("layer", handle),)
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    worker._draft_layers = ()
    worker.is_host_writer = True
    worker._block_row_offsets = torch.arange(1)
    monkeypatch.setattr(worker, "_enqueue_row_dma", MagicMock())
    monkeypatch.setattr(worker, "_invalidate_written_slots", MagicMock(), raising=False)
    monkeypatch.setattr(
        worker,
        "start_step",
        MagicMock(
            side_effect=lambda *_args, **_kwargs: worker._clear_forward_mirror_state()
        ),
    )

    connector = object.__new__(HiSparseConnector)
    connector.connector_worker = worker
    monkeypatch.setattr(
        connector,
        "_get_connector_metadata",
        MagicMock(return_value=HiSparseConnectorMetadata(None, (), (), {}, True, {})),
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=2,
        num_reqs=2,
        max_query_len=1,
        req_id_per_token=torch.tensor([0, 1], dtype=torch.int32),
    )

    connector.start_load_kv(
        SimpleNamespace(),
        request_state_indices=None,
        request_ids=["a", "b"],
        num_tokens=2,
        attn_metadata=None if microbatched else {"layer": attn_metadata},
    )

    worker._enqueue_host_mirror()

    assert handle.forward.decode_batch
    assert isinstance(worker._enqueue_row_dma, MagicMock)
    worker._enqueue_row_dma.assert_called_once_with((0,), ready_event=None)
    assert isinstance(worker._invalidate_written_slots, MagicMock)
    worker._invalidate_written_slots.assert_called_once()
    assert worker._invalidate_written_slots.call_args.args[0] == [runtime]
    req_id_per_token = worker._invalidate_written_slots.call_args.args[2]
    assert req_id_per_token.dtype == torch.int32
    assert req_id_per_token.tolist() == [0, 1]


def test_microbatches_keep_their_own_forward_state(monkeypatch: pytest.MonkeyPatch):
    """DBO interleaves microbatches layer by layer over one cache handle."""
    runtime = SimpleNamespace(
        is_group_leader=True,
        eager_host_mirror=False,
        begin_forward=MagicMock(),
        max_num_reqs=4,
        max_swap_rows=4,
    )
    handle = HiSparseCacheHandle(runtime)
    handle.view = SimpleNamespace(cache=None)
    handle.slot_mapping = torch.arange(10, 14)
    monkeypatch.setattr(
        ubatching,
        "_CURRENT_CONTEXTS",
        [
            SimpleNamespace(id=0, token_offset=0, request_offset=0),
            SimpleNamespace(id=1, token_offset=3, request_offset=3),
        ],
    )

    def run_as(ubatch_id: int) -> None:
        monkeypatch.setitem(
            ubatching._THREAD_ID_TO_CONTEXT, threading.get_ident(), ubatch_id
        )

    for ubatch_id, num_tokens in ((0, 3), (1, 1)):
        run_as(ubatch_id)
        handle.prepare_group_for_batch(
            SimpleNamespace(
                num_actual_tokens=num_tokens,
                num_decode_tokens=num_tokens,
                num_reqs=num_tokens,
                max_query_len=1,
                req_id_per_token=torch.arange(num_tokens),
            )
        )

    # Each microbatch writes its own rows of the parent batch's slot mapping.
    run_as(0)
    assert handle.write_target(4, 4)[1].tolist() == [10, 11, 12]
    run_as(1)
    assert handle.write_target(4, 4)[1].tolist() == [13]
    # The step thread keeps the whole step's state.
    monkeypatch.delitem(ubatching._THREAD_ID_TO_CONTEXT, threading.get_ident())
    assert handle.forward.num_actual_tokens == 0
    # Clearing from the step thread drops every microbatch's state.
    handle.clear_forward_state()
    run_as(1)
    assert handle.forward.num_actual_tokens == 0


class _FakeEvent:
    log: list[tuple[str, object]] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    def record(self, stream=None) -> None:
        self.log.append(("event", self))

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


@pytest.mark.xfail(
    strict=True,
    reason="The worker stub lacks max_swap_rows, and ROCm rejects the real "
    "HiSparse backend (#64240); no fix for the stub yet",
)
@pytest.mark.parametrize("cg_mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_draft_layer_rows_mirrored_after_drafter(monkeypatch, cg_mode):
    """Draft-layer host rows must hold the drafter's writes before page release.

    The drafter writes its layers' rows after the target forward. Mirroring
    them at the end of the target forward (the only mirror a FULL graph gets)
    leaves pre-draft rows on the host, and the page is still reported host-synced.
    """
    block_size, width = 4, 8
    device_block, host_block, transfer_id = 2, 1, 7
    log: list[tuple[str, object]] = []
    _FakeEvent.log = log

    def swap_blocks_batch(src, dst, sizes):
        for src_ptr, dst_ptr, size in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            ctypes.memmove(dst_ptr, src_ptr, size)
            log.append(("dma", dst_ptr))

    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch, "Stream", lambda *args, **kwargs: MagicMock())
    compute_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute_stream)
    monkeypatch.setattr(
        runtime_module,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=cg_mode),
    )

    slots = torch.arange(block_size) + device_block * block_size
    request_state_indices = torch.full((1,), -1, dtype=torch.int32)
    handles = []
    for draft_layer in (False, True):
        runtime = SimpleNamespace(
            is_group_leader=True,
            eager_host_mirror=True,
            device_group_index=0,
            host_cache=torch.zeros(4 * block_size, width),
            request_state_indices=request_state_indices,
            begin_forward=MagicMock(),
        )
        handle = HiSparseCacheHandle(runtime)
        handle.view = SimpleNamespace(
            block_size=block_size, cache=torch.zeros(4, block_size, width)
        )
        handle.slot_mapping = slots
        handle.mirror_slot_mapping = slots
        handle.draft_layer = draft_layer
        handles.append(handle)
    target, draft = handles
    # Rows the draft layer held before this step's drafter ran.
    assert draft.view is not None
    draft.view.cache[device_block] = -1.0

    worker = HiSparseConnectorWorker(
        SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
            num_lookahead_tokens=3,
        ),
        MagicMock(),
    )
    monkeypatch.setattr(worker.backend, "swap_blocks_batch", swap_blocks_batch)
    worker.initialize(
        handles,
        ["target", "draft"],
        max_num_reqs=1,
        host_num_blocks=4,
        device=torch.device("cpu"),
        pinned_host_pools=[],
    )
    worker._invalidate_written_slots = MagicMock()
    connector = object.__new__(HiSparseConnector)
    connector.connector_worker = worker
    monkeypatch.setattr(
        connector,
        "_get_connector_metadata",
        MagicMock(
            return_value=HiSparseConnectorMetadata(
                HiSparseTransferCommand(
                    [
                        HiSparsePageTransfer(
                            transfer_id=transfer_id,
                            host_block_id=host_block,
                            device_block_ids=(device_block,),
                        )
                    ]
                ),
                (),
                (),
                {
                    "req": (
                        HiSparseRowMirror(
                            source_starts=(device_block * block_size,),
                            destination_start=host_block * block_size,
                            num_rows=block_size,
                        ),
                    )
                },
                True,
                {},
            )
        ),
    )
    # A verification step: four query tokens of one request fill the page.
    attn_metadata = SimpleNamespace(
        num_actual_tokens=block_size,
        num_decode_tokens=0,
        num_reqs=1,
        max_query_len=block_size,
        req_id_per_token=torch.zeros(block_size, dtype=torch.int32),
    )

    connector.start_load_kv(
        SimpleNamespace(),
        request_state_indices=None,
        request_ids=["req"],
        num_tokens=block_size,
        attn_metadata={"target": attn_metadata, "draft": attn_metadata},
    )
    assert target.view is not None
    target.view.cache[device_block] = 1.0
    if cg_mode != CUDAGraphMode.FULL:
        target.finish_kv_update()
    connector.finish_forward()
    enqueued_before_draft = list(worker._enqueued_transfer_ids)

    # The drafter writes the draft layer's rows for the same positions.
    if cg_mode != CUDAGraphMode.FULL:
        draft.prepare_group_for_batch(attn_metadata)
    draft.view.cache[device_block] = 2.0
    if cg_mode != CUDAGraphMode.FULL:
        draft.finish_kv_update()
    # The next step's start mirrors the drafter's rows, then hands the page over.
    compute_stream.wait_event.reset_mock()
    assert isinstance(connector._get_connector_metadata, MagicMock)
    connector._get_connector_metadata.return_value = HiSparseConnectorMetadata(
        None, (), (), {}, True, {}
    )
    connector.start_load_kv(
        SimpleNamespace(),
        request_state_indices=None,
        request_ids=[],
        num_tokens=0,
        attn_metadata={},
    )
    ((completion_event, _),) = worker._pending_transfer_events
    worker_meta = connector.build_connector_worker_meta()

    host_rows = slice(host_block * block_size, (host_block + 1) * block_size)
    torch.testing.assert_close(target.runtime.host_cache[host_rows], torch.ones(4, 8))
    torch.testing.assert_close(
        draft.runtime.host_cache[host_rows], torch.full((4, 8), 2.0)
    )
    draft_host = draft.runtime.host_cache
    draft_host_range = range(
        draft_host.data_ptr(),
        draft_host.data_ptr() + draft_host.numel() * draft_host.element_size(),
    )
    draft_copies = [
        index
        for index, (kind, ptr) in enumerate(log)
        if kind == "dma" and ptr in draft_host_range
    ]
    # One draft-layer copy, and the page is not handed back before it.
    assert len(draft_copies) == 1
    assert enqueued_before_draft == []
    assert log.index(("event", completion_event)) > draft_copies[0]
    # The next forward waits for the draft copy: the scheduler may already
    # have handed the blocks it reads and writes to another request.
    draft_copy_event = next(
        entry[1] for entry in log[draft_copies[0] :] if entry[0] == "event"
    )
    assert compute_stream.wait_event.call_args_list[0].args == (draft_copy_event,)
    assert isinstance(worker_meta, HiSparseConnectorWorkerMetadata)
    assert worker_meta.enqueued_transfer_counts == {transfer_id: 1}
    assert worker_meta.completed_transfer_counts == {transfer_id: 1}


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("num_tokens", [0, 4])
def test_zero_token_step_holds_tp_ranks_after_host_write_wait(
    monkeypatch, shared, num_tokens
):
    """Steps without tokens hold every TP rank after its shared event wait."""
    calls: list[tuple[str, object]] = []
    compute_stream = MagicMock()
    compute_stream.wait_event.side_effect = lambda event: calls.append(("wait", event))
    tp_group = MagicMock()
    tp_group.barrier.side_effect = lambda: calls.append(("barrier", None))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute_stream)
    monkeypatch.setattr(worker_module, "get_tp_group", lambda: tp_group)

    worker = object.__new__(HiSparseConnectorWorker)
    worker.shared_host_region = MagicMock() if shared else None
    worker.host_write_events = (MagicMock(), MagicMock())
    worker.host_write_event = worker.host_write_events[1]
    worker._next_host_write_event = 0
    worker._slot_mapping_staging = None
    worker.cache_handles = []
    worker._pending_invalid_block_ids = []
    for name in (
        "_stage_row_mirror_mapping",
        "_finish_previous_step",
        "_release_completed_dma_descriptors",
        "_set_row_mirrors",
        "_clear_forward_mirror_state",
        "_copy_host_blocks",
        "_restore_pages",
        "_submit_transfers",
    ):
        setattr(worker, name, MagicMock())

    worker.start_step(
        HiSparseConnectorMetadata(None, (), (), {}, True, {}),
        None,
        [],
        num_tokens=num_tokens,
    )

    expected = [("wait", worker.host_write_events[1])]
    if shared and not num_tokens:
        expected.append(("barrier", None))
    assert calls == expected


def test_scheduled_prefix_hit_publishes_revived_copies():
    """Copies revived after scheduling reach the worker as a residency update,
    leaving the block-table row the scheduler output carries untouched."""
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        _allocate_scheduled,
        _publish_hisparse_pages,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, original, num_new_tokens=len(tokens))
    _publish_hisparse_pages(manager)
    copy_ids = [block.block_id for block in manager.get_blocks("original").blocks[2]]
    manager.free(original)

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(resumed)
    num_new_tokens = len(tokens) - num_computed
    assert manager.allocate_slots(
        resumed,
        num_new_tokens=num_new_tokens,
        num_new_computed_tokens=num_computed,
        new_computed_blocks=computed,
    )
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(get_hisparse_coordinator(manager))
    scheduler.requests[resumed.request_id] = resumed
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=resumed.request_id,
                num_computed_tokens=num_computed,
                block_ids=manager.get_block_ids(resumed.request_id),
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], num_computed_tokens=[], new_block_ids=[]
        ),
        num_scheduled_tokens={resumed.request_id: num_new_tokens},
    )

    core_row = list(scheduler_output.scheduled_new_reqs[0].block_ids[2])

    metadata = scheduler.build_connector_meta(scheduler_output)

    update = metadata.residency_updates[resumed.request_id]
    assert update.pages == [0, 1, 2, 3]
    assert update.block_ids[0][:3] == copy_ids[:3]
    assert manager.get_block_ids(resumed.request_id)[2] == core_row
    assert core_row[:3] == [0, 0, 0]


@pytest.mark.cpu_test
def test_hisparse_late_prefix_hit_tracks_only_allocated_blocks():
    """A late prefix hit must preserve the shared host pages' epochs."""
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    init_none_hash(sha256)
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    coordinator = get_hisparse_coordinator(manager)
    scheduler = HiSparseConnectorScheduler(
        async_speculative=False,
        layer_lru=True,
    )
    scheduler.bind_coordinator(coordinator)

    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))

    def schedule(request, num_computed_tokens):
        scheduler.requests[request.request_id] = request
        request.num_computed_tokens = num_computed_tokens
        output = SchedulerOutput.make_empty()
        output.scheduled_new_reqs.append(
            NewRequestData.from_request(
                request,
                manager.get_block_ids(request.request_id),
                tokens,
            )
        )
        num_new_tokens = len(tokens) - num_computed_tokens
        output.num_scheduled_tokens = {request.request_id: num_new_tokens}
        output.total_num_scheduled_tokens = num_new_tokens
        return scheduler.build_connector_meta(output)

    # A allocates four host pages.
    a = make_request("a", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert manager.allocate_slots(a, num_new_tokens=len(tokens))

    first = schedule(a, 0)
    assert len(first.host_block_ids) == 4
    assert set(first.allocated_host_block_ids) == set(first.host_block_ids)

    # Complete the transfers so the prefix becomes available to B.
    if first.command is not None:
        counts = {transfer.transfer_id: 1 for transfer in first.command.page_transfers}
        coordinator.update_transfers(counts, counts)

    # B joins one step later and reuses three host pages.
    b = make_request("b", tokens, HISPARSE_BLOCK_SIZE, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(b)
    assert num_computed == 3 * HISPARSE_BLOCK_SIZE

    assert manager.allocate_slots(
        b,
        num_new_tokens=len(tokens) - num_computed,
        num_new_computed_tokens=num_computed,
        new_computed_blocks=blocks,
    )

    second = schedule(b, num_computed)

    shared = set(first.host_block_ids) & set(second.host_block_ids)
    allocated = set(second.allocated_host_block_ids)

    assert len(shared) == 3
    assert len(allocated) == 1
    assert shared.isdisjoint(allocated)
    assert allocated == set(second.host_block_ids) - shared


def test_residency_updates_persist_by_state_row():
    """Updates name requests by batch row but are stored by state row.

    An update for a lost page and an appended page must leave the other pages
    and the other request's row intact across steps that reorder the batch.
    """
    table = torch.zeros((2, 4, 4), dtype=torch.int32)
    update_hisparse_residency(
        table,
        {
            "a": HiSparseResidencyUpdate([0, 1, 2], ([1, 2, 3], [11, 12, 13])),
            "b": HiSparseResidencyUpdate([0, 1], ([4, 5], [14, 15])),
        },
        ["a", "b"],
        torch.tensor([2, 0], dtype=torch.int32),
    )
    update_hisparse_residency(
        table,
        {"a": HiSparseResidencyUpdate([1, 3], ([0, 6], [0, 16]))},
        ["b", "a"],
        torch.tensor([0, 2], dtype=torch.int32),
    )

    assert table[0, [0, 2]].tolist() == [[4, 5, 0, 0], [1, 0, 3, 6]]
    assert table[1, [0, 2]].tolist() == [[14, 15, 0, 0], [11, 0, 13, 16]]
