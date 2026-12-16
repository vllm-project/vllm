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


def _make_cpu_hisparse_worker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    eager_host_mirror: bool = True,
    shared_host_region: object | None = None,
    staging_ready: bool = False,
    block_size: int = 4,
    width: int = 8,
    num_blocks: int = 4,
):
    """Build a CPU-runnable HiSparseConnectorWorker with tracked events/DMA."""
    sync_events: list[object] = []
    dma_log: list[tuple[int, int, int]] = []

    class _TrackedEvent:
        def __init__(self, *args, **kwargs) -> None:
            self.recorded_on: list[object] = []
            self.ready = True
            self.ready_on_record = True

        def record(self, stream=None) -> None:
            self.recorded_on.append(stream)
            self.ready = self.ready_on_record

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.ready = True
            sync_events.append(self)

    def swap_blocks_batch(src, dst, sizes):
        for src_ptr, dst_ptr, size in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            ctypes.memmove(dst_ptr, src_ptr, size)
            dma_log.append((src_ptr, dst_ptr, size))

    backend = SimpleNamespace(
        swap_blocks_batch=swap_blocks_batch,
        is_current_stream_capturing=lambda: False,
        create_ipc_event=_TrackedEvent,
        export_event=lambda event: event,
        import_event=lambda _device, handle: handle,
    )
    monkeypatch.setattr(worker_module, "get_hisparse_backend", lambda: backend)
    monkeypatch.setattr(torch, "Event", _TrackedEvent)
    monkeypatch.setattr(torch, "Stream", lambda *args, **kwargs: MagicMock())
    compute_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute_stream)
    if shared_host_region is not None:
        tp_group = SimpleNamespace(
            world_size=2,
            cpu_group=None,
            barrier=MagicMock(),
        )
        monkeypatch.setattr(worker_module, "get_tp_group", lambda: tp_group)

        def fake_all_gather(out, obj, group=None):
            out[0] = obj

        monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather)

    # On CPU-only hosts (or macOS), pin_memory=True may fail without CUDA.
    orig_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)

    slot_mapping = torch.zeros(16, dtype=torch.int64)
    request_state_indices = torch.full((1,), -1, dtype=torch.int32)
    runtime = SimpleNamespace(
        is_group_leader=True,
        eager_host_mirror=eager_host_mirror,
        device_group_index=0,
        host_cache=torch.zeros(num_blocks * block_size, width),
        request_state_indices=request_state_indices,
        max_swap_rows=16,
        begin_forward=MagicMock(),
    )
    handle = HiSparseCacheHandle(runtime)
    handle.view = SimpleNamespace(
        block_size=block_size,
        cache=torch.zeros(num_blocks, block_size, width),
    )
    handle.slot_mapping = slot_mapping
    handle.mirror_slot_mapping = slot_mapping

    worker = HiSparseConnectorWorker(
        SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
            num_lookahead_tokens=3,
        ),
        MagicMock(),
    )
    worker.initialize(
        [handle],
        ["layer0"],
        max_num_reqs=1,
        host_num_blocks=num_blocks,
        device=torch.device("cpu"),
        pinned_host_pools=[],
        shared_host_region=shared_host_region,
    )
    worker._invalidate_written_slots = MagicMock()
    for staging in worker._slot_mapping_stagings:
        staging.event.ready_on_record = staging_ready
        staging.event.ready = staging_ready
    return worker, handle, compute_stream, sync_events, dma_log


def test_finish_mirror_phase_defers_sync_and_dma_to_next_step(
    monkeypatch: pytest.MonkeyPatch,
):
    """Decode finish_forward must not block on staging event.synchronize();
    resolution and DMA are deferred to the next step's _finish_previous_step
    using double-buffered slot-mapping staging."""
    block_size, width = 4, 8
    worker, handle, compute_stream, sync_events, dma_log = _make_cpu_hisparse_worker(
        monkeypatch, eager_host_mirror=True, block_size=block_size, width=width
    )
    assert len(worker._slot_mapping_stagings) == 2

    def make_decode_attn(num_tokens: int = 1):
        return {
            "layer0": SimpleNamespace(
                num_actual_tokens=num_tokens,
                num_decode_tokens=num_tokens,
                num_reqs=1,
                max_query_len=num_tokens,
                req_id_per_token=torch.zeros(num_tokens, dtype=torch.int32),
            )
        }

    # Step 0: writes device slot 4 (block 1, offset 0) -> host slot 4.
    handle.slot_mapping[0] = 4
    meta0 = HiSparseConnectorMetadata(
        None,
        (),
        (),
        {
            "req": (
                HiSparseRowMirror(
                    source_starts=(4,),
                    destination_start=4,
                    num_rows=block_size,
                ),
            )
        },
        True,
        {},
    )
    worker.start_step(meta0, None, ["req"], num_tokens=1)
    staging0 = worker._slot_mapping_staging
    assert staging0 is not None
    worker.prepare_forward(make_decode_attn(1))
    handle.view.cache[1, 0] = 1.5
    compute_stream.wait_event.reset_mock()
    worker.finish_forward()

    # Hot decode finish_forward must perform ZERO host syncs and defer DMA,
    # while ordering the compute stream after the staging event so the next
    # step cannot overwrite the persistent GPU slot_mapping before D2H finishes.
    assert sync_events == []
    assert dma_log == []
    assert worker._pending_mirror is not None
    assert worker._pending_mirror.staging is staging0
    compute_stream.wait_event.assert_called_once_with(staging0.event)
    worker._invalidate_written_slots.assert_called_once()

    # Step 1: writes device slot 5 (block 1, offset 1) -> host slot 5.
    handle.slot_mapping[0] = 5
    meta1 = HiSparseConnectorMetadata(
        None,
        (),
        (),
        {
            "req": (
                HiSparseRowMirror(
                    source_starts=(4,),
                    destination_start=4,
                    num_rows=block_size,
                ),
            )
        },
        True,
        {},
    )
    compute_stream.wait_event.reset_mock()
    worker.start_step(meta1, None, ["req"], num_tokens=1)
    staging1 = worker._slot_mapping_staging
    assert staging1 is not None and staging1 is not staging0

    # Step 1's start_step synced step 0's staging event and mirrored row 4.
    assert sync_events == [staging0.event]
    assert len(dma_log) == 1
    torch.testing.assert_close(
        handle.runtime.host_cache[4], torch.full((width,), 1.5)
    )
    torch.testing.assert_close(handle.runtime.host_cache[5], torch.zeros(width))
    # Compute stream waited on step 0's host_write_event before step 1 forward.
    compute_stream.wait_event.assert_called_once()

    worker.prepare_forward(make_decode_attn(1))
    handle.view.cache[1, 1] = 2.5
    worker.finish_forward()
    # Still no sync in finish_forward for step 1.
    assert sync_events == [staging0.event]
    assert len(dma_log) == 1

    # Zero-token step flushes step 1's deferred mirror.
    empty_meta = HiSparseConnectorMetadata(None, (), (), {}, True, {})
    worker.start_step(empty_meta, None, [], num_tokens=0)
    assert sync_events == [staging0.event, staging1.event]
    assert len(dma_log) == 2
    torch.testing.assert_close(
        handle.runtime.host_cache[5], torch.full((width,), 2.5)
    )


def test_finish_mirror_phase_skips_sync_when_host_mirror_not_required(
    monkeypatch: pytest.MonkeyPatch,
):
    """When eager_host_mirror=False on a decode batch, no staging sync runs
    in finish_forward or in the following start_step."""
    worker, handle, _, sync_events, dma_log = _make_cpu_hisparse_worker(
        monkeypatch, eager_host_mirror=False
    )
    handle.slot_mapping[0] = 4
    meta = HiSparseConnectorMetadata(
        None,
        (),
        (),
        {"req": (HiSparseRowMirror(source_starts=(4,), destination_start=4, num_rows=4),)},
        True,
        {},
    )
    worker.start_step(meta, None, ["req"], num_tokens=1)
    worker.prepare_forward(
        {
            "layer0": SimpleNamespace(
                num_actual_tokens=1,
                num_decode_tokens=1,
                num_reqs=1,
                max_query_len=1,
                req_id_per_token=torch.zeros(1, dtype=torch.int32),
            )
        }
    )
    worker.finish_forward()
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (), {}, True, {}),
        None,
        [],
        num_tokens=0,
    )

    assert sync_events == []
    assert dma_log == []


def test_deferred_mirror_with_mtp_rejected_slot_overwrite_safety(
    monkeypatch: pytest.MonkeyPatch,
):
    """When MTP rejects a draft token and the next step rewrites that slot,
    compute_stream waits on the staging event before reusing the persistent GPU
    slot_mapping (even with a delayed D2H copy), step N's deferred mirror
    completes before step N+1's forward overwrites the KV rows, and step N+1's
    deferred mirror updates the host slot with the new KV."""
    block_size, width = 4, 8
    worker, handle, compute_stream, sync_events, dma_log = _make_cpu_hisparse_worker(
        monkeypatch, eager_host_mirror=True, block_size=block_size, width=width
    )

    # Simulate a delayed D2H copy on the staging stream: the copy from the
    # persistent GPU slot_mapping only executes when either compute_stream
    # waits on the staging event or the host synchronizes that event.
    delayed_copies: dict[object, list[tuple[torch.Tensor, int, int, torch.Tensor]]] = {}

    def flush_event(event: object) -> None:
        for dst, start, end, src in delayed_copies.pop(event, ()):
            dst[start:end].copy_(src)

    def delayed_stage(num_tokens: int) -> None:
        state = worker._slot_mapping_staging
        if state is None or not num_tokens:
            return
        start = state.num_tokens
        end = start + num_tokens
        # Keep a live view of handle.slot_mapping[:num_tokens] (not a copy) so
        # overwriting handle.slot_mapping before wait_event/synchronize would
        # corrupt the staged slots (e.g. [6, 7, 6] instead of [4, 5, 6]).
        delayed_copies.setdefault(state.event, []).append(
            (state.slots, start, end, handle.slot_mapping[:num_tokens])
        )
        state.event.record(state.stream)
        state.num_tokens = end
        state.device_group_index = handle.runtime.device_group_index

    monkeypatch.setattr(worker, "_stage_row_mirror_mapping", delayed_stage)
    compute_stream.wait_event.side_effect = flush_event
    for staging in worker._slot_mapping_stagings:
        orig_sync = staging.event.synchronize

        def _sync(ev=staging.event, fn=orig_sync) -> None:
            flush_event(ev)
            fn()

        staging.event.synchronize = _sync

    mirror_meta = HiSparseConnectorMetadata(
        None,
        (),
        (),
        {
            "req": (
                HiSparseRowMirror(
                    source_starts=(4,),
                    destination_start=4,
                    num_rows=block_size,
                ),
            )
        },
        True,
        {},
    )
    verify_attn = {
        "layer0": SimpleNamespace(
            num_actual_tokens=3,
            num_decode_tokens=3,
            num_reqs=1,
            max_query_len=3,
            req_id_per_token=torch.zeros(3, dtype=torch.int32),
        )
    }

    # Step 0 (MTP verify, 3 tokens): writes slots 4, 5, 6 with 1.0.
    handle.slot_mapping[:3] = torch.tensor([4, 5, 6], dtype=torch.int64)
    worker.start_step(mirror_meta, None, ["req"], num_tokens=3)
    worker.prepare_forward(verify_attn)
    handle.view.cache[1, 0:3] = 1.0
    worker.finish_forward()
    assert sync_events == []

    # Simulate compute_slot_mappings() overwriting the persistent GPU
    # slot_mapping buffer on compute_stream BEFORE step 1's start_step().
    handle.slot_mapping[:2] = torch.tensor([6, 7], dtype=torch.int64)
    worker.start_step(mirror_meta, None, ["req"], num_tokens=2)
    # Step 0's mirror must have seen [4, 5, 6] (not [6, 7, 6]) and copied all 3.
    torch.testing.assert_close(
        handle.runtime.host_cache[4:7], torch.ones(3, width)
    )
    worker.prepare_forward(
        {
            "layer0": SimpleNamespace(
                num_actual_tokens=2,
                num_decode_tokens=2,
                num_reqs=1,
                max_query_len=2,
                req_id_per_token=torch.zeros(2, dtype=torch.int32),
            )
        }
    )
    handle.view.cache[1, 2:4] = 2.0
    worker.finish_forward()

    # Step 2 flushes step 1's mirror: slots 4,5 stay 1.0 and slots 6,7 become 2.0.
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (), {}, True, {}),
        None,
        [],
        num_tokens=0,
    )
    torch.testing.assert_close(handle.runtime.host_cache[4:6], torch.ones(2, width))
    torch.testing.assert_close(
        handle.runtime.host_cache[6:8], torch.full((2, width), 2.0)
    )
    assert len(dma_log) == 2


def test_shared_host_pool_submits_mirror_before_finish_forward_returns(
    monkeypatch: pytest.MonkeyPatch,
):
    """With a shared TP host pool, the writer must submit the mirror DMA and
    record host_write_event before finish_forward() returns so a reader rank
    reaching start_step() first waits on the DMA rather than an earlier record."""
    block_size, width = 4, 8
    worker, handle, compute_stream, sync_events, dma_log = _make_cpu_hisparse_worker(
        monkeypatch,
        eager_host_mirror=True,
        shared_host_region=MagicMock(),
        block_size=block_size,
        width=width,
    )
    handle.slot_mapping[0] = 4
    meta = HiSparseConnectorMetadata(
        None,
        (),
        (),
        {
            "req": (
                HiSparseRowMirror(
                    source_starts=(4,),
                    destination_start=4,
                    num_rows=block_size,
                ),
            )
        },
        True,
        {},
    )
    worker.start_step(meta, None, ["req"], num_tokens=1)
    staging0 = worker._slot_mapping_staging
    assert staging0 is not None
    step_host_write_event = worker.host_write_event
    worker.prepare_forward(
        {
            "layer0": SimpleNamespace(
                num_actual_tokens=1,
                num_decode_tokens=1,
                num_reqs=1,
                max_query_len=1,
                req_id_per_token=torch.zeros(1, dtype=torch.int32),
            )
        }
    )
    handle.view.cache[1, 0] = 1.5
    compute_stream.wait_event.reset_mock()
    worker.finish_forward()

    # Mirror was NOT deferred: staging was synced, DMA submitted, and
    # host_write_event recorded on dma_stream before finish_forward returned.
    assert worker._pending_mirror is None
    assert sync_events == [staging0.event]
    assert len(dma_log) == 1
    assert step_host_write_event.recorded_on[-1] is worker.dma_stream
    compute_stream.wait_event.assert_called_once_with(step_host_write_event)
    torch.testing.assert_close(
        handle.runtime.host_cache[4], torch.full((width,), 1.5)
    )


def test_finish_mirror_phase_submits_immediately_when_staging_ready(
    monkeypatch: pytest.MonkeyPatch,
):
    """On a private host pool, when state.event.query() is already True at
    finish_forward(), resolve and submit DMA immediately with zero host sync
    so CPU resolve/enqueue work stays off start_step(N+1)'s critical path."""
    block_size, width = 4, 8
    worker, handle, compute_stream, sync_events, dma_log = _make_cpu_hisparse_worker(
        monkeypatch,
        eager_host_mirror=True,
        staging_ready=True,
        block_size=block_size,
        width=width,
    )
    handle.slot_mapping[0] = 4
    meta = HiSparseConnectorMetadata(
        None,
        (),
        (),
        {
            "req": (
                HiSparseRowMirror(
                    source_starts=(4,),
                    destination_start=4,
                    num_rows=block_size,
                ),
            )
        },
        True,
        {},
    )
    worker.start_step(meta, None, ["req"], num_tokens=1)
    step_host_write_event = worker.host_write_event
    worker.prepare_forward(
        {
            "layer0": SimpleNamespace(
                num_actual_tokens=1,
                num_decode_tokens=1,
                num_reqs=1,
                max_query_len=1,
                req_id_per_token=torch.zeros(1, dtype=torch.int32),
            )
        }
    )
    handle.view.cache[1, 0] = 1.5
    compute_stream.wait_event.reset_mock()
    worker.finish_forward()

    # Staging was already complete: resolved & submitted immediately without
    # synchronize(), no _pending_mirror left, and no redundant staging wait.
    assert worker._pending_mirror is None
    assert sync_events == []
    assert len(dma_log) == 1
    compute_stream.wait_event.assert_called_once_with(step_host_write_event)
    torch.testing.assert_close(
        handle.runtime.host_cache[4], torch.full((width,), 1.5)
    )

    # Next start_step has zero deferred mirror work.
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (), {}, True, {}),
        None,
        [],
        num_tokens=0,
    )
    assert sync_events == []
    assert len(dma_log) == 1
