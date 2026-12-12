# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake store load latency: loads issued at bind (`load_at_bind`) and
early loads at block allocation (`early_load`)."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
    _make_offload_only_output,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_load_req,
    _make_store_recving_thread,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    connector as mooncake_store_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    LoadSpec,
    MooncakeStoreConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (  # noqa: E501
    MooncakeStoreService,
)
from vllm.v1.core.kv_cache_utils import KVCacheBlock

# ----------------------------------------------------------------------------
# early_load_supported
# ----------------------------------------------------------------------------


def _config(extra=None, *, consumer=True, world=1, pp=1, batches=2):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={} if extra is None else extra,
            is_kv_consumer=consumer,
        ),
        parallel_config=SimpleNamespace(world_size=world, pipeline_parallel_size=pp),
        max_concurrent_batches=batches,
    )


@pytest.mark.parametrize(
    ("config", "supported"),
    [
        (_config(), False),
        (_config({"early_load": True}), True),
        (_config({"early_load": "true"}), True),
        (_config({"early_load": True, "load_async": False}), False),
        (_config({"early_load": True}, consumer=False), False),
        (_config({"early_load": True}, world=2), False),
        (_config({"early_load": True}, pp=2), False),
        (_config({"early_load": True}, batches=3), False),
        (MagicMock(), False),
    ],
)
def test_early_loads_need_every_condition(config, supported):
    assert mooncake_store_worker.early_load_supported(config) is supported


# ----------------------------------------------------------------------------
# Worker: issuing
# ----------------------------------------------------------------------------


def _bare_worker(order_loads: bool = False):
    worker = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    worker._capacity_only = False
    worker.load_async = True
    worker._order_loads = order_loads
    worker.store_service = MooncakeStoreService(MagicMock())
    worker._kv_connector_stats_lock = threading.Lock()
    worker.kv_connector_stats = MagicMock()
    return worker


def _load_meta(req_id: str):
    req = _make_load_req(req_id, [b"h0", b"h1"], token_len=32)
    assert req.load_spec is not None
    req.load_spec.token_len = 0
    return req


def test_metadata_loads_are_not_ordered_by_default():
    worker = _bare_worker()
    meta = MooncakeStoreConnectorMetadata(set(), set())
    meta.add_request(_load_meta("a"))
    worker.start_load_kv(meta)
    queued = worker.store_service.load_queue.get_nowait()
    assert queued.load_ready_event is None
    assert queued.load_spec.token_len == 32


def test_ordered_loads_wait_for_an_event_recorded_at_issue(monkeypatch):
    event = MagicMock()
    monkeypatch.setattr(mooncake_store_worker.torch.cuda, "Event", lambda: event)
    worker = _bare_worker(order_loads=True)
    meta = MooncakeStoreConnectorMetadata(set(), set())
    meta.add_request(_load_meta("a"))
    meta.add_request(_load_meta("b"))
    worker.start_load_kv(meta)
    event.record.assert_called_once()
    for _ in range(2):
        assert worker.store_service.load_queue.get_nowait().load_ready_event is event


def test_early_load_is_queued_without_a_gpu_wait():
    worker = _bare_worker(order_loads=True)
    worker._record_kv_connector_operation = MagicMock()
    req = _load_meta("a")
    worker._issue_early_load(req)
    queued = worker.store_service.load_queue.get_nowait()
    assert queued.load_ready_event is None
    assert queued.load_spec.token_len == 32


def test_recv_thread_waits_for_the_ready_event():
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [0]
    thread = _make_store_recving_thread(store)
    req = _make_load_req("a", [b"h0"], token_len=16)
    req.load_ready_event = MagicMock()
    thread._handle_request(req)
    req.load_ready_event.synchronize.assert_called_once()
    assert thread.get_and_clear_failed_requests() == set()


# ----------------------------------------------------------------------------
# Connector: load at bind
# ----------------------------------------------------------------------------


def _bare_connector(load_at_bind: bool):
    connector = object.__new__(mooncake_store_connector.MooncakeStoreConnector)
    connector._connector_metadata = None
    connector.connector_scheduler = None
    connector.connector_worker = MagicMock()
    connector._load_at_bind = load_at_bind
    return connector


def test_load_at_bind_issues_once_per_step():
    connector = _bare_connector(load_at_bind=True)
    worker = connector.connector_worker
    meta = MooncakeStoreConnectorMetadata(set(), set())

    connector.bind_connector_metadata(meta)
    connector.bind_connector_metadata(meta)
    worker.start_load_kv.assert_called_once_with(meta)

    connector.start_load_kv(MagicMock())
    worker.start_load_kv.assert_called_once_with(meta)

    connector.clear_connector_metadata()
    assert connector._loads_issued_for is None


def test_loads_are_issued_at_start_load_kv_by_default():
    connector = _bare_connector(load_at_bind=False)
    worker = connector.connector_worker
    meta = MooncakeStoreConnectorMetadata(set(), set())

    connector.bind_connector_metadata(meta)
    worker.start_load_kv.assert_not_called()
    connector.start_load_kv(MagicMock())
    worker.start_load_kv.assert_called_once_with(meta)


def test_connector_asks_for_settled_allocation_only_with_early_loads():
    connector = _bare_connector(load_at_bind=False)
    assert connector.wants_settled_allocation is False
    connector.connector_scheduler = MagicMock()
    assert connector.wants_settled_allocation is False
    connector.connector_scheduler = SimpleNamespace(wants_settled_allocation=True)
    assert connector.wants_settled_allocation is True


# ----------------------------------------------------------------------------
# Scheduler: early issue
# ----------------------------------------------------------------------------


class _EarlyLoads:
    def __init__(self, accept: bool = True):
        self.accept = accept
        self.sent: list = []

    def send(self, req_meta) -> bool:
        if self.accept:
            self.sent.append(req_meta)
        return self.accept


class _Pool:
    def __init__(self, recent: set[int] = frozenset()):
        self.recent = recent

    def freed_recently(self, block) -> bool:
        return block.block_id in self.recent


def _early_load_scheduler(*, recent=frozenset(), accept=True):
    scheduler = _make_bare_scheduler()
    scheduler.load_async = True
    scheduler._early_loads = _EarlyLoads(accept)
    scheduler._group_pools = {0: _Pool(set(recent))}
    scheduler._group_block_sizes = [16]
    scheduler.load_specs["req-0"] = LoadSpec(
        vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=False
    )
    request = SimpleNamespace(
        request_id="req-0",
        block_hashes=[b"h0", b"h1", b"h2"],
        num_prompt_tokens=48,
    )
    blocks = SimpleNamespace(
        blocks=([KVCacheBlock(block_id=1), KVCacheBlock(block_id=2)],),
        get_block_ids=lambda group_ids: ([1, 2],),
    )
    return scheduler, request, blocks


def test_load_is_issued_early_at_allocation():
    scheduler, request, blocks = _early_load_scheduler()
    assert scheduler.wants_settled_allocation
    scheduler.update_state_after_alloc(request, blocks, 32)

    (sent,) = scheduler._early_loads.sent
    assert sent.req_id == "req-0"
    assert sent.load_spec.can_load
    assert "req-0" not in scheduler.load_specs

    meta = scheduler.build_connector_meta(_make_offload_only_output([]))
    assert not any(r.req_id == "req-0" and r.load_spec for r in meta.requests)


def test_load_into_recently_freed_blocks_goes_with_the_metadata():
    scheduler, request, blocks = _early_load_scheduler(recent={2})
    scheduler.update_state_after_alloc(request, blocks, 32)
    assert scheduler._early_loads.sent == []
    assert scheduler.load_specs["req-0"].can_load


def test_load_goes_with_the_metadata_while_the_worker_is_not_connected():
    scheduler, request, blocks = _early_load_scheduler(accept=False)
    scheduler.update_state_after_alloc(request, blocks, 32)
    assert scheduler.load_specs["req-0"].can_load
    meta = scheduler.build_connector_meta(_make_offload_only_output([]))
    (req_meta,) = [r for r in meta.requests if r.req_id == "req-0"]
    assert req_meta.load_spec is not None and req_meta.load_spec.can_load


def test_settled_allocation_is_off_by_default():
    scheduler = _make_bare_scheduler()
    assert not scheduler.wants_settled_allocation
