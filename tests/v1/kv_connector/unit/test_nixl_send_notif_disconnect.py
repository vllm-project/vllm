# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    base_worker,
    pull_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HeartbeatInfo,
    NixlConnectorMetadata,
    RemoteMeta,
    ReqMeta,
)


class _FakeDisconnectError(RuntimeError):
    pass


def _make_pull_worker(monkeypatch, send_notif_side_effect=None):
    monkeypatch.setattr(base_worker, "nixlRemoteDisconnectError", _FakeDisconnectError)
    worker = pull_worker.NixlPullConnectorWorker.__new__(
        pull_worker.NixlPullConnectorWorker
    )
    worker._TRANSFER_MODE = "pull"
    worker._handshake_lock = threading.RLock()
    worker._handshake_futures = {}
    worker._remote_agents = {"engine-a": {(0, 0): "agent-0", (0, 1): "agent-1"}}
    worker._engine_by_address = {("127.0.0.1", 5557): "engine-a"}
    worker._engine_last_active = {}
    worker._engine_clock_offset = {}
    worker._remote_leases = {}
    worker._hb_handshake_notif_only = False
    worker._failed_remote_engines = set()
    worker._disconnected_remote_engines = set()
    worker._invalid_remote_engines = set()
    worker._invalid_engine_backoff = {}
    worker._pending_recv_notifs = {}
    worker._recving_metadata = {}
    worker._recving_transfers = {}
    worker._recv_failures = set()
    worker._done_recving_count = {}
    worker._failed_recv_reqs = queue.Queue()
    worker._remote_registration_generations = {}
    worker._remote_physical_blocks_per_group = {}
    worker.remote_group_ids = {}
    worker.source_ranks = {"engine-a": [[0]]}
    worker.use_host_buffer = False
    worker.tp_rank = 0
    worker._dcp_replicated_groups = set()
    worker._group_dcp_sharded = [False]
    worker.xfer_stats = MagicMock()
    worker.nixl_wrapper = MagicMock()
    if send_notif_side_effect is not None:
        worker.nixl_wrapper.send_notif.side_effect = send_notif_side_effect
    worker._ensure_handshake = MagicMock(return_value=None)
    worker._log_failure = MagicMock()
    worker._record_heartbeat_sent = MagicMock()
    worker._is_remote_read_expired = MagicMock(return_value=False)
    worker._cleanup_remote_engine = MagicMock()
    worker._mark_remote_engine_invalid = MagicMock(
        side_effect=lambda eid, now: worker._invalid_remote_engines.add(eid)
    )
    return worker


def _hb_metadata():
    meta = NixlConnectorMetadata()
    meta.heartbeat_by_engine["engine-a"] = HeartbeatInfo(
        req_ids={"r1"},
        host="127.0.0.1",
        port=5557,
        tp_size=2,
        dcp_size=1,
        pp_size=1,
    )
    return meta


def _req_meta(req_id="remote-1", engine_id="engine-a"):
    return ReqMeta(
        local_block_ids=([0],),
        local_physical_block_ids=([0],),
        tp_size=2,
        remote=RemoteMeta(
            block_ids=([0],),
            host="127.0.0.1",
            port=5557,
            engine_id=engine_id,
            request_id=req_id,
        ),
    )


def test_send_heartbeats_breaks_on_disconnect_and_skips_next_round(monkeypatch):
    worker = _make_pull_worker(
        monkeypatch, send_notif_side_effect=_FakeDisconnectError("peer gone")
    )
    meta = _hb_metadata()

    worker._send_heartbeats(meta)
    assert worker.nixl_wrapper.send_notif.call_count == 1
    assert "engine-a" in worker._failed_remote_engines
    assert "engine-a" in worker._disconnected_remote_engines

    worker._send_heartbeats(meta)
    assert worker.nixl_wrapper.send_notif.call_count == 1


def test_send_heartbeats_non_disconnect_error_continues_other_ranks(monkeypatch):
    worker = _make_pull_worker(
        monkeypatch, send_notif_side_effect=RuntimeError("transient error")
    )
    worker._send_heartbeats(_hb_metadata())

    assert worker.nixl_wrapper.send_notif.call_count == 2
    assert "engine-a" not in worker._disconnected_remote_engines
    assert "engine-a" not in worker._failed_remote_engines


def test_send_pending_recv_notifs_records_disconnect_and_skips_remaining(monkeypatch):
    worker = _make_pull_worker(
        monkeypatch, send_notif_side_effect=_FakeDisconnectError("peer gone")
    )
    worker._pending_recv_notifs["req-1"] = [
        ("agent-0", b"remote-1:1"),
        ("agent-1", b"remote-1:1"),
    ]
    worker._send_pending_recv_notifs("req-1", "engine-a")

    assert worker.nixl_wrapper.send_notif.call_count == 1
    assert worker.xfer_stats.record_failed_notification.call_count == 2
    assert "engine-a" in worker._disconnected_remote_engines
    assert "engine-a" in worker._failed_remote_engines

    # Fallback lookup via _remote_agents also skips already-disconnected engine.
    worker._pending_recv_notifs["req-2"] = [("agent-0", b"remote-2:1")]
    worker._send_pending_recv_notifs("req-2")
    assert worker.nixl_wrapper.send_notif.call_count == 1
    assert worker.xfer_stats.record_failed_notification.call_count == 3


def test_unread_ranks_notif_breaks_on_disconnect(monkeypatch):
    worker = _make_pull_worker(
        monkeypatch, send_notif_side_effect=_FakeDisconnectError("peer gone")
    )
    worker.kv_cache_config = SimpleNamespace(transfer_group_ids=[0])
    worker._read_blocks = MagicMock(return_value=True)
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.dcp_consumer_count.return_value = 1
    worker.source_ranks = {"engine-a": [[]]}
    worker.transfer_topo.get_engine_info.return_value = SimpleNamespace(
        remote_tp_size=2,
        remote_dcp_size=1,
        remote_block_size=16,
        remote_physical_blocks_per_logical=(1,),
    )
    worker._remote_stages = {"engine-a": {0: SimpleNamespace(pp_rank=0)}}
    worker._remote_physical_blocks_per_group = {"engine-a": (1,)}
    worker.remote_group_ids = {"engine-a": (0,)}
    worker._physical_blocks_per_logical_kv_block = (1,)
    worker.block_size = 16
    worker.tp_size = 2
    worker.dcp_size = 1
    worker._group_spec_types = [None]
    worker._dcp_replicated_groups = set()
    worker._group_dcp_sharded = [False]
    worker._logical_to_kernel_block_ids = MagicMock(side_effect=lambda b, _: b)
    worker._apply_prefix_caching = MagicMock(side_effect=lambda **kw: (kw["decode_block_ids"], kw["prefill_block_ids"]))
    worker._read_blocks_for_req("req-1", _req_meta("remote-1"))

    assert worker.nixl_wrapper.send_notif.call_count == 1
    assert "engine-a" in worker._disconnected_remote_engines
    assert worker.xfer_stats.record_failed_notification.call_count == 2

    # Already-disconnected engine skips all remaining unread ranks.
    worker._read_blocks_for_req("req-2", _req_meta("remote-2"))
    assert "req-2" in worker._recv_failures
    assert worker.nixl_wrapper.send_notif.call_count == 1


def test_prefix_hit_notif_records_disconnect_and_same_step_read_fails_fast(monkeypatch):
    worker = _make_pull_worker(
        monkeypatch, send_notif_side_effect=_FakeDisconnectError("peer gone")
    )
    worker.transfer_topo = MagicMock()
    worker._done_recving_count["req-1"] = 0
    worker._push_finished_blocks = {}

    stage = SimpleNamespace(pp_rank=0)
    empty = np.empty(0, dtype=np.int64)
    posted = worker._read_blocks(
        remote_rank=0,
        local_block_descs_ids=empty,
        remote_block_descs_ids=empty,
        dst_engine_id="engine-a",
        request_id="req-1",
        remote_request_id="remote-1",
        expected_consumers=1,
        awaiting_kvs=False,
        stage=stage,
    )
    assert posted is True
    assert worker.nixl_wrapper.send_notif.call_count == 1
    assert "engine-a" in worker._disconnected_remote_engines
    assert "engine-a" in worker._failed_remote_engines

    # Second prefix hit to the same dead engine skips send_notif while still reporting done.
    worker._done_recving_count["req-2"] = 0
    posted2 = worker._read_blocks(
        remote_rank=0,
        local_block_descs_ids=empty,
        remote_block_descs_ids=empty,
        dst_engine_id="engine-a",
        request_id="req-2",
        remote_request_id="remote-2",
        expected_consumers=1,
        awaiting_kvs=False,
        stage=stage,
    )
    assert posted2 is True
    assert worker.nixl_wrapper.send_notif.call_count == 1

    # Same-step _read_blocks_for_req fails fast before any handshake/transfer.
    worker._read_blocks_for_req("req-3", _req_meta("remote-3"))
    assert "req-3" in worker._recv_failures
    assert worker.nixl_wrapper.send_notif.call_count == 1

    # Cleanup promotes disconnected engine to invalid.
    worker._cleanup_remote_engines()
    worker._mark_remote_engine_invalid.assert_called_once()
    assert "engine-a" in worker._invalid_remote_engines
