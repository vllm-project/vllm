# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for NixlPushConnector (scheduler + worker).

These tests cover the end-to-end mechanics of the push design without
requiring a real NIXL agent or network:

* Scheduler stages D registrations on `update_state_after_alloc` and
  P finished blocks on `request_finished`.
* `build_connector_meta` drains them onto
  `meta.push_registrations` / `meta.push_finished_blocks`.
* `has_pending_push_work` reports True/False over the lifecycle.
* `update_connector_output` clears state on `finished_sending` and
  `finished_recving`.
* The worker matches D registrations against P finished blocks (both
  scenario directions) and forwards non-PUSH_REG NIXL notifs to the main
  thread's `_get_new_notifs`.
* `get_transfer_results` enqueues evictions for the writer.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest

from vllm.distributed.kv_transfer.kv_connector.utils import (
    KVOutputAggregator,
    TransferTopology,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlPushConnector,
    push_scheduler,
    push_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_ABORT_NOTIF_PREFIX,
    PUSH_REG_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.validation import (
    validate_push_block_sizes,
    validate_remote_agent_handshake,
    validate_remote_parallel_config,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    expand_strided_descs,
    make_nixl_pcp_producer,
    make_nixl_push_scheduler,
    pair_groups,
    pair_locals,
    pair_remotes,
    region_pairs_by_index,
    remote_stage,
)


def _recv_engine_id(worker, request_id: str) -> str:
    meta = worker._recving_metadata[request_id]
    assert meta is not None and meta.remote is not None
    return meta.remote.engine_id


# ----------------------------------------------------------------- #
#  Helpers / fakes                                                   #
# ----------------------------------------------------------------- #


def _make_request(
    *,
    request_id: str,
    is_d_side: bool = True,
    remote_engine_id: str = "prefill-engine",
    remote_request_id: str | None = None,
    remote_host: str = "10.0.0.1",
    remote_port: int = 5601,
    tp_size: int = 1,
    finished: bool = True,
    transfer_id: str | None = "xfer-0",
) -> MagicMock:
    """Build a minimal Request mock used by request_finished."""
    from vllm.v1.request import RequestStatus

    req = MagicMock()
    req.request_id = request_id
    req.num_computed_tokens = 64

    if is_d_side:
        # D-side request: do_remote_prefill=True -> prefill on a remote P.
        params: dict[str, Any] = {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_engine_id": remote_engine_id,
            "remote_request_id": remote_request_id or f"prefill-{request_id}",
            "remote_host": remote_host,
            "remote_port": remote_port,
            "tp_size": tp_size,
        }
    else:
        # P-side request: do_remote_decode=True (we are the prefiller).
        params = {
            "do_remote_prefill": False,
            "do_remote_decode": True,
        }
    if transfer_id is not None:
        params["transfer_id"] = transfer_id
    req.kv_transfer_params = params
    req.status = (
        RequestStatus.FINISHED_LENGTH_CAPPED if finished else RequestStatus.RUNNING
    )
    return req


class _BlocksMock:
    """Minimal stand-in for `KVCacheBlocks` used in update_state_after_alloc."""

    def __init__(self, block_ids: tuple[list[int], ...]):
        self._block_ids = block_ids

    def get_unhashed_block_ids_all_groups(self) -> tuple[list[int], ...]:
        return self._block_ids


def _stub_sw_clipping(scheduler) -> None:
    """Make `get_exchange_clipped_blocks` a passthrough so tests don't
    need the full sliding-window machinery."""
    scheduler.get_exchange_clipped_blocks = lambda block_ids, clip_ssm=True: block_ids


# ----------------------------------------------------------------- #
#  Scheduler-side tests                                              #
# ----------------------------------------------------------------- #


class TestPushScheduler:
    def test_p_side_mamba_truncates_before_cache_lookup(self):
        """Push mode normalizes P-side Mamba requests before cache lookup."""
        sched = make_nixl_push_scheduler(has_mamba=True)
        request = create_request(num_tokens=10, do_remote_decode=True)
        original_len = len(request.prompt_token_ids)

        sched.on_new_request(request)

        assert len(request.prompt_token_ids) == original_len - 1
        assert request.kv_transfer_params is not None
        assert request.kv_transfer_params["_p_side_truncated"] is True

        assert sched.get_num_new_matched_tokens(request, 0) == (0, False)
        assert request.num_prompt_tokens == original_len - 1

    def test_d_side_update_state_after_alloc_stages_registration(self):
        """D scheduler stashes registration data + arms watchdog deadline."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        request = _make_request(request_id="req-d-1")
        blocks = _BlocksMock(block_ids=([10, 11, 12],))

        sched.update_state_after_alloc(request, blocks, num_external_tokens=48)

        assert request.request_id in sched._push_pending_registrations
        reg = sched._push_pending_registrations[request.request_id]
        # ``request_id`` is D's own vLLM request id; plus our own (D) coords.
        assert reg["request_id"] == request.request_id
        assert reg["decode_engine_id"] == sched.engine_id
        assert reg["decode_host"] == sched.side_channel_host
        assert reg["decode_port"] == sched.side_channel_port
        assert reg["local_block_ids"] == ([10, 11, 12],)
        assert reg["remote_engine_id"] == "prefill-engine"

        # Watchdog deadline set in the future.
        deadline = sched._push_registration_deadlines[request.request_id]
        assert deadline > time.perf_counter()
        # do_remote_prefill flipped off so the request isn't reprocessed.
        assert request.kv_transfer_params["do_remote_prefill"] is False
        # Tracked as awaiting a recv.
        assert request.request_id in sched._reqs_need_recv

    def test_d_side_without_transfer_id_prefills_locally(self):
        # Given
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)
        request = _make_request(request_id="req-d-1", transfer_id=None)
        request.prompt_token_ids = list(range(64))
        sched.on_new_request(request)

        # When
        matched = sched.get_num_new_matched_tokens(request, 0)
        heartbeats = dict(sched._heartbeat_req_engine)
        sched.update_state_after_alloc(request, _BlocksMock(([1],)), 0)
        sched.request_finished(request, ([1],))

        # Then
        assert matched == (0, False)
        assert heartbeats == {}
        assert sched._push_pending_registrations == {}
        assert sched._reqs_need_recv == {}

    def test_p_side_without_transfer_id_frees_blocks(self):
        # Given
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)
        request = _make_request(request_id="req-p-1", is_d_side=False, transfer_id=None)

        # When
        result = sched.request_finished(request, ([4, 5],))

        # Then
        assert result == (False, None)
        assert sched._newly_finished_push_blocks == {}
        assert sched._reqs_not_processed == {"req-p-1"}

    def test_p_side_request_finished_stages_blocks(self):
        """P scheduler pushes blocks into both _finished_request_blocks (lease)
        and _newly_finished_push_blocks (metadata for next step)."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        request = _make_request(request_id="req-p-1", is_d_side=False)
        block_ids = ([20, 21, 22, 23],)

        delay, ret_params = sched.request_finished(request, block_ids)

        assert delay is True
        assert ret_params is not None
        assert ret_params["do_remote_prefill"] is True
        assert ret_params["do_remote_decode"] is False
        assert request.request_id in sched._finished_request_blocks
        assert request.request_id in sched._newly_finished_push_blocks
        assert request.request_id in sched._reqs_need_send  # lease armed

    def test_build_connector_meta_drains_both_sides(self):
        """meta.push_registrations and meta.push_finished_blocks are filled
        from the staging dicts and the staging dicts are cleared."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        # Stage one D registration and one P finished entry.
        d_req = _make_request(request_id="req-d-9", transfer_id="xfer-9")
        sched.update_state_after_alloc(
            d_req, _BlocksMock(([1, 2, 3],)), num_external_tokens=48
        )
        p_req = _make_request(
            request_id="req-p-9", is_d_side=False, transfer_id="xfer-9"
        )
        sched.request_finished(p_req, ([4, 5, 6],))

        scheduler_output = MagicMock()
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = MagicMock(
            req_ids=[], resumed_req_ids=set()
        )
        scheduler_output.kv_checksums_to_send = None

        # Patch parent build_connector_meta so we don't have to set up
        # all the base scheduler plumbing.
        with patch.object(
            sched.__class__.__mro__[1],
            "build_connector_meta",
            return_value=NixlConnectorMetadata(),
        ):
            meta = sched.build_connector_meta(scheduler_output)

        assert isinstance(meta, NixlConnectorMetadata)
        assert meta.push_registrations["req-d-9"]["transfer_id"] == "xfer-9"
        assert meta.push_finished_blocks == {"req-p-9": (([4, 5, 6],), "xfer-9")}
        # Staging dicts cleared.
        assert sched._push_pending_registrations == {}
        assert sched._newly_finished_push_blocks == {}
        assert meta.push_finished_kv_checksums == {}
        # Lease bookkeeping kept until the WRITE completes.
        assert "req-p-9" in sched._finished_request_blocks

    def test_has_pending_push_work_lifecycle(self):
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        assert sched.has_pending_push_work() is False

        # P finished blocks waiting for WRITE completion.
        p_req = _make_request(request_id="req-p-7", is_d_side=False)
        sched.request_finished(p_req, ([0, 1],))
        assert sched.has_pending_push_work() is True

        # Drain via build_connector_meta - lease still pending until WRITE.
        scheduler_output = MagicMock()
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = MagicMock(
            req_ids=[], resumed_req_ids=set()
        )
        with patch.object(
            sched.__class__.__mro__[1],
            "build_connector_meta",
            return_value=NixlConnectorMetadata(),
        ):
            sched.build_connector_meta(scheduler_output)
        # Lease is pending until WRITE completes -> still True.
        assert sched.has_pending_push_work() is True

        # Simulate WRITE completion via update_connector_output.
        sched.update_connector_output(
            KVConnectorOutput(
                finished_sending={"req-p-7"},
                finished_recving=set(),
                invalid_block_ids=set(),
            )
        )
        assert sched.has_pending_push_work() is False

    def test_update_connector_output_clears_lease_and_watchdog(self):
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        d_req = _make_request(request_id="req-d-x")
        sched.update_state_after_alloc(
            d_req, _BlocksMock(([1, 2],)), num_external_tokens=32
        )
        p_req = _make_request(request_id="req-p-x", is_d_side=False)
        sched.request_finished(p_req, ([3, 4],))

        sched.update_connector_output(
            KVConnectorOutput(
                finished_sending={"req-p-x"},
                finished_recving={"req-d-x"},
                invalid_block_ids=set(),
            )
        )
        assert "req-p-x" not in sched._finished_request_blocks
        assert "req-d-x" not in sched._push_registration_deadlines

    def test_kv_checksums_ship_with_finished_blocks(self):
        """The KV checksums of requests finished since the last step ride the
        same metadata as their finished blocks."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)
        request = _make_request(request_id="req-p-1", is_d_side=False)
        sched.request_finished(request, ([4, 5, 6],))

        with patch.object(
            sched.__class__.__mro__[1],
            "build_connector_meta",
            return_value=NixlConnectorMetadata(),
        ):
            meta = sched.build_connector_meta(
                MagicMock(kv_checksums_to_send={"req-p-1": b"checksums"})
            )

        assert meta.push_finished_blocks.keys() == {"req-p-1"}
        assert meta.push_finished_kv_checksums == {"req-p-1": b"checksums"}

    def test_registration_watchdog_expires(self, caplog):
        """Stale D registrations whose deadline has passed are dropped at
        `build_connector_meta` time."""
        # Watchdog logs a WARNING when it drops the stale entry; that's
        # what this test is verifying, so silence it in the test report.
        caplog.set_level(
            logging.CRITICAL,
            logger=("vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler"),
        )
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        d_req = _make_request(request_id="req-d-stale")
        sched.update_state_after_alloc(
            d_req, _BlocksMock(([7, 8],)), num_external_tokens=32
        )
        # Force the deadline into the past.
        sched._push_registration_deadlines[d_req.request_id] = time.perf_counter() - 1.0

        scheduler_output = MagicMock()
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = MagicMock(
            req_ids=[], resumed_req_ids=set()
        )
        with patch.object(
            sched.__class__.__mro__[1],
            "build_connector_meta",
            return_value=NixlConnectorMetadata(),
        ):
            meta = sched.build_connector_meta(scheduler_output)

        assert d_req.request_id not in sched._push_registration_deadlines
        assert d_req.request_id not in sched._push_pending_registrations
        assert d_req.request_id not in meta.push_registrations


# ----------------------------------------------------------------- #
#  Worker-side tests                                                 #
# ----------------------------------------------------------------- #


class _StubWriterWorker(NixlPushConnectorWorker):
    """Construct a worker without invoking `__init__` so we can drive
    the matching/notif logic without bringing up NIXL or torch."""

    start_push_calls: list[tuple[str, tuple[list[int], ...], dict[str, object]]]
    writes: list[str]

    @classmethod
    def fresh(cls, *, push_registration_timeout: float = 30.0) -> Self:
        w = object.__new__(cls)

        # Push-specific state managed by NixlPushConnectorWorker.
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            ReqId,
            TransferHandle,
        )

        w._sending_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        w._send_failures = set()
        w._sending_transfers_lock = threading.Lock()
        w._push_finished_blocks = {}
        w._push_kv_checksums = {}
        w._received_kv_checksums = {}
        w._pending_d_registrations = {}
        w._pending_d_registration_deadlines = {}
        w._push_registration_timeout = push_registration_timeout
        w._armed_pushes = {}
        w._kv_ready_events = {}
        w._reg_send_inbox = queue.Queue()
        w._finished_blocks_inbox = queue.Queue()
        w._pending_completion_notifs = queue.Queue()
        w._push_recv_status = {}
        w._abort_notif_inbox = queue.Queue()
        w._evict_finished_inbox = queue.Queue()
        w._evict_pending_reg_inbox = queue.Queue()
        w._deferred_push_inbox = queue.Queue()
        w._push_writer_wake = threading.Event()
        w._push_writer_stop = threading.Event()
        w._push_writer_thread = None

        # Base worker fields touched by start_load_kv / _get_new_notifs.
        w._recving_metadata = {}
        w._pending_recv_notifs = {}
        w._failed_recv_reqs = queue.Queue()
        w._recv_failures = set()
        w._recving_transfers = defaultdict(list)
        w._is_hma_required = False
        w.remote_group_ids = {}
        w.xfer_stats = NixlKVConnectorStats()
        w._xfer_stats_lock = threading.Lock()
        w._has_packed_cache = False
        w._reqs_to_process = set()
        w._reqs_to_send = {}
        w._remote_stages = {}
        w._local_desc_lists = {}
        w._physical_blocks_per_group = [1]
        w._remote_physical_blocks_per_group = {}
        w._remote_block_splits = {}
        w._push_senders = defaultdict(dict)
        w._expired_send_reqs = set()
        w.consumer_notification_counts_by_req = defaultdict(int)
        w.tp_rank = 0
        w.pcp_rank = 0
        w.dcp_size = 1
        w.pcp_dcp_sharded = False
        w._replicated_pcp_done_sending = set()
        w.world_size = 1
        w.pp_size = 1
        w.dcp_size = 1
        w.engine_id = "test-decode-engine"
        w._remote_agents = {}
        w._failed_remote_engines = set()
        w._disconnected_remote_engines = set()
        w._invalid_remote_engines = set()
        w._handshake_lock = threading.RLock()
        w._physical_blocks_per_logical_kv_block = 1
        w.region_group_ids = [0]
        # Single non-hybrid attention group, matching the stub block id lists.
        w._has_mamba = False
        w._is_csa_linear = False
        w._group_spec_types = (AttentionSpec,)
        w._engine_ttl = 0.0
        w._engine_last_active = {}
        w._engine_by_address = {}
        w._inflight_pushes = {}
        w._next_held_lease_check = 0.0

        # Track _do_start_push_kv invocations.
        calls: list[tuple[str, tuple[list[int], ...], dict[str, object]]] = []
        w.start_push_calls = calls
        return w

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids,
        registration_data: dict[str, Any],
    ) -> None:  # pragma: no cover - exercised through tests
        # Track the call instead of issuing real WRITEs.
        self.start_push_calls.append((request_id, local_block_ids, registration_data))


def _registration_data(
    request_id: str,
    *,
    decode_engine_id: str = "decode-engine",
    decode_host: str = "10.0.0.2",
    decode_port: int = 5602,
    decode_tp_size: int = 1,
    local_block_ids=((100, 101, 102),),
    remote_engine_id: str = "prefill-engine",
    remote_host: str = "10.0.0.1",
    remote_port: int = 5601,
    remote_tp_size: int = 1,
    transfer_id: str | None = "xfer-0",
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "request_id": request_id,
        "decode_engine_id": decode_engine_id,
        "decode_host": decode_host,
        "decode_port": decode_port,
        "decode_tp_size": decode_tp_size,
        "local_block_ids": local_block_ids,
        "remote_engine_id": remote_engine_id,
        "remote_host": remote_host,
        "remote_port": remote_port,
        "remote_tp_size": remote_tp_size,
    }
    if transfer_id is not None:
        data["transfer_id"] = transfer_id
    return data


class TestPushWriterRegSend:
    """`_do_send_reg_notif`: the PUSH_REG goes to every handshaked agent of
    the P engine, and the agent map is read under `_handshake_lock` so the
    send can't race the handshake done-callback's insert or a concurrent
    stale-engine eviction (X1)."""

    def _reg_send_worker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[_StubWriterWorker, list]:
        w = _StubWriterWorker.fresh()
        w.nixl_wrapper = MagicMock()
        failures: list = []
        monkeypatch.setattr(w, "_handle_failed_transfer", lambda *a: failures.append(a))
        return w, failures

    def test_sends_to_all_agents_with_prefix_and_payload(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        w, failures = self._reg_send_worker(monkeypatch=monkeypatch)
        w._remote_agents["prefill-engine"] = {(0, 0): "agent-0", (0, 1): "agent-1"}
        rd = _registration_data("req-1")

        w._do_send_reg_notif("req-1", rd)

        assert failures == []
        calls = w.nixl_wrapper.send_notif.call_args_list
        assert len(calls) == 2
        assert {c.args[0] for c in calls} == {"agent-0", "agent-1"}
        for call in calls:
            notif = call.kwargs["notif_msg"]
            assert notif.startswith(PUSH_REG_NOTIF_PREFIX)
            # (Tuples decode back as lists, so compare identity fields.)
            decoded = msgspec.msgpack.decode(notif[len(PUSH_REG_NOTIF_PREFIX) :])
            assert decoded["request_id"] == "req-1"
            assert decoded["decode_engine_id"] == rd["decode_engine_id"]
            assert decoded["remote_engine_id"] == rd["remote_engine_id"]
            assert decoded["local_block_ids"] == [
                list(group) for group in rd["local_block_ids"]
            ]

    def test_queues_failed_request_when_engine_not_handshaked(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        w, failures = self._reg_send_worker(monkeypatch=monkeypatch)

        w._do_send_reg_notif("req-1", _registration_data("req-1"))

        assert failures == []
        assert w._failed_recv_reqs.get_nowait() == "req-1"
        assert w._failed_recv_reqs.empty()
        w.nixl_wrapper.send_notif.assert_not_called()

    def test_agent_read_is_serialized_with_handshake_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """While another thread holds `_handshake_lock` (as the handshake
        done-callback does while writing `_remote_agents`), the writer's
        check-then-send must not run ahead of the critical section."""
        w, failures = self._reg_send_worker(monkeypatch=monkeypatch)
        w._remote_agents["prefill-engine"] = {(0, 0): "agent-0"}
        rd = _registration_data("req-1")

        w._handshake_lock.acquire()
        done = threading.Event()
        errors: list[BaseException] = []

        def _send():
            try:
                w._do_send_reg_notif("req-1", rd)
            except BaseException as e:  # pragma: no cover
                errors.append(e)
            finally:
                done.set()

        t = threading.Thread(target=_send)
        t.start()
        assert not done.wait(timeout=0.2)
        w.nixl_wrapper.send_notif.assert_not_called()
        assert failures == []

        w._handshake_lock.release()
        assert done.wait(timeout=2.0)
        t.join(timeout=2.0)
        assert errors == []
        assert failures == []
        assert w.nixl_wrapper.send_notif.call_count == 1


class TestPushWriterMatching:
    def test_handle_push_reg_matches_existing_finished_blocks(self):
        """PUSH_REG arrives second (P finished first): match + fire."""
        w = _StubWriterWorker.fresh()
        # P had already finished; its blocks were stashed via metadata.
        w._push_finished_blocks["req-A"] = (([200, 201, 202],), "xfer-0")

        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-A")
        )
        w._handle_push_reg_notif(notif)

        assert len(w.start_push_calls) == 1
        rid, blocks, reg = w.start_push_calls[0]
        assert rid == "req-A"
        assert blocks == ([200, 201, 202],)
        assert reg["decode_engine_id"] == "decode-engine"
        # Finished blocks consumed.
        assert "req-A" not in w._push_finished_blocks
        assert w._pending_d_registrations == {}

    def test_handle_push_reg_stashes_when_no_finished_blocks_yet(self):
        """PUSH_REG arrives first (D registered first): stash, no fire."""
        w = _StubWriterWorker.fresh()

        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-B")
        )
        w._handle_push_reg_notif(notif)

        assert len(w.start_push_calls) == 0
        assert "xfer-0" in w._pending_d_registrations

    def test_handle_push_reg_drops_malformed(self, caplog):
        # The writer logs WARNING/ERROR when it sees these bad payloads;
        # that's the desired behavior, so suppress the noise from test
        # output rather than letting it look like a failure.
        caplog.set_level(
            logging.CRITICAL,
            logger=("vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker"),
        )
        w = _StubWriterWorker.fresh()
        # Missing request_id -> should drop without raising.
        bad = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode({"decode_engine_id": "x"})
        w._handle_push_reg_notif(bad)
        assert w._pending_d_registrations == {}
        assert w.start_push_calls == []

        # Undecodable payload also dropped.
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + b"\xff\xff\xff")
        assert w.start_push_calls == []


class TestPushWriterTransferId:
    def test_pairs_by_transfer_id_when_prefill_finishes_first(self):
        # Given
        p_1, p_2 = "cmpl-shared-0-aaaaaaaa", "cmpl-shared-0-cccccccc"
        d_1, d_2 = "cmpl-shared-0-bbbbbbbb", "cmpl-shared-0-dddddddd"
        w = _StubWriterWorker.fresh()
        w._handle_finished_blocks(p_1, ([1],), "xfer-1")
        w._handle_finished_blocks(p_2, ([2],), "xfer-2")

        # When
        for d_id, transfer_id in ((d_2, "xfer-2"), (d_1, "xfer-1")):
            w._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX
                + msgspec.msgpack.encode(
                    _registration_data(d_id, transfer_id=transfer_id)
                )
            )

        # Then
        pushes = [
            (p_id, blocks, reg["request_id"])
            for p_id, blocks, reg in w.start_push_calls
        ]
        assert pushes == [(p_2, ([2],), d_2), (p_1, ([1],), d_1)]

    def test_pairs_by_transfer_id_when_registration_arrives_first(self):
        # Given
        p_1, p_2 = "cmpl-shared-0-aaaaaaaa", "cmpl-shared-0-cccccccc"
        d_1, d_2 = "cmpl-shared-0-bbbbbbbb", "cmpl-shared-0-dddddddd"
        w = _StubWriterWorker.fresh()
        for d_id, transfer_id in ((d_2, "xfer-2"), (d_1, "xfer-1")):
            w._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX
                + msgspec.msgpack.encode(
                    _registration_data(d_id, transfer_id=transfer_id)
                )
            )

        # When
        w._handle_finished_blocks(p_1, ([1],), "xfer-1")
        w._handle_finished_blocks(p_2, ([2],), "xfer-2")

        # Then
        pushes = [
            (p_id, blocks, reg["request_id"])
            for p_id, blocks, reg in w.start_push_calls
        ]
        assert pushes == [(p_1, ([1],), d_1), (p_2, ([2],), d_2)]

    def test_same_request_id_on_two_decode_engines(self):
        # Given
        p_1, p_2 = "cmpl-shared-0-aaaaaaaa", "cmpl-shared-0-cccccccc"
        d_id = "cmpl-shared-0"
        w = _StubWriterWorker.fresh()
        for engine_id, transfer_id in (("decode-1", "xfer-1"), ("decode-2", "xfer-2")):
            w._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX
                + msgspec.msgpack.encode(
                    _registration_data(
                        d_id, decode_engine_id=engine_id, transfer_id=transfer_id
                    )
                )
            )

        # When
        w._handle_finished_blocks(p_1, ([1],), "xfer-1")
        w._handle_finished_blocks(p_2, ([2],), "xfer-2")

        # Then
        pushes = [
            (p_id, blocks, reg["decode_engine_id"])
            for p_id, blocks, reg in w.start_push_calls
        ]
        assert pushes == [(p_1, ([1],), "decode-1"), (p_2, ([2],), "decode-2")]

    def test_registration_without_transfer_id_is_dropped(self, caplog):
        # Given
        caplog.set_level(
            logging.CRITICAL,
            logger=("vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker"),
        )
        p_1 = "cmpl-shared-0-aaaaaaaa"
        d_1 = "cmpl-shared-0-bbbbbbbb"
        w = _StubWriterWorker.fresh()
        w._handle_finished_blocks(p_1, ([1],), "xfer-1")

        # When
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + msgspec.msgpack.encode(_registration_data(d_1, transfer_id=None))
        )

        # Then
        assert w.start_push_calls == []
        assert w._pending_d_registrations == {}


class TestPushWriterStartLoadKv:
    def test_start_load_kv_enqueues_to_writer(self, monkeypatch: pytest.MonkeyPatch):
        """`start_load_kv` should hand registrations + finished blocks
        to the writer queues without doing matching itself."""
        w = _StubWriterWorker.fresh()
        # Stub heartbeats to a no-op; tests don't exercise the heartbeat
        # path here.
        monkeypatch.setattr(w, "_send_heartbeats", lambda metadata: None)
        # Stub logical-to-kernel mapping used by reqs_to_recv.
        monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda x, ratio: x)

        meta = NixlConnectorMetadata()
        meta.push_registrations = {
            "req-D": _registration_data("req-D"),
        }
        meta.push_finished_blocks = {
            "req-E": (([5, 6, 7],), "xfer-E"),
        }
        meta.push_finished_kv_checksums = {"req-E": b"checksums"}

        w.start_load_kv(meta)

        # Things are queued for the writer; nothing fires yet.
        assert w._reg_send_inbox.qsize() == 1
        assert w._finished_blocks_inbox.get_nowait() == (
            "req-E",
            ([5, 6, 7],),
            "xfer-E",
            b"checksums",
        )
        assert w._push_writer_wake.is_set()
        assert w.start_push_calls == []

    @pytest.mark.parametrize("sharded", [False, True])
    def test_noncanonical_pcp_rank_only_pushes_distinct_shards(
        self, sharded, monkeypatch: pytest.MonkeyPatch
    ):
        w = _StubWriterWorker.fresh()
        w.pcp_rank = 1
        w.pcp_dcp_sharded = sharded
        monkeypatch.setattr(w, "_send_heartbeats", MagicMock())

        meta = NixlConnectorMetadata()
        meta.push_finished_blocks["req"] = (([1, 2],), "xfer-0")
        meta.reqs_in_batch.add("req")
        meta.reqs_to_send["req"] = time.perf_counter() + 10

        w.start_load_kv(meta)

        assert w._finished_blocks_inbox.empty() is (not sharded)
        assert ("req" in w._reqs_to_process) is sharded
        assert ("req" in w._reqs_to_send) is sharded
        assert w._push_writer_wake.is_set() is sharded
        assert isinstance(w._send_heartbeats, MagicMock)
        assert w._send_heartbeats.called is sharded
        assert w._replicated_pcp_done_sending == (set() if sharded else {"req"})

    @patch("vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper")
    def test_replicated_pcp_producer_send_aggregation_completes(
        self, _mock_nixl, default_vllm_config, dist_init
    ):
        """PCP=2 replicated producer: rank 0's WRITE to D completes and rank 1
        reports a synthetic completion, so the world_size=2 aggregation frees
        the request on P."""
        req_id = "req"
        connectors = [make_nixl_pcp_producer(NixlPushConnector, r) for r in (0, 1)]
        for connector in connectors:
            connector.connector_worker.transfer_topo = MagicMock()
            meta = NixlConnectorMetadata()
            meta.reqs_in_batch.add(req_id)
            meta.reqs_to_send[req_id] = time.perf_counter() + 30
            connector.connector_worker.start_load_kv(meta)
        # Rank 0 pushes; it learns the push finished from its WRITE handle.
        rank0 = connectors[0].connector_worker
        rank0.xfer_stats = MagicMock()
        rank0.nixl_wrapper.check_xfer_state.return_value = "DONE"
        with rank0._sending_transfers_lock:
            rank0._sending_transfers[req_id].append(101)

        aggregator = KVOutputAggregator.from_connector(connectors[0], world_size=2)
        outputs = [
            create_model_runner_output(
                [], finished_sending=c.get_transfer_results(set()).finished_sending
            )
            for c in connectors
        ]
        aggregated = aggregator.aggregate(outputs)
        assert aggregated.kv_connector_output.finished_sending == {req_id}


# The P→D handshake must run on the base worker's background executor, never
# blocking the writer thread: ``_do_start_push_kv`` defers the WRITE until the
# handshake resolves, then re-drives via ``_deferred_push_inbox``. These call
# the *real* ``_do_start_push_kv`` (the stub overrides it for matching tests).
def _real_do_start_push_kv(w, *args):
    return NixlPushConnectorWorker._start_push_kv(w, *args)


def test_do_start_push_kv_defers_then_writes_when_handshake_ready(
    monkeypatch: pytest.MonkeyPatch,
):
    """Full happy-path lifecycle: an in-flight handshake defers the WRITE (no
    NIXL op from the writer or the executor callback); once it resolves the
    request is re-queued on `_deferred_push_inbox` with the wake set; and on
    re-drive with the handshake ready the WRITE is issued with a correct
    ReqMeta."""
    w = _StubWriterWorker.fresh()
    monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda x, ratio: x)
    xfer_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(w, "_xfer_blocks_for_req", lambda **kw: xfer_calls.append(kw))

    fut: Future = Future()
    monkeypatch.setattr(w, "_ensure_handshake", lambda *a, **k: fut)

    rd = _registration_data("req-hs", decode_engine_id="decode-engine")
    _real_do_start_push_kv(w, "req-hs", ([1, 2, 3],), rd)

    # Handshake pending -> nothing issued, nothing queued, no wake.
    assert xfer_calls == []
    assert w._deferred_push_inbox.qsize() == 0
    assert not w._push_writer_wake.is_set()

    # Handshake completes: request re-queued for the writer, wake set, but no
    # *direct* WRITE from the callback (wrong thread for NIXL ops).
    fut.set_result(({(0, 0): "agent"}, 0.0))
    assert xfer_calls == []
    assert w._push_writer_wake.is_set()
    rid, blocks, reg = w._deferred_push_inbox.get_nowait()
    assert (rid, blocks, reg) == ("req-hs", ([1, 2, 3],), rd)

    # Re-drive on the writer with the handshake now ready -> WRITE issued.
    monkeypatch.setattr(w, "_ensure_handshake", lambda *a, **k: None)
    _real_do_start_push_kv(w, rid, blocks, reg)
    assert len(xfer_calls) == 1
    assert xfer_calls[0]["req_id"] == "req-hs"
    meta = xfer_calls[0]["meta"]
    assert meta.remote is not None
    assert meta.remote.engine_id == "decode-engine"
    # RemoteMeta.request_id is D's request id from the registration.
    assert meta.remote.request_id == "req-hs"


def test_do_start_push_kv_drops_request_on_handshake_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    """Handshake raises: the request is dropped (not re-queued, no WRITE) and
    the failure is logged. Blocks are reclaimed by the lease/watchdog, matching
    the old blocking behaviour."""
    w = _StubWriterWorker.fresh()
    monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda x, ratio: x)
    xfer_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(w, "_xfer_blocks_for_req", lambda **kw: xfer_calls.append(kw))
    failures: list[dict[str, Any]] = []
    monkeypatch.setattr(w, "_log_failure", lambda **kw: failures.append(kw))

    fut: Future = Future()
    monkeypatch.setattr(w, "_ensure_handshake", lambda *a, **k: fut)

    _real_do_start_push_kv(w, "req-fail", ([9],), _registration_data("req-fail"))
    fut.set_exception(RuntimeError("handshake boom"))

    assert w._deferred_push_inbox.qsize() == 0
    assert xfer_calls == []
    assert len(failures) == 1
    assert failures[0]["failure_type"] == "push_handshake_failed"
    # The handshake metric is counted once by _ensure_handshake's own
    # callback (stubbed out here); the push side must not double-record it.
    assert w.xfer_stats.data["num_failed_handshakes"] == []
    assert w.xfer_stats.data["num_failed_transfers"] == []


def test_writer_loop_drains_deferred_push_inbox():
    """The writer loop drains `_deferred_push_inbox` and re-drives
    `_do_start_push_kv` for each entry (event-driven, no polling)."""
    w = _StubWriterWorker.fresh()
    w.nixl_wrapper = MagicMock()
    w.nixl_wrapper.get_new_notifs.return_value = {}

    processed = threading.Event()

    def _tracked(rid, blocks, rd):
        w.start_push_calls.append((rid, blocks, rd))
        processed.set()

    w._do_start_push_kv = _tracked  # type: ignore[method-assign]

    w._deferred_push_inbox.put(
        ("req-retry", ([1, 2],), _registration_data("req-retry"))
    )
    w._push_writer_wake.set()

    t = threading.Thread(target=w._push_writer_loop, daemon=True)
    t.start()
    try:
        assert processed.wait(timeout=2.0), "writer did not drain deferred inbox"
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        t.join(timeout=2)

    assert len(w.start_push_calls) == 1
    assert w.start_push_calls[0][0] == "req-retry"


def _eviction_worker(
    engine_ttl: float, monkeypatch: pytest.MonkeyPatch
) -> _StubWriterWorker:
    """A push worker wired to drive the base `_ensure_handshake` eviction
    path (`_evict_stale_engines` + `_cleanup_remote_engine`)."""
    w = _StubWriterWorker.fresh()
    w._engine_ttl = engine_ttl
    w._engine_last_active = {}
    w._engine_clock_offset = {}
    w._handshake_lock = threading.RLock()
    # _cleanup_remote_engine touches these when reaping an engine.
    w.nixl_wrapper = MagicMock()
    w.kv_caches_base_addr = {}
    w.dst_num_blocks = {}
    w.source_ranks = {}
    w.transfer_topo = None
    monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda blocks, ratio: blocks)
    w.writes = []
    monkeypatch.setattr(
        w, "_xfer_blocks_for_req", lambda req_id, meta: w.writes.append(req_id)
    )
    return w


def test_active_push_refreshes_engine_last_active(monkeypatch: pytest.MonkeyPatch):
    """The base `_ensure_handshake` refreshes liveness only on a new
    handshake, so an active push to an already-connected engine must refresh
    `_engine_last_active` itself or it is reaped mid-stream (S1)."""
    w = _eviction_worker(engine_ttl=3600.0, monkeypatch=monkeypatch)
    # Already-connected D -> _ensure_handshake returns None, WRITE runs inline.
    w._remote_agents["decode-engine"] = {(0, 0): "agent-decode"}
    stale = time.perf_counter() - 5.0
    w._engine_last_active["decode-engine"] = stale

    _real_do_start_push_kv(w, "req", ([1, 2, 3],), _registration_data("req"))

    assert w._engine_last_active["decode-engine"] > stale
    assert w.writes == ["req"]


@pytest.mark.parametrize("inflight", [False, True])
def test_stale_engine_evicted_on_push(inflight, monkeypatch: pytest.MonkeyPatch):
    """A push drives `_ensure_handshake` -> `_evict_stale_engines`, so a D
    engine silent past its TTL is reaped -- no _remote_agents / NIXL agent leak
    across D scale up/down (S1) -- unless WRITEs to it are still in flight."""
    w = _eviction_worker(engine_ttl=30.0, monkeypatch=monkeypatch)
    w._remote_agents["D-old"] = {(0, 0): "agent-D-old"}
    w._engine_last_active["D-old"] = time.perf_counter() - 10_000.0
    if inflight:
        w._sending_transfers["req-old"] = [7]
        w._inflight_pushes["req-old"] = "D-old"
    # The engine being pushed to is already connected.
    w._remote_agents["decode-engine"] = {(0, 0): "agent-decode"}

    _real_do_start_push_kv(w, "req", ([1, 2, 3],), _registration_data("req"))

    assert w.writes == ["req"]
    assert ("D-old" in w._remote_agents) is inflight
    assert ("D-old" in w._engine_last_active) is inflight
    assert w.nixl_wrapper.remove_remote_agent.call_count == (not inflight)


def test_cleanup_remote_engine_pops_under_handshake_lock(
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression (X1): eviction must not remove `_remote_agents` entries
    while another thread is inside the lock's critical section (e.g. the
    push writer reading the map to send a registration)."""
    w = _eviction_worker(engine_ttl=30.0, monkeypatch=monkeypatch)
    w._remote_agents["D-old"] = {(0, 0): "agent-D-old"}

    w._handshake_lock.acquire()
    done = threading.Event()

    def _cleanup():
        w._cleanup_remote_engine("D-old")
        done.set()

    t = threading.Thread(target=_cleanup)
    t.start()
    assert "D-old" in w._remote_agents

    w._handshake_lock.release()
    assert done.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert "D-old" not in w._remote_agents
    w.nixl_wrapper.remove_remote_agent.assert_called_once_with("agent-D-old")


def _recv_metadata(remote_engine_id: str, req_id: str = "req") -> NixlConnectorMetadata:
    """Build metadata with a single `reqs_to_recv` entry pointing at
    `remote_engine_id` (the prefill remote D receives a push from)."""
    params = {
        "remote_block_ids": ([0],),
        "remote_engine_id": remote_engine_id,
        "remote_request_id": "p-req",
        "remote_host": "localhost",
        "remote_port": 1234,
        "tp_size": 1,
    }
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(req_id, ([0],), params)
    return meta


def test_start_load_kv_refreshes_engine_last_active_on_d_side(
    monkeypatch: pytest.MonkeyPatch,
):
    """D receiving a push refreshes `_engine_last_active` for the prefill
    remote, but only once that engine is connected (handshaked into
    `_remote_agents` via heartbeats), mirroring the P-side refresh which runs
    after `_ensure_handshake`. Without it the prefill engine is reaped
    mid-stream once it passes its TTL."""
    w = _StubWriterWorker.fresh()
    monkeypatch.setattr(w, "_send_heartbeats", lambda metadata: None)
    monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda x, ratio: x)
    # Connected prefill engine (already handshaked in).
    w._remote_agents["prefill-engine"] = {(0, 0): "agent-p"}

    stale = time.perf_counter() - 5.0
    w._engine_last_active["prefill-engine"] = stale

    w.start_load_kv(_recv_metadata("prefill-engine"))

    assert w._engine_last_active["prefill-engine"] > stale
    assert "req" in w._recving_metadata


def test_start_load_kv_skips_liveness_for_unconnected_engine(
    monkeypatch: pytest.MonkeyPatch,
):
    """If the prefill engine was never handshaked into `_remote_agents` (e.g.
    its heartbeat handshake never succeeded), the D-side refresh must NOT record
    an `_engine_last_active` entry -- otherwise a later eviction pass hits the
    `_remote_agents` invariant in `_cleanup_remote_engine` and crashes on
    the D node."""
    w = _eviction_worker(engine_ttl=30.0, monkeypatch=monkeypatch)
    monkeypatch.setattr(w, "_send_heartbeats", lambda metadata: None)

    w.start_load_kv(_recv_metadata("prefill-engine"))

    # Unconnected -> no orphaned liveness entry, so eviction has nothing to trip on.
    assert "prefill-engine" not in w._engine_last_active
    assert "prefill-engine" not in w._remote_agents

    w._evict_stale_engines()  # nothing to reap, must not raise


class TestPushWriterNotifs:
    @staticmethod
    def _step(w):
        # Leases are reaped in start_load_kv(), before this step's results.
        w._step_housekeeping()
        return w.get_transfer_results()

    def test_get_new_notifs_processes_forwarded_completion_notif(self):
        """Non-PUSH_REG notifs forwarded by the writer thread are drained
        on the engine main thread inside `_get_new_notifs`."""
        w = _StubWriterWorker.fresh()
        # Pretend the writer thread already forwarded a completion notif
        # for a request whose KV is being received.
        request_id = "req-recv-1"
        w._recving_metadata[request_id] = MagicMock()
        w._push_senders[_recv_engine_id(w, request_id)] = {0: 1}
        # Compose the standard completion notif: req_id:tp_size.
        notif_msg = f"{request_id}:1".encode()
        w._pending_completion_notifs.put(("p", notif_msg))

        w._get_new_notifs()

        assert request_id in w._recving_transfers

    @pytest.mark.parametrize("with_checksums", [False, True])
    def test_completion_notif_delivers_kv_checksums(
        self, monkeypatch: pytest.MonkeyPatch, with_checksums: bool
    ):
        """P's WRITE completion notif carries the request's KV checksums when
        the scheduler sent any; D reports them with the finished load."""
        producer, _ = TestPushPrefixCaching._worker_driving_xfer(monkeypatch)
        if with_checksums:
            producer._push_kv_checksums["p-req"] = b"checksums"
        _real_do_start_push_kv(
            producer,
            "p-req",
            ([10],),
            _registration_data("d:req", local_block_ids=([500],)),
        )
        notif = producer.nixl_wrapper.make_prepped_xfer.call_args.kwargs["notif_msg"]

        consumer = _StubWriterWorker.fresh()
        consumer._recving_metadata["d:req"] = MagicMock()
        consumer._push_senders[_recv_engine_id(consumer, "d:req")] = {0: 1}
        consumer._pending_completion_notifs.put(("p", notif))
        consumer._get_new_notifs()
        assert "d:req" in consumer._recving_transfers

        with patch.object(
            NixlPushConnectorWorker.__mro__[1],
            "get_transfer_results",
            return_value=KVConnectorTransferResults(finished_recving={"d:req"}),
        ):
            results = consumer.get_transfer_results()
        expected = {"d:req": b"checksums"} if with_checksums else {}
        assert results.kv_checksums == expected
        assert consumer._received_kv_checksums == {}

    def test_get_transfer_results_evicts_completed_state(self):
        """Transfer completion should enqueue evictions and wake the writer."""
        w = _StubWriterWorker.fresh()

        with patch.object(
            NixlPushConnectorWorker.__mro__[1],
            "get_transfer_results",
            return_value=KVConnectorTransferResults(finished_sending={"req-done"}),
        ):
            results = w.get_transfer_results()

        assert results.finished_sending == {"req-done"}
        assert results.finished_recving == set()
        # Eviction enqueued for the writer.
        evicted = []
        while True:
            try:
                evicted.append(w._evict_finished_inbox.get_nowait())
            except queue.Empty:
                break
        assert evicted == ["req-done"]
        assert w._push_writer_wake.is_set()

    @staticmethod
    def _pollable_worker() -> _StubWriterWorker:
        """Stub worker with the extra base-worker state the real
        `get_transfer_results` needs to poll `_sending_transfers`."""
        w = _StubWriterWorker.fresh()
        w.transfer_topo = MagicMock()
        w.nixl_wrapper = MagicMock()
        w.xfer_stats = MagicMock()
        w._log_failure = MagicMock()  # type: ignore[method-assign]
        w._invalid_block_ids = queue.Queue()
        w._pending_recv_notifs = {}
        w._expired_send_reqs = set()
        w.use_host_buffer = False
        return w

    def _make_sending_req(self, w: _StubWriterWorker) -> str:
        request_id = "req-send-1"
        w._sending_transfers[request_id] = [101, 102]
        w._inflight_pushes[request_id] = "decode-engine"
        w._reqs_to_send[request_id] = time.perf_counter() + 60
        w._reqs_to_process.add(request_id)
        return request_id

    def test_failed_push_send_is_not_reported_done_sending(self):
        """A failed P-side WRITE must not surface as finished sending.

        Reporting it would free P-side blocks as if the KV had been
        delivered while D still waits for the data; the request must be
        left to the lease / watchdog instead.
        """
        w = self._pollable_worker()
        request_id = self._make_sending_req(w)
        w.nixl_wrapper.check_xfer_state.side_effect = ["ERR", "DONE"]

        results = w.get_transfer_results()

        assert request_id not in results.finished_sending
        # Lease tracking is preserved so the watchdog can reschedule.
        assert request_id in w._reqs_to_send
        assert request_id in w._reqs_to_process
        # Both handles were still cleaned up.
        assert request_id not in w._sending_transfers

    @pytest.mark.parametrize(("pp_size", "is_hma"), [(1, False), (2, True)])
    def test_completed_push_send_releases_blocks_without_consumer_notif(
        self, pp_size, is_hma
    ):
        """All WRITEs completing lets P reclaim its blocks without a D ACK."""
        w = self._pollable_worker()
        w.pp_size = pp_size
        w._is_hma_required = is_hma
        request_id = self._make_sending_req(w)
        w.nixl_wrapper.check_xfer_state.side_effect = ["DONE", "PROC", "DONE"]

        results = w.get_transfer_results()

        assert request_id not in results.finished_sending
        assert request_id in w._reqs_to_send
        assert w._sending_transfers[request_id] == [102]
        assert w._evict_finished_inbox.empty()

        results = w.get_transfer_results()
        assert results.finished_sending == {request_id}
        assert request_id not in w._reqs_to_send
        assert request_id not in w._reqs_to_process
        assert w._evict_finished_inbox.get_nowait() == request_id
        assert w.get_transfer_results().finished_sending == set()
        assert w._evict_finished_inbox.empty()
        assert w.nixl_wrapper.release_xfer_handle.call_count == 2
        assert isinstance(w.xfer_stats, MagicMock)
        w.xfer_stats.record_kv_expired_req.assert_not_called()

    @pytest.mark.parametrize("sibling_state", ["ERR", "DONE"])
    def test_push_failure_survives_until_lease_expiry(self, sibling_state):
        """A later sibling completion must not turn a failed send into success."""
        w = self._pollable_worker()
        request_id = self._make_sending_req(w)
        w.nixl_wrapper.check_xfer_state.side_effect = ["ERR", "PROC", sibling_state]

        assert self._step(w).finished_sending == set()
        assert w._sending_transfers[request_id] == [102]
        assert self._step(w).finished_sending == set()
        assert request_id not in w._sending_transfers
        assert request_id in w._reqs_to_send
        assert w._evict_finished_inbox.empty()

        w.expected_consumer_notifications_by_req = {}
        w._reqs_to_send[request_id] = time.perf_counter() - 1
        assert self._step(w).finished_sending == {request_id}
        assert request_id not in w._send_failures
        assert w._evict_finished_inbox.get_nowait() == request_id

    @pytest.mark.parametrize("release_fails", [False, True])
    def test_push_submission_failure_is_remembered_after_sibling_success(
        self, release_fails, monkeypatch: pytest.MonkeyPatch
    ):
        """A submission error remains a failure even if later polls succeed."""
        w = self._pollable_worker()
        w.xfer_stats = NixlKVConnectorStats()
        request_id = self._make_sending_req(w)
        assert isinstance(w.transfer_topo, MagicMock)
        w.transfer_topo.block_size_ratio.return_value = 1
        w._apply_prefix_caching = MagicMock(  # type: ignore[method-assign]
            return_value=([[1]], [[1]])
        )
        w._compute_desc_ids = MagicMock(return_value=([0], [0]))  # type: ignore[method-assign]
        stage = remote_stage(w, w.engine_id)
        stage.local_descs = MagicMock(handle=1)
        stage.xfer_side_handles = {0: 2}
        w.nixl_wrapper.make_prepped_xfer.return_value = 101
        w.nixl_wrapper.transfer.side_effect = RuntimeError("submit")
        if release_fails:
            w.nixl_wrapper.release_xfer_handle.side_effect = [
                RuntimeError("release"),
                None,
                None,
            ]

        handle = w._xfer_blocks(
            remote_rank=0,
            local_block_ids=[[1]],
            remote_block_ids=[[1]],
            dst_engine_id=w.engine_id,
            request_id=request_id,
            remote_request_id="decode-request",
            stage=stage,
        )
        assert handle == (101 if release_fails else None)
        assert len(w.xfer_stats.data["prepare_duration"]) == 1
        w._sending_transfers[request_id] = [102]
        if handle is not None:
            w._sending_transfers[request_id].append(handle)
        w.nixl_wrapper.check_xfer_state.return_value = "DONE"

        assert w.get_transfer_results().finished_sending == set()
        assert request_id in w._reqs_to_send
        assert request_id not in w._sending_transfers
        assert w._evict_finished_inbox.empty()

    @pytest.mark.parametrize("first_state", ["ERR", "DONE"])
    def test_push_completion_after_expiry_is_not_reported_twice(self, first_state):
        """An expired lease waits for in-flight WRITEs, then completes once.

        Releasing the blocks while a WRITE still reads them would let the
        scheduler reuse memory that is on the wire.
        """
        w = self._pollable_worker()
        request_id = self._make_sending_req(w)
        w.nixl_wrapper.check_xfer_state.side_effect = [
            first_state,
            "PROC",
            "PROC",
            "DONE",
        ]
        assert self._step(w).finished_sending == set()

        w.expected_consumer_notifications_by_req = {}
        w._reqs_to_send[request_id] = time.perf_counter() - 1
        # The second WRITE is still in flight: the lease does not expire yet.
        assert self._step(w).finished_sending == set()
        assert request_id in w._reqs_to_send
        assert w._evict_finished_inbox.empty()

        reported = self._step(w).finished_sending
        if first_state == "ERR":
            # A failed WRITE is not success; the expired lease reclaims it.
            assert reported == set()
            reported = self._step(w).finished_sending
        assert reported == {request_id}
        assert w._evict_finished_inbox.get_nowait() == request_id

        assert self._step(w).finished_sending == set()
        assert request_id not in w._reqs_to_send
        assert request_id not in w._sending_transfers
        assert request_id not in w._send_failures
        assert w._evict_finished_inbox.empty()

    def test_expired_lease_waits_for_submission(self, monkeypatch: pytest.MonkeyPatch):
        """A lease expiring while the request's WRITEs are being submitted
        keeps its blocks until the submission ends."""
        w = self._pollable_worker()
        request_id = "req-submit"
        w._reqs_to_send[request_id] = time.perf_counter() - 1
        w._reqs_to_process.add(request_id)
        w.expected_consumer_notifications_by_req = {}
        during: list[set[str]] = []

        def submit(*args):
            during.append(self._step(w).finished_sending)

        monkeypatch.setattr(w, "_start_push_kv", submit)
        NixlPushConnectorWorker._do_start_push_kv(
            w, request_id, ([1],), _registration_data(request_id)
        )

        assert during == [set()]
        assert self._step(w).finished_sending == {request_id}

    def test_released_request_is_not_pushed(self, monkeypatch: pytest.MonkeyPatch):
        """A registration arriving after the request's blocks were released
        must not WRITE from them."""
        w = self._pollable_worker()
        request_id = "req-late"
        w._remote_agents["decode-engine"] = {(0, 0): "d0"}
        w.source_ranks = {"decode-engine": [(0,)]}
        start_push_kv = MagicMock()
        monkeypatch.setattr(w, "_start_push_kv", start_push_kv)

        NixlPushConnectorWorker._do_start_push_kv(
            w, request_id, ([1],), _registration_data(request_id)
        )

        start_push_kv.assert_not_called()
        assert not w._inflight_pushes

    def test_push_dst_engine_tracked_until_writes_finish(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """TTL eviction keeps a D engine while WRITEs to it are in flight."""
        w = self._pollable_worker()
        request_id = "req-dst"
        w._reqs_to_send[request_id] = time.perf_counter() + 60
        w._reqs_to_process.add(request_id)
        w.expected_consumer_notifications_by_req = {}
        monkeypatch.setattr(
            w,
            "_start_push_kv",
            lambda rid, *_: w._sending_transfers[rid].append(101),
        )

        NixlPushConnectorWorker._do_start_push_kv(
            w, request_id, ([1],), _registration_data(request_id)
        )
        assert w._engines_with_inflight_transfers() == {"decode-engine"}

        w.nixl_wrapper.check_xfer_state.return_value = "DONE"
        assert w.get_transfer_results().finished_sending == {request_id}
        assert w._engines_with_inflight_transfers() == set()


# ----------------------------------------------------------------- #
#  Negative / error-path tests                                       #
# ----------------------------------------------------------------- #


class TestPushSchedulerNegative:
    """Failure / no-op paths on the scheduler side."""

    def test_update_state_after_alloc_no_kv_transfer_params_is_noop(self):
        """Requests without kv_transfer_params must not register anything."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        request = MagicMock()
        request.request_id = "req-no-params"
        request.kv_transfer_params = None

        sched.update_state_after_alloc(
            request, _BlocksMock(([1, 2, 3],)), num_external_tokens=64
        )

        assert sched._push_pending_registrations == {}
        assert sched._push_registration_deadlines == {}
        assert sched._reqs_need_recv == {}

    def test_update_state_after_alloc_zero_external_tokens_does_not_register(self):
        """num_external_tokens=0 should not stage a D registration."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        request = _make_request(request_id="req-zero-ext")
        sched.update_state_after_alloc(
            request, _BlocksMock(([1, 2, 3],)), num_external_tokens=0
        )

        assert sched._push_pending_registrations == {}
        assert sched._push_registration_deadlines == {}

    def test_request_finished_unfinished_status_does_not_stage(self):
        """If a request is still RUNNING, request_finished must not stash
        blocks for the worker (no push needed)."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        request = _make_request(
            request_id="req-running", is_d_side=False, finished=False
        )

        delay, ret = sched.request_finished(request, ([1, 2, 3],))

        assert delay is False
        assert ret is None
        assert sched._finished_request_blocks == {}
        assert sched._newly_finished_push_blocks == {}

    def test_request_finished_empty_blocks_does_not_arm_lease(self):
        """Empty block-id groups should still complete cleanly without
        arming the lease/finished maps."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        request = _make_request(request_id="req-empty", is_d_side=False)
        delay, ret = sched.request_finished(request, ((),))

        assert delay is False
        assert ret is not None
        assert "req-empty" not in sched._finished_request_blocks
        assert "req-empty" not in sched._newly_finished_push_blocks
        assert "req-empty" not in sched._reqs_need_send

    def test_update_connector_output_unknown_request_is_noop(self):
        """Idempotent cleanup: clearing a request that was never staged
        must not raise or mutate other state."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        # Stage one real request to ensure it's NOT touched.
        live = _make_request(request_id="req-live", is_d_side=False)
        sched.request_finished(live, ([1],))

        sched.update_connector_output(
            KVConnectorOutput(
                finished_sending={"unknown-1"},
                finished_recving={"unknown-2"},
                invalid_block_ids=set(),
            )
        )

        # Live entry untouched.
        assert "req-live" in sched._finished_request_blocks


class TestPushWriterNegative:
    """Failure / drop / idempotence paths in the writer thread."""

    def test_pop_matching_finished_blocks_returns_none_when_empty(self):
        w = _StubWriterWorker.fresh()
        assert w._pop_matching_finished_blocks("nope") is None

    def test_handle_push_reg_with_non_dict_payload_is_dropped(self, caplog):
        """msgpack-encoded non-dict payload (e.g. a list) should be
        dropped without raising."""
        caplog.set_level(
            logging.CRITICAL,
            logger=("vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker"),
        )
        w = _StubWriterWorker.fresh()
        bad = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode([1, 2, 3])
        w._handle_push_reg_notif(bad)
        assert w._pending_d_registrations == {}
        assert w.start_push_calls == []

    def test_handle_push_reg_with_non_string_request_id_is_dropped(self, caplog):
        """request_id must be a str; integers, None, etc. must drop."""
        caplog.set_level(
            logging.CRITICAL,
            logger=("vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker"),
        )
        w = _StubWriterWorker.fresh()
        for bogus_rid in (123, None, 4.5, b"bytes-not-str"):
            payload = _registration_data("placeholder")
            payload["request_id"] = bogus_rid
            notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(payload)
            w._handle_push_reg_notif(notif)
        assert w._pending_d_registrations == {}
        assert w.start_push_calls == []

    def test_handle_push_reg_idempotent_for_same_request_id(self):
        """Receiving the same PUSH_REG twice (e.g. P retries after a
        flake) keeps the entry staged exactly once and never fires."""
        w = _StubWriterWorker.fresh()
        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-dup")
        )
        w._handle_push_reg_notif(notif)
        w._handle_push_reg_notif(notif)
        assert "xfer-0" in w._pending_d_registrations
        assert len(w._pending_d_registrations) == 1
        assert w.start_push_calls == []

    def test_get_transfer_results_enqueues_each_completed_request(self):
        """`get_transfer_results` must enqueue every completed request
        in `done_sending` so the writer can drop stale matching state.
        Unlike the happy-path test, this verifies the *cardinality*: N
        completed requests -> N evictions, in order."""
        w = _StubWriterWorker.fresh()
        with patch.object(
            NixlPushConnectorWorker.__mro__[1],
            "get_transfer_results",
            return_value=KVConnectorTransferResults(
                finished_sending={"req-1", "req-2", "req-3"}
            ),
        ):
            results = w.get_transfer_results()
        assert results.finished_sending == {"req-1", "req-2", "req-3"}

        evicted: list[str] = []
        while True:
            try:
                evicted.append(w._evict_finished_inbox.get_nowait())
            except queue.Empty:
                break
        assert sorted(evicted) == ["req-1", "req-2", "req-3"]

    def test_empty_transfer_results_do_not_enqueue_eviction(self):
        """If there's nothing newly done, no eviction should be enqueued.
        The wake event IS still set because `get_finished` always wakes
        the writer to drain notifs."""
        w = _StubWriterWorker.fresh()
        with patch.object(
            NixlPushConnectorWorker.__mro__[1],
            "get_transfer_results",
            return_value=KVConnectorTransferResults(),
        ):
            results = w.get_transfer_results()
        assert results.finished_sending == set()
        assert results.finished_recving == set()
        assert w._evict_finished_inbox.qsize() == 0
        # Wake set so the writer drains NIXL notifs even when idle.
        assert w._push_writer_wake.is_set()

    def test_failed_push_transfer_does_not_evict_writer_state(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        w = _StubWriterWorker.fresh()
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.check_xfer_state.return_value = "ERR"
        w.xfer_stats = MagicMock()
        monkeypatch.setattr(w, "_log_failure", MagicMock())
        w._sending_transfers["req-failed"] = [17]
        w._reqs_to_send["req-failed"] = time.perf_counter() + 30
        w._reqs_to_process.add("req-failed")

        with patch.object(
            NixlPushConnectorWorker.__mro__[1],
            "get_transfer_results",
            return_value=KVConnectorTransferResults(),
        ):
            results = w.get_transfer_results()

        assert results.finished_sending == set()
        assert results.finished_recving == set()
        assert "req-failed" not in w._sending_transfers
        assert "req-failed" in w._reqs_to_send
        assert "req-failed" in w._reqs_to_process
        assert w._evict_finished_inbox.empty()
        w.nixl_wrapper.release_xfer_handle.assert_called_once_with(17)

    def test_get_new_notifs_unknown_request_is_logged_and_skipped(self, caplog):
        """A completion notif for a request the worker doesn't know
        about should be logged but not crash."""
        caplog.set_level(
            logging.CRITICAL,
            logger=("vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker"),
        )
        w = _StubWriterWorker.fresh()
        # Forward a completion notif for an unknown request_id.
        w._pending_completion_notifs.put(("p", b"never-heard-of-you:1"))

        w._get_new_notifs()
        # Did not register anywhere.
        assert "never-heard-of-you" not in w._recving_transfers
        assert w.xfer_stats.data["num_notifications_after_expiry"] == [1]

    def test_start_load_kv_with_empty_metadata_is_noop(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Empty metadata must not wake the writer or enqueue anything."""
        w = _StubWriterWorker.fresh()
        monkeypatch.setattr(w, "_send_heartbeats", lambda metadata: None)
        monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda x, ratio: x)

        meta = NixlConnectorMetadata()
        w.start_load_kv(meta)

        assert w._reg_send_inbox.qsize() == 0
        assert w._finished_blocks_inbox.qsize() == 0
        # Wake should NOT be set if there was nothing to push.
        assert not w._push_writer_wake.is_set()

    def test_get_new_notifs_extends_lease_on_heartbeat(self):
        """`HB:` notifs forwarded by the writer thread must extend the
        leases of tracked P-side requests on the engine main thread, and
        ignore request IDs that aren't being tracked."""
        w = _StubWriterWorker.fresh()
        # _handle_heartbeat reads ``self._lease_extension`` (set in the
        # real ``__init__``).
        w._lease_extension = 10

        # Tracked P-side requests with a lease about to expire.
        old_expiry = time.perf_counter() - 5.0
        w._reqs_to_send["req-a"] = old_expiry
        w._reqs_to_send["req-b"] = old_expiry

        # Forwarded heartbeat covers a tracked request, an unknown one,
        # and another tracked one.
        w._pending_completion_notifs.put(("p", b"HB:req-a,req-unknown,req-b"))

        w._get_new_notifs()

        # Tracked leases were renewed strictly forward in time.
        now = time.perf_counter()
        for rid in ("req-a", "req-b"):
            assert w._reqs_to_send[rid] > old_expiry
            # New expiry must be roughly now + _lease_extension.
            assert w._reqs_to_send[rid] >= now
        # Unknown request must not be inserted by the heartbeat path.
        assert "req-unknown" not in w._reqs_to_send


# ----------------------------------------------------------------- #
#  Pipeline-parallel producer (push-mode PP-disagg)                  #
# ----------------------------------------------------------------- #


class TestPushPipelineParallel:
    """PP-sharded producer: per-stage completion counting, pp_size plumbing,
    and remote-region selection."""

    def test_completion_waits_for_one_notif_per_pp_stage(self):
        """Each PP stage WRITEs its own layers and sends one notif; D must
        collect one notif per stage before reporting the recv done."""
        w = _StubWriterWorker.fresh()
        request_id = "req-pp-2"
        w._recving_metadata[request_id] = MagicMock()
        w._push_senders[_recv_engine_id(w, request_id)] = {
            0: 1,
            1: 1,
        }
        notif = f"{request_id}:1".encode()

        # First stage: counted, not yet done.
        w._pending_completion_notifs.put(("stage0", notif))
        w._get_new_notifs()
        assert request_id not in w._recving_transfers
        assert len(w._push_recv_status[request_id]) == 1

        # Second (final) stage: now reported done.
        w._pending_completion_notifs.put(("stage1", notif))
        w._get_new_notifs()
        assert request_id in w._recving_transfers
        assert request_id not in w._push_recv_status

    def test_req_meta_reads_pp_size_from_kv_transfer_params(self):
        """D learns the producer's pp_size from kv_transfer_params (forwarded
        by the proxy) and defaults to 1 when absent."""
        metadata = NixlConnectorMetadata()
        params = {
            "remote_block_ids": ([0],),
            "remote_engine_id": "p-engine",
            "remote_request_id": "p-req",
            "remote_host": "localhost",
            "remote_port": 1234,
            "tp_size": 1,
            "pp_size": 2,
        }
        metadata.add_new_req_to_recv("req", ([0],), params)
        assert metadata.reqs_to_recv["req"].pp_size == 2

        params.pop("pp_size")
        metadata.add_new_req_to_recv("req-default", ([0],), params)
        assert metadata.reqs_to_recv["req-default"].pp_size == 1

    def test_add_remote_agent_pairs_the_remote_regions_of_local_layers(self):
        """With PP>1 the consumer registered regions for the full model, but
        this worker holds only a layer slice; add_remote_agent pairs the
        consumer's regions holding those layers before building descriptors.
        We stop right after via a sentinel on the next collaborator call."""
        block_len = 4096 * 16
        w = _StubWriterWorker.fresh()  # seeds writer-thread state for teardown
        w.pp_size = 2
        w.block_len_per_layer = [block_len, block_len]  # 2 local layers
        w.region_group_ids = [0, 0]
        w.kv_cache_config = MagicMock(
            transfer_group_index_by_layer={f"L{i}": 0 for i in range(4)}
        )
        w._set_region_layers([["L2"], ["L3"]])
        w.nixl_wrapper = MagicMock()

        class _StopAfterSlice(RuntimeError):
            pass

        w.transfer_topo = MagicMock()
        w.transfer_topo.register_remote_engine.side_effect = _StopAfterSlice()

        meta = NixlAgentMetadata(
            engine_id="p-engine",
            agent_metadata=b"agent",
            kv_caches_base_addr=[10, 11, 12, 13],  # full 4-layer model
            device_id=0,
            num_blocks=4,
            block_lens=[block_len] * 4,
            # Non-interleaved: consecutive blocks abut, so stride == block length.
            block_strides=[block_len] * 4,
            kv_cache_layout="HND",
            block_size=16,
            attn_backend_name="FLASH_ATTN",
            physical_blocks_per_group=[1],
            region_members=[["L0"], ["L1"], ["L2"], ["L3"]],
        )

        with pytest.raises(_StopAfterSlice):
            w.add_remote_agent(meta, remote_tp_rank=0, remote_tp_size=1)

        pairs = remote_stage(w, "p-engine").pairs
        assert (pair_remotes(pairs), pair_locals(pairs)) == ([2, 3], [0, 1])


class TestPushWriterMlaReplication:
    """MLA latent KV is replicated across D's TP ranks, so when D_TP > P_TP
    (`tp_ratio < 0`) the producer must *WRITE* the latent into every D rank
    it handshook -- not write one and merely notify the rest, which would
    leave the un-written ranks decoding against stale KV."""

    @staticmethod
    def _mla_worker_writing_to(d_ranks):
        from types import SimpleNamespace

        engine_id = "decode-engine"
        w = _StubWriterWorker.fresh()
        w.use_mla = True
        w.nixl_wrapper = MagicMock()
        w.transfer_topo = MagicMock()
        w.transfer_topo.get_engine_info.return_value = SimpleNamespace(
            remote_tp_size=len(d_ranks),
            remote_block_size=16,
            remote_physical_blocks_per_logical=1,
        )
        # The push direction's ranges write the replicated latent to every
        # D rank (see test_tp_mapping).
        w.source_ranks = {engine_id: [tuple(d_ranks)]}
        w.remote_group_ids = {engine_id: [0]}
        w._remote_physical_blocks_per_group = {engine_id: [1]}
        stage = remote_stage(w, engine_id)
        stage.pairs = region_pairs_by_index(1)
        stage.xfer_side_handles = {r: 1000 + r for r in d_ranks}
        w._remote_agents = {engine_id: {(0, r): f"agent-{r}" for r in d_ranks}}
        return w, engine_id

    @staticmethod
    def _req(engine_id):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            RemoteMeta,
            ReqMeta,
        )

        return ReqMeta(
            local_block_ids=([100, 101],),
            local_physical_block_ids=([100, 101],),
            tp_size=1,
            remote=RemoteMeta(
                block_ids=([200, 201],),
                host="",
                port=0,
                engine_id=engine_id,
                request_id="d-req",
            ),
        )

    def test_mla_hetero_tp_writes_every_d_rank(self):
        w, engine_id = self._mla_worker_writing_to(d_ranks=(0, 1))

        written: list[int] = []

        def _fake_xfer(**kw):
            rank = kw["remote_rank"]
            written.append(rank)
            return 1000 + rank  # in-flight handle, as the real method returns

        w._xfer_blocks = _fake_xfer

        w._xfer_blocks_for_req(req_id="p-req", meta=self._req(engine_id))

        # Every handshook D rank must receive a real WRITE of the latent...
        assert sorted(written) == [0, 1]
        # ...and no rank may be fobbed off with a bare completion notif.
        assert w.nixl_wrapper.send_notif.call_count == 0
        # All of the request's WRITE handles must be tracked together, so the
        # engine thread never sees a partial set and double-frees the request.
        assert sorted(w._sending_transfers["p-req"]) == [1000, 1001]

    def test_replica_rank_with_nothing_to_write_finishes_at_once(self):
        """With P TP > D TP, another P rank writes the replicated latent; this
        one writes nothing and reports the request done rather than holding its
        blocks until the lease expires."""
        w, engine_id = self._mla_worker_writing_to(d_ranks=())
        w._xfer_blocks = MagicMock(side_effect=AssertionError("nothing to write"))

        w._xfer_blocks_for_req(req_id="p-req", meta=self._req(engine_id))

        assert w._pop_done_transfers(w._sending_transfers) == ({"p-req"}, set())


class TestPushPrefixCaching:
    """Partial prefix-cache hit on D: D preallocates only its *uncomputed*
    blocks, so on a partial hit it registers fewer blocks than P's full
    sequence. P must WRITE only the *tail* of its sequence into D's slots --
    mirroring pull-mode `_apply_prefix_caching` (end-trim), never a front-trim
    which would write P's cached prefix into D's uncomputed suffix slots.

    The trim runs inside `_xfer_blocks`, so these tests drive the real
    `_xfer_blocks_for_req` path and stub only the NIXL WRITE. With one region
    and 1:1 ratios `_compute_desc_ids` is the identity map, so the descs
    captured from `make_prepped_xfer` are exactly the (trimmed) block IDs.
    """

    @staticmethod
    def _worker_driving_xfer(
        monkeypatch: pytest.MonkeyPatch, engine_id: str = "decode-engine"
    ):
        from types import SimpleNamespace

        w = _StubWriterWorker.fresh()
        w._has_mamba = False
        w.use_mla = False
        w.block_size = 16
        w.num_regions = 1
        w._physical_blocks_per_logical_kv_block = 1

        w.transfer_topo = MagicMock()
        w.transfer_topo.get_engine_info.return_value = SimpleNamespace(
            remote_physical_blocks_per_logical=1,
            remote_block_size=16,
            remote_tp_size=1,
        )
        w.transfer_topo.tp_ratio.return_value = 1
        assert isinstance(w.transfer_topo, MagicMock)
        w.transfer_topo.block_size_ratio.return_value = 1
        w.source_ranks = {engine_id: [(0,)]}
        w._remote_physical_blocks_per_group = {engine_id: [1]}
        stage = remote_stage(w, engine_id)
        w.remote_group_ids = {engine_id: [0]}
        stage.pairs = region_pairs_by_index(1)
        stage.xfer_side_handles = {0: 5000}
        # One whole-block desc per block on both sides, so desc ids are the
        # block ids.
        stage.desc_starts = {
            0: {
                0: (
                    np.array([0], dtype=np.int32),
                    np.array([0], dtype=np.int32),
                )
            }
        }
        stage.local_descs = MagicMock(handle=2000)

        # Stub only the NIXL WRITE; kernel expansion, prefix-cache trim, desc
        # computation and count assertions all run for real.
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.make_prepped_xfer.return_value = 7
        monkeypatch.setattr(w, "_ensure_handshake", lambda *a, **k: None)
        monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda x, ratio: x)
        return w, engine_id

    @staticmethod
    def _written_block_ids(w) -> tuple[list[int], list[int]]:
        """Return the (local, remote) block IDs handed to the NIXL WRITE."""
        args, _ = w.nixl_wrapper.make_prepped_xfer.call_args
        # ("WRITE", local_handle, local_descs, remote_handle, remote_descs)
        return list(args[2]), list(args[4])

    def test_partial_prefix_hit_end_trims_producer_blocks(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """D registered only its 2 uncomputed suffix blocks; P finished the
        full 5-block sequence. P must WRITE its LAST 2 blocks into D's slots."""
        w, _ = self._worker_driving_xfer(monkeypatch=monkeypatch)
        reg = _registration_data("req-pc", local_block_ids=([500, 501],))

        NixlPushConnectorWorker._start_push_kv(
            w, "req-pc", ([10, 11, 12, 13, 14],), reg
        )

        local, remote = self._written_block_ids(w)
        # End-trim (suffix), NOT front-trim: [13, 14], not [10, 11].
        assert local == [13, 14]
        assert remote == [500, 501]

    def test_no_prefix_hit_leaves_blocks_untrimmed(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Equal counts (no prefix cache hit on D): nothing is trimmed."""
        w, _ = self._worker_driving_xfer(monkeypatch=monkeypatch)
        reg = _registration_data("req-full", local_block_ids=([500, 501, 502],))

        NixlPushConnectorWorker._start_push_kv(w, "req-full", ([10, 11, 12],), reg)

        local, remote = self._written_block_ids(w)
        assert local == [10, 11, 12]
        assert remote == [500, 501, 502]
        assert len(w.xfer_stats.data["prepare_duration"]) == 1

    @pytest.mark.parametrize("groups_match", [False, True])
    def test_push_requires_each_layer_in_the_same_cache_group(
        self, groups_match, monkeypatch
    ):
        """A layer in another cache group on D is refused."""
        w, engine_id = self._worker_driving_xfer(monkeypatch=monkeypatch)
        # Group 0 of the peer != our group 0 means the layouts differ.
        w.remote_group_ids[engine_id] = [0] if groups_match else [1]
        reg = _registration_data("req-groups", local_block_ids=([500, 501],))

        if not groups_match:
            with pytest.raises(NotImplementedError, match="cache-group layouts"):
                NixlPushConnectorWorker._start_push_kv(
                    w, "req-groups", ([10, 11],), reg
                )
            w.nixl_wrapper.make_prepped_xfer.assert_not_called()
            return

        NixlPushConnectorWorker._start_push_kv(w, "req-groups", ([10, 11],), reg)

        local, remote = self._written_block_ids(w)
        assert local == [10, 11]
        assert remote == [500, 501]


def _agent_metadata(
    region_layers: list[list[str]],
    base_addresses: list[int],
    block_lens: list[int],
    block_strides: list[int] | None = None,
) -> NixlAgentMetadata:
    return NixlAgentMetadata(
        engine_id="remote-engine",
        agent_metadata=b"agent",
        kv_caches_base_addr=base_addresses,
        device_id=7,
        num_blocks=2,
        block_lens=block_lens,
        block_strides=list(block_lens if block_strides is None else block_strides),
        kv_cache_layout="LBHNC",
        block_size=16,
        attn_backend_name="FLASH_ATTN",
        physical_blocks_per_group=[1],
        region_members=region_layers,
    )


def _layer_routing_worker(
    region_layers: list[list[str]],
    group_by_layer: dict[str, int],
    pp_size: int = 2,
) -> _StubWriterWorker:
    worker = _StubWriterWorker.fresh()
    worker.pp_size = pp_size
    worker.dcp_size = 1
    worker.block_size = 16
    worker._has_mamba = False
    worker._is_hma_required = True
    worker.kv_cache_config = MagicMock(transfer_group_index_by_layer=group_by_layer)
    worker._group_spec_types = (AttentionSpec,) * (max(group_by_layer.values()) + 1)
    worker.transfer_topo = MagicMock()
    worker.region_group_ids = [group_by_layer[layers[0]] for layers in region_layers]
    worker.block_len_per_layer = [128] * len(region_layers)
    worker._set_region_layers(region_layers)
    return worker


def _prep_whole_blocks(worker, metadata, pairs, base_addresses) -> list[np.ndarray]:
    """Prepare desc lists moving every paired block whole with remote rank 0,
    and return them expanded to one row per block."""
    engine_id = metadata.engine_id
    num_remote = len(metadata.kv_caches_base_addr)
    stage = remote_stage(worker, engine_id)
    stage.pairs = pairs
    stage.byte_ranges = [
        {0: [(0, 0, worker.block_len_per_layer[local])]} for local in pair_locals(pairs)
    ]
    stage.region_num_blocks = metadata.region_num_blocks or (
        [metadata.num_blocks] * num_remote
    )
    worker.nixl_memory_type = "VRAM"
    worker.kv_caches_base_addr = {worker.engine_id: {worker.tp_rank: base_addresses}}
    worker.block_stride_per_layer = getattr(
        worker, "block_stride_per_layer", list(worker.block_len_per_layer)
    )
    worker.device_id = 0
    worker._mixed_mem_types = False
    worker.region_mem_types = ["VRAM"] * len(base_addresses)
    lists: list[np.ndarray] = []

    def prep_xfer_dlist(agent, descs, **_) -> int:
        lists.append(expand_strided_descs(descs))
        return len(lists) - 1

    worker.nixl_wrapper = MagicMock()
    worker.nixl_wrapper.prep_xfer_dlist.side_effect = prep_xfer_dlist
    worker._prep_descs(metadata, 0, "remote-agent", 1, stage)
    return lists


def test_layer_metadata_round_trip():
    metadata = _agent_metadata([["L0", "L1"]], [0x10000], [256])
    metadata.region_num_blocks = [4]
    metadata.region_group_ids = [0]
    metadata.region_mem_types = ["VRAM"]
    metadata.layer_group_ids = {"L0": 0, "L1": 0}

    encoded = msgspec.msgpack.encode(metadata)
    assert msgspec.msgpack.Decoder(NixlAgentMetadata).decode(encoded) == metadata


def test_push_requires_identical_block_sizes():
    worker = _layer_routing_worker([["L0"]], {"L0": 0})
    worker.pcp_size = 1
    worker._physical_blocks_per_logical_kv_block = 1
    metadata = _agent_metadata([["L0"]], [0x10000], [128])
    validate_remote_parallel_config(worker.pcp_size, worker.dcp_size, metadata)
    validate_push_block_sizes(worker, metadata)
    metadata.block_size = 32
    with pytest.raises(NotImplementedError, match="identical P/D block sizes"):
        validate_push_block_sizes(worker, metadata)


def test_pairing_keeps_a_pp_stage_s_regions():
    worker = _layer_routing_worker([["l2"], ["l3"]], {"l2": 0, "l3": 1})
    worker.block_len_per_layer = [65536, 32768]
    worker.region_num_blocks = [4, 8]
    metadata = _agent_metadata(
        [["l2"], ["l0"], ["l3"], ["l1"]],
        [0xC0000, 0xA0000, 0xD0000, 0xB0000],
        [65536, 65536, 32768, 32768],
        [131072, 131072, 65536, 65536],
    )
    metadata.region_num_blocks = [4, 6, 8, 10]
    metadata.region_group_ids = [0, 0, 1, 1]
    metadata.region_mem_types = ["VRAM"] * 4

    pairs, _ = worker._pair_regions(metadata)
    assert (pair_remotes(pairs), pair_locals(pairs), pair_groups(pairs)) == (
        [0, 2],
        [0, 1],
        [0, 1],
    )

    # Only the stage's layers are addressed on the peer.
    _, remote_descs = _prep_whole_blocks(worker, metadata, pairs, [0x1000, 0x80000])
    assert remote_descs.tolist() == [
        [0xC0000 + block * 131072, 65536, 7] for block in range(4)
    ] + [[0xD0000 + block * 65536, 32768, 7] for block in range(8)]


@pytest.mark.parametrize(
    ("local_num_blocks", "remote_num_blocks"),
    [([4, 4], [4, 4, 4]), ([4, 6], [3, 5, 7])],
)
def test_layer_descriptors_pair_layers_across_asymmetric_pp_split(
    local_num_blocks, remote_num_blocks
):
    """A PP split can leave each stage a different mix of attention types.

    Stage 1 owns L3 and L5 (full) and L4 (sliding). The consumer holds every
    layer in another order, so region indices cannot be paired positionally.
    """
    worker = _layer_routing_worker(
        [["L3"], ["L4"], ["L5"]], {"L3": 0, "L4": 1, "L5": 0}
    )
    worker.block_stride_per_layer = [256, 256, 512]
    worker.num_blocks = 4
    worker.region_num_blocks = [*local_num_blocks, local_num_blocks[0]]
    worker.device_id = 0

    consumer = _agent_metadata(
        [["L0"], ["L5"], ["L4"], ["L3"]],
        [0xA000, 0xB000, 0xC000, 0xD000],
        [128, 128, 128, 128],
        [256, 512, 1024, 256],
    )
    consumer.num_blocks = 4
    consumer.region_num_blocks = [*remote_num_blocks, remote_num_blocks[0]]
    pairs, _ = worker._pair_regions(consumer)

    # L5 -> remote region 1, L4 -> 2, L3 -> 3; region 0 holds no local layer.
    assert (pair_remotes(pairs), pair_locals(pairs)) == ([1, 2, 3], [2, 1, 0])

    # Every region moves whole blocks from remote rank 0.
    local_descs, remote_descs = _prep_whole_blocks(
        worker, consumer, pairs, [0x1000, 0x2000, 0x3000]
    )
    local_ids, remote_ids = worker._compute_desc_ids(
        remote_stage(worker, consumer.engine_id), 0, [[1, 2], [3]], [[0, 1], [2]]
    )
    assert len(local_descs) == sum(worker.region_num_blocks)
    assert len(remote_descs) == sum(consumer.region_num_blocks[1:])

    # Each pair addresses the same layer's blocks despite different orders
    # and strides. L3 and L5 use group 0; L4 uses group 1.
    assert sorted(
        zip(
            local_descs[local_ids].tolist(),
            remote_descs[remote_ids].tolist(),
            strict=True,
        )
    ) == [
        ([0x1100, 128, 0], [0xD000, 128, 7]),
        ([0x1200, 128, 0], [0xD100, 128, 7]),
        ([0x2300, 128, 0], [0xC800, 128, 7]),
        ([0x3200, 128, 0], [0xB000, 128, 7]),
        ([0x3400, 128, 0], [0xB200, 128, 7]),
    ]


@pytest.mark.parametrize(
    ("local_layers", "pp_size", "remote_layers", "error", "match"),
    [
        # Pairing by index would silently transfer stale KV, so a peer that
        # does not advertise its layers must fail the handshake instead.
        ([["a"]], 2, [], RuntimeError, "did not advertise the layers"),
        ([["a"], ["b"]], 2, [["a"]], RuntimeError, "does not hold the KV layers"),
        # Only a PP stage may hold a slice of the peer's layers.
        ([["a"]], 1, [["a"], ["b"]], RuntimeError, "has no counterpart here"),
    ],
)
def test_pairing_rejects_unpairable_peers(
    local_layers, pp_size, remote_layers, error, match
):
    worker = _layer_routing_worker(local_layers, {"a": 0, "b": 0}, pp_size=pp_size)
    num_regions = max(len(remote_layers), 1)
    metadata = _agent_metadata(
        remote_layers,
        [0xA000 + 0x1000 * i for i in range(num_regions)],
        [128] * num_regions,
    )

    with pytest.raises(error, match=match):
        worker._pair_regions(metadata)


@pytest.mark.parametrize(
    "field",
    [
        "block_lens",
        "region_num_blocks",
        "region_group_ids",
        "region_mem_types",
    ],
)
def test_pairing_rejects_inconsistent_region_geometry(field):
    worker = _layer_routing_worker([["a"], ["b"]], {"a": 0, "b": 0})
    metadata = _agent_metadata([["a"], ["b"]], [0xA000, 0xB000], [128, 128])
    setattr(metadata, field, [])

    with pytest.raises(RuntimeError, match="metadata of different lengths"):
        worker._pair_regions(metadata)


def test_push_requires_equal_dcp():
    """Push pairs DCP shards rank to rank; unequal shard counts are the pull
    path's job."""
    worker = _layer_routing_worker([["a"]], {"a": 0})
    worker.dcp_size = 2
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.get_engine_info.return_value = MagicMock(
        remote_tp_size=1, remote_dcp_size=1
    )
    metadata = _agent_metadata([["a"]], [0xA000], [128])
    metadata.dcp_size = 1

    with pytest.raises(NotImplementedError, match="same DCP size"):
        validate_remote_agent_handshake(
            worker, metadata, remote_tp_size=1, remote_dcp_size=1
        )


@pytest.mark.parametrize(
    ("local_block_size", "remote_block_size", "remote_tp_size", "error"),
    [
        (32, 16, 1, "identical P/D block sizes"),
        (16, 32, 1, "identical P/D block sizes"),
        (16, 16, 2, "decode TP greater"),
    ],
)
def test_layer_handshake_rejects_unsupported_geometry(
    local_block_size: int, remote_block_size: int, remote_tp_size: int, error: str
):
    """Reject unsupported peers without registering agents or transfer state."""
    metadata = _agent_metadata([["a"]], [0xA000], [128])
    metadata.block_size = remote_block_size
    worker = _layer_routing_worker([["a"]], {"a": 0})
    worker.block_size = local_block_size
    worker.block_len_per_layer = [128]
    worker.use_mla = False
    worker.nixl_wrapper = MagicMock()
    worker.kv_caches_base_addr = defaultdict(dict)
    worker.dst_num_blocks = {}
    worker.source_ranks = {}
    worker.transfer_topo = TransferTopology(
        tp_rank=0,
        tp_size=1,
        block_size=local_block_size,
        engine_id=worker.engine_id,
        is_mla=False,
        is_mamba=False,
        total_num_kv_heads=8,
        attn_backends=[],
    )

    with pytest.raises(NotImplementedError, match=error):
        worker.add_remote_agent(metadata, remote_tp_size=remote_tp_size)
    worker.nixl_wrapper.add_remote_agent.assert_not_called()
    worker.nixl_wrapper.prep_xfer_dlist.assert_not_called()
    assert not worker.source_ranks
    assert not worker.dst_num_blocks
    assert not worker.kv_caches_base_addr
    with pytest.raises(KeyError):
        worker.transfer_topo.get_engine_info(metadata.engine_id)


class TestUnmatchedPushRegEviction:
    """Verify unmatched P-side PUSH_REG entries are evicted rather than leaked."""

    def test_large_timeout_does_not_overflow_writer_wait(self):
        w = _StubWriterWorker.fresh(push_registration_timeout=float("inf"))
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.get_new_notifs.return_value = {}
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(_registration_data("d"))
        )

        class StopAfterWait(threading.Event):
            def wait(self, timeout=None):
                w._push_writer_stop.set()
                assert timeout == threading.TIMEOUT_MAX
                return True

        w._push_writer_wake = StopAfterWait()
        w._push_writer_loop()

    @pytest.mark.parametrize("abort_first", [True, False])
    def test_eviction_fails_recv_after_all_writers_finish(self, abort_first):
        """A failure from one P stage must not free blocks another is writing."""
        p = _StubWriterWorker.fresh(push_registration_timeout=0)
        p.nixl_wrapper = MagicMock()
        p._remote_agents["decode-engine"] = {(0, 0): "d0", (0, 1): "d1"}
        p.source_ranks = {"decode-engine": [(0,), (0,)]}
        reg = _registration_data("d:req", decode_tp_size=2, local_block_ids=([0],))
        p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg))
        p._evict_expired_pending_registrations()
        p.nixl_wrapper.send_notif.assert_called_once()
        call = p.nixl_wrapper.send_notif.call_args
        assert call.args == ("d0",)

        d = TestPushWriterNotifs._pollable_worker()
        d._report_invalid_block_ids = True
        meta = _recv_metadata("prefill-engine", "d:req")
        d._recving_metadata.update(meta.reqs_to_recv)
        d._push_senders["prefill-engine"] = {0: 1, 1: 1}
        abort = ("p0", call.kwargs["notif_msg"])
        done = ("p1", b"d:req:1")
        first, last = (abort, done) if abort_first else (done, abort)
        d._pending_completion_notifs.put(first)
        d._pending_completion_notifs.put(first)
        assert not d.get_transfer_results().finished_recving
        assert not d.get_block_ids_with_load_errors()
        d._pending_completion_notifs.put(last)
        result = d.get_transfer_results()
        assert result.failed_recving == result.finished_recving == {"d:req"}
        assert d.get_block_ids_with_load_errors() == {0}
        assert not d.get_transfer_results().finished_recving

    def test_late_replica_cannot_write_after_abort(self):
        """An extra D rank must not revive an already expired transfer."""
        w = _StubWriterWorker.fresh(push_registration_timeout=0)
        w.nixl_wrapper = MagicMock()
        w._remote_agents["decode-engine"] = {(0, 0): "d0", (0, 1): "d1"}
        w.source_ranks = {"decode-engine": [(0, 1)]}
        w.transfer_topo = TransferTopology(
            tp_rank=0,
            tp_size=1,
            block_size=16,
            engine_id="prefill-engine",
            is_mla=True,
            is_mamba=False,
            total_num_kv_heads=8,
            attn_backends=[],
        )
        reg = _registration_data("d", decode_tp_size=2)

        def register(rank: int):
            d = _StubWriterWorker.fresh()
            d.world_size, d.tp_rank = 2, rank
            d.nixl_wrapper = MagicMock()
            d._remote_agents["prefill-engine"] = {(0, 0): "p"}
            d._do_send_reg_notif("d", reg)
            notif = d.nixl_wrapper.send_notif.call_args.kwargs["notif_msg"]
            w._handle_push_reg_notif(notif)

        register(0)
        w._evict_expired_pending_registrations()
        assert w.nixl_wrapper.send_notif.call_count == 2

        w._handle_finished_blocks("p", ([1],), "xfer-0")
        register(1)
        assert not w.start_push_calls

    def test_sibling_replaces_unmatched_registration(self):
        w = TestPushWriterNotifs._pollable_worker()
        w._remote_agents["decode-engine"] = {(0, 0): "d0"}
        w.source_ranks = {"decode-engine": [(0,)]}
        for rid in ("first", "second", "second"):
            w._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(_registration_data(rid))
            )
        w._handle_finished_blocks("p", ([1],), "xfer-0")
        assert [reg["request_id"] for _, _, reg in w.start_push_calls] == ["second"]
        w.nixl_wrapper.send_notif.assert_called_once_with(
            "d0", notif_msg=PUSH_ABORT_NOTIF_PREFIX + b"first"
        )

    def test_sibling_abort_during_deferred_write(self):
        """Two answers share a transfer ID but need distinct terminal notifs."""
        w = _StubWriterWorker.fresh(push_registration_timeout=0)
        w.nixl_wrapper = MagicMock()
        w._handshake_futures = {"decode-engine": Future()}
        w._reqs_to_process.add("p")
        NixlPushConnectorWorker._do_start_push_kv(
            w, "p", ([1],), _registration_data("d-writing")
        )
        reg = _registration_data("d-aborted")
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg))
        w._remote_agents["decode-engine"] = {(0, 0): "d0"}
        w.source_ranks = {"decode-engine": [(0,)]}
        w._evict_expired_pending_registrations()
        assert not w._pending_d_registrations
        w.nixl_wrapper.send_notif.assert_called_once_with(
            "d0", notif_msg=PUSH_ABORT_NOTIF_PREFIX + b"d-aborted"
        )

    def test_lease_expires_during_reverse_handshake(self):
        w = TestPushWriterNotifs._pollable_worker()
        w._reqs_to_process.add("p")
        w._reqs_to_send["p"] = time.perf_counter() - 1
        w.expected_consumer_notifications_by_req = {}
        handshake: Future = Future()
        w._handshake_futures = {"decode-engine": handshake}
        NixlPushConnectorWorker._do_start_push_kv(
            w, "p", ([1],), _registration_data("d")
        )
        assert TestPushWriterNotifs._step(w).finished_sending == {"p"}
        w._remote_agents["decode-engine"] = {(0, 0): "d0"}
        w.source_ranks = {"decode-engine": [(0,)]}
        handshake.set_result((w._remote_agents["decode-engine"], 0.0))
        NixlPushConnectorWorker._do_start_push_kv(
            w, *w._deferred_push_inbox.get_nowait()
        )
        assert not w._inflight_pushes
        w.nixl_wrapper.send_notif.assert_called_once_with(
            "d0", notif_msg=PUSH_ABORT_NOTIF_PREFIX + b"d"
        )

    def test_aborted_prefill_evicts_stashed_push_reg_immediately(self):
        """When P aborts a prefill request after D already sent PUSH_REG,
        the scheduler notifies the worker and the writer drops the stashed
        registration immediately without waiting for the TTL."""
        from vllm.v1.request import RequestStatus

        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        p_req = _make_request(
            request_id="req-p-abort", is_d_side=False, transfer_id="xfer-abort"
        )
        p_req.status = RequestStatus.FINISHED_ABORTED

        delay_free, transfer_params = sched.request_finished(p_req, ([1, 2],))
        assert delay_free is False
        assert transfer_params is None
        assert "req-p-abort" in sched._reqs_not_processed
        assert "xfer-abort" in sched._aborted_push_transfer_ids
        assert sched.has_pending_push_work() is True

        scheduler_output = MagicMock()
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = MagicMock(
            req_ids=[], resumed_req_ids=set()
        )
        with patch.object(
            sched.__class__.__mro__[1],
            "build_connector_meta",
            return_value=NixlConnectorMetadata(),
        ):
            meta = sched.build_connector_meta(scheduler_output)

        assert meta.push_aborted_transfer_ids == {"xfer-abort"}
        assert sched._aborted_push_transfer_ids == set()
        assert sched.has_pending_push_work() is False

        # Drive the real writer loop with a long TTL to prove immediate eviction.
        w = _StubWriterWorker.fresh(push_registration_timeout=480.0)
        w.nixl_wrapper = MagicMock()
        w._step_housekeeping = MagicMock()  # type: ignore[method-assign]
        w._send_heartbeats = MagicMock()  # type: ignore[method-assign]

        reg = _registration_data("req-d-abort", transfer_id="xfer-abort")
        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg)
        handshake: Future = Future()
        w._handshake_futures = {"decode-engine": handshake}
        waiting = threading.Event()
        w.nixl_wrapper.get_new_notifs.side_effect = lambda: waiting.set() or {}
        sent = threading.Event()
        w.nixl_wrapper.send_notif.side_effect = lambda *a, **kw: sent.set()
        w._handle_push_reg_notif(notif)
        assert "xfer-abort" in w._pending_d_registrations
        assert "xfer-abort" in w._pending_d_registration_deadlines

        w.start_load_kv(meta)

        t = threading.Thread(target=w._push_writer_loop, daemon=True)
        t.start()
        try:
            assert waiting.wait(timeout=2.0)
            assert not sent.is_set()
            w._remote_agents["decode-engine"] = {(0, 0): "d0"}
            w.source_ranks = {"decode-engine": [(0,)]}
            handshake.set_result((w._remote_agents["decode-engine"], 0.0))
            assert sent.wait(timeout=2.0)
            assert w._pending_d_registrations == {}
            assert w._pending_d_registration_deadlines == {}
            d = TestPushWriterNotifs._pollable_worker()
            d._report_invalid_block_ids = False
            meta = _recv_metadata("prefill-engine", "req-d-abort")
            d._recving_metadata.update(meta.reqs_to_recv)
            d._push_senders["prefill-engine"] = {0: 1}
            abort = w.nixl_wrapper.send_notif.call_args.kwargs["notif_msg"]
            d._pending_completion_notifs.put(("p", abort))
            assert d.get_transfer_results().failed_recving == {"req-d-abort"}
        finally:
            w._push_writer_stop.set()
            w._push_writer_wake.set()
            t.join(timeout=2)

    def test_push_reg_after_prefill_lease_expiry_is_evicted_by_ttl(self, caplog):
        """A PUSH_REG arriving after P's lease has expired (so finished blocks
        were already evicted) must be dropped once its TTL elapses, even when
        the engine is otherwise idle."""
        caplog.set_level(
            logging.WARNING,
            logger="vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker",
        )
        w = _StubWriterWorker.fresh(push_registration_timeout=0.05)
        w.nixl_wrapper = MagicMock()
        w._remote_agents["decode-engine"] = {(0, 0): "d0"}
        w.source_ranks = {"decode-engine": [(0,)]}

        # Simulate P finishing blocks, then lease expiring and evicting them.
        w._handle_finished_blocks("req-p-exp", ([10, 11],), "xfer-late")
        w._evict_finished_inbox.put("req-p-exp")

        late_notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-d-late", transfer_id="xfer-late")
        )
        delivered = False

        def _get_notifs():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"decode-agent": [late_notif]}
            return {}

        w.nixl_wrapper.get_new_notifs.side_effect = _get_notifs

        stashed = threading.Event()
        evicted = threading.Event()
        orig_handle = w._handle_push_reg_notif
        orig_evict = w._evict_expired_pending_registrations

        def _track_handle(notif: bytes) -> None:
            orig_handle(notif)
            if "xfer-late" in w._pending_d_registrations:
                stashed.set()

        def _track_evict() -> None:
            had = "xfer-late" in w._pending_d_registrations
            orig_evict()
            if had and "xfer-late" not in w._pending_d_registrations:
                evicted.set()

        w._handle_push_reg_notif = _track_handle  # type: ignore[method-assign]
        w._evict_expired_pending_registrations = _track_evict  # type: ignore[method-assign]

        t = threading.Thread(target=w._push_writer_loop, daemon=True)
        t.start()
        try:
            # First wake delivers the eviction and late PUSH_REG; no further
            # wakeups are sent so eviction must be driven by the writer's
            # deadline-bounded wait.
            w._push_writer_wake.set()
            assert stashed.wait(timeout=2.0), "late PUSH_REG was never stashed"
            assert evicted.wait(timeout=2.0), (
                "unmatched PUSH_REG after lease expiry was not evicted"
            )
            assert w._push_finished_blocks == {}
            assert w._pending_d_registrations == {}
            assert w._pending_d_registration_deadlines == {}
            assert w.start_push_calls == []
            assert "xfer-late" in caplog.text
        finally:
            w._push_writer_stop.set()
            w._push_writer_wake.set()
            t.join(timeout=2)

    def test_push_reg_arriving_after_abort_is_evicted_by_ttl(self):
        """If PUSH_REG arrives after P's abort eviction already ran, the TTL
        fallback still drops it."""
        w = _StubWriterWorker.fresh(push_registration_timeout=0.05)
        w.nixl_wrapper = MagicMock()
        w._remote_agents["decode-engine"] = {(0, 0): "d0"}
        w.source_ranks = {"decode-engine": [(0,)]}

        # Abort eviction runs in step 3c before the late PUSH_REG arrives in
        # step 4 of the same writer iteration.
        w._evict_pending_reg_inbox.put("xfer-post-abort")
        late_notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-d-post", transfer_id="xfer-post-abort")
        )
        delivered = False

        def _get_notifs():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"decode-agent": [late_notif]}
            return {}

        w.nixl_wrapper.get_new_notifs.side_effect = _get_notifs

        stashed = threading.Event()
        evicted = threading.Event()
        orig_handle = w._handle_push_reg_notif
        orig_evict = w._evict_expired_pending_registrations

        def _track_handle(notif: bytes) -> None:
            orig_handle(notif)
            if "xfer-post-abort" in w._pending_d_registrations:
                stashed.set()

        def _track_evict() -> None:
            had = "xfer-post-abort" in w._pending_d_registrations
            orig_evict()
            if had and "xfer-post-abort" not in w._pending_d_registrations:
                evicted.set()

        w._handle_push_reg_notif = _track_handle  # type: ignore[method-assign]
        w._evict_expired_pending_registrations = _track_evict  # type: ignore[method-assign]

        t = threading.Thread(target=w._push_writer_loop, daemon=True)
        t.start()
        try:
            w._push_writer_wake.set()
            assert stashed.wait(timeout=2.0), "post-abort PUSH_REG was never stashed"
            assert evicted.wait(timeout=2.0), (
                "post-abort PUSH_REG was not evicted by TTL"
            )
            assert w._pending_d_registrations == {}
            assert w._pending_d_registration_deadlines == {}
        finally:
            w._push_writer_stop.set()
            w._push_writer_wake.set()
            t.join(timeout=2)

    def test_duplicate_push_reg_preserves_monotonic_eviction_order(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Re-receiving PUSH_REG for transfer A refreshes its deadline and
        moves it behind transfer B so B still expires on time."""
        clock = [100.0]
        monkeypatch.setattr(time, "perf_counter", lambda: clock[0])

        w = _StubWriterWorker.fresh(push_registration_timeout=10.0)
        w.nixl_wrapper = MagicMock()
        w._remote_agents["decode-engine"] = {(0, 0): "d0"}
        w.source_ranks = {"decode-engine": [(0,)]}
        notif_a = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-a", transfer_id="xfer-a")
        )
        notif_b = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-b", transfer_id="xfer-b")
        )

        # t=100: A arrives (deadline 110).
        w._handle_push_reg_notif(notif_a)
        # t=102: B arrives (deadline 112).
        clock[0] = 102.0
        w._handle_push_reg_notif(notif_b)
        # t=105: duplicate A arrives (deadline refreshed to 115, after B).
        clock[0] = 105.0
        w._handle_push_reg_notif(notif_a)

        assert list(w._pending_d_registration_deadlines.keys()) == [
            "xfer-b",
            "xfer-a",
        ]

        # At t=112: B expires while A stays alive.
        clock[0] = 112.0
        w._evict_expired_pending_registrations()
        assert "xfer-b" not in w._pending_d_registrations
        assert "xfer-b" not in w._pending_d_registration_deadlines
        assert "xfer-a" in w._pending_d_registrations

        # At t=115: A expires too.
        clock[0] = 115.0
        w._evict_expired_pending_registrations()
        assert w._pending_d_registrations == {}
        assert w._pending_d_registration_deadlines == {}

    def test_matched_push_reg_clears_deadline(self):
        """Matching a stashed registration clears its deadline too."""
        w = _StubWriterWorker.fresh(push_registration_timeout=30.0)
        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-ok", transfer_id="xfer-ok")
        )
        w._handle_push_reg_notif(notif)
        assert "xfer-ok" in w._pending_d_registrations
        assert "xfer-ok" in w._pending_d_registration_deadlines

        w._handle_finished_blocks("req-p-ok", ([1, 2],), "xfer-ok")
        assert len(w.start_push_calls) == 1
        assert w._pending_d_registrations == {}
        assert w._pending_d_registration_deadlines == {}

    def test_finished_blocks_match_before_ttl_eviction_on_same_iteration(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """If P's finished blocks arrive in the inbox by the time the writer
        wakes at the registration's deadline, matching runs before eviction."""
        clock = [100.0]
        monkeypatch.setattr(time, "perf_counter", lambda: clock[0])

        w = _StubWriterWorker.fresh(push_registration_timeout=10.0)
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.get_new_notifs.return_value = {}

        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-buzzer", transfer_id="xfer-buzzer")
        )
        w._handle_push_reg_notif(notif)

        # Clock advances past deadline, AND finished blocks are already queued.
        clock[0] = 111.0
        w._reqs_to_process.add("req-p-buzzer")
        w._finished_blocks_inbox.put(("req-p-buzzer", ([3, 4],), "xfer-buzzer", None))

        matched = threading.Event()
        orig_do = w._do_start_push_kv

        def _track(*args):
            orig_do(*args)
            matched.set()

        w._do_start_push_kv = _track  # type: ignore[method-assign]

        t = threading.Thread(target=w._push_writer_loop, daemon=True)
        t.start()
        try:
            assert matched.wait(timeout=2.0), "finished blocks should match before TTL"
            assert w._pending_d_registrations == {}
            assert w._pending_d_registration_deadlines == {}
        finally:
            w._push_writer_stop.set()
            w._push_writer_wake.set()
            t.join(timeout=2)


class TestFarPush:
    def test_scheduler_arm_and_settle(self):
        cfg = create_vllm_config(
            kv_connector="NixlPushConnector", kv_role="kv_producer"
        )
        cfg.scheduler_config.async_scheduling = True
        cuda = MagicMock(is_cuda_alike=MagicMock(return_value=True))
        with patch.object(push_scheduler, "current_platform", cuda):
            sched = create_scheduler(cfg, num_blocks=10000)
        assert not sched.defer_block_free and sched.connector is not None
        reqs = []
        for i, n in ((1, 150), (2, 20), (3, 20)):
            r = create_request(request_id=i, num_tokens=n, do_remote_decode=True)
            assert r.kv_transfer_params is not None
            r.kv_transfer_params["transfer_id"] = f"xfer-{i}"
            reqs.append(r)
        sched.add_request(reqs[0])
        metas = [
            m
            for _ in range(3)
            if isinstance(
                m := sched.schedule().kv_connector_metadata, NixlConnectorMetadata
            )
        ]
        assert len(metas) == 3
        assert [m.push_armed_blocks for m in metas[:2]] == [{}, {}]
        assert len(metas[2].push_armed_blocks["id-1"][0][0]) == 10
        assert not sched.connector.can_preempt("id-1")

        sched.add_request(reqs[1])
        sched.add_request(reqs[2])
        out = sched.schedule()
        assert isinstance(out.kv_connector_metadata, NixlConnectorMetadata)
        assert {"id-2", "id-3"} <= set(out.kv_connector_metadata.push_armed_blocks)
        sched.finish_requests(reqs[2].request_id, RequestStatus.FINISHED_ABORTED)
        sched.update_from_output(out, create_model_runner_output([reqs[1]]))
        assert not sched.connector.can_preempt("id-1")
        assert sched.connector.can_preempt("id-2")
        assert sched.connector.can_preempt("id-3")
        meta = sched.schedule().kv_connector_metadata
        assert isinstance(meta, NixlConnectorMetadata)
        assert set(meta.reqs_to_send) == {"id-2"} and "id-3" in meta.reqs_not_processed
        assert not meta.push_finished_blocks and not meta.push_armed_blocks

    def test_worker_gate_commit_cancel_and_pcp(self, monkeypatch: pytest.MonkeyPatch):
        # Event gate + stop-during-sync abort.
        w, order, cuda = _StubWriterWorker.fresh(), [], MagicMock()
        w.device_id = 2
        ev = SimpleNamespace(
            record=lambda: order.append("r"), synchronize=lambda: order.append("s")
        )
        monkeypatch.setattr(push_worker, "current_platform", cuda)
        monkeypatch.setattr(push_worker.torch.cuda, "Event", lambda blocking: ev)
        monkeypatch.setattr(w, "_ensure_handshake", lambda *a, **k: None)
        monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda x, r: x)
        monkeypatch.setattr(w, "_xfer_blocks_for_req", lambda **kw: order.append("w"))
        m = NixlConnectorMetadata()
        m.push_armed_blocks = {"req-a": (([1, 2],), "xfer-a")}
        w.wait_for_save(m)
        _real_do_start_push_kv(w, "req-a", ([1, 2],), _registration_data("req-a"))
        assert order == ["r", "s", "w"] and cuda.set_device.called
        order.clear()
        ev_s = SimpleNamespace(record=lambda: None, synchronize=w._push_writer_stop.set)
        monkeypatch.setattr(push_worker.torch.cuda, "Event", lambda blocking: ev_s)
        m.push_armed_blocks = {"req-b": (([1, 2],), "xfer-b")}
        w.wait_for_save(m)
        _real_do_start_push_kv(w, "req-b", ([1, 2],), _registration_data("req-b"))
        assert order == [] and cuda.set_device.call_count == 1

        # Commit/cancel release + replicated-PCP cancel via public hooks.
        pw = TestPushWriterNotifs._pollable_worker()
        pw._send_heartbeats = MagicMock()  # type: ignore[method-assign]
        monkeypatch.setattr(push_worker.torch.cuda, "Event", lambda blocking: ev)
        arm = NixlConnectorMetadata()
        arm.reqs_in_batch = {"req", "req2"}
        arm.push_armed_blocks = {"req": (([1],), "xfer-1"), "req2": (([2],), "xfer-2")}
        pw.start_load_kv(arm)
        pw.wait_for_save(arm)
        pw._sending_transfers["req"], pw._inflight_pushes["req"] = [101], "d"
        pw._sending_transfers["req2"], pw._inflight_pushes["req2"] = [102], "d"
        pw.nixl_wrapper.check_xfer_state.side_effect = {101: "DONE", 102: "PROC"}.get
        assert pw.get_transfer_results().finished_sending == set()
        assert pw._armed_pushes["req"] and "req" not in pw._sending_transfers
        settle = NixlConnectorMetadata()
        settle.reqs_to_send = {"req": time.perf_counter() + 30}
        settle.reqs_not_processed = {"req2"}
        pw.start_load_kv(settle)
        assert pw.get_transfer_results().finished_sending == {"req"}
        pw.nixl_wrapper.check_xfer_state.side_effect = lambda h: "ERR"
        assert (
            pw.get_transfer_results().finished_sending == {"req2"}
            and not pw._armed_pushes
        )

        rep = _StubWriterWorker.fresh()
        rep.pcp_rank, rep.pcp_dcp_sharded = 1, False
        rep._send_heartbeats = MagicMock()  # type: ignore[method-assign]
        rep.start_load_kv(arm)
        settle.reqs_not_processed = {"req2", "unarmed"}
        rep.start_load_kv(settle)
        assert (
            rep._replicated_pcp_done_sending == {"req", "req2"}
            and not rep._armed_pushes
        )

    @pytest.mark.parametrize("num_spec_blocks", [0, 2])
    def test_hybrid_mamba_arm_clips_ssm_and_settles(self, num_spec_blocks: int):
        import torch

        from vllm.v1.core.single_type_kv_cache_manager import MambaManager
        from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

        from .utils import make_kv_cache_group

        cfg = create_vllm_config(
            kv_connector="NixlPushConnector", kv_role="kv_producer"
        )
        cfg.scheduler_config.async_scheduling = True
        cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
        bs = cfg.cache_config.block_size
        attn = AttentionSpec(
            block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.float16
        )
        mamba = MambaSpec(
            shapes=((4, 3), (2, 8, 8)),
            dtypes=(torch.float16, torch.float32),
            block_size=bs,
        )
        mamba_cfg = MambaManager.config(
            enable_prefix_caching=True, num_speculative_blocks=num_spec_blocks
        )
        kv_cfg = KVCacheConfig(
            num_blocks=10000,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["attn.0"], attn),
                make_kv_cache_group(["mamba.0"], mamba, manager_config=mamba_cfg),
            ],
            hash_block_size=bs,
        )
        cuda = MagicMock(is_cuda_alike=MagicMock(return_value=True))
        with patch.object(push_scheduler, "current_platform", cuda):
            sched = create_scheduler(
                cfg, num_blocks=10000, kv_cache_config=kv_cfg, hash_block_size=bs
            )
        req = create_request(request_id=1, num_tokens=150, do_remote_decode=True)
        assert req.kv_transfer_params is not None
        req.kv_transfer_params["transfer_id"] = "xfer-1"
        sched.add_request(req)
        assert req.num_prompt_tokens == 149

        outs = []
        for _ in range(10):
            out = sched.schedule()
            outs.append(out)
            if req.num_computed_tokens >= req.num_prompt_tokens:
                break
            assert isinstance(out.kv_connector_metadata, NixlConnectorMetadata)
            assert out.kv_connector_metadata.push_armed_blocks == {}
        else:
            pytest.fail("Request did not finish prefill within bounded steps")

        assert len(outs) >= 3
        final_meta = outs[-1].kv_connector_metadata
        assert isinstance(final_meta, NixlConnectorMetadata)
        armed_blocks, armed_xfer = final_meta.push_armed_blocks[req.request_id]
        assert armed_xfer == "xfer-1" and len(armed_blocks[0]) == 10

        for pending in outs[:-1]:
            mro = create_model_runner_output([req])
            mro.sampled_token_ids = [[]]
            sched.update_from_output(pending, mro)
        sched.update_from_output(outs[-1], create_model_runner_output([req]))
        raw_post = sched.kv_cache_manager.get_block_ids_for_computed_tokens(
            req.request_id, req.num_prompt_tokens
        )
        running_state_id = raw_post[1][-1 - num_spec_blocks]
        assert running_state_id != 0
        assert armed_blocks == (raw_post[0], [running_state_id])

        meta = sched.schedule().kv_connector_metadata
        assert isinstance(meta, NixlConnectorMetadata)
        assert set(meta.reqs_to_send) == {req.request_id}
        assert not meta.push_finished_blocks and not meta.push_armed_blocks
