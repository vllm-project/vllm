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
from collections import defaultdict, deque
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
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _RemoteStage,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    PushFinishedMeta,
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
    remote_stage,
)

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
    req.prompt_token_ids = list(range(req.num_computed_tokens))
    req.num_prompt_tokens = len(req.prompt_token_ids)
    req.skip_reading_external_kv = False
    req.mm_features = []

    if is_d_side:
        # D-side request: do_remote_prefill=True -> prefill on a remote P.
        params: dict[str, Any] = {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "transfer_id": transfer_id,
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
            "transfer_id": transfer_id,
        }
    req.kv_transfer_params = params
    req.status = (
        RequestStatus.FINISHED_LENGTH_CAPPED if finished else RequestStatus.RUNNING
    )
    return req


class _BlocksMock:
    """Minimal stand-in for `KVCacheBlocks` used in update_state_after_alloc."""

    def __init__(self, block_ids: tuple[list[int], ...]):
        self._block_ids = block_ids
        # No block of the request was a prefix-cache hit.
        self.blocks = block_ids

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

    def test_p_side_request_finished_stages_blocks(self):
        """P holds the lease and ships the blocks in the next step."""
        sched = make_nixl_push_scheduler()
        _stub_sw_clipping(sched)

        request = _make_request(request_id="req-p-1", is_d_side=False)
        block_ids = ([20, 21, 22, 23],)

        delay, ret_params = sched.request_finished(request, block_ids)

        assert delay is True
        assert ret_params is not None
        assert ret_params["do_remote_prefill"] is True
        assert ret_params["do_remote_decode"] is False
        assert request.request_id in sched._pending_push_reqs
        assert request.request_id in sched._newly_finished_push_blocks
        assert request.request_id in sched._reqs_need_send  # lease armed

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

        assert meta.push_finished_blocks == {
            "req-p-1": PushFinishedMeta("xfer-0", ([4, 5, 6],), b"checksums")
        }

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
        assert meta.push_finished_blocks == {
            "req-p-9": PushFinishedMeta("xfer-9", ([4, 5, 6],), None)
        }
        # Staging dicts cleared.
        assert sched._push_pending_registrations == {}
        assert sched._newly_finished_push_blocks == {}
        # Lease bookkeeping kept until the WRITE completes.
        assert "req-p-9" in sched._pending_push_reqs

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
        assert "req-p-x" not in sched._pending_push_reqs
        assert "req-d-x" not in sched._push_registration_deadlines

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

    writes: list[str]
    write_calls: list[tuple[str, list[list[int]], str]]

    @classmethod
    def fresh(cls) -> Self:
        w = object.__new__(cls)

        # Push-specific state managed by NixlPushConnectorWorker.
        w._finished_pushes = set()
        w._sending_transfers_lock = threading.Condition()
        w._preempted_chunk_reqs = set()
        w._chunk_group_block_sizes = {}
        w._pending_d_registrations = {}
        w._received_kv_checksums = {}
        w._push_senders = defaultdict(dict)
        w._push_generators = {}
        w._push_failed_recvs = set()
        w._queued_push_items = deque()
        w._reg_send_inbox = queue.Queue()
        w._pending_format_notifs = queue.Queue()
        w._evict_finished_inbox = queue.Queue()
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
        w.xfer_stats = NixlKVConnectorStats()
        w._xfer_stats_lock = threading.Lock()
        w._has_packed_cache = False
        w._reqs_to_process = set()
        w._reqs_to_send = {}
        w._expired_send_reqs = set()
        w.source_ranks = {}
        w.remote_group_ids = {}
        w._remote_block_splits = {}
        w._remote_physical_blocks_per_group = {}
        w._physical_blocks_per_group = [1]
        w._replicated_pcp_done_sending = set()
        w.consumer_notification_counts_by_req = defaultdict(int)
        w.tp_rank = 0
        w.pcp_rank = 0
        w.pcp_dcp_sharded = False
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
        w._remote_stages = {}
        w._local_desc_lists = {}
        # Single non-hybrid attention group, matching the stub block id lists.
        w._has_mamba = False
        w._is_csa_linear = False
        w._group_spec_types = (AttentionSpec,)
        w._engine_ttl = 0.0
        w._engine_last_active = {}
        w._engine_by_address = {}
        w._inflight_pushes = {}
        w._next_held_lease_check = 0.0

        # WRITEs recorded by `_record_writes`.
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.get_new_notifs.return_value = {}
        w.write_calls = []
        return w


def _record_writes(w: _StubWriterWorker) -> None:
    """Record the WRITEs a push would issue instead of posting them (the P→D
    handshake counts as done)."""

    def issue(req_id, reg, local, remote, handles, notif):
        w.write_calls.append((req_id, list(local), reg["decode_engine_id"]))
        return True

    w._submit_blocks_for_req = issue
    w._logical_to_kernel_block_ids = lambda ids, ratio: ids
    w._ensure_handshake = lambda *a, **k: None


def _finished(
    blocks, transfer_id: str = "xfer-0", checksums: bytes | None = None
) -> PushFinishedMeta:
    """One request's finished block table as the scheduler hands it to the writer."""
    return PushFinishedMeta(transfer_id, blocks, checksums)


def _queue_finished(
    w: NixlPushConnectorWorker,
    items: dict[str, object],
    transfer_id: str = "xfer-0",
    checksums: bytes | None = None,
) -> None:
    """Hand the writer finished block tables the way `start_load_kv` does."""
    w._queued_push_items.append(
        (
            None,
            {
                req_id: _finished(blocks, transfer_id, checksums)
                for req_id, blocks in items.items()
            },
        )
    )


def _push_once(
    w: NixlPushConnectorWorker,
    req_id,
    blocks,
    registration_data,
    transfer_id: str = "xfer-0",
    checksums: bytes | None = None,
) -> bool:
    """P finishes `req_id` with `blocks` while D's registration is known."""
    w._logical_to_kernel_block_ids = lambda x, ratio: x
    w._reqs_to_process.add(req_id)
    w._reqs_to_send.setdefault(req_id, time.perf_counter() + 60)
    w._pending_d_registrations[transfer_id] = registration_data
    _queue_finished(w, {req_id: blocks}, transfer_id, checksums)
    return w._push_writer_step()


def _registration_data(
    request_id: str,
    *,
    transfer_id: str = "xfer-0",
    decode_engine_id: str = "decode-engine",
    decode_host: str = "10.0.0.2",
    decode_port: int = 5602,
    decode_tp_size: int = 1,
    local_block_ids=((100, 101, 102),),
    remote_engine_id: str = "prefill-engine",
    remote_host: str = "10.0.0.1",
    remote_port: int = 5601,
    remote_tp_size: int = 1,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "transfer_id": transfer_id,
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

    def test_partial_registration_fanout_keeps_receive_pending(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A producer that got the registration may still WRITE into D's blocks,
        so D must not report the receive failed while others were notified."""
        w, failures = self._reg_send_worker(monkeypatch=monkeypatch)
        w._remote_agents["prefill-engine"] = {(0, 0): "agent-0", (0, 1): "agent-1"}
        w.nixl_wrapper.send_notif.side_effect = [None, RuntimeError("send")]

        w._do_send_reg_notif("req-1", _registration_data("req-1"))

        assert failures == []
        assert w.nixl_wrapper.send_notif.call_count == 2
        assert w._failed_recv_reqs.empty()
        assert len(w.xfer_stats.data["num_failed_notifications"]) == 1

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
        _record_writes(w)
        w._reqs_to_process.add("req-A")
        # P had already finished; its blocks reached the writer via metadata.
        _queue_finished(w, {"req-A": ([200, 201, 202],)})
        w._push_writer_step()
        assert w.write_calls == []

        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-A")
        )
        w._handle_push_reg_notif(notif)
        w._push_writer_step()

        assert len(w.write_calls) == 1
        rid, local_ids, engine_id = w.write_calls[0]
        assert rid == "req-A"
        assert local_ids == [[200, 201, 202]]
        assert engine_id == "decode-engine"
        # The registration went to the request, not into the stash.
        assert w._pending_d_registrations == {}

    def test_handle_push_reg_stashes_when_no_finished_blocks_yet(self):
        """PUSH_REG arrives first (D registered first): stash, no fire."""
        w = _StubWriterWorker.fresh()
        _record_writes(w)

        notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(
            _registration_data("req-B")
        )
        w._handle_push_reg_notif(notif)
        w._push_writer_step()

        assert len(w.write_calls) == 0
        assert "xfer-0" in w._pending_d_registrations

    def test_pairs_by_transfer_id_when_prefill_finishes_first(self):
        # Given
        p_1, p_2 = "cmpl-shared-0-aaaaaaaa", "cmpl-shared-0-cccccccc"
        d_1, d_2 = "cmpl-shared-0-bbbbbbbb", "cmpl-shared-0-dddddddd"
        w = _StubWriterWorker.fresh()
        _record_writes(w)
        w._reqs_to_process.update((p_1, p_2))
        _queue_finished(w, {p_1: ([1],)}, transfer_id="xfer-1")
        w._push_writer_step()
        _queue_finished(w, {p_2: ([2],)}, transfer_id="xfer-2")
        w._push_writer_step()

        # When
        for d_id, transfer_id in ((d_2, "xfer-2"), (d_1, "xfer-1")):
            w._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX
                + msgspec.msgpack.encode(
                    _registration_data(
                        d_id, decode_engine_id=d_id, transfer_id=transfer_id
                    )
                )
            )
            w._push_writer_step()

        # Then
        assert w.write_calls == [(p_2, [[2]], d_2), (p_1, [[1]], d_1)]

    def test_pairs_by_transfer_id_when_registration_arrives_first(self):
        # Given
        p_1, p_2 = "cmpl-shared-0-aaaaaaaa", "cmpl-shared-0-cccccccc"
        d_1, d_2 = "cmpl-shared-0-bbbbbbbb", "cmpl-shared-0-dddddddd"
        w = _StubWriterWorker.fresh()
        _record_writes(w)
        for d_id, transfer_id in ((d_2, "xfer-2"), (d_1, "xfer-1")):
            w._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX
                + msgspec.msgpack.encode(
                    _registration_data(
                        d_id, decode_engine_id=d_id, transfer_id=transfer_id
                    )
                )
            )

        # When
        w._reqs_to_process.update((p_1, p_2))
        _queue_finished(w, {p_1: ([1],)}, transfer_id="xfer-1")
        w._push_writer_step()
        _queue_finished(w, {p_2: ([2],)}, transfer_id="xfer-2")
        w._push_writer_step()

        # Then
        assert w.write_calls == [(p_1, [[1]], d_1), (p_2, [[2]], d_2)]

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
        assert w.write_calls == []

        # Undecodable payload also dropped.
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + b"\xff\xff\xff")
        assert w.write_calls == []

    def test_same_request_id_on_two_decode_engines(self):
        # Given
        p_1, p_2 = "cmpl-shared-0-aaaaaaaa", "cmpl-shared-0-cccccccc"
        d_id = "cmpl-shared-0"
        w = _StubWriterWorker.fresh()
        _record_writes(w)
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
        w._reqs_to_process.update((p_1, p_2))
        _queue_finished(w, {p_1: ([1],)}, transfer_id="xfer-1")
        w._push_writer_step()
        _queue_finished(w, {p_2: ([2],)}, transfer_id="xfer-2")
        w._push_writer_step()

        # Then
        pushes = [(p_id, blocks, engine) for p_id, blocks, engine in w.write_calls]
        assert pushes == [(p_1, [[1]], "decode-1"), (p_2, [[2]], "decode-2")]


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
            "req-E": PushFinishedMeta("xfer-E", ([5, 6, 7],), None),
        }

        w.start_load_kv(meta)

        # Things are queued for the writer; nothing fires yet.
        assert w._reg_send_inbox.qsize() == 1
        assert len(w._queued_push_items) == 1
        assert w._push_writer_wake.is_set()
        assert w.write_calls == []

    @pytest.mark.parametrize("sharded", [False, True])
    def test_noncanonical_pcp_rank_only_pushes_distinct_shards(
        self, sharded, monkeypatch: pytest.MonkeyPatch
    ):
        w = _StubWriterWorker.fresh()
        w.pcp_rank = 1
        w.pcp_dcp_sharded = sharded
        monkeypatch.setattr(w, "_send_heartbeats", MagicMock())

        meta = NixlConnectorMetadata()
        meta.push_finished_blocks["req"] = PushFinishedMeta("xfer-0", ([1, 2],), None)
        meta.reqs_in_batch.add("req")
        meta.reqs_to_send["req"] = time.perf_counter() + 10

        w.start_load_kv(meta)

        assert (not w._queued_push_items) is (not sharded)
        assert ("req" in w._reqs_to_process) is sharded
        assert ("req" in w._reqs_to_send) is sharded
        assert w._push_writer_wake.is_set() is sharded
        assert w._replicated_pcp_done_sending == (set() if sharded else {"req"})
        assert isinstance(w._send_heartbeats, MagicMock)
        assert w._send_heartbeats.called is sharded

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
        # Rank 0 pushes; the writer reports the push once its WRITEs drain.
        rank0 = connectors[0].connector_worker
        with rank0._sending_transfers_lock:
            rank0._finished_pushes.add(req_id)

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
# blocking the writer thread: a push waits on the handshake's future, which
# wakes the writer once it resolves.
def test_push_waits_for_handshake_then_writes(monkeypatch: pytest.MonkeyPatch):
    """An in-flight handshake defers the WRITE (no NIXL op from the writer or
    the executor callback); once it resolves the writer is woken, and the next
    round issues the WRITE to the registered D request."""
    w = _StubWriterWorker.fresh()
    xfer_calls: list[tuple] = []
    monkeypatch.setattr(w, "_submit_blocks_for_req", lambda *a: xfer_calls.append(a))

    fut: Future = Future()
    monkeypatch.setattr(w, "_ensure_handshake", lambda *a, **k: fut)

    rd = _registration_data("req-hs", decode_engine_id="decode-engine")
    poll = _push_once(w, "req-hs", ([1, 2, 3],), rd)

    # Handshake pending -> nothing issued, no wake, and no polling either: the
    # future wakes the writer when it resolves.
    assert xfer_calls == []
    assert not w._push_writer_wake.is_set()
    assert not poll

    # Handshake completes: the writer is woken, but the callback issues no
    # WRITE itself (wrong thread for NIXL ops).
    fut.set_result(({(0, 0): "agent"}, 0.0))
    assert xfer_calls == []
    assert w._push_writer_wake.is_set()

    # Next round with the handshake now ready -> WRITE issued.
    monkeypatch.setattr(w, "_ensure_handshake", lambda *a, **k: None)
    w._push_writer_step()
    assert len(xfer_calls) == 1
    req_id, reg, local, remote, _handles, notif = xfer_calls[0]
    assert req_id == reg["request_id"] == "req-hs"
    assert reg["decode_engine_id"] == "decode-engine"
    assert local == ([1, 2, 3],) and remote == rd["local_block_ids"]
    # One WRITE for the whole request: it carries D's completion notif.
    assert notif == b"req-hs:1"


def test_push_dropped_on_handshake_failure():
    """Handshake raises: no WRITE or retry; the failure is logged and reported
    so P can reclaim its blocks without waiting for the lease."""
    w = _StubWriterWorker.fresh()
    xfer_calls: list[tuple] = []
    w._submit_blocks_for_req = lambda *a: xfer_calls.append(a)
    failures: list[dict[str, Any]] = []
    w._log_failure = lambda **kw: failures.append(kw)
    handshakes: list[int] = []

    fut: Future = Future()
    w._ensure_handshake = lambda *a, **k: handshakes.append(1) or fut

    _push_once(w, "req-fail", ([9],), _registration_data("req-fail"))
    fut.set_exception(RuntimeError("handshake boom"))
    w._push_writer_step()
    w._push_writer_step()

    assert xfer_calls == []
    assert len(failures) == 1
    assert failures[0]["failure_type"] == "push_handshake_failed"
    assert w._finished_pushes == {"req-fail"}
    assert not w._inflight_pushes
    assert len(handshakes) == 1
    # The handshake metric is counted once by _ensure_handshake's own
    # callback (stubbed out here); the push side must not double-record it.
    assert w.xfer_stats.data["num_failed_handshakes"] == []
    assert w.xfer_stats.data["num_failed_transfers"] == []


def test_writer_loop_drains_queued_push_items():
    """The writer loop drains `_queued_push_items` and pushes each request
    (event-driven, no polling)."""
    w = _StubWriterWorker.fresh()
    w.nixl_wrapper = MagicMock()
    w.nixl_wrapper.get_new_notifs.return_value = {}
    _record_writes(w)

    processed = threading.Event()
    record = w._submit_blocks_for_req

    def _tracked(*args):
        record(*args)
        processed.set()
        return True

    w._submit_blocks_for_req = _tracked  # type: ignore[method-assign]

    w._reqs_to_process.add("req-retry")
    w._pending_d_registrations["xfer-0"] = _registration_data("req-retry")
    _queue_finished(w, {"req-retry": ([1, 2],)})
    w._push_writer_wake.set()

    t = threading.Thread(target=w._push_writer_loop, daemon=True)
    t.start()
    try:
        assert processed.wait(timeout=2.0), "writer did not drain push inbox"
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        t.join(timeout=2)

    assert len(w.write_calls) == 1
    assert w.write_calls[0][0] == "req-retry"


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
    w._remote_stages = {}
    w.kv_caches_base_addr = {}
    w.dst_num_blocks = {}
    w.transfer_topo = None
    monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda blocks, ratio: blocks)
    w.writes = []

    def write(req_id, reg, local, remote, handles, notif=b""):
        w.writes.append(req_id)
        return True

    w._submit_blocks_for_req = write
    return w


def test_active_push_refreshes_engine_last_active(monkeypatch: pytest.MonkeyPatch):
    """The base `_ensure_handshake` refreshes liveness only on a new
    handshake, so an active push to an already-connected engine must refresh
    `_engine_last_active` itself or it is reaped mid-stream (S1)."""
    w, engine = TestPushWriterMlaReplication._mla_worker_writing_to(
        d_ranks=(0,), source_ranks=[(0,)]
    )
    w._ensure_handshake = lambda *a, **k: None
    w._xfer_blocks = MagicMock()
    stale = time.perf_counter() - 5.0
    w._engine_last_active[engine] = stale

    _push_once(w, "req", ([1, 2, 3],), _registration_data("req"))

    assert w._engine_last_active[engine] > stale
    w._xfer_blocks.assert_called_once()


@pytest.mark.parametrize("inflight", [False, True])
def test_stale_engine_evicted_on_push(inflight, monkeypatch: pytest.MonkeyPatch):
    """A push drives `_ensure_handshake` -> `_evict_stale_engines`, so a D
    engine silent past its TTL is reaped -- no _remote_agents / NIXL agent leak
    across D scale up/down (S1) -- unless WRITEs to it are still in flight."""
    w = _eviction_worker(engine_ttl=30.0, monkeypatch=monkeypatch)
    w._remote_agents["D-old"] = {(0, 0): "agent-D-old"}
    w._engine_last_active["D-old"] = time.perf_counter() - 10_000.0
    if inflight:
        w._inflight_pushes["req-old"] = "D-old"
    # The engine being pushed to is already connected.
    w._remote_agents["decode-engine"] = {(0, 0): "agent-decode"}

    _push_once(w, "req", ([1, 2, 3],), _registration_data("req"))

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
        w._push_writer_step()
        return w.get_transfer_results()

    def test_get_new_notifs_processes_forwarded_completion_notif(self):
        """Non-PUSH_REG notifs forwarded by the writer thread are drained
        on the engine main thread inside `_get_new_notifs`."""
        w = _StubWriterWorker.fresh()
        # Pretend the writer thread already forwarded a completion notif
        # for a request whose KV is being received.
        request_id = "req-recv-1"
        w._recving_metadata[request_id] = MagicMock(pp_size=1)
        # Compose the standard completion notif: req_id:tp_size.
        notif_msg = f"{request_id}:1".encode()
        w._pending_format_notifs.put(notif_msg)

        w._get_new_notifs()

        assert request_id in w._recving_transfers

    @pytest.mark.parametrize("with_checksums", [False, True])
    def test_completion_notif_delivers_kv_checksums(self, with_checksums: bool):
        """P's WRITE completion notif carries the request's KV checksums when
        the scheduler sent any; D reports them with the finished load."""
        producer, _ = TestPushPrefixCaching._worker_driving_xfer()
        _push_once(
            producer,
            "p-req",
            ([10],),
            _registration_data("d:req", local_block_ids=([500],)),
            checksums=b"checksums" if with_checksums else None,
        )
        notif = producer.nixl_wrapper.make_prepped_xfer.call_args.kwargs["notif_msg"]

        consumer = _StubWriterWorker.fresh()
        consumer._recving_metadata["d:req"] = MagicMock(
            remote=SimpleNamespace(engine_id="prefill-engine")
        )
        consumer._push_senders["prefill-engine"] = {0: 1}
        consumer._pending_format_notifs.put(notif)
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
        """Stub worker with the base state needed to poll real transfer results."""
        w = _StubWriterWorker.fresh()
        w.transfer_topo = MagicMock()
        w.nixl_wrapper = MagicMock()
        w.xfer_stats = MagicMock()
        w._log_failure = MagicMock()  # type: ignore[method-assign]
        w._invalid_block_ids = queue.Queue()
        w._pending_recv_notifs = {}
        w._replicated_pcp_done_sending = set()
        w._expired_send_reqs = set()
        w.use_host_buffer = False
        # Standalone terminal notifications target the handshaked write rank.
        w._remote_agents = {"decode-engine": {(0, 0): "agent-decode"}}
        w._remote_stages = {"decode-engine": {0: SimpleNamespace(pp_rank=0)}}
        w._push_write_target_ranks = lambda engine_id: [0]
        w._engine_last_active = {}
        w._inflight_pushes = {}
        w._chunk_group_block_sizes = {}
        return w

    def test_failed_recv_marker_follows_recving_metadata_lifetime(self):
        w = self._pollable_worker()
        w._recving_metadata["req-recv"] = MagicMock()
        w._push_failed_recvs.add("req-recv")

        w.get_transfer_results()
        assert w._push_failed_recvs == {"req-recv"}

        # Once the base worker has reclaimed the receive, a missing producer
        # notification must not leave its failure marker behind forever.
        w._recving_metadata.clear()
        w.get_transfer_results()
        assert not w._push_failed_recvs

    def _make_sending_req(self, w: _StubWriterWorker) -> str:
        request_id = "req-send-1"
        w._ensure_handshake = lambda *a, **k: None

        def write(rid, reg, local, remote, handles, notif):
            w._inflight_pushes[rid] = reg["decode_engine_id"]
            handles.extend([101, 102])
            return True

        w._submit_blocks_for_req = write
        w._reqs_to_send[request_id] = time.perf_counter() + 60
        _push_once(w, request_id, ([1, 2],), _registration_data(request_id))
        return request_id

    def test_failed_push_send_is_reported_after_draining(self):
        """A failed WRITE also releases P's blocks once every handle ends."""
        w = self._pollable_worker()
        request_id = self._make_sending_req(w)
        w.nixl_wrapper.check_xfer_state.side_effect = ["ERR", "DONE"]

        results = self._step(w)

        assert results.finished_sending == {request_id}
        assert request_id not in w._reqs_to_send
        assert request_id not in w._reqs_to_process
        # Both handles were cleaned up before the report.
        assert request_id not in w._inflight_pushes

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

        results = self._step(w)

        assert request_id not in results.finished_sending
        assert request_id in w._reqs_to_send
        # Only the finished WRITE was released; the other is still on the wire.
        assert w.nixl_wrapper.release_xfer_handle.call_count == 1
        assert w._evict_finished_inbox.empty()

        results = self._step(w)
        assert results.finished_sending == {request_id}
        assert request_id not in w._reqs_to_send
        assert request_id not in w._reqs_to_process
        assert w._evict_finished_inbox.get_nowait() == request_id
        assert self._step(w).finished_sending == set()
        assert w._evict_finished_inbox.empty()
        assert w.nixl_wrapper.release_xfer_handle.call_count == 2
        assert isinstance(w.xfer_stats, MagicMock)
        w.xfer_stats.record_kv_expired_req.assert_not_called()

    @pytest.mark.parametrize("sibling_state", ["ERR", "DONE"])
    def test_push_failure_is_reported_after_siblings_drain(self, sibling_state):
        """A failed push is reported only after its last sibling WRITE ends."""
        w = self._pollable_worker()
        request_id = self._make_sending_req(w)
        w.nixl_wrapper.check_xfer_state.side_effect = ["ERR", "PROC", sibling_state]

        assert self._step(w).finished_sending == set()
        # The failed WRITE was released; the sibling is still on the wire.
        assert w.nixl_wrapper.release_xfer_handle.call_count == 1
        assert self._step(w).finished_sending == {request_id}
        assert request_id not in w._inflight_pushes
        assert request_id not in w._reqs_to_send
        assert w._evict_finished_inbox.get_nowait() == request_id

    @pytest.mark.parametrize("release_fails", [False, True])
    def test_push_submission_failure_stops_remaining_ranks(
        self, release_fails, monkeypatch: pytest.MonkeyPatch
    ):
        """A submission error stops fanout and remains a terminal failure."""
        w, engine = TestPushWriterMlaReplication._mla_worker_writing_to(
            d_ranks=(0, 1), source_ranks=[(0, 1)]
        )
        request_id = "req-partial"
        w._ensure_handshake = lambda *a, **k: None
        w._log_failure = MagicMock()
        w.dst_num_blocks = {engine: 8, w.engine_id: 8}
        w.region_num_blocks = [8]
        monkeypatch.setattr(w, "_compute_desc_ids", MagicMock(return_value=([0], [0])))
        w.nixl_wrapper.make_prepped_xfer.return_value = 101
        w.nixl_wrapper.transfer.side_effect = RuntimeError("submit")
        if release_fails:
            w.nixl_wrapper.release_xfer_handle.side_effect = [
                RuntimeError("release"),
                None,
            ]
        w._reqs_to_send[request_id] = time.perf_counter() + 60
        _push_once(
            w,
            request_id,
            ([1],),
            _registration_data(request_id, local_block_ids=([2],)),
        )
        assert w.nixl_wrapper.transfer.call_count == 1
        assert len(w.xfer_stats.data["prepare_duration"]) == 1
        w.nixl_wrapper.check_xfer_state.return_value = "DONE"

        w._push_writer_step()
        # A handle whose release failed stays under the writer's care.
        assert w.nixl_wrapper.check_xfer_state.call_count == int(release_fails)
        assert w._finished_pushes == {request_id}
        assert request_id in w._reqs_to_send
        assert request_id not in w._inflight_pushes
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
        # Success and failure both report once their handles have drained.
        assert reported == {request_id}
        assert w._evict_finished_inbox.get_nowait() == request_id

        assert self._step(w).finished_sending == set()
        assert request_id not in w._reqs_to_send
        assert request_id not in w._inflight_pushes
        assert w._evict_finished_inbox.empty()

    def test_expired_lease_waits_for_submission(self, monkeypatch: pytest.MonkeyPatch):
        """A lease expiring while the request's WRITEs are being submitted
        keeps its blocks until the submission ends."""
        w = self._pollable_worker()
        request_id = "req-submit"
        w._reqs_to_send[request_id] = time.perf_counter() + 60
        w.expected_consumer_notifications_by_req = {}
        w._ensure_handshake = lambda *a, **k: None
        during: list[set[str]] = []

        def submit(req_id, reg, local, remote, handles, notif=b""):
            w._inflight_pushes[req_id] = reg["decode_engine_id"]
            handles.append(101)
            w._reqs_to_send[request_id] = time.perf_counter() - 1
            during.append(w.get_transfer_results().finished_sending)
            return True

        w._submit_blocks_for_req = submit
        _push_once(w, request_id, ([1],), _registration_data(request_id))

        assert during == [set()]
        # The WRITE is still in flight: the expired lease is held.
        assert w.get_transfer_results().finished_sending == set()
        # Once it is DONE the writer completes the push, and the lease goes.
        w.nixl_wrapper.check_xfer_state.return_value = "DONE"
        w._push_writer_step()
        assert w.get_transfer_results().finished_sending == {request_id}

    def test_released_request_is_not_pushed(self, monkeypatch: pytest.MonkeyPatch):
        """A registration arriving after the request's blocks were released
        must not WRITE from them."""
        w = self._pollable_worker()
        request_id = "req-late"
        w._submit_blocks_for_req = MagicMock()
        w._ensure_handshake = lambda *a, **k: None
        w._logical_to_kernel_block_ids = lambda x, ratio: x

        # Neither in `_reqs_to_process` nor in `_reqs_to_send`: released.
        w._pending_d_registrations["xfer-0"] = _registration_data(request_id)
        _queue_finished(w, {request_id: ([1],)})
        w._push_writer_step()

        w._submit_blocks_for_req.assert_not_called()
        assert not w._push_generators
        assert not w._inflight_pushes

    def test_request_released_before_write_is_not_pushed(self):
        """A request released after it was tracked, before D's registration
        arrived, must not WRITE from its blocks either."""
        w = self._pollable_worker()
        request_id = "req-gone"
        w._submit_blocks_for_req = MagicMock()
        w._ensure_handshake = lambda *a, **k: None
        w._logical_to_kernel_block_ids = lambda x, ratio: x
        w._reqs_to_process.add(request_id)
        _queue_finished(w, {request_id: ([1],)})
        w._push_writer_step()
        assert request_id in w._push_generators

        w._reqs_to_process.discard(request_id)
        w._pending_d_registrations["xfer-0"] = _registration_data(request_id)
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + msgspec.msgpack.encode(_registration_data(request_id))
        )
        w._push_writer_step()

        w._submit_blocks_for_req.assert_not_called()
        assert not w._push_generators
        assert not w._inflight_pushes

    def test_push_dst_engine_tracked_until_writes_finish(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """TTL eviction keeps a D engine while WRITEs to it are in flight."""
        w = self._pollable_worker()
        request_id = "req-dst"
        w._reqs_to_send[request_id] = time.perf_counter() + 60
        w.expected_consumer_notifications_by_req = {}
        w._ensure_handshake = lambda *a, **k: None

        def write(req_id, reg, local, remote, handles, notif=b""):
            w._inflight_pushes[req_id] = reg["decode_engine_id"]
            handles.append(101)
            return True

        w._submit_blocks_for_req = write
        _push_once(w, request_id, ([1],), _registration_data(request_id))
        assert w._engines_with_inflight_transfers() == {"decode-engine"}

        # The writer reaps the DONE WRITE, completes the push, and the main
        # thread reports it.
        w.nixl_wrapper.check_xfer_state.return_value = "DONE"
        w._push_writer_step()
        assert w._finished_pushes == {request_id}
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
        assert not sched._pending_push_reqs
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
        assert "req-empty" not in sched._pending_push_reqs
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
        assert "req-live" in sched._pending_push_reqs


class TestPushWriterNegative:
    """Failure / drop / idempotence paths in the writer thread."""

    def test_finished_push_waits_when_no_registration(self):
        w = _StubWriterWorker.fresh()
        w._reqs_to_process.add("req")
        _queue_finished(w, {"req": ([1],)})
        assert w._push_writer_step()
        assert "req" in w._push_generators
        assert not w._pending_d_registrations

    def test_push_uses_only_the_matching_transfer_id(self):
        """Another request's registration is left for its own P request."""
        w = _StubWriterWorker.fresh()
        _record_writes(w)
        w._pending_d_registrations["xfer-a"] = _registration_data(
            "d-a", transfer_id="xfer-a"
        )
        w._pending_d_registrations["xfer-b"] = _registration_data(
            "d-b", transfer_id="xfer-b"
        )
        w._reqs_to_process.add("req")
        _queue_finished(w, {"req": ([1],)}, transfer_id="xfer-b")
        w._push_writer_step()

        assert [call[0] for call in w.write_calls] == ["req"]
        assert list(w._pending_d_registrations) == ["xfer-a"]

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
        assert w.write_calls == []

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
        assert w.write_calls == []

    def test_registration_without_transfer_id_is_dropped(self, caplog):
        # Given
        caplog.set_level(
            logging.CRITICAL,
            logger=("vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker"),
        )
        w = _StubWriterWorker.fresh()

        # When
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + msgspec.msgpack.encode(
                _registration_data("cmpl-shared-0-bbbbbbbb", transfer_id=None)
            )
        )

        # Then
        assert w.write_calls == []
        assert w._pending_d_registrations == {}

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
        assert w.write_calls == []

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

    def test_failed_push_transfer_reports_terminal_result(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        w = _StubWriterWorker.fresh()
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.check_xfer_state.return_value = "ERR"
        w.xfer_stats = MagicMock()
        monkeypatch.setattr(w, "_log_failure", MagicMock())
        w._ensure_handshake = lambda *a, **k: None
        w._submit_blocks_for_req = lambda rid, reg, local, remote, handles, notif: (
            handles.append(17)
        )
        w._reqs_to_send["req-failed"] = time.perf_counter() + 30
        _push_once(w, "req-failed", ([1],), _registration_data("req-failed"))

        with patch.object(
            NixlPushConnectorWorker.__mro__[1],
            "get_transfer_results",
            return_value=KVConnectorTransferResults(),
        ):
            w._push_writer_step()
            results = w.get_transfer_results()

        assert results.finished_sending == {"req-failed"}
        assert results.finished_recving == set()
        assert "req-failed" not in w._inflight_pushes
        assert "req-failed" not in w._reqs_to_send
        assert "req-failed" not in w._reqs_to_process
        assert w._evict_finished_inbox.get_nowait() == "req-failed"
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
        w._pending_format_notifs.put(b"never-heard-of-you:1")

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
        assert len(w._queued_push_items) == 0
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
        w._pending_format_notifs.put(b"HB:req-a,req-unknown,req-b")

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
        """Each producer rank that WRITEs here sends one notif, and a PP-sharded
        producer spans several stages: D must collect them all before
        reporting the recv done."""
        w = _StubWriterWorker.fresh()
        request_id = "req-pp-2"
        w._recving_metadata[request_id] = MagicMock(
            pp_size=2, remote=SimpleNamespace(engine_id="p-engine")
        )
        w._push_senders["p-engine"] = {0: 1, 1: 1}
        notif = f"{request_id}:1".encode()

        # First stage: counted, not yet done.
        w._pending_format_notifs.put(notif)
        w._get_new_notifs()
        assert request_id not in w._recving_transfers
        assert w.consumer_notification_counts_by_req[request_id] == 1

        # Second (final) stage: now reported done.
        w._pending_format_notifs.put(notif)
        w._get_new_notifs()
        assert request_id in w._recving_transfers
        assert request_id not in w.consumer_notification_counts_by_req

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
    the producer must *WRITE* the latent into every D rank it handshook -- not
    write one and merely notify the rest, which would leave the un-written
    ranks decoding against stale KV.

    The handshake records, per cache group, the D ranks that take a byte range
    of it (_push_write_target_ranks): a replicated group lists every rank.
    """

    @staticmethod
    def _mla_worker_writing_to(d_ranks, source_ranks):
        engine_id = "decode-engine"
        w = _StubWriterWorker.fresh()
        w.nixl_wrapper = MagicMock()
        w.transfer_topo = MagicMock()
        w.transfer_topo.get_engine_info.return_value = SimpleNamespace(
            remote_tp_size=len(d_ranks),
            remote_block_size=16,
            remote_physical_blocks_per_logical=1,
        )
        w.source_ranks = {engine_id: source_ranks}
        w._remote_physical_blocks_per_group = {engine_id: [1] * len(source_ranks)}
        w._groups_match = lambda e: True
        w._single_remote_stage = lambda e: SimpleNamespace(
            pp_rank=0,
            xfer_side_handles={r: 1000 + r for r in d_ranks},
            local_descs=SimpleNamespace(handle=2000),
        )
        w._remote_agents = {engine_id: {(0, r): f"agent-{r}" for r in d_ranks}}
        w._reqs_to_process.add("p-req")
        w._reqs_to_send["p-req"] = time.perf_counter() + 60
        w._logical_to_kernel_block_ids = lambda block_ids, ratio: block_ids
        return w, engine_id

    def test_mla_hetero_tp_writes_every_d_rank(self):
        w, engine_id = self._mla_worker_writing_to(
            d_ranks=(0, 1), source_ranks=[(0, 1)]
        )

        written: list[int] = []

        def _fake_xfer(**kw):
            written.append(kw["remote_rank"])
            kw["out_handles"].append(1000 + kw["remote_rank"])

        w._xfer_blocks = _fake_xfer

        handles: list[int] = []
        w._submit_blocks_for_req(
            "p-req",
            _registration_data("d-req", decode_engine_id=engine_id),
            ([100, 101],),
            ([200, 201],),
            handles,
        )

        # Every handshook D rank must receive a real WRITE of the latent...
        assert sorted(written) == [0, 1]
        # ...and no rank may be fobbed off with a bare completion notif.
        assert w.nixl_wrapper.send_notif.call_count == 0
        # The caller owns every submitted handle; the writer tracks the push
        # as in flight without reporting it finished.
        assert sorted(handles) == [1000, 1001]
        assert w._inflight_pushes == {"p-req": engine_id}
        assert not w._finished_pushes

    def test_each_rank_gets_only_its_groups(self):
        """A sharded group goes only to the ranks covering it; a replicated
        one goes to all of them."""
        w, engine_id = self._mla_worker_writing_to(
            d_ranks=(0, 1), source_ranks=[(0, 1), (1,)]
        )

        writes = []

        def _fake_xfer(**kw):
            writes.append((kw["remote_rank"], kw["local_block_ids"]))
            kw["out_handles"].append(1000 + kw["remote_rank"])

        w._xfer_blocks = _fake_xfer

        handles: list[int] = []
        w._submit_blocks_for_req(
            "p-req",
            _registration_data("d-req", decode_engine_id=engine_id),
            ([10], [20]),
            ([50], [60]),
            handles,
        )

        assert writes == [(0, [[10], []]), (1, [[10], [20]])]
        assert sorted(handles) == [1000, 1001]

    def test_replica_rank_with_nothing_to_write_finishes_at_once(self):
        """With P TP > D TP, another P rank writes the replicated latent; this
        one writes nothing and reports the request done rather than holding its
        blocks until the lease expires."""
        w, engine_id = self._mla_worker_writing_to(d_ranks=(), source_ranks=[()])
        w._remote_agents[engine_id] = {(0, 0): "agent-0"}
        w._ensure_handshake = lambda *a, **k: None
        w._xfer_blocks = MagicMock(side_effect=AssertionError("nothing to write"))

        _push_once(
            w,
            "p-req",
            ([],),
            _registration_data(
                "d-req", decode_engine_id=engine_id, local_block_ids=([],)
            ),
        )

        assert w._finished_pushes == {"p-req"}
        w._xfer_blocks.assert_not_called()


class TestPushPrefixCaching:
    """Partial prefix-cache hit on D: D preallocates only its *uncomputed*
    blocks, so on a partial hit it registers fewer blocks than P's full
    sequence. P must WRITE only the *tail* of its sequence into D's slots --
    mirroring pull-mode `_apply_prefix_caching` (end-trim), never a front-trim
    which would write P's cached prefix into D's uncomputed suffix slots.

    The trim runs inside `_xfer_blocks`, so these tests drive the real
    `_submit_blocks_for_req` path and stub only the NIXL WRITE. With one region
    and 1:1 ratios `_compute_desc_ids` is the identity map, so the descs
    captured from `make_prepped_xfer` are exactly the (trimmed) block IDs.
    """

    @staticmethod
    def _worker_driving_xfer(engine_id: str = "decode-engine"):
        w = _StubWriterWorker.fresh()
        w.block_size = 16
        w.num_regions = 1

        w.transfer_topo = MagicMock()
        w.transfer_topo.get_engine_info.return_value = SimpleNamespace(
            remote_physical_blocks_per_logical=1,
            remote_block_size=16,
            remote_tp_size=1,
        )
        w.source_ranks = {engine_id: [(0,)]}
        w._remote_physical_blocks_per_group = {engine_id: [1]}
        w._groups_match = lambda e: True
        # One region at block level: desc id of local block b is b.
        w._remote_stages = {
            engine_id: {
                0: _RemoteStage(
                    pp_rank=0,
                    pairs=[],
                    layers=[],
                    region_num_blocks=[10_000],
                    xfer_side_handles={0: 5000},
                    desc_starts={
                        0: {0: (np.zeros(1, np.int32), np.zeros(1, np.int32))}
                    },
                    local_descs=SimpleNamespace(handle=2000),
                )
            }
        }
        w.dst_num_blocks = {engine_id: 10_000, w.engine_id: 10_000}
        w.region_num_blocks = [10_000]

        # Stub only the NIXL WRITE; kernel expansion, prefix-cache trim, desc
        # computation and count assertions all run for real.
        w.nixl_wrapper = MagicMock()
        w.nixl_wrapper.make_prepped_xfer.return_value = 7
        w._ensure_handshake = lambda *a, **k: None
        w._logical_to_kernel_block_ids = lambda x, ratio: x
        return w, engine_id

    @staticmethod
    def _written_block_ids(w) -> tuple[list[int], list[int]]:
        """Return the (local, remote) block IDs handed to the NIXL WRITE."""
        args, _ = w.nixl_wrapper.make_prepped_xfer.call_args
        # ("WRITE", local_handle, local_descs, remote_handle, remote_descs)
        return list(args[2]), list(args[4])

    def test_partial_prefix_hit_end_trims_producer_blocks(self):
        """D registered only its 2 uncomputed suffix blocks; P finished the
        full 5-block sequence. P must WRITE its LAST 2 blocks into D's slots."""
        w, _ = self._worker_driving_xfer()
        reg = _registration_data("req-pc", local_block_ids=([500, 501],))

        _push_once(w, "req-pc", ([10, 11, 12, 13, 14],), reg)

        local, remote = self._written_block_ids(w)
        # End-trim (suffix), NOT front-trim: [13, 14], not [10, 11].
        assert local == [13, 14]
        assert remote == [500, 501]

    def test_no_prefix_hit_leaves_blocks_untrimmed(self):
        """Equal counts (no prefix cache hit on D): nothing is trimmed."""
        w, _ = self._worker_driving_xfer()
        reg = _registration_data("req-full", local_block_ids=([500, 501, 502],))

        _push_once(w, "req-full", ([10, 11, 12],), reg)

        local, remote = self._written_block_ids(w)
        assert local == [10, 11, 12]
        assert remote == [500, 501, 502]
        assert len(w.xfer_stats.data["prepare_duration"]) == 1

    @pytest.mark.parametrize("groups_match", [False, True])
    def test_push_requires_each_layer_in_the_same_cache_group(self, groups_match):
        """A layer in a pooled remote region still receives its blocks; a layer
        in another cache group on D is refused."""
        w, _ = self._worker_driving_xfer()
        w._groups_match = lambda e: groups_match
        reg = _registration_data("req-groups", local_block_ids=([500, 501],))

        w._log_failure = MagicMock()  # type: ignore[method-assign]
        _push_once(w, "req-groups", ([10, 11],), reg)

        if not groups_match:
            # The refused push is logged and abandoned, not retried.
            w.nixl_wrapper.make_prepped_xfer.assert_not_called()
            failure = w._log_failure.call_args.kwargs
            assert failure["failure_type"] == "push_write_failed"
            assert "cache-group layouts" in str(failure["error"])
            assert w._finished_pushes == {"req-groups"}
            return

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
        assert len(metas[2].push_armed_blocks["id-1"].block_id[0]) == 10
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
        assert set(meta.reqs_to_send) == {"id-2"} and "id-3" in meta.push_cancelled_reqs
        assert not meta.push_finished_blocks and not meta.push_armed_blocks

    def test_replicated_pcp_settles_committed_and_cancelled_sends(self):
        rep = _StubWriterWorker.fresh()
        rep.pcp_rank = 1
        settle = NixlConnectorMetadata()
        settle.reqs_to_send = {"req": time.perf_counter() + 30}
        settle.push_cancelled_reqs = {"req2"}
        settle.reqs_not_processed = {"unarmed"}
        rep.start_load_kv(settle)
        assert rep._replicated_pcp_done_sending == {"req", "req2"}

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
        armed = final_meta.push_armed_blocks[req.request_id]
        armed_blocks, armed_xfer = armed.block_id, armed.transfer_id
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
