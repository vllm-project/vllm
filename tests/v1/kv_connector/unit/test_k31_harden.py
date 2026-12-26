# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[KV-harden] Transfer-failure safety nets (nixl/k31_harden.py).

Each test drives one failure mode seen in two long GB300 runs (an
RDMA fault that left NIXL endpoints dead) and checks that it resolves within a
bound instead of holding KV blocks forever:

* D: a recv whose PUSH_REG never reached P fails at the bound.
* D: a recv whose PUSH_REG may have reached P stops heartbeating and offering
  its blocks at the bound, and fails after the quarantine.
* D: a pull recv with a read in flight fails once the read is released.
* D: blockless stand-in recvs (aborted requests) are never reported.
* P: heartbeats cannot extend a send lease past its cap.
* P: a failed push gives its blocks back after the grace period.
* P: a WRITE in flight past its bound is released and treated as failed, and
  one that cannot be released keeps its blocks.
* P: D registrations that never match are dropped.
"""

from __future__ import annotations

import queue
import time
from unittest.mock import MagicMock

import msgspec
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import k31_harden
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    HeartbeatInfo,
    NixlConnectorMetadata,
    ReqMeta,
)

from .test_nixl_push_connector import (  # noqa: F401 (fixture used by imported tests)
    TestPushWriterNotifs,
    k31_recover_off,
    _registration_data,
    _StubWriterWorker,
)


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# ------------------------------------------------------------------ #
#  Pure bookkeeping                                                    #
# ------------------------------------------------------------------ #


class TestRecvWatchdog:
    def _wd(self, clock, timeout=60.0, quarantine=185.0):
        return k31_harden.RecvWatchdog(
            timeout_s=timeout, quarantine_s=quarantine, clock=clock
        )

    def test_not_due_before_bound(self):
        clock = FakeClock()
        wd = self._wd(clock)
        wd.track("r")
        clock.advance(59)
        assert wd.poll({"r"}) == []
        assert wd.due() == []

    def test_unsent_registration_fails_at_bound(self):
        clock = FakeClock()
        wd = self._wd(clock)
        wd.track("r")
        clock.advance(61)
        assert wd.poll({"r"}) == ["r"]
        wd.abandon("r")
        assert wd.due() == ["r"]
        wd.mark_failed("r")
        assert wd.was_failed("r")
        assert wd.n_failed_fast == 1 and wd.n_failed_quarantined == 0

    def test_delivered_registration_is_quarantined(self):
        clock = FakeClock()
        wd = self._wd(clock)
        wd.track("r")
        assert wd.begin_send("r")
        wd.end_send("r", delivered=True)
        clock.advance(61)
        assert wd.poll({"r"}) == ["r"]
        wd.abandon("r", remote_rid="p-r")
        assert wd.heartbeat_drops() == {"p-r"}
        assert wd.due() == []
        clock.advance(184)
        assert wd.due() == []
        clock.advance(2)
        assert wd.due() == ["r"]
        wd.mark_failed("r")
        assert wd.n_failed_quarantined == 1
        assert wd.heartbeat_drops() == set()

    def test_forced_quarantine_ignores_this_ranks_sends(self):
        """D TP > P TP: another D rank's PUSH_REG lets P write here, so an
        abandonment is quarantined even if this rank never posted one."""
        clock = FakeClock()
        wd = self._wd(clock)
        wd.track("r")
        wd.abandon("r", force_quarantine=True)
        assert wd.due() == []
        clock.advance(186)
        assert wd.due() == ["r"]
        wd.mark_failed("r")
        assert wd.n_failed_quarantined == 1

    def test_unposted_send_counts_as_not_delivered(self):
        clock = FakeClock()
        wd = self._wd(clock)
        wd.track("r")
        assert wd.begin_send("r")
        wd.end_send("r", delivered=False)
        clock.advance(61)
        wd.poll({"r"})
        wd.abandon("r")
        assert wd.due() == ["r"]

    def test_send_racing_abandonment_is_quarantined(self):
        """A send that started before abandonment may have reached P."""
        clock = FakeClock()
        wd = self._wd(clock)
        wd.track("r")
        assert wd.begin_send("r")
        wd.abandon("r")
        wd.end_send("r", delivered=False)
        assert wd.due() == []

    def test_no_send_after_abandonment(self):
        wd = self._wd(FakeClock())
        wd.track("r")
        wd.abandon("r")
        assert not wd.begin_send("r")
        assert wd.n_send_skipped == 1

    def test_finished_requests_are_dropped(self):
        clock = FakeClock()
        wd = self._wd(clock)
        wd.track("r")
        clock.advance(61)
        assert wd.poll(set()) == []
        assert wd.due() == []

    def test_disabled_bound_still_serves_explicit_abandon(self):
        clock = FakeClock()
        wd = self._wd(clock, timeout=0)
        wd.track("r")
        clock.advance(10_000)
        assert wd.poll({"r"}) == []
        wd.abandon("r")
        assert wd.due() == ["r"]

    def test_poll_is_throttled(self):
        clock = FakeClock()
        wd = self._wd(clock)
        assert wd.poll(set()) == []
        assert wd.poll(set()) is None
        clock.advance(1)
        assert wd.poll(set()) == []


class TestLeaseCap:
    def test_heartbeat_extension_is_capped(self):
        clock = FakeClock()
        cap = k31_harden.LeaseCap(max_s=600, failed_grace_s=5, clock=clock)
        cap.arm("r")
        assert cap.clamp("r", clock.t + 100) == clock.t + 100
        assert cap.clamp("r", clock.t + 10_000) == clock.t + 600
        assert cap.n_capped == 1

    def test_failed_push_shortens_lease(self):
        clock = FakeClock()
        cap = k31_harden.LeaseCap(max_s=600, failed_grace_s=5, clock=clock)
        cap.arm("r")
        leases = {"r": clock.t + 120}
        cap.push_failed("r", leases)
        assert leases["r"] == clock.t + 5
        # Later heartbeats cannot renew it.
        assert cap.clamp("r", clock.t + 80) == clock.t + 5

    def test_push_failed_before_lease_armed(self):
        clock = FakeClock()
        cap = k31_harden.LeaseCap(max_s=600, failed_grace_s=5, clock=clock)
        cap.push_failed("r", {})
        clock.advance(3)
        cap.arm("r")
        assert cap.clamp("r", clock.t + 120) == clock.t + 5

    def test_cap_disabled(self):
        cap = k31_harden.LeaseCap(max_s=0, failed_grace_s=5, clock=FakeClock())
        cap.arm("r")
        assert cap.clamp("r", 1e12) == 1e12


def test_write_timer():
    clock = FakeClock()
    timer = k31_harden.WriteTimer(timeout_s=60, clock=clock)
    timer.started("a")
    clock.advance(30)
    timer.started("b")
    clock.advance(31)
    assert timer.expired() == ["a"]
    timer.forget("a")
    clock.advance(30)
    assert timer.expired() == ["b"]


def test_strip_heartbeats():
    hb = {
        "e1": HeartbeatInfo(req_ids={"a", "b"}, host="h", port=1, tp_size=1),
        "e2": HeartbeatInfo(req_ids={"c"}, host="h", port=2, tp_size=1),
        "e3": HeartbeatInfo(req_ids={"d"}, host="h", port=3, tp_size=1),
    }
    hb["e1"].leases["a"] = (1.0, 80)
    out = k31_harden.strip_heartbeats(hb, {"a", "c"})
    assert set(out) == {"e1", "e3"}
    assert out["e1"].req_ids == {"b"} and out["e1"].leases == {}
    assert out["e3"] is hb["e3"]
    # The input is not modified.
    assert hb["e1"].req_ids == {"a", "b"}


def test_push_quarantine_covers_lease_and_write_bound():
    q = k31_harden.push_quarantine_s(120)
    assert q >= 120 + k31_harden.P_WRITE_TIMEOUT_S


# ------------------------------------------------------------------ #
#  Push worker, D side                                                 #
# ------------------------------------------------------------------ #


def _d_worker(clock, timeout=60.0, quarantine=185.0) -> _StubWriterWorker:
    w = TestPushWriterNotifs._pollable_worker()
    w._report_invalid_block_ids = False
    w._k31h_wd = k31_harden.RecvWatchdog(
        timeout_s=timeout, quarantine_s=quarantine, clock=clock
    )
    w._k31h_stats = k31_harden.StatsLogger()
    # State the successful-recv path of get_transfer_results reads.
    w._failed_reqs_by_engine = {}
    w.enable_permute_local_kv = False
    w.enable_heterogeneous_attn_post_process = False
    w.transfer_topo.block_size_ratio.return_value = 1
    # P TP == D TP (the R2 topology): only this rank's PUSH_REG lets P write
    # here. D TP > P TP is covered in test_k31_harden_push_integration.py.
    w.transfer_topo.tp_ratio.return_value = 1
    w.transfer_topo.get_engine_info.return_value.remote_physical_blocks_per_logical = 1
    return w


def _admit_recv(w, req_id="d-req", remote_req="p-req", engine="p-engine"):
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        req_id,
        ([3, 4],),
        {
            "remote_block_ids": (),
            "remote_engine_id": engine,
            "remote_request_id": remote_req,
            "remote_host": "localhost",
            "remote_port": 1234,
            "tp_size": 1,
        },
    )
    w._step_housekeeping = MagicMock()  # type: ignore[method-assign]
    w._send_heartbeats = MagicMock()  # type: ignore[method-assign]
    w.start_load_kv(meta)
    assert req_id in w._recving_metadata
    return req_id


def _results(w, clock, dt):
    clock.advance(dt)
    w._k31h_recv_wd()._next_poll = 0.0  # skip the 0.5 s poll throttle
    return w.get_transfer_results()


class TestPushRecvTimeout:
    def test_unregistered_recv_fails_at_bound(self):
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)

        res = _results(w, clock, 30)
        assert rid not in res.failed_recving
        res = _results(w, clock, 31)
        assert res.failed_recving == {rid}
        assert rid in res.finished_recving
        assert rid not in w._recving_metadata
        # A late completion notif is ignored, not reported again.
        w._pending_completion_notifs.put(f"{rid}:1".encode())
        res = _results(w, clock, 1)
        assert rid not in res.finished_recving

    def test_partial_notifs_then_timeout_fails_and_cleans_counts(self):
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._recving_metadata[rid].pp_size = 4  # P PP4 -> 4 notifs expected
        w._pending_completion_notifs.put(f"{rid}:1".encode())
        assert rid not in _results(w, clock, 1).finished_recving
        assert w.consumer_notification_counts_by_req[rid] == 1
        res = _results(w, clock, 61)
        assert res.failed_recving == {rid}
        assert rid not in w.consumer_notification_counts_by_req

    def test_delivered_registration_quarantined_then_failed(self):
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._remote_agents["p-engine"] = {0: "agent-0"}
        w._do_send_reg_notif(rid, _registration_data(rid, remote_engine_id="p-engine"))
        assert w.nixl_wrapper.send_notif.call_count == 1

        res = _results(w, clock, 61)
        assert rid not in res.failed_recving
        assert w._k31h_recv_wd().heartbeat_drops() == {"p-req"}
        # No further registration is offered for its blocks.
        w._do_send_reg_notif(rid, _registration_data(rid, remote_engine_id="p-engine"))
        assert w.nixl_wrapper.send_notif.call_count == 1

        res = _results(w, clock, 184)
        assert rid not in res.failed_recving
        res = _results(w, clock, 2)
        assert res.failed_recving == {rid}

    def test_completion_during_quarantine_succeeds(self):
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._remote_agents["p-engine"] = {0: "agent-0"}
        w._do_send_reg_notif(rid, _registration_data(rid, remote_engine_id="p-engine"))
        res = _results(w, clock, 61)
        assert rid not in res.failed_recving  # quarantined
        w._pending_completion_notifs.put(f"{rid}:1".encode())
        res = _results(w, clock, 10)
        assert rid in res.finished_recving
        assert rid not in res.failed_recving
        res = _results(w, clock, 200)
        assert res.failed_recving == set()

    def test_all_registration_sends_raised_are_quarantined(self):
        """Review 12-11: a send that raised may still have reached P (an RC
        transport error can lose the ACK), so it is quarantined, not failed
        fast at the bound."""
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._remote_agents["p-engine"] = {0: "agent-0", 1: "agent-1"}
        w.nixl_wrapper.send_notif.side_effect = RuntimeError("REMOTE_DISCONNECT")
        w._do_send_reg_notif(rid, _registration_data(rid, remote_engine_id="p-engine"))
        res = _results(w, clock, 61)
        assert rid not in res.failed_recving
        res = _results(w, clock, 186)
        assert res.failed_recving == {rid}

    def test_no_agents_fails_at_bound(self):
        """Nothing was posted (no endpoint to P): fails at the bound."""
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._do_send_reg_notif(rid, _registration_data(rid, remote_engine_id="p-engine"))
        res = _results(w, clock, 61)
        assert res.failed_recving == {rid}

    def test_abandoned_registration_on_fence_is_dropped(self):
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._k31h_recv_wd().abandon(rid)
        w._reg_fences[rid] = object()
        w._send_registration_when_fenced(rid, _registration_data(rid, remote_engine_id="p-engine"))
        assert w._fenced_regs == []
        assert rid not in w._reg_fences

    def test_blockless_standin_recv_is_not_timed(self):
        clock = FakeClock()
        w = _d_worker(clock)
        meta = NixlConnectorMetadata()
        meta.add_new_req_to_recv(
            "aborted",
            [],
            {
                "remote_block_ids": (),
                "remote_engine_id": "p-engine",
                "remote_request_id": "p-req",
                "remote_host": "localhost",
                "remote_port": 1234,
                "tp_size": 1,
            },
        )
        w._step_housekeeping = MagicMock()  # type: ignore[method-assign]
        w._send_heartbeats = MagicMock()  # type: ignore[method-assign]
        w.start_load_kv(meta)
        res = _results(w, clock, 10_000)
        assert "aborted" not in res.finished_recving

    def test_heartbeats_stop_for_abandoned_requests(self):
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._k31h_recv_wd().abandon(rid, remote_rid="p-req")
        w._ensure_handshake = MagicMock(return_value=None)  # type: ignore[method-assign]
        w._remote_agents["p-engine"] = {0: "agent-0"}
        w._engine_clock_offset = {}
        w._remote_leases = {}
        w._hb_handshake_notif_only = False
        meta = NixlConnectorMetadata()
        meta.heartbeat_by_engine = {
            "p-engine": HeartbeatInfo(
                req_ids={"p-req", "p-other"}, host="h", port=1, tp_size=1
            ),
            "p-engine-2": HeartbeatInfo(req_ids={"p-req"}, host="h", port=2, tp_size=1),
        }
        NixlBaseConnectorWorker._send_heartbeats(w, meta)
        sent = [c.kwargs["notif_msg"] for c in w.nixl_wrapper.send_notif.call_args_list]
        assert len(sent) == 1
        assert b"p-other" in sent[0] and b"p-req" not in sent[0]

    def test_push_lane_hooks(self):
        clock = FakeClock()
        w = _d_worker(clock)
        rid = _admit_recv(w)
        w._remote_agents["p-engine"] = {0: "agent-0"}
        w._do_send_reg_notif(rid, _registration_data(rid, remote_engine_id="p-engine"))
        w.k31h_fail_now(rid)
        assert _results(w, clock, 0.1).failed_recving == {rid}

        rid2 = _admit_recv(w, "d-req-2", "p-req-2")
        w.k31h_abandon(rid2)
        assert _results(w, clock, 0.1).failed_recving == {rid2}


# ------------------------------------------------------------------ #
#  Pull worker, D side                                                 #
# ------------------------------------------------------------------ #


def _pull_worker(clock):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

    w = object.__new__(NixlPullConnectorWorker)
    stub = _d_worker(clock)
    w.__dict__.update(stub.__dict__)
    w._reread_reqs = set()
    w._reread_pending = []
    w._fenced_reads = []
    w._failed_reqs_by_engine = {}
    w.nixl_wrapper.get_new_notifs.return_value = {}
    return w


def _pull_meta():
    return ReqMeta(
        local_block_ids=([1, 2],),
        local_physical_block_ids=([1, 2],),
        tp_size=1,
        remote=None,
    )


class TestPullRecvTimeout:
    def test_inflight_read_released_then_failed_after_drain(self):
        clock = FakeClock()
        w = _pull_worker(clock)
        w._recving_metadata["r"] = _pull_meta()
        w._k31h_recv_wd().track("r")
        w._recving_transfers["r"] = [7]
        w.nixl_wrapper.check_xfer_state.return_value = "PROC"
        assert not _results(w, clock, 61).finished_recving
        w.nixl_wrapper.release_xfer_handle.assert_called_with(7)
        assert "r" not in w._recving_transfers
        # The released READ may still land, so its blocks stay held.
        res = _results(w, clock, k31_harden.READ_DRAIN_S - 1)
        assert not res.finished_recving and "r" in w._recving_metadata
        res = _results(w, clock, 2)
        assert res.failed_recving == res.finished_recving == {"r"}

    def test_unreleasable_read_keeps_blocks(self):
        clock = FakeClock()
        w = _pull_worker(clock)
        w._recving_metadata["r"] = _pull_meta()
        w._k31h_recv_wd().track("r")
        w._recving_transfers["r"] = [7]
        w.nixl_wrapper.check_xfer_state.return_value = "PROC"
        w.nixl_wrapper.release_xfer_handle.side_effect = RuntimeError("busy")
        res = _results(w, clock, 61)
        assert res.failed_recving == set()
        assert w._recving_transfers["r"] == [7]
        w.nixl_wrapper.release_xfer_handle.side_effect = None
        assert not _results(w, clock, 2).finished_recving
        res = _results(w, clock, k31_harden.READ_DRAIN_S + 1)
        assert res.failed_recving == {"r"}

    def test_late_handshake_does_not_read_into_failed_recv(self):
        clock = FakeClock()
        w = _pull_worker(clock)
        w._recving_metadata["r"] = _pull_meta()
        w._k31h_recv_wd().track("r")
        assert _results(w, clock, 61).failed_recving == {"r"}
        w._ready_requests = queue.Queue()
        w._ready_requests.put(("r", _pull_meta()))
        w._read_blocks_when_fenced = MagicMock()  # type: ignore[method-assign]
        w._send_heartbeats = MagicMock()  # type: ignore[method-assign]
        w._post_fenced_reads = MagicMock()  # type: ignore[method-assign]
        w._step_housekeeping = MagicMock()  # type: ignore[method-assign]
        w.start_load_kv(NixlConnectorMetadata())
        w._read_blocks_when_fenced.assert_not_called()


# ------------------------------------------------------------------ #
#  Push worker, P side                                                 #
# ------------------------------------------------------------------ #


def _p_worker(clock, *, lease_max=600.0, grace=5.0, write_timeout=60.0):
    w = TestPushWriterNotifs._pollable_worker()
    w._k31h_lease_cap = k31_harden.LeaseCap(
        max_s=lease_max, failed_grace_s=grace, clock=clock
    )
    w._k31h_write_timer = k31_harden.WriteTimer(timeout_s=write_timeout, clock=clock)
    w._lease_extension = 80
    w.expected_consumer_notifications_by_req = {}
    return w


def _sending(w, rid="p-req", handles=(101, 102), lease_s=120.0):
    w._sending_transfers[rid] = list(handles)
    w._inflight_pushes[rid] = "d-engine"
    w._reqs_to_send[rid] = time.perf_counter() + lease_s
    w._reqs_to_process.add(rid)
    w._k31h_lease().arm(rid)
    return rid


class TestPushProducerLease:
    def test_heartbeats_cannot_extend_past_cap(self):
        clock = FakeClock(time.perf_counter())
        w = _p_worker(clock, lease_max=100.0)
        w._reqs_to_send["r"] = clock.t + 50
        w._k31h_lease().arm("r")
        w._lease_extension = 10_000
        w._handle_heartbeat("r,unknown")
        assert w._reqs_to_send["r"] == pytest.approx(clock.t + 100)

    # Recovery off: the lease-grace fallback. With VLLM_K31_PUSH_RECOVER on the
    # request is released at once (test_k31_harden_push_integration.py).
    @pytest.mark.usefixtures("k31_recover_off")
    def test_failed_push_frees_blocks_after_grace(self):
        clock = FakeClock(time.perf_counter())
        w = _p_worker(clock, grace=5.0)
        rid = _sending(w)
        w.nixl_wrapper.check_xfer_state.side_effect = ["ERR", "ERR"]
        assert w.get_transfer_results().finished_sending == set()
        assert w._reqs_to_send[rid] <= clock.t + 5.0 + 1e-6
        # D's heartbeats cannot renew it.
        w._handle_heartbeat(rid)
        assert w._reqs_to_send[rid] <= clock.t + 5.0 + 1e-6
        # Once the grace is over the reaper gives the blocks back.
        w._reqs_to_send[rid] = time.perf_counter() - 1
        w._step_housekeeping()
        assert rid in w.get_transfer_results().finished_sending

    # Recovery off: the lease-grace fallback. With VLLM_K31_PUSH_RECOVER on the
    # request is released at once (test_k31_harden_push_integration.py).
    @pytest.mark.usefixtures("k31_recover_off")
    def test_stuck_write_is_released_and_fails(self):
        clock = FakeClock(time.perf_counter())
        w = _p_worker(clock, write_timeout=60.0)
        rid = _sending(w)
        w._k31h_writes().started(rid)
        w.nixl_wrapper.check_xfer_state.return_value = "PROC"
        assert w.get_transfer_results().finished_sending == set()
        assert w._sending_transfers[rid] == [101, 102]
        clock.advance(61)
        assert w.get_transfer_results().finished_sending == set()
        assert rid not in w._sending_transfers
        assert rid not in w._inflight_pushes
        assert w.nixl_wrapper.release_xfer_handle.call_count == 2
        assert w._reqs_to_send[rid] <= clock.t + 5.0 + 1e-6

    def test_unreleasable_stuck_write_keeps_blocks(self):
        clock = FakeClock(time.perf_counter())
        w = _p_worker(clock, write_timeout=60.0)
        rid = _sending(w)
        w._k31h_writes().started(rid)
        w.nixl_wrapper.check_xfer_state.return_value = "PROC"
        w.nixl_wrapper.release_xfer_handle.side_effect = RuntimeError("active")
        clock.advance(61)
        w.get_transfer_results()
        assert w._sending_transfers[rid] == [101, 102]
        assert rid in w._inflight_pushes
        assert w._k31h_writes().n_release_failed == 1

    def test_unmatched_registrations_are_dropped(self, monkeypatch):
        w = _p_worker(FakeClock())
        monkeypatch.setattr(k31_harden, "KV_LEASE_MAX_S", 100.0)
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode({"request_id": "x"})
        )
        assert "x" in w._pending_d_registrations
        w._k31h_reg_arrival()["x"] -= 101
        w._k31h_sweep_pending_regs()
        assert "x" not in w._pending_d_registrations
