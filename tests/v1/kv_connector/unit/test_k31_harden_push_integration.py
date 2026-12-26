# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How NIXL push recovery (VLLM_K31_PUSH_RECOVER) and the [KV-harden]
safety nets (k31_harden.py) work together in one build (k31gb/maxt-int5).

- D: push recovery's decisions go through the recv watchdog, so a given-up
  receive stops heartbeating at once, never gets another PUSH_REG, and the
  watchdog's quarantine backstops a P rank that never confirms.
- D: the watchdog's "may P have it" mark survives a re-send that reaches no
  rank when an earlier attempt reached one.
- P: a WRITE released by the WRITE timeout is a failed posted WRITE: the
  request is released at once and the engine is re-handshaked, but D is NOT
  told (PUSH_ABORT): a released NIXL handle does not stop a posted RDMA WRITE,
  so D's quarantine decides.
- D, D TP > P TP (review 12-11): any D rank's PUSH_REG lets a P rank write
  every D rank it pairs with, so an abandoned recv is always quarantined;
  driven through get_transfer_results, the path the engine takes.
- A send that raised counts as "P may have it" (lost ACK).
"""

from __future__ import annotations

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    base_worker,
    k31_harden,
    push_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    K31_PUSH_CANCEL_PREFIX,
)

from . import test_k31_nixl_push_recover as pr


@pytest.fixture(autouse=True)
def _recover_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(push_worker, "_K31_PUSH_RECOVER", True)
    monkeypatch.setattr(push_worker, "_K31_RECOVER_RETRIES", 3)
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MIN_BACKOFF_S", 0.0)
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MAX_BACKOFF_S", 0.0)
    monkeypatch.setattr(base_worker, "nixlRemoteDisconnectError", pr.FakeDisconnect)


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _wd(w, clock: _Clock, timeout_s: float = 60.0, quarantine_s: float = 185.0):
    w._k31h_wd = k31_harden.RecvWatchdog(
        timeout_s=timeout_s, quarantine_s=quarantine_s, clock=clock
    )
    return w._k31h_wd


def _exhaust_retries(w) -> None:
    for _ in range(push_worker._K31_RECOVER_RETRIES):
        w._step_housekeeping()
        pr._d_writer(w)
        pr._d_writer(w)


def test_d_give_up_partial_abandons_strips_heartbeats_then_fails_on_abort(
    monkeypatch,
):
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    fake.send_fail["p-agent-1"] = -1
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    _exhaust_retries(w)
    w._step_housekeeping()  # engine dropped; the held cancel goes out next
    pr._d_writer(w)
    assert [a for a, _ in fake.sent_with(K31_PUSH_CANCEL_PREFIX)] == ["p-agent-0"]
    w._get_new_notifs()  # Main thread applies the give-up.
    assert wd.is_abandoned(pr.D_REQ)
    assert wd.heartbeat_drops() == {pr.P_REQ}  # P's lease lapses.
    assert pr._failed(w) == []  # p-agent-0 may still write.
    # No PUSH_REG for it any more, even if one is queued.
    n_regs = len(fake.sent_with(push_worker.PUSH_REG_NOTIF_PREFIX))
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    assert len(fake.sent_with(push_worker.PUSH_REG_NOTIF_PREFIX)) == n_regs
    assert pr.D_REQ not in w._k31_reg_state
    pr._abort(w, "p-agent-0")
    assert pr._failed(w) == []  # p-agent-1's sends raised: it may have it.
    pr._abort(w, "p-agent-1")
    assert pr._failed(w) == [pr.D_REQ]
    assert wd.was_failed(pr.D_REQ)
    assert wd.heartbeat_drops() == set()


def test_d_give_up_partial_without_confirm_fails_after_quarantine(monkeypatch):
    """The PUSH_ABORT never arrives (P->D link dead): the watchdog fails the
    receive once no P WRITE can still land (quarantine), not before."""
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch)
    wd = _wd(w, clock, quarantine_s=185.0)
    wd.track(pr.D_REQ)
    fake.send_fail["p-agent-1"] = -1
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    _exhaust_retries(w)
    w._get_new_notifs()
    assert wd.is_abandoned(pr.D_REQ)
    clock.t += 100
    w._k31h_poll_recvs()
    wd._next_poll = 0.0
    assert pr._failed(w) == []
    clock.t += 90
    w._k31h_poll_recvs()
    assert pr._failed(w) == [pr.D_REQ]


def test_d_nothing_posted_fails_through_watchdog(monkeypatch):
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    pr._never_connected(w)
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    _exhaust_retries(w)
    _exhaust_retries(w)
    assert pr._failed(w) == [pr.D_REQ]
    assert wd.was_failed(pr.D_REQ)
    assert pr.D_REQ not in wd._t0


def test_d_raised_sends_without_confirm_fail_after_quarantine(monkeypatch):
    """Every send raised and P never confirms (link stays down): the receive
    waits out the quarantine instead of failing fast (P may have it)."""
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    fake.send_fail = {"p-agent-0": -1, "p-agent-1": -1}
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    _exhaust_retries(w)
    assert pr._failed(w) == []
    assert wd.is_abandoned(pr.D_REQ)
    clock.t += 184
    wd._next_poll = 0.0
    w._k31h_poll_recvs()
    assert pr._failed(w) == []
    clock.t += 2
    wd._next_poll = 0.0
    w._k31h_poll_recvs()
    assert pr._failed(w) == [pr.D_REQ]


def _pollable(w) -> None:
    pollable = pr.base_tests.TestPushWriterNotifs._pollable_worker()
    for k in (
        "_invalid_block_ids",
        "_replicated_pcp_done_sending",
        "_expired_send_reqs",
        "use_host_buffer",
    ):
        setattr(w, k, getattr(pollable, k))
    w._dcp_gather = None
    w._report_invalid_block_ids = False


def _poll(w, clock: _Clock):
    w._k31h_wd._next_poll = 0.0
    return w.get_transfer_results().failed_recving


def test_d_unsafe_topology_give_up_waits_through_get_transfer_results(monkeypatch):
    """Review 12-11 (IMPORTANT): D TP > P TP, this rank's PUSH_REG reached no P
    rank (nothing posted). A sibling D rank's PUSH_REG lets P write here, so
    the watchdog must not fail the recv at its next poll: it waits for every P
    rank to confirm, or for the quarantine."""
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch, sole=False)
    _pollable(w)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    pr._never_connected(w)
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    _exhaust_retries(w)
    _exhaust_retries(w)
    assert _poll(w, clock) == set()
    assert wd.is_abandoned(pr.D_REQ)
    clock.t += 1
    assert _poll(w, clock) == set()  # Was failed here before the fix.
    clock.t += 100
    assert _poll(w, clock) == set()
    clock.t += 90
    assert _poll(w, clock) == {pr.D_REQ}


def test_d_unsafe_topology_give_up_fails_once_every_rank_confirms(monkeypatch):
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch, sole=False)
    _pollable(w)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    fake.send_fail = {"p-agent-0": -1, "p-agent-1": -1}
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    _exhaust_retries(w)
    clock.t += 1
    assert _poll(w, clock) == set()
    w._pending_completion_notifs.put(
        ("p-agent-0", push_worker.K31_PUSH_ABORT_PREFIX + f"{pr.D_REQ}:1".encode())
    )
    clock.t += 1
    assert _poll(w, clock) == set()
    w._pending_completion_notifs.put(
        ("p-agent-1", push_worker.K31_PUSH_ABORT_PREFIX + f"{pr.D_REQ}:1".encode())
    )
    clock.t += 1
    assert _poll(w, clock) == {pr.D_REQ}


def test_d_unsafe_topology_plain_timeout_is_quarantined(monkeypatch):
    """The leak lane's 60 s timeout, D TP > P TP: quarantined even though this
    rank's own PUSH_REG was never posted (`_attempted` is per rank)."""
    monkeypatch.setattr(push_worker, "_K31_PUSH_RECOVER", False)
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch, sole=False)
    _pollable(w)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    clock.t += 61
    assert _poll(w, clock) == set()
    assert wd.is_abandoned(pr.D_REQ)
    clock.t += 1
    assert _poll(w, clock) == set()
    clock.t += 185
    assert _poll(w, clock) == {pr.D_REQ}


def test_d_sole_topology_plain_timeout_without_send_fails_fast(monkeypatch):
    """Control: P TP >= D TP and no PUSH_REG was posted from this rank: no P
    rank can write here, so the timeout fails it at once."""
    monkeypatch.setattr(push_worker, "_K31_PUSH_RECOVER", False)
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch, sole=True)
    _pollable(w)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    clock.t += 61
    assert _poll(w, clock) == {pr.D_REQ}  # Abandoned and failed on one poll.


def test_d_resend_that_reaches_no_rank_keeps_p_may_have_it(monkeypatch):
    """Rank 0 got the first PUSH_REG; the re-send to rank 1 fails. P may
    still write (rank 0), so a watchdog abandonment must quarantine."""
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    fake.send_fail["p-agent-1"] = -1
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())
    w._step_housekeeping()
    pr._d_writer(w)
    pr._d_writer(w)  # Re-send to rank 1 only: fails again.
    assert pr._regs_to(fake, "p-agent-0") == 1
    assert pr.D_REQ in wd._attempted
    fail_at = wd.abandon(pr.D_REQ)
    assert fail_at == pytest.approx(clock.t + 185.0)


def test_d_watchdog_abandon_stops_push_recovery_resends(monkeypatch):
    clock = _Clock()
    w, fake = pr._d_worker(monkeypatch)
    wd = _wd(w, clock)
    wd.track(pr.D_REQ)
    fake.send_fail = {"p-agent-0": -1, "p-agent-1": -1}
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())  # Fails; retry queued.
    w.k31h_abandon(pr.D_REQ)
    fake.send_fail = {}
    for _ in range(push_worker._K31_RECOVER_RETRIES + 1):
        w._step_housekeeping()
        pr._d_writer(w)
        pr._d_writer(w)
    assert fake.sent_with(push_worker.PUSH_REG_NOTIF_PREFIX) == []
    assert pr.D_REQ not in w._k31_reg_state
    # The first sends raised, so P may have it: quarantined, not failed fast.
    wd._next_poll = 0.0
    w._k31h_poll_recvs()
    assert pr._failed(w) == []
    clock.t += 186
    wd._next_poll = 0.0
    w._k31h_poll_recvs()
    assert pr._failed(w) == [pr.D_REQ]


def test_p_write_timeout_releases_at_once_without_abort(monkeypatch):
    clock = _Clock()
    w, fake = pr._p_worker(monkeypatch, d_ranks=(0,))
    w._k31h_write_timer = k31_harden.WriteTimer(timeout_s=60.0, clock=clock)
    pr._lease(w)
    w._do_start_push_kv(pr.P_REQ, ([1, 2],), pr._rd())
    assert pr._p_step(w) == set()  # WRITE in flight.
    clock.t += 61
    assert pr._p_step(w) == {pr.P_REQ}  # Released now, no lease wait.
    assert fake.released  # Its WRITE handle was released first.
    assert pr.D_ENGINE in w._k31_dead_d
    assert w._k31_stats["p_writes_failed"] == 1
    assert w._k31_stats["p_requests_released"] == 1
    pr._writer(w)  # Drops + re-handshakes the engine.
    pr._writer(w)
    # A released handle is not a stopped RDMA WRITE: D is not told, its
    # quarantine decides when the blocks are free.
    assert pr._aborts(fake) == []
    assert w._k31_stats["p_aborts_withheld_write_timeout"] == 1
    assert w._k31_p_no_abort == set()
    assert len(fake.prepped) == 1  # Never re-written.
    assert w._k31h_writes()._t0 == {}


def test_p_write_timeout_recovery_off_uses_lease_grace(monkeypatch):
    monkeypatch.setattr(push_worker, "_K31_PUSH_RECOVER", False)
    clock = _Clock()
    w, fake = pr._p_worker(monkeypatch, d_ranks=(0,))
    w._k31h_write_timer = k31_harden.WriteTimer(timeout_s=60.0, clock=clock)
    w._k31h_lease_cap = k31_harden.LeaseCap(failed_grace_s=5.0)
    pr._lease(w)
    w._do_start_push_kv(pr.P_REQ, ([1, 2],), pr._rd())
    clock.t += 61
    assert pr._p_step(w) == set()
    assert pr.P_REQ in w._reqs_to_send  # Left to the (shortened) lease.
    assert w._k31h_lease().n_shortened == 1
    assert pr._aborts(fake) == []


def test_p_abort_waits_for_dead_engine_instead_of_giving_up(monkeypatch):
    """GPU fault test (12-11): PUSH_ABORTs were dropped after 3 quick tries
    while the D engine was dead (backoff / re-handshake), so D waited for its
    watchdog quarantine. Now they are held (no attempt used) until the engine
    is back, within VLLM_K31_PUSH_ABORT_DEADLINE_S."""
    w, fake = pr._p_worker(monkeypatch, d_ranks=(0,))
    info = push_worker.NixlPushConnectorWorker._k31_px_payload(pr._rd())
    w._k31_dead_d[pr.D_ENGINE] = float("inf")  # dead, not droppable yet
    for _ in range(push_worker._K31_PX_SEND_ATTEMPTS + 3):
        w._k31_px_inbox.put(info) if not w._k31_px_held else None
        pr._writer(w)
    assert pr._aborts(fake) == []
    assert w._k31_stats["p_aborts_unsent"] == 0
    assert len(w._k31_px_held) == 1
    w._k31_dead_d.clear()  # dropped and re-handshaked
    pr._writer(w)
    assert [a for a, _ in pr._aborts(fake)] == ["d-agent-0"]
    assert w._k31_stats["p_aborts_sent"] == 1


def test_p_abort_deadline_bounds_the_wait(monkeypatch):
    monkeypatch.setattr(push_worker, "_K31_PX_DEADLINE_S", 0.0)
    w, fake = pr._p_worker(monkeypatch, d_ranks=(0,))
    info = push_worker.NixlPushConnectorWorker._k31_px_payload(pr._rd())
    w._k31_dead_d[pr.D_ENGINE] = float("inf")
    w._k31_send_px(info, 0)
    w._k31_send_px(info, 0)
    assert w._k31_stats["p_aborts_unsent"] == 1


def test_d_cancel_held_while_p_engine_dead_then_sent(monkeypatch):
    """Give-up while the P engine is dead: the PUSH_CANCEL is held and sent
    once the engine is back (was: sent to nobody, D waited for the watchdog)."""
    w, fake = pr._d_worker(monkeypatch)
    st = push_worker._K31RegState(engine_id=pr.P_ENGINE)
    st.agents = {(0, 0): "p-agent-0", (1, 0): "p-agent-1"}
    st.delivered = {(0, 0): "p-agent-0"}
    st.attempts = 3
    w._k31_dead_p[pr.P_ENGINE] = float("inf")
    w._k31_d_give_up(pr.D_REQ, pr._d_rd(), st)
    assert fake.sent_with(K31_PUSH_CANCEL_PREFIX) == []
    assert len(w._k31_d_cancel_held) == 1
    w._k31_dead_p.clear()
    w._k31_writer_step()
    assert [a for a, _ in fake.sent_with(K31_PUSH_CANCEL_PREFIX)] == ["p-agent-0"]
    assert w._k31_d_cancel_held == []
    pr._abort(w, "p-agent-0")
    assert pr._failed(w) == [pr.D_REQ]


def test_backoff_resets_after_successful_traffic(monkeypatch):
    """GPU fault test (12-11): with faults spread out in time the backoff stayed
    at 30 s and the engine was dead most of the time. A success after the
    re-handshake now resets it; a hard-down peer (no successes) still backs off."""
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MIN_BACKOFF_S", 1.0)
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MAX_BACKOFF_S", 30.0)
    w, fake = pr._d_worker(monkeypatch)
    for _ in range(4):
        w._k31_mark_dead(w._k31_dead_p, pr.P_ENGINE, "test", pr.FakeDisconnect())
        w._k31_dead_p.clear()
    assert w._k31_backoff[pr.P_ENGINE][0] == 4.0
    w._k31_mark_dead(w._k31_dead_p, pr.P_ENGINE, "test", pr.FakeDisconnect())
    w._k31_note_success(pr.P_ENGINE)  # still dead: an old endpoint, ignored
    assert pr.P_ENGINE in w._k31_backoff
    w._k31_dead_p.clear()
    w._do_send_reg_notif(pr.D_REQ, pr._d_rd())  # full PUSH_REG delivery
    assert pr.P_ENGINE not in w._k31_backoff
    w._k31_mark_dead(w._k31_dead_p, pr.P_ENGINE, "test", pr.FakeDisconnect())
    assert w._k31_backoff[pr.P_ENGINE][0] == 0.0


def test_p_cleanup_failure_keeps_engine_dead_and_abort_held(monkeypatch):
    """Review 12-11: if dropping the dead D engine raises, its endpoints may
    still be open, so it stays dead and PUSH_ABORTs stay held (D's quarantine
    ends the wait) instead of going out over the old endpoints."""
    w, fake = pr._p_worker(monkeypatch, d_ranks=(0,))

    def boom(engine_id, *, log_eviction=True):
        raise RuntimeError("remove_remote_agent failed")

    monkeypatch.setattr(w, "_cleanup_remote_engine", boom)
    w._k31_dead_d[pr.D_ENGINE] = 0.0
    info = push_worker.NixlPushConnectorWorker._k31_px_payload(pr._rd())
    w._k31_px_inbox.put(info)
    pr._writer(w)
    assert pr.D_ENGINE in w._k31_dead_d
    assert w._k31_stats["p_drop_failed"] == 1
    assert w._k31_stats["p_rehandshakes"] == 0
    assert pr._aborts(fake) == []
    assert len(w._k31_px_held) == 1


def test_p_cancel_keyed_by_exact_d_request_id(monkeypatch):
    """Review 12-11 (LOW): a cancel must not drop a retry of the same client
    request (same base id, new D request id) within the cancel TTL."""
    w, fake = pr._p_worker(monkeypatch, d_ranks=(0,))
    # The original: D cancels it while P holds nothing for it.
    fake.deliver("d-agent-0", pr._cancel())
    pr._writer_loop_once(w)
    assert [a for a, _ in pr._aborts(fake)] == ["d-agent-0"]
    # P later announces the original (first of that base id): released, no WRITE.
    pr._lease(w)
    w._finished_blocks_inbox.put((pr.P_REQ, ([1, 2],)))
    pr._writer_loop_once(w)
    assert fake.prepped == {}
    assert pr._p_step(w) == {pr.P_REQ}
    # A retry: same base id, new P and D request ids. It is pushed normally.
    p_retry = pr.P_REQ[:-8] + "33333333"
    d_retry = pr.D_REQ[:-8] + "44444444"
    pr._lease(w, p_retry)
    rd = pr._rd() | {"request_id": d_retry}
    fake.deliver("d-agent-0", push_worker.PUSH_REG_NOTIF_PREFIX + pr.msgspec.msgpack.encode(rd))
    w._finished_blocks_inbox.put((p_retry, ([3, 4],)))
    pr._writer_loop_once(w)
    assert len(fake.prepped) == 1
    assert p_retry not in w._k31_p_release_pending
    # A late duplicate of the original's PUSH_REG is still dropped.
    fake.deliver(
        "d-agent-0", push_worker.PUSH_REG_NOTIF_PREFIX + pr.msgspec.msgpack.encode(pr._rd())
    )
    pr._writer_loop_once(w)
    assert w._k31_stats["p_reg_after_cancel_dropped"] == 1


def test_p_cancel_does_not_release_a_retry_matched_to_another_d_request(monkeypatch):
    w, fake = pr._p_worker(monkeypatch, d_ranks=(0,))
    d_retry = pr.D_REQ[:-8] + "44444444"
    pr._lease(w)
    w._do_start_push_kv(pr.P_REQ, ([1, 2],), pr._rd() | {"request_id": d_retry})
    fake.deliver("d-agent-0", pr._cancel())  # For the old D request id.
    pr._writer_loop_once(w)
    assert pr.P_REQ not in w._k31_p_release_pending
    assert w._k31_cancelled_unseen == {}
