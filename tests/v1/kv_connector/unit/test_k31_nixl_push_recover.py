# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 NIXL push recovery (VLLM_K31_PUSH_RECOVER).

A fake NIXL agent raises NIXL_ERR_REMOTE_DISCONNECT at each point of the push
path, on P and on D:
- D `send_notif` of a PUSH_REG (all ranks, some ranks, repeatedly),
- D heartbeat `send_notif`, D re-handshake failure,
- P WRITE descriptor prep (`make_prepped_xfer`), WRITE post (`transfer`) and
  completion poll (`check_xfer_state`),
and checks that every request's fate is decided (completion, or a counted
failure under kv_load_failure_policy), that P never releases a block a WRITE
is still reading, that D never fails a receive while a P worker may still
write into its blocks, that only the failing engine is re-handshaked, and that
VLLM_K31_PUSH_RECOVER=0 keeps the old behaviour.
"""

from __future__ import annotations

import queue
import random
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import msgspec
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker, push_worker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    RemoteMeta,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    K31_PUSH_ABORT_PREFIX,
    K31_PUSH_CANCEL_PREFIX,
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import TPMapping

# Module import: a Test* class imported by name would be collected (and run
# with recovery on) here too.
from . import test_nixl_push_connector as base_tests
from .test_nixl_push_connector import _registration_data, _StubWriterWorker
from .utils import region_pairs_by_index, remote_stage

D_ENGINE = "decode-engine"
P_ENGINE = "prefill-engine"
# Same base id, different random suffixes (P and D request ids of one request).
D_REQ = "cmpl-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa-0-11111111"
P_REQ = "cmpl-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa-0-22222222"


class FakeDisconnect(Exception):
    """Stands in for nixlRemoteDisconnectError (NIXL_ERR_REMOTE_DISCONNECT)."""


@pytest.fixture(autouse=True)
def _recover_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(push_worker, "_K31_PUSH_RECOVER", True)
    monkeypatch.setattr(push_worker, "_K31_RECOVER_RETRIES", 3)
    # No real waiting: backoffs are checked separately.
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MIN_BACKOFF_S", 0.0)
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MAX_BACKOFF_S", 0.0)
    monkeypatch.setattr(base_worker, "nixlRemoteDisconnectError", FakeDisconnect)


class FakeNixl:
    """Thread-safe fake of the NIXL agent calls the push path makes."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sent: list[tuple[str, bytes]] = []
        # agent -> number of next sends that fail (-1 = always).
        self.send_fail: dict[str, int] = {}
        self.inbox: dict[str, list[bytes]] = {}
        self.next_handle = 1
        # handle -> (remote xfer side handle, notif)
        self.prepped: dict[int, tuple[int, bytes]] = {}
        # handle -> "PROC" | "DONE" | "ERR" | exception
        self.states: dict[int, Any] = {}
        self.prep_fail: int = 0
        self.transfer_fail: int = 0
        self.released: list[int] = []
        self.removed_agents: list[str] = []

    # D/P notifs
    def send_notif(self, agent: str, notif_msg: bytes) -> None:
        with self.lock:
            n = self.send_fail.get(agent, 0)
            if n:
                if n > 0:
                    self.send_fail[agent] = n - 1
                raise FakeDisconnect(f"genNotif: NIXL_ERR_REMOTE_DISCONNECT {agent}")
            self.sent.append((agent, notif_msg))

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        with self.lock:
            out, self.inbox = self.inbox, {}
        return out

    def deliver(self, agent: str, notif: bytes) -> None:
        with self.lock:
            self.inbox.setdefault(agent, []).append(notif)

    # P WRITEs
    def make_prepped_xfer(self, op, lh, ld, rh, rd, notif_msg=b""):
        with self.lock:
            if self.prep_fail:
                self.prep_fail -= 1
                raise FakeDisconnect("make_prepped_xfer: NIXL_ERR_REMOTE_DISCONNECT")
            h = self.next_handle
            self.next_handle += 1
            self.prepped[h] = (rh, notif_msg)
            return h

    def transfer(self, handle: int) -> None:
        with self.lock:
            if self.transfer_fail:
                self.transfer_fail -= 1
                raise FakeDisconnect("postXfer: NIXL_ERR_REMOTE_DISCONNECT")
            self.states[handle] = "PROC"

    def check_xfer_state(self, handle: int) -> str:
        with self.lock:
            st = self.states[handle]
        if isinstance(st, BaseException):
            raise st
        return st

    def get_xfer_telemetry(self, handle: int):
        return None

    def release_xfer_handle(self, handle: int) -> None:
        with self.lock:
            self.released.append(handle)

    def remove_remote_agent(self, agent: str) -> None:
        with self.lock:
            self.removed_agents.append(agent)

    def release_dlist_handle(self, handle: int) -> None:
        return

    # helpers
    def handles_to_rank(self, rank: int) -> list[int]:
        return [h for h, (rh, _) in self.prepped.items() if rh == 1000 + rank]

    def set_rank_state(self, rank: int, state: Any) -> None:
        with self.lock:
            for h in self.handles_to_rank(rank):
                if h in self.states and self.states[h] == "PROC":
                    self.states[h] = state

    def sent_with(self, prefix: bytes) -> list[tuple[str, bytes]]:
        with self.lock:
            return [(a, m) for a, m in self.sent if m.startswith(prefix)]


class _RealPushWorker(_StubWriterWorker):
    """Stub worker that keeps the real push start (the base stub records it)."""

    _do_start_push_kv = NixlPushConnectorWorker._do_start_push_kv


# ----------------------------------------------------------------- #
#  P side                                                            #
# ----------------------------------------------------------------- #


def _p_worker(monkeypatch: pytest.MonkeyPatch, d_ranks=(0, 1)):
    """P worker writing an MLA latent to every D rank in `d_ranks` (each a
    WRITE handle of its own), with the real push start / WRITE submission /
    completion poll over a FakeNixl."""
    w = _RealPushWorker.fresh()
    pollable = base_tests.TestPushWriterNotifs._pollable_worker()
    for k in (
        "transfer_topo",
        "_invalid_block_ids",
        "_pending_recv_notifs",
        "_replicated_pcp_done_sending",
        "_expired_send_reqs",
        "use_host_buffer",
    ):
        setattr(w, k, getattr(pollable, k))
    fake = FakeNixl()
    w.nixl_wrapper = fake
    w.xfer_stats = MagicMock()
    w._log_failure = MagicMock()  # type: ignore[method-assign]
    w._dcp_gather = None
    w.use_mla = True
    w.world_size = 1
    w.transfer_topo = MagicMock()
    w.transfer_topo.get_engine_info.return_value = SimpleNamespace(
        remote_tp_size=len(d_ranks),
        remote_block_size=16,
        remote_physical_blocks_per_logical=1,
    )
    w.transfer_topo.tp_ratio.return_value = -len(d_ranks)
    monkeypatch.setattr(w, "_logical_to_kernel_block_ids", lambda b, ratio: b)
    monkeypatch.setattr(
        w, "_apply_prefix_caching", lambda **kw: (kw["decode_block_ids"], kw["prefill_block_ids"])
    )
    monkeypatch.setattr(w, "_compute_desc_ids", lambda **kw: [0])
    w.src_xfer_handles_by_block_size = {16: 2000}
    w.region_num_blocks = [512]

    def connect() -> None:
        w.tp_mappings = {
            D_ENGINE: TPMapping(
                source_ranks_per_group=((0,),),
                all_source_ranks=(0,),
                rank_to_attention_slot={0: 0},
                rank_offset_factor=0,
            )
        }
        w.dst_num_blocks = {D_ENGINE: 512, w.engine_id: 512}
        w._remote_stages[D_ENGINE] = remote_stage(
            region_pairs_by_index(1),
            region_num_blocks=[512],
            xfer_side_handles={r: 1000 + r for r in d_ranks},
        )
        w._remote_agents[D_ENGINE] = {(0, r): f"d-agent-{r}" for r in d_ranks}

    connect()
    handshakes: list[str] = []

    def ensure_handshake(engine_id, *a, **k):
        if engine_id not in w._remote_agents:
            handshakes.append(engine_id)
            connect()
        return None

    monkeypatch.setattr(w, "_ensure_handshake", ensure_handshake)
    dropped: list[str] = []

    def cleanup(engine_id, *, log_eviction=True):
        dropped.append(engine_id)
        w._remote_agents.pop(engine_id)
        w._remote_stages.pop(engine_id, None)

    monkeypatch.setattr(w, "_cleanup_remote_engine", cleanup)
    w.test_handshakes = handshakes
    w.test_dropped = dropped
    return w, fake


def _lease(w, req_id: str = P_REQ) -> None:
    w._reqs_to_send[req_id] = time.perf_counter() + 600
    w._reqs_to_process.add(req_id)


def _rd(**kw) -> dict[str, Any]:
    rd = _registration_data(D_REQ, decode_engine_id=D_ENGINE, **kw)
    rd["local_block_ids"] = ([7, 8],)
    return rd


def _p_step(w) -> set[str]:
    w._step_housekeeping()
    return w.get_transfer_results().finished_sending


def _writer(w) -> None:
    w._k31_writer_step()


def _writer_loop_once(w) -> None:
    """One iteration of the real writer loop on this thread."""
    fake = w.nixl_wrapper

    def once():
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        return FakeNixl.get_new_notifs(fake)

    fake.get_new_notifs = once
    try:
        w._push_writer_stop.clear()
        w._push_writer_loop()
    finally:
        del fake.get_new_notifs
        w._push_writer_stop.clear()
        w._push_writer_wake.clear()


def _aborts(fake: FakeNixl) -> list[tuple[str, bytes]]:
    return fake.sent_with(K31_PUSH_ABORT_PREFIX)


def test_p_poll_disconnect_releases_only_after_inflight_sibling_and_sends_abort(
    monkeypatch: pytest.MonkeyPatch,
):
    """Completion poll raises REMOTE_DISCONNECT on one WRITE while its sibling
    is still in flight (the race): the blocks stay leased until the sibling
    ends, then the request is released at once (no lease wait), D is told
    with PUSH_ABORT, the dead D engine is re-handshaked, and nothing is
    re-written."""
    w, fake = _p_worker(monkeypatch)
    _lease(w)
    w._do_start_push_kv(P_REQ, ([1, 2],), _rd())
    h0, h1 = fake.handles_to_rank(0)[0], fake.handles_to_rank(1)[0]
    fake.states[h0] = FakeDisconnect("check_xfer_state: NIXL_ERR_REMOTE_DISCONNECT")

    assert _p_step(w) == set()
    # Sibling WRITE still reads the blocks: not released, nothing told yet.
    assert P_REQ in w._reqs_to_send and P_REQ in w._inflight_pushes
    assert P_REQ in w._k31_p_release_pending
    _writer(w)
    assert _aborts(fake) == []
    assert w.test_dropped == []  # Busy: a WRITE to it is outstanding.

    fake.states[h1] = "DONE"
    assert _p_step(w) == {P_REQ}
    assert P_REQ not in w._reqs_to_send
    _writer(w)  # Drops + re-handshakes the engine, then sends the abort.
    assert w.test_dropped == [D_ENGINE]
    _writer(w)
    assert {a for a, _ in _aborts(fake)} == {"d-agent-0", "d-agent-1"}
    assert all(m == K31_PUSH_ABORT_PREFIX + f"{D_REQ}:1".encode() for _, m in _aborts(fake))
    # Never re-written.
    assert len(fake.prepped) == 2
    assert w._k31_stats["p_writes_failed"] == 1
    assert w._k31_stats["p_requests_released"] == 1
    assert not w._k31_push_args and not w._k31_p_release_pending


def test_p_transfer_post_disconnect_releases_and_aborts(monkeypatch):
    """`transfer` (post) raises on the only WRITE: nothing is outstanding, so
    the request is released on the next step."""
    w, fake = _p_worker(monkeypatch, d_ranks=(0,))
    _lease(w)
    fake.transfer_fail = 1
    w._do_start_push_kv(P_REQ, ([1, 2],), _rd())
    assert P_REQ not in w._inflight_pushes
    assert _p_step(w) == {P_REQ}
    _writer(w)
    _writer(w)
    assert [a for a, _ in _aborts(fake)] == ["d-agent-0"]


def test_p_prep_disconnect_rewrites_only_the_failed_rank(monkeypatch):
    """`make_prepped_xfer` raises for D rank 0 (nothing reached the wire) while
    rank 1's WRITE completes: rank 0 alone is written again after the engine
    is re-handshaked, then the request completes normally."""
    w, fake = _p_worker(monkeypatch)
    _lease(w)
    fake.prep_fail = 1  # The first WRITE prepared is rank 0's.
    w._do_start_push_kv(P_REQ, ([1, 2],), _rd())
    assert fake.handles_to_rank(0) == []
    fake.set_rank_state(1, "DONE")

    assert _p_step(w) == set()  # Held for its retry, not reported done.
    assert P_REQ in w._reqs_to_send
    _writer(w)  # Drops the dead engine, re-handshakes, re-writes rank 0.
    assert w.test_dropped == [D_ENGINE] and w.test_handshakes == [D_ENGINE]
    assert len(fake.handles_to_rank(0)) == 1
    assert len(fake.handles_to_rank(1)) == 1  # Rank 1 is never re-written.
    fake.set_rank_state(0, "DONE")
    assert _p_step(w) == {P_REQ}
    assert _aborts(fake) == []
    assert w._k31_stats["p_push_retries"] == 1
    assert w._k31_stats["p_pushes_recovered"] == 1
    assert w._k31_stats["p_rehandshakes"] == 1


def test_p_prep_failures_exhaust_retries_then_release(monkeypatch):
    w, fake = _p_worker(monkeypatch, d_ranks=(0,))
    _lease(w)
    fake.prep_fail = 100
    w._do_start_push_kv(P_REQ, ([1, 2],), _rd())
    for _ in range(push_worker._K31_RECOVER_RETRIES):
        assert _p_step(w) == set()
        _writer(w)
    assert _p_step(w) == {P_REQ}
    assert w._k31_stats["p_push_retries"] == push_worker._K31_RECOVER_RETRIES
    fake.prep_fail = 0
    _writer(w)
    _writer(w)
    assert [a for a, _ in _aborts(fake)] == ["d-agent-0"]


def test_p_handshake_failure_is_retried(monkeypatch):
    w, fake = _p_worker(monkeypatch, d_ranks=(0,))
    _lease(w)
    w._remote_agents.pop(D_ENGINE)
    fut: Future = Future()
    calls = []

    def ensure(engine_id, *a, **k):
        calls.append(engine_id)
        if len(calls) == 1:
            return fut
        w._remote_agents[D_ENGINE] = {(0, 0): "d-agent-0"}
        return None

    monkeypatch.setattr(w, "_ensure_handshake", ensure)
    w._do_start_push_kv(P_REQ, ([1, 2],), _rd())
    fut.set_exception(FakeDisconnect("handshake"))
    _writer(w)
    assert len(fake.handles_to_rank(0)) == 1
    fake.set_rank_state(0, "DONE")
    assert _p_step(w) == {P_REQ}
    assert w._k31_stats["p_pushes_recovered"] == 1


def _cancel(d_req: str = D_REQ) -> bytes:
    return K31_PUSH_CANCEL_PREFIX + msgspec.msgpack.encode(
        push_worker.NixlPushConnectorWorker._k31_px_payload(_rd() | {"request_id": d_req})
    )


def test_p_cancel_with_write_in_flight_waits_for_it(monkeypatch):
    w, fake = _p_worker(monkeypatch, d_ranks=(0,))
    _lease(w)
    w._do_start_push_kv(P_REQ, ([1, 2],), _rd())
    fake.deliver("d-agent-0", _cancel())
    _writer_loop_once(w)  # Routes the cancel.
    assert P_REQ in w._k31_p_release_pending
    assert _p_step(w) == set()  # WRITE still reading the blocks.
    assert _aborts(fake) == []
    fake.set_rank_state(0, "DONE")
    assert _p_step(w) == {P_REQ}
    _writer(w)
    assert [a for a, _ in _aborts(fake)] == ["d-agent-0"]


def test_p_cancel_before_announce_never_writes(monkeypatch):
    """D cancels before P finished: P answers at once (it holds nothing), and
    the later announcement is released without a WRITE."""
    w, fake = _p_worker(monkeypatch, d_ranks=(0,))
    fake.deliver("d-agent-0", PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(_rd()))
    fake.deliver("d-agent-0", _cancel())
    _writer_loop_once(w)
    assert w._pending_d_registrations == {}
    assert [a for a, _ in _aborts(fake)] == ["d-agent-0"]

    _lease(w)
    w._finished_blocks_inbox.put((P_REQ, ([1, 2],)))
    _writer_loop_once(w)
    assert fake.prepped == {}
    assert _p_step(w) == {P_REQ}


def test_p_off_switch_keeps_old_behaviour(monkeypatch):
    monkeypatch.setattr(push_worker, "_K31_PUSH_RECOVER", False)
    w, fake = _p_worker(monkeypatch, d_ranks=(0,))
    _lease(w)
    w._do_start_push_kv(P_REQ, ([1, 2],), _rd())
    fake.set_rank_state(0, FakeDisconnect("poll"))
    assert _p_step(w) == set()
    assert _p_step(w) == set()
    assert P_REQ in w._reqs_to_send  # Left to the lease, as before.
    assert _aborts(fake) == [] and w.test_dropped == []


def test_p_threaded_race_never_releases_blocks_under_a_write(monkeypatch):
    """Writer thread pushing while the main thread polls, with random
    disconnects at prep / post / poll: a request is never reported released
    while one of its WRITEs is still in flight, and every request ends."""
    w, fake = _p_worker(monkeypatch)
    rng = random.Random(1211)
    n = 60
    p_ids = [f"p-req-{i}" for i in range(n)]
    for rid in p_ids:
        _lease(w, rid)
    notif_to_p = {f"d-req-{i}:1".encode(): f"p-req-{i}" for i in range(n)}

    t = threading.Thread(target=w._push_writer_loop, daemon=True)
    t.start()
    released: set[str] = set()
    try:
        for i, rid in enumerate(p_ids):
            with fake.lock:
                fake.prep_fail = int(rng.random() < 0.1)
                fake.transfer_fail = int(rng.random() < 0.1)
            w._deferred_push_inbox.put(
                (rid, ([1, 2],), _rd() | {"request_id": f"d-req-{i}"})
            )
            w._push_writer_wake.set()
        deadline = time.time() + 20
        while len(released) < n and time.time() < deadline:
            with fake.lock:
                for h, st in fake.states.items():
                    if st == "PROC" and rng.random() < 0.3:
                        fake.states[h] = (
                            FakeDisconnect("poll") if rng.random() < 0.2 else "DONE"
                        )
            done = _p_step(w)
            with fake.lock:
                inflight = {
                    notif_to_p[notif]
                    for h, (_, notif) in fake.prepped.items()
                    if fake.states.get(h) == "PROC"
                }
            assert not (done & inflight), done & inflight
            assert not (done & released)
            released |= done
            w._push_writer_wake.set()
            time.sleep(0.002)
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        t.join(timeout=5)
    assert released == set(p_ids)


# ----------------------------------------------------------------- #
#  D side                                                            #
# ----------------------------------------------------------------- #


def _d_worker(monkeypatch: pytest.MonkeyPatch, p_ranks=((0, 0), (1, 0)), sole=True):
    """D worker (PP=1) registering with a PP=2 P engine: one notif agent per
    P stage, each a producer of this D rank."""
    w = _StubWriterWorker.fresh()
    fake = FakeNixl()
    w.nixl_wrapper = fake
    w.xfer_stats = MagicMock()
    w._log_failure = MagicMock()  # type: ignore[method-assign]
    w.transfer_topo = MagicMock()
    w.transfer_topo.tp_ratio.return_value = 1 if sole else 2
    agents = {r: f"p-agent-{r[0]}" for r in p_ranks}

    def connect() -> None:
        w._remote_agents[P_ENGINE] = dict(agents)

    connect()
    handshakes: list[str] = []
    fail_handshakes = [0]

    def ensure_handshake(engine_id, *a, **k):
        if engine_id in w._remote_agents:
            return None
        handshakes.append(engine_id)
        fut: Future = Future()
        if fail_handshakes[0]:
            fail_handshakes[0] -= 1
            fut.set_exception(FakeDisconnect("handshake"))
        else:
            connect()
            fut.set_result((agents, 0.0))
        return fut

    monkeypatch.setattr(w, "_ensure_handshake", ensure_handshake)
    w.test_handshakes = handshakes
    w.test_fail_handshakes = fail_handshakes
    w._recving_metadata[D_REQ] = ReqMeta(
        local_block_ids=([7, 8],),
        local_physical_block_ids=([7, 8],),
        tp_size=1,
        remote=RemoteMeta(
            block_ids=([1, 2],), host="h", port=1, engine_id=P_ENGINE, request_id=P_REQ
        ),
        pp_size=len({r[0] for r in p_ranks}),
    )
    return w, fake


def _d_rd() -> dict[str, Any]:
    rd = _registration_data(D_REQ, decode_engine_id=D_ENGINE)
    rd["remote_engine_id"] = P_ENGINE
    return rd


def _d_writer(w) -> None:
    """One writer pass: recovery step, then queued PUSH_REG sends."""
    w._k31_writer_step()
    while True:
        try:
            rid, rd = w._reg_send_inbox.get_nowait()
        except queue.Empty:
            break
        w._send_registration_when_fenced(rid, rd)


def _failed(w) -> list[str]:
    # The main thread applies the writer's decisions (through the D recv
    # watchdog) when it drains notifs, as it does every step.
    w._get_new_notifs()
    out = []
    while True:
        try:
            out.append(w._failed_recv_reqs.get_nowait())
        except queue.Empty:
            return out


def _regs_to(fake: FakeNixl, agent: str) -> int:
    return sum(1 for a, _ in fake.sent_with(PUSH_REG_NOTIF_PREFIX) if a == agent)


def _complete(w, sender: str, d_req: str = D_REQ, tp: int = 1) -> None:
    w._pending_completion_notifs.put((sender, f"{d_req}:{tp}".encode()))
    w._get_new_notifs()


def _abort(w, sender: str, d_req: str = D_REQ, tp: int = 1) -> None:
    w._pending_completion_notifs.put(
        (sender, K31_PUSH_ABORT_PREFIX + f"{d_req}:{tp}".encode())
    )
    w._get_new_notifs()


def test_d_notif_disconnect_rehandshakes_and_resends_to_missed_rank_only(monkeypatch):
    w, fake = _d_worker(monkeypatch)
    fake.send_fail["p-agent-1"] = 1
    w._do_send_reg_notif(D_REQ, _d_rd())
    assert _regs_to(fake, "p-agent-0") == 1 and _regs_to(fake, "p-agent-1") == 0
    assert P_ENGINE in w._k31_dead_p

    w._step_housekeeping()  # Main thread drops the dead engine's agents.
    assert P_ENGINE not in w._remote_agents
    assert sorted(fake.removed_agents) == ["p-agent-0", "p-agent-1"]
    _d_writer(w)  # Re-handshake, then the PUSH_REG to the missed rank only.
    _d_writer(w)
    assert w.test_handshakes == [P_ENGINE]
    assert _regs_to(fake, "p-agent-0") == 1 and _regs_to(fake, "p-agent-1") == 1
    assert D_REQ not in w._k31_reg_state
    assert w._k31_stats["d_reg_recovered"] == 1
    assert w._k31_stats["d_rehandshakes"] == 1

    _complete(w, "p-agent-0")
    _complete(w, "p-agent-1")
    assert D_REQ in w._recving_transfers and _failed(w) == []


def _never_connected(w) -> None:
    """No endpoint to P at all and every handshake fails: nothing is ever
    posted to a P rank."""
    w._remote_agents.pop(P_ENGINE)
    w.test_fail_handshakes[0] = 100


def test_d_nothing_posted_fails_promptly(monkeypatch):
    """No PUSH_REG was ever posted (no endpoint, every handshake fails): after
    the retries the receive fails at once (no P rank can have it, and each P
    rank writes only here), instead of waiting forever."""
    w, fake = _d_worker(monkeypatch)
    _never_connected(w)
    w._do_send_reg_notif(D_REQ, _d_rd())
    failed: list[str] = []
    for _ in range(push_worker._K31_RECOVER_RETRIES + 1):
        failed += _failed(w)
        w._step_housekeeping()
        _d_writer(w)
        _d_writer(w)
    failed += _failed(w)
    assert failed == [D_REQ]
    assert fake.sent_with(K31_PUSH_CANCEL_PREFIX) == []
    assert w._k31_stats["d_requests_failed"] == 1
    assert D_REQ not in w._k31h_recv_wd()._attempted


def test_d_raised_sends_count_as_maybe_delivered(monkeypatch):
    """Review 12-11: every send raised, but an RC transport error can lose the
    ACK of a message that reached P, and P may then write after D gave up.
    D must not fail fast: it cancels every rank it posted to and fails only
    once each has confirmed (PUSH_ABORT or its WRITE's completion)."""
    w, fake = _d_worker(monkeypatch)
    fake.send_fail = {"p-agent-0": -1, "p-agent-1": -1}
    w._do_send_reg_notif(D_REQ, _d_rd())
    for _ in range(push_worker._K31_RECOVER_RETRIES):
        w._step_housekeeping()
        _d_writer(w)
        _d_writer(w)
    assert _failed(w) == []
    assert w._k31_d_must_confirm[D_REQ] == {"p-agent-0", "p-agent-1"}
    assert D_REQ in w._k31h_recv_wd()._attempted  # Quarantine backstop.
    fake.send_fail = {}  # The link comes back: the held cancel goes out.
    w._step_housekeeping()
    _d_writer(w)
    assert sorted(a for a, _ in fake.sent_with(K31_PUSH_CANCEL_PREFIX)) == [
        "p-agent-0",
        "p-agent-1",
    ]
    _abort(w, "p-agent-0")
    assert _failed(w) == []
    _abort(w, "p-agent-1")
    assert _failed(w) == [D_REQ]
    assert D_REQ not in w.consumer_notification_counts_by_req


def test_d_partial_delivery_cancels_and_waits_for_the_rank_that_has_it(monkeypatch):
    """Rank 0 got the PUSH_REG, rank 1 never does: D cancels rank 0 and fails
    the receive only after rank 0 has answered (its WRITE can no longer land
    in the freed blocks)."""
    w, fake = _d_worker(monkeypatch)
    fake.send_fail["p-agent-1"] = -1
    w._do_send_reg_notif(D_REQ, _d_rd())
    for _ in range(push_worker._K31_RECOVER_RETRIES):
        w._step_housekeeping()
        _d_writer(w)
        _d_writer(w)
    assert _regs_to(fake, "p-agent-0") == 1  # Never sent twice.
    # The give-up found the engine dead (rank 1's last failure): the cancel is
    # held until the engine is dropped and re-handshaked.
    w._step_housekeeping()
    _d_writer(w)
    assert [a for a, _ in fake.sent_with(K31_PUSH_CANCEL_PREFIX)] == ["p-agent-0"]
    w._get_new_notifs()
    assert _failed(w) == []  # p-agent-0 may still write: wait.
    _abort(w, "p-agent-0")
    # p-agent-1's sends raised: it may hold the PUSH_REG too (lost ACK).
    assert _failed(w) == []
    _abort(w, "p-agent-1")
    assert _failed(w) == [D_REQ]


def test_d_partial_delivery_fails_after_the_write_lands(monkeypatch):
    w, fake = _d_worker(monkeypatch)
    fake.send_fail["p-agent-1"] = -1
    w._do_send_reg_notif(D_REQ, _d_rd())
    for _ in range(push_worker._K31_RECOVER_RETRIES):
        w._step_housekeeping()
        _d_writer(w)
        _d_writer(w)
    _complete(w, "p-agent-0")  # Its WRITE landed.
    assert _failed(w) == []  # Rank 1 may still write (maybe delivered).
    _abort(w, "p-agent-1")
    assert _failed(w) == [D_REQ]
    assert D_REQ not in w.consumer_notification_counts_by_req


def test_d_abort_waits_for_other_producer_in_flight(monkeypatch):
    """A producer aborts while the other is still writing: the receive fails
    only once the other's WRITE has completed (or aborted)."""
    w, fake = _d_worker(monkeypatch)
    w._do_send_reg_notif(D_REQ, _d_rd())
    _abort(w, "p-agent-1")
    assert _failed(w) == []
    _complete(w, "p-agent-0")
    assert _failed(w) == [D_REQ]
    assert D_REQ not in w._recving_transfers


def test_d_duplicate_completion_notif_counts_once(monkeypatch):
    w, fake = _d_worker(monkeypatch)
    _complete(w, "p-agent-0")
    _complete(w, "p-agent-0")
    assert D_REQ not in w._recving_transfers
    assert w._k31_stats["d_duplicate_notifs_ignored"] == 1
    _complete(w, "p-agent-1")
    assert D_REQ in w._recving_transfers


def test_d_heartbeat_disconnect_invalidates_only_that_engine(monkeypatch):
    w, fake = _d_worker(monkeypatch)
    w._remote_agents["other-engine"] = {(0, 0): "other-agent"}
    fake.send_fail["p-agent-0"] = 1
    meta = MagicMock()
    meta.heartbeat_by_engine = {
        P_ENGINE: SimpleNamespace(
            host="h",
            port=1,
            tp_size=1,
            dcp_size=1,
            pp_size=2,
            req_ids={P_REQ},
            leases={},
            registration_generation=0,
        )
    }
    w._hb_handshake_notif_only = True
    w._engine_clock_offset = {}
    w._remote_leases = {}
    w._send_heartbeats(meta)
    assert set(w._k31_dead_p) == {P_ENGINE}
    w._step_housekeeping()
    assert P_ENGINE not in w._remote_agents
    assert "other-engine" in w._remote_agents  # Healthy peers untouched.
    assert w._k31_stats["d_heartbeat_failed"] == 1


def test_d_rehandshake_failures_then_fail(monkeypatch):
    w, fake = _d_worker(monkeypatch)
    _never_connected(w)
    w._do_send_reg_notif(D_REQ, _d_rd())
    for _ in range(push_worker._K31_RECOVER_RETRIES + 1):
        w._step_housekeeping()
        _d_writer(w)
        _d_writer(w)
    assert _failed(w) == [D_REQ]
    assert len(w.test_handshakes) == push_worker._K31_RECOVER_RETRIES


def test_d_unsafe_topology_waits_for_every_producer(monkeypatch):
    """D TP > P TP: another D rank may have reached the P ranks this one
    missed, so even with no delivery here D waits for every rank."""
    w, fake = _d_worker(monkeypatch, sole=False)
    fake.send_fail = {"p-agent-0": -1, "p-agent-1": -1}
    w._do_send_reg_notif(D_REQ, _d_rd())
    for _ in range(push_worker._K31_RECOVER_RETRIES):
        w._step_housekeeping()
        _d_writer(w)
        _d_writer(w)
    w._get_new_notifs()
    assert _failed(w) == []
    _abort(w, "p-agent-0")
    assert _failed(w) == []
    _abort(w, "p-agent-1")
    assert _failed(w) == [D_REQ]


def test_d_failure_reaches_the_scheduler_as_failed_recving(monkeypatch):
    w, fake = _d_worker(monkeypatch, p_ranks=((0, 0),))
    pollable = base_tests.TestPushWriterNotifs._pollable_worker()
    for k in (
        "_invalid_block_ids",
        "_replicated_pcp_done_sending",
        "_expired_send_reqs",
        "use_host_buffer",
    ):
        setattr(w, k, getattr(pollable, k))
    w._dcp_gather = None
    w._report_invalid_block_ids = False
    _never_connected(w)
    w._do_send_reg_notif(D_REQ, _d_rd())
    for _ in range(push_worker._K31_RECOVER_RETRIES + 1):
        w._step_housekeeping()
        _d_writer(w)
        _d_writer(w)
    results = w.get_transfer_results()
    assert results.failed_recving == {D_REQ}
    assert D_REQ in results.finished_recving
    assert D_REQ not in w._recving_metadata


def test_d_off_switch_keeps_old_behaviour(monkeypatch):
    monkeypatch.setattr(push_worker, "_K31_PUSH_RECOVER", False)
    w, fake = _d_worker(monkeypatch)
    fake.send_fail = {"p-agent-0": -1, "p-agent-1": -1}
    w._do_send_reg_notif(D_REQ, _d_rd())
    w._step_housekeeping()
    assert _failed(w) == []
    assert w._k31_dead_p == {} and P_ENGINE in w._remote_agents
    assert w._k31_reg_state == {}


def test_backoff_doubles_on_repeat_invalidation(monkeypatch):
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MIN_BACKOFF_S", 1.0)
    monkeypatch.setattr(push_worker, "_K31_RECOVER_MAX_BACKOFF_S", 30.0)
    w, _ = _d_worker(monkeypatch)
    backoffs = []
    for _ in range(7):
        w._k31_mark_dead(w._k31_dead_p, P_ENGINE, "test", FakeDisconnect())
        backoffs.append(w._k31_backoff[P_ENGINE][0])
        w._k31_dead_p.clear()
    assert backoffs == [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0]
    assert w._k31_stats["remote_disconnects"] == 7
