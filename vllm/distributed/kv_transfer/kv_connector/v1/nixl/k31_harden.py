# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[KV-harden] Time bounds so that no KV transfer failure can deadlock a
P/D server pair.

Incident (two long GB300 runs): an RDMA fabric fault left NIXL
endpoints dead (NIXL_ERR_REMOTE_DISCONNECT). In push mode nothing bounded the
resulting waits:

* D: a request whose PUSH_REG notif or P WRITE failed waited for its KV forever
  in WAITING_FOR_REMOTE_KVS, holding its D blocks. D KV filled, D gated every
  admission, and the requests queued behind the gate stayed in D's waiting
  queue.
* P: D sends lease heartbeats for every request it tracks, from arrival until
  the KV arrives or the request finishes, so D requests that are stuck or
  queued renewed P's send leases indefinitely. P KV stayed at 96-100% with
  nothing running, and kv_lease_duration (120 s) never applied.

This module holds the bookkeeping. The connector workers call it from small
`[KV-harden]` blocks:

* `RecvWatchdog` (D, push and pull) bounds how long an admitted request waits
  for remote KV. The clock starts when the D worker receives the recv, after D
  admitted the request and allocated its blocks. At the bound the request is
  abandoned: its heartbeats stop, so P's lease lapses, and no PUSH_REG is sent
  for it any more. It is then reported through the normal failure path
  (`failed_recving`), where the scheduler's kv_load_failure_policy recomputes or
  fails it and frees its blocks. In push mode the D blocks stay held for a
  quarantine if a PUSH_REG may have reached P, so that a late P WRITE cannot
  land in reused blocks. A request whose PUSH_REG never reached P fails at once.
  In pull mode the blocks of READs released in flight stay held for READ_DRAIN_S.
* `LeaseCap` (P, push) caps how far heartbeats can extend a send lease, and
  shortens the lease of a request whose push failed. Without it, P can pin
  blocks indefinitely.
* `WriteTimer` (P, push) bounds an in-flight WRITE. Past the bound P tries to
  release the WRITE's handles. Only a handle that releases successfully counts
  as done, and only then are its source blocks freed. A released handle is
  NOT proof that the RDMA WRITE stopped: NIXL's UCX backend cancels the
  in-flight request (ucp_request_cancel; its own comment says that "may not be
  enough"), and a posted RDMA WRITE cannot be recalled from the NIC. So P never
  tells D (PUSH_ABORT) about a WRITE released this way; D's quarantine, which
  outlasts the RC retry timeout by minutes, decides when its blocks are free.

The knobs are environment variables, read at import:

    VLLM_K31_KV_WAIT_TIMEOUT_S      D wait bound (s); 0 disables. In push
                                    mode, where the wait includes P's queue
                                    and prefill, only if set.              [60]
    VLLM_K31_P_WRITE_TIMEOUT_S      P in-flight WRITE bound (s); 0 off.    [60]
    VLLM_K31_KV_LEASE_MAX_S         P push lease hard cap (s); 0 off.    [1800]
    VLLM_K31_P_FAILED_PUSH_GRACE_S  P lease left after a failed push (s).   [5]

The push quarantine on D is `kv_lease_duration + VLLM_K31_P_WRITE_TIMEOUT_S
+ 5 s`. This assumes that P and D share kv_lease_duration and these
environment variables, which the recipes do.
"""

from __future__ import annotations

import dataclasses
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Container
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("[KV-harden] ignoring non-numeric %s=%r", name, raw)
        return default


KV_WAIT_TIMEOUT_S = _env_float("VLLM_K31_KV_WAIT_TIMEOUT_S", 60.0)
P_WRITE_TIMEOUT_S = _env_float("VLLM_K31_P_WRITE_TIMEOUT_S", 60.0)
# 1800 s, not 600: the cap counts from P finish, so it also bounds a healthy
# request queued on D (D-GATE backlog) whose heartbeats keep P's lease alive;
# the D recv watchdog and push recovery are the first-line nets for the
# incident's stuck requests, this cap only the last one.
KV_LEASE_MAX_S = _env_float("VLLM_K31_KV_LEASE_MAX_S", 1800.0)
P_FAILED_PUSH_GRACE_S = _env_float("VLLM_K31_P_FAILED_PUSH_GRACE_S", 5.0)
# Slack on top of the P lease + WRITE bound before D reuses abandoned blocks.
_QUARANTINE_SLACK_S = 5.0
# How long D keeps the blocks of READs it released in flight. On RC transports no
# late response lands past the retry timeout; EFA has no documented bound.
READ_DRAIN_S = 60.0
# How often the D watchdog scans (it runs from get_transfer_results, which
# may be polled between steps).
_POLL_INTERVAL_S = 0.5
# Remember this many failed request ids, to drop late events for them.
_MAX_FAILED_IDS = 8192
_STATS_LOG_INTERVAL_S = 60.0


def recv_wait_timeout_s(push: bool) -> float:
    """The D wait bound of the transfer mode."""
    if push and not os.environ.get("VLLM_K31_KV_WAIT_TIMEOUT_S"):
        return 0.0
    return KV_WAIT_TIMEOUT_S


def push_quarantine_s(kv_lease_duration: float) -> float:
    """How long D keeps an abandoned push request's blocks once a PUSH_REG
    may have reached P. P stops posting WRITEs once its lease lapses: at most
    kv_lease_duration after the last heartbeat D sent, and D stops heartbeats
    at abandonment. A WRITE posted before then ends, or is released, within
    P_WRITE_TIMEOUT_S."""
    write_bound = P_WRITE_TIMEOUT_S if P_WRITE_TIMEOUT_S > 0 else 60.0
    return float(kv_lease_duration) + write_bound + _QUARANTINE_SLACK_S


def strip_heartbeats(heartbeat_by_engine: dict[str, Any], drops: set[str]):
    """Copy of `heartbeat_by_engine` (engine -> HeartbeatInfo) without the
    remote request ids in `drops`; engines left with none are omitted."""
    out = {}
    for engine_id, info in heartbeat_by_engine.items():
        req_ids = info.req_ids - drops
        if not req_ids:
            continue
        if len(req_ids) == len(info.req_ids):
            out[engine_id] = info
            continue
        leases = {k: v for k, v in info.leases.items() if k not in drops}
        out[engine_id] = dataclasses.replace(info, req_ids=req_ids, leases=leases)
    return out


class RecvWatchdog:
    """D side: bounds the wait of every admitted recv (see module docstring).

    Main thread: `track`, `poll`, `forget`, `defer`, `abandon`.
    Push writer thread: `begin_send` / `end_send` around a PUSH_REG send.
    `_lock` makes "is it abandoned?" (writer) and "may P have it?" (main)
    atomic with respect to each other.
    """

    def __init__(
        self,
        timeout_s: float = KV_WAIT_TIMEOUT_S,
        quarantine_s: float = 0.0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.timeout_s = timeout_s
        self.quarantine_s = quarantine_s
        self._clock = clock
        self._lock = threading.Lock()
        # rid -> arrival time; insertion (= arrival) order.
        self._t0: dict[str, float] = {}
        # PUSH_REG possibly delivered to P (send attempted, not known failed).
        self._attempted: set[str] = set()
        # Abandoned rid -> time from which it may be failed.
        self._abandoned: dict[str, float] = {}
        # Abandoned rid -> remote (P) request id, for heartbeat stripping.
        self._hb_drop: dict[str, str] = {}
        self._quarantined: set[str] = set()
        self._failed: OrderedDict[str, None] = OrderedDict()
        self._next_poll = 0.0
        self.n_abandoned = 0
        self.n_failed_fast = 0
        self.n_failed_quarantined = 0
        self.n_send_skipped = 0

    @property
    def enabled(self) -> bool:
        return self.timeout_s > 0

    def now(self) -> float:
        return self._clock()

    # --- main thread ---------------------------------------------------- #

    def track(self, rid: str) -> None:
        if self.enabled:
            self._t0.setdefault(rid, self._clock())

    def abandon(
        self,
        rid: str,
        remote_rid: str | None = None,
        force_quarantine: bool = False,
    ) -> float:
        """Stop the request's PUSH_REG and heartbeats; return the time from
        which its blocks may be reused.

        `force_quarantine`: a producer may write into this worker's blocks
        whatever this worker's own PUSH_REG did (D TP > P TP: a P rank writes
        every D rank it pairs with on any D rank's PUSH_REG), so the
        per-worker `_attempted` record cannot clear it."""
        now = self._clock()
        with self._lock:
            if rid in self._abandoned:
                return self._abandoned[rid]
            quarantined = force_quarantine or rid in self._attempted
            fail_at = now + self.quarantine_s if quarantined else now
            self._abandoned[rid] = fail_at
            if quarantined:
                self._quarantined.add(rid)
        if remote_rid:
            self._hb_drop[rid] = remote_rid
        self.n_abandoned += 1
        return fail_at

    def poll(self, live: Container[str]) -> list[str] | None:
        """Requests past the bound and not yet abandoned (none when the bound
        is disabled); None when the last scan was under _POLL_INTERVAL_S ago.
        Entries no longer in `live` (finished normally) are dropped."""
        now = self._clock()
        if now < self._next_poll:
            return None
        self._next_poll = now + _POLL_INTERVAL_S
        if not self.enabled:
            return []  # Explicit `abandon` calls still go through `due`.
        for rid in [r for r in self._t0 if r not in live]:
            self.forget(rid)
        newly: list[str] = []
        for rid, t0 in self._t0.items():
            if now - t0 < self.timeout_s:
                break  # arrival order: the rest are younger
            if rid not in self._abandoned:
                newly.append(rid)
        return newly

    def due(self) -> list[str]:
        """Abandoned requests whose quarantine is over. Each is the caller's
        to `mark_failed` (reported) or `defer` (retry later)."""
        now = self._clock()
        with self._lock:
            return [r for r, t in self._abandoned.items() if now >= t]

    def defer(self, rid: str, delay_s: float, *, quarantine: bool = False) -> None:
        """Hold an abandoned request's blocks for another `delay_s`."""
        with self._lock:
            if rid in self._abandoned:
                self._abandoned[rid] = self._clock() + delay_s
                if quarantine:
                    self._quarantined.add(rid)

    def mark_failed(self, rid: str) -> None:
        with self._lock:
            quarantined = rid in self._quarantined
        if quarantined:
            self.n_failed_quarantined += 1
        else:
            self.n_failed_fast += 1
        self._failed[rid] = None
        while len(self._failed) > _MAX_FAILED_IDS:
            self._failed.popitem(last=False)
        self.forget(rid)

    def forget(self, rid: str) -> None:
        self._t0.pop(rid, None)
        self._hb_drop.pop(rid, None)
        with self._lock:
            self._abandoned.pop(rid, None)
            self._attempted.discard(rid)
            self._quarantined.discard(rid)

    def was_failed(self, rid: str) -> bool:
        return rid in self._failed

    def heartbeat_drops(self) -> set[str]:
        return set(self._hb_drop.values())

    # --- push writer thread -------------------------------------------- #

    def begin_send(self, rid: str) -> bool:
        """False: the request was abandoned (or failed); do not send."""
        with self._lock:
            if rid in self._abandoned or rid in self._failed:
                self.n_send_skipped += 1
                return False
            self._attempted.add(rid)
            return True

    def end_send(self, rid: str, delivered: bool) -> None:
        """`delivered`: P may hold the PUSH_REG. A send that raised counts as
        delivered: an RC transport error (e.g. 'transport retry counter
        exceeded') can lose the ACK of a message that did reach P. Pass False
        only when nothing was posted (no endpoint, failed handshake)."""
        if delivered:
            return
        with self._lock:
            # Abandonment already chose its quarantine from `_attempted`.
            if rid not in self._abandoned:
                self._attempted.discard(rid)

    def is_abandoned(self, rid: str) -> bool:
        with self._lock:
            return rid in self._abandoned


class LeaseCap:
    """P side (push): caps send-lease deadlines (see module docstring)."""

    def __init__(
        self,
        max_s: float = KV_LEASE_MAX_S,
        failed_grace_s: float = P_FAILED_PUSH_GRACE_S,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.max_s = max_s
        self.failed_grace_s = max(0.0, failed_grace_s)
        self._clock = clock
        self._cap: dict[str, float] = {}
        # Requests whose push failed before their lease was armed.
        self._failed_early: set[str] = set()
        self.n_capped = 0
        self.n_shortened = 0

    def arm(self, rid: str) -> None:
        now = self._clock()
        if self.max_s > 0:
            self._cap.setdefault(rid, now + self.max_s)
        if rid in self._failed_early:
            self._failed_early.discard(rid)
            self._shorten_cap(rid, now)

    def clamp(self, rid: str, deadline: float) -> float:
        cap = self._cap.get(rid)
        if cap is None or deadline <= cap:
            return deadline
        self.n_capped += 1
        return cap

    def _shorten_cap(self, rid: str, now: float) -> float:
        cap = min(self._cap.get(rid, math.inf), now + self.failed_grace_s)
        self._cap[rid] = cap
        self.n_shortened += 1
        return cap

    def push_failed(self, rid: str, leases: dict[str, float]) -> None:
        """The request's push failed and all its WRITE handles are released:
        let its lease run out within the grace period, whatever heartbeats
        say."""
        now = self._clock()
        if rid in leases:
            leases[rid] = min(leases[rid], self._shorten_cap(rid, now))
        else:
            self._failed_early.add(rid)
            if len(self._failed_early) > _MAX_FAILED_IDS:
                self._failed_early.pop()

    def forget(self, rid: str) -> None:
        self._cap.pop(rid, None)
        self._failed_early.discard(rid)


class WriteTimer:
    """P side (push): when each request's WRITEs were posted."""

    def __init__(
        self,
        timeout_s: float = P_WRITE_TIMEOUT_S,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.timeout_s = timeout_s
        self._clock = clock
        self._t0: dict[str, float] = {}
        self.n_timed_out = 0
        self.n_release_failed = 0

    def started(self, rid: str) -> None:
        if self.timeout_s > 0:
            self._t0.setdefault(rid, self._clock())

    def expired(self) -> list[str]:
        if not self._t0:
            return []
        now = self._clock()
        out = []
        for rid, t0 in self._t0.items():
            if now - t0 < self.timeout_s:
                break  # insertion order
            out.append(rid)
        return out

    def forget(self, rid: str) -> None:
        self._t0.pop(rid, None)


class StatsLogger:
    """Rate-limited summary of what the safety nets did, per side."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._next: dict[str, float] = {}
        self._last: dict[str, tuple[int, ...]] = {}

    def maybe_log(self, side: str, **counts: int) -> None:
        now = self._clock()
        if now < self._next.setdefault(side, now + _STATS_LOG_INTERVAL_S):
            return
        self._next[side] = now + _STATS_LOG_INTERVAL_S
        values = tuple(counts.values())
        if not any(values) or values == self._last.get(side):
            return
        self._last[side] = values
        logger.warning(
            "[KV-harden] %s cumulative: %s",
            side,
            ", ".join(f"{k} {v}" for k, v in counts.items()),
        )
