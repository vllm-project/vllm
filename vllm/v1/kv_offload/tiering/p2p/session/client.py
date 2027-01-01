# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Client-role state machine for a single peer session.

Handles outgoing fetch requests, abort-on-timeout, abort-ack timeout,
and produces `LoadResult` for completed loads. The session coordinator
parses wire messages and dispatches typed arguments here; this module
never touches `ControlConnection` directly — it emits via the `send`
callback injected by the coordinator (which gates on ConnectAck).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
    TYPE_KEY,
    AbortFetchMsg,
    FetchMsg,
    LookupMsg,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.base import JobId

logger = init_logger(__name__)

# Load timeout for a symmetric-P2P fetch (the id ran the lookup phase).
# The probe already confirmed the peer holds every block, so a fetch that
# has not landed by now is stuck; fail fast and recompute locally.
_P2P_LOAD_TIMEOUT_S = 10.0
# Load timeout for a PD fetch. The prefiller may still be computing the
# blocks when the fetch arrives, so allow for a full prefill.
_PD_LOAD_TIMEOUT_S = 30.0
_ABORT_ACK_TIMEOUT_S = 5.0
_LOOKUP_TIMEOUT_S = 8.0


@dataclass(slots=True)
class _InboundLoadState:
    """Client-role state for a single in-flight load request.

    Lives in `_ClientRequestState.loads` keyed by round_seq for the
    duration of a fetch; the owning kv_request_id is the outer dict key.
    """

    job_id: int  # opaque ID assigned by the manager to this load request
    keys: list[OffloadKey]
    submitted_at: float
    # _P2P_LOAD_TIMEOUT_S or _PD_LOAD_TIMEOUT_S, fixed at submit time.
    timeout_s: float
    aborted_at: float | None = None
    # Set together with aborted_at, when the load is reported failed. The
    # peer may still be writing into its blocks, so their release waits on
    # this event: set on AbortAck/TransferDone, or when the session closes.
    release: threading.Event | None = None
    # Its AbortAck timed out; only close() can release it now.
    ack_expired: bool = False
    request_finished: bool = False
    pending_fetch: dict | None = None


@dataclass(slots=True)
class _ClientRequestState:
    """Per-kv_request_id client-side state.

    One entry per kv_request_id we're driving. Lookup-phase fields are
    used only by symmetric P2P (`do_p2p_fetch`); PD-only loads leave
    `probes`/`unsent` empty and drive just `phase` and `loads`. An
    entry is dropped once every field is idle — see `ClientRole._maybe_prune`.
    """

    # -- Lookup phase (symmetric P2P only; untouched for PD) --
    # Probe outcome per OffloadKey: None while in-flight (registered/sent
    # but unresolved), True/False once a LookupRespMsg lands. Unanswered
    # probes expire the session so the manager can fall back to local compute.
    probes: dict[OffloadKey, bool | None] = field(default_factory=dict)
    # OffloadKeys registered but not yet flushed onto the wire. Drained and
    # cleared by the next flush_pending_lookups.
    unsent: list[OffloadKey] = field(default_factory=list)
    # Keys the peer answered MISS in a round a fetch has since closed. The
    # peer holds nothing for them, so they are not lookup state; they only
    # spare a re-probe. Dropped when the request finishes.
    known_misses: set[OffloadKey] = field(default_factory=set)
    # Current lookup round. LookupMsgs carry it, each fetch closes it and
    # advances it, so every round's supply/demand/completion is isolated
    # on the wire. PD clients never probe, but each nonempty fetch also
    # advances the round; only the first PD fetch can be supplied.
    round_seq: int = 0
    # This id ran the symmetric lookup phase (register_lookup); a fetch
    # with keys then requires every key to be a confirmed probe. PD
    # loads never probe.
    probed: bool = False

    # The peer holds lookup state no FetchMsg has closed: a LookupMsg
    # was flushed since the last fetch. finish owes a terminal empty
    # FetchMsg while set, so the peer releases parked supply.
    peer_lookup_open: bool = False
    # In-flight loads keyed by the round their fetch carried. The
    # scheduler submits loads incrementally as chunks resolve, so several
    # can be in flight at once; TransferDone/AbortAck match by round.
    loads: dict[int, _InboundLoadState] = field(default_factory=dict)


class LoadResult(NamedTuple):
    """Result from a session poll, client side."""

    job_id: int
    kv_request_id: str
    success: bool
    # A failed load whose blocks the peer may still write: release them
    # once this is set.
    deferred_release: threading.Event | None = None
    request_finished: bool = False
    successful_keys: list[OffloadKey] | None = None


class ClientCloseResult(NamedTuple):
    """What the manager must fail when a peer session is torn down.

    `failed_jobs` is the `job_id` of every load still in flight and not
    yet reported; each becomes a `JobResult(success=False)`.
    `failed_req_ids` is every kv_request_id whose lookup() would otherwise
    defer forever on the dead
    peer — the in-flight loads plus any request holding an unresolved
    symmetric-P2P probe. `failed_jobs` is the subset of `failed_req_ids`
    that had a load job.
    """

    failed_jobs: list[int]
    failed_req_ids: list[str]


class ClientRole:
    """Client-side load state machine for one peer session.

    The coordinator owns the connection and the send-gating; this role
    is given a `send` callback and a `peer_id` for log messages and
    is otherwise self-contained.
    """

    def __init__(self, peer_id: str, send: Callable[[dict], None]) -> None:
        self._peer_id = peer_id
        self._send = send
        # All per-kv_request_id state lives here. Entries are created
        # lazily by request_blocks / register_lookup and dropped by
        # _maybe_prune once every field is idle.
        self._requests: dict[str, _ClientRequestState] = {}
        # kv_request_ids with unsent lookup keys for the next flush to
        # visit — the work-list that keeps flush_pending_lookups from
        # scanning every request each scheduler step. Mirrors the server's
        # _serve_pending. Populated by register_lookup, drained by
        # flush_pending_lookups, and discarded on finish/close.
        self._flush_pending: set[str] = set()
        # kv_request_ids with at least one fetch in flight or aborting — the
        # work-list collect_results walks for timeouts, and the
        # has_active_loads predicate, instead of scanning every request.
        # Kept in exact sync with ``st.loads``.
        self._active_loads: set[str] = set()
        self._completed_loads: list[LoadResult] = []
        # Per-request progress deadlines. Only newly resolved probes extend
        # them; additional keys and repeated scheduler polls do not.
        self._lookup_deadlines: dict[str, float] = {}
        # kv_request_ids whose probes a response resolved since the last drain.
        # The manager refreshes each one's lookup before the next engine step.
        self._resolved_lookups: list[str] = []
        # An abort still owes an ack if TransferDone arrived first.
        # Retain its original abort time after releasing the load.
        self._pending_abort_acks: dict[tuple[str, int], float] = {}
        # First abort whose acknowledgement timed out. Sticky until close.
        self._expired_abort_ack: tuple[str, int] | None = None

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _get_or_create_request(self, kv_request_id: str) -> _ClientRequestState:
        """Get or create the state entry for a kv_request_id."""
        st = self._requests.get(kv_request_id)
        if st is None:
            st = _ClientRequestState()
            self._requests[kv_request_id] = st
        return st

    def _maybe_prune(self, kv_request_id: str) -> None:
        """Drop the entry once it holds no live load or lookup state.

        `peer_lookup_open` is only read by `finish`, and every path
        that clears the last probe (fetch / finish / close) also settles
        it, so dropping on emptiness never loses a flag still in use.
        `known_misses` keeps the entry until `finish`, so a load completing
        doesn't discard them.
        """
        st = self._requests.get(kv_request_id)
        if (
            st is not None
            and not st.loads
            and not st.probes
            and not st.unsent
            and not st.known_misses
        ):
            del self._requests[kv_request_id]

    def _on_load_terminal(self, kv_request_id: str, st: _ClientRequestState) -> None:
        """Wind down id-level state once no load remains in flight."""
        if st.loads:
            return
        self._active_loads.discard(kv_request_id)
        self._maybe_prune(kv_request_id)

    def _abort_load(
        self, kv_request_id: str, round_seq: int, load: _InboundLoadState
    ) -> None:
        """Send AbortFetch and report the load failed now, deferring the
        release of its blocks until the peer confirms its WRITEs ended."""
        self._send(
            {
                TYPE_KEY: AbortFetchMsg.TYPE,
                AbortFetchMsg.KV_REQUEST_ID: kv_request_id,
                AbortFetchMsg.ROUND_SEQ: round_seq,
            }
        )
        load.aborted_at = time.monotonic()
        load.release = threading.Event()
        self._completed_loads.append(
            LoadResult(
                job_id=load.job_id,
                kv_request_id=kv_request_id,
                success=False,
                deferred_release=load.release,
                request_finished=load.request_finished,
            )
        )

    def abort_loads(self) -> None:
        """Abort every load not already aborting, for a cache reset.

        Sent loads are reported failed at once with their release deferred, so
        a drain waits only for the AbortAcks (or the abort-ack timeout's
        disconnect) instead of the full load timeout. Fetches still queued
        before transport handoff are marked aborted so the next poll fails
        them locally without sending an AbortFetch or deferring release.
        Lookup state is left alone.
        """
        for req_id in self._active_loads:
            for round_seq, load in self._requests[req_id].loads.items():
                if load.aborted_at is not None:
                    continue
                if load.pending_fetch is not None:
                    load.aborted_at = time.monotonic()
                else:
                    self._abort_load(req_id, round_seq, load)

    @property
    def has_active_loads(self) -> bool:
        """True while a fetch or its abort acknowledgement is outstanding."""
        return bool(self._active_loads or self._pending_abort_acks)

    @property
    def has_pending_results(self) -> bool:
        """True while completed load results have not yet been collected."""
        return bool(self._completed_loads)

    def get_expired_lookup(self) -> tuple[str, float] | None:
        """Return an expired request and seconds without progress, if any."""
        now = time.monotonic()
        for req_id, deadline in self._lookup_deadlines.items():
            if now >= deadline:
                return req_id, now - deadline + _LOOKUP_TIMEOUT_S
        return None

    @property
    def expired_abort_ack(self) -> tuple[str, int] | None:
        """The first `(kv_request_id, round_seq)` whose AbortAck timed out."""
        return self._expired_abort_ack

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def request_blocks(
        self,
        job_id: JobId,
        kv_request_id: str,
        keys: Sequence[OffloadKey],
        block_ids: Sequence[int],
        send_ready: bool,
    ) -> None:
        """Send the FetchMsg closing the current lookup round.

        The scheduler may submit several loads per kv_request_id as its
        matched prefix resolves incrementally; each fetch carries the
        round it closes so the loads stay independent on the wire.
        """
        logger.debug(
            "P2PSession %s: request_blocks job_id=%d kv_request_id=%s "
            "blocks=%d ready=%s",
            self._peer_id,
            job_id,
            kv_request_id,
            len(block_ids),
            send_ready,
        )
        st = self._requests.get(kv_request_id)
        if (
            st is not None
            and st.probed
            and keys
            and (not st.probes or not all(st.probes.get(key) is True for key in keys))
        ):
            reason = "no active probes" if not st.probes else "unconfirmed probe keys"
            logger.error(
                "P2PSession %s: failing symmetric fetch job_id=%d for "
                "kv_request_id=%s (%s; requested=%d, probes=%d)",
                self._peer_id,
                job_id,
                kv_request_id,
                reason,
                len(keys),
                len(st.probes),
            )
            self._completed_loads.append(
                LoadResult(
                    job_id=job_id,
                    kv_request_id=kv_request_id,
                    success=False,
                )
            )
            return
        if st is None:
            st = self._get_or_create_request(kv_request_id)
        round_seq = st.round_seq
        st.round_seq += 1
        fetch_keys = list(keys)
        fetch = {
            TYPE_KEY: FetchMsg.TYPE,
            FetchMsg.KV_REQUEST_ID: kv_request_id,
            FetchMsg.KEYS: fetch_keys,
            FetchMsg.BLOCK_INDEXES: [int(idx) for idx in block_ids],
            FetchMsg.ROUND_SEQ: round_seq,
        }
        st.loads[round_seq] = _InboundLoadState(
            job_id=job_id,
            submitted_at=time.monotonic(),
            timeout_s=_P2P_LOAD_TIMEOUT_S if st.probed else _PD_LOAD_TIMEOUT_S,
            keys=fetch_keys,
            pending_fetch=fetch,
        )
        self._active_loads.add(kv_request_id)
        st.peer_lookup_open = False
        self._send(fetch)
        # Issuing the fetch closes this lookup round, and the peer unpins
        # once it serves it: a cached HIT, and a probe sent under this
        # round, are re-probed under the next one. A MISS pins nothing and
        # is kept; keys not yet sent go out under the next round.
        st.known_misses.update(key for key, hit in st.probes.items() if hit is False)
        st.probes = dict.fromkeys(st.unsent)
        self._lookup_deadlines.pop(kv_request_id, None)

    def mark_fetch_sent(self, msg: dict) -> bool:
        """Reject retired, cancelled or expired fetches before transport handoff."""
        st = self._requests.get(msg[FetchMsg.KV_REQUEST_ID])
        load = st.loads.get(msg[FetchMsg.ROUND_SEQ]) if st is not None else None
        if (
            load is None
            or load.pending_fetch is not msg
            or load.aborted_at is not None
            or time.monotonic() - load.submitted_at >= load.timeout_s
        ):
            return False
        load.pending_fetch = None
        return True

    def can_send_terminal_fetch(self, kv_request_id: str) -> bool:
        """A terminal fetch must not close a newer live round on the peer."""
        st = self._requests.get(kv_request_id)
        if st is None:
            return True
        now = time.monotonic()
        return not (st.probes or st.unsent) and not any(
            load.aborted_at is None and now - load.submitted_at < load.timeout_s
            for load in st.loads.values()
        )

    def finish(self, kv_request_id: str, *, notify_peer: bool = False) -> None:
        """Finish a request: abort in-flight loads and release lookup state.

        Called from the session's `finish_request`. Sends an
        AbortFetchMsg per load not already aborting, and — independently —
        the terminal empty FetchMsg when the peer still holds lookup
        state no fetch has closed (its "request finished" signal: it
        releases lookup state, drains parked supply, and fires
        `cb.finish_request`). A later round's supply can be parked
        while an earlier round's load is still in flight, so both can be
        owed at once.

        notify_peer also sends the terminal for a PD consumer that never
        fetched and therefore has no client state.

        Then drop all probe/lookup state. Never-sent fetches fail locally on
        the next poll. Sent loads fail at once and keep their blocks until
        AbortAck, TransferDone, or session close.
        """
        self._completed_loads = [
            result._replace(request_finished=True)
            if result.kv_request_id == kv_request_id
            else result
            for result in self._completed_loads
        ]
        st = self._requests.get(kv_request_id)
        if st is None:
            if not notify_peer:
                return
            st = self._get_or_create_request(kv_request_id)
        for round_seq, load in st.loads.items():
            load.request_finished = True
            if load.aborted_at is not None:
                continue
            if load.pending_fetch is not None:
                load.aborted_at = time.monotonic()
            else:
                self._abort_load(kv_request_id, round_seq, load)
        st.probes.clear()
        st.unsent.clear()
        st.known_misses.clear()
        if st.peer_lookup_open or notify_peer:
            st.peer_lookup_open = False
            self._send(
                {
                    TYPE_KEY: FetchMsg.TYPE,
                    FetchMsg.KV_REQUEST_ID: kv_request_id,
                    FetchMsg.KEYS: [],
                    FetchMsg.BLOCK_INDEXES: [],
                    FetchMsg.ROUND_SEQ: st.round_seq,
                }
            )
        self._lookup_deadlines.pop(kv_request_id, None)
        self._flush_pending.discard(kv_request_id)
        self._maybe_prune(kv_request_id)

    def on_transfer_done(
        self,
        kv_request_id: str,
        success: bool,
        round_seq: int,
        successful_prefix_len: int,
    ) -> None:
        """Handle a TransferDoneMsg from the peer."""
        st = self._requests.get(kv_request_id)
        load = st.loads.get(round_seq) if st is not None else None
        if st is not None and load is not None:
            if successful_prefix_len and successful_prefix_len >= len(load.keys):
                raise ValueError("successful_prefix_len does not fit the fetch round")
            del st.loads[round_seq]
        if st is not None and load is not None and load.release is not None:
            # Already reported failed; the peer's WRITEs are over.
            assert load.aborted_at is not None
            self._pending_abort_acks[(kv_request_id, round_seq)] = load.aborted_at
            load.release.set()
            self._on_load_terminal(kv_request_id, st)
        elif st is not None and load is not None:
            successful_keys = None
            if successful_prefix_len:
                successful_keys = load.keys[:successful_prefix_len]
                if st.probed:
                    st.known_misses.add(load.keys[successful_prefix_len])
            self._completed_loads.append(
                LoadResult(
                    job_id=load.job_id,
                    kv_request_id=kv_request_id,
                    success=success,
                    request_finished=load.request_finished,
                    successful_keys=successful_keys,
                )
            )
            self._on_load_terminal(kv_request_id, st)
        else:
            # No matching in-flight load: either a duplicate
            # transfer_done from the peer (protocol violation) or a
            # benign race with a local cancel/abort/timeout that
            # already popped the entry. We don't track terminated ids,
            # so we can't tell — log so it's findable.
            logger.warning(
                "P2PSession %s: transfer_done for unknown kv_request_id=%s "
                "round=%s (duplicate from peer, or raced with local "
                "cancel/timeout)",
                self._peer_id,
                kv_request_id,
                round_seq,
            )

    def on_abort_ack(self, kv_request_id: str, round_seq: int) -> None:
        """Handle an AbortAckMsg from the peer."""
        # The peer replies to the older abort before processing a later fetch.
        if self._pending_abort_acks.pop((kv_request_id, round_seq), None) is not None:
            return

        st = self._requests.get(kv_request_id)
        load = st.loads.get(round_seq) if st is not None else None
        if st is not None and load is not None:
            # Every abort reported the load failed when it was sent; the
            # ack only releases its blocks.
            if load.release is None:
                raise ValueError("AbortAck does not match an aborting load")
            del st.loads[round_seq]
            load.release.set()
            self._on_load_terminal(kv_request_id, st)
        else:
            # See on_transfer_done: same ambiguity (duplicate ack
            # vs. raced with local cancel/timeout that already popped).
            logger.warning(
                "P2PSession %s: abort_ack for unknown kv_request_id=%s "
                "round=%s (duplicate from peer, or raced with local "
                "cancel/timeout)",
                self._peer_id,
                kv_request_id,
                round_seq,
            )

    # ------------------------------------------------------------------
    # Symmetric-P2P lookup (do_p2p_fetch=true)
    # ------------------------------------------------------------------

    def register_lookup(self, kv_request_id: str, key: bytes) -> bool | None:
        """Register or resolve one (kv_request_id, key) probe.

        Idempotent across scheduler steps:
        - First call: creates a pending entry, returns None.
        - Subsequent calls while in-flight: returns None.
        - Once a LookupRespMsg has resolved the entry: returns the cached
          bool result on every call without popping it.

        A resolved entry is retained until a fetch closes the round or the
        request finishes (`finish` clears all entries for the id). A
        request's block set can be re-probed across steps, so popping on
        read would make a repeat probe of an already-resolved key look
        brand-new and re-queue it, emitting a redundant LookupMsg for an
        answer we already hold. At fetch a HIT is dropped, forcing a fresh
        probe under the next round since the block is unpinned once
        served, while a MISS is kept for the rest of the request.
        """
        st = self._get_or_create_request(kv_request_id)
        st.probed = True
        okey = OffloadKey(key)
        if okey in st.known_misses:
            return False
        if okey in st.probes:
            return st.probes[okey]
        st.probes[okey] = None
        st.unsent.append(okey)
        self._flush_pending.add(kv_request_id)
        logger.debug(
            "P2P LOOKUP client %s: REGISTER kv_request_id=%s key=%s (unsent=%d)",
            self._peer_id,
            kv_request_id,
            key.hex()[:16],
            len(st.unsent),
        )
        return None

    def flush_pending_lookups(self, send_ready: bool) -> None:
        """Send a LookupMsg for each kv_request_id with unsent entries.

        Called once per scheduler step from the manager's
        `on_schedule_end()`. A request's block set may be discovered
        across several scheduler steps, so more than one LookupMsg can
        go out per kv_request_id — one per step that registered new
        keys, all tagged with the current round. register_lookup()
        de-dups in-flight and already-resolved (req_id, key) pairs, so
        each LookupMsg carries only the keys first probed in that step.
        Wait for ConnectAckMsg before sending or starting the response deadline.

        Only requests that registered new keys since the last flush are
        visited — the `_flush_pending` work-list avoids scanning every
        live request each scheduler step.
        """
        if not send_ready:
            return
        for req_id in self._flush_pending:
            st = self._requests.get(req_id)
            if st is None or not st.unsent:
                continue
            # The peer now holds lookup state for this id; finish owes a
            # terminal empty FetchMsg until a fetch closes it.
            st.peer_lookup_open = True
            self._lookup_deadlines.setdefault(
                req_id, time.monotonic() + _LOOKUP_TIMEOUT_S
            )
            logger.debug(
                "P2P LOOKUP client %s: SEND LookupMsg kv_request_id=%s keys=%d",
                self._peer_id,
                req_id,
                len(st.unsent),
            )
            self._send(
                {
                    TYPE_KEY: LookupMsg.TYPE,
                    LookupMsg.KV_REQUEST_ID: req_id,
                    LookupMsg.KEYS: list(st.unsent),
                    LookupMsg.ROUND_SEQ: st.round_seq,
                }
            )
            st.unsent = []
        self._flush_pending.clear()

    def on_lookup_resp(
        self,
        kv_request_id: str,
        keys: Sequence[bytes],
        hits: Sequence[bool],
    ) -> None:
        """Apply per-pair hit/miss results from a peer.

        Pairs that don't match a known entry (already cancelled or
        never asked) are silently dropped — the producer is free to
        split or coalesce responses.
        """
        n_hit = sum(1 for hit in hits if hit)
        logger.debug(
            "P2P LOOKUP client %s: RECV LookupRespMsg kv_request_id=%s "
            "keys=%d hits=%d misses=%d",
            self._peer_id,
            kv_request_id,
            len(keys),
            n_hit,
            len(hits) - n_hit,
        )
        st = self._requests.get(kv_request_id)
        if st is None:
            return
        progressed = False
        for h, hit in zip(keys, hits):
            key = OffloadKey(h)
            if key in st.probes:
                progressed |= st.probes[key] is None
                st.probes[key] = hit
        if progressed:
            self._resolved_lookups.append(kv_request_id)
        if all(hit is not None for hit in st.probes.values()):
            self._lookup_deadlines.pop(kv_request_id, None)
        elif progressed:
            self._lookup_deadlines[kv_request_id] = time.monotonic() + _LOOKUP_TIMEOUT_S

    def take_resolved_lookups(self) -> list[str]:
        """Drain kv_request_ids whose probes a response just resolved."""
        resolved = self._resolved_lookups
        self._resolved_lookups = []
        return resolved

    def collect_results(self) -> list[LoadResult]:
        """Walk load timeouts and drain completed loads.

        A load past its load timeout (`_P2P_LOAD_TIMEOUT_S` or
        `_PD_LOAD_TIMEOUT_S`) gets an AbortFetchMsg and is reported failed
        at once, with its blocks' release deferred. One whose AbortAck then
        misses `_ABORT_ACK_TIMEOUT_S` is recorded in `expired_abort_ack`,
        so the session disconnects and close() releases it.
        Fetches never handed to the transport fail locally without an abort.
        """
        now = time.monotonic()
        to_remove: list[tuple[str, int]] = []
        for req_id in self._active_loads:
            st = self._requests[req_id]
            assert st.loads
            for round_seq, load in st.loads.items():
                if load.pending_fetch is not None and (
                    load.aborted_at is not None
                    or now - load.submitted_at >= load.timeout_s
                ):
                    if load.aborted_at is None:
                        logger.warning(
                            "P2PSession %s: queued fetch %s round=%s timed out "
                            "before transport handoff",
                            self._peer_id,
                            req_id,
                            round_seq,
                        )
                    self._completed_loads.append(
                        LoadResult(
                            load.job_id,
                            req_id,
                            success=False,
                            request_finished=load.request_finished,
                        )
                    )
                    to_remove.append((req_id, round_seq))
                    continue
                if load.aborted_at is None:
                    if now - load.submitted_at >= load.timeout_s:
                        logger.warning(
                            "P2PSession %s: %s round=%s timed out, sending abort",
                            self._peer_id,
                            req_id,
                            round_seq,
                        )
                        self._abort_load(req_id, round_seq, load)
                elif (
                    not load.ack_expired
                    and now - load.aborted_at >= _ABORT_ACK_TIMEOUT_S
                ):
                    load.ack_expired = True
                    if self._expired_abort_ack is None:
                        self._expired_abort_ack = (req_id, round_seq)
                    logger.warning(
                        "P2PSession %s: abort_ack timed out for "
                        "kv_request_id=%s round=%s",
                        self._peer_id,
                        req_id,
                        round_seq,
                    )

        for req_id in {req_id for req_id, _ in to_remove}:
            self._send(
                {
                    TYPE_KEY: FetchMsg.TYPE,
                    FetchMsg.KV_REQUEST_ID: req_id,
                    FetchMsg.KEYS: [],
                    FetchMsg.BLOCK_INDEXES: [],
                    FetchMsg.ROUND_SEQ: self._requests[req_id].round_seq,
                }
            )
        for req_id, round_seq in to_remove:
            st = self._requests[req_id]
            del st.loads[round_seq]
            self._on_load_terminal(req_id, st)

        if self._expired_abort_ack is None:
            for key, aborted_at in self._pending_abort_acks.items():
                if now - aborted_at >= _ABORT_ACK_TIMEOUT_S:
                    self._expired_abort_ack = key
                    break

        results = self._completed_loads
        self._completed_loads = []
        return results

    def close(self) -> ClientCloseResult:
        """Tear down, reporting work the dead peer can no longer complete.

        A request is failed if it has a load in flight (its job fails) or
        holds an unresolved symmetric-P2P probe (its lookup() would defer
        forever on an answer that can never arrive). See `ClientCloseResult`.
        The end of the session is the release point for every load already
        reported failed: their deferred releases are set here.
        """
        # Results never collected still owe their job an outcome.
        failed_jobs = [r.job_id for r in self._completed_loads]
        for st in self._requests.values():
            for load in st.loads.values():
                if load.release is not None:
                    load.release.set()
                else:
                    failed_jobs.append(load.job_id)
        failed_req_ids = [
            req_id
            for req_id, st in self._requests.items()
            if any(not load.request_finished for load in st.loads.values())
            or any(hit is None for hit in st.probes.values())
        ]
        self._requests.clear()
        self._flush_pending.clear()
        self._active_loads.clear()
        self._completed_loads.clear()
        self._lookup_deadlines.clear()
        self._pending_abort_acks.clear()
        return ClientCloseResult(failed_jobs=failed_jobs, failed_req_ids=failed_req_ids)
