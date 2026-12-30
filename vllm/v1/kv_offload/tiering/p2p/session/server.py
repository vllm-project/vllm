# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Server-role state machine for a single peer session.

Owns block matching (supply vs. demand), inflight RDMA transfers, store-job
timeouts, abort-drain, and produces `StoreResult` for completed stores.
The session coordinator parses wire messages and dispatches typed
arguments here; this module never touches `ControlConnection` directly
— it emits via the `send` callback injected by the coordinator (which
gates on ConnectAck).

Protocol violations the role can detect (today: duplicate `FetchMsg`
for the same `kv_request_id`) are surfaced as `ValueError` so the
coordinator's `_dispatch_message` can reuse its existing
`_protocol_error` path.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import takewhile
from typing import TYPE_CHECKING, NamedTuple

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext
from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
    TYPE_KEY,
    AbortAckMsg,
    LookupRespMsg,
    TransferDoneMsg,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.base import JobId, ParentManager
    from vllm.v1.kv_offload.tiering.p2p.data import DataTransport

logger = init_logger(__name__)

_STORE_TIMEOUT_S = 30.0
_CANCEL_DRAIN_TIMEOUT_S = 10.0
# Minimum spacing between wait-mode cancel attempts for one round. Each
# attempt calls into NIXL on the scheduler thread, so an unconfirmed
# cancellation is retried at this rate instead of on every poll tick.
_CANCEL_RETRY_INTERVAL_S = 0.1
_PENDING_SERVE_TIMEOUT_S = 5.0


class StoreResult(NamedTuple):
    """Result from a session poll, server side."""

    job_id: int
    success: bool


class StoreDrainResult(NamedTuple):
    """Failed queued stores and PD ids whose handoffs cannot be resumed."""

    stores: list[StoreResult]
    reaped_pd_ids: set[str]


class _MatchResult(NamedTuple):
    """Result of block matching: pairs ready for transfer."""

    local_idxs: list[int]
    remote_idxs: list[int]
    # The set of store job IDs that contributed blocks
    job_ids: set[int]
    keys: list[OffloadKey]


@dataclass(slots=True)
class _PendingFetch:
    deadline: float
    ctx: ReqContext | None = None


@dataclass(slots=True)
class _OutboundRequestState:
    """Server-role state for a single fetch round of a peer request.

    A kv_request_id may run several lookup→fetch rounds; rounds live in
    `_ServerRequestState.outbound` keyed by the wire `round_seq`, so
    terminals touch only their own round.
    """

    lookup_hits: set[OffloadKey] | None = None
    demand_received: bool = False
    available: dict[OffloadKey, tuple[int, int]] = field(
        default_factory=dict
    )  # key → (job_id, local_block_idx): blocks we have, awaiting demand
    demanded: dict[OffloadKey, int] = field(
        default_factory=dict
    )  # key → remote_block_idx: blocks peer wants, awaiting supply
    # Keys of a symmetric fetch, in the peer's order.
    fetch_keys: Sequence[OffloadKey] = ()
    # Keys among them that a finished transfer wrote.
    written: set[OffloadKey] = field(default_factory=set)
    remaining: int = 0  # blocks that need to be transferred to client
    finishing: bool = False  # Signal finish request ASAP
    inflight: int = 0  # transfers submitted for this round, not yet polled
    # The round was cancelled (a store job timed out, or the peer aborted
    # it) while transfers may still be writing to the peer. Its jobs fail,
    # but a job keeps its pin until every transfer carrying it is terminal:
    # NIXL cannot stop a WRITE that is already in flight.
    cancelled: bool = False
    # Last wait-mode cancel attempt for this round's transfers (monotonic).
    last_cancel_at: float | None = None
    # Job IDs that submit_store'd blocks for this round and have not
    # yet emitted a StoreResult. The terminal-finalize helper drains
    # this set; poll-done and poll-failed discard entries as their
    # StoreResults fire.
    pending_job_ids: set[int] = field(default_factory=set)

    def add_stored_blocks(
        self,
        keys: Iterable[OffloadKey],
        block_ids: Sequence[int],
        job_id: int,
    ) -> _MatchResult:
        """Add locally-stored blocks. Returns matched pairs."""
        self.pending_job_ids.add(job_id)
        local_idxs: list[int] = []
        remote_idxs: list[int] = []
        matched_keys: list[OffloadKey] = []
        for key, local_idx in zip(keys, block_ids):
            remote_idx = self.demanded.pop(key, None)
            if remote_idx is not None:
                local_idxs.append(local_idx)
                remote_idxs.append(remote_idx)
                matched_keys.append(key)
            else:
                self.available[key] = (job_id, local_idx)
        return _MatchResult(
            local_idxs=local_idxs,
            remote_idxs=remote_idxs,
            job_ids={job_id} if local_idxs else set(),
            keys=matched_keys,
        )

    def add_prefix_blocks(
        self,
        keys: Iterable[OffloadKey],
        block_ids: Sequence[int],
        job_id: int,
    ) -> _MatchResult:
        """Add stored blocks that extend the fetch prefix. Returns matched pairs."""
        stored = dict(zip(keys, block_ids))
        prefix: list[OffloadKey] = []
        for key in self.fetch_keys:
            if key in stored:
                prefix.append(key)
            elif key in self.demanded:
                break
        return self.add_stored_blocks(prefix, [stored[k] for k in prefix], job_id)

    def written_prefix_len(self) -> int:
        """Leading keys of the fetch that a finished transfer wrote."""
        return sum(1 for _ in takewhile(self.written.__contains__, self.fetch_keys))

    def add_fetch_demand(
        self,
        keys: Sequence[OffloadKey],
        block_indexes: Sequence[int],
    ) -> _MatchResult:
        """Register the peer's fetch demand. Returns matched pairs."""
        local_idxs: list[int] = []
        remote_idxs: list[int] = []
        job_ids: set[int] = set()
        matched_keys: list[OffloadKey] = []
        for key, remote_idx in zip(keys, block_indexes):
            stored_entry = self.available.pop(key, None)
            if stored_entry is not None:
                stored_job_id, local_idx = stored_entry
                local_idxs.append(local_idx)
                remote_idxs.append(remote_idx)
                job_ids.add(stored_job_id)
                matched_keys.append(key)
            else:
                self.demanded[key] = remote_idx
        return _MatchResult(
            local_idxs=local_idxs,
            remote_idxs=remote_idxs,
            job_ids=job_ids,
            keys=matched_keys,
        )


@dataclass(slots=True)
class _InflightXfer:
    """Metadata for a single inflight RDMA transfer, keyed by transfer_id."""

    kv_request_id: str
    block_count: int
    # The set of store job IDs that contributed blocks to this transfer.
    job_ids: set[int]
    # Round this transfer serves and its key in ``st.outbound``;
    # remaining/finalize apply only while the round is still registered.
    # Dummy default for test-seeded entries.
    round: _OutboundRequestState = field(default_factory=_OutboundRequestState)
    round_key: int = 0
    submitted_at: float = field(default_factory=lambda: time.monotonic())
    # Keys of the blocks this transfer writes.
    keys: Sequence[OffloadKey] = ()


@dataclass(slots=True)
class _ActiveLookup:
    """In-flight state for one inbound LookupMsg.

    Aggregates per-key HIT/MISS resolutions and defers the single
    outbound LookupRespMsg until every key has been resolved or the
    `deadline` fires (remaining `pending` keys then force-MISS).
    Exactly one LookupRespMsg is emitted per LookupMsg, carrying every
    key in the original wire order.
    """

    lookup_id: int
    kv_request_id: str
    ctx: ReqContext
    round_seq: int = 0
    # Keys from the inbound LookupMsg, preserved in wire order so
    # the aggregated response goes back in the same order.
    keys: list[OffloadKey] = field(default_factory=list)
    # Per-key resolution: True = HIT, False = MISS. A key is present
    # here once definitively resolved; still-pending keys are only
    # in ``pending``.
    resolved: dict[OffloadKey, bool] = field(default_factory=dict)
    # Keys still awaiting resolution (RETRY from
    # ``parent.lookup``); re-polled by ``_resolve_pending_lookups``.
    pending: set[OffloadKey] = field(default_factory=set)
    # Absolute deadline (``time.monotonic``). Once reached, remaining
    # ``pending`` keys are force-resolved to MISS so the consumer
    # can fall back instead of waiting on a stuck producer.
    deadline: float = 0.0


class _PendingLookup(NamedTuple):
    """A raw inbound LookupMsg awaiting resolution.

    Enqueued by `on_lookup` during dispatch and drained by the next
    `serve_external_requests`. The deadline for any resulting
    RETRY key is measured from `enqueued_at`.
    """

    keys: list[OffloadKey]
    enqueued_at: float
    round_seq: int = 0


@dataclass(slots=True)
class _ServerRequestState:
    """Per-kv_request_id server-side state.

    Consolidates the outbound serve/transfer state, the symmetric-P2P
    inbound-lookup state, abort bookkeeping, and the inflight-transfer
    count for one kv_request_id. The owning id is the `_requests` dict
    key and is not duplicated here. An entry is dropped once every field
    is idle — see `ServerRole._maybe_prune`.
    """

    # Fetch rounds keyed by wire round_seq. A round is created by its
    # first supply or its fetch and removed at its terminal (finalize /
    # failure / abort).
    outbound: dict[int, _OutboundRequestState] = field(default_factory=dict)
    # Raw inbound LookupMsgs not yet processed against the ParentManager.
    pending_lookups: list[_PendingLookup] = field(default_factory=list)
    # Per-LookupMsg state parked with RETRY keys, keyed by
    # the (globally unique) lookup_id and re-polled each serve.
    lookups: dict[int, _ActiveLookup] = field(default_factory=dict)
    # Transfer ids in ``ServerRole._inflight`` for this id. Kept in sync
    # via _inflight_add / _inflight_pop so a non-empty set is an exact
    # "has any inflight transfer" predicate and the abort drain can
    # enumerate this request's transfers without scanning all of
    # ``_inflight``.
    inflight_tids: set[int] = field(default_factory=set)


class ServerRole:
    """Server-side store/serve state machine for one peer session.

    The coordinator owns the connection and the send-gating; this role
    is given a `send` callback, the `DataTransport`, and the
    `peer_id` for transport calls and log messages.
    """

    def __init__(
        self,
        peer_id: str,
        transport: DataTransport,
        send: Callable[[dict], None],
    ) -> None:
        self._peer_id = peer_id
        self._transport = transport
        self._send = send

        # All per-kv_request_id state lives here. Entries are created
        # lazily and dropped by _maybe_prune once every field is idle.
        self._requests: dict[str, _ServerRequestState] = {}
        # kv_request_ids with lookup work (unprocessed pending_lookups or
        # parked lookups) for the next serve to visit — the work-list that
        # keeps serve_external_requests from scanning every request.
        self._serve_pending: set[str] = set()
        # transfer_id → xfer. Mutate ONLY via _inflight_add / _inflight_pop
        # so the per-request inflight_tids stays in sync.
        self._inflight: dict[int, _InflightXfer] = {}
        self._store_jobs: dict[int, float] = {}  # job_id → submitted_at
        # StoreResults queued by _finalize_outbound for the next poll
        # tick to surface. Mirrors the deferred-result pattern used for
        # load timeouts.
        self._pending_store_results: list[StoreResult] = []
        # Synthetic lookup ctxs whose ``on_request_finished`` still needs to
        # fire but which were closed outside a serve window (FetchMsg / local
        # finish popped their parked lookup). Drained via
        # ``parent.on_request_finished`` in ``serve_external_requests``.
        self._finished_lookup_ctxs: list[ReqContext] = []
        # Keys a peer demanded and when, until report_demand().
        self._demands: list[tuple[list[OffloadKey], float]] = []
        self._lookup_id_counter: int = 0
        self._pending_fetches: dict[tuple[str, int], _PendingFetch] = {}
        # Parked aborts awaiting drain, keyed by (kv_request_id, round)
        # with the abort start time.
        self._pending_aborts: dict[tuple[str, int], float] = {}
        # Parked aborts already warned about for exceeding
        # _CANCEL_DRAIN_TIMEOUT_S.
        self._slow_aborts: set[tuple[str, int]] = set()
        # PollResult.peer_fault, once reported; no new WRITE after that.
        self.peer_fault: str | None = None
        # True once peer_fault came from _check_stalled_transfers.
        self.transfer_stalled = False
        self._stall_timeout_s = envs.VLLM_P2P_TRANSFER_STALL_TIMEOUT_S

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _get_or_create_request(self, kv_request_id: str) -> _ServerRequestState:
        """Get or create the state entry for a kv_request_id."""
        st = self._requests.get(kv_request_id)
        if st is None:
            st = _ServerRequestState()
            self._requests[kv_request_id] = st
        return st

    def _maybe_prune(self, kv_request_id: str) -> None:
        """Drop the entry once it holds no live state."""
        st = self._requests.get(kv_request_id)
        if (
            st is not None
            and not st.outbound
            and not st.inflight_tids
            and not st.lookups
            and not st.pending_lookups
            and not any(kv == kv_request_id for kv, _ in self._pending_aborts)
        ):
            del self._requests[kv_request_id]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_stored_blocks(
        self,
        kv_request_id: str,
        keys: Sequence[OffloadKey],
        block_ids: Sequence[int],
        job_id: JobId,
    ) -> None:
        round_seq = 0
        st = self._get_or_create_request(kv_request_id)
        rnd = st.outbound.get(round_seq)
        if rnd is None:
            rnd = st.outbound[round_seq] = _OutboundRequestState()
        if rnd.cancelled or rnd.lookup_hits is not None:
            self._pending_store_results.append(StoreResult(job_id, success=False))
            return
        self._store_jobs[job_id] = time.monotonic()
        result = rnd.add_stored_blocks(keys, block_ids, job_id)
        if result.keys:
            self._demands.append((result.keys, time.monotonic()))
        if result.local_idxs and rnd.demand_received:
            self._submit_transfer(kv_request_id, result, rnd, round_seq)

    def on_fetch(
        self,
        kv_request_id: str,
        keys: Sequence[OffloadKey],
        block_indexes: Sequence[int],
        round_seq: int = 0,
    ) -> None:
        """Handle a FetchMsg from the peer.

        A non-empty fetch binds and closes its round, leaving lookup
        state alone (the next round's LookupMsg may already be in
        flight). The terminal empty fetch closes the id: parked lookups
        are popped and every remaining round drained. A second fetch for
        a round already holding demand raises ValueError
        (protocol-error disconnect).
        """
        logger.debug(
            "P2PSession %s: fetch RECEIVED kv_request_id=%s round=%s blocks=%d",
            self._peer_id,
            kv_request_id,
            round_seq,
            len(keys),
        )
        st = self._requests.get(kv_request_id)
        existing = st.outbound.get(round_seq) if st is not None else None
        if existing is not None and existing.demand_received:
            raise ValueError(
                f"duplicate fetch for kv_request_id={kv_request_id} round={round_seq}"
            )
        if keys and len(set(keys)) != len(keys):
            raise ValueError(
                f"duplicate keys for kv_request_id={kv_request_id} round={round_seq}"
            )
        st = self._get_or_create_request(kv_request_id)
        req = st.outbound.get(round_seq)
        if req is None:
            req = st.outbound[round_seq] = _OutboundRequestState()
        req.demand_received = True
        req.remaining = len(keys)
        if keys and req.lookup_hits is not None:
            if req.finishing or not req.lookup_hits.issuperset(keys):
                self._finalize_outbound(kv_request_id, round_seq, success=False)
                return
            req.lookup_hits.clear()
            req.fetch_keys = keys
            # Lookup rounds get their first supply from _claim_fetch.
            assert not req.available
            req.add_fetch_demand(keys, block_indexes)
            self._pending_fetches[kv_request_id, round_seq] = _PendingFetch(
                deadline=time.monotonic() + _PENDING_SERVE_TIMEOUT_S
            )
            return
        result = req.add_fetch_demand(keys, block_indexes)
        if result.keys:
            self._demands.append((result.keys, time.monotonic()))
        if not keys:
            # Terminal empty fetch: close the lookup phase and drain
            # every round. Rounds with inflight WRITEs keep their pins
            # until the transport reports them terminal.
            self._finish_inbound_lookups(kv_request_id)
            for key, rnd in list(st.outbound.items()):
                self._drop_pending_fetch(kv_request_id, key)
                if rnd.inflight:
                    rnd.finishing = True
                    self._pending_store_results.extend(
                        self._fail_unwritten_round_jobs(rnd)
                    )
                else:
                    self._finalize_outbound(kv_request_id, key, send_done=False)
            return
        if result.local_idxs:
            # _submit_transfer owns the round from here: on a failed
            # submission it finalizes the round itself, so the finishing
            # check below must not finalize it a second time.
            self._submit_transfer(kv_request_id, result, req, round_seq)
        elif req.finishing and req.inflight == 0:
            # Prefiller-first mode: finish_request may have run before
            # fetch arrived. If so, finalize once we know what was
            # demanded — fully satisfied → success, else early-fail.
            self._finalize_outbound(kv_request_id, round_seq)

    def on_abort_fetch(self, kv_request_id: str, round_seq: int = 0) -> None:
        """Handle an AbortFetchMsg from the peer, cancelling one round."""
        # Abort for an unknown id may be a benign race/duplicate or a
        # real protocol violation; we don't track completed ids, so warn.
        st = self._requests.get(kv_request_id)
        if (st is None or not st.outbound) and not self._has_inflight_for(
            kv_request_id
        ):
            logger.warning(
                "P2PSession %s: abort_fetch for unknown kv_request_id=%s "
                "(no outbound or inflight state); benign race or stale",
                self._peer_id,
                kv_request_id,
            )
        # Idempotent: receiving AbortFetchMsg again before we've sent the
        # ack just triggers another drain attempt without resetting the
        # deadline.
        self._get_or_create_request(kv_request_id)
        self._pending_aborts.setdefault((kv_request_id, round_seq), time.monotonic())
        self._drain_abort(kv_request_id, round_seq)

    def on_lookup(
        self,
        kv_request_id: str,
        keys: Sequence[OffloadKey],
        round_seq: int = 0,
    ) -> None:
        """Enqueue a LookupMsg from a symmetric-P2P consumer.

        Dispatch runs during `session.poll()` where the
        `ParentManager` handle is not available, so this only
        records the raw request. It is resolved — querying the tiering
        manager and emitting the aggregated `LookupRespMsg` — by the
        next `serve_external_requests`, the sole window in which
        parent calls are valid.
        """
        logger.debug(
            "P2P LOOKUP server %s: RECV LookupMsg kv_request_id=%s round=%s keys=%d",
            self._peer_id,
            kv_request_id,
            round_seq,
            len(keys),
        )
        self._get_or_create_request(kv_request_id).pending_lookups.append(
            _PendingLookup(
                keys=list(keys),
                enqueued_at=time.monotonic(),
                round_seq=round_seq,
            )
        )
        self._serve_pending.add(kv_request_id)

    def serve_external_requests(self, parent: ParentManager) -> None:
        """Resolve inbound peer lookups against the tiering manager.

        Called once per scheduler step with a `parent` handle valid
        only for this call. Drains newly-enqueued LookupMsgs, re-polls
        any parked RETRY keys, and releases the
        bookkeeping for lookups closed since the last serve.
        """
        for kv_request_id in list(self._serve_pending):
            st = self._requests.get(kv_request_id)
            if st is None:
                self._serve_pending.discard(kv_request_id)
                continue
            if st.pending_lookups:
                pending = st.pending_lookups
                st.pending_lookups = []
                for pl in pending:
                    self._process_inbound_lookup(
                        kv_request_id, pl.keys, pl.enqueued_at, pl.round_seq, parent
                    )
            self._resolve_pending_lookups(kv_request_id, parent)
            st = self._requests.get(kv_request_id)
            if st is None or (not st.pending_lookups and not st.lookups):
                self._serve_pending.discard(kv_request_id)
                self._maybe_prune(kv_request_id)

        if self._pending_fetches:
            can_eager_poll = not self._inflight
            for (kv_request_id, round_seq), fetch in list(
                self._pending_fetches.items()
            ):
                self._claim_fetch(kv_request_id, round_seq, fetch, parent)
                if (
                    can_eager_poll
                    and self._inflight
                    and (kv_request_id, round_seq) not in self._pending_fetches
                ):
                    self._poll_transfers(self._pending_store_results)
                    can_eager_poll = not self._inflight

        if self._finished_lookup_ctxs:
            for ctx in self._finished_lookup_ctxs:
                parent.on_request_finished(ctx)
            self._finished_lookup_ctxs = []

    def report_demand(self, parent: ParentManager) -> None:
        for keys, at in self._demands:
            parent.on_demand(keys, at)
        self._demands.clear()

    def _poll_lookup_keys(
        self,
        lookup: _ActiveLookup,
        keys: Iterable[OffloadKey],
        parent: ParentManager,
    ) -> None:
        keys = list(keys)
        if not keys:
            return
        results = parent.lookup(keys, lookup.ctx)
        assert len(results) == len(keys), "lookup must answer every key"
        for key, result in zip(keys, results):
            if result is LookupResult.RETRY:
                lookup.pending.add(key)
                continue
            lookup.pending.discard(key)
            lookup.resolved[key] = result is not LookupResult.MISS

    def _drop_pending_fetch(
        self,
        kv_request_id: str,
        round_key: int,
        parent: ParentManager | None = None,
    ) -> None:
        """Stop claiming a symmetric fetch and release its synthetic context."""
        fetch = self._pending_fetches.pop((kv_request_id, round_key), None)
        if fetch is None or fetch.ctx is None:
            return
        if parent is not None:
            parent.on_request_finished(fetch.ctx)
        else:
            self._finished_lookup_ctxs.append(fetch.ctx)

    def _fail_pending_fetch(
        self,
        kv_request_id: str,
        round_seq: int,
        rnd: _OutboundRequestState,
        parent: ParentManager,
    ) -> None:
        """Fail a symmetric fetch while letting any inflight WRITEs drain."""
        self._drop_pending_fetch(kv_request_id, round_seq, parent)
        rnd.finishing = True
        if rnd.inflight == 0:
            self._finalize_outbound(kv_request_id, round_seq, success=False)
        else:
            self._pending_store_results.extend(self._fail_unwritten_round_jobs(rnd))

    def _claim_fetch(
        self,
        kv_request_id: str,
        round_seq: int,
        fetch: _PendingFetch,
        parent: ParentManager,
    ) -> None:
        st = self._requests.get(kv_request_id)
        rnd = st.outbound.get(round_seq) if st is not None else None
        if rnd is None or rnd.cancelled or rnd.finishing:
            self._drop_pending_fetch(kv_request_id, round_seq, parent)
            return
        if time.monotonic() >= fetch.deadline:
            self._fail_pending_fetch(kv_request_id, round_seq, rnd, parent)
            return
        if fetch.ctx is None:
            self._lookup_id_counter += 1
            fetch.ctx = ReqContext(
                req_id=f"p2p:{self._peer_id}:{kv_request_id}:fetch{self._lookup_id_counter}"
            )
            parent.on_new_request(fetch.ctx)
            keys = list(rnd.demanded)
        else:
            keys = [
                key for key in rnd.demanded if not parent.is_landing(key, fetch.ctx)
            ]
            if not keys:
                return
        claim = parent.claim_hits(keys, fetch.ctx)
        job = claim.job
        if claim.missing_keys or claim.rejected_keys:
            if job is not None:
                # Send only the part of this pinned job that extends the prefix.
                self._store_jobs[job.job_id] = time.monotonic()
                result = rnd.add_prefix_blocks(
                    job.keys, job.chunk_ids.tolist(), job.job_id
                )
                if result.keys:
                    self._demands.append((result.keys, time.monotonic()))
                if result.local_idxs:
                    self._submit_transfer(kv_request_id, result, rnd, round_seq)
            st = self._requests.get(kv_request_id)
            if st is not None and st.outbound.get(round_seq) is rnd:
                self._fail_pending_fetch(kv_request_id, round_seq, rnd, parent)
            return
        if job is None:
            return
        self._store_jobs[job.job_id] = time.monotonic()
        result = rnd.add_stored_blocks(job.keys, job.chunk_ids.tolist(), job.job_id)
        if not rnd.demanded:
            self._drop_pending_fetch(kv_request_id, round_seq, parent)
        if result.keys:
            self._demands.append((result.keys, time.monotonic()))
        if result.local_idxs:
            self._submit_transfer(kv_request_id, result, rnd, round_seq)

    def _process_inbound_lookup(
        self,
        kv_request_id: str,
        keys: list[OffloadKey],
        enqueued_at: float,
        round_seq: int,
        parent: ParentManager,
    ) -> None:
        """Resolve one enqueued LookupMsg against `parent`.

        The outbound `LookupRespMsg` is deferred until every key has
        settled to HIT or MISS (or the batch-level `deadline` fires,
        forcing any stragglers to MISS). One LookupRespMsg goes out per
        LookupMsg — carrying every key in wire order — after which
        `parent.on_request_finished` fires and the entry is dropped.
        """
        self._lookup_id_counter += 1
        lookup_id = self._lookup_id_counter
        ctx = ReqContext(req_id=f"p2p:{self._peer_id}:{kv_request_id}:lu{lookup_id}")
        lookup = _ActiveLookup(
            lookup_id=lookup_id,
            kv_request_id=kv_request_id,
            ctx=ctx,
            round_seq=round_seq,
            keys=list(keys),
            deadline=enqueued_at + _PENDING_SERVE_TIMEOUT_S,
        )

        # Open per-request bookkeeping for this synthetic ctx before the
        # first lookup; released by ``on_request_finished`` once every
        # key has settled.
        parent.on_new_request(ctx)

        # dict.fromkeys de-duplicates keys within the LookupMsg while
        # preserving wire order — each unique key is polled once.
        self._poll_lookup_keys(lookup, dict.fromkeys(lookup.keys), parent)

        if lookup.pending:
            self._get_or_create_request(kv_request_id).lookups[lookup_id] = lookup
        else:
            # Every key resolved on first sight — emit the aggregated
            # response now and close the synthetic request.
            self._finalize_lookup(lookup, parent)

    def _resolve_pending_lookups(
        self, kv_request_id: str, parent: ParentManager
    ) -> None:
        """Re-poll a request's deferred LookupMsg keys; finalize when ready.

        Walks every parked `_ActiveLookup` for `kv_request_id` and
        re-calls `parent.lookup` per still-pending key, moving HIT/MISS
        results into `resolved`. If `deadline` has passed, remaining
        `pending` keys are force-resolved to MISS so the consumer
        can fall back instead of waiting on a stuck producer.
        """
        st = self._requests.get(kv_request_id)
        if st is None or not st.lookups:
            return
        now = time.monotonic()
        finished_lookups: list[int] = []
        for lookup_id, lookup in st.lookups.items():
            self._poll_lookup_keys(lookup, list(lookup.pending), parent)

            if lookup.pending and now >= lookup.deadline:
                for h in lookup.pending:
                    lookup.resolved[h] = False
                lookup.pending.clear()

            if not lookup.pending:
                finished_lookups.append(lookup_id)

        for lookup_id in finished_lookups:
            lookup = st.lookups.pop(lookup_id)
            self._finalize_lookup(lookup, parent)

    def _finalize_lookup(self, lookup: _ActiveLookup, parent: ParentManager) -> None:
        """Emit the aggregated LookupRespMsg and close the synthetic request.

        Called once per lookup when `pending` is empty — either every
        key resolved to HIT or MISS, or the deadline forced remaining
        stragglers to MISS. Preserves the wire order of the inbound
        LookupMsg so the client can zip keys and hits positionally.
        """
        if lookup.keys:
            hits = [lookup.resolved[h] for h in lookup.keys]
            n_hit = sum(1 for v in hits if v)
            if n_hit:
                st = self._requests[lookup.kv_request_id]
                rnd = st.outbound.get(lookup.round_seq)
                if rnd is None:
                    rnd = st.outbound[lookup.round_seq] = _OutboundRequestState(
                        lookup_hits=set()
                    )
                if rnd.lookup_hits is not None and not rnd.demand_received:
                    rnd.lookup_hits.update(
                        k for k, hit in lookup.resolved.items() if hit
                    )
            logger.debug(
                "P2P LOOKUP server %s: SEND LookupRespMsg kv_request_id=%s "
                "keys=%d hits=%d misses=%d",
                self._peer_id,
                lookup.kv_request_id,
                len(lookup.keys),
                n_hit,
                len(hits) - n_hit,
            )
            self._send(
                {
                    TYPE_KEY: LookupRespMsg.TYPE,
                    LookupRespMsg.KV_REQUEST_ID: lookup.kv_request_id,
                    LookupRespMsg.KEYS: list(lookup.keys),
                    LookupRespMsg.HITS: hits,
                }
            )
        parent.on_request_finished(lookup.ctx)

    def _finish_inbound_lookups(self, kv_request_id: str) -> None:
        """Close the server-side lookup phase for `kv_request_id`.

        Queues each lookup context for release of per-request
        bookkeeping. Any still-unprocessed raw LookupMsg for this id is
        dropped — it never got `on_new_request`, so nothing is owed.
        The aggregated LookupRespMsg is skipped — the client already
        knows the request is over (it just sent a terminal FetchMsg, or
        is finishing locally).

        Called on the two events that mean "no more lookup traffic for
        `kv_request_id` is expected on this session": the terminal
        empty FetchMsg from the peer and a local `finish`. Whichever
        fires second is a no-op.
        """
        st = self._requests.get(kv_request_id)
        if st is None:
            return
        st.pending_lookups.clear()
        for lookup in st.lookups.values():
            self._finished_lookup_ctxs.append(lookup.ctx)
        st.lookups.clear()
        self._serve_pending.discard(kv_request_id)
        self._maybe_prune(kv_request_id)

    def finish(self, kv_request_id: str) -> None:
        """Mark an outbound request finishing.

        No more submit_store calls will arrive for this id. Any blocks
        the peer demanded but we never stored will never come; tell the
        peer to stop waiting (TransferDoneMsg success=False) instead of
        letting it hit its load timeout.

        Also drops any in-flight lookups for this kv_request_id and
        queues their ctxs for `parent.on_request_finished` so the
        TieringManager can release per-request bookkeeping. (For
        symmetric P2P this path is rarely hit since the producer has no
        local request lifecycle for the consumer's id; this cleanup is
        mostly active on the PD side.)

        If the decoder hasn't sent fetch yet (no demand received),
        defer — on_fetch will finalize once demand arrives.

        If inflight transfers exist for this id, defer — the last
        completing transfer in collect_results will fire the message.
        """
        self._finish_inbound_lookups(kv_request_id)

        st = self._requests.get(kv_request_id)
        if st is None:
            return
        for key, req in list(st.outbound.items()):
            req.finishing = True
            self._drop_pending_fetch(kv_request_id, key)
            if not req.demand_received or req.inflight:
                # No demand yet (prefiller-first): on_fetch finalizes via
                # `finishing`. Inflight: the last completion finalizes.
                continue
            self._finalize_outbound(kv_request_id, key)

    def drain_stores(
        self, kv_request_ids: Iterable[str] | None = None
    ) -> StoreDrainResult:
        """Withdraw supply, keeping empty lookup rounds for their late fetch."""
        reaped_pd_ids: set[str] = set()
        ids = list(self._requests) if kv_request_ids is None else kv_request_ids
        for kv_request_id in ids:
            st = self._requests.get(kv_request_id)
            if st is None:
                continue
            for round_key, rnd in list(st.outbound.items()):
                if rnd.lookup_hits is None:
                    reaped_pd_ids.add(kv_request_id)
                else:
                    rnd.lookup_hits.clear()
                rnd.available.clear()
                rnd.finishing = True
                self._drop_pending_fetch(kv_request_id, round_key)
                self._pending_store_results.extend(self._fail_unwritten_round_jobs(rnd))
                if not rnd.inflight and (
                    rnd.demand_received or rnd.lookup_hits is None
                ):
                    self._finalize_cancelled(kv_request_id, round_key)
        return StoreDrainResult(self._take_pending_store_results(), reaped_pd_ids)

    def collect_results(self) -> list[StoreResult]:
        """Drain timeouts, deferred results, and transport completions."""
        results: list[StoreResult] = self._timeout_pending_store_jobs()
        self._poll_transfers(results)
        results.extend(self._take_pending_store_results())
        return results

    def _poll_transfers(self, results: list[StoreResult]) -> None:
        # Scope the poll to this peer: the transport is shared across all peer
        # sessions of the engine, and poll() drains completed handles. An
        # unscoped poll here would consume sibling sessions' completions and
        # report them as "unknown transfer_id", starving those sessions.
        poll_result = self._transport.poll(self._peer_id)
        if poll_result.peer_fault is not None:
            self.peer_fault = poll_result.peer_fault

        for tid in poll_result.done:
            xfer = self._inflight_pop(tid)
            if xfer is None:
                # Bug signal: transport reported a transfer we have no
                # bookkeeping for. Likely a double-completion in the
                # transport or a stale removal in the session. The
                # attached job(s) still live in _store_jobs and will be
                # surfaced as failures by _timeout_pending_store_jobs
                # after _STORE_TIMEOUT_S, but log loudly so the
                # underlying bug is findable.
                logger.error(
                    "P2PSession %s: transport reported done for unknown "
                    "transfer_id=%d; attached job(s) will fail via "
                    "store-timeout instead of completing now",
                    self._peer_id,
                    tid,
                )
                continue
            results.extend(
                self._settle_xfer_jobs(xfer, success=not xfer.round.cancelled)
            )
            rnd = xfer.round
            st = self._requests.get(xfer.kv_request_id)
            if st is not None and st.outbound.get(xfer.round_key) is rnd:
                rnd.written.update(xfer.keys)
                rnd.remaining -= xfer.block_count
                assert rnd.remaining >= 0, (
                    f"remaining went negative for kv_request_id={xfer.kv_request_id}"
                )
                if rnd.cancelled:
                    if rnd.inflight == 0:
                        self._finalize_cancelled(xfer.kv_request_id, xfer.round_key)
                elif rnd.remaining == 0:
                    self._finalize_outbound(
                        xfer.kv_request_id, xfer.round_key, success=True
                    )
                elif rnd.finishing and rnd.inflight == 0:
                    self._finalize_outbound(
                        xfer.kv_request_id, xfer.round_key, success=False
                    )
            self._maybe_prune(xfer.kv_request_id)

        for tid in poll_result.failed:
            xfer = self._inflight_pop(tid)
            if xfer is None:
                # See the matching error log in the done branch above.
                logger.error(
                    "P2PSession %s: transport reported failed for unknown "
                    "transfer_id=%d; attached job(s) will fail via "
                    "store-timeout instead of completing now",
                    self._peer_id,
                    tid,
                )
                continue
            rnd = xfer.round
            st = self._requests.get(xfer.kv_request_id)
            in_round = st is not None and st.outbound.get(xfer.round_key) is rnd
            if in_round and not rnd.cancelled:
                # One failed transfer fails the round, but its other
                # transfers may still be writing. Cancel them like a
                # timed-out round: their pins and the TransferDoneMsg wait
                # until they are terminal.
                rnd.cancelled = True
                self._drop_pending_fetch(xfer.kv_request_id, xfer.round_key)
                results.extend(self._fail_unwritten_round_jobs(rnd))
            results.extend(self._settle_xfer_jobs(xfer, success=False))
            if in_round and rnd.inflight == 0:
                self._finalize_cancelled(xfer.kv_request_id, xfer.round_key)
            self._maybe_prune(xfer.kv_request_id)

        # After the drain, so a transfer this poll resolved is not "stalled".
        if self.peer_fault is None:
            self._check_stalled_transfers()

    def _take_pending_store_results(self) -> list[StoreResult]:
        """Return and clear all queued deferred store results."""
        results, self._pending_store_results = self._pending_store_results, []
        return results

    def collect_idle_timeouts(self) -> list[StoreResult]:
        """Run the store-job timeout sweep and drain deferred store results.

        Used by the coordinator's no-conn poll path: a pending session
        cannot have inflight transfers (no peer registered yet), so we
        skip the transport poll while still surfacing any queued results.
        """
        results = self._timeout_pending_store_jobs()
        results.extend(self._take_pending_store_results())
        return results

    def drain_pending_aborts(self) -> list[StoreResult]:
        """Re-attempt every parked abort once per poll tick and drain any
        pending store results.
        """
        for kv_request_id, round_seq in list(self._pending_aborts):
            self._drain_abort(kv_request_id, round_seq)
        return self._take_pending_store_results()

    def close(
        self,
    ) -> tuple[list[StoreResult], list[ReqContext], dict[int, frozenset[int]]]:
        """Tear down. Cancels inflight, retaining what may still write.

        Returns `(store_results, failed_serves, retained)`.
        `store_results` preserves each uncollected `_pending_store_results`
        entry's `success` outcome (e.g. a no-op/duplicate job finalized by
        `finish()` outside `_poll_once`) and marks unheld active `_store_jobs`
        failed. `failed_serves` are synthetic lookup ctxs still owing a
        `parent.on_request_finished`. The session is going away with no
        parent handle in hand, so the manager flushes these in its next
        `serve_external_requests`. `retained` maps each transfer NIXL
        does not report terminal to the store jobs it still reads: like the
        abort drain, close never releases such a transfer, so those jobs
        stay pinned and are left out of `store_results` until the
        transport reports the transfer stopped.
        """
        retained: dict[int, frozenset[int]] = {}
        if self._inflight:
            still = self._transport.cancel(list(self._inflight.keys()), mode="wait")
            retained = {tid: frozenset(self._inflight[tid].job_ids) for tid in still}
        held = set().union(*retained.values())
        # Results never collected still owe their job an outcome, preserving
        # each entry's original `success` flag so teardown does not report
        # phantom failures to back-pressure or metrics. Every site that queues
        # into `_pending_store_results` pops the job from `_store_jobs` first;
        # deduplicate defensively rather than asserting on the teardown path.
        store_results: list[StoreResult] = []
        seen_job_ids: set[int] = set()
        for result in self._pending_store_results:
            # Defensive only: retained transfers can only hold active jobs.
            if result.job_id in held:
                continue
            if result.job_id in seen_job_ids:
                logger.warning(
                    "ServerRole.close(): duplicate pending store result for job_id=%d",
                    result.job_id,
                )
                continue
            seen_job_ids.add(result.job_id)
            store_results.append(result)
        for jid in self._store_jobs:
            if jid in held:
                continue
            if jid in seen_job_ids:
                logger.warning(
                    "ServerRole.close(): job_id=%d present in both "
                    "_pending_store_results and _store_jobs",
                    jid,
                )
                continue
            seen_job_ids.add(jid)
            store_results.append(StoreResult(job_id=jid, success=False))
        self._store_jobs.clear()
        self._inflight.clear()
        self._pending_store_results.clear()
        # Surface every synthetic ctx still owing on_request_finished so
        # the manager can release the TieringManager's per-request
        # bookkeeping: parked lookups plus any already queued from a
        # FetchMsg / finish that closed them before this teardown.
        failed_serves = [
            lu.ctx for st in self._requests.values() for lu in st.lookups.values()
        ]
        failed_serves.extend(
            f.ctx for f in self._pending_fetches.values() if f.ctx is not None
        )
        self._pending_fetches.clear()
        failed_serves.extend(self._finished_lookup_ctxs)
        self._requests.clear()
        self._serve_pending.clear()
        self._pending_aborts.clear()
        self._slow_aborts.clear()
        self._finished_lookup_ctxs.clear()
        return store_results, failed_serves, retained

    @property
    def has_pending_fetches(self) -> bool:
        return bool(self._pending_fetches)

    @property
    def has_pending_results(self) -> bool:
        return bool(self._pending_store_results)

    @property
    def has_inflight_transfers(self) -> bool:
        """True if any outbound store transfer is still in flight."""
        return bool(self._inflight)

    # ------------------------------------------------------------------
    # Internal — inflight bookkeeping
    # ------------------------------------------------------------------

    def _has_inflight_for(self, kv_request_id: str) -> bool:
        st = self._requests.get(kv_request_id)
        return st is not None and bool(st.inflight_tids)

    def _inflight_add(self, tid: int, xfer: _InflightXfer) -> None:
        """Insert an inflight transfer and record it on the request."""
        self._inflight[tid] = xfer
        self._get_or_create_request(xfer.kv_request_id).inflight_tids.add(tid)

    def _inflight_pop(self, tid: int) -> _InflightXfer | None:
        """Pop an inflight transfer and drop it from the request's set.

        Callers are responsible for the `_maybe_prune` that may follow once
        the request's other state has also cleared.
        """
        xfer = self._inflight.pop(tid, None)
        if xfer is None:
            return None
        xfer.round.inflight -= 1
        assert xfer.round.inflight >= 0
        st = self._requests.get(xfer.kv_request_id)
        if st is not None:
            st.inflight_tids.discard(tid)
        return xfer

    def _settle_xfer_jobs(
        self, xfer: _InflightXfer, success: bool
    ) -> list[StoreResult]:
        """Emit StoreResults for a completed transfer's store jobs.

        Pops each attached job from `_store_jobs` and clears it from
        its round's pending set. A job already popped (via timeout,
        cancel, etc.) is skipped so we never double-emit a contradictory
        result.
        """
        results: list[StoreResult] = []
        still_pinned = self._read_job_ids() if xfer.round.cancelled else set()
        for job_id in xfer.job_ids:
            if job_id in still_pinned:
                continue
            if self._store_jobs.pop(job_id, None) is None:
                continue
            results.append(StoreResult(job_id=job_id, success=success))
            xfer.round.pending_job_ids.discard(job_id)
        return results

    # ------------------------------------------------------------------
    # Internal — finalize / abort drain
    # ------------------------------------------------------------------

    def _fail_round_jobs(self, rnd: _OutboundRequestState) -> list[StoreResult]:
        """Fail a terminated round's still-pending store jobs (idempotent)."""
        results: list[StoreResult] = []
        for job_id in rnd.pending_job_ids:
            if self._store_jobs.pop(job_id, None) is None:
                continue
            results.append(StoreResult(job_id=job_id, success=False))
        rnd.pending_job_ids.clear()
        return results

    def _finalize_cancelled(self, kv_request_id: str, round_key: int) -> None:
        """Finalize a cancelled round once its last transfer is terminal.

        An aborted round gets no TransferDoneMsg: its parked abort answers
        the peer with AbortAckMsg on the next drain.
        """
        self._finalize_outbound(
            kv_request_id,
            round_key,
            success=False,
            send_done=(kv_request_id, round_key) not in self._pending_aborts,
        )

    def _read_job_ids(self, rnd: _OutboundRequestState | None = None) -> set[int]:
        """Jobs whose blocks an inflight transfer (of `rnd`, if given)
        still reads; their pins must be held."""
        return {
            jid
            for xfer in self._inflight.values()
            if rnd is None or xfer.round is rnd
            for jid in xfer.job_ids
        }

    def _fail_unwritten_round_jobs(
        self, rnd: _OutboundRequestState
    ) -> list[StoreResult]:
        """Fail a cancelled round's jobs that no inflight transfer carries.

        Jobs that an inflight transfer carries keep their pins; they settle
        when that transfer turns terminal (`_settle_xfer_jobs`).
        """
        written = self._read_job_ids(rnd)
        results: list[StoreResult] = []
        for job_id in list(rnd.pending_job_ids):
            if job_id in written:
                continue
            rnd.pending_job_ids.discard(job_id)
            if self._store_jobs.pop(job_id, None) is None:
                continue
            results.append(StoreResult(job_id=job_id, success=False))
        return results

    def _finalize_outbound(
        self,
        kv_request_id: str,
        round_key: int,
        success: bool | None = None,
        send_done: bool = True,
    ) -> None:
        """Pop one round and emit its terminal results.

        If `success` is None, derive it from `req.remaining == 0`.
        `send_done=False` skips the TransferDoneMsg (terminal empty
        fetch). Other rounds of the id are untouched.
        """
        st = self._requests[kv_request_id]
        req = st.outbound[round_key]
        if req.cancelled and req.inflight:
            return
        # Finalizing early could let either peer reuse a slot while
        # an inflight WRITE still accesses it.
        assert req.inflight == 0, (
            f"finalizing round with {req.inflight} inflight transfer(s)"
        )
        self._drop_pending_fetch(kv_request_id, round_key)
        del st.outbound[round_key]
        if req.cancelled:
            success = False
        if success is None:
            success = req.demand_received and req.remaining == 0
        settled = self._fail_round_jobs(req) if not success else None
        if settled is not None:
            self._pending_store_results.extend(settled)
        else:
            for job_id in req.pending_job_ids:
                if self._store_jobs.pop(job_id, None) is None:
                    continue
                self._pending_store_results.append(
                    StoreResult(job_id=job_id, success=True)
                )
            req.pending_job_ids.clear()
        logger.debug(
            "P2PSession %s: finalize kv_request_id=%s round=%s success=%s "
            "remaining=%d leftover_available=%d send_done=%s",
            self._peer_id,
            kv_request_id,
            round_key,
            success,
            req.remaining,
            len(req.available),
            send_done,
        )
        if send_done and req.demand_received:
            msg = {
                TYPE_KEY: TransferDoneMsg.TYPE,
                TransferDoneMsg.KV_REQUEST_ID: kv_request_id,
                TransferDoneMsg.SUCCESS: success,
                TransferDoneMsg.ROUND_SEQ: round_key,
            }
            if not (success or req.cancelled) and (
                prefix_len := req.written_prefix_len()
            ):
                msg[TransferDoneMsg.SUCCESSFUL_PREFIX_LEN] = prefix_len
            self._send(msg)
        self._maybe_prune(kv_request_id)

    def _drain_abort(self, kv_request_id: str, round_seq: int) -> None:
        """One drain attempt for a pending abort.

        Cancels the aborted round, then asks the transport to cancel its
        inflight transfers in `mode="wait"`. Sends `AbortAckMsg` only
        once none of them can still write to the peer: the ack lets the
        peer reuse the destination blocks. A transfer that NIXL does not
        report terminal is never force-released, however long the drain
        takes: neither releasing its handle nor removing the remote agent
        stops a WRITE that is already in flight. Past
        `_CANCEL_DRAIN_TIMEOUT_S` the drain only logs a warning.
        """
        st = self._requests[kv_request_id]
        rnd = st.outbound.get(round_seq)
        if rnd is not None and not rnd.cancelled:
            # Fail the round's jobs now instead of leaking them to the
            # store timeout, but keep the pins of those still being written.
            rnd.cancelled = True
            self._drop_pending_fetch(kv_request_id, round_seq)
            self._pending_store_results.extend(self._fail_unwritten_round_jobs(rnd))
        ids = [
            tid
            for tid, x in self._inflight.items()
            if x.kv_request_id == kv_request_id and x.round_key == round_seq
        ]
        if not ids:
            if rnd is not None and st.outbound.get(round_seq) is rnd:
                self._finalize_outbound(
                    kv_request_id, round_seq, success=False, send_done=False
                )
            self._finalize_abort(kv_request_id, round_seq)
            return

        now = time.monotonic()
        key = (kv_request_id, round_seq)
        if (
            now - self._pending_aborts[key] >= _CANCEL_DRAIN_TIMEOUT_S
            and key not in self._slow_aborts
        ):
            self._slow_aborts.add(key)
            logger.warning(
                "P2PSession %s: abort of kv_request_id=%s round=%s still "
                "waiting after %.0fs for %d transfers to stop; holding their "
                "pins and the AbortAck until NIXL reports them terminal",
                self._peer_id,
                kv_request_id,
                round_seq,
                _CANCEL_DRAIN_TIMEOUT_S,
                len(ids),
            )

        # All of the aborted round's transfers share one round state.
        if not self._cancel_due(self._inflight[ids[0]].round, now):
            return
        still = self._transport.cancel(ids, mode="wait")
        # Tids the transport successfully released are gone from its
        # _inflight; mirror that in session bookkeeping so they don't
        # block the drain forever waiting for a poll() event that will
        # never come.
        still_set = set(still)
        stopped: list[_InflightXfer] = []
        for tid in ids:
            if tid not in still_set:
                xfer = self._inflight_pop(tid)
                if xfer is not None:
                    stopped.append(xfer)
        for xfer in stopped:
            xfer.round.cancelled = True
            self._pending_store_results.extend(
                self._settle_xfer_jobs(xfer, success=False)
            )
        if not still:
            if rnd is not None and st.outbound.get(round_seq) is rnd:
                self._finalize_outbound(
                    kv_request_id, round_seq, success=False, send_done=False
                )
            self._finalize_abort(kv_request_id, round_seq)

    @staticmethod
    def _cancel_due(rnd: _OutboundRequestState, now: float) -> bool:
        """Rate-limit wait-mode cancels of `rnd`'s transfers.

        Shared by the store-timeout sweep and the abort drain, so a round
        gets at most one attempt per `_CANCEL_RETRY_INTERVAL_S`.
        """
        if (
            rnd.last_cancel_at is not None
            and now - rnd.last_cancel_at < _CANCEL_RETRY_INTERVAL_S
        ):
            return False
        rnd.last_cancel_at = now
        return True

    def _finalize_abort(self, kv_request_id: str, round_seq: int) -> None:
        self._pending_aborts.pop((kv_request_id, round_seq), None)
        self._slow_aborts.discard((kv_request_id, round_seq))
        self._send(
            {
                TYPE_KEY: AbortAckMsg.TYPE,
                AbortAckMsg.KV_REQUEST_ID: kv_request_id,
                AbortAckMsg.ROUND_SEQ: round_seq,
            }
        )
        self._maybe_prune(kv_request_id)

    # ------------------------------------------------------------------
    # Internal — transfers and store-job timeouts
    # ------------------------------------------------------------------

    def _submit_transfer(
        self,
        kv_request_id: str,
        result: _MatchResult,
        rnd: _OutboundRequestState,
        round_key: int,
    ) -> None:
        logger.debug(
            "P2PSession %s: NIXL write_blocks CALL kv_request_id=%s "
            "local_idxs=%d remote_idxs=%d",
            self._peer_id,
            kv_request_id,
            len(result.local_idxs),
            len(result.remote_idxs),
        )
        transfer_id = (
            self._transport.write_blocks(
                self._peer_id, result.local_idxs, result.remote_idxs
            )
            if self.peer_fault is None
            else None
        )
        if transfer_id is not None:
            logger.debug(
                "P2PSession %s: NIXL write_blocks SUBMITTED kv_request_id=%s "
                "transfer_id=%d blocks=%d",
                self._peer_id,
                kv_request_id,
                transfer_id,
                len(result.local_idxs),
            )
            rnd.inflight += 1
            self._inflight_add(
                transfer_id,
                _InflightXfer(
                    kv_request_id=kv_request_id,
                    block_count=len(result.local_idxs),
                    job_ids=result.job_ids,
                    round=rnd,
                    round_key=round_key,
                    keys=result.keys,
                ),
            )
        else:
            logger.warning(
                "P2PSession %s: write_blocks failed for %s (%d blocks)",
                self._peer_id,
                kv_request_id,
                len(result.local_idxs),
            )
            # The matched blocks were popped from rnd.demanded /
            # rnd.available, but no inflight will satisfy them, so
            # remaining will never reach 0 on its own. Mark the round
            # as finishing so the existing terminal paths clean up: if
            # other transfers of this round are in flight, the last one
            # to drain will fire _finalize_outbound(success=False) via
            # the elif branch in collect_results. If nothing else is in
            # flight, finalize now so the peer and the local store jobs
            # don't wait for finish_request or for _STORE_TIMEOUT_S /
            # the consumer's load timeout.
            rnd.finishing = True
            self._drop_pending_fetch(kv_request_id, round_key)
            st = self._requests.get(kv_request_id)
            if st is not None and st.outbound.get(round_key) is rnd:
                if rnd.inflight == 0:
                    self._finalize_outbound(kv_request_id, round_key, success=False)
                else:
                    self._pending_store_results.extend(
                        self._fail_unwritten_round_jobs(rnd)
                    )

    def _check_stalled_transfers(self) -> None:
        """Fault the peer once a transfer outlives the stall timeout.

        An RDMA WRITE posted to a live NIC completes or errors within
        milliseconds; one NIXL still reports PROC/PEND long after points at
        a wedged lane or endpoint, which nothing else would ever surface.
        The fault stops new WRITEs to this peer and ends the session, but
        releases nothing: the transfer and its pins are retained across
        teardown until the transport reports it stopped.
        """
        if not self._inflight or self._stall_timeout_s <= 0:
            return
        now = time.monotonic()
        oldest = min(x.submitted_at for x in self._inflight.values())
        age = now - oldest
        if age < self._stall_timeout_s:
            return
        self.peer_fault = f"transfer stalled for {age:.0f}s"
        self.transfer_stalled = True

    def _timeout_pending_store_jobs(self) -> list[StoreResult]:
        if not self._store_jobs:
            return []
        now = time.monotonic()
        deadline = now - _STORE_TIMEOUT_S
        timed_out: list[int] | None = None
        for jid, submitted_at in self._store_jobs.items():
            if submitted_at <= deadline:
                if timed_out is None:
                    timed_out = []
                timed_out.append(jid)
        if timed_out is None:
            if not any(xfer.round.cancelled for xfer in self._inflight.values()):
                return []
            timed_out = []
        results: list[StoreResult] = []
        expired = set(timed_out)
        rounds = {
            (xfer.kv_request_id, xfer.round_key): xfer.round
            for xfer in self._inflight.values()
            if xfer.round.cancelled or expired.intersection(xfer.job_ids)
        }
        for (kv_request_id, round_key), rnd in rounds.items():
            rnd.cancelled = True
            self._drop_pending_fetch(kv_request_id, round_key)
            if not self._cancel_due(rnd, now):
                continue
            tids = [tid for tid, xfer in self._inflight.items() if xfer.round is rnd]
            still = set(self._transport.cancel(tids, mode="wait"))
            for tid in tids:
                if tid in still:
                    continue
                xfer = self._inflight_pop(tid)
                assert xfer is not None
                results.extend(self._settle_xfer_jobs(xfer, success=False))
            st = self._requests.get(kv_request_id)
            if (
                rnd.inflight == 0
                and st is not None
                and st.outbound.get(round_key) is rnd
            ):
                self._finalize_cancelled(kv_request_id, round_key)

        # Cancellation may still be draining. Keep every affected pin until
        # the transport confirms that no transfer reads its primary slot.
        inflight_job_ids = self._read_job_ids()
        for jid in timed_out:
            if jid in inflight_job_ids:
                continue
            if self._store_jobs.pop(jid, None) is None:
                continue
            results.append(StoreResult(job_id=jid, success=False))
            logger.warning("P2PSession %s: store job %d timed out", self._peer_id, jid)
        # A failed store job's primary slots are unpinned by the engine, so its
        # blocks must no longer be offered to a fetch.
        expired = set(timed_out)
        for st in self._requests.values():
            for rnd in st.outbound.values():
                if rnd.pending_job_ids & expired:
                    rnd.pending_job_ids -= expired
                    rnd.available = {
                        key: entry
                        for key, entry in rnd.available.items()
                        if entry[0] not in expired
                    }
        return results
