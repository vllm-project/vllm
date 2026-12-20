# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P2PSession — bidirectional session combining client + server roles.

A single P2PSession per remote peer handles BOTH directions of the P2P
protocol on one ControlConnection: it can request blocks from the peer
("client" role, in `.client`) AND serve blocks to the peer
("server" role, in `.server`). This module is the thin coordinator
that owns the connection, the handshake, send-gating, and the message
dispatch — each parsed message is forwarded to the corresponding role.

Wire protocol is unchanged. Both sides advertise their NIXL metadata
via ConnectMsg when their session is connected; the peer's ConnectMsg
starts transport.add_remote_peer_async off the scheduler thread, and
ConnectAckMsg is sent only once that registration lands. ConnectAckMsg
confirms the peer received our ConnectMsg, after which queued outgoing
messages are flushed — so a peer that may send is a peer we have already
registered.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.tiering.p2p.control.base import ControlConnection
from vllm.v1.kv_offload.tiering.p2p.session.client import ClientRole, LoadResult
from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
    TYPE_KEY,
    AbortAckMsg,
    AbortFetchMsg,
    ConnectAckMsg,
    ConnectMsg,
    DisconnectMsg,
    FetchMsg,
    ListKeysMsg,
    ListKeysRespMsg,
    LookupMsg,
    LookupRespMsg,
    TransferDoneMsg,
)
from vllm.v1.kv_offload.tiering.p2p.session.server import (
    ServerRole,
    StoreDrainResult,
    StoreResult,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import JobId, ParentManager
    from vllm.v1.kv_offload.tiering.p2p.data import DataTransport

logger = init_logger(__name__)

# Cap on consecutive non-protocol dispatch exceptions before we tear
# down the session. Protocol violations (ValueError) disconnect on the
# first occurrence; this threshold protects against repeated internal
# bugs that may indicate a peer-induced bad state. Reset on any
# successful dispatch.
_MAX_CONSECUTIVE_DISPATCH_ERRORS = 5

# Cap on how long a data-plane fault waits for inflight WRITEs to drain
# before disconnecting: the peer frees their destination blocks on
# DisconnectMsg, but a stuck transfer must not hold the session open.
_PEER_FAULT_DRAIN_S = 10.0

# Bounds a ListKeysRespMsg, the listings (whole-tier snapshots) a peer holds,
# and its queued listing requests.
_MAX_LIST_PAGE = 16384
_MAX_OPEN_LISTINGS = 4
_MAX_PENDING_LISTINGS = 64
# Least time between two snapshots for one peer.
_MIN_SNAPSHOT_GAP_S = 1.0

_listing_pool: ThreadPoolExecutor | None = None


def _listing_executor() -> ThreadPoolExecutor:
    """One thread orders key snapshots for every session in the process."""
    global _listing_pool
    if _listing_pool is None:
        _listing_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="p2p-key-listing"
        )
    return _listing_pool


class KeyPage(NamedTuple):
    """One page of a peer's key listing; see ListKeysRespMsg."""

    keys: list[OffloadKey]
    next_cursor: int
    error: str | None


class SessionPollResult(NamedTuple):
    """Result of one P2PSession.poll() tick.

    `loads`/`stores` are the same per-role results the manager has always
    consumed. `new_fetch_ids` reports kv_request_ids whose FetchMsg
    arrived this tick — the manager uses them to bind kv_request_id →
    session and replay any submit_store batches parked while no peer had
    asked yet. Reporting (rather than calling back into the manager
    mid-dispatch) keeps the dependency strictly top-down.
    """

    loads: list[LoadResult]
    stores: list[StoreResult]
    new_fetch_ids: list[str]
    terminal_fetch_ids: frozenset[str] = frozenset()


class SessionCloseResult(NamedTuple):
    """Result of tearing down a P2PSession.

    `failed_jobs`/`failed_stores` are the in-flight jobs (client loads /
    server stores) the manager must mark failed. `failed_req_ids` is every
    client-side kv_request_id whose lookup() must fail (in-flight loads plus
    unresolved probes); `failed_serves` is the server-side lookup state the
    dead peer can no longer resolve. `retained` maps each server transfer
    that may still be writing to the store jobs it reads: they are not in
    `failed_stores`, and stay pinned until the transport reports it stopped.
    """

    failed_jobs: list[int]  # client load job_ids
    failed_req_ids: list[str]  # client kv_request_ids (loads + probes)
    failed_stores: list[int]  # server store job_ids
    failed_serves: list[ReqContext]  # server-side lookup ctxs needing release
    # transfer_id → store job_ids it still reads
    retained: dict[int, frozenset[int]]


class P2PSession:
    """Bidirectional session — coordinator over ClientRole + ServerRole.

    Lifecycle:
      - Constructor with conn=None  ⇒ pending. Accepts add_stored_blocks
        but cannot send (used by the prefiller to buffer blocks before
        the decoder connects).
      - Constructor with conn != None ⇒ connected. Sends our own ConnectMsg
        immediately; the peer's ConnectMsg arrives in poll() and is
        dispatched to _on_connect, which starts
        transport.add_remote_peer_async. A later poll() sees the
        registration land and replies with ConnectAckMsg; a failed
        registration marks the connection dead instead. Outgoing sends are
        queued until ConnectAckMsg confirms our metadata reached the peer.
      - attach_connection(conn) on a pending session ⇒ same as above,
        starting from pending.
    """

    def __init__(
        self,
        peer_id: str,
        local_id: str,
        transport: DataTransport,
        local_block_len: int,
        local_hash_seed: str,
        conn: ControlConnection | None = None,
    ) -> None:
        self.peer_id = peer_id
        self._local_id = local_id
        self._transport = transport
        self._local_block_len = local_block_len
        self._local_hash_seed = local_hash_seed
        self._conn: ControlConnection | None = None

        self._send_ready = False  # True after the peer acked our ConnectMsg
        # Msgs waiting to be sent on connection establishment
        self._queued: list[dict] = []

        # Consecutive non-protocol dispatch errors. Reset on success.
        self._dispatch_error_count: int = 0

        # First cause recorded by _mark_dead; see death_reason.
        self._death_reason: str | None = None
        self._accept_buffered_terminals = True
        self._peer_fault_at: float | None = None
        self._abort_ack_fault: str | None = None
        self._registration_fault: str | None = None

        now = time.monotonic()
        self._connected_at: float | None = None
        self._last_activity_at: float = now

        # kv_request_ids whose FetchMsg arrived during the current poll
        # tick. Drained and returned in the next poll() result so the
        # manager can bind kv_request_id → session and replay any
        # submit_store batches parked before the binding existed.
        self._new_fetch_ids: list[str] = []
        self._terminal_fetch_ids: set[str] = set()

        # In-flight peer registration started by _on_connect. Registration
        # is O(num_blocks) and runs off this thread, so ConnectAckMsg is
        # held back until the future resolves — the ack is what tells the
        # peer it may start sending, and nothing may be served before the
        # peer's blocks are registered here.
        self._pending_registration: Future[None] | None = None

        # Key listing for bulk import. Client: pages received for listings we
        # asked for. Server: requests waiting for a parent handle, and the
        # snapshot each listing pages through.
        self._key_pages: dict[str, KeyPage] = {}
        self._requested_listings: set[str] = set()
        self._pending_listings: list[tuple[str, int, int]] = []
        self._listing_snapshots: dict[str, Future[list[OffloadKey]]] = {}
        self._last_snapshot_at = float("-inf")

        self._client = ClientRole(peer_id=peer_id, send=self._send)
        self._server = ServerRole(
            peer_id=peer_id,
            transport=transport,
            send=self._send,
        )

        if conn is not None:
            self.attach_connection(conn)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def alive(self) -> bool:
        # Pending sessions (awaiting connection) are alive — only a
        # closed real connection counts as dead.
        return self._conn is None or self._conn.alive

    @property
    def connected(self) -> bool:
        return self._conn is not None

    @property
    def ready(self) -> bool:
        """True after the peer acked our ConnectMsg (we may send freely)."""
        return self._send_ready

    @property
    def has_pending_work(self) -> bool:
        """True while inbound loads or outbound transfers are outstanding."""
        return (
            self._pending_registration is not None
            or self._client.has_active_loads
            or self._client.has_pending_results
            or self._server.has_pending_fetches
            or self._server.has_pending_results
            or self._server.has_inflight_transfers
        )

    @property
    def death_reason(self) -> str:
        """Why the connection died, for the manager's peer-down log.

        A connection the control transport marked dead itself (heartbeat
        timeout, socket closed) has no recorded cause.
        """
        return self._death_reason or "control connection lost"

    @property
    def data_plane_fault(self) -> str | None:
        """The data-plane fault that ended this session, if any.

        The transport's peer fault (see server role), an AbortAck that never
        arrived, which leaves this side unable to tell whether the peer's
        WRITE stopped, or a failed registration of the peer's NIXL agent.
        """
        if self._server.peer_fault is not None:
            return self._server.peer_fault
        return self._abort_ack_fault or self._registration_fault

    @property
    def last_activity_at(self) -> float:
        """Monotonic timestamp of the last meaningful session activity."""
        return self._last_activity_at

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def attach_connection(self, conn: ControlConnection) -> None:
        """Attach a connection to a pending session and announce ourselves.

        Symmetric: every side advertises its NIXL metadata on connect, so
        whichever peer receives a session first can register the other.
        """
        if self._conn is not None:
            raise ValueError(f"P2PSession {self.peer_id}: already connected")
        self._conn = conn
        now = time.monotonic()
        self._connected_at = now
        self._last_activity_at = now
        self._send_connect()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def request_blocks(
        self,
        job_id: JobId,
        kv_request_id: str,
        keys: Sequence[OffloadKey],
        block_ids: Sequence[int],
    ) -> None:
        """Send fetch to the peer."""
        self._client.request_blocks(
            job_id, kv_request_id, keys, block_ids, send_ready=self._send_ready
        )

    def add_stored_blocks(
        self,
        kv_request_id: str,
        keys: Sequence[OffloadKey],
        block_ids: Sequence[int],
        job_id: JobId,
    ) -> None:
        """New blocks stored locally — match against pending fetch demand."""
        self._server.add_stored_blocks(kv_request_id, keys, block_ids, job_id)

    def drain_stores(
        self, kv_request_ids: Iterable[str] | None = None
    ) -> StoreDrainResult:
        """Withdraw queued stores, optionally for fetches arriving during drain."""
        return self._server.drain_stores(kv_request_ids)

    def finish_request(self, kv_request_id: str, *, notify_peer: bool = False) -> None:
        """Called when the request is finishing locally.

        Finishes the client role (aborts any inbound load and drops any
        pending symmetric-P2P lookup state) and finalizes any outbound
        serving (server role) for this id. Roles that aren't active for
        this id are silent no-ops. A PD consumer that needed no fetch can
        still notify the prefiller to release its already parked stores.
        """
        self._client.finish(kv_request_id, notify_peer=notify_peer)
        self._server.finish(kv_request_id)

    def abort_loads(self) -> None:
        """Abort every inbound load, failing each now; see `ClientRole`."""
        self._client.abort_loads()

    def register_lookup(self, kv_request_id: str, key: bytes) -> bool | None:
        """Register or resolve one (kv_request_id, key) probe.

        Called from the manager's lookup() for symmetric-P2P consumers
        (`remote_kv_source` sub-dict in kv_transfer_params). See
        `ClientRole.register_lookup` for the state-machine contract.
        """
        return self._client.register_lookup(kv_request_id, key)

    def flush_pending_lookups(self) -> None:
        """Flush any aggregated symmetric-P2P lookups for this peer.

        Called once per scheduler step from the manager's
        `on_schedule_end()`. Probes wait for ConnectAckMsg before sending.
        """
        self._client.flush_pending_lookups(send_ready=self._send_ready)

    def take_resolved_lookups(self) -> list[str]:
        """Drain kv_request_ids whose outbound probes just resolved."""
        return self._client.take_resolved_lookups()

    def serve_external_requests(self, parent: ParentManager) -> None:
        """Resolve inbound peer lookups against the tiering manager.

        Delegates to the server role; the `parent` handle is valid
        only for the duration of this call. Key listings need it too.
        """
        self._serve_listings(parent)
        self._server.serve_external_requests(parent)

    def report_demand(self, parent: ParentManager) -> None:
        self._server.report_demand(parent)

    def has_unresolved_probes(self, kv_request_id: str) -> bool:
        """True while a probe of kv_request_id is unsent or unanswered."""
        return self._client.has_unresolved_probes(kv_request_id)

    def request_key_page(self, list_id: str, cursor: int, limit: int) -> None:
        """Ask the peer for one page of its keys; see take_key_page."""
        self._key_pages.pop(list_id, None)
        self._requested_listings.add(list_id)
        self._send(
            {
                TYPE_KEY: ListKeysMsg.TYPE,
                ListKeysMsg.LIST_ID: list_id,
                ListKeysMsg.CURSOR: cursor,
                ListKeysMsg.LIMIT: limit,
            }
        )

    def take_key_page(self, list_id: str, abandon: bool = False) -> KeyPage | None:
        """Pop the page answering request_key_page, or None if not here yet;
        abandon also stops waiting for it."""
        page = self._key_pages.pop(list_id, None)
        if page is not None or abandon:
            self._requested_listings.discard(list_id)
        return page

    def _serve_listings(self, parent: ParentManager) -> None:
        pending, self._pending_listings = self._pending_listings, []
        for list_id, cursor, limit in pending:
            if cursor == 0 and list_id not in self._listing_snapshots:
                now = time.monotonic()
                if (
                    any(not f.done() for f in self._listing_snapshots.values())
                    or now - self._last_snapshot_at < _MIN_SNAPSHOT_GAP_S
                ):
                    # One snapshot at a time per peer, spaced out: each copies
                    # the whole key set under the manager lock.
                    self._pending_listings.append((list_id, cursor, limit))
                    continue
                self._last_snapshot_at = now
                while len(self._listing_snapshots) >= _MAX_OPEN_LISTINGS:
                    self._listing_snapshots.pop(next(iter(self._listing_snapshots)))
                try:
                    # Only the capture runs under the manager lock; the
                    # ordering runs on another thread, so serving is not stalled.
                    order = parent.key_snapshot()
                except Exception:
                    logger.exception(
                        "P2PSession %s: cannot list keys for %s", self.peer_id, list_id
                    )
                    self._send_key_page(list_id, [], -1, "peer cannot list its keys")
                    continue
                self._listing_snapshots[list_id] = _listing_executor().submit(order)
            snapshot = self._listing_snapshots.get(list_id)
            if snapshot is None:
                # A new session, or a snapshot dropped for a newer listing.
                self._send_key_page(list_id, [], -1, "listing not found on peer")
                continue
            if not snapshot.done():
                self._pending_listings.append((list_id, cursor, limit))
                continue
            try:
                keys = snapshot.result()
            except Exception:
                logger.exception(
                    "P2PSession %s: ordering keys for %s failed", self.peer_id, list_id
                )
                self._listing_snapshots.pop(list_id, None)
                self._send_key_page(list_id, [], -1, "peer failed to list its keys")
                continue
            page = keys[cursor : cursor + min(limit, _MAX_LIST_PAGE)]
            next_cursor = cursor + len(page)
            if not page or next_cursor >= len(keys):
                next_cursor = -1
                self._listing_snapshots.pop(list_id, None)
            self._send_key_page(list_id, page, next_cursor, None)

    def _send_key_page(
        self,
        list_id: str,
        keys: list[OffloadKey],
        next_cursor: int,
        error: str | None,
    ) -> None:
        msg = {
            TYPE_KEY: ListKeysRespMsg.TYPE,
            ListKeysRespMsg.LIST_ID: list_id,
            ListKeysRespMsg.KEYS: keys,
            ListKeysRespMsg.NEXT_CURSOR: next_cursor,
        }
        if error is not None:
            msg[ListKeysRespMsg.ERROR] = error
        self._send(msg)

    def poll(self) -> SessionPollResult:
        """Process incoming messages, drive transfers, apply timeouts."""
        if self._conn is None:
            return SessionPollResult(
                loads=[],
                stores=self._server.collect_idle_timeouts(),
                new_fetch_ids=[],
            )

        # Drain the inbox first so a ConnectAck already buffered at the
        # deadline (e.g. after a scheduler stall) can complete the
        # handshake instead of being discarded by mark_dead.
        messages = self._conn.recv()
        if messages:
            self._last_activity_at = time.monotonic()
        for msg in messages:
            self._on_message(msg)

        # After dispatch: a ConnectMsg handled just above may already have a
        # resolved registration (transports that register inline ack in the
        # same tick), and a registration started on an earlier tick may have
        # landed while the engine was busy elsewhere. This runs before the
        # handshake deadline below so a registration that just resolved gets
        # its ConnectAckMsg out rather than being judged as timed out, and so
        # a failed registration's mark_dead() short-circuits that check.
        self._poll_registration()

        # Handshake deadline: a peer that never completes the handshake
        # is stuck in connected-but-not-ready state. Mark it dead so the
        # manager reaps it instead of accumulating sockets indefinitely.
        # Note this also covers the peer registering *our* region before it
        # acks, so the deadline must exceed remote registration time; the
        # 30s default leaves ample room for the descriptor build.
        if (
            not self._send_ready
            and self._conn.alive
            and self._connected_at is not None
            and time.monotonic() - self._connected_at
            > envs.VLLM_P2P_HANDSHAKE_TIMEOUT_S
        ):
            logger.warning(
                "P2PSession %s: handshake timed out after %ds "
                "— marking connection dead",
                self.peer_id,
                envs.VLLM_P2P_HANDSHAKE_TIMEOUT_S,
            )
            self._mark_dead("handshake timed out")

        loads = self._client.collect_results()
        stores = self._server.collect_results()
        self._server.drain_pending_aborts()
        self._escalate_peer_fault()
        self._escalate_abort_ack_timeout()

        # Drain buffered replies and completed transfers before expiring a peer.
        expired_lookup = self._client.get_expired_lookup()
        if expired_lookup is not None:
            req_id, elapsed = expired_lookup
            logger.warning(
                "P2PSession %s: lookup response timed out for kv_request_id=%s "
                "after %.1fs without progress; disconnecting peer session",
                self.peer_id,
                req_id,
                elapsed,
            )
            self._disconnect("lookup response timed out")

        new_fetch_ids = self._new_fetch_ids
        self._new_fetch_ids = []
        terminal_fetch_ids = frozenset(self._terminal_fetch_ids)
        self._terminal_fetch_ids.clear()
        return SessionPollResult(
            loads=loads,
            stores=stores,
            new_fetch_ids=new_fetch_ids,
            terminal_fetch_ids=terminal_fetch_ids,
        )

    def close(self) -> SessionCloseResult:
        """Shut down.

        failed_jobs: client load job_ids to fail.
        failed_req_ids: client kv_request_ids to fail — in-flight loads plus
            requests with an unresolved symmetric-P2P probe toward the
            now-dead peer. The manager fails these so the consumer's lookup()
            falls back to local prefill instead of deferring forever on an
            answer that can never arrive.
        failed_stores: server store job_ids to fail.
        failed_serves: synthetic lookup ctxs still owing
            `parent.on_request_finished` (the manager flushes these on
            its next `serve_external_requests`).
        retained: server transfers that may still be writing, with the
            store jobs they read (held until they stop).
        """
        # Abandon any in-flight registration: nothing will ack this peer
        # now. The manager's remove_remote_peer bumps the transport's
        # generation for this peer, so a worker already past cancellation
        # releases its handles instead of publishing them.
        if self._pending_registration is not None:
            self._pending_registration.cancel()
            self._pending_registration = None

        client_result = self._client.close()
        failed_stores, failed_serves, retained = self._server.close()

        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.send({TYPE_KEY: DisconnectMsg.TYPE})
            self._conn.close()
            self._conn = None

        return SessionCloseResult(
            failed_jobs=client_result.failed_jobs,
            failed_req_ids=client_result.failed_req_ids,
            failed_stores=failed_stores,
            failed_serves=failed_serves,
            retained=retained,
        )

    # ------------------------------------------------------------------
    # Message dispatch
    # ------------------------------------------------------------------

    def _on_message(self, msg: dict) -> None:
        msg_type = msg.get(TYPE_KEY) if isinstance(msg, dict) else msg
        try:
            self._dispatch_message(msg)
        except ValueError as exc:
            # Protocol contract violation from the peer — *Msg.validate()
            # and handler-level checks raise ValueError. Retrying won't
            # help and may corrupt session state, so disconnect now.
            self._protocol_error(f"malformed {msg_type!r}: {exc}")
            return
        except Exception as exc:
            # Anything else is most likely an internal bug rather than a
            # peer fault. Log loudly with a traceback so it doesn't
            # disappear, but don't kill the session on a single hiccup.
            # Disconnect only if errors keep arriving — that pattern is
            # consistent with a peer wedging us into a broken state.
            self._dispatch_error_count += 1
            logger.exception(
                "P2PSession %s: error handling message %r (count=%d): %s",
                self.peer_id,
                msg_type,
                self._dispatch_error_count,
                exc,
            )
            if self._dispatch_error_count >= _MAX_CONSECUTIVE_DISPATCH_ERRORS:
                self._protocol_error(
                    f"too many consecutive dispatch errors "
                    f"({self._dispatch_error_count})"
                )
            return
        self._dispatch_error_count = 0

    def _protocol_error(self, reason: str) -> None:
        """Log a protocol violation and disconnect.

        Best-effort sends `DisconnectMsg` so the peer learns why we're
        going away, then marks the connection dead. The manager reaps
        the session on the next poll via `alive`.
        """
        logger.error(
            "P2PSession %s: protocol error: %s — disconnecting",
            self.peer_id,
            reason,
        )
        self._disconnect(f"protocol error: {reason}")

    def _escalate_peer_fault(self) -> None:
        """Disconnect once a data-plane peer fault's inflight WRITEs drain.

        See "Failure model" in data/base.py: the fault ends the session
        through the same reap as a control-plane failure.
        """
        fault = self._server.peer_fault
        if fault is None or self._conn is None or not self._conn.alive:
            return
        now = time.monotonic()
        if self._peer_fault_at is None:
            self._peer_fault_at = now
            logger.warning(
                "P2PSession %s: data plane faulted (%s); disconnecting once "
                "inflight transfers drain",
                self.peer_id,
                fault,
            )
        # A stalled transfer would never drain, and teardown retains
        # whatever is still running, so waiting buys nothing.
        if (
            self._server.has_inflight_transfers
            and not self._server.transfer_stalled
            and now - self._peer_fault_at < _PEER_FAULT_DRAIN_S
        ):
            return
        self._disconnect(f"data plane: {fault}")

    def _escalate_abort_ack_timeout(self) -> None:
        """Fault the peer once one of its AbortAcks times out.

        The timed-out load already failed in this poll's results. Without
        this, the session stays up and every later fetch to the same stuck
        peer waits out the full load and abort-ack timeouts again.
        """
        expired = self._client.expired_abort_ack
        if expired is None or self._abort_ack_fault is not None:
            return
        req_id, round_seq = expired
        self._abort_ack_fault = "abort ack timed out"
        logger.warning(
            "P2PSession %s: abort_ack for kv_request_id=%s round=%s timed out; "
            "disconnecting peer session",
            self.peer_id,
            req_id,
            round_seq,
        )
        self._disconnect(self._abort_ack_fault)

    def _disconnect(self, reason: str) -> None:
        """Best-effort DisconnectMsg, then mark the connection dead."""
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.send({TYPE_KEY: DisconnectMsg.TYPE})
        self._mark_dead(reason)

    def _mark_dead(self, reason: str) -> None:
        """Mark the connection dead, recording the first cause."""
        if self._conn is None:
            return
        if reason != "peer disconnected":
            self._accept_buffered_terminals = False
        if self._death_reason is None:
            self._death_reason = reason
        self._conn.mark_dead()

    def _dispatch_message(self, msg: dict) -> None:
        msg_type = msg.get(TYPE_KEY) if isinstance(msg, dict) else None
        # Buffered terminals can still settle loads after disconnect.
        if (
            self._conn is not None
            and not self._conn.alive
            and (
                not self._accept_buffered_terminals
                or msg_type not in (TransferDoneMsg.TYPE, AbortAckMsg.TYPE)
            )
        ):
            return
        if msg_type == ConnectMsg.TYPE:
            self._on_connect(msg)
        elif msg_type == ConnectAckMsg.TYPE:
            ConnectAckMsg.validate(msg)
            self._on_connect_ack()
        elif msg_type == FetchMsg.TYPE:
            FetchMsg.validate(msg)
            kv_request_id = msg[FetchMsg.KV_REQUEST_ID]
            keys = [
                OffloadKey(bh if isinstance(bh, bytes) else bytes(bh))
                for bh in msg[FetchMsg.KEYS]
            ]
            block_indexes = msg[FetchMsg.BLOCK_INDEXES]
            round_seq = msg[FetchMsg.ROUND_SEQ]
            # Run the server-role state machine inline as today —
            # add_fetch_demand records demand against any blocks we've
            # already seen in `available`. Report the kv_request_id so
            # the manager (after poll() returns) can replay any parked
            # submit_store batches; their add_stored_blocks calls hit
            # the demand recorded here and submit transfers immediately.
            self._server.on_fetch(kv_request_id, keys, block_indexes, round_seq)
            self._new_fetch_ids.append(kv_request_id)
            if block_indexes:
                self._terminal_fetch_ids.discard(kv_request_id)
            else:
                self._terminal_fetch_ids.add(kv_request_id)
        elif msg_type == AbortFetchMsg.TYPE:
            AbortFetchMsg.validate(msg)
            self._server.on_abort_fetch(
                msg[AbortFetchMsg.KV_REQUEST_ID],
                msg[AbortFetchMsg.ROUND_SEQ],
            )
        elif msg_type == TransferDoneMsg.TYPE:
            TransferDoneMsg.validate(msg)
            self._client.on_transfer_done(
                msg[TransferDoneMsg.KV_REQUEST_ID],
                msg[TransferDoneMsg.SUCCESS],
                msg[TransferDoneMsg.ROUND_SEQ],
            )
        elif msg_type == AbortAckMsg.TYPE:
            AbortAckMsg.validate(msg)
            self._client.on_abort_ack(
                msg[AbortAckMsg.KV_REQUEST_ID],
                msg[AbortAckMsg.ROUND_SEQ],
            )
        elif msg_type == LookupMsg.TYPE:
            LookupMsg.validate(msg)
            kv_request_id = msg[LookupMsg.KV_REQUEST_ID]
            keys = [
                OffloadKey(bh if isinstance(bh, bytes) else bytes(bh))
                for bh in msg[LookupMsg.KEYS]
            ]
            self._server.on_lookup(kv_request_id, keys, msg[LookupMsg.ROUND_SEQ])
        elif msg_type == LookupRespMsg.TYPE:
            LookupRespMsg.validate(msg)
            kv_request_id = msg[LookupRespMsg.KV_REQUEST_ID]
            keys = [
                OffloadKey(bh if isinstance(bh, bytes) else bytes(bh))
                for bh in msg[LookupRespMsg.KEYS]
            ]
            hits = msg[LookupRespMsg.HITS]
            self._client.on_lookup_resp(kv_request_id, keys, hits)
        elif msg_type == ListKeysMsg.TYPE:
            ListKeysMsg.validate(msg)
            list_id = msg[ListKeysMsg.LIST_ID]
            if len(self._pending_listings) >= _MAX_PENDING_LISTINGS:
                self._send_key_page(list_id, [], -1, "too many listing requests")
            else:
                self._pending_listings.append(
                    (list_id, msg[ListKeysMsg.CURSOR], msg[ListKeysMsg.LIMIT])
                )
        elif msg_type == ListKeysRespMsg.TYPE:
            ListKeysRespMsg.validate(msg, _MAX_LIST_PAGE)
            list_id = msg[ListKeysRespMsg.LIST_ID]
            if list_id in self._requested_listings:  # Never unsolicited pages.
                self._key_pages[list_id] = KeyPage(
                    [OffloadKey(bytes(k)) for k in msg[ListKeysRespMsg.KEYS]],
                    msg[ListKeysRespMsg.NEXT_CURSOR],
                    msg.get(ListKeysRespMsg.ERROR),
                )
        elif msg_type == DisconnectMsg.TYPE:
            self._mark_dead("peer disconnected")
        else:
            logger.warning(
                "P2PSession %s: unknown message type %r", self.peer_id, msg_type
            )

    # ------------------------------------------------------------------
    # Handshake
    # ------------------------------------------------------------------

    def _on_connect(self, msg: dict) -> None:
        # Validation failures here mean an incompatible or malicious peer.
        # Mark the connection dead so the manager reaps the session;
        # don't call add_remote_peer or send connect_ack.
        if self._send_ready or self._pending_registration is not None:
            # Either the handshake completed (we hold the peer's ack) or a
            # registration for this peer is already in flight. A second
            # connect either way is a protocol violation — re-registering
            # would corrupt transport state.
            self._protocol_error("duplicate connect after handshake")
            return
        try:
            ConnectMsg.validate(msg)
            if msg[ConnectMsg.BLOCK_LEN] != self._local_block_len:
                raise ValueError(
                    f"block_len mismatch from {self.peer_id}: "
                    f"remote={msg[ConnectMsg.BLOCK_LEN]}, "
                    f"local={self._local_block_len}"
                )
            remote_fp = msg.get(ConnectMsg.CONFIG_FINGERPRINT, "")
            local_fp = self._transport.config_fingerprint
            if local_fp and remote_fp and remote_fp != local_fp:
                raise ValueError(
                    f"config fingerprint mismatch from {self.peer_id}: "
                    f"remote={remote_fp!r}, local={local_fp!r}"
                )
            if msg[ConnectMsg.HASH_SEED] != self._local_hash_seed:
                raise ValueError(
                    f"hash seed mismatch from {self.peer_id}: "
                    f"remote={msg[ConnectMsg.HASH_SEED]!r}, "
                    f"local={self._local_hash_seed!r}. Ensure PYTHONHASHSEED "
                    "(if set) matches on all P2P peers."
                )
            # Values the transport requires peers to agree on. A key the
            # peer omits is assumed to run its absent_default.
            remote_compat = msg.get(ConnectMsg.TRANSPORT_COMPAT, {})
            for key, field in self._transport.connect_compat_fields.items():
                remote_value = remote_compat.get(key, field.absent_default)
                if remote_value != field.value:
                    raise ValueError(
                        f"connect compatibility mismatch from "
                        f"{self.peer_id}: {key}: remote={remote_value!r}, "
                        f"local={field.value!r}. Configure the same value "
                        "on all P2P peers, or remove the key everywhere."
                    )
            registration = self._transport.add_remote_peer_async(
                self.peer_id,
                agent_metadata=msg[ConnectMsg.AGENT_METADATA],
                base_addr=msg[ConnectMsg.BASE_ADDR],
                num_blocks=msg[ConnectMsg.NUM_BLOCKS],
                block_len=msg[ConnectMsg.BLOCK_LEN],
            )
        except ValueError as exc:
            logger.error("P2PSession %s: rejecting peer connect: %s", self.peer_id, exc)
            self._mark_dead(f"rejected peer connect: {exc}")
            return

        # ConnectAckMsg is deferred to _poll_registration once the
        # registration lands; sending it now would let the peer fetch
        # against blocks this side has not registered yet.
        self._pending_registration = registration

    def _poll_registration(self) -> None:
        """Ack or reject the peer once its registration resolves.

        Called from poll() after message dispatch. A successful
        registration releases ConnectAckMsg — the peer treats that as
        permission to send, so it must not go out earlier. A failed one
        sends a best-effort disconnect and marks the local connection dead
        for the manager to reap.
        """
        registration = self._pending_registration
        if registration is None or not registration.done():
            return
        self._pending_registration = None
        try:
            registration.result()
        except Exception as exc:
            logger.error(
                "P2PSession %s: peer registration failed, rejecting peer: %s",
                self.peer_id,
                exc,
            )
            # The peer may have registered us and be waiting for our ack. A
            # session it keeps would ack our next ConnectMsg without sending
            # its own, so we would look it up without ever registering it.
            self._registration_fault = f"peer registration failed: {exc}"
            self._disconnect(self._registration_fault)
            return
        if self._conn is not None and self._conn.alive:
            self._do_send(
                {
                    TYPE_KEY: ConnectAckMsg.TYPE,
                    ConnectAckMsg.PEER_ID: self._local_id,
                }
            )

    def _on_connect_ack(self) -> None:
        if self._queued:
            logger.debug(
                "P2PSession %s: connect_ack received, flushing %d queued msg(s)",
                self.peer_id,
                len(self._queued),
            )
        self._send_ready = True
        for queued in self._queued:
            self._do_send(queued)
        self._queued.clear()

    # ------------------------------------------------------------------
    # Send helpers
    # ------------------------------------------------------------------

    def _send_connect(self) -> None:
        """Send our ConnectMsg announcing local NIXL metadata."""
        assert self._conn is not None
        connect_msg = {
            TYPE_KEY: ConnectMsg.TYPE,
            ConnectMsg.PEER_ID: self._local_id,
            ConnectMsg.AGENT_METADATA: self._transport.get_agent_metadata(),
            ConnectMsg.BASE_ADDR: self._transport.base_addr,
            ConnectMsg.NUM_BLOCKS: self._transport.num_blocks,
            ConnectMsg.BLOCK_LEN: self._transport.block_len,
            ConnectMsg.CONFIG_FINGERPRINT: self._transport.config_fingerprint,
            ConnectMsg.HASH_SEED: self._local_hash_seed,
        }
        compat = {
            key: field.value
            for key, field in self._transport.connect_compat_fields.items()
        }
        if compat:
            connect_msg[ConnectMsg.TRANSPORT_COMPAT] = compat
        self._conn.send(connect_msg)

    def _send(self, msg: dict) -> None:
        if self._conn is None or not self._send_ready:
            logger.debug(
                "P2PSession %s: queueing %s (ready=%s queue_depth=%d)",
                self.peer_id,
                msg.get(TYPE_KEY),
                self._send_ready,
                len(self._queued) + 1,
            )
            self._queued.append(msg)
            return
        self._do_send(msg)

    def _do_send(self, msg: dict) -> None:
        if self._conn is None:
            return
        if (
            msg[TYPE_KEY] == FetchMsg.TYPE
            and msg[FetchMsg.BLOCK_INDEXES]
            and (not self._conn.alive or not self._client.mark_fetch_sent(msg))
        ):
            return
        if (
            msg[TYPE_KEY] == FetchMsg.TYPE
            and not msg[FetchMsg.BLOCK_INDEXES]
            and not self._client.can_send_terminal_fetch(msg[FetchMsg.KV_REQUEST_ID])
        ):
            logger.debug(
                "P2PSession %s: dropping terminal fetch for %s: newer round active",
                self.peer_id,
                msg[FetchMsg.KV_REQUEST_ID],
            )
            return
        try:
            self._conn.send(msg)
            self._last_activity_at = time.monotonic()
            logger.debug("P2PSession %s: sent %s", self.peer_id, msg.get(TYPE_KEY))
        except Exception:
            # A send failure means the connection is broken. Swallowing it
            # silently strands every in-flight lookup/load toward this peer:
            # the session stays alive, is never reaped, and the consumer's
            # lookup() keeps returning RETRY until the HTTP client times out.
            # Mark the connection dead so the manager reaps the session on
            # its next poll and surfaces the stranded work as failures.
            logger.warning(
                "P2PSession %s: send of %s failed — marking connection dead",
                self.peer_id,
                msg.get(TYPE_KEY),
            )
            self._mark_dead(f"send of {msg.get(TYPE_KEY)} failed")
