# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session objects for the ECCPUConnector.

Layer hierarchy:  connector → session → transport (connection)

Two long-lived sessions:

  ProducerSession — owns ZmqServerTransport. The connector calls poll_step()
      once per engine step, which drains the transport without blocking and
      feeds the raw bytes to poll(). poll() drains NIXL completion
      notifications, decodes XferReqs, grants or NACKs them, pins source
      blocks, sends XferAck replies, and sweeps expired xfers.

  ConsumerSession — owns one ZmqClientConnection and the NIXL agent
      registration for that peer. The connector calls poll(messages, now)
      once per engine step with the raw bytes collected for this peer.
      poll() decodes XferAcks, dispatches them to ConsumerXfer objects,
      and advances all active xfer state machines.

Internal data classes:

  ProducerXfer — one pinned read grant, queued per (session_id, mm_hash).
  ConsumerXfer — state machine for one NIXL READ, keyed by mm_hash.
"""

import enum
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import msgspec

from vllm.distributed.ec_transfer.ec_connector.cpu.control.zmq import (
    ZmqClientConnection,
    ZmqClientTransport,
    ZmqServerTransport,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.data.base import (
    DataTransport,
    PartialTransferError,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    EC_CONNECTOR_VERSION,
    EXPECTED_NACKS,
    RETRYABLE_NACKS,
    XferAck,
    XferReq,
    XferStatus,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.utils import PeerAddr
from vllm.logger import init_logger

logger = init_logger(__name__)

PRODUCER_PIN_LEASE_S = 30.0
_CONSUMER_READ_TIMEOUT_S = 20.0
_CONSUMER_QUARANTINE_TIMEOUT_S = 60.0


# ── XferState ─────────────────────────────────────────────────────────────────


class XferState(enum.Enum):
    """Lifecycle states of a single ConsumerXfer."""

    WAITING_ACK = "waiting_ack"  # XferReq sent, awaiting XferAck
    READING = "reading"  # NIXL READ in flight
    DONE = "done"  # READ completed; promote to local cache
    ACK_TIMEOUT = "ack_timeout"  # XferAck never arrived; free blocks + retry
    READ_FAILED = "read_failed"  # Unexpected NIXL state; free blocks + tombstone
    QUARANTINED = "quarantined"  # Read timed out, NIXL unabortable; keep blocks
    SETTLED = "settled"  # Quarantined DMA done; safe to free blocks


# ── ProducerXfer ──────────────────────────────────────────────────────────────


@dataclass(slots=True)
class ProducerXfer:
    """One pinned read grant on the producer side.

    Pure data — lifecycle operations (pin/unpin) are performed by ProducerSession.
    Keyed by (consumer_session_id, request_id, mm_hash) in
    ProducerSession._active_xfers.
    """

    mm_hash: str
    block_indices: list[int]
    deadline: float

    def is_expired(self, now: float | None = None) -> bool:
        return (time.monotonic() if now is None else now) >= self.deadline


# ── ConsumerXfer ──────────────────────────────────────────────────────────────


@dataclass(slots=True)
class ConsumerXfer:
    """State machine for one NIXL READ on the consumer side.

    transfer_handle is the in-flight NIXL handle returned by post_read() —
    used for check_xfer_state() / release_xfer_handle(). The dlist handle
    for the remote peer lives inside DataTransport, not here.
    """

    mm_hash: str
    block_indices: list[int]
    addr: PeerAddr
    deadline: float
    data: DataTransport
    consumer_session_id: str  # session identity; combined with request_id + mm_hash
    request_id: int = 1
    # Earliest time at which the producer's pin lease for this attempt could
    # expire (t_send + PRODUCER_PIN_LEASE_S). Neither starting nor promoting a
    # READ at/after this instant is safe against source-block reuse.
    lease_deadline: float = field(
        default_factory=lambda: time.monotonic() + PRODUCER_PIN_LEASE_S
    )

    transfer_handle: Any | None = field(default=None)
    _quarantined: bool = field(default=False, init=False)
    # Released at the quarantine deadline but not ended by the release: the
    # transfer may still write into this xfer's blocks until it finishes.
    _released_handle: Any | None = field(default=None, init=False)

    def matches_block_count(self, ack: XferAck) -> bool:
        indices = ack.src_block_indices
        return isinstance(indices, list) and len(indices) == len(self.block_indices)

    def handle_ack(
        self, ack: XferAck, agent_name: str, now: float | None = None
    ) -> bool:
        """Issue the NIXL READ on an OK XferAck. Returns False on any NACK."""
        if ack.status != XferStatus.OK or not self.matches_block_count(ack):
            return False
        # notif_msg encodes session_id, per-attempt request_id, and mm_hash so
        # the producer settles only the exact grant that authorized this READ.
        notif_msg = (
            f"{self.consumer_session_id}:{self.request_id}:{self.mm_hash}".encode()
        )
        handle = self.data.post_read(
            self.block_indices,
            agent_name,
            ack.src_block_indices,
            notif_msg=notif_msg,
            deadline=self.lease_deadline,
            peer_addr=self.addr,
        )
        if handle is None:
            return False
        self.transfer_handle = handle
        now = time.monotonic() if now is None else now
        self.deadline = min(now + _CONSUMER_READ_TIMEOUT_S, self.lease_deadline)
        logger.debug(
            "EC consumer: NIXL READ posted mm_hash=%s req=%d agent=%s "
            "local_blocks=%d remote_blocks=%d",
            self.mm_hash,
            self.request_id,
            agent_name,
            len(self.block_indices),
            len(ack.src_block_indices),
        )
        return True

    def poll(self, now: float) -> XferState:
        if self._quarantined:
            return self._poll_quarantined(now)
        if self.transfer_handle is None:
            return (
                XferState.ACK_TIMEOUT if now >= self.deadline else XferState.WAITING_ACK
            )
        return self._poll_reading(now)

    def _poll_reading(self, now: float) -> XferState:
        assert self.transfer_handle is not None
        try:
            state = self.data.check_xfer_state(self.transfer_handle)
        except Exception:
            logger.exception(
                "EC Connector: check_xfer_state failed for mm_hash=%s", self.mm_hash
            )
            handle = self.transfer_handle
            self.data.release_xfer_handle(handle)
            self.transfer_handle = None
            if self.data.xfer_in_flight(handle):
                self._quarantined = True
                self._released_handle = handle
                return XferState.QUARANTINED
            return XferState.READ_FAILED
        if state == "DONE":
            handle = self.transfer_handle
            self.data.release_xfer_handle(handle)
            self.transfer_handle = None
            if self.data.xfer_in_flight(handle):
                self.quarantine_released(handle)
                return XferState.QUARANTINED
            # Re-check the monotonic clock after observing DONE so a slow
            # check_xfer_state() call cannot cross the producer pin lease.
            if max(now, time.monotonic()) >= self.lease_deadline:
                logger.warning(
                    "EC consumer: NIXL READ for mm_hash=%s finished after "
                    "producer pin lease may have expired; discarding",
                    self.mm_hash,
                )
                return XferState.READ_FAILED
            logger.debug("EC consumer: NIXL READ completed mm_hash=%s", self.mm_hash)
            return XferState.DONE
        if state == "PROC":
            if now >= self.deadline:
                self.quarantine(now)
                logger.warning(
                    "EC Connector: READ for mm_hash=%s from %s:%d timed out; "
                    "quarantining",
                    self.mm_hash,
                    self.addr[0],
                    self.addr[1],
                )
                return XferState.QUARANTINED
            return XferState.READING
        logger.warning(
            "EC Connector: READ for mm_hash=%s unexpected NIXL state %r",
            self.mm_hash,
            state,
        )
        handle = self.transfer_handle
        self.data.release_xfer_handle(handle)
        self.transfer_handle = None
        if self.data.xfer_in_flight(handle):
            self._quarantined = True
            self._released_handle = handle
            return XferState.QUARANTINED
        return XferState.READ_FAILED

    def quarantine(self, now: float) -> None:
        """Stop waiting for this READ; its blocks stay held until it settles."""
        self._quarantined = True
        self.deadline = now + _CONSUMER_QUARANTINE_TIMEOUT_S

    def quarantine_released(self, handle: Any) -> None:
        """Hold blocks for a released handle that may still have DMA in flight."""
        self._quarantined = True
        self._released_handle = handle

    def _poll_quarantined(self, now: float) -> XferState:
        if self.transfer_handle is None:
            if self._released_handle is not None:
                if self.data.xfer_in_flight(self._released_handle):
                    return XferState.QUARANTINED
                self._released_handle = None
            return XferState.SETTLED
        # If quarantine has been too long, assume NIXL is stuck and evict blocks.
        if now >= self.deadline:
            handle = self.transfer_handle
            self.data.release_xfer_handle(handle)
            self.transfer_handle = None
            if self.data.xfer_in_flight(handle):
                # The release did not end the transfer: keep the blocks.
                self._released_handle = handle
                logger.warning(
                    "EC Connector: quarantined mm_hash=%s from %s:%d timed out; "
                    "keeping its blocks until the transfer ends",
                    self.mm_hash,
                    self.addr[0],
                    self.addr[1],
                )
                return XferState.QUARANTINED
            logger.warning(
                "EC Connector: quarantined mm_hash=%s from %s:%d timed out; "
                "evicting blocks",
                self.mm_hash,
                self.addr[0],
                self.addr[1],
            )
            return XferState.READ_FAILED
        try:
            state = self.data.check_xfer_state(self.transfer_handle)
        except Exception:
            logger.exception(
                "EC Connector: check_xfer_state failed for quarantined mm_hash=%s",
                self.mm_hash,
            )
            state = None
        if state == "PROC":
            return XferState.QUARANTINED
        handle = self.transfer_handle
        self.data.release_xfer_handle(handle)
        self.transfer_handle = None
        if self.data.xfer_in_flight(handle):
            self._released_handle = handle
            return XferState.QUARANTINED
        logger.debug(
            "EC Connector: quarantined mm_hash=%s settled (state=%s)",
            self.mm_hash,
            state,
        )
        return XferState.SETTLED

    def cancel(self) -> None:
        """Cancel a WAITING_ACK xfer (peer down). No tombstone — caller allows retry."""
        assert self.transfer_handle is None, "cancel() requires WAITING_ACK state"

    def release(self) -> None:
        """Force-release the transfer handle. Shutdown only."""
        if self.transfer_handle is not None:
            self.data.release_xfer_handle(self.transfer_handle)
            self.transfer_handle = None


# ── ProducerSession ───────────────────────────────────────────────────────────


class ProducerSession:
    """Long-lived producer session. Owns ZmqServerTransport.

    poll_step() runs once per engine step: drains the transport without
    blocking, decodes XferReqs, grants or NACKs each one, drains NIXL completion
    notifications, and sweeps expired xfers.
    """

    def __init__(
        self,
        transport: ZmqServerTransport,
        data: DataTransport,
        cache: EmbeddingCache,
        compat_hash: str,
    ) -> None:
        self._transport = transport
        self._data = data
        self._cache = cache  # EmbeddingCache — single block owner
        self._compat_hash = compat_hash

        # Key: "{consumer_session_id}:{request_id}:{mm_hash}" — matches the
        # NIXL notif_msg exactly. Because each consumer attempt uses a unique
        # request_id, late notifications from an expired or earlier grant
        # cannot settle a newer grant, and out-of-order READ completions settle
        # only their own grant. Storing a deque per key also guards against a
        # peer reusing the same request_id.
        self._active_xfers: dict[str, deque[ProducerXfer]] = {}
        self._granting = True

        self._req_decoder = msgspec.msgpack.Decoder(XferReq)
        self._req_encoder = msgspec.msgpack.Encoder()

    def close(self) -> None:
        for xfers in self._active_xfers.values():
            for xfer in xfers:
                self._cache.unpin(xfer.mm_hash)  # release any still-held pins
        self._active_xfers.clear()
        self._transport.close()

    def stop_granting(self) -> None:
        """Refuse new read grants; existing ones still complete or time out."""
        self._granting = False

    def has_in_flight(self) -> bool:
        return bool(self._active_xfers)

    def poll_step(self) -> None:
        """Drain the transport without blocking and process what arrived."""
        self.poll(self._transport.poll(timeout_ms=0))

    def poll(self, messages: list[tuple[bytes, bytes]]) -> None:
        """Drain NIXL notifs, decode/process inbound XferReqs, sweep timeouts.

        messages: (identity, payload) pairs from ZmqServerTransport.poll().
        """
        # Drain completion notifications before granting new requests so
        # already-completed READs settle before a re-request for the same key.
        self._drain_notifs()

        for identity, payload in messages:
            try:
                req = self._req_decoder.decode(payload)
            except (msgspec.DecodeError, msgspec.ValidationError):
                logger.warning("EC Connector: dropped malformed XferReq")
                continue
            ack = self._grant_or_nack(req)
            self._transport.send(identity, self._req_encoder.encode(ack))

        self._sweep_timeouts()

    def _grant_or_nack(self, req: XferReq) -> XferAck:
        if not self._granting:
            # The consumer computes locally on a miss.
            return XferAck(
                mm_hash=req.mm_hash,
                status=XferStatus.NACK_MISSING,
                session_id=req.session_id,
                request_id=req.request_id,
            )
        if req.connector_version != EC_CONNECTOR_VERSION:
            logger.warning(
                "EC Connector: incompatible version for mm_hash=%s", req.mm_hash
            )
            return XferAck(
                mm_hash=req.mm_hash,
                status=XferStatus.NACK_VERSION,
                session_id=req.session_id,
                request_id=req.request_id,
            )
        if req.compatibility_hash != self._compat_hash:
            logger.warning(
                "EC Connector: incompatible compat hash for mm_hash=%s", req.mm_hash
            )
            return XferAck(
                mm_hash=req.mm_hash,
                status=XferStatus.NACK_INCOMPAT,
                session_id=req.session_id,
                request_id=req.request_id,
            )
        if not req.session_id or req.request_id <= 0:
            # Grants are keyed by (session_id, request_id, mm_hash), so an
            # omitted id from one peer or attempt could alias another grant.
            logger.warning(
                "EC Connector: XferReq without valid session_id/request_id "
                "for mm_hash=%s",
                req.mm_hash,
            )
            return XferAck(
                mm_hash=req.mm_hash,
                status=XferStatus.NACK_INTERNAL,
                session_id=req.session_id,
                request_id=req.request_id,
            )
        entry = self._cache.pin_if_ready(req.mm_hash)
        if entry is None or not entry.ready:
            status = (
                XferStatus.NACK_MISSING
                if entry is None and req.expected_shape is None
                else XferStatus.NACK_NOT_READY
            )
            logger.log(
                logging.INFO if status in EXPECTED_NACKS else logging.WARNING,
                "EC Connector: mm_hash=%s not serveable in local cache (%s); NACKing",
                req.mm_hash,
                status.name,
            )
            return XferAck(
                mm_hash=req.mm_hash,
                status=status,
                session_id=req.session_id,
                request_id=req.request_id,
            )
        if req.expected_shape is not None and req.expected_shape != entry.shape:
            self._cache.unpin(req.mm_hash)
            return XferAck(
                mm_hash=req.mm_hash,
                status=XferStatus.NACK_INCOMPAT,
                session_id=req.session_id,
                request_id=req.request_id,
            )
        block_indices = list(entry.block_ids)
        key = f"{req.session_id}:{req.request_id}:{req.mm_hash}"
        # Keep every outstanding grant under this key with its own pin so a late
        # completion notification from an earlier READ cannot unpin a newer one.
        self._active_xfers.setdefault(key, deque()).append(
            ProducerXfer(
                mm_hash=req.mm_hash,
                block_indices=block_indices,
                deadline=time.monotonic() + PRODUCER_PIN_LEASE_S,
            )
        )
        logger.debug(
            "EC producer: serving NIXL READ request mm_hash=%s key=%s blocks=%d",
            req.mm_hash,
            key,
            len(block_indices),
        )
        return XferAck(
            mm_hash=req.mm_hash,
            status=XferStatus.OK,
            session_id=req.session_id,  # echo consumer's session_id back
            request_id=req.request_id,  # echo per-attempt request_id back
            src_block_indices=block_indices,
            agent_metadata=self._data.get_agent_metadata(),
            mem_descriptor=self._data.get_mem_descriptor(),
        )

    def _drain_notifs(self) -> None:
        try:
            notifs = self._data.get_new_notifs()
        except Exception:
            logger.exception("EC Connector: get_new_notifs failed")
            return
        for msgs in notifs.values():
            for msg in msgs:
                try:
                    key = msg.decode("utf-8")  # "{session_id}:{mm_hash}"
                except Exception:
                    logger.exception("EC Connector: Dropped malformed NIXL notif")
                    continue
                xfers = self._active_xfers.get(key)
                if xfers:
                    xfer = xfers.popleft()
                    if not xfers:
                        del self._active_xfers[key]
                    self._cache.unpin(xfer.mm_hash)
                    logger.debug(
                        "EC producer: NIXL READ completed mm_hash=%s key=%s",
                        xfer.mm_hash,
                        key,
                    )

    def _sweep_timeouts(self) -> None:
        now = time.monotonic()
        for key, xfers in list(self._active_xfers.items()):
            remaining: deque[ProducerXfer] = deque()
            for xfer in xfers:
                if xfer.is_expired(now):
                    logger.warning(
                        "EC producer: consumer did not complete NIXL READ "
                        "mm_hash=%s key=%s within the pin lease; releasing "
                        "pinned blocks",
                        xfer.mm_hash,
                        key,
                    )
                    self._cache.unpin(xfer.mm_hash)
                else:
                    remaining.append(xfer)
            if remaining:
                self._active_xfers[key] = remaining
            else:
                del self._active_xfers[key]


# ── ConsumerSession ───────────────────────────────────────────────────────────


@dataclass(slots=True)
class ConsumerSessionResults:
    """Results from ConsumerSession.take_results()."""

    completed: set[str]  # promote to local cache
    tombstoned: set[str]  # free blocks + prevent retry this step
    quarantined: set[str]  # timed-out, DMA still running: prevent retry
    # but DO NOT free blocks — session holds them
    retryable: set[str]  # free blocks, allow another attempt (not ready, peer down)
    settled: list[tuple[str, list[int]]]  # (mm_hash, block_indices) quarantine cleared


class ConsumerSession:
    """Long-lived per-producer session on the consumer side.

    Owns the ZMQ DEALER connection and the NIXL agent registration for one
    producer peer. The connector calls poll(messages, now) once per engine
    step with the raw bytes collected from this peer's DEALER socket.

    poll() decodes XferAcks, dispatches them to the right ConsumerXfer,
    advances all active xfer state machines, and drains quarantined xfers.
    Results accumulate in internal sets; call take_results() to collect them.
    """

    def __init__(
        self,
        addr: PeerAddr,
        zmq_conn: ZmqClientConnection,
        transport: ZmqClientTransport,
        data: DataTransport,
        compat_hash: str,
    ) -> None:
        self._addr = addr
        self._zmq = zmq_conn
        self._transport = transport
        self._data = data
        self._compat_hash = compat_hash
        self._session_id = str(
            uuid.uuid4()
        )  # stable identity for (session_id:request_id:mm_hash) keys
        self._next_request_id: int = 0

        self._nixl_agent_name: str | None = None
        self._nixl_metadata_bytes: bytes | None = None

        self._xfers: dict[str, ConsumerXfer] = {}  # mm_hash → xfer
        self._quarantined: list[ConsumerXfer] = []  # DMA pending, to poll
        self._newly_quarantined: set[str] = set()  # quarantined since last take_results

        self._completed: set[str] = set()
        self._tombstoned: set[str] = set()
        self._retryable: set[str] = set()
        self._settled: list[tuple[str, list[int]]] = []

        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(XferAck)

    @property
    def addr(self) -> PeerAddr:
        return self._addr

    def start_xfer(
        self,
        mm_hash: str,
        block_indices: list[int],
        deadline: float,
        *,
        expected_shape: tuple[int, int] | None = None,
    ) -> None:
        """Create a ConsumerXfer and send the XferReq over the connection."""
        self._next_request_id += 1
        request_id = self._next_request_id
        sent_at = time.monotonic()
        xfer = ConsumerXfer(
            mm_hash=mm_hash,
            block_indices=block_indices,
            addr=self._addr,
            deadline=deadline,
            data=self._data,
            consumer_session_id=self._session_id,
            request_id=request_id,
            lease_deadline=sent_at + PRODUCER_PIN_LEASE_S,
        )
        self._zmq.send(
            self._encoder.encode(
                XferReq(
                    mm_hash=mm_hash,
                    compatibility_hash=self._compat_hash,
                    session_id=self._session_id,
                    request_id=request_id,
                    expected_shape=expected_shape,
                )
            )
        )
        self._xfers[mm_hash] = xfer
        logger.debug(
            "EC Connector: XferReq sent mm_hash=%s req=%d to %s:%d",
            mm_hash,
            request_id,
            self._addr[0],
            self._addr[1],
        )

    def poll(self, messages: list[bytes], now: float) -> None:
        """Decode inbound XferAcks, dispatch to xfers, and advance all state machines.

        messages: raw bytes from ZmqClientTransport.poll() for this peer.
        Results accumulate until take_results() is called.
        """
        for raw in messages:
            try:
                ack = self._decoder.decode(raw)
            except (msgspec.DecodeError, msgspec.ValidationError):
                logger.warning(
                    "EC Connector: dropped malformed XferAck from %s:%d",
                    self._addr[0],
                    self._addr[1],
                )
                continue
            self._dispatch_ack(ack, now)

        poll_now = max(now, time.monotonic())
        for mm_hash, xfer in list(self._xfers.items()):
            state = xfer.poll(poll_now)
            if state == XferState.DONE:
                self._completed.add(mm_hash)
                del self._xfers[mm_hash]
            elif state == XferState.ACK_TIMEOUT:
                # The scheduler bounds retries with a per-request deadline.
                logger.warning(
                    "EC consumer: no XferAck for mm_hash=%s from %s:%d in time; "
                    "will re-request",
                    mm_hash,
                    self._addr[0],
                    self._addr[1],
                )
                self._retryable.add(mm_hash)
                del self._xfers[mm_hash]
            elif state == XferState.READ_FAILED:
                self._tombstoned.add(mm_hash)
                del self._xfers[mm_hash]
            elif state == XferState.QUARANTINED:
                # DMA may still be writing — caller must NOT free blocks.
                self._quarantined.append(xfer)
                self._newly_quarantined.add(mm_hash)
                del self._xfers[mm_hash]

        self._drain_quarantine(poll_now)

    def _dispatch_ack(self, ack: XferAck, now: float | None = None) -> None:
        xfer = self._xfers.get(ack.mm_hash)
        if xfer is None or xfer.transfer_handle is not None:
            return  # unknown mm_hash or duplicate ack

        is_legacy_nack = (
            ack.status != XferStatus.OK
            and ack.request_id == 0
            and ack.session_id in ("", self._session_id)
        )
        if not is_legacy_nack and (
            ack.request_id != xfer.request_id or ack.session_id != self._session_id
        ):
            # Drop stale ACK/NACK replies from earlier timed-out attempts (or
            # mismatched sessions) so they cannot start a READ or tombstone a
            # newer retry. Pre-v4 producers omit session_id/request_id on NACKs
            # (including NACK_VERSION), so accept NACKs with request_id == 0
            # while still requiring exact correlation for OK replies.
            logger.debug(
                "EC consumer: ignoring stale XferAck (%s) for mm_hash=%s from "
                "%s:%d (got req=%d, expected req=%d)",
                ack.status.name,
                ack.mm_hash,
                self._addr[0],
                self._addr[1],
                ack.request_id,
                xfer.request_id,
            )
            return

        # Sample the monotonic clock per reply rather than trusting only the
        # batch-level timestamp: handling an earlier ACK in the same batch can
        # stall past a later reply's ACK deadline or producer pin lease.
        current_now = time.monotonic()
        now = current_now if now is None else max(now, current_now)
        if now >= xfer.deadline:
            # The attempt has already reached its ACK deadline; let poll()
            # transition it to ACK_TIMEOUT rather than posting a READ or
            # tombstoning an expired attempt.
            logger.warning(
                "EC consumer: ignoring late XferAck (%s) for mm_hash=%s from "
                "%s:%d at/past deadline",
                ack.status.name,
                ack.mm_hash,
                self._addr[0],
                self._addr[1],
            )
            return

        if ack.status != XferStatus.OK:
            logger.log(
                logging.INFO if ack.status in EXPECTED_NACKS else logging.WARNING,
                "EC Connector: NACK %s from %s:%d for mm_hash=%s",
                ack.status.name,
                self._addr[0],
                self._addr[1],
                ack.mm_hash,
            )
            del self._xfers[ack.mm_hash]
            # The producer announced this encoding and its save is still in
            # flight, so another attempt on a later step can be granted. Every
            # other NACK is terminal for this mm_hash.
            if ack.status in RETRYABLE_NACKS:
                self._retryable.add(ack.mm_hash)
            else:
                self._tombstoned.add(ack.mm_hash)
            return

        if now >= xfer.lease_deadline:
            # Even if consumer_ack_timeout_s exceeds PRODUCER_PIN_LEASE_S, the
            # producer's pin lease may already have expired by now. Do not post
            # a READ against potentially reused source blocks; retry cleanly.
            logger.warning(
                "EC consumer: ignoring XferAck for mm_hash=%s from %s:%d "
                "because producer pin lease may have expired; will re-request",
                ack.mm_hash,
                self._addr[0],
                self._addr[1],
            )
            del self._xfers[ack.mm_hash]
            self._retryable.add(ack.mm_hash)
            return

        if not xfer.matches_block_count(ack):
            logger.warning("EC consumer: block count mismatch mm_hash=%s", ack.mm_hash)
            del self._xfers[ack.mm_hash]
            self._tombstoned.add(ack.mm_hash)
            return

        if not self._data.can_submit_read(self._addr):
            del self._xfers[ack.mm_hash]
            self._tombstoned.add(ack.mm_hash)
            return

        try:
            agent_name = self._ensure_registered(ack.agent_metadata, ack.mem_descriptor)
        except Exception:
            logger.exception(
                "EC Connector: failed to register peer %s:%d for mm_hash=%s",
                self._addr[0],
                self._addr[1],
                ack.mm_hash,
            )
            del self._xfers[ack.mm_hash]
            self._tombstoned.add(ack.mm_hash)
            return

        # Re-check the monotonic clock immediately before posting the READ in
        # case peer registration stalled across the producer's pin lease or
        # this attempt's ACK deadline.
        now_after_reg = max(now, time.monotonic())
        if now_after_reg >= xfer.lease_deadline:
            logger.warning(
                "EC consumer: producer pin lease may have expired during peer "
                "registration for mm_hash=%s from %s:%d; will re-request",
                ack.mm_hash,
                self._addr[0],
                self._addr[1],
            )
            del self._xfers[ack.mm_hash]
            self._retryable.add(ack.mm_hash)
            return
        if now_after_reg >= xfer.deadline:
            logger.warning(
                "EC consumer: ACK deadline expired during peer registration "
                "for mm_hash=%s from %s:%d; will re-request",
                ack.mm_hash,
                self._addr[0],
                self._addr[1],
            )
            del self._xfers[ack.mm_hash]
            self._retryable.add(ack.mm_hash)
            return

        try:
            started = xfer.handle_ack(ack, agent_name, now=now_after_reg)
        except PartialTransferError as exc:
            logger.exception(
                "EC Connector: partial READ failure for mm_hash=%s from %s:%d; "
                "quarantining blocks until transfer settles",
                ack.mm_hash,
                self._addr[0],
                self._addr[1],
            )
            xfer.quarantine_released(exc.handle)
            self._quarantined.append(xfer)
            self._newly_quarantined.add(ack.mm_hash)
            del self._xfers[ack.mm_hash]
            return
        except Exception:
            logger.exception(
                "EC Connector: failed to post READ for mm_hash=%s from %s:%d",
                ack.mm_hash,
                self._addr[0],
                self._addr[1],
            )
            del self._xfers[ack.mm_hash]
            self._tombstoned.add(ack.mm_hash)
            return

        if not started:
            del self._xfers[ack.mm_hash]
            if time.monotonic() >= xfer.lease_deadline:
                logger.warning(
                    "EC consumer: producer pin lease expired during READ prep "
                    "for mm_hash=%s from %s:%d; will re-request",
                    ack.mm_hash,
                    self._addr[0],
                    self._addr[1],
                )
                self._retryable.add(ack.mm_hash)
            else:
                self._tombstoned.add(ack.mm_hash)

    def _ensure_registered(self, metadata: bytes, mem_descriptor: bytes) -> str:
        """Register or re-register the peer in DataTransport. Returns agent_name."""
        if self._nixl_agent_name is not None and self._nixl_metadata_bytes == metadata:
            return self._nixl_agent_name
        if self._nixl_agent_name is not None:
            logger.info(
                "EC Connector: producer %s:%d restarted; re-registering",
                self._addr[0],
                self._addr[1],
            )
            self._data.remove_remote_peer(self._nixl_agent_name)
            self._nixl_agent_name = None
            self._nixl_metadata_bytes = None
        agent_name = self._data.add_remote_peer(metadata, mem_descriptor)
        self._nixl_agent_name = agent_name
        self._nixl_metadata_bytes = metadata
        logger.debug(
            "EC Connector: registered peer %s:%d agent=%s",
            self._addr[0],
            self._addr[1],
            agent_name,
        )
        return agent_name

    def _drain_quarantine(self, now: float) -> None:
        still_pending: list[ConsumerXfer] = []
        for xfer in list(self._quarantined):
            state = xfer.poll(now)
            if state == XferState.SETTLED:
                self._settled.append((xfer.mm_hash, xfer.block_indices))
            else:
                still_pending.append(xfer)
        self._quarantined = still_pending

    def on_peer_down(self) -> None:
        """WAITING_ACK xfers → cancel (retry allowed); READING xfers → quarantine."""
        now = time.monotonic()
        for mm_hash, xfer in list(self._xfers.items()):
            if xfer.transfer_handle is None:
                xfer.cancel()
                self._retryable.add(mm_hash)
            else:
                xfer.quarantine(now)
                self._quarantined.append(xfer)
                self._newly_quarantined.add(mm_hash)
        self._xfers.clear()

    def take_results(self) -> ConsumerSessionResults:
        """Return and clear all accumulated results since the last call."""
        results = ConsumerSessionResults(
            completed=self._completed,
            tombstoned=self._tombstoned,
            quarantined=self._newly_quarantined,
            retryable=self._retryable,
            settled=self._settled,
        )
        self._completed = set()
        self._tombstoned = set()
        self._newly_quarantined = set()
        self._retryable = set()
        self._settled = []
        return results

    def has_in_flight(self) -> bool:
        return bool(self._xfers) or bool(self._quarantined)

    def take_quarantined(self) -> list[ConsumerXfer]:
        """Hand over the quarantined xfers, so they outlive close().

        Their blocks stay held until each one's poll() reports SETTLED.
        """
        xfers, self._quarantined = self._quarantined, []
        return xfers

    def close(self) -> None:
        """Release all transfer handles, deregister NIXL peer, close connection.

        Connection teardown is routed through the transport so the pooled
        connection is dropped in lock-step with the session — a session and its
        DEALER connection have a 1:1 lifecycle, so a later connect() to the same
        peer builds a fresh socket instead of handing back this dead one.
        """
        for xfer in self._xfers.values():
            xfer.release()
        self._xfers.clear()
        for xfer in self._quarantined:
            xfer.release()
        self._quarantined.clear()
        if self._nixl_agent_name is not None:
            self._data.remove_remote_peer(self._nixl_agent_name)
        self._transport.remove(self._addr)
