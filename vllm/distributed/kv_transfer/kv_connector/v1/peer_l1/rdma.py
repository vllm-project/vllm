# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read registered peer KV memory on the worker I/O thread."""

import queue
import threading
from collections.abc import Callable
from contextlib import suppress
from time import monotonic

import msgspec
import numpy as np
import torch

from vllm.logger import init_logger

from .async_load import AsyncRead
from .config import PeerL1Config
from .data import PeerMemory
from .ranges import ByteRanges, RangePlan
from .session import fetch_descriptor
from .stats import ReadFailure
from .transport import (
    PeerReadTransport,
    ReadBatch,
    ReadState,
    RemoteSession,
    get_transport,
)

logger = init_logger(__name__)
# Remote readers and undrained batches may outlive connector shutdown.
_PROCESS_LIFETIME: list[object] = []


_MIN_POLL_S = 0.00005
_MAX_POLL_S = 0.001
_WORK_QUEUE_SIZE = 128
_CLOSE_TIMEOUT_S = 0.1
_MAX_REVALIDATION_MS = 3000


class _ReadProgress:
    def __init__(self, transport: type[PeerReadTransport]):
        self.transport = transport
        self.max_bytes_per_post = min(
            transport.max_bytes_per_post, transport.max_outstanding_bytes
        )
        self.outstanding: list[tuple[ReadBatch, int]] = []
        self.next_range = 0
        self.in_flight_bytes = 0
        self.poll_delay = _MIN_POLL_S
        self.post_status_unknown = False
        self.reason = ReadFailure.EXCEPTION

    def retire(self, read: AsyncRead, success: bool) -> None:
        outstanding = self.outstanding

        def batches_drained() -> bool:
            try:
                return all(batch.drained() for batch, _ in outstanding)
            except Exception:
                return False

        query = None if self.post_status_unknown else batches_drained
        drained = not read.submitted or (query is not None and query())
        read.complete(success, drained=drained, drain_query=query, reason=self.reason)


class RdmaReadSession:
    """Post reads for one owner and track their completion on the RDMA I/O thread."""

    def __init__(
        self,
        session: RemoteSession,
        plan: RangePlan,
        remote: PeerMemory,
        credential: bytes,
        transport: type[PeerReadTransport],
    ):
        self.session = session
        self.plan = plan
        self.remote = remote
        self.credential = credential
        self.transport = transport

    def run(
        self, read: AsyncRead, ready: Callable[[], bool], stop: threading.Event
    ) -> None:
        progress = _ReadProgress(self.transport)
        success = False
        try:
            if read.snapshot().terminal:
                return
            segments = self._prepare_ranges(read, progress)
            if not self._wait_for_step(read, ready, stop):
                progress.reason = ReadFailure.CANCELLED
                return
            # Prefix sums bound each post by range count and byte size.
            ends = np.r_[0, segments.sizes.cumsum()]
            while progress.next_range < len(segments.sizes) or progress.outstanding:
                if stop.is_set() or read.snapshot().terminal:
                    progress.reason = ReadFailure.CANCELLED
                    return
                if not self._post_available(read, stop, segments, ends, progress):
                    return
                if not self._poll_completions(read, stop, progress):
                    return
            success = True
        except Exception:
            logger.debug(
                "Peer L1 RDMA receive failed. request=%s",
                read.job.request_id,
                exc_info=True,
            )
        finally:
            progress.retire(read, success)

    def _prepare_ranges(self, read: AsyncRead, progress: _ReadProgress) -> ByteRanges:
        segments = self.plan.ranges(
            read.job.blocks,
            min(progress.transport.max_range_bytes, progress.max_bytes_per_post),
        )
        if not segments.sizes.size:
            raise ValueError("Peer L1 RDMA receive has no byte regions.")
        # Queueing can span an owner restart. Revalidate its epoch before
        # posting through a cached memory registration into our targets.
        timeout_ms = min(
            _MAX_REVALIDATION_MS, int((read.deadline - monotonic()) * 1000)
        )
        if timeout_ms <= 0:
            progress.reason = ReadFailure.DEADLINE_BEFORE_POST
            raise TimeoutError("Peer L1 lease expired before owner revalidation.")
        try:
            hello = fetch_descriptor(
                self.remote.endpoint,
                self.remote.epoch,
                credential=self.credential,
                timeout_ms=timeout_ms,
            )
        except ConnectionError:
            progress.reason = (
                ReadFailure.DEADLINE_BEFORE_POST
                if monotonic() >= read.deadline
                else ReadFailure.OWNER_CHANGED
            )
            raise
        if msgspec.json.decode(hello, type=PeerMemory) != self.remote:
            progress.reason = ReadFailure.OWNER_CHANGED
            raise ValueError("Peer L1 RDMA owner epoch or descriptor changed.")
        return segments

    @staticmethod
    def _wait_for_step(
        read: AsyncRead, ready: Callable[[], bool], stop: threading.Event
    ) -> bool:
        while not ready():
            if stop.is_set() or read.snapshot().terminal:
                return False
            stop.wait(_MAX_POLL_S)
        return True

    def _post_available(
        self,
        read: AsyncRead,
        stop: threading.Event,
        segments: ByteRanges,
        ends: np.ndarray,
        progress: _ReadProgress,
    ) -> bool:
        transport = progress.transport
        while (
            progress.next_range < len(segments.sizes)
            and len(progress.outstanding) < transport.max_outstanding_posts
        ):
            start = progress.next_range
            range_limit = start + transport.max_ranges_per_post
            byte_limit = ends[start] + progress.max_bytes_per_post
            end = min(range_limit, int(ends.searchsorted(byte_limit, side="right")) - 1)
            size = int(ends[end] - ends[start])
            if progress.in_flight_bytes + size > transport.max_outstanding_bytes:
                break
            batch = self.session.prepare(segments.slice(start, end))
            read.resources.append((self, batch))
            if stop.is_set():
                progress.reason = ReadFailure.CANCELLED
                return False
            if not read.begin(size):
                return False
            progress.outstanding.append((batch, size))
            # An exception can follow partial posting without a status.
            progress.post_status_unknown = True
            self.session.post(batch)
            progress.post_status_unknown = False
            progress.in_flight_bytes += size
            progress.next_range = end
        return True

    def _poll_completions(
        self, read: AsyncRead, stop: threading.Event, progress: _ReadProgress
    ) -> bool:
        pending = []
        for batch, size in progress.outstanding:
            state = batch.state()
            if state is ReadState.FAILED:
                progress.reason = ReadFailure.STATUS_FAILED
                return False
            if state is ReadState.SUCCEEDED:
                progress.in_flight_bytes -= size
            else:
                pending.append((batch, size))
        if len(pending) < len(progress.outstanding):
            progress.outstanding = pending
            read.resources[:] = [(self, batch) for batch, _ in pending]
            if not read.progress():
                return False
            progress.poll_delay = _MIN_POLL_S
        else:
            stop.wait(progress.poll_delay)
            progress.poll_delay = min(_MAX_POLL_S, progress.poll_delay * 2)
        return True


class RdmaReadMover:
    """Register the KV allocation at worker startup and submit reads on the I/O thread.

    Remote readers may still use the registration after shutdown.
    """

    def __init__(
        self,
        peer_config: PeerL1Config,
        storage: torch.UntypedStorage,
        local: PeerMemory,
    ):
        self.peer_config = peer_config
        self.local = local
        self.storage = storage
        transport = get_transport(peer_config.rdma_transport)
        if (
            min(
                transport.max_ranges_per_post,
                transport.max_range_bytes,
                transport.max_bytes_per_post,
                transport.max_outstanding_posts,
                transport.max_outstanding_bytes,
            )
            <= 0
        ):
            raise ValueError("Peer L1 RDMA transport limits must be positive.")
        self.transport = transport(storage, peer_config.host)
        # Keep published registrations even if initialization or shutdown fails.
        _PROCESS_LIFETIME.append(self)
        self.advertisement = self.transport.advertisement()
        self._sessions: dict[str, RdmaReadSession] = {}
        self._reads: dict[str, AsyncRead] = {}
        self._stop = threading.Event()
        self._work: queue.Queue[tuple[AsyncRead, Callable[[], bool]] | None] = (
            queue.Queue(maxsize=_WORK_QUEUE_SIZE)
        )
        self._thread = threading.Thread(target=self._run, daemon=True, name="peer-rdma")
        self._thread.start()

    def _session(self, remote: PeerMemory) -> RdmaReadSession:
        session = self._sessions.get(remote.endpoint)
        if session is None or session.remote.epoch != remote.epoch:
            if remote.rdma_transport != self.transport.name:
                raise ValueError(
                    "Peer L1 RDMA transport differs from the peer advertisement."
                )
            plan = RangePlan.pair(remote, self.local)
            session = RdmaReadSession(
                self.transport.open(remote.rdma),
                plan,
                remote,
                self.peer_config.credential,
                type(self.transport),
            )
            self._sessions[remote.endpoint] = session
        return session

    def submit(self, read: AsyncRead, ready: Callable[[], bool]) -> None:
        self._reads[read.read_id] = read
        try:
            self._work.put_nowait((read, ready))
        except queue.Full:
            read.cancel_unsubmitted(ReadFailure.QUEUE_FULL)

    def retire(self, read_id: str) -> None:
        self._reads.pop(read_id, None)

    def _run(self) -> None:
        torch.accelerator.set_device_index(self.storage.device)
        while True:
            if self._stop.is_set() and self._work.empty():
                return
            item = self._work.get()
            if item is None:
                return
            read, ready = item
            if self._stop.is_set():
                read.cancel_unsubmitted()
                continue
            if read.snapshot().terminal:
                continue
            try:
                if read.job.memory is None:
                    raise ValueError("Peer L1 RDMA receive lacks its owner descriptor.")
                session = self._session(read.job.memory)
                session.run(read, ready, self._stop)
            except Exception:
                read.complete(False, drained=not read.submitted)
                logger.debug(
                    "Peer L1 RDMA setup failed. request=%s",
                    read.job.request_id,
                    exc_info=True,
                )

    def close(self) -> None:
        self._stop.set()
        with suppress(queue.Full):
            self._work.put_nowait(None)
        # Posting to a failed queue pair can block inside the provider forever.
        self._thread.join(timeout=_CLOSE_TIMEOUT_S)
        self.transport.close()
