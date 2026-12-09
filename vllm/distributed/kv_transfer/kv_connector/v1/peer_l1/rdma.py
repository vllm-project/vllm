# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport-independent registered reads with explicit DMA ownership."""

import queue
import threading
from collections.abc import Callable
from contextlib import suppress

import msgspec
import numpy as np
import torch

from vllm.logger import init_logger

from .async_load import AsyncRead, ReadFailure
from .data import PeerMemory
from .native import description
from .ranges import RangePlan
from .registry import Domain
from .transport import ReadBatch, ReadState, RemoteSession, get_transport

logger = init_logger(__name__)
# Remote readers and unquiesced batches may outlive connector shutdown.
_PROCESS_LIFETIME: list[object] = []


# Poll promptly after a batch makes progress.
_MIN_POLL_S = 0.00005
# Bound the delay checking target fences and outstanding batches.
_MAX_POLL_S = 0.001
# Bound the number of model-thread reads awaiting submission.
_WORK_QUEUE_SIZE = 128
# Bound shutdown when a provider call stalls.
_CLOSE_TIMEOUT_S = 0.1


class RdmaReadSession:
    """Execute one owner's reads on the worker process's RDMA I/O thread.

    Revalidate the owner epoch, wait for target writes, then post within the
    grant budget. Completion and DMA drain are reported separately.
    """

    def __init__(
        self,
        session: RemoteSession,
        plan: RangePlan,
        remote: PeerMemory,
        credential: bytes,
        *,
        max_ranges_per_post: int,
        max_range_bytes: int,
        max_bytes_per_post: int,
        max_outstanding_posts: int,
        max_outstanding_bytes: int,
    ):
        self.session = session
        self.plan = plan
        self.remote, self.credential = remote, credential
        self.max_ranges_per_post = max_ranges_per_post
        self.max_range_bytes = max_range_bytes
        self.max_bytes_per_post = min(max_bytes_per_post, max_outstanding_bytes)
        self.max_outstanding_posts = max_outstanding_posts
        self.max_outstanding_bytes = max_outstanding_bytes
        if (
            min(
                max_ranges_per_post,
                max_range_bytes,
                self.max_bytes_per_post,
                max_outstanding_posts,
            )
            <= 0
        ):
            raise ValueError("Peer RDMA transport limits must be positive")

    def run(
        self, read: AsyncRead, ready: Callable[[], bool], stop: threading.Event
    ) -> None:
        """Run a receive to success or failure; may block in setup or provider calls.

        `ready` must query the last target-write fence without blocking. A
        partial post or timeout retains resources until DMA drain is proven.
        """
        outstanding: list[tuple[ReadBatch, int]] = []
        unknown = False
        success = False
        reason = ReadFailure.EXCEPTION
        try:
            if read.snapshot().terminal:
                return
            segments = self.plan.ranges(
                read.job.blocks, min(self.max_range_bytes, self.max_bytes_per_post)
            )
            if not segments.sizes.size:
                raise ValueError("RDMA receive has no byte regions")
            # Queueing can span an owner restart. Revalidate its epoch before
            # posting through a cached memory registration into our targets.
            try:
                hello = description(
                    self.remote.endpoint, self.remote.epoch, credential=self.credential
                )
            except ConnectionError:
                reason = ReadFailure.OWNER_CHANGED
                raise
            if msgspec.json.decode(hello, type=PeerMemory) != self.remote:
                reason = ReadFailure.OWNER_CHANGED
                raise ValueError("RDMA owner epoch or description changed")
            while not ready():
                if stop.is_set() or read.snapshot().terminal:
                    reason = ReadFailure.CANCELLED
                    return
                stop.wait(_MAX_POLL_S)

            # Prefix sums allow both provider caps to bound a batch without
            # walking the ranges again when polling outstanding statuses.
            ends = np.r_[0, segments.sizes.cumsum()]
            start, in_flight = 0, 0
            poll_delay = _MIN_POLL_S
            while start < len(segments.sizes) or outstanding:
                if stop.is_set() or read.snapshot().terminal:
                    reason = ReadFailure.CANCELLED
                    return
                while (
                    start < len(segments.sizes)
                    and len(outstanding) < self.max_outstanding_posts
                ):
                    end = min(
                        start + self.max_ranges_per_post,
                        int(
                            ends.searchsorted(
                                ends[start] + self.max_bytes_per_post, side="right"
                            )
                        )
                        - 1,
                    )
                    size = int(ends[end] - ends[start])
                    if in_flight + size > self.max_outstanding_bytes:
                        break
                    batch = self.session.prepare(segments.slice(start, end))
                    read.resources.append((self, batch))
                    if stop.is_set():
                        reason = ReadFailure.CANCELLED
                        return
                    if not read.begin(size):
                        return
                    outstanding.append((batch, size))
                    # An exception can follow partial posting without a status.
                    unknown = True
                    self.session.post(batch)
                    unknown = False
                    in_flight += size
                    start = end

                pending = []
                for batch, size in outstanding:
                    state = batch.state()
                    if state is ReadState.FAILED:
                        reason = ReadFailure.STATUS_FAILED
                        return
                    if state is ReadState.SUCCEEDED:
                        in_flight -= size
                    else:
                        pending.append((batch, size))
                if len(pending) < len(outstanding):
                    outstanding = pending
                    read.resources[:] = [(self, batch) for batch, _ in pending]
                    if not read.progress():
                        return
                    poll_delay = _MIN_POLL_S
                else:
                    stop.wait(poll_delay)
                    poll_delay = min(_MAX_POLL_S, poll_delay * 2)
            success = True
        except Exception:
            logger.debug(
                "Peer RDMA receive failed request=%s",
                read.job.request_id,
                exc_info=True,
            )
        finally:

            def quiesced() -> bool:
                try:
                    return all(batch.quiesced() for batch, _ in outstanding)
                except Exception:
                    return False

            query = None if unknown else quiesced
            drained = not read.submitted or (query is not None and query())
            read.complete(success, drained=drained, drain_query=query, reason=reason)


class RdmaReadMover:
    """Register worker KV storage and serialize reads on a dedicated I/O thread.

    Model-thread submit/retire hooks manage keep-alives; published registrations
    and backing storage remain owned until process exit for unilateral reads.
    """

    def __init__(
        self,
        domain: Domain,
        storage: torch.UntypedStorage,
        local: PeerMemory,
    ):
        self.domain, self.local = domain, local
        self.storage = storage
        transport = get_transport(domain.rdma_transport)
        self.transport = transport(storage, domain.host)
        # Keep published registrations even if initialization or shutdown fails.
        _PROCESS_LIFETIME.append(self)
        self.advertisement = self.transport.advertisement()
        self._sessions: dict[tuple[str, int], RdmaReadSession] = {}
        self._reads: dict[str, AsyncRead] = {}
        self._stop = threading.Event()
        self._work: queue.Queue[tuple[AsyncRead, Callable[[], bool]] | None] = (
            queue.Queue(maxsize=_WORK_QUEUE_SIZE)
        )
        self._thread = threading.Thread(target=self._run, daemon=True, name="peer-rdma")
        self._thread.start()

    def _session(self, remote: PeerMemory) -> RdmaReadSession:
        key = remote.endpoint, remote.epoch
        if key not in self._sessions:
            if remote.rdma_transport != self.transport.name:
                raise ValueError("RDMA transport differs from the peer advertisement")
            plan = RangePlan.pair(remote, self.local)
            self._sessions[key] = RdmaReadSession(
                self.transport.open(remote.rdma),
                plan,
                remote,
                self.domain.credential,
                max_ranges_per_post=self.transport.max_ranges_per_post,
                max_range_bytes=self.transport.max_range_bytes,
                max_bytes_per_post=self.transport.max_bytes_per_post,
                max_outstanding_posts=self.transport.max_outstanding_posts,
                max_outstanding_bytes=self.transport.max_outstanding_bytes,
            )
        return self._sessions[key]

    def submit(self, read: AsyncRead, ready: Callable[[], bool]) -> None:
        """Queue without waiting; retain read resources until receive retirement."""
        self._reads[read.identity] = read
        try:
            self._work.put_nowait((read, ready))
        except queue.Full:
            read.cancel_unsubmitted(ReadFailure.QUEUE_FULL)

    def retire(self, identity: str) -> None:
        """Drop a read keep-alive only after the caller has proved DMA is drained."""
        self._reads.pop(identity, None)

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
                    raise ValueError("RDMA receive lacks its owner descriptor")
                session = self._session(read.job.memory)
                session.run(read, ready, self._stop)
            except Exception:
                read.complete(False, drained=not read.submitted)
                logger.debug(
                    "Peer RDMA setup failed request=%s",
                    read.job.request_id,
                    exc_info=True,
                )

    def close(self) -> None:
        """Bound the join; retain published memory and possibly active reads."""
        self._stop.set()
        with suppress(queue.Full):
            self._work.put_nowait(None)
        # Posting to a failed queue pair can block inside the provider forever.
        # Bound the join; process-lifetime ownership keeps DMA memory valid.
        self._thread.join(timeout=_CLOSE_TIMEOUT_S)
        self.transport.close()
