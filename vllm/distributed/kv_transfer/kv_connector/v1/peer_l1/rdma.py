# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport-independent registered reads with explicit DMA ownership."""

import queue
import threading
from collections.abc import Callable
from contextlib import suppress
from time import monotonic

import msgspec
import torch

from vllm.logger import init_logger

from .async_load import AsyncRead
from .data import PeerMemory
from .native import description
from .ranges import RangePlan
from .registry import Domain
from .stats import PeerL1Stats
from .transport import ReadBatch, ReadState, RemoteSession, get_transport

logger = init_logger(__name__)
# Remote readers and unquiesced batches may outlive connector shutdown.
_PROCESS_LIFETIME: list[object] = []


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
    ):
        self.session = session
        self.plan = plan
        self.remote, self.credential = remote, credential
        self.max_ranges_per_post = max_ranges_per_post
        self.max_range_bytes = max_range_bytes

    def run(
        self, read: AsyncRead, ready: Callable[[], bool], stop: threading.Event
    ) -> None:
        """Run a receive to success or failure; may block in setup or provider calls.

        `ready` must query the last target-write fence without blocking. A
        partial post or timeout retains resources until DMA drain is proven.
        """
        batches: list[ReadBatch] = []
        unknown = False
        success = False
        reason = "exception"
        try:
            segments = self.plan.ranges(read.job.blocks, self.max_range_bytes)
            if not segments.sizes.size:
                raise ValueError("RDMA receive has no byte regions")
            # Queueing can span an owner restart. Revalidate its epoch before
            # posting through a cached memory registration into our targets.
            try:
                hello = description(
                    self.remote.endpoint, self.remote.epoch, credential=self.credential
                )
            except ConnectionError:
                reason = "owner_changed"
                raise
            if msgspec.json.decode(hello, type=PeerMemory) != self.remote:
                reason = "owner_changed"
                raise ValueError("RDMA owner epoch or description changed")
            while not ready():
                if stop.is_set() or monotonic() >= read.deadline:
                    reason = "cancelled" if stop.is_set() else "deadline_before_post"
                    return
                stop.wait(0.001)
            for begin in range(0, len(segments.sizes), self.max_ranges_per_post):
                ranges = segments.slice(begin, begin + self.max_ranges_per_post)
                batch = self.session.prepare(ranges)
                # Keep-alives only: the provider can retain descriptor/status
                # pointers after post() returns or raises.
                read.resources.append((self, batch))
                if stop.is_set():
                    reason = "cancelled"
                    return
                if not read.begin(int(ranges.sizes.sum())):
                    return
                batches.append(batch)
                # An exception may follow partial posting without returning a status.
                unknown = True
                self.session.post(batch)
                unknown = False
                while batch.state() is not ReadState.SUCCEEDED:
                    if batch.state() is ReadState.FAILED:
                        reason = "status_failed"
                        return
                    if stop.is_set() or monotonic() >= read.deadline:
                        reason = "cancelled" if stop.is_set() else "deadline_after_post"
                        return
                    stop.wait(0.001)
            success = monotonic() < read.deadline
        except Exception:
            logger.debug(
                "Peer RDMA receive failed request=%s",
                read.job.request_id,
                exc_info=True,
            )
        finally:
            query = (
                None if unknown else lambda: all(batch.quiesced() for batch in batches)
            )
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
        stats: PeerL1Stats,
    ):
        self.domain, self.local = domain, local
        self.storage, self.stats = storage, stats
        transport = get_transport(domain.rdma_transport)
        self.transport = transport(storage, domain.host)
        # Keep published registrations even if initialization or shutdown fails.
        _PROCESS_LIFETIME.append(self)
        self.advertisement = self.transport.advertisement()
        self._sessions: dict[tuple[str, int], RdmaReadSession] = {}
        self._reads: dict[str, AsyncRead] = {}
        self._stop = threading.Event()
        self._work: queue.Queue[tuple[AsyncRead, Callable[[], bool]] | None] = (
            queue.Queue(maxsize=128)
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
            )
        return self._sessions[key]

    def submit(self, read: AsyncRead, ready: Callable[[], bool]) -> None:
        """Queue without waiting; retain read resources until receive retirement."""
        self._reads[read.identity] = read
        try:
            self._work.put_nowait((read, ready))
        except queue.Full:
            read.cancel_unsubmitted("queue_full")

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
            if read.snapshot()[0]:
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
        self._thread.join(timeout=0.1)
        self.transport.close()
