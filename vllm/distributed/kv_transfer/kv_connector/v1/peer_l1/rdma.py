# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read registered peer KV memory on the worker I/O thread."""

import queue
import threading
from collections.abc import Callable
from contextlib import suppress

import msgspec
import numpy as np
import torch

from vllm.logger import init_logger

from .async_load import AsyncRead
from .data import PeerMemory
from .native import fetch_descriptor
from .ranges import RangePlan
from .registry import PeerL1Config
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
        transport = self.transport
        max_bytes_per_post = min(
            transport.max_bytes_per_post, transport.max_outstanding_bytes
        )
        outstanding: list[tuple[ReadBatch, int]] = []
        unknown = False
        success = False
        reason = ReadFailure.EXCEPTION
        try:
            if read.snapshot().terminal:
                return
            segments = self.plan.ranges(
                read.job.blocks, min(transport.max_range_bytes, max_bytes_per_post)
            )
            if not segments.sizes.size:
                raise ValueError("peer L1: RDMA receive has no byte regions")
            # Queueing can span an owner restart. Revalidate its epoch before
            # posting through a cached memory registration into our targets.
            try:
                hello = fetch_descriptor(
                    self.remote.endpoint, self.remote.epoch, credential=self.credential
                )
            except ConnectionError:
                reason = ReadFailure.OWNER_CHANGED
                raise
            if msgspec.json.decode(hello, type=PeerMemory) != self.remote:
                reason = ReadFailure.OWNER_CHANGED
                raise ValueError("peer L1: RDMA owner epoch or description changed")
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
                    and len(outstanding) < transport.max_outstanding_posts
                ):
                    end = min(
                        start + transport.max_ranges_per_post,
                        int(
                            ends.searchsorted(
                                ends[start] + max_bytes_per_post, side="right"
                            )
                        )
                        - 1,
                    )
                    size = int(ends[end] - ends[start])
                    if in_flight + size > transport.max_outstanding_bytes:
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
                "peer L1: RDMA receive failed request=%s",
                read.job.request_id,
                exc_info=True,
            )
        finally:

            def batches_drained() -> bool:
                try:
                    return all(batch.drained() for batch, _ in outstanding)
                except Exception:
                    return False

            query = None if unknown else batches_drained
            drained = not read.submitted or (query is not None and query())
            read.complete(success, drained=drained, drain_query=query, reason=reason)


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
            raise ValueError("peer L1: RDMA transport limits must be positive")
        self.transport = transport(storage, peer_config.host)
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
                raise ValueError(
                    "peer L1: RDMA transport differs from the peer advertisement"
                )
            plan = RangePlan.pair(remote, self.local)
            self._sessions[key] = RdmaReadSession(
                self.transport.open(remote.rdma),
                plan,
                remote,
                self.peer_config.credential,
                type(self.transport),
            )
        return self._sessions[key]

    def submit(self, read: AsyncRead, ready: Callable[[], bool]) -> None:
        self._reads[read.identity] = read
        try:
            self._work.put_nowait((read, ready))
        except queue.Full:
            read.cancel_unsubmitted(ReadFailure.QUEUE_FULL)

    def retire(self, identity: str) -> None:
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
                    raise ValueError("peer L1: RDMA receive lacks its owner descriptor")
                session = self._session(read.job.memory)
                session.run(read, ready, self._stop)
            except Exception:
                read.complete(False, drained=not read.submitted)
                logger.debug(
                    "peer L1: RDMA setup failed request=%s",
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
