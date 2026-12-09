# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track asynchronous KV reads and report their results to the scheduler."""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import init_logger

from .data import CopyJob, PeerWorkerMetadata
from .session import Grant
from .stats import PeerL1Stats, ReadFailure

if TYPE_CHECKING:
    from .rdma import RdmaReadSession
    from .transport import ReadBatch

logger = init_logger(__name__)


_FAILURE_LOG_INTERVAL_S = 60


_LOCAL_FAILURES = {
    ReadFailure.QUEUE_FULL,
    ReadFailure.CANCELLED,
    ReadFailure.DEADLINE_BEFORE_POST,
}


class ReadStatus(NamedTuple):
    terminal: bool
    failed: bool
    drained: bool


@dataclass
class AsyncRead:
    """The model and RDMA threads share submission and completion state under the same
    lock.
    """

    job: CopyJob
    deadline: float
    timeout_s: float
    lease_cutoff: float = field(init=False)
    submitted: bool = False
    terminal: bool = False
    failed: bool = False
    drained: bool = False
    reported: bool = False
    request_finished: bool = False
    quarantined: bool = False
    released: bool = False
    num_bytes: int = 0
    failure_reason: ReadFailure | None = None
    resources: list[tuple["RdmaReadSession", "ReadBatch"]] = field(default_factory=list)
    drain_query: Callable[[], bool] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.lease_cutoff = self.deadline

    @property
    def read_id(self) -> str:
        grant = self.job.grant
        return f"{grant.endpoint}/{grant.epoch}/{grant.reader}/{grant.sequence}"

    def begin(self, num_bytes: int = 0) -> bool:
        """Record that the provider may post DMA before calling it.

        Return false if the read has already finished or timed out.
        """
        with self._lock:
            if self.terminal:
                return False
            now = monotonic()
            if now >= self.deadline:
                self._fail_deadline()
                self.drained = not self.submitted
                return False
            if not self.submitted:
                self.deadline = min(self.deadline, now + self.timeout_s)
            self.submitted = True
            self.num_bytes += num_bytes
            return True

    def progress(self) -> bool:
        with self._lock:
            if self.terminal:
                return False
            now = monotonic()
            if now >= self.deadline:
                self._fail_deadline()
                return False
            self.deadline = min(self.lease_cutoff, now + self.timeout_s)
            return True

    def complete(
        self,
        success: bool,
        *,
        drained: bool,
        drain_query: Callable[[], bool] | None = None,
        reason: ReadFailure = ReadFailure.EXCEPTION,
    ) -> None:
        with self._lock:
            if not self.failed:
                if not success:
                    self.failed = True
                    self.failure_reason = reason
                elif monotonic() >= self.deadline:
                    self._fail_deadline()
            self.terminal = True
            self.drained |= drained or not self.submitted
            self.drain_query = drain_query

    def _fail_deadline(self) -> None:
        self.terminal = self.failed = True
        self.failure_reason = (
            ReadFailure.DEADLINE_AFTER_POST
            if self.submitted
            else ReadFailure.DEADLINE_BEFORE_POST
        )

    def cancel_unsubmitted(self, reason: ReadFailure = ReadFailure.CANCELLED) -> None:
        with self._lock:
            if not self.submitted and not self.terminal:
                self.terminal = self.failed = self.drained = True
                self.failure_reason = reason

    def snapshot(self) -> ReadStatus:
        with self._lock:
            if not self.terminal and monotonic() >= self.deadline:
                self._fail_deadline()
                self.drained = not self.submitted
            if self.terminal and not self.drained and self.drain_query is not None:
                try:
                    self.drained = self.drain_query()
                except Exception:
                    self.drained = False
            return ReadStatus(self.terminal, self.failed, self.drained)


class AsyncReceives:
    """Hold finished read resources on the model thread until DMA drains."""

    def __init__(
        self,
        release: Callable[[Grant, bool], None],
        stats: PeerL1Stats | None = None,
        retire: Callable[[str], None] | None = None,
    ):
        self.release = release
        self.reads: dict[str, AsyncRead] = {}
        self.quarantined: dict[str, tuple[int, ...]] = {}
        self.drained: set[str] = set()
        self.failed_peers: set[str] = set()
        self.successful_peers: dict[str, float] = {}
        self.stats = stats
        self.retire = retire
        self._failure_logs: dict[tuple[str, str], float] = {}

    def add(self, job: CopyJob, timeout: float) -> AsyncRead:
        grant = job.grant
        if grant.lease_s is None or not job.request_id:
            raise ValueError(
                "Peer L1 async reads require a request ID and a leased grant."
            )
        # Queueing and setup consume the lease. The transfer timeout starts
        # at the first possible post and cannot extend that lease.
        read = AsyncRead(
            job=job,
            deadline=grant.acquired_before + grant.lease_s / 2,
            timeout_s=timeout,
        )
        if read.read_id in self.reads:
            raise ValueError("Peer L1 already has an active receive for this grant.")
        if any(
            r.job.request_id == job.request_id and not r.reported
            for r in self.reads.values()
        ):
            raise ValueError("Peer L1 already has an active receive for this request.")
        self.reads[read.read_id] = read
        return read

    def poll(
        self, finished: set[str] | frozenset[str] = frozenset()
    ) -> KVConnectorTransferResults:
        """Report each receive once and quarantine failed targets until DMA drains."""
        result = KVConnectorTransferResults()
        for read_id, read in list(self.reads.items()):
            if read.job.request_id in finished:
                read.request_finished = True
                read.cancel_unsubmitted()
            terminal, failed, drained = read.snapshot()
            if not terminal:
                continue
            if not read.reported:
                self._report(result, read_id, read, failed, drained)
            if drained:
                self._retire(read_id, read, failed)
        return result

    def _report(
        self,
        result: KVConnectorTransferResults,
        read_id: str,
        read: AsyncRead,
        failed: bool,
        drained: bool,
    ) -> None:
        result.finished_recving.add(read.job.request_id)
        if failed:
            result.failed_recving.add(read.job.request_id)
            reason = read.failure_reason or ReadFailure.EXCEPTION
            if reason not in _LOCAL_FAILURES:
                self.failed_peers.add(read.job.grant.endpoint)
            key = read.job.grant.endpoint, reason
            now = monotonic()
            if (
                now - self._failure_logs.get(key, float("-inf"))
                >= _FAILURE_LOG_INTERVAL_S
            ):
                logger.info(
                    "Peer L1 will recompute the request after an RDMA receive "
                    "failure. owner=%s reason=%s",
                    *key,
                )
                self._failure_logs[key] = now
        else:
            endpoint = read.job.grant.endpoint
            self.successful_peers[endpoint] = max(
                self.successful_peers.get(endpoint, float("-inf")),
                read.job.grant.acquired_before,
            )
        if self.stats is not None:
            self.stats.inc("worker_rdma_reads", int(read.submitted))
            role = read.job.memory.role if read.job.memory is not None else "full"
            self.stats.inc(
                "worker_copy_bytes",
                read.num_bytes,
                transport="rdma",
                owner_role=role,
            )
            if failed:
                self.stats.inc("worker_rdma_failures", reason=reason, owner_role=role)
        if not drained:
            self.quarantined[read_id] = tuple(
                sorted({target for _, _, target in read.job.blocks})
            )
            read.quarantined = True
        read.reported = True

    def _retire(self, read_id: str, read: AsyncRead, failed: bool) -> None:
        if not read.released:
            self.release(read.job.grant, not (failed or read.request_finished))
            read.released = True
        if read.quarantined:
            self.drained.add(read_id)
        if self.retire is not None:
            self.retire(read_id)
        del self.reads[read_id]

    def metadata(self, step: int) -> PeerWorkerMetadata:
        result = PeerWorkerMetadata(
            completed_step=step,
            quarantined=self.quarantined,
            drained=self.drained,
            failed_peers=self.failed_peers,
            successful_peers=self.successful_peers,
        )
        self.quarantined, self.drained, self.failed_peers = {}, set(), set()
        self.successful_peers = {}
        return result
