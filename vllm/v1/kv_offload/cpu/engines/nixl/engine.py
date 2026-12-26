# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL copy mechanism for the CPU offload worker.

Flow:
    submit -> plan into requests -> queue -> poster: fence, make_prepped_xfer,
                                           transfer, wait for the previous job
    done   -> poll check_xfer_state on the worker step -> finish | fail -> release

Ownership:
    types       public config and the agent handle
    planning    regions, prepped descriptor lists, addresses -> requests
    job         one transfer's state and its locked transitions
    posting     the thread that waits for the fence and posts requests
    engine      this module: the CopyEngine/CopyStream contract and completion
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import ComputeFence
from vllm.v1.kv_offload.cpu.engines.base import (
    CopyBatch,
    CopyEngine,
    CopyShutdownError,
    CopyStream,
)
from vllm.v1.kv_offload.cpu.engines.nixl.job import (
    Job,
)
from vllm.v1.kv_offload.cpu.engines.nixl.planning import RegionIndex, Request
from vllm.v1.kv_offload.cpu.engines.nixl.posting import Poster
from vllm.v1.kv_offload.cpu.engines.nixl.types import (
    NixlEngineConfig,
    PollableComputeFence,
)

logger = init_logger(__name__)

_SYNC_POLL_S = 1e-4


class _LatchedPollableFence:
    """Caches a True result from a shared prerecorded fence across jobs.

    A single engine owns one poster thread that drains jobs sequentially, so
    latching once the underlying fence reports ready avoids re-polling it on
    subsequent jobs that share the same prerecorded fence.
    """

    __slots__ = ("_pollable", "_ready")

    def __init__(self, pollable: PollableComputeFence):
        self._pollable = pollable
        self._ready = False

    def ready(self) -> bool:
        if not self._ready:
            self._ready = bool(self._pollable.ready())
        return self._ready


@dataclass(frozen=True, slots=True)
class _NixlFence(ComputeFence):
    """Compute fence wrapping the config callback's pollable fence."""

    owner: object
    pollable: _LatchedPollableFence


class NixlCopyStream(CopyStream):
    """One job; its engine posts it and `done()` polls it."""

    def __init__(self, engine: NixlCopyEngine):
        self._engine = engine
        self._fence: PollableComputeFence | None = None
        self._job: Job | None = None
        self._state: str | None = None

    def wait_for_compute(self, fence: ComputeFence | None = None) -> None:
        # Only keeps the fence; the posting thread waits for it.
        if fence is None:
            self._fence = self._engine.record_pollable_fence()
            return
        assert isinstance(fence, _NixlFence), (
            f"Expected a NIXL compute fence, got {type(fence).__name__}"
        )
        assert fence.owner is self._engine._fence_owner, (
            "NIXL compute fence belongs to a different engine"
        )
        self._fence = fence.pollable

    def make_compute_wait(self) -> None:
        # NIXL is not stream-ordered, so block until the transfer is terminal.
        # A failed transfer needs no wait and must not abort the step.
        try:
            self.synchronize()
        except RuntimeError:
            logger.debug("NIXL transfer failed before its compute wait", exc_info=True)

    def wait_for(self, previous: CopyStream) -> None:
        # The poster runs jobs one at a time; ordering across engines would be
        # silently dropped, so reject it rather than pretend it is honored.
        if (
            not isinstance(previous, NixlCopyStream)
            or previous._engine is not self._engine
        ):
            raise RuntimeError("NIXL streams only order within one engine")

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        previous = self._job
        if previous is not None:
            # The worker pools streams and only reuses one after reading its
            # completion, so a finished job can be discarded.
            if not previous.finished.is_set():
                raise RuntimeError("stream already in flight")
            self._job = None
            self._state = None
        assert self._fence is not None, "wait_for_compute must precede submit"
        self._job = Job(
            [] if num_ops == 0 else self._engine.plan(batch, num_ops),
            self._fence,
            time.monotonic(),
        )
        self._fence = None
        try:
            self._engine.enqueue(self._job)
        except BaseException:
            # Nothing was queued; finish the stream so abort()/done() are sane.
            self._job.finalize("ERR", RuntimeError("NIXL transfer aborted"))
            raise

    def abort(self) -> None:
        job = self._job
        if job is None:
            self._state = "ERR"
            return
        # The poster drains posted requests and releases their handles.
        job.request_abort()

    def done(self) -> bool:
        job = self._job
        if job is None:
            return self._finish_state()
        return self._engine.poll(job)

    def _finish_state(self) -> bool:
        if self._state == "ERR":
            raise RuntimeError("NIXL transfer failed")
        return True

    def synchronize(self) -> None:
        while not self.done():
            job = self._job
            if job is not None:
                # The poster sets the event; wait on it instead of spinning.
                job.finished.wait(_SYNC_POLL_S)

    def elapsed_seconds(self) -> float | None:
        job = self._job
        if job is None or not job.finished.is_set():
            return None
        return job.finished_at - (job.started_at or job.submitted_at)


class NixlCopyEngine(CopyEngine):
    """NIXL implementation of `CopyEngine` over one local agent and N regions."""

    def __init__(self, config: NixlEngineConfig, *, device_to_cpu: bool):
        self.config = config
        self.device_to_cpu = device_to_cpu
        self._index = RegionIndex(
            config.regions,
            config.agent,
            config.max_request_bytes,
            config.max_descriptors,
        )
        self._poster = Poster(config.agent, device_to_cpu, config.timeout_s)
        self._fence_owner = object()
        self._closed = False

    def plan(self, batch: CopyBatch, num_ops: int) -> list[Request]:
        if self._closed:
            raise CopyShutdownError("NIXL engine closed")
        return self._index.plan(batch, num_ops, self.device_to_cpu)

    def enqueue(self, job: Job) -> None:
        self._poster.enqueue(job)

    def record_pollable_fence(self) -> PollableComputeFence:
        fence = self.config.record_compute_fence()
        if not callable(getattr(fence, "ready", None)):
            raise TypeError(
                "NIXL expected a fence with callable ready(), "
                f"got {type(fence).__name__}"
            )
        return fence

    def record_compute_fence(self) -> ComputeFence:
        return _NixlFence(
            self._fence_owner, _LatchedPollableFence(self.record_pollable_fence())
        )

    def new_stream(self) -> CopyStream:
        return NixlCopyStream(self)

    def new_batch(self, num_ops: int) -> CopyBatch:
        return CopyBatch(
            src_ptrs=np.empty(num_ops, dtype=np.uint64),
            dst_ptrs=np.empty(num_ops, dtype=np.uint64),
            sizes=np.empty(num_ops, dtype=np.int64),
        )

    def close(self) -> None:
        self._closed = True
        self._poster.close()
        if not self._poster.release_resolved():
            raise CopyShutdownError("NIXL engine has unresolved transfers")
        self._index.close()

    def poll(self, job: Job) -> bool:
        """Return the job's completion; raise its failure once terminal."""
        state = job.snapshot()
        if state.fatal is not None:
            raise state.fatal
        if not state.finished:
            return False
        if state.result == "DONE":
            return True
        raise state.post_error or RuntimeError("NIXL transfer failed")
