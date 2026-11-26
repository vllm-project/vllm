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

import contextlib
import logging
import time
from typing import Any

import numpy as np

from vllm.v1.kv_offload.cpu.engines.base import (
    CopyBatch,
    CopyEngine,
    CopyStream,
)
from vllm.v1.kv_offload.cpu.engines.nixl.job import (
    IN_PROGRESS_STATES,
    TERMINAL_STATES,
    _Job,
)
from vllm.v1.kv_offload.cpu.engines.nixl.planning import RegionIndex, _Request
from vllm.v1.kv_offload.cpu.engines.nixl.posting import Poster
from vllm.v1.kv_offload.cpu.engines.nixl.types import (
    ComputeFence,
    NixlEngineConfig,
)

logger = logging.getLogger(__name__)

_SYNC_POLL_S = 1e-4


class NixlCopyStream(CopyStream):
    """One job; its engine posts it and `done()` polls it."""

    def __init__(self, engine: NixlCopyEngine):
        self._engine = engine
        self._fence: ComputeFence | None = None
        self._job: _Job | None = None
        self._state: str | None = None

    def wait_for_compute(self) -> None:
        # Only records the fence; the posting thread waits for it.
        self._fence = self._engine.config.record_compute_fence()

    def wait_for(self, previous: CopyStream) -> None:
        # Jobs are posted and completed one at a time; the next one starts
        # only after the previous one is terminal.
        pass

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        previous = self._job
        if previous is not None:
            # The worker pools streams and only reuses one after reading its
            # completion, so a finished job can be discarded.
            if not previous.finished.is_set():
                raise RuntimeError("stream already in flight")
            self._job = None
            self._state = None
        if num_ops == 0:
            self._state = "DONE"
            return
        assert self._fence is not None, "wait_for_compute must precede submit"
        self._job = _Job(
            self._engine.plan(batch, num_ops),
            self._fence,
            time.monotonic(),
        )
        self._engine.enqueue(self._job)

    def abort(self) -> None:
        job = self._job
        if job is None:
            self._state = "ERR"
            return
        # The request may have been posted; keep its handles alive.
        job.abort()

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
            time.sleep(_SYNC_POLL_S)

    def elapsed_seconds(self) -> float:
        job = self._job
        if job is None:
            return 0.0
        assert job.finished.is_set(), "transfer not completed"
        return job.finished_at - job.started_at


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

    def plan(self, batch: CopyBatch, num_ops: int) -> list[_Request]:
        return self._index.plan(batch, num_ops, self.device_to_cpu)

    def build_requests(self, batch: CopyBatch, num_ops: int) -> list[_Request]:
        """Alias of `plan`; kept for tests and the benchmark."""
        return self.plan(batch, num_ops)

    def enqueue(self, job: _Job) -> None:
        self._poster.enqueue(job)

    def new_stream(self) -> CopyStream:
        return NixlCopyStream(self)

    def new_batch(self, num_ops: int) -> CopyBatch:
        return CopyBatch(
            src_ptrs=np.empty(num_ops, dtype=np.uint64),
            dst_ptrs=np.empty(num_ops, dtype=np.uint64),
            sizes=np.empty(num_ops, dtype=np.int64),
        )

    def poll(self, job: _Job) -> bool:
        """Poll a job's requests; raise on failure once every request is terminal."""
        state = job.snapshot()
        if state.fatal is not None:
            raise state.fatal
        if state.finished:
            return self._finish(job)
        if not state.posted:
            return False
        if not state.handles:
            if state.post_error is not None:
                raise self._finish_failed(job, state.post_error)
            return False

        failed = False
        pending = False
        updated: list[tuple[Any, float, str]] = []
        agent = self.config.agent
        for handle, posted_at, handle_state in state.handles:
            if handle_state in TERMINAL_STATES:
                failed = failed or handle_state == "ERR"
                updated.append((handle, posted_at, handle_state))
                continue
            try:
                with agent.lock:
                    current = agent.agent.check_xfer_state(handle)
            except Exception as e:
                error = TimeoutError(f"NIXL transfer state is unknown: {e}")
                self._stop(job, error)
                raise error from e
            if current == "DONE":
                updated.append((handle, posted_at, current))
            elif current == "ERR":
                failed = True
                updated.append((handle, posted_at, current))
            elif current in IN_PROGRESS_STATES:
                if time.monotonic() - posted_at > self.config.timeout_s:
                    error = TimeoutError("NIXL transfer did not finish in time")
                    self._stop(job, error)
                    raise error
                pending = True
                updated.append((handle, posted_at, current))
            else:
                # An unrecognized state may still land; stop rather than reuse
                # buffers, but do not wait for the full timeout first.
                error = TimeoutError(f"NIXL transfer state is unknown: {current}")
                self._stop(job, error)
                raise error
        job.replace_handles(updated)
        if pending:
            return False
        if failed or state.post_error is not None:
            raise self._finish_failed(
                job, state.post_error or RuntimeError("NIXL transfer failed")
            )
        return self._finish(job)

    def _stop(self, job: _Job, error: BaseException) -> None:
        job.fail(error)
        self._poster.stop(error)

    def _finish(self, job: _Job) -> bool:
        with job.lock:
            if job.finished.is_set():
                if job.fatal is not None:
                    raise job.fatal
                if job.result != "DONE":
                    raise job.post_error or RuntimeError("NIXL transfer failed")
                return True
            job.result = "DONE"
            job.finished_at = time.monotonic()
            job.finished.set()
        self._release(job)
        return True

    def _finish_failed(self, job: _Job, error: RuntimeError) -> RuntimeError:
        with job.lock:
            job.result = "ERR"
            job.post_error = error
            job.finished_at = time.monotonic()
            job.finished.set()
        self._release(job)
        return error

    def _release(self, job: _Job) -> None:
        with job.lock:
            handles = [handle for handle, _, _ in job.handles]
        for handle in handles:
            with contextlib.suppress(Exception), self.config.agent.lock:
                self.config.agent.agent.release_xfer_handle(handle)
