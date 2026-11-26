# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The posting thread.

One thread per engine waits for each job's compute fence, posts its requests
with `make_prepped_xfer`/`transfer`, and starts the next job only after the
previous one is terminal. Completion itself is polled by the worker's step
thread, not here. A failure that may leave a request in flight stops the
engine and fails every queued job.
"""

from __future__ import annotations

import logging
import threading
import time

from vllm.v1.kv_offload.cpu.engines.nixl.job import TERMINAL_STATES, _Job
from vllm.v1.kv_offload.cpu.engines.nixl.planning import _Request
from vllm.v1.kv_offload.cpu.engines.nixl.types import NixlAgent

logger = logging.getLogger(__name__)

_FENCE_POLL_S = 1e-4


class Poster:
    """Runs jobs one at a time on one thread."""

    def __init__(self, agent: NixlAgent, device_to_cpu: bool, timeout_s: float):
        self._agent = agent
        self._device_to_cpu = device_to_cpu
        self._timeout_s = timeout_s
        self._queue: list[_Job] = []
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._dead: BaseException | None = None

    def enqueue(self, job: _Job) -> None:
        with self._cond:
            if self._dead is not None:
                raise self._dead
            self._queue.append(job)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._post_loop, name="vllm-nixl-post", daemon=True
                )
                self._thread.start()
            self._cond.notify_all()

    def stop(self, error: BaseException) -> None:
        """Stop posting and fail every queued or later job."""
        with self._cond:
            self._dead = error
            queued = self._queue
            self._queue = []
            self._cond.notify_all()
        for job in queued:
            job.fail(error)

    def _post_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    if self._dead is not None:
                        return
                    self._cond.wait()
                job = self._queue.pop(0)
            if self._dead is not None:
                job.fail(self._dead)
                continue
            try:
                self._post_job(job)
                # The handler orders transfers per direction: the worker's
                # `poll` on the step thread marks this job terminal before the
                # next one is posted.
                job.finished.wait()
            except BaseException as e:  # noqa: BLE001 - the thread must not die
                logger.exception("NIXL posting thread failed")
                job.fail(e)
                self.stop(e)

    def _post_job(self, job: _Job) -> None:
        deadline = job.submitted_at + self._timeout_s
        while not job.fence.ready():
            if time.monotonic() > deadline:
                error = TimeoutError("compute fence did not complete")
                job.fail(error)
                self.stop(error)
                return
            time.sleep(_FENCE_POLL_S)

        job.mark_started()
        try:
            for request in job.requests:
                outcome = self._post(request, job)
                if outcome is None:
                    return
                if outcome == "ERR":
                    break
        finally:
            job.mark_posted()

    def _post(self, request: _Request, job: _Job) -> str | None:
        try:
            with self._agent.lock:
                handle = self._agent.agent.make_prepped_xfer(
                    "WRITE" if self._device_to_cpu else "READ",
                    request.local.handle,
                    request.local_ids,
                    request.remote.handle,
                    request.remote_ids,
                )
        except Exception as e:
            logger.exception("NIXL transfer setup failed")
            job.set_post_error(RuntimeError(f"NIXL transfer setup failed: {e}"))
            return "ERR"

        index = job.add_handle(handle)
        try:
            with self._agent.lock:
                state = self._agent.agent.transfer(handle)
        except Exception as e:
            # The request may have been posted; its state is unknown.
            error = TimeoutError(f"NIXL post state is unknown: {e}")
            job.fail(error)
            self.stop(error)
            return None
        if state == "ERR":
            job.set_post_error(RuntimeError("NIXL request posted with ERR"))
        if state in TERMINAL_STATES:
            job.set_handle_state(index, state)
        return state
