# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The posting thread.

One thread per engine waits for each job's compute fence, posts its requests
with `make_prepped_xfer`/`transfer`, polls them to a terminal state, releases
their handles and only then posts the next job. Completion is therefore owned
here, not by the worker's step thread, so a stream can be synchronized without
polling its predecessors and a queued job is never posted after it was aborted.
"""

from __future__ import annotations

import logging
import threading
import time

from vllm.v1.kv_offload.cpu.engines.nixl.job import (
    IN_PROGRESS_STATES,
    TERMINAL_STATES,
    _Job,
)
from vllm.v1.kv_offload.cpu.engines.nixl.planning import _Request
from vllm.v1.kv_offload.cpu.engines.nixl.types import NixlAgent

logger = logging.getLogger(__name__)

_FENCE_POLL_S = 1e-4
_COMPLETION_POLL_S = 1e-4
_CLOSE_JOIN_TIMEOUT_S = 5.0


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

    def close(self) -> None:
        """Stop the posting thread and join it."""
        self.stop(RuntimeError("NIXL engine closed"))
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(_CLOSE_JOIN_TIMEOUT_S)
            if thread.is_alive():
                raise RuntimeError("NIXL posting thread did not stop")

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
                if job.aborted():
                    job.finalize("ERR", RuntimeError("NIXL transfer aborted"))
                    continue
                if self._post_job(job):
                    self._complete_job(job)
            except BaseException as e:  # noqa: BLE001 - the thread must not die
                logger.exception("NIXL posting thread failed")
                self.stop(e)
                job.fail(e)

    def _post_job(self, job: _Job) -> bool:
        """Post the job's requests. False when a fatal error stopped the engine."""
        deadline = time.monotonic() + self._timeout_s
        while not job.fence.ready():
            if time.monotonic() > deadline:
                error = TimeoutError("compute fence did not complete")
                self.stop(error)
                job.fail(error)
                return False
            time.sleep(_FENCE_POLL_S)

        if job.aborted():
            job.finalize("ERR", RuntimeError("NIXL transfer aborted"))
            return False
        job.mark_started()
        try:
            for request in job.requests:
                if job.aborted():
                    break
                outcome = self._post(request, job)
                if outcome is None:
                    return False
                if outcome == "ERR":
                    break
        finally:
            job.mark_posted()
        return True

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
            self.stop(error)
            job.fail(error)
            return None
        if state == "ERR":
            job.set_post_error(RuntimeError("NIXL request posted with ERR"))
        if state in TERMINAL_STATES:
            job.set_handle_state(index, state)
        return state

    def _complete_job(self, job: _Job) -> None:
        """Poll the job's requests to a terminal state, then release them."""
        failed = False
        while True:
            with job.lock:
                handles = list(job.handles)
                post_error = job.post_error
            if not handles:
                error = post_error
                if failed and error is None:
                    error = RuntimeError("NIXL transfer failed")
                self._finish(job, error)
                return
            pending = False
            for index, (handle, posted_at, state) in enumerate(handles):
                if state in TERMINAL_STATES:
                    failed = failed or state == "ERR"
                    continue
                try:
                    with self._agent.lock:
                        current = self._agent.agent.check_xfer_state(handle)
                except Exception as e:
                    fatal = TimeoutError(f"NIXL transfer state is unknown: {e}")
                    self.stop(fatal)
                    job.fail(fatal)
                    return
                if current == "DONE":
                    job.set_handle_state(index, current)
                elif current == "ERR":
                    failed = True
                    job.set_handle_state(index, current)
                elif current in IN_PROGRESS_STATES:
                    if time.monotonic() - posted_at > self._timeout_s:
                        fatal = TimeoutError("NIXL transfer did not finish in time")
                        self.stop(fatal)
                        job.fail(fatal)
                        return
                    pending = True
                else:
                    # An unrecognized state may still land; stop rather than
                    # reuse buffers, but do not wait for the full timeout first.
                    fatal = TimeoutError(f"NIXL transfer state is unknown: {current}")
                    self.stop(fatal)
                    job.fail(fatal)
                    return
            if pending:
                time.sleep(_COMPLETION_POLL_S)
                continue
            error = None
            if job.aborted():
                error = RuntimeError("NIXL transfer aborted")
            elif failed or post_error is not None:
                error = post_error or RuntimeError("NIXL transfer failed")
            self._finish(job, error)
            return

    def _finish(self, job: _Job, error: RuntimeError | None) -> None:
        self._release(job)
        job.finalize("ERR" if error is not None else "DONE", error)

    def _release(self, job: _Job) -> None:
        with job.lock:
            handles = [handle for handle, _, _ in job.handles]
        for handle in handles:
            try:
                with self._agent.lock:
                    self._agent.agent.release_xfer_handle(handle)
            except Exception:
                logger.warning("NIXL release_xfer_handle failed", exc_info=True)
