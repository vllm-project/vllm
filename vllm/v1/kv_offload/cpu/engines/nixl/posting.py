# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The posting thread.

One thread per engine waits for each job's compute fence, posts its requests
with `make_prepped_xfer`/`transfer`, polls them to a terminal state, releases
their handles and only then posts the next job. Completion is therefore owned
here, not by the worker's step thread, so a stream can be synchronized without
polling its predecessors and a queued job is never posted after it was aborted.

A job that stalls past its deadline faults the peers whose requests did not
reach a terminal state; a job whose handles still cannot be settled is fatal,
because its copies may still land. Handles that cannot be released yet are
kept for a retryable `close()`.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from vllm.logger import init_logger
from vllm.v1.kv_offload.cpu.engines.base import CopyShutdownError
from vllm.v1.kv_offload.cpu.engines.nixl.job import (
    TERMINAL_STATES,
    Job,
)
from vllm.v1.kv_offload.cpu.engines.nixl.planning import Request
from vllm.v1.kv_offload.cpu.engines.nixl.types import NixlAgent

logger = init_logger(__name__)

_FENCE_POLL_S = 1e-4
_COMPLETION_POLL_S = 1e-4
_CLOSE_JOIN_MARGIN_S = 1.0
_FAULT_SETTLE_S = 1.0


class Poster:
    """Runs jobs one at a time on one thread."""

    def __init__(self, agent: NixlAgent, device_to_cpu: bool, timeout_s: float):
        self._agent = agent
        self._device_to_cpu = device_to_cpu
        self._timeout_s = timeout_s
        self._queue: deque[Job] = deque()
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._dead: BaseException | None = None
        # Set when this object's own close stopped the thread.
        self._shutdown_requested = False
        # Set once a close has reported an earlier fatal to its caller.
        self._fatal_reported = False
        # Jobs finalized while their handles may still be in flight.
        self._unresolved: list[Job] = []

    def enqueue(self, job: Job) -> None:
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
            # The first error wins: a later close must not mask why the poster
            # stopped.
            if self._dead is None:
                self._dead = error
            queued = list(self._queue)
            self._queue.clear()
            self._cond.notify_all()
        for job in queued:
            job.fail(error)

    def close(self) -> None:
        """Stop the posting thread and join it.

        The first close after the thread stopped on an error reports it, so a
        caller cannot read a dead poster as a quiesced one. A retried close
        succeeds once the caller has dealt with it.
        """
        with self._cond:
            planned = self._dead is None
            if planned:
                self._shutdown_requested = True
            report_fatal = (
                not planned
                and not self._shutdown_requested
                and not self._fatal_reported
            )
            if report_fatal:
                self._fatal_reported = True
        self.stop(CopyShutdownError("NIXL engine closed"))
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(self._timeout_s + _CLOSE_JOIN_MARGIN_S)
            if thread.is_alive():
                raise CopyShutdownError("NIXL posting thread did not stop")
        if report_fatal:
            raise CopyShutdownError("NIXL posting stopped on an error") from self._dead

    def release_resolved(self) -> bool:
        """Release terminal handles; return whether every job is resolved."""
        with self._cond:
            jobs = list(self._unresolved)
        for job in jobs:
            if self._release_terminal_handles(job):
                with self._cond:
                    self._unresolved = [j for j in self._unresolved if j is not job]
        with self._cond:
            return not self._unresolved

    def _post_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    if self._dead is not None:
                        return
                    self._cond.wait()
                job = self._queue.popleft()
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
                self._abandon(job, f"NIXL posting failed: {type(e).__name__}: {e}")
                self.stop(e)

    def _post_job(self, job: Job) -> bool:
        """Post the job's requests. False when a fatal error stopped the engine."""
        deadline = time.monotonic() + self._timeout_s
        while not job.fence.ready():
            if self._dead is not None:
                job.finalize("ERR", RuntimeError("NIXL engine closed"))
                return False
            if time.monotonic() > deadline:
                error = TimeoutError("compute fence did not complete")
                self.stop(error)
                job.fail(error)
                return False
            time.sleep(_FENCE_POLL_S)

        if self._dead is not None:
            job.finalize("ERR", RuntimeError("NIXL engine closed"))
            return False
        if job.aborted():
            job.finalize("ERR", RuntimeError("NIXL transfer aborted"))
            return False
        job.mark_started()
        try:
            for request in job.requests:
                if self._dead is not None:
                    # A request left unposted makes the job incomplete; reporting
                    # it as done would hand back blocks that were never copied.
                    job.set_post_error(RuntimeError("NIXL engine closed"))
                    break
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

    def _post(self, request: Request, job: Job) -> str | None:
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

        index = job.add_handle(handle, request.remote.region.peer)
        try:
            with self._agent.lock:
                state = self._agent.agent.transfer(handle)
        except Exception as e:
            # The request may have been posted; its state is unknown.
            error = TimeoutError(f"NIXL post state is unknown: {e}")
            self._track_unresolved(job)
            self.stop(error)
            job.fail(error)
            return None
        if state == "ERR":
            job.set_post_error(RuntimeError("NIXL request posted with ERR"))
        if state in TERMINAL_STATES:
            job.set_handle_state(index, state)
        return state

    def _complete_job(self, job: Job) -> None:
        """Poll the job's requests to a terminal state, then release them."""
        failed = False
        while True:
            with job.lock:
                handles = list(job.handles)
                post_error = job.post_error
            if not handles:
                if job.aborted():
                    self._finish(job, RuntimeError("NIXL transfer aborted"))
                else:
                    error = post_error
                    if failed and error is None:
                        error = RuntimeError("NIXL transfer failed")
                    self._finish(job, error)
                return
            pending = False
            stalled = False
            now = time.monotonic()
            for index, (handle, posted_at, state, _) in enumerate(handles):
                if state in TERMINAL_STATES:
                    failed = failed or state == "ERR"
                    continue
                current = self._check_state(handle)
                if current == "DONE":
                    job.set_handle_state(index, current)
                elif current == "ERR":
                    failed = True
                    job.set_handle_state(index, current)
                else:
                    # Transient failures and unknown states are retried until
                    # the job's deadline rather than stopping the engine.
                    pending = True
                if now - posted_at > self._timeout_s:
                    if current is None:
                        # Repeated state errors on one handle are the engine's
                        # fault, not the peer's: fail the request, not the peer.
                        failed = True
                        job.set_handle_state(index, "ERR")
                    elif current not in TERMINAL_STATES:
                        stalled = True
            if stalled:
                self._resolve_stalled(job)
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

    def _check_state(self, handle) -> str | None:
        try:
            with self._agent.lock:
                return self._agent.agent.check_xfer_state(handle)
        except Exception:
            logger.warning("NIXL check_xfer_state failed", exc_info=True)
            return None

    def _resolve_stalled(self, job: Job) -> None:
        """Fault the peers whose requests stalled and settle the job's handles."""
        with job.lock:
            peers = {
                entry.peer
                for entry in job.handles
                if entry.state not in TERMINAL_STATES and entry.peer is not None
            }
        for peer in peers:
            try:
                with self._agent.lock:
                    self._agent.agent.remove_remote_agent(peer)
            except Exception:
                logger.warning(
                    "NIXL remove_remote_agent(%s) failed", peer, exc_info=True
                )
        deadline = time.monotonic() + min(self._timeout_s, _FAULT_SETTLE_S)
        while True:
            if self._all_handles_terminal(job):
                self._finish(job, RuntimeError("NIXL transfer failed"))
                return
            if time.monotonic() > deadline:
                self._abandon(job, "NIXL transfer abandoned")
                return
            time.sleep(_COMPLETION_POLL_S)

    def _all_handles_terminal(self, job: Job) -> bool:
        with job.lock:
            handles = list(job.handles)
        all_terminal = True
        for index, entry in enumerate(handles):
            if entry.state in TERMINAL_STATES:
                continue
            current = self._check_state(entry.handle)
            if current in TERMINAL_STATES:
                job.set_handle_state(index, current)
            else:
                all_terminal = False
        return all_terminal

    def _track_unresolved(self, job: Job) -> None:
        """Keep a job whose handles may outlive it for a retryable close."""
        with self._cond:
            self._unresolved.append(job)

    def _abandon(self, job: Job, reason: str) -> None:
        """Finalize a job whose handles may still be live and stop posting.

        The result is fatal rather than an ordinary failure: the mechanism gave
        up while a copy may still land, so the caller must keep the memory of
        everything the job touched until its handles are terminal, and queued
        jobs must not run concurrently with unresolved handles.
        """
        fatal = CopyShutdownError(reason)
        self._track_unresolved(job)
        self.stop(fatal)
        job.fail(fatal)

    def _finish(self, job: Job, error: RuntimeError | None) -> None:
        self._release(job)
        job.finalize("ERR" if error is not None else "DONE", error)

    def _release(self, job: Job) -> None:
        with job.lock:
            handles = [entry.handle for entry in job.handles]
        for handle in handles:
            self._release_handle(handle)

    def _release_terminal_handles(self, job: Job) -> bool:
        """Release handles that reached a terminal state; keep the rest."""
        with job.lock:
            handles = list(job.handles)
        kept = []
        for entry in handles:
            state = entry.state
            if state not in TERMINAL_STATES:
                current = self._check_state(entry.handle)
                if current in TERMINAL_STATES:
                    state = current
            if state in TERMINAL_STATES and self._release_handle(entry.handle):
                continue
            kept.append(entry._replace(state=state))
        with job.lock:
            job.handles[:] = kept
        return not kept

    def _release_handle(self, handle) -> bool:
        try:
            with self._agent.lock:
                self._agent.agent.release_xfer_handle(handle)
        except Exception:
            logger.warning("NIXL release_xfer_handle failed", exc_info=True)
            return False
        return True
