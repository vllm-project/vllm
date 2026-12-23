# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""State of one NIXL transfer job.

The posting thread owns every transition; the worker's step thread only reads a
snapshot. Every read of a multi-field view and every transition goes through the
job's lock.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from vllm.v1.kv_offload.cpu.engines.nixl.planning import Request
from vllm.v1.kv_offload.cpu.engines.nixl.types import ComputeFence

TERMINAL_STATES = frozenset({"DONE", "ERR"})


class _Handle(NamedTuple):
    """One posted NIXL request handle and the peer its request addressed."""

    handle: Any
    posted_at: float
    state: str
    peer: str | None


class JobSnapshot(NamedTuple):
    """A consistent view of a job for the polling step thread."""

    fatal: BaseException | None
    finished: bool
    post_error: RuntimeError | None
    result: str | None


@dataclass(slots=True)
class Job:
    requests: list[Request]
    # None when the copy needs no order against the compute stream.
    fence: ComputeFence | None
    submitted_at: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    handles: list[_Handle] = field(default_factory=list)
    posted: bool = False
    abort_requested: bool = False
    post_error: RuntimeError | None = None
    fatal: BaseException | None = None
    result: str | None = None
    started_at: float = 0.0
    finished_at: float = 0.0
    finished: threading.Event = field(default_factory=threading.Event)

    def snapshot(self) -> JobSnapshot:
        with self.lock:
            return JobSnapshot(
                self.fatal,
                self.finished.is_set(),
                self.post_error,
                self.result,
            )

    def mark_started(self) -> None:
        with self.lock:
            self.started_at = time.monotonic()

    def mark_posted(self) -> None:
        with self.lock:
            self.posted = True

    def add_handle(self, handle: Any, peer: str | None) -> int:
        with self.lock:
            self.handles.append(_Handle(handle, time.monotonic(), "PROC", peer))
            return len(self.handles) - 1

    def set_handle_state(self, index: int, state: str) -> None:
        with self.lock:
            entry = self.handles[index]
            self.handles[index] = entry._replace(state=state)

    def set_post_error(self, error: RuntimeError) -> None:
        with self.lock:
            self.post_error = error

    def request_abort(self) -> None:
        """Record that the caller no longer wants this job's result.

        The poster still drains any posted request and releases its handles
        before the job becomes terminal.
        """
        with self.lock:
            self.abort_requested = True

    def aborted(self) -> bool:
        with self.lock:
            return self.abort_requested

    def fail(self, error: BaseException) -> None:
        """Stop the job on an error whose buffers must stay alive."""
        with self.lock:
            if self.finished.is_set():
                return
            self.fatal = error
            self.finished_at = time.monotonic()
            self.finished.set()

    def finalize(self, result: str, error: RuntimeError | None = None) -> None:
        with self.lock:
            if self.finished.is_set():
                return
            self.result = result
            if error is not None:
                self.post_error = error
            self.finished_at = time.monotonic()
            self.finished.set()
