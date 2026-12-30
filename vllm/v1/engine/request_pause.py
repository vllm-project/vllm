# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request holds owned by the EngineCore event loop."""

from concurrent.futures import Future
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.sched.interface import SchedulerInterface


class RequestHolds:
    def __init__(self, scheduler: "SchedulerInterface") -> None:
        self._scheduler = scheduler
        self._leases: dict[str, str] = {}

    def pause(self, request_id: str, lease: str) -> Future[int | None]:
        """Wait for a committed offset, or None if the hold ends during drain."""
        if request_id in self._leases:
            raise ValueError("Request already has an active hold")
        ready = Future[int | None]()

        def report(committed: int | None) -> None:
            if self._leases.get(request_id) != lease:
                return
            if committed is None:
                del self._leases[request_id]
            if not ready.done():
                ready.set_result(committed)

        # The scheduler can report the boundary synchronously.
        self._leases[request_id] = lease
        try:
            self._scheduler.hold_request(request_id, report)
        except Exception:
            self._leases.pop(request_id, None)
            raise
        return ready

    def resume(self, request_id: str, lease: str) -> bool:
        if self._leases.get(request_id) != lease:
            return False
        self._scheduler.release_request_hold(request_id)
        return True

    def release_all(self) -> None:
        for request_id in list(self._leases):
            self._scheduler.release_request_hold(request_id)
