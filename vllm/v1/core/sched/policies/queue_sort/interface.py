# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod

from vllm.v1.core.sched.request_queue import RequestQueue
from vllm.v1.request import Request


class QueueSortPolicy(ABC):
    """Establishes base ordering and deterministic tie-breaking."""

    name: str

    @abstractmethod
    def create_request_queue(self) -> RequestQueue:
        """Return an empty waiting queue with this policy's order."""

    @abstractmethod
    def comes_before(self, left: Request, right: Request) -> bool:
        """Return True if `left` ranks before `right`; ties return False."""
