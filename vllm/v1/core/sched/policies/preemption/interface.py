# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import Sequence

from vllm.v1.request import Request


class PreemptionPolicy(ABC):
    """Victim selection when KV pressure forces a preemption.

    Independent of QueueSort: admission order and victim choice need not use
    the same policy. Returns a request from `running`; the scheduler frees
    its blocks. `running` must be non-empty.
    """

    name: str

    @abstractmethod
    def select_victim(self, running: Sequence[Request]) -> Request:
        """Return the running request whose KV blocks should be freed."""
