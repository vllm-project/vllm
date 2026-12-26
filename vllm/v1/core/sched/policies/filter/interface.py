# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod

from vllm.v1.request import Request


class FilterPolicy(ABC):
    """Hard eligibility constraint over a bounded candidate window.

    Filters must be pure, deterministic, and side-effect-free, and must not
    mutate `request`: the scheduler may evaluate the same candidate several
    times in one step (once per admission attempt) and again in later steps
    while it waits. `position` is the candidate's index in the QueueSort
    window; zero is the front. KV-holding candidates never reach Filter/Score
    policies. Return False to leave the candidate queued.
    """

    name: str

    @abstractmethod
    def is_eligible(self, request: Request, position: int) -> bool:
        """Return False to leave `request` queued for this attempt."""
