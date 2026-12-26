# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from abc import ABC, abstractmethod

from vllm.v1.request import Request


class ScorePolicy(ABC):
    """Soft preference over candidates a filter has already allowed.

    Same purity contract as `FilterPolicy`. Return a finite score;
    higher values are tried first, ties keep QueueSort order.
    """

    name: str

    @abstractmethod
    def score(self, request: Request, position: int) -> float:
        """Return a finite score for `request`."""


class ScoreBinding:
    """A score policy plus its weight."""

    def __init__(self, policy: ScorePolicy, weight: float) -> None:
        self.policy = policy
        self.weight = weight

    def weighted_score(self, request: Request, position: int) -> float:
        score = float(self.policy.score(request, position)) * self.weight
        if not math.isfinite(score):
            raise ValueError(
                "Scheduler score policy "
                f"{self.policy.name!r} returned a non-finite score for "
                f"request {request.request_id!r}: {score}"
            )
        return score
