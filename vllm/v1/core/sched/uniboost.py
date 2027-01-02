# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UniBoost tail-aware admission scoring and its adaptive gamma controller."""

import math
import statistics
import time
from collections import deque
from collections.abc import Callable

from vllm.logger import init_logger
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# Estimated prefill cost per uncached token, in seconds (64 microseconds).
UNIBOOST_ALPHA_S_PER_TOKEN = 64e-6

GAMMA_ADA_MIN = 1.0
GAMMA_ADA_MAX = 200.0
GAMMA_ADA_BETA = 0.3
GAMMA_ADA_TAIL_SENSITIVITY = 4.0
GAMMA_ADA_WINDOW = 2000
GAMMA_ADA_REFIT_EVERY = 256

# Finishes that say nothing about scheduling latency.
_EXCLUDED_FINISHES = (
    RequestStatus.FINISHED_ABORTED,
    RequestStatus.FINISHED_ERROR,
    RequestStatus.FINISHED_IGNORED,
)


def uniboost_score(arrival_time: float, work_tokens: int, gamma: float) -> float:
    """UniBoost rank ``arrival_time - b(gamma * alpha * work)``; lower goes first.

    ``b(w) = ln(1 / (1 - e^-w)) / gamma`` is bounded and decays to 0 for long
    work, so a long request keeps its arrival order and is never starved. A
    one-token floor keeps the boost bounded for a fully cached prompt.
    """
    work_s = UNIBOOST_ALPHA_S_PER_TOKEN * max(1, work_tokens)
    return arrival_time + math.log(-math.expm1(-gamma * work_s)) / gamma


class GammaAdaController:
    """Adapt the UniBoost decay rate gamma to the observed latency tail.

    Every ``GAMMA_ADA_REFIT_EVERY`` recorded latencies, gamma moves by an EMA
    toward ``GAMMA_ADA_MAX / (1 + GAMMA_ADA_TAIL_SENSITIVITY * max(t99 / t95 - 1, 0))``:
    a heavy tail lowers gamma (more shortest-work-first), a flat tail raises it
    (more arrival order).
    """

    def __init__(
        self,
        gamma_init: float,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.gamma = min(max(gamma_init, GAMMA_ADA_MIN), GAMMA_ADA_MAX)
        self._clock = clock
        self.refit_count = 0
        self._samples: deque[float] = deque(maxlen=GAMMA_ADA_WINDOW)
        self._recorded_since_refit = 0

    @property
    def num_samples(self) -> int:
        return len(self._samples)

    def record_finish(self, request: Request) -> None:
        """Record the end-to-end latency of one finished request."""
        if request.status in _EXCLUDED_FINISHES:
            return
        latency = self._clock() - request.arrival_time
        if not math.isfinite(latency) or latency <= 0.0:
            return
        self._samples.append(latency)
        self._recorded_since_refit += 1
        if self._recorded_since_refit >= GAMMA_ADA_REFIT_EVERY:
            self._recorded_since_refit = 0
            self._refit()

    def _refit(self) -> None:
        if len(self._samples) < 2:
            return
        cuts = statistics.quantiles(self._samples, n=100, method="inclusive")
        t95, t99 = cuts[94], cuts[98]
        if not (math.isfinite(t95) and t95 > 0.0 and math.isfinite(t99)):
            return
        excess = max(t99 / t95 - 1.0, 0.0)
        target = max(
            GAMMA_ADA_MAX / (1.0 + GAMMA_ADA_TAIL_SENSITIVITY * excess),
            GAMMA_ADA_MIN,
        )
        self.gamma += GAMMA_ADA_BETA * (target - self.gamma)
        self.refit_count += 1
        logger.info(
            "UniBoost gamma-Ada refit #%d: gamma=%.4g /s (target %.4g, t99/t95=%.3f)",
            self.refit_count,
            self.gamma,
            target,
            t99 / t95,
        )
