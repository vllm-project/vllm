# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pluggable policies for runtime CUDA graph capture.

The graph manager reports, for every eligible step, the exact descriptor the
batch would ideally run with and whether a graph for it exists. A policy turns
that observation stream into capture and evict actions, which the manager
applies between steps. Policies must be deterministic functions of their
observations, so every TP/PP rank takes the same actions without coordination.
"""

import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar

from vllm.utils.import_utils import resolve_obj_by_qualname

D = TypeVar("D", bound=Hashable)


@dataclass(frozen=True)
class Capture(Generic[D]):
    desc: D


@dataclass(frozen=True)
class Evict(Generic[D]):
    desc: D


Action = Capture[D] | Evict[D]


class RuntimeGraphPolicy(ABC, Generic[D]):
    may_evict: ClassVar[bool] = False
    """Evicting policies get a private memory pool per graph, so freeing one
    never touches memory other graphs replay."""

    def __init__(self, max_graphs: int):
        self.max_graphs = max_graphs

    @abstractmethod
    def observe(self, desc: D, hit: bool) -> None:
        """Record that a step ideally ran with `desc`, and whether it had a graph."""

    @abstractmethod
    def actions(self, live: frozenset[D]) -> list[Action[D]]:
        """Actions to apply before the next step, given the live graphs."""

    def forget(self, desc: D) -> None:
        """Drop `desc`, which could not be captured; it is not observed again."""


class FrequencyPolicy(RuntimeGraphPolicy[D]):
    """Least-frequently-used with decay. Counts are halved every `decay_steps`
    observations so transient shapes fade; a descriptor seen `min_misses` times
    is captured. Once full, every `evict_interval` observations it replaces the
    least frequent graph with one `admission_threshold` times as frequent, which
    bounds capture/evict churn and the cost of looking."""

    may_evict = True

    def __init__(
        self,
        max_graphs: int,
        min_misses: int = 4,
        decay_steps: float = 1024,
        admission_threshold: float = 1.25,
        evict_interval: float = 512,
    ):
        super().__init__(max_graphs)
        if (
            min_misses < 1
            or decay_steps < 1
            or admission_threshold <= 1
            or evict_interval < 0
        ):
            raise ValueError(
                "need min_misses >= 1, decay_steps >= 1, admission_threshold > 1, "
                "evict_interval >= 0"
            )
        self.min_misses = min_misses
        self.decay_steps = decay_steps
        self.admission_threshold = admission_threshold
        self.evict_interval = evict_interval
        self._freq: Counter[D] = Counter()
        self._observations = 0
        self._since_evict = math.inf

    def observe(self, desc: D, hit: bool) -> None:
        self._since_evict += 1
        self._freq[desc] += 1
        self._observations += 1
        if self._observations >= self.decay_steps:
            self._observations = 0
            self._freq = Counter({d: c // 2 for d, c in self._freq.items() if c > 1})

    def forget(self, desc: D) -> None:
        self._freq.pop(desc, None)

    def actions(self, live: frozenset[D]) -> list[Action[D]]:
        full = len(live) >= self.max_graphs
        if full and (not self.may_evict or self._since_evict < self.evict_interval):
            return []
        if full:
            self._since_evict = 0
        ready = [
            (c, d)
            for d, c in self._freq.items()
            if c >= self.min_misses and d not in live
        ]
        if not ready:
            return []
        count, desc = _top(ready)
        if not full:
            return [Capture(desc)]
        victim_count, victim = _top([(-self._freq[d], d) for d in live])
        if count <= -victim_count * self.admission_threshold:
            return []
        return [Evict(victim), Capture(desc)]


def _top(items: list[tuple[int, D]]) -> tuple[int, D]:
    """The highest-count item; ties break on repr so every rank picks the same."""
    best = max(c for c, _ in items)
    return best, max((d for c, d in items if c == best), key=repr)


class CapPolicy(FrequencyPolicy[D]):
    """Capture recurring descriptors until `max_graphs`, then stop. Graphs share
    the startup pool, so this costs the least memory."""

    may_evict = False

    def __init__(self, max_graphs: int, min_misses: int = 4):
        super().__init__(max_graphs, min_misses, math.inf, math.inf, math.inf)


_POLICIES: dict[str, type[RuntimeGraphPolicy]] = {
    "cap": CapPolicy,
    "frequency": FrequencyPolicy,
}


def make_runtime_graph_policy(
    name: str, max_graphs: int, kwargs: dict[str, Any]
) -> RuntimeGraphPolicy[Any]:
    cls = _POLICIES.get(name) or resolve_obj_by_qualname(name)
    if not (isinstance(cls, type) and issubclass(cls, RuntimeGraphPolicy)):
        raise ValueError(f"{name!r} is not a RuntimeGraphPolicy")
    return cls(max_graphs, **kwargs)
