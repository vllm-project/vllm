# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Protocol, TypeVar

from vllm.v1.core.sched.policies.filter.interface import FilterPolicy
from vllm.v1.core.sched.policies.preemption.interface import PreemptionPolicy
from vllm.v1.core.sched.policies.queue_sort.interface import QueueSortPolicy
from vllm.v1.core.sched.policies.score.interface import ScorePolicy

_QUEUE_SORT_POLICIES: dict[str, type[QueueSortPolicy]] = {}
_PREEMPTION_POLICIES: dict[str, type[PreemptionPolicy]] = {}
_FILTER_POLICIES: dict[str, type[FilterPolicy]] = {}
_SCORE_POLICIES: dict[str, type[ScorePolicy]] = {}


class _NamedPolicy(Protocol):
    name: str


_P = TypeVar("_P", bound=_NamedPolicy)
_QueueSortT = TypeVar("_QueueSortT", bound=QueueSortPolicy)
_PreemptionT = TypeVar("_PreemptionT", bound=PreemptionPolicy)
_FilterT = TypeVar("_FilterT", bound=FilterPolicy)
_ScoreT = TypeVar("_ScoreT", bound=ScorePolicy)


def register_queue_sort_policy(
    policy_cls: type[_QueueSortT],
) -> type[_QueueSortT]:
    """Register an in-tree QueueSort policy."""
    _register(_QUEUE_SORT_POLICIES, policy_cls)
    return policy_cls


def register_preemption_policy(
    policy_cls: type[_PreemptionT],
) -> type[_PreemptionT]:
    """Register an in-tree preemption policy."""
    _register(_PREEMPTION_POLICIES, policy_cls)
    return policy_cls


def register_filter_policy(policy_cls: type[_FilterT]) -> type[_FilterT]:
    """Register an in-tree filter policy."""
    _register(_FILTER_POLICIES, policy_cls)
    return policy_cls


def register_score_policy(policy_cls: type[_ScoreT]) -> type[_ScoreT]:
    """Register an in-tree score policy."""
    _register(_SCORE_POLICIES, policy_cls)
    return policy_cls


def unregister_filter_policy(name: str) -> None:
    """Drop a filter registration. Tests use this to avoid leaking names."""
    _FILTER_POLICIES.pop(name, None)


def unregister_score_policy(name: str) -> None:
    """Drop a score registration. Tests use this to avoid leaking names."""
    _SCORE_POLICIES.pop(name, None)


def create_queue_sort_policy(name: str) -> QueueSortPolicy:
    """Return a new QueueSort policy instance. Unknown names fail at lookup."""
    return _lookup(_QUEUE_SORT_POLICIES, name, "queue-sort policy")()


def create_preemption_policy(name: str) -> PreemptionPolicy:
    """Return a new preemption policy instance."""
    return _lookup(_PREEMPTION_POLICIES, name, "preemption policy")()


def create_filter_policy(name: str) -> FilterPolicy:
    """Return a new filter policy instance. Unknown names fail at lookup."""
    return _lookup(_FILTER_POLICIES, name, "filter policy")()


def create_score_policy(name: str) -> ScorePolicy:
    """Return a new score policy instance. Unknown names fail at lookup."""
    return _lookup(_SCORE_POLICIES, name, "score policy")()


def _register(registry: dict[str, type[_P]], policy_cls: type[_P]) -> None:
    name = policy_cls.name
    if not name:
        raise ValueError(f"{policy_cls.__name__} is missing a policy name")
    existing = registry.get(name)
    if existing is not None and existing is not policy_cls:
        raise ValueError(f"Scheduler policy is already registered: {name}")
    registry[name] = policy_cls


def _lookup(registry: dict[str, type[_P]], name: str, kind: str) -> type[_P]:
    try:
        return registry[name]
    except KeyError:
        known = ", ".join(sorted(registry)) or "(none)"
        raise ValueError(
            f"Unknown {kind}: {name!r}. Known policies: {known}."
        ) from None
