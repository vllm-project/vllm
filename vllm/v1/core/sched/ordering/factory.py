# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
from collections.abc import Callable

from vllm.v1.core.sched.ordering.base import Ordering, OrderingContext


class OrderingFactory:
    _registry: dict[str, Callable[[], type[Ordering]]] = {}

    @classmethod
    def register_ordering(cls, name: str, module_path: str, class_name: str) -> None:
        """Register an ordering with a lazy-loading module and class name."""
        if name in cls._registry:
            raise ValueError(f"Ordering '{name}' is already registered.")

        def loader() -> type[Ordering]:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)

        cls._registry[name] = loader

    @classmethod
    def create_ordering(cls, context: OrderingContext) -> Ordering:
        """The ordering of `SchedulerConfig.policy`."""
        name: str = context.scheduler_config.policy
        if name not in cls._registry:
            raise ValueError(f"Unknown scheduling policy: {name}")
        return cls._registry[name]()(context)


OrderingFactory.register_ordering(
    "fcfs", "vllm.v1.core.sched.ordering.fcfs", "FCFSOrdering"
)
OrderingFactory.register_ordering(
    "priority", "vllm.v1.core.sched.ordering.priority", "PriorityOrdering"
)
OrderingFactory.register_ordering(
    "shortest_prefill_first",
    "vllm.v1.core.sched.ordering.shortest_prefill_first",
    "ShortestPrefillFirstOrdering",
)
