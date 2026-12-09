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
        config = context.scheduler_config
        name: str = config.policy
        if name not in cls._registry:
            raise ValueError(f"Unknown scheduling policy: {name}")
        if (
            name == "fcfs"
            and config.cache_aware_admission_window
            and context.enable_prefix_caching
        ):
            # Cache-aware admission needs a prefix cache to consult, and
            # reorders by position, which only a FCFS queue has.
            name = "fcfs_cache_aware"
        return cls._registry[name]()(context)


OrderingFactory.register_ordering(
    "fcfs", "vllm.v1.core.sched.ordering.fcfs", "FCFSOrdering"
)
OrderingFactory.register_ordering(
    "fcfs_cache_aware", "vllm.v1.core.sched.ordering.fcfs", "CacheAwareFCFSOrdering"
)
OrderingFactory.register_ordering(
    "priority", "vllm.v1.core.sched.ordering.priority", "PriorityOrdering"
)
