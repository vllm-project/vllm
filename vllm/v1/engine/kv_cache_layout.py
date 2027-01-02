# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)


def get_kv_cache_layout(scheduler: SchedulerInterface) -> dict[str, Any] | None:
    """Collect the effective cache layout even when KV events are disabled."""
    from vllm.v1.core.sched.scheduler import Scheduler

    if not isinstance(scheduler, Scheduler):
        return None
    manager = scheduler.kv_cache_manager
    groups = []
    for group in manager.kv_cache_config.kv_cache_groups:
        # Layers sharing a block table can have different roles and state sizes.
        states = dict.fromkeys(
            (getattr(spec, "cache_role", None), str(spec.tokens_per_state))
            for spec in group.kv_cache_specs.values()
            if spec.tokens_per_state > 0
        )
        groups.append(
            {
                "window_reach": group.sliding_window_reach
                if issubclass(group.manager_cls, SlidingWindowManager)
                else None,
                "draft_window": group.manager_cls is DFlashSlidingWindowManager,
                "prefix_cacheable": group.prefix_cacheable,
                "prefix_replay_tokens": group.prefix_replay_tokens,
                "states": list(states),
            }
        )
    return {
        "hash_block_size": manager.hash_block_size,
        "hash_lookahead_tokens": scheduler.num_hash_lookahead_tokens,
        "scheduled_spec_tokens": scheduler.num_spec_tokens,
        "partial_hash_hits": manager.enable_partial_hash_hits,
        "prefix_caching_enabled": manager.enable_caching,
        "groups": groups,
    }
