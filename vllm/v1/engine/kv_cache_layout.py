# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from vllm import envs
from vllm.v1.core.kv_cache_utils import is_mamba_prefix_caching_group
from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.engine import PrefixHashConfig
from vllm.v1.kv_cache_interface import AttentionSpec


def get_kv_cache_layout(
    scheduler: SchedulerInterface, prefix: PrefixHashConfig | None
) -> dict[str, Any] | None:
    """Collect the effective cache layout even when KV events are disabled."""
    from vllm.v1.core.sched.scheduler import Scheduler

    if not isinstance(scheduler, Scheduler):
        return None
    manager = scheduler.kv_cache_manager
    return {
        "hash_block_size": manager.hash_block_size,
        "hash_lookahead_tokens": scheduler.num_hash_lookahead_tokens,
        "scheduled_spec_tokens": scheduler.num_spec_tokens,
        "partial_hash_hits": manager.enable_partial_hash_hits,
        "windows": [
            (g.sliding_window_reach, g.manager_cls is DFlashSlidingWindowManager)
            if issubclass(g.manager_cls, SlidingWindowManager)
            else None
            for g in manager.kv_cache_config.kv_cache_groups
        ],
        "event_metadata": _event_metadata(scheduler, prefix),
    }


def _event_metadata(
    scheduler: SchedulerInterface, prefix: PrefixHashConfig | None
) -> dict[str, Any] | None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    if type(scheduler) is not Scheduler and type(scheduler) is not AsyncScheduler:
        return None
    config = scheduler.vllm_config
    manager = scheduler.kv_cache_manager
    if (
        prefix is None
        or not manager.enable_kv_cache_events
        or envs.VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES
        or not manager.enable_caching
        or config.weight_transfer_config is not None
        or config.diffusion_config is not None
        or manager.mamba_shared_prefix_checkpoint
        # These can change the maximum hit length per request.
        or scheduler.prefill_chunk_alignment > 1
        or scheduler.aux_output_connector is not None
        or manager.hash_block_size != prefix.hash_block_size
        or manager.block_pool.num_hash_lookahead_tokens != prefix.num_lookahead_tokens
    ):
        return None

    for group in manager.kv_cache_config.kv_cache_groups:
        if not group.prefix_cacheable:
            return None
        cls = group.manager_cls
        if cls is MambaManager:
            if not is_mamba_prefix_caching_group(group):
                return None
        elif cls not in (
            FullAttentionManager,
            SlidingWindowManager,
            DFlashSlidingWindowManager,
        ) or any(
            not isinstance(spec, AttentionSpec)
            or spec.cache_role is not None
            or spec.tokens_per_state != 1
            for spec in group.kv_cache_specs.values()
        ):
            return None

    connector = scheduler.get_kv_connector()
    transfer = config.kv_transfer_config
    if connector is None:
        return {} if transfer is None else None
    if transfer is None or transfer.kv_connector != type(connector).__name__:
        return None
    return connector.get_kv_cache_lookup_metadata(
        hash_block_size=prefix.hash_block_size,
        partial_hash_hits=manager.enable_partial_hash_hits,
    )
