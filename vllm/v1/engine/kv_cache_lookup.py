# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from vllm import envs
from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.engine import PrefixHashConfig
from vllm.v1.kv_cache_interface import AttentionSpec


def get_kv_cache_lookup(
    scheduler: SchedulerInterface, prefix: PrefixHashConfig | None
) -> dict[str, Any] | None:
    """Snapshot the lookup semantics of this rank's incremental KV events."""
    if prefix is None or envs.VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES:
        return None

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    if type(scheduler) is not Scheduler and type(scheduler) is not AsyncScheduler:
        return None
    config = scheduler.vllm_config
    manager = scheduler.kv_cache_manager
    if (
        not manager.enable_kv_cache_events
        or not manager.enable_caching
        or config.lora_config is not None
        or config.weight_transfer_config is not None
        or config.diffusion_config is not None
        or manager.mamba_shared_prefix_checkpoint
        # These can change the maximum hit length per request.
        or scheduler.prefill_chunk_alignment > 1
        or scheduler.aux_output_connector is not None
        or manager.hash_block_size != prefix.hash_block_size
        or manager.block_pool.num_hash_lookahead_tokens != prefix.num_lookahead_tokens
        or scheduler.num_hash_lookahead_tokens != prefix.num_lookahead_tokens
    ):
        return None

    reaches: list[int | None] = []
    draft_windows = []
    for i, group in enumerate(manager.kv_cache_config.kv_cache_groups):
        if not group.prefix_cacheable or group.prefix_replay_tokens:
            return None
        cls = group.manager_cls
        if cls is MambaManager:
            params = group.manager_config.params
            if (
                not isinstance(params, MambaManager.Params)
                or not params.enable_prefix_caching
            ):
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
        if cls is DFlashSlidingWindowManager:
            draft_windows.append(i)
        reaches.append(
            group.sliding_window_reach
            if issubclass(cls, SlidingWindowManager)
            else None
        )

    metadata = None
    connector = scheduler.get_kv_connector()
    transfer = config.kv_transfer_config
    if connector is not None:
        if transfer is None or transfer.kv_connector != type(connector).__name__:
            return None
        metadata = connector.get_kv_cache_lookup_metadata(
            hash_block_size=prefix.hash_block_size,
            partial_hash_hits=manager.enable_partial_hash_hits,
        )
        if metadata is None:
            return None
    elif transfer is not None:
        return None
    return {
        "scheduled_spec_tokens": scheduler.num_spec_tokens,
        "partial_hash_hits": manager.enable_partial_hash_hits,
        "window_reaches": reaches,
        "draft_window_groups": draft_windows,
        "connector_metadata": metadata or None,
    }
