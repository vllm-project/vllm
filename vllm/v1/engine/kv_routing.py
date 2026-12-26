# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build the local DP rank's KV routing metadata once at startup."""

from typing import Any

from vllm import envs
from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.engine import EngineCoreReadyResponse, KVCacheGroupMetadata
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

# Schema v1 wire names describe the lookup policy, independent of Python classes.
_SPEC_TYPES = {
    "full_attention": "FullAttentionSpec",
    "mla_attention": "MLAAttentionSpec",
    "sliding_window": "SlidingWindowSpec",
    "sliding_window_mla": "SlidingWindowMLASpec",
    "mamba": "MambaSpec",
}


def _group_capability(
    metadata: KVCacheGroupMetadata, group: KVCacheGroup
) -> dict[str, Any] | None:
    spec_type = _SPEC_TYPES.get(metadata.kind)
    if spec_type is None or not group.prefix_cacheable:
        return None
    if group.manager_cls is MambaManager:
        params = group.manager_config.params
        if not (
            isinstance(params, MambaManager.Params) and params.enable_prefix_caching
        ):
            return None
    elif group.manager_cls in (FullAttentionManager, SlidingWindowManager):
        if group.manager_cls is SlidingWindowManager and (
            not metadata.sliding_window
            or group.sliding_window_reach != metadata.sliding_window - 1
        ):
            # The attention window alone cannot describe extra retained pages.
            return None
        # Compressed and sparse caches need additional resume boundaries.
        if any(
            not isinstance(spec, AttentionSpec)
            or spec.cache_role is not None
            or spec.tokens_per_state != 1
            for spec in group.kv_cache_specs.values()
        ):
            return None
    else:
        return None

    entry: dict[str, Any] = {
        "group_idx": metadata.group_idx,
        "kind": metadata.kind,
        "spec_type": spec_type,
        "block_size": metadata.block_size,
        "sliding_window": metadata.sliding_window,
        "prefix_cacheable": group.prefix_cacheable,
        "prefix_replay_tokens": group.prefix_replay_tokens,
    }
    if metadata.kind == "mamba":
        entry["mamba_cache_mode"] = "align"
    return entry


def get_kv_routing_capabilities(
    ready: EngineCoreReadyResponse, scheduler: SchedulerInterface
) -> dict[str, Any] | None:
    """Advertise a complete, reproducible layout or omit it for the entire rank."""
    publisher = ready.kv_events_config
    prefix = ready.prefix_hash_config
    if (
        publisher is None
        or not publisher.enable_kv_cache_events
        or publisher.publisher != "zmq"
        or not publisher.topic
        or not publisher.replay_endpoint
        or envs.VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES
        or prefix is None
        or prefix.hash_algo != "sha256_cbor"
        or len(prefix.none_hash) != 32
        or prefix.num_lookahead_tokens
        or ready.supports_lora
        or ready.weight_transfer_backend is not None
        or not ready.kv_cache_groups
        # P/D connectors can shorten a prompt before prefix lookup.
        or ready.kv_connectors not in ([], ["MooncakeStoreConnector"])
    ):
        return None

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    # A custom scheduler or speculative decoding can change the lookup policy.
    if type(scheduler) is not Scheduler and type(scheduler) is not AsyncScheduler:
        return None
    if (
        scheduler.num_spec_tokens
        or scheduler.vllm_config.speculative_config is not None
    ):
        return None
    # Names alone cannot distinguish an external implementation or a
    # MultiConnector whose child has the same name.
    if ready.kv_connectors == ["MooncakeStoreConnector"]:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
            connector as mooncake_store,
        )

        connector = scheduler.get_kv_connector()
        if type(connector) is not mooncake_store.MooncakeStoreConnector:
            return None
    model = scheduler.vllm_config.model_config.served_model_name
    manager = scheduler.kv_cache_manager
    cache_groups = manager.kv_cache_config.kv_cache_groups
    if (
        not isinstance(model, str)
        or not model
        or not manager.enable_caching
        or not manager.enable_kv_cache_events
        or manager.mamba_shared_prefix_checkpoint
        or manager.hash_block_size != prefix.hash_block_size
        or len(cache_groups) != len(ready.kv_cache_groups)
    ):
        return None

    groups = []
    for metadata, group in zip(ready.kv_cache_groups, cache_groups, strict=True):
        if metadata.group_idx != len(groups) or metadata.block_size <= 0:
            return None
        entry = _group_capability(metadata, group)
        if entry is None:
            return None
        groups.append(entry)

    return {
        "rank": ready.data_parallel_rank,
        "model": model,
        "weight_version": "default",
        "publisher_topic": publisher.topic,
        "instance_topic": True,
        "hash_algorithm": prefix.hash_algo,
        "root_hash": prefix.none_hash.hex(),
        "hash_block_size": prefix.hash_block_size,
        "full_hashes": True,
        "prefix_caching": manager.enable_caching,
        "partial_hash_hits": manager.enable_partial_hash_hits,
        "hash_lookahead_tokens": prefix.num_lookahead_tokens,
        "speculative_tokens": scheduler.num_spec_tokens,
        "tail_drop_groups": [],
        "declared_groups": len(groups),
        "groups": groups,
    }
