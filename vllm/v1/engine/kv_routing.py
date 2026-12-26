# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build the local DP rank's KV routing metadata once at startup.

The scheduler bounds local reuse by hash lookahead without a second draft
block drop. A P/D request first applies the connector's prefill backoff.
DFlash windows are anchored at that request's end for local lookup only.
"""

from typing import Any

from vllm import envs
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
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
    elif group.manager_cls in (
        FullAttentionManager,
        SlidingWindowManager,
        DFlashSlidingWindowManager,
    ):
        # Compressed and sparse caches need additional resume boundaries.
        if any(
            not isinstance(spec, AttentionSpec)
            or spec.cache_role is not None
            or spec.tokens_per_state != 1
            for spec in group.kv_cache_specs.values()
        ):
            return None
        if group.manager_cls is not FullAttentionManager:
            window = metadata.sliding_window
            if window is None or window < 1 or metadata.block_size <= 0:
                return None
            # The event carries the original window. An extended MTP tail
            # is representable only while it requires the same physical pages.
            reach = group.sliding_window_reach
            pages = max(1, cdiv(window - 1, metadata.block_size))
            if not window - 1 <= reach <= pages * metadata.block_size:
                return None
            if group.manager_cls is DFlashSlidingWindowManager:
                if metadata.kind != "sliding_window" or reach != window - 1:
                    return None
                # Older readers ignore unknown roles on ordinary sliding windows.
                spec_type = "DFlashSlidingWindowSpec"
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
    if group.manager_cls is DFlashSlidingWindowManager:
        entry["cache_role"] = "dflash"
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
        or ready.supports_lora
        or ready.weight_transfer_backend is not None
        or not ready.kv_cache_groups
        # P/D connectors can shorten a prompt before prefix lookup.
        or ready.kv_connectors
        not in ([], ["MooncakeStoreConnector"], ["MooncakeConnector"])
    ):
        return None

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    # A custom scheduler can change the lookup policy.
    if type(scheduler) is not Scheduler and type(scheduler) is not AsyncScheduler:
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
    config = scheduler.vllm_config
    model = config.model_config.served_model_name
    manager = scheduler.kv_cache_manager
    cache_groups = manager.kv_cache_config.kv_cache_groups
    if (
        not isinstance(model, str)
        or not model
        or not manager.enable_caching
        or not manager.enable_kv_cache_events
        or manager.mamba_shared_prefix_checkpoint
        # These can tighten the prompt-specific limit before cache lookup.
        or scheduler.prefill_chunk_alignment > 1
        or scheduler.aux_output_connector is not None
        or manager.hash_block_size != prefix.hash_block_size
        or config.num_hash_lookahead_tokens != prefix.num_lookahead_tokens
        or scheduler.num_hash_lookahead_tokens != prefix.num_lookahead_tokens
        or manager.block_pool.num_hash_lookahead_tokens != prefix.num_lookahead_tokens
        or scheduler.num_spec_tokens != config.num_scheduled_spec_tokens
        or config.diffusion_config is not None
        or len(cache_groups) != len(ready.kv_cache_groups)
    ):
        return None

    drafts = scheduler.num_spec_tokens
    spec = config.speculative_config
    skip_verification = spec is not None and spec.prefill_skip_draft_verification
    if skip_verification:
        # A P/D producer schedules zero drafts but may keep the decoder's
        # lookahead. Schema v1 requires a draft count for those hashes.
        transfer = config.kv_transfer_config
        if drafts or transfer is None or not transfer.is_kv_producer:
            return None
        if prefix.num_lookahead_tokens:
            drafts = config.num_speculative_tokens
    if prefix.num_lookahead_tokens and not drafts:
        return None

    groups = []
    for metadata, group in zip(ready.kv_cache_groups, cache_groups, strict=True):
        if metadata.group_idx != len(groups) or metadata.block_size <= 0:
            return None
        entry = _group_capability(metadata, group)
        if entry is None:
            return None
        groups.append(entry)

    if any(g.get("cache_role") == "dflash" for g in groups) and (
        prefix.num_lookahead_tokens
        or not any(g["kind"] != "mamba" and "cache_role" not in g for g in groups)
    ):
        return None

    report: dict[str, Any] = {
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
        "speculative_tokens": drafts,
        "tail_drop_groups": [],
        "declared_groups": len(groups),
        "groups": groups,
    }
    if skip_verification:
        report["prefill_skip_draft_verification"] = True
    if ready.kv_connectors == ["MooncakeConnector"]:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
            mooncake_connector,
        )

        connector = scheduler.get_kv_connector()
        if (
            type(connector) is not mooncake_connector.MooncakeConnector
            or connector.connector_scheduler is None
        ):
            return None
        backoff = connector.connector_scheduler.get_prefill_backoff()
        if backoff is None:
            return None
        min_tokens, alignment = backoff
        report["prefill_backoff"] = {
            "min_tokens": min_tokens,
            "checkpoint_alignment_tokens": alignment,
        }
    return report
