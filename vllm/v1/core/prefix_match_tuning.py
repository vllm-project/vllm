# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic startup resolution for `--prefix-match-unit auto`."""

import math
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    is_mamba_group,
    is_mamba_prefix_caching_group,
    partial_hash_hits_enabled,
    resolve_dcp_kv_block_size,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Sub-block granularity by default: 64 tokens on hybrid block sizes (e.g. 640-2304)
# while keeping serialization/hashing CPU cost bounded.
_TARGET_PREFIX_MATCH_UNIT = 64


def _divisors_of_multiple(limit: int, step: int) -> list[int]:
    """Return sorted positive multiples of `step` that evenly divide `limit`.

    For example, (limit=640, step=16) returns
    `[16, 32, 64, 80, 128, 160, 320, 640]`.
    """
    if step <= 0 or limit <= 0 or limit % step != 0:
        return []
    quotient = limit // step
    divs: set[int] = set()
    root = math.isqrt(quotient)
    for d in range(1, root + 1):
        if quotient % d == 0:
            divs.add(d)
            divs.add(quotient // d)
    return sorted(step * d for d in divs)


def get_prefix_match_unit_candidates(
    kv_cache_config: KVCacheConfig,
    vllm_config: "VllmConfig",
) -> tuple[list[int], int, str | None]:
    """Derive valid sub-block `prefix_match_unit` candidates and target unit.

    Returns `(candidates, target, None)` when at least one valid sub-block size
    exists (sorted ascending, strictly below `u_max`), or `([], 0, reason)` when
    auto resolution should fall back to default full-block prefix matching.
    """
    cache_config = vllm_config.cache_config
    groups = kv_cache_config.kv_cache_groups

    # Prefix caching must be enabled on all cache groups.
    # Otherwise, skip auto resolution.
    if not cache_config.enable_prefix_caching:
        return [], 0, "prefix caching is disabled"
    if len(groups) <= 1:
        return [], 0, "single KV cache group does not support sub-block prefix match"
    if any(
        is_mamba_group(group) and not is_mamba_prefix_caching_group(group)
        for group in groups
    ):
        return [], 0, "a Mamba KV cache group has prefix caching disabled"
    if not any(is_mamba_prefix_caching_group(group) for group in groups):
        return [], 0, "no Mamba/linear-attention prefix-caching group is present"

    # Cache group on linear attention must have internal prefill checkpoints
    # to support sub-block prefix matching. Otherwise, skip auto resolution.
    mamba_params = [
        group.manager_config.params
        for group in groups
        if isinstance(group.manager_config.params, MambaManager.Params)
    ]
    has_internal_checkpoints = bool(mamba_params) and all(
        p.num_prefill_checkpoint_blocks > 0
        and p.prefill_checkpoint_alignment is not None
        for p in mamba_params
    )
    if not has_internal_checkpoints:
        return (
            [],
            0,
            "Mamba/linear-attention backend has no internal prefill checkpoints",
        )

    dcp = vllm_config.parallel_config.decode_context_parallel_size
    group_block_sizes = [resolve_dcp_kv_block_size(g, dcp) for g in groups]
    hashing_sizes = [
        bs for group, bs in zip(groups, group_block_sizes) if group.prefix_cacheable
    ] or group_block_sizes
    # u_max: the largest block size that evenly divides prefix-caching groups.
    u_max = math.gcd(*hashing_sizes)

    # Align maximum search candidates with KV transfer chunk size (if applicable).
    u_limit = u_max
    if vllm_config.kv_transfer_config is not None:
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        store_chunk = extra.get("store_chunk_size")
        if isinstance(store_chunk, int) and store_chunk > 0:
            u_limit = math.gcd(u_max, store_chunk)

    # Hard alignment: per-state compression (e.g. GLM-5.3-Flash index_kpool)
    # and Mamba prefill chunk alignment.
    prefix_alignments = [
        spec.tokens_per_state
        for group in groups
        if group.prefix_cacheable
        for spec in group.kv_cache_specs.values()
        if isinstance(spec.tokens_per_state, int) and spec.tokens_per_state > 1
    ]
    chunk_alignments = [
        p.prefill_chunk_alignment for p in mamba_params if p.prefill_chunk_alignment > 1
    ]
    hard_alignment = math.lcm(1, *prefix_alignments, *chunk_alignments)

    # Checkpoint alignment: Mamba prefill checkpoint grid.
    ckpt_alignment = math.lcm(
        *(
            p.prefill_checkpoint_alignment
            for p in mamba_params
            if p.prefill_checkpoint_alignment is not None
        )
    )

    # Consolidate alignment on both per-state chunk and checkpoints.
    strict_alignment = math.lcm(hard_alignment, ckpt_alignment)

    # Find sub-block hash units supported by all prefix-caching groups.
    manager_classes = [group.manager_cls for group in groups]
    candidates = [
        u
        for u in _divisors_of_multiple(u_limit, strict_alignment)
        if u < u_max and partial_hash_hits_enabled(groups, u, dcp, manager_classes)
    ]
    if not candidates:
        return [], 0, "no supported sub-block prefix_match_unit found"

    # Target sub-block unit: the finest supported unit that may be nearest to
    # `_TARGET_PREFIX_MATCH_UNIT` and also aligned with all prefix-caching groups.
    target = max(strict_alignment, _TARGET_PREFIX_MATCH_UNIT)
    return candidates, target, None


def select_prefix_match_unit(candidates: list[int], target: int) -> int | None:
    """Pick the finest valid candidate at or above target, or the largest below it."""
    if not candidates:
        return None
    # Candidates are ascendingly sorted.
    at_or_above = [u for u in candidates if u >= target]
    return at_or_above[0] if at_or_above else candidates[-1]


def auto_tune_prefix_match_unit(
    kv_cache_config: KVCacheConfig,
    vllm_config: "VllmConfig",
) -> int | None:
    """Resolve `cache_config.prefix_match_unit == 'auto'` deterministically.

    Runs after KV cache block sizes are finalized and before
    `resolve_kv_cache_block_sizes()`. Updates `cache_config.prefix_match_unit`
    in place to an `int` or `None` (default block-aligned matching).
    """
    cache_config = vllm_config.cache_config
    if cache_config.prefix_match_unit != "auto":
        return cache_config.prefix_match_unit

    candidates, target, skip_reason = get_prefix_match_unit_candidates(
        kv_cache_config, vllm_config
    )
    if not candidates:
        cache_config.prefix_match_unit = None
        logger.info(
            "prefix_match_unit='auto': falling back to None (reason: %s).",
            skip_reason,
        )
        return None

    selected = select_prefix_match_unit(candidates, target)
    cache_config.prefix_match_unit = selected
    logger.info(
        "prefix_match_unit='auto': selected %s from candidates=%s.",
        selected,
        candidates,
    )
    return selected
