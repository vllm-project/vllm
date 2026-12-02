# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix-cache eviction policies (``CacheConfig.prefix_cache_policy``).

A policy only changes the eviction order of cached blocks: which ones go to the
evict-first end of the free queue (behind the uncached free blocks, ahead of
every LRU-cached block, see ``BlockPool.deprioritize_blocks``) and which ones
leave the prefix cache early. It never changes what is cached or hit.

- ``"stock"`` (default): plain LRU, plus what upstream vLLM does on its own
  (e.g. superseded Mamba states, ``MambaManager._deprioritize_superseded_state``).
  No policy bookkeeping runs.
- ``"v2"``: one eviction order for agentic multi-turn traffic.

  * The copy-on-write source of a partial-tail hit is deprioritized (the
    request continues in its private copy).
  * Generated-token blocks of a finished request past the point where a later
    prompt diverged from it are deprioritized (full attention only).
  * Mamba states cached by requests with a prompt shorter than
    ``mamba_low_priority_snapshot_prompt_len`` (16384 unless set) are low
    priority.
  * ``mamba_conversation_max_turns`` retires old turns' states by
    deprioritizing them ("demote") unless a mode is set.

  A hit cancels a deprioritization; low priority holds until the free.

``mamba_low_priority_snapshot_prompt_len`` and ``mamba_conversation_max_turns``
can also be set under ``"stock"``; they are off by default.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.config.cache import PrefixCachePolicyName, TurnRetireMode

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager

# "v2": the low-priority short-prompt threshold when none is set (TensorRT-LLM's
# ``TLLM_V2_LOW_PRIORITY_SNAPSHOT_PROMPT_LEN`` default).
V2_LOW_PRIORITY_SNAPSHOT_PROMPT_LEN = 16384


@dataclass(frozen=True)
class PrefixCachePolicy:
    """The resolved eviction-order options of a prefix-cache policy."""

    name: PrefixCachePolicyName = "stock"
    # Deprioritize the copy-on-write source of a partial-tail hit.
    deprioritize_cow_sources: bool = False
    # Deprioritize a finished request's generated blocks past a later prompt's
    # divergence (plain full attention).
    deprioritize_diverged_blocks: bool = False
    # Mamba states of prompts shorter than this are low priority; 0 = off.
    low_priority_state_prompt_len: int = 0
    # Keep the Mamba states of only the last N turns per conversation; 0 = off.
    conversation_max_turns: int = 0
    # How older turns' states leave: "drop" (evict) or "demote" (deprioritize).
    conversation_retire_mode: TurnRetireMode = "drop"

    @property
    def is_stock(self) -> bool:
        return self == PrefixCachePolicy()

    def apply(self, kv_cache_manager: "KVCacheManager") -> None:
        """Arm the managers of ``kv_cache_manager`` for this policy."""
        # Local import: the managers module imports the block pool, which
        # must stay importable without this policy module.
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            MambaManager,
        )

        if not kv_cache_manager.enable_caching:
            return
        for manager in kv_cache_manager.coordinator.single_type_managers:
            manager.deprioritize_cow_sources = self.deprioritize_cow_sources
            if isinstance(manager, FullAttentionManager):
                # Plain full attention only: subclasses lay out their blocks
                # differently (sinks, R-SWA gaps, HiSparse).
                manager.track_divergence = (
                    self.deprioritize_diverged_blocks
                    and type(manager) is FullAttentionManager
                )
            if isinstance(manager, MambaManager) and manager.prefix_caching:
                manager.low_priority_prompt_len = self.low_priority_state_prompt_len
                manager.turn_retire_mode = self.conversation_retire_mode
                manager.record_state_hashes = self.conversation_max_turns > 0


def resolve_prefix_cache_policy(
    name: PrefixCachePolicyName = "stock",
    low_priority_snapshot_prompt_len: int = 0,
    conversation_max_turns: int = 0,
    conversation_max_turns_mode: TurnRetireMode | None = None,
) -> PrefixCachePolicy:
    """The policy for these ``CacheConfig`` values. Explicit values win over a
    policy's defaults."""
    if name == "stock":
        return PrefixCachePolicy(
            low_priority_state_prompt_len=low_priority_snapshot_prompt_len,
            conversation_max_turns=conversation_max_turns,
            conversation_retire_mode=conversation_max_turns_mode or "drop",
        )
    if name == "v2":
        return PrefixCachePolicy(
            name="v2",
            deprioritize_cow_sources=True,
            deprioritize_diverged_blocks=True,
            low_priority_state_prompt_len=(
                low_priority_snapshot_prompt_len or V2_LOW_PRIORITY_SNAPSHOT_PROMPT_LEN
            ),
            conversation_max_turns=conversation_max_turns,
            conversation_retire_mode=conversation_max_turns_mode or "demote",
        )
    raise ValueError(f"Unknown prefix cache policy: {name!r}")
