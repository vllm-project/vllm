# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External-store cache-hit coordinator for MooncakeStoreConnector."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeLookupResult,
    TailKeyBoundary,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    is_mamba_group,
    resolve_dcp_kv_block_size,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    SlidingWindowManager,
)
from vllm.v1.core.snapshot_lookup import SnapshotLookup
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    ManagerConfig,
    prefix_lookup_groups,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class MooncakeStoreCoordinator:
    """Resolve store keys to a prefix length and plan the transfer for that hit."""

    def __init__(
        self,
        kv_cache_groups: list[KVCacheGroup],
        scheduler_block_size: int,
        hash_block_size: int,
        retention_interval: int | None = None,
        enable_partial_hash_hits: bool = False,
        num_hash_lookahead_tokens: int = 0,
    ) -> None:
        # Match core's alignment requirements for prefix-cacheable groups.
        assert all(
            g.block_size % hash_block_size == 0
            for g in kv_cache_groups
            if g.prefix_cacheable
        ), "block_size must be divisible by hash_block_size"
        assert scheduler_block_size % hash_block_size == 0, (
            f"scheduler_block_size ({scheduler_block_size}) must be a multiple of "
            f"hash_block_size ({hash_block_size})"
        )
        assert all(
            scheduler_block_size % g.block_size == 0
            for g in kv_cache_groups
            if g.prefix_cacheable
        ), "scheduler_block_size must be a multiple of each group's block_size"
        self.kv_cache_groups = kv_cache_groups
        self.mamba_group_ids = {
            group_id
            for group_id, group in enumerate(kv_cache_groups)
            if is_mamba_group(group)
        }
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.hash_block_size = hash_block_size
        self.lcm_block_size = scheduler_block_size
        # Core's decision: whether hits land on the hash unit, below the block.
        self.enable_partial_hash_hits = enable_partial_hash_hits
        # Mirror vLLM core's KVCacheCoordinator.retention_interval.
        self.retention_interval = retention_interval
        self.lookup = SnapshotLookup(
            hash_block_size,
            hash_block_size if enable_partial_hash_hits else scheduler_block_size,
        )
        self.attention_groups = [
            g._replace(manager_config=_coverage_config(g.manager_config))
            for g in prefix_lookup_groups(self.kv_cache_groups)
        ]

    @classmethod
    def from_kv_cache_config(
        cls,
        kv_cache_config: KVCacheConfig,
        vllm_config: "VllmConfig",
        scheduler_block_size: int,
        hash_block_size: int,
    ) -> "MooncakeStoreCoordinator":
        """Build the coordinator the connector's scheduler and workers share.

        Block sizes are DCP-resolved, so a block spans the tokens of one block-table
        entry. Partial hits follow core's hit alignment, which checks every KV
        cache group and its manager, not only the groups the store transfers;
        unset (a config the engine core did not resolve) keeps hits on the
        block.
        """
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        alignment = kv_cache_config.cache_hit_alignment_tokens
        return cls(
            [
                replace(
                    group, block_size=resolve_dcp_kv_block_size(group, dcp_world_size)
                )
                for group in kv_cache_config.prefix_cacheable_groups
            ],
            scheduler_block_size,
            hash_block_size,
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
            retention_interval=kv_cache_config.prefix_cache_retention_interval,
            enable_partial_hash_hits=(
                alignment is not None and alignment < scheduler_block_size
            ),
        )

    def align_lookup_length(self, length: int) -> int:
        return length // self.lookup.alignment * self.lookup.alignment

    def match(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        available: set[tuple[int, bytes]]
        | Mapping[BlockHash, tuple[TailKeyBoundary, ...]],
        *,
        chunk_sizes: Sequence[int] | None = None,
    ) -> tuple[MooncakeLookupResult, tuple[list[bool], ...]]:
        """Plan one load from a batch of block keys or complete snapshots.

        A snapshot index maps each resumable prefix hash to its store tail
        keys. The enclosing store namespace must match this model and layout.
        """
        if isinstance(available, Mapping):
            candidates = self.lookup.candidates(block_hashes, max_length, available)
            length, tails = next(candidates, (0, ()))
            return MooncakeLookupResult(length, tails), self.load_mask(length)

        length = self.lookup.match_blocks(
            block_hashes, max_length, self.attention_groups, available
        )
        masks = self.load_mask(length)
        # A longer stored chunk can supply a shorter KV tail. Preserve the
        # actual key for the transfer without extending the logical hit.
        boundaries = []
        unit = self.hash_block_size
        for gid, mask in enumerate(masks):
            if not mask or not mask[-1]:
                continue
            size = (
                chunk_sizes[gid]
                if chunk_sizes
                else self.kv_cache_groups[gid].block_size
            )
            end = min(cdiv(length, size) * size, len(block_hashes) * unit)
            for p in range(length, end + 1, unit):
                if (gid, bytes(block_hashes[p // unit - 1])) in available:
                    boundaries.append(TailKeyBoundary(gid, p))
                    break
            else:
                raise AssertionError(f"Missing store key for group {gid} at {length}")
        return MooncakeLookupResult(length, tuple(boundaries)), masks

    def load_mask(self, token_len: int) -> tuple[list[bool], ...]:
        """Translate a confirmed prefix into the physical slots to transfer."""
        masks: list[list[bool]] = [[] for _ in self.kv_cache_groups]
        for group in self.attention_groups:
            start, end = group.get_required_context_block_range(token_len, token_len)
            for gid in group.group_ids:
                masks[gid] = [False] * start + [True] * (end - start)
        return tuple(masks)

    def store_mask(
        self,
        aligned_token_len: int,
        start_token: int = 0,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group store masks for the suffix starting at `start_token`.

        `mask[g][i]` is True iff the i-th physical block of group `g` *after*
        `start_token` should be written to the store so a future cache hit
        can consume it. `None` is the all-True sentinel for the suffix.

        Reuses the engine's `SingleTypeKVCacheManager.reachable_block_mask`
        so the store retains exactly the blocks the local prefix cache would.

        Mamba groups are all-False; checkpoint block IDs arrive through
        `SchedulerOutput.kv_connector_block_state.boundary_state_offloads`.
        """
        return self._reachable_masks(
            aligned_token_len,
            start_token,
            retention_interval=self.retention_interval,
            num_prompt_tokens=num_prompt_tokens,
            exclude_mamba=True,
        )

    def lookup_mask(
        self,
        aligned_token_len: int,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group lookup masks.

        `mask[g][i]` is True iff physical block `i` of group `g` should be
        looked up as an aligned hit boundary. `None` is the all-True
        sentinel.
        """
        return self._reachable_masks(
            aligned_token_len,
            0,
            retention_interval=None,
            num_prompt_tokens=None,
        )

    def _reachable_masks(
        self,
        aligned_token_len: int,
        start_token: int,
        *,
        retention_interval: int | None,
        num_prompt_tokens: int | None,
        exclude_mamba: bool = False,
    ) -> tuple[list[bool] | None, ...]:
        mask_alignment = self.lookup.alignment
        assert aligned_token_len % mask_alignment == 0, (
            f"aligned_token_len ({aligned_token_len}) must be a multiple of "
            f"{mask_alignment}"
        )
        reachable_boundaries = (
            ()
            if num_prompt_tokens is None
            else replay_boundaries(
                num_prompt_tokens,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            )
        )
        masks: list[list[bool] | None] = []
        for g_idx, g in enumerate(self.kv_cache_groups):
            end_block = aligned_token_len // g.block_size
            start_block = min(end_block, max(0, cdiv(start_token, g.block_size)))
            if exclude_mamba and g_idx in self.mamba_group_ids:
                masks.append([False] * (end_block - start_block))
                continue
            mask = g.manager_cls.reachable_block_mask(
                start_block=start_block,
                end_block=end_block,
                alignment_tokens=self.lcm_block_size,
                block_size=g.block_size,
                manager_config=_coverage_config(g.manager_config),
                retention_interval=retention_interval,
                reachable_boundaries=reachable_boundaries,
                # Worker initialization has already resolved DCP in this block size.
                dcp_world_size=1,
            )
            if mask is not None:
                assert len(mask) == end_block - start_block
            masks.append(mask)
        return tuple(masks)


def _coverage_config(config: ManagerConfig) -> ManagerConfig:
    """The config whose window covers every block an external hit restores.

    An external SWA hit allocates the MTP re-prefill tail
    (`extra_retained_tokens`) below the window, so lookup, load and store
    must cover it too, as the offloading connector does.
    """
    if (
        isinstance(config.params, SlidingWindowManager.Params)
        and config.params.extra_retained_tokens
    ):
        return config.replace_params(
            sliding_window=config.params.sliding_window
            + config.params.extra_retained_tokens,
            extra_retained_tokens=0,
        )
    return config
