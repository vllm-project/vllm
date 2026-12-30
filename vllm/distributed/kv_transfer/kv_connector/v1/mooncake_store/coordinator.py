# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External-store cache-hit coordinator for MooncakeStoreConnector."""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    is_mamba_group,
    resolve_dcp_kv_block_size,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    ManagerConfig,
    prefix_lookup_groups,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class ExternalCachedBlockPool:
    """Duck-typed BlockPool backed by a `(group_id, hash)` exists set."""

    def __init__(
        self,
        hash_block_size: int,
        exists: set[tuple[int, bytes]] | None = None,
    ) -> None:
        # ``exists=None`` is used on the recv side where hit_length is already
        # determined and we just want each spec's manager to apply its own mask.
        self._exists = exists
        self.hash_block_size = hash_block_size
        self.null_block = KVCacheBlock(block_id=0)
        # Dummy ID 1 for present block for duck-typing.
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        # Mirrors BlockPool.get_cached_block: hit only when every group_id
        # (groups sharing a spec) has the hash cached.
        if self._exists is None:
            return [self._present_block] * len(group_ids)
        h = bytes(block_hash)
        if all((g, h) in self._exists for g in group_ids):
            return [self._present_block] * len(group_ids)
        return None

    def contains(self, group_id: int, block_hash: BlockHash) -> bool:
        """Return whether a group has a loadable key for this hash."""
        return (
            self._exists is not None and (group_id, bytes(block_hash)) in self._exists
        )


class MooncakeStoreCoordinator:
    """Mirror of `HybridKVCacheCoordinator.find_longest_cache_hit` over an
    `ExternalCachedBlockPool`."""

    def __init__(
        self,
        kv_cache_groups: list[KVCacheGroup],
        scheduler_block_size: int,
        hash_block_size: int,
        retention_interval: int | None = None,
        enable_partial_hash_hits: bool = False,
        num_hash_lookahead_tokens: int = 0,
        store_block_size: int | None = None,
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
        # Only the Store projection changes. Block tables and transfer addresses
        # still use the original (DCP-resolved) group sizes.
        self.physical_block_sizes = tuple(g.block_size for g in kv_cache_groups)
        self.kv_cache_groups = list(kv_cache_groups)
        self.has_packed_groups = False
        self.lcm_block_size = scheduler_block_size
        if store_block_size is not None:
            if type(store_block_size) is not int or store_block_size <= 0:
                raise ValueError(
                    "store_block_size must be a positive integer, "
                    f"got {store_block_size!r}"
                )
            if store_block_size % hash_block_size != 0:
                raise ValueError(
                    f"store_block_size ({store_block_size}) must be a multiple of "
                    f"hash_block_size ({hash_block_size})"
                )
            for i, g in enumerate(kv_cache_groups):
                if not g.prefix_cacheable or is_mamba_group(g):
                    continue
                if g.block_size >= store_block_size:
                    continue
                if store_block_size % g.block_size:
                    raise ValueError(
                        f"store_block_size ({store_block_size}) must be a multiple "
                        f"of group block_size ({g.block_size})"
                    )
                self.kv_cache_groups[i] = replace(g, block_size=store_block_size)
                self.has_packed_groups = True
            if self.has_packed_groups:
                self.lcm_block_size = math.lcm(scheduler_block_size, store_block_size)
            if (
                self.has_packed_groups
                and retention_interval is not None
                and retention_interval > 0
                and retention_interval % store_block_size != 0
            ):
                raise ValueError(
                    f"prefix_cache_retention_interval ({retention_interval}) must "
                    f"be a multiple of store_block_size ({store_block_size})"
                )

        if self.has_packed_groups and enable_partial_hash_hits:
            raise ValueError(
                "store_block_size packing is not supported with partial hash hits "
                "(cache_hit_alignment_tokens < scheduler_block_size)"
            )

        self.mamba_group_ids = {
            group_id
            for group_id, group in enumerate(kv_cache_groups)
            if is_mamba_group(group)
        }
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.hash_block_size = hash_block_size
        # Core's decision: whether hits land on the hash unit, below the block.
        self.enable_partial_hash_hits = enable_partial_hash_hits
        # Mirror vLLM core's KVCacheCoordinator.retention_interval.
        self.retention_interval = retention_interval
        self._verify_and_split_kv_cache_groups()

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
        extra_config = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
            if vllm_config.kv_transfer_config is not None
            else {}
        )
        coord = cls(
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
            store_block_size=extra_config.get("store_block_size"),
        )
        if coord.has_packed_groups and (
            extra_config.get("store_tp_size") is not None
            or extra_config.get("enable_store_tp_lcm") is True
            or extra_config.get("store_chunk_size") is not None
        ):
            raise ValueError(
                "store_block_size cannot be combined with store_tp_size, "
                "enable_store_tp_lcm or store_chunk_size"
            )
        return coord

    def align_lookup_length(self, length: int) -> int:
        alignment = (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.lcm_block_size
        )
        return length // alignment * alignment

    def _verify_and_split_kv_cache_groups(self) -> None:
        """Group the prefix-cacheable groups into joint cache-hit lookups."""
        attention_groups = [
            g._replace(manager_config=_coverage_config(g.manager_config))
            for g in prefix_lookup_groups(self.kv_cache_groups)
        ]
        # Full attention first (matches upstream convergence ordering).
        attention_groups.sort(
            key=lambda g: not issubclass(g.manager_cls, FullAttentionManager)
        )
        self.attention_groups = attention_groups

    def find_longest_cache_hit(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
    ) -> tuple[tuple[list[bool], ...], int]:
        """Returns `(load_mask_per_group, hit_length)`. `mask[g][i]` is True iff
        group `g` populates Store block `i` (e.g. SWA and Mamba tail-only);
        recv-side callers skip False slots.
        """
        blocks_per_group, hit_length = self._find_hit_blocks(
            block_hashes, max_length, cached_block_pool
        )
        masks = tuple(
            [blk is not cached_block_pool.null_block for blk in blocks]
            for blocks in blocks_per_group
        )
        return masks, hit_length

    def load_mask(
        self,
        block_hashes: Sequence[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...]:
        """Per-group load masks: `mask[g][i]` is True iff group `g`'s
        spec would populate Store block `i` at length `token_len`
        (e.g. SWA / Mamba tail-only).
        """
        masks, _ = self.find_longest_cache_hit(
            block_hashes,
            token_len,
            ExternalCachedBlockPool(self.hash_block_size),
        )
        return masks

    def store_mask(
        self,
        aligned_token_len: int,
        start_token: int = 0,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group store masks for the suffix starting at `start_token`.

        `mask[g][i]` is True iff the i-th Store block of group `g` *after*
        `start_token` should be written to the store so a future cache hit
        can consume it. `None` is the all-True sentinel for the suffix.

        Reuses the engine's `SingleTypeKVCacheManager.reachable_block_mask`
        with the per-group Store block sizes.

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

        `mask[g][i]` is True iff Store block `i` of group `g` should be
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
        mask_alignment = (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.lcm_block_size
        )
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

    def _find_hit_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """Converge registered managers' hits as in HybridKVCacheCoordinator."""
        alignment_tokens = (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.lcm_block_size
        )
        if len(self.attention_groups) == 1:
            manager_config, block_size, group_ids = self.attention_groups[0]
            manager_cls = manager_config.manager_cls
            hit_blocks, hit_length = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,  # type: ignore[arg-type]
                max_length=max_length,
                kv_cache_group_ids=group_ids,
                block_pool=cast(BlockPool, cached_block_pool),
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=alignment_tokens,
            )
            num_groups = len(self.kv_cache_groups)
            blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
            for gid, blks in zip(group_ids, hit_blocks, strict=True):
                blocks_by_group[gid] = blks
            return tuple(blocks_by_group), hit_length

        num_groups = len(self.kv_cache_groups)
        hit_length = max_length
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        is_simple_hybrid = len(self.attention_groups) == 2 and issubclass(
            self.attention_groups[0].manager_cls, FullAttentionManager
        )

        while True:
            curr_hit_length = hit_length

            for manager_config, block_size, group_ids in self.attention_groups:
                manager_cls = manager_config.manager_cls
                first_group_id = group_ids[0]
                cached = hit_blocks_by_group[first_group_id]
                if issubclass(manager_cls, FullAttentionManager) and cached is not None:
                    continue

                hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                    block_hashes=block_hashes,  # type: ignore[arg-type]
                    max_length=curr_hit_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=cast(BlockPool, cached_block_pool),
                    block_size=block_size,
                    manager_config=manager_config,
                    alignment_tokens=alignment_tokens,
                )
                curr_hit_length = _new_hit_length
                for gid, blocks in zip(group_ids, hit_blocks, strict=True):
                    hit_blocks_by_group[gid] = blocks

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate full-attention hit_blocks to final converged length;
        # other specs already trim themselves inside their hit logic. cdiv keeps
        # the partial tail block when hit_length is not block-aligned.
        for group in self.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            num_blocks = cdiv(hit_length, group.block_size)
            for group_id in group.group_ids:
                full_blks = hit_blocks_by_group[group_id]
                assert full_blks is not None
                del full_blks[num_blocks:]

        return (
            tuple(blks if blks is not None else [] for blks in hit_blocks_by_group),
            hit_length,
        )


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
