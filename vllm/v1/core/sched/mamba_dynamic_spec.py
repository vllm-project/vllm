# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic speculative block sizing and post-verify tail reclamation for
non-prefix-caching Mamba/GDN KV cache groups under dynamic speculative decoding.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager


class MambaDynamicSpecController:
    """Tracks active speculative Mamba block count and reclaims tail blocks.

    Scope (intentionally conservative for safety):
    - Non-prefix-caching MambaManager groups with `max_speculative_blocks > 0`.
    - `dynamic_sd_lookup` configured with `num_scheduled_spec_tokens > 0`.
    - `use_replayssm=False`, `data_parallel_size == 1`,
      `pipeline_parallel_size == 1`, `max_concurrent_batches <= 2`,
      and no KV transfer connector.

    Invariant under `max_concurrent_batches <= 2`:
    Any downshift of `active_spec_blocks` occurs in `schedule()` of the most
    recently scheduled step, so no strictly newer in-flight step can have been
    scheduled with a larger draft width than `active_spec_blocks`.
    """

    def __init__(
        self,
        mamba_managers: list[tuple[int, MambaManager]],
        num_non_mamba_groups: int,
        defer_reclaim: bool,
    ) -> None:
        self.mamba_managers = mamba_managers
        self.num_non_mamba_groups = num_non_mamba_groups
        self.active_spec_blocks: int = max(
            mgr.max_speculative_blocks for _, mgr in mamba_managers
        )
        self.defer_reclaim = defer_reclaim
        self.dirty_reqs: set[str] = set()

    @classmethod
    def maybe_create(
        cls,
        vllm_config: VllmConfig,
        kv_cache_manager: KVCacheManager,
        dynamic_sd_lookup: list[int] | None,
        has_connector: bool,
    ) -> MambaDynamicSpecController | None:
        if (
            dynamic_sd_lookup is None
            or vllm_config.num_scheduled_spec_tokens <= 0
            or vllm_config.cache_config.use_replayssm
            or vllm_config.parallel_config.data_parallel_size != 1
            or vllm_config.parallel_config.pipeline_parallel_size != 1
            or vllm_config.max_concurrent_batches > 2
            or has_connector
            or vllm_config.kv_transfer_config is not None
        ):
            return None

        managers = kv_cache_manager.coordinator.single_type_managers
        mamba_managers = [
            (gid, mgr)
            for gid, mgr in enumerate(managers)
            if isinstance(mgr, MambaManager)
            and not mgr.prefix_caching
            and mgr.max_speculative_blocks > 0
        ]
        if not mamba_managers:
            return None

        return cls(
            mamba_managers=mamba_managers,
            num_non_mamba_groups=len(managers) - len(mamba_managers),
            defer_reclaim=vllm_config.max_concurrent_batches > 1,
        )

    def prepare_step(
        self,
        *,
        running: list[Request],
        num_running: int,
        active_waiting: int,
        max_num_active_reqs: int,
        dynamic_sd_lookup: list[int],
        free_blocks: int,
    ) -> int:
        """Select `k_target` before allocation and clamp upshifts to free blocks."""
        total_demand = min(
            max_num_active_reqs,
            len(dynamic_sd_lookup) - 1,
            max(1, num_running + active_waiting),
        )
        k_target = int(dynamic_sd_lookup[total_demand])

        # Guard running requests that need additional Mamba scratch blocks,
        # reserving 1 block per non-Mamba group per running request as headroom.
        while k_target > 0:
            grow_needed = 0
            for req in running:
                rid = req.request_id
                for _, mgr in self.mamba_managers:
                    blks = mgr.req_to_blocks.get(rid)
                    if blks is None:
                        continue
                    target_len = 1 + min(k_target, mgr.max_speculative_blocks)
                    if len(blks) < target_len:
                        grow_needed += target_len - len(blks)
            if grow_needed == 0:
                break
            headroom = self.num_non_mamba_groups * len(running)
            if grow_needed + headroom <= free_blocks:
                break
            k_target -= 1

        for _, mgr in self.mamba_managers:
            mgr.set_active_speculative_blocks(k_target)
        self.active_spec_blocks = k_target
        return k_target

    def min_batch_spec_capacity(self, req_ids: Iterable[str]) -> int:
        """Return minimum allocated speculative scratch capacity across groups."""
        min_cap = self.active_spec_blocks
        for req_id in req_ids:
            for _, mgr in self.mamba_managers:
                blks = mgr.req_to_blocks.get(req_id)
                if not blks:
                    continue
                min_cap = min(min_cap, len(blks) - 1)
        return max(0, min_cap)

    def build_shrink_map(
        self,
        scheduled_running_reqs: list[Request],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> dict[str, dict[int, int]] | None:
        """Build pre-append row lengths for requests whose Mamba tails shrunk."""
        if not self.dirty_reqs:
            return None
        shrinks: dict[str, dict[int, int]] = {}
        for req in scheduled_running_reqs:
            rid = req.request_id
            if rid not in self.dirty_reqs:
                continue
            nb = req_to_new_blocks.get(rid)
            per_group: dict[int, int] = {}
            for gid, mgr in self.mamba_managers:
                post_len = len(mgr.req_to_blocks.get(rid, ()))
                added = len(nb.blocks[gid]) if nb is not None else 0
                per_group[gid] = max(0, post_len - added)
            shrinks[rid] = per_group
            self.dirty_reqs.discard(rid)
        return shrinks or None

    def reclaim_after_step(
        self,
        *,
        requests: dict[str, Request],
        mamba_verified_k: dict[str, int],
        free_fn: Callable[[list[KVCacheBlock]], None],
    ) -> None:
        """Reclaim dead speculative Mamba tail blocks after a verified drain step."""
        k_active = self.active_spec_blocks
        reclaimed_all: list[KVCacheBlock] = []
        for req_id, k_ver in mamba_verified_k.items():
            if k_ver > k_active:
                continue
            request = requests.get(req_id)
            if (
                request is None
                or request.is_finished()
                or request.status != RequestStatus.RUNNING
                or request.is_prefill_chunk
            ):
                continue
            req_reclaimed: list[KVCacheBlock] = []
            for _, mgr in self.mamba_managers:
                keep = min(k_active, mgr.max_speculative_blocks)
                blks = mgr.req_to_blocks.get(req_id)
                if not blks or len(blks) <= 1 + keep:
                    continue
                req_reclaimed.extend(
                    mgr.reclaim_speculative_blocks(req_id, keep_spec_blocks=keep)
                )
            if req_reclaimed:
                reclaimed_all.extend(req_reclaimed)
                self.dirty_reqs.add(req_id)
        if reclaimed_all:
            free_fn(reclaimed_all[::-1])

    def on_request_removed(self, request_id: str) -> None:
        self.dirty_reqs.discard(request_id)
