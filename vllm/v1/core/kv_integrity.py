# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict
from collections.abc import Collection

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager

logger = init_logger(__name__)


class LoadedKVTracker:
    """Tracks the blocks a KV connector loads KV into, for the workers to record
    that KV before any request's reads of it are verified."""

    def __init__(self, kv_cache_manager: KVCacheManager):
        self._kv_cache_manager = kv_cache_manager
        # Async loads in progress: request -> block IDs per KV cache group.
        self._loading: dict[str, list[list[int]]] = {}
        # Loads for the next forward to record.
        self._loaded: list[list[list[int]]] = []

    @classmethod
    def create(cls, kv_cache_manager: KVCacheManager) -> "LoadedKVTracker | None":
        if envs.VLLM_KV_INTEGRITY_CHECK_SAMPLES <= 0:
            return None
        return cls(kv_cache_manager)

    def add_load(
        self, request_id: str, start_token: int, end_token: int, is_async: bool
    ) -> None:
        """Track the load of a request's tokens `[start_token, end_token)`, into
        blocks already allocated to it."""
        block_ids = self._kv_cache_manager.get_block_ids(request_id)
        groups = self._kv_cache_manager.kv_cache_config.kv_cache_groups
        load = [
            ids[start_token // group.block_size : cdiv(end_token, group.block_size)]
            for group, ids in zip(groups, block_ids, strict=True)
        ]
        if is_async:
            self._loading[request_id] = load
        else:
            # Loaded before the end of this step's forward.
            self._loaded.append(load)

    def load_finished(self, request_id: str) -> None:
        if (load := self._loading.pop(request_id, None)) is not None:
            self._loaded.append(load)

    def take_loaded(self) -> list[list[int]] | None:
        """The block IDs, per KV cache group, to record in the step being
        scheduled, which must run a forward."""
        if not self._loaded:
            return None
        loads, self._loaded = self._loaded, []
        return [sum(group_ids, []) for group_ids in zip(*loads)]


def discard_corrupted_kv(
    kv_cache_manager: KVCacheManager,
    request_ids: Collection[str],
    corrupted_kv: dict[str, int],
) -> set[str]:
    """Evict KV that changed after it was written, or was computed from such
    KV, from the prefix cache, and return the requests holding any of it.

    `corrupted_kv` maps requests to the first token position whose KV changed
    (see `vllm/v1/worker/gpu/kv_integrity.py`). From there on, the request's KV
    is bad: changed, or computed from changed KV. So is the KV of any request
    holding one of those blocks, from that block on.
    """
    if not (
        corrupted_kv := {r: p for r, p in corrupted_kv.items() if r in request_ids}
    ):
        # Only from steps in flight when the requests were failed.
        return set()
    # HiSparse host groups have their own block pool.
    groups = [
        (i, group)
        for i, group in enumerate(kv_cache_manager.kv_cache_config.kv_cache_groups)
        if not group.host_resident
    ]
    blocks = {
        req_id: kv_cache_manager.get_blocks(req_id).blocks for req_id in request_ids
    }
    # Block ID -> (request, first token position of the block) holding it.
    holders: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
    for req_id, req_blocks in blocks.items():
        for i, group in groups:
            for j, block in enumerate(req_blocks[i]):
                if not block.is_null:
                    holders[block.block_id].append((req_id, j * group.block_size))

    first_bad_pos: dict[str, int] = {}
    bad_block_ids: set[int] = set()
    pending = list(corrupted_kv.items())
    while pending:
        req_id, pos = pending.pop()
        if first_bad_pos.get(req_id, pos + 1) <= pos:
            continue
        first_bad_pos[req_id] = pos
        for i, group in groups:
            for block in blocks[req_id][i][pos // group.block_size :]:
                if not block.is_null and block.block_id not in bad_block_ids:
                    bad_block_ids.add(block.block_id)
                    pending.extend(holders[block.block_id])

    kv_cache_manager.evict_blocks(bad_block_ids)
    logger.error(
        "KV cache integrity check: failing %d request(s) that read KV which "
        "changed after it was written, or hold KV computed from it, and evicting "
        "%d block(s) from the prefix cache. Request IDs: %s",
        len(first_bad_pos),
        len(bad_block_ids),
        sorted(first_bad_pos),
    )
    return set(first_bad_pos)
