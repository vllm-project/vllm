# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    get_group_id,
)
from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass
class KVToRecord:
    """KV written outside a step's forward, or cached in it, for the workers to
    record. Block IDs are per KV cache group."""

    # Loads of a KV connector finished since the last step, on every worker.
    finished: list[str] = field(default_factory=list)
    # Async loads of requests admitted in this step.
    started: dict[str, list[list[int]]] = field(default_factory=dict)
    # Loads that finish within this step's forward.
    sync: list[list[list[int]]] = field(default_factory=list)
    # Blocks cached since the last step with a forward, which wrote those its
    # schedule cached. Mamba states are recorded only then.
    cached: list[list[int]] = field(default_factory=list)


class KVRecordTracker:
    """Tells the workers which blocks a KV connector loads KV into, and which
    blocks were cached, for them to record that KV before any request's reads of
    it are verified."""

    def __init__(self, kv_cache_manager: KVCacheManager):
        self._kv_cache_manager = kv_cache_manager
        self._news = KVToRecord()
        num_groups = len(kv_cache_manager.kv_cache_config.kv_cache_groups)
        self._cached: list[list[int]] = [[] for _ in range(num_groups)]
        kv_cache_manager.block_pool.on_block_cached = self._block_cached

    @classmethod
    def create(cls, kv_cache_manager: KVCacheManager) -> "KVRecordTracker | None":
        if envs.VLLM_KV_INTEGRITY_CHECK_SAMPLES <= 0:
            return None
        return cls(kv_cache_manager)

    def _block_cached(
        self, block_hash: BlockHashWithGroupId, block: KVCacheBlock
    ) -> None:
        self._cached[get_group_id(block_hash)].append(block.block_id)

    def add_load(
        self, request_id: str, start_token: int, end_token: int, is_async: bool
    ) -> None:
        """Track the load of a request's tokens `[start_token, end_token)`, into
        blocks already allocated to it."""
        block_ids = self._kv_cache_manager.get_block_ids(request_id)
        load = [
            ids[start_token // block_size : cdiv(end_token, block_size)]
            for block_size, ids in zip(
                self._kv_cache_manager.group_block_sizes, block_ids, strict=True
            )
        ]
        if is_async:
            self._news.started[request_id] = load
        else:
            self._news.sync.append(load)

    def load_finished(self, request_id: str) -> None:
        self._news.finished.append(request_id)

    def take(self, has_forward: bool) -> KVToRecord:
        news, self._news = self._news, KVToRecord()
        # Only steps with a forward are checked.
        if has_forward and any(self._cached):
            news.cached, self._cached = self._cached, [[] for _ in self._cached]
        return news


def discard_corrupted_kv(
    kv_cache_manager: KVCacheManager,
    requests: Mapping[str, Request],
    corrupted_kv: dict[str, int] | None,
) -> set[str]:
    """Evict KV that changed after it was written, or was computed from such
    KV, from the prefix cache, and return the requests holding any of it.

    `corrupted_kv` maps requests to the first token position whose KV changed
    (see `vllm/v1/worker/gpu/kv_integrity.py`). From there on, the request's KV
    is bad: changed, or computed from changed KV. So is the KV of any request
    holding one of those blocks, from that block on.

    Cached blocks that these requests do not hold can be bad too: those that a
    partial prefix cache hit copied, and Mamba states. So everything cached for
    the requests' tokens from there on is evicted.
    """
    # Requests that are gone were failed while this step was in flight.
    pending = [(r, pos) for r, pos in (corrupted_kv or {}).items() if r in requests]
    if not pending:
        return set()
    # HiSparse host groups have their own block pool.
    kv_cache_groups = kv_cache_manager.kv_cache_config.kv_cache_groups
    groups = [
        (i, block_size)
        for i, block_size in enumerate(kv_cache_manager.group_block_sizes)
        if not kv_cache_groups[i].host_resident
    ]
    blocks = {req_id: kv_cache_manager.get_blocks(req_id).blocks for req_id in requests}
    # Block ID -> (request, first token position of the block) holding it.
    holders: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
    for req_id, req_blocks in blocks.items():
        for i, block_size in groups:
            for j, block in enumerate(req_blocks[i]):
                if not block.is_null:
                    holders[block.block_id].append((req_id, j * block_size))

    first_bad_pos: dict[str, int] = {}
    bad_block_ids: set[int] = set()
    while pending:
        req_id, pos = pending.pop()
        if first_bad_pos.get(req_id, pos + 1) <= pos:
            continue
        first_bad_pos[req_id] = pos
        for i, block_size in groups:
            for block in blocks[req_id][i][pos // block_size :]:
                if not block.is_null and block.block_id not in bad_block_ids:
                    bad_block_ids.add(block.block_id)
                    pending.extend(holders[block.block_id])

    block_pool = kv_cache_manager.block_pool
    for req_id, pos in first_bad_pos.items():
        # Each hash covers all tokens up to the end of its hash block.
        first_bad_hash = pos // block_pool.hash_block_size
        for block_hash in requests[req_id].block_hashes[first_bad_hash:]:
            for i, _ in groups:
                while cached := block_pool.get_cached_block(block_hash, [i]):
                    bad_block_ids.add(cached[0].block_id)
                    kv_cache_manager.evict_blocks({cached[0].block_id})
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
