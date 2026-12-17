# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Debug check of the scheduler's KV block bookkeeping (`VLLM_KV_BLOCK_CHECK`).

Each step, before it is dispatched, the blocks of its requests are checked
against a shadow record of who holds each block and how much of it was written:

- **Ownership**: a block is not handed out again while a request holds it.
- **Initialization**: the context that a request reads was written since its
  blocks were allocated, by a forward, a copy or a KV connector's load.
- **Prefix**: a prefix-cached block holds the prefix of the request using it.

A block is checked once, when it is added to a request. Covers prefix-cacheable
full, sink and sliding-window attention groups. KV contents are not checked, nor
whether workers follow the scheduler's decisions.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock, get_block_hash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.request import Request

logger = init_logger(__name__)

_SUPPORTED_MANAGERS = (
    FullAttentionManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
)


class KVBlockChecker:
    def __init__(self, kv_cache_manager: KVCacheManager, raise_errors: bool):
        self._pool = kv_cache_manager.block_pool
        # Exact classes: subclasses leave out blocks or move them.
        self._managers = [
            manager
            for manager in kv_cache_manager.coordinator.single_type_managers
            if type(manager) in _SUPPORTED_MANAGERS
            and manager.prefix_cacheable(manager.manager_config)
        ]
        self._raise_errors = raise_errors
        # Block ID -> how many of its leading tokens were written.
        self._num_written: defaultdict[int, int] = defaultdict(int)
        # Block ID -> the requests that hold it, and where in which block table.
        self._holders: defaultdict[
            int, dict[str, tuple[SingleTypeKVCacheManager, list[KVCacheBlock], int]]
        ] = defaultdict(dict)
        # Request ID -> per KV cache group ID, the request's block table and how many
        # of its leading entries were checked. The table is the manager's own list,
        # which is replaced when the request is allocated anew.
        self._checked: defaultdict[str, dict[int, tuple[list[KVCacheBlock], int]]] = (
            defaultdict(dict)
        )

    @classmethod
    def create(cls, kv_cache_manager: KVCacheManager) -> "KVBlockChecker | None":
        if (mode := envs.VLLM_KV_BLOCK_CHECK) is None:
            return None
        if kv_cache_manager.kv_cache_config.hisparse_host_num_blocks is not None:
            # It watches block reuse itself, and keeps reading freed blocks.
            logger.warning("VLLM_KV_BLOCK_CHECK does not support HiSparse.")
            return None
        return cls(kv_cache_manager, raise_errors=mode == "error")

    def add_load(
        self,
        request_id: str,
        num_tokens: int,
        num_computed_tokens: int,
        block_ids: Collection[int] | None,
    ) -> None:
        """Record a KV connector's load of a request's last `num_tokens` computed
        tokens, into `block_ids` or, if None, into every block they span."""
        start = num_computed_tokens - num_tokens
        for manager in self._managers:
            self._write(request_id, manager, start, num_computed_tokens, block_ids)

    def load_failed(self, block_ids: Collection[int]) -> None:
        for block_id in block_ids:
            self._num_written[block_id] = 0

    def check(
        self, scheduler_output: SchedulerOutput, requests: Mapping[str, Request]
    ) -> None:
        """Check a step and record its writes. Call before its tokens are added
        to the requests' computed tokens."""
        for request_id in scheduler_output.finished_req_ids:
            for blocks, _ in self._checked.pop(request_id, {}).values():
                for block in blocks:
                    if (holders := self._holders.get(block.block_id)) is not None:
                        holders.pop(request_id, None)
        for src, dst in scheduler_output.kv_cache_block_copies or ():
            self._num_written[dst] = self._num_written[src]
            self._pool.watch_reuse(dst, self._on_reuse)

        # All writes first: a request can hit blocks that another one fills in
        # this step.
        scheduled = scheduler_output.num_scheduled_tokens
        for request_id, num_tokens in scheduled.items():
            start = requests[request_id].num_computed_tokens
            for manager in self._managers:
                self._write(request_id, manager, start, start + num_tokens)
        for request_id in scheduled:
            for manager in self._managers:
                self._check_new_blocks(requests[request_id], manager)

    def _write(
        self,
        request_id: str,
        manager: SingleTypeKVCacheManager,
        start: int,
        end: int,
        block_ids: Collection[int] | None = None,
    ) -> None:
        """Record that a request's tokens from `start` to `end` are written, only in
        `block_ids` if given."""
        block_size = manager.block_size
        blocks = manager.req_to_blocks[request_id]
        for i in range(start // block_size, cdiv(end, block_size)):
            if (block := blocks[i]).is_null:
                continue
            self._hold(request_id, manager, i)
            num_written = self._num_written[block.block_id]
            # Tokens after a gap don't count, so that the check finds the gap.
            if num_written >= start - i * block_size and (
                block_ids is None or block.block_id in block_ids
            ):
                self._num_written[block.block_id] = max(
                    num_written, min(block_size, end - i * block_size)
                )

    def _check_new_blocks(
        self, request: Request, manager: SingleTypeKVCacheManager
    ) -> None:
        """Check the blocks added to a request since its last check."""
        request_id = request.request_id
        block_size = manager.block_size
        group_id = manager.kv_cache_group_id
        blocks = manager.req_to_blocks[request_id]
        checked_blocks, num_checked = self._checked[request_id].get(group_id, ([], 0))
        if checked_blocks is not blocks:
            num_checked = 0
        self._checked[request_id][group_id] = (blocks, len(blocks))
        for i in range(num_checked, len(blocks)):
            if (block := blocks[i]).is_null:
                continue
            self._hold(request_id, manager, i)
            num_needed = min(block_size, request.num_computed_tokens - i * block_size)
            if (num_written := self._num_written[block.block_id]) < num_needed:
                self._report(
                    f"request {request_id} reads {num_needed} tokens of block "
                    f"{block.block_id} (group {group_id}, position {i}), but only "
                    f"{num_written} were written since the block was allocated"
                )
            if block.block_hash is None or block.block_hash_num_tokens is None:
                continue
            num_hashes = block.block_hash_num_tokens // self._pool.hash_block_size
            if num_hashes <= len(request.block_hashes) and (
                request.block_hashes[num_hashes - 1] != get_block_hash(block.block_hash)
            ):
                self._report(
                    f"request {request_id} uses block {block.block_id} (group "
                    f"{group_id}, position {i}), which is cached for another "
                    f"{block.block_hash_num_tokens}-token prefix"
                )

    def _hold(
        self, request_id: str, manager: SingleTypeKVCacheManager, index: int
    ) -> None:
        blocks = manager.req_to_blocks[request_id]
        block_id = blocks[index].block_id
        self._holders[block_id][request_id] = (manager, blocks, index)
        self._pool.watch_reuse(block_id, self._on_reuse)

    def _on_reuse(self, block: KVCacheBlock) -> None:
        """The pool hands out `block` again."""
        self._num_written.pop(block.block_id, None)
        holders = self._holders.pop(block.block_id, {})
        for request_id, (manager, blocks, index) in holders.items():
            # Freeing a request removes its table; leaving a window nulls entries.
            if (
                manager.req_to_blocks.get(request_id) is blocks
                and blocks[index] is block
            ):
                self._report(
                    f"block {block.block_id} (group {manager.kv_cache_group_id}) is "
                    f"allocated again while request {request_id} holds it at position "
                    f"{index}"
                )

    def _report(self, message: str) -> None:
        message = f"KV block check: {message}."
        if self._raise_errors:
            raise RuntimeError(message)
        logger.error(message)
