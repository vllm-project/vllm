# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Debug check of the scheduler's KV block bookkeeping (`VLLM_KV_BLOCK_CHECK`).

Each step, before it is dispatched, the blocks of its requests are checked
against a shadow record of who holds each block and how much of it was written:

- **Ownership**: a block is not handed out again while a request holds it.
- **Initialization**: the context that a request reads was written since its
  blocks were allocated, by a forward, a copy or a KV connector's load.
- **Prefix**: a prefix-cached block holds the prefix of the request using it.

Only blocks that a step adds to a request or writes are looked at. Covers
prefix-cacheable full, sink and sliding-window attention groups. KV contents are
not checked, nor whether workers follow the scheduler's decisions.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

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


@dataclass
class _Table:
    """A request's block table in one KV cache group."""

    # The manager's own list, replaced when the request is allocated anew.
    blocks: list[KVCacheBlock] = field(default_factory=list)
    # How many of its leading entries were checked.
    num_checked: int = 0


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
        # Block ID -> the requests that hold it, and where in which table.
        self._holders: defaultdict[
            int, dict[str, tuple[SingleTypeKVCacheManager, list[KVCacheBlock], int]]
        ] = defaultdict(dict)
        # Per request, its tables by KV cache group ID.
        self._tables: dict[str, dict[int, _Table]] = {}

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
            blocks = manager.req_to_blocks[request_id]
            block_size = manager.block_size
            for i in range(start // block_size, cdiv(num_computed_tokens, block_size)):
                if (block := blocks[i]).is_null:
                    continue
                self._hold(request_id, manager, blocks, i)
                if block_ids is None or block.block_id in block_ids:
                    self._num_written[block.block_id] = min(
                        block_size, num_computed_tokens - i * block_size
                    )

    def load_failed(self, block_ids: Collection[int]) -> None:
        for block_id in block_ids:
            self._num_written[block_id] = 0

    def check(
        self, scheduler_output: SchedulerOutput, requests: Mapping[str, Request]
    ) -> None:
        """Check a step and record its writes. Call before its tokens are added
        to the requests' computed tokens."""
        for request_id in scheduler_output.finished_req_ids:
            self._release(request_id)
        for src, dst in scheduler_output.kv_cache_block_copies or ():
            self._num_written[dst] = self._num_written[src]
            self._pool.watch_reuse(dst, self._on_reuse)

        # All writes first: a request can hit blocks that another one fills in
        # this step.
        scheduled = scheduler_output.num_scheduled_tokens
        for request_id, num_tokens in scheduled.items():
            for manager in self._managers:
                self._write(requests[request_id], num_tokens, manager)
        for request_id in scheduled:
            for manager in self._managers:
                self._check_new_blocks(requests[request_id], manager)

    def _write(
        self, request: Request, num_tokens: int, manager: SingleTypeKVCacheManager
    ) -> None:
        start = request.num_computed_tokens
        end = start + num_tokens
        block_size = manager.block_size
        blocks = manager.req_to_blocks[request.request_id]
        for i in range(start // block_size, cdiv(end, block_size)):
            block = blocks[i]
            if block.is_null:
                continue
            self._check_prefix(request, manager, i)
            self._check_written(request, manager, i, start)
            self._hold(request.request_id, manager, blocks, i)
            self._num_written[block.block_id] = max(
                self._num_written[block.block_id], min(block_size, end - i * block_size)
            )

    def _check_new_blocks(
        self, request: Request, manager: SingleTypeKVCacheManager
    ) -> None:
        request_id = request.request_id
        blocks = manager.req_to_blocks[request_id]
        tables = self._tables.setdefault(request_id, {})
        table = tables.setdefault(manager.kv_cache_group_id, _Table())
        if table.blocks is not blocks:
            table.blocks, table.num_checked = blocks, 0
        for i in range(table.num_checked, len(blocks)):
            if not blocks[i].is_null:
                self._check_prefix(request, manager, i)
                self._check_written(request, manager, i, request.num_computed_tokens)
                self._hold(request_id, manager, blocks, i)
        table.num_checked = len(blocks)

    def _check_written(
        self,
        request: Request,
        manager: SingleTypeKVCacheManager,
        index: int,
        num_computed_tokens: int,
    ) -> None:
        """Check that the block at `index` holds the computed tokens it spans."""
        block_size = manager.block_size
        block = manager.req_to_blocks[request.request_id][index]
        num_needed = min(block_size, num_computed_tokens - index * block_size)
        if (num_written := self._num_written[block.block_id]) < num_needed:
            self._report(
                f"request {request.request_id} reads {num_needed} tokens of block "
                f"{block.block_id} (group {manager.kv_cache_group_id}, position "
                f"{index}), but only {num_written} were written since the block was "
                "allocated"
            )

    def _check_prefix(
        self, request: Request, manager: SingleTypeKVCacheManager, index: int
    ) -> None:
        """Check that the block at `index`, if cached, has the request's prefix."""
        block = manager.req_to_blocks[request.request_id][index]
        if block.block_hash is None or block.block_hash_num_tokens is None:
            return
        num_hashes = block.block_hash_num_tokens // self._pool.hash_block_size
        if num_hashes <= len(request.block_hashes) and (
            request.block_hashes[num_hashes - 1] != get_block_hash(block.block_hash)
        ):
            self._report(
                f"request {request.request_id} uses block {block.block_id} (group "
                f"{manager.kv_cache_group_id}, position {index}), which is cached for "
                f"another {block.block_hash_num_tokens}-token prefix"
            )

    def _hold(
        self,
        request_id: str,
        manager: SingleTypeKVCacheManager,
        blocks: list[KVCacheBlock],
        index: int,
    ) -> None:
        block_id = blocks[index].block_id
        self._holders[block_id][request_id] = (manager, blocks, index)
        self._pool.watch_reuse(block_id, self._on_reuse)

    def _release(self, request_id: str) -> None:
        for table in self._tables.pop(request_id, {}).values():
            for block in table.blocks:
                if (holders := self._holders.get(block.block_id)) is not None:
                    holders.pop(request_id, None)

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
