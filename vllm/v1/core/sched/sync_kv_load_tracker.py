# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

if TYPE_CHECKING:
    from vllm.v1.request import Request


@dataclass(slots=True)
class SyncKVLoadRecord:
    """In-flight synchronous KV load for a single request."""

    step: int
    num_preemptions: int
    block_ids: tuple[list[int], ...]


@dataclass(slots=True)
class _StepDetachedBlocks:
    """Detached Mamba prefill checkpoints and CoW copies queued in one step."""

    step: int
    # (req_id, num_preemptions) -> [(group_id, block_id)]
    detached_by_req: dict[tuple[str, int], list[tuple[int, int]]]
    # (group_id, src_block_id, dst_block_id)
    cow_copies: list[tuple[int, int, int]]


class SyncKVLoadTracker:
    """Tracks in-flight synchronous KV loads and any detached Mamba prefill
    checkpoints or CoW copies created while they are pending.

    On a synchronous KV load failure, detached blocks are no longer present in
    any request's block table, so this tracker propagates taint from failed
    requests and bad blocks to those detached blocks until the step that loaded
    them is retired.
    """

    def __init__(self) -> None:
        self._loads: dict[str, SyncKVLoadRecord] = {}
        self._step_blocks: deque[_StepDetachedBlocks] = deque()

    def __bool__(self) -> bool:
        return bool(self._loads)

    def record_load(
        self,
        req_id: str,
        step: int,
        num_preemptions: int,
        block_ids: tuple[list[int], ...],
    ) -> None:
        self._loads[req_id] = SyncKVLoadRecord(
            step=step,
            num_preemptions=num_preemptions,
            block_ids=block_ids,
        )

    def get_load(self, req_id: str) -> SyncKVLoadRecord | None:
        return self._loads.get(req_id)

    def record_step_blocks(
        self,
        step: int,
        requests: Mapping[str, "Request"],
        mamba_prefill_checkpoints: Mapping[int, Mapping[str, tuple[int, int]]],
        cow_copies_by_group: Mapping[int, list[KVCacheBlockCopy]],
    ) -> None:
        if not self._loads:
            return
        detached_by_req: dict[tuple[str, int], list[tuple[int, int]]] = {}
        for group_id, req_ckpts in mamba_prefill_checkpoints.items():
            for req_id, (_, block_id) in req_ckpts.items():
                epoch = (req_id, requests[req_id].num_preemptions)
                detached_by_req.setdefault(epoch, []).append((group_id, block_id))
        cow_copies = [
            (group_id, copy.src_block_id, copy.dst_block_id)
            for group_id, copies in cow_copies_by_group.items()
            for copy in copies
        ]
        if detached_by_req or cow_copies:
            self._step_blocks.append(
                _StepDetachedBlocks(
                    step=step,
                    detached_by_req=detached_by_req,
                    cow_copies=cow_copies,
                )
            )

    def prune(self, completed_req_ids: Collection[str]) -> None:
        """Retire completed sync loads and drop step history older than any
        remaining in-flight load."""
        for req_id in [r for r in self._loads if r in completed_req_ids]:
            del self._loads[req_id]
        if not self._loads:
            self._step_blocks.clear()
            return
        min_step = min(load.step for load in self._loads.values())
        while self._step_blocks and self._step_blocks[0].step < min_step:
            self._step_blocks.popleft()

    def propagate(
        self,
        bad_block_ids: list[set[int]],
        tainted_req_epochs: set[tuple[str, int]],
        min_step: int,
    ) -> bool:
        """Expand `bad_block_ids` across detached checkpoints and CoW copies
        recorded at or after `min_step`. Returns True if any block was added."""
        changed = False
        for entry in self._step_blocks:
            if entry.step < min_step:
                continue
            for epoch in tainted_req_epochs:
                for group_id, block_id in entry.detached_by_req.get(epoch, ()):
                    if block_id not in bad_block_ids[group_id]:
                        bad_block_ids[group_id].add(block_id)
                        changed = True
            for group_id, src_id, dst_id in entry.cow_copies:
                if (
                    src_id in bad_block_ids[group_id]
                    and dst_id not in bad_block_ids[group_id]
                ):
                    bad_block_ids[group_id].add(dst_id)
                    changed = True
        return changed

    def clear(self) -> None:
        """Clear recorded step blocks (e.g. after a prefix cache reset)."""
        self._step_blocks.clear()
