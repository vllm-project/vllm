# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared helpers for CPU offload tests."""

import contextlib
import mmap
import os

from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalPageMapping,
    CopyRun,
)
from vllm.v1.kv_offload.cpu.common import GroupSlotLayout
from vllm.v1.kv_offload.cpu.memory import CPUOffloadMemoryConfig
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

PAGE_SIZE = mmap.PAGESIZE


def _make_region(
    engine_id: str,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
    num_workers: int = 1,
    rank: int | None = 0,
    barrier=None,
    unlink_owner: bool | None = None,
    join_only: bool = False,
    populate_shard: tuple[int, int] | None = None,
    num_segments: int = 1,
    populate: bool = True,
    mmap_path: str | None = None,
    memory_config: CPUOffloadMemoryConfig | None = None,
) -> SharedOffloadRegion:
    assert cpu_page_size % PAGE_SIZE == 0
    if unlink_owner is None:
        # A caller-supplied path stays until that caller removes it.
        unlink_owner = rank == 0 and mmap_path is None
    return SharedOffloadRegion(
        engine_id=engine_id,
        num_chunks=num_chunks,
        rank=rank,
        kv_bytes_per_chunk=num_workers * cpu_page_size,
        cpu_page_size=cpu_page_size,
        barrier=barrier,
        unlink_owner=unlink_owner,
        join_only=join_only,
        populate_shard=populate_shard,
        num_segments=num_segments,
        populate=populate,
        mmap_path=mmap_path,
        memory_config=memory_config,
    )


def _cleanup_file(path: str) -> None:
    """Best-effort file removal for test teardown."""
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


@contextlib.contextmanager
def _region(engine_id: str, **kwargs):
    """Context manager: create one region, clean up on exit."""
    r = _make_region(engine_id, **kwargs)
    try:
        yield r
    finally:
        r.cleanup()
        _cleanup_file(r.mmap_path)


def _ref(mapping: CanonicalPageMapping, tensor_idx: int = 0) -> CanonicalKVCacheRef:
    return CanonicalKVCacheRef(
        tensor_idx=tensor_idx,
        page_size_bytes=mapping.local_page_size_bytes,
        mapping=mapping,
    )


def _nhd_mapping() -> CanonicalPageMapping:
    # 4-token NHD page at tp=4, rank 2: K and V runs of 4x128B fragments
    runs = (
        CopyRun(0, 256, 128, 4, 128, 512),
        CopyRun(512, 2304, 128, 4, 128, 512),
    )
    return CanonicalPageMapping(4096, 1024, runs, 1, 0, True)


def slot_layouts(
    slot_counts: dict[int, int],
    rank_slot_ids: dict[int, tuple[int, ...]] | None = None,
) -> dict[int, GroupSlotLayout]:
    """Slot layouts by group; by default rank r of a split group uses slot r."""
    rank_slot_ids = rank_slot_ids or {}
    num_ranks = max(
        [len(slots) for slots in rank_slot_ids.values()] or slot_counts.values()
    )
    return {
        group_id: GroupSlotLayout(
            num_slots,
            rank_slot_ids.get(
                group_id, tuple(range(num_slots)) if num_slots > 1 else (0,) * num_ranks
            ),
            (0,) * num_ranks,
        )
        for group_id, num_slots in slot_counts.items()
    }
