# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshots: resumable prompt prefixes named by their content.

A snapshot at position `m` is the first `m` tokens of a request, at a position
the engine can resume from. How a snapshot keeps each prefix-cacheable KV
cache group depends on the group's manager (`snapshot_group_kind`).
"""

from collections.abc import Sequence
from typing import Literal

from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup

SnapshotResume = Literal["state", "kv_prefix"]
SnapshotGroupKind = Literal["kv", "window", "tail"]

# Exact classes: a subclass of a listed manager (e.g. `SparseSlidingWindowManager`)
# is unsupported until it is listed. Full attention is matched with its
# subclasses in `snapshot_group_kind`.
_SNAPSHOT_GROUP_KINDS: dict[type[SingleTypeKVCacheManager], SnapshotGroupKind] = {
    DFlashSlidingWindowManager: "tail",
    SlidingWindowManager: "window",
    ChunkedLocalAttentionManager: "window",
    MambaManager: "window",
}


def snapshot_group_kind(group: KVCacheGroup) -> SnapshotGroupKind | None:
    """How a snapshot keeps a prefix-cacheable group, or None if snapshot mode
    does not support its manager.

    - `kv`: the KV of the whole prefix (full attention).
    - `window`: the window ending at the snapshot, whatever its size (sliding
      window, chunked local attention, Mamba state).
    - `tail`: nothing. A DFlash or DSpark drafter reads its window only
      before the request's end, so a hit checks those blocks in the pool.
    """
    if issubclass(group.manager_cls, FullAttentionManager):
        return "kv"
    return _SNAPSHOT_GROUP_KINDS.get(group.manager_cls)


def snapshot_resume(groups: Sequence[KVCacheGroup]) -> SnapshotResume:
    """`kv_prefix` if every prefix-cacheable group is a `kv` or `tail` group,
    else `state`."""
    return (
        "kv_prefix"
        if all(snapshot_group_kind(g) in ("kv", "tail") for g in groups)
        else "state"
    )
