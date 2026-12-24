# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Async existence checks for content-addressed KV files."""

import os
from collections.abc import Iterable

try:
    from vllm.fs_io_C import batch_lookup as batch_lookup_C

    _HAS_BATCH_LOOKUP_C = True
except ImportError:
    _HAS_BATCH_LOOKUP_C = False

from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.file_mapper import FileMapper


class FsAsyncLookupManager(AsyncLookupManager):
    """Async existence checks for files named by a FileMapper."""

    def __init__(
        self, file_mapper: FileMapper, tier_type: str, all_ranks: bool = False
    ) -> None:
        super().__init__(tier_type=tier_type)
        self._file_mapper = file_mapper
        # Direct FS: each worker reads its own file, so a hit needs all of them.
        self._ranks = tuple(file_mapper.ranks) if all_ranks else (file_mapper.rank,)

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        fm = self._file_mapper
        if fm.source_tp is not None:
            return self._batch_lookup_any_writer_tp(fm, keys)
        found = [True] * len(keys)
        # One rank at a time, probing only keys whose files all exist so far.
        for rank in self._ranks:
            alive = [i for i, hit in enumerate(found) if hit]
            if not alive:
                break
            paths = fm.get_file_names((keys[i] for i in alive), rank)
            if _HAS_BATCH_LOOKUP_C:
                # C extension: GIL released for the entire faccessat() batch.
                hits = batch_lookup_C(paths)
            else:
                hits = map(os.path.exists, paths)
            for i, hit in zip(alive, hits, strict=True):
                found[i] = hit
        return found

    def _batch_lookup_any_writer_tp(
        self, fm: FileMapper, keys: list[OffloadKey]
    ) -> list[bool]:
        """Rank-major canonical pages: a block is present when any compatible
        writer TP published it (the loader then re-maps that writer's layout)."""
        candidates = fm.source_tp_candidates
        paths = [
            fm.get_file_name(key, source_tp=tp) for key in keys for tp in candidates
        ]
        hits = _batch_exists(paths)
        width = len(candidates)
        return [any(hits[i * width : (i + 1) * width]) for i in range(len(keys))]


def _batch_exists(paths: list[str]) -> list[bool]:
    if _HAS_BATCH_LOOKUP_C:
        # C extension: GIL released for the entire faccessat() batch.
        return list(batch_lookup_C(paths))
    return [os.path.exists(path) for path in paths]
