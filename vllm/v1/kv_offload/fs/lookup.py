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
from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.file_mapper import FileMapper


def _batch_exists(paths: list[str]) -> list[bool]:
    if _HAS_BATCH_LOOKUP_C:
        # C extension: GIL released for the entire faccessat() batch.
        return batch_lookup_C(paths)
    return [os.path.exists(path) for path in paths]


class FsAsyncLookupManager(AsyncLookupManager):
    """Async existence checks for files named by a FileMapper."""

    def __init__(
        self, file_mapper: FileMapper, tier_type: str, all_ranks: bool = False
    ) -> None:
        super().__init__(tier_type=tier_type)
        self._file_mapper = file_mapper
        # Direct FS: each worker reads its own file, so a hit needs all of them.
        self._ranks = tuple(file_mapper.ranks) if all_ranks else (file_mapper.rank,)

    def batch_lookup(self, keys: list[OffloadKey]) -> Iterable[bool]:
        fm = self._file_mapper
        if not keys:
            return []
        if len(self._ranks) == 1:
            return _batch_exists(fm.get_file_names(keys, self._ranks[0]))

        suffixes = [fm.get_file_suffix(key) for key in keys]
        found = [True] * len(keys)
        # One rank at a time, probing only keys whose files all exist so far.
        for rank in self._ranks:
            alive = [i for i, hit in enumerate(found) if hit]
            if not alive:
                break
            paths = fm.get_file_names_from_suffixes(suffixes, rank, alive)
            for i, hit in zip(alive, _batch_exists(paths), strict=True):
                found[i] = hit
        return found
