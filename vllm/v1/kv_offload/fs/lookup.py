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


class FsAsyncLookupManager(AsyncLookupManager):
    """Async existence checks for files named by a FileMapper."""

    def __init__(
        self,
        file_mapper: FileMapper,
        tier_type: str,
        ranks: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(tier_type=tier_type)
        self._file_mapper = file_mapper
        self._ranks = (file_mapper.rank,) if ranks is None else ranks

    def batch_lookup(self, keys: list[OffloadKey]) -> Iterable[bool]:
        fm = self._file_mapper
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
