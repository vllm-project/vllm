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
        self._all_ranks = all_ranks

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        fm = self._file_mapper
        groups = [
            fm.get_all_rank_file_names(k) if self._all_ranks else [fm.get_file_name(k)]
            for k in keys
        ]
        paths = [p for g in groups for p in g]
        if _HAS_BATCH_LOOKUP_C:
            # C extension: GIL released for the entire faccessat() batch.
            found = iter(batch_lookup_C(paths))
        else:
            found = map(os.path.exists, paths)
        return [all([next(found) for _ in g]) for g in groups]
