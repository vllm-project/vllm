# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from dataclasses import dataclass

from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadKey


@dataclass(eq=False)
class FSLoadStoreSpec(LoadStoreSpec):
    """Spec for loading/storing KV blocks from a filesystem tier.

    Carries content-addressed OffloadKeys that the worker resolves to
    file paths via a FileMapper.
    """

    keys: list[OffloadKey]

    def select_chunks(self, indices: Sequence[int]) -> "FSLoadStoreSpec":
        return FSLoadStoreSpec([self.keys[i] for i in indices])
