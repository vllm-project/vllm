# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store loading: cache admission, background reads and H2D."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch

from vllm.distributed.ec_transfer.ec_connector.async_loading import (
    ECAsyncLoadScheduler,
    ECAsyncLoadWorker,
)

from .data import StoreLoadSpec as StoreLoadSpec
from .data import TensorSpec, make_embedding_key
from .store_client import (
    _MOONCAKE_TENSOR_HEADER,
    EmbeddingStoreCopy,
    EmbeddingStoreOperationError,
    MooncakeEmbeddingStoreClient,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request


def _read_embedding(client, namespace, spec):
    try:
        return client.read_tensor_into_buffer(
            make_embedding_key(namespace, spec.identifier), spec.output, spec.offset
        )
    except (EmbeddingStoreOperationError, OSError):
        return False


class StoreLoadScheduler(ECAsyncLoadScheduler[TensorSpec]):
    """Fit admitted Store reads into the registered CPU staging buffer."""

    def __init__(
        self,
        buffer_bytes: int,
        describe: Callable[[Request, int], TensorSpec | None],
        lookup: Callable[[Mapping[str, TensorSpec]], set[str]],
    ) -> None:
        super().__init__()
        self._buffer_bytes = buffer_bytes
        self._describe = describe
        self._lookup = lookup
        self._ranges: dict[str, StoreLoadSpec] = {}

    def describe_input(self, request: Request, input_id: int) -> TensorSpec | None:
        return self._describe(request, input_id)

    def lookup(self, expected: Mapping[str, TensorSpec]) -> set[str]:
        return self._lookup(expected)

    def can_load(self, spec: TensorSpec) -> bool:
        return _MOONCAKE_TENSOR_HEADER.size + spec.nbytes <= self._buffer_bytes

    def discard_load(self, load_id: str) -> None:
        self._ranges.pop(load_id, None)

    def metadata(self) -> dict[str, StoreLoadSpec]:
        active = sorted(self._ranges.values(), key=lambda spec: spec.offset)
        starts = {}
        for entry in self._entries.values():
            if entry.dispatched:
                continue
            size = _MOONCAKE_TENSOR_HEADER.size + entry.spec.nbytes
            offset = 0
            for other in active:
                if offset + size <= other.offset:
                    break
                offset = (
                    other.offset + _MOONCAKE_TENSOR_HEADER.size + other.output.nbytes
                )
            if offset + size > self._buffer_bytes:
                break
            spec = StoreLoadSpec(entry.identifier, entry.spec, offset, entry.request_id)
            self._ranges[entry.load_id] = starts[entry.load_id] = spec
            entry.dispatched = True
            active.append(spec)
            active.sort(key=lambda item: item.offset)
        return starts

    def reset(self) -> None:
        super().reset()
        self._ranges.clear()


class StoreLoadWorker(ECAsyncLoadWorker[StoreLoadSpec, EmbeddingStoreCopy]):
    """Provide Mooncake reads and copies to the shared async execution flow."""

    def __init__(
        self,
        client: MooncakeEmbeddingStoreClient,
        namespace: str,
    ) -> None:
        super().__init__(thread_name_prefix="ec-store-get")
        self._client, self._namespace = client, namespace

    def prepare_read(self, spec: StoreLoadSpec, device: torch.device | str) -> bool:
        size = _MOONCAKE_TENSOR_HEADER.size + spec.output.nbytes
        for other, future in self._reads.values():
            if (not future.done() or future.result()) and (
                spec.offset
                < other.offset + _MOONCAKE_TENSOR_HEADER.size + other.output.nbytes
                and other.offset < spec.offset + size
            ):
                raise ValueError("Overlapping Store receive ranges")
        try:
            self._client.prepare_read_buffer(torch.device(device))
        except (EmbeddingStoreOperationError, OSError):
            return False
        return True

    def read(self, spec: StoreLoadSpec) -> bool:
        return _read_embedding(self._client, self._namespace, spec)

    def start_copy(
        self, spec: StoreLoadSpec, device: torch.device | str
    ) -> EmbeddingStoreCopy:
        return self._client.copy_tensor_from_buffer(
            make_embedding_key(self._namespace, spec.identifier),
            spec.output,
            spec.offset,
            torch.device(device),
        )

    def copy_completed(self, copy: EmbeddingStoreCopy, *, wait: bool = False) -> bool:
        return self._client.copy_completed(copy, wait=wait)

    def get_output(
        self, spec: StoreLoadSpec, copy: EmbeddingStoreCopy
    ) -> tuple[str, torch.Tensor]:
        return spec.identifier, copy.tensor
