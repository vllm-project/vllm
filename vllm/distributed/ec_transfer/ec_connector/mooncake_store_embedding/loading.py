# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store loading: cache admission, background reads and H2D."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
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


@dataclass
class _StoreLoad:
    spec: StoreLoadSpec
    device: torch.device
    copy: EmbeddingStoreCopy | None = None


class StoreLoadWorker(ECAsyncLoadWorker[StoreLoadSpec, _StoreLoad]):
    """Read into Mooncake staging, then materialize a usable device output."""

    def __init__(
        self,
        client: MooncakeEmbeddingStoreClient,
        namespace: str,
    ) -> None:
        super().__init__(thread_name_prefix="ec-store-get")
        self._client, self._namespace = client, namespace

    def prepare_load(
        self, spec: StoreLoadSpec, device: torch.device | str
    ) -> _StoreLoad | None:
        size = _MOONCAKE_TENSOR_HEADER.size + spec.output.nbytes
        for load, future in self._loads.values():
            if load is None:
                continue
            other = load.spec
            if (not future.done() or future.result()) and (
                spec.offset
                < other.offset + _MOONCAKE_TENSOR_HEADER.size + other.output.nbytes
                and other.offset < spec.offset + size
            ):
                raise ValueError("Overlapping Store receive ranges")
        try:
            self._client.prepare_read_buffer(torch.device(device))
        except (EmbeddingStoreOperationError, OSError):
            return None
        return _StoreLoad(spec, torch.device(device))

    def load(self, load: _StoreLoad) -> bool:
        spec = load.spec
        try:
            return self._client.read_tensor_into_buffer(
                make_embedding_key(self._namespace, spec.identifier),
                spec.output,
                spec.offset,
            )
        except (EmbeddingStoreOperationError, OSError):
            return False

    def get_output(self, load: _StoreLoad) -> tuple[str, torch.Tensor] | None:
        spec = load.spec
        if load.copy is None:
            load.copy = self._client.copy_tensor_from_buffer(
                make_embedding_key(self._namespace, spec.identifier),
                spec.output,
                spec.offset,
                load.device,
            )
        if not self._client.copy_completed(load.copy):
            return None
        return spec.identifier, load.copy.tensor

    def drain_load(self, load: _StoreLoad) -> None:
        if load.copy is not None:
            self._client.copy_completed(load.copy, wait=True)
