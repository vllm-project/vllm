# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store loading: cache admission, background reads and H2D."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.distributed.ec_transfer.ec_connector.async_loading import (
    ECAsyncLoad,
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
    from vllm.distributed.ec_transfer.ec_connector.base import EncoderCacheReservation
    from vllm.v1.request import Request


class StoreLoadScheduler(ECAsyncLoadScheduler):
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
        self._specs: dict[str, TensorSpec] = {}
        self._ranges: dict[str, StoreLoadSpec] = {}

    def prepare(
        self,
        request: Request,
        input_ids: list[int],
        blocked_input_id: int | None = None,
        *,
        reserve: EncoderCacheReservation,
    ) -> bool:
        if blocked_input_id is not None and (
            request.mm_features[blocked_input_id].identifier in self._entries
        ):
            input_ids = [*input_ids, blocked_input_id]
        selected = []
        try:
            for i in input_ids:
                spec = self._describe(request, i)
                if spec is None:
                    continue
                key = request.mm_features[i].identifier
                if key in self._specs and self._specs[key] != spec:
                    raise ValueError("Conflicting encoder output specifications")
                self._specs[key] = spec
                selected.append(i)
            return super().prepare(request, selected, reserve=reserve)
        finally:
            self._specs = {
                key: spec for key, spec in self._specs.items() if key in self._entries
            }

    def select_loads(self, identifiers: list[str]) -> set[str]:
        expected = {key: self._specs[key] for key in identifiers}
        return {
            key
            for key in self._lookup(expected)
            if _MOONCAKE_TENSOR_HEADER.size + expected[key].nbytes <= self._buffer_bytes
        }

    def discard_load(self, load: ECAsyncLoad) -> None:
        self._ranges.pop(load.load_id, None)
        self._specs.pop(load.identifier, None)

    def metadata(self) -> dict[str, StoreLoadSpec]:
        active = sorted(self._ranges.values(), key=lambda spec: spec.offset)
        starts = {}
        for entry in self._entries.values():
            if entry.dispatched:
                continue
            output = self._specs[entry.identifier]
            size = _MOONCAKE_TENSOR_HEADER.size + output.nbytes
            offset = 0
            for other in active:
                if offset + size <= other.offset:
                    break
                offset = (
                    other.offset + _MOONCAKE_TENSOR_HEADER.size + other.output.nbytes
                )
            if offset + size > self._buffer_bytes:
                break
            spec = StoreLoadSpec(entry.identifier, output, offset, entry.request_id)
            self._ranges[entry.load_id] = starts[entry.load_id] = spec
            entry.dispatched = True
            active.append(spec)
            active.sort(key=lambda item: item.offset)
        return starts

    def reset(self) -> None:
        super().reset()
        self._specs.clear()
        self._ranges.clear()


@dataclass
class _StoreLoad:
    spec: StoreLoadSpec
    device: torch.device
    copy: EmbeddingStoreCopy | None = None


class StoreLoadWorker(ECAsyncLoadWorker):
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

    def load(self, load: _StoreLoad, device: torch.device | str) -> bool:
        spec = load.spec
        try:
            return self._client.read_tensor_into_buffer(
                make_embedding_key(self._namespace, spec.identifier),
                spec.output,
                spec.offset,
            )
        except (EmbeddingStoreOperationError, OSError):
            return False

    def poll_load(
        self, load: _StoreLoad, result: bool
    ) -> tuple[str, torch.Tensor] | None:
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

    def drain_load(self, load: _StoreLoad, result: bool) -> None:
        if load.copy is not None:
            self._client.copy_completed(load.copy, wait=True)
