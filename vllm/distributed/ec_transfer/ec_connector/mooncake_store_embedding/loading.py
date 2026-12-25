# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store loading: cache admission, background reads and H2D."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import torch

from vllm.distributed.ec_transfer.ec_connector.async_loading import ECAsyncLoadScheduler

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


class StoreLoadWorker:
    """Read on background threads; copy normally admitted inputs on the caller."""

    def __init__(
        self,
        client: MooncakeEmbeddingStoreClient,
        namespace: str,
    ) -> None:
        self._client, self._namespace = client, namespace
        self._executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="ec-store-get"
        )
        self._reads: dict[str, tuple[StoreLoadSpec, Future[bool]]] = {}
        self._copying: dict[str, EmbeddingStoreCopy] = {}
        self._closed = False

    def submit(
        self,
        load_id: str,
        spec: StoreLoadSpec,
        device: torch.device | str,
    ) -> None:
        if self._closed:
            raise RuntimeError("Store loader is closed")
        if load_id in self._reads:
            return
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
            rejected: Future[bool] = Future()
            rejected.set_result(False)
            self._reads[load_id] = spec, rejected
            return
        self._reads[load_id] = spec, self._executor.submit(self._run, spec)

    def _run(self, spec: StoreLoadSpec) -> bool:
        return _read_embedding(self._client, self._namespace, spec)

    def poll(
        self,
        cache: dict[str, torch.Tensor] | None = None,
        on_loaded: Callable[[torch.Tensor, str], None] | None = None,
    ) -> tuple[dict[str, bool], set[str]]:
        copied: set[str] = set()
        for load_id, copy in tuple(self._copying.items()):
            if self._client.copy_completed(copy) and cache is not None:
                spec, _ = self._reads[load_id]
                cache[spec.identifier] = copy.tensor
                if on_loaded is not None:
                    on_loaded(copy.tensor, spec.identifier)
                del self._copying[load_id]
                del self._reads[load_id]
                copied.add(load_id)
        results = {
            load_id: future.result()
            for load_id, (_, future) in self._reads.items()
            if future.done()
        }
        for load_id, success in results.items():
            if not success:
                del self._reads[load_id]
        return results, copied

    def consume(
        self,
        load_ids: set[str],
        device: torch.device | str,
    ) -> None:
        for load_id in load_ids - self._copying.keys():
            spec, future = self._reads[load_id]
            if not future.done() or not future.result():
                raise RuntimeError("Store input was admitted before its read completed")
            copy = self._client.copy_tensor_from_buffer(
                make_embedding_key(self._namespace, spec.identifier),
                spec.output,
                spec.offset,
                torch.device(device),
            )
            self._copying[load_id] = copy

    def progress(
        self,
        cache: dict[str, torch.Tensor],
        device: torch.device | str,
        on_loaded: Callable[[torch.Tensor, str], None],
    ) -> tuple[dict[str, bool], set[str]]:
        self.consume(
            {
                load_id
                for load_id, (_, future) in self._reads.items()
                if future.done() and future.result()
            },
            device,
        )
        return self.poll(cache, on_loaded)

    def reset(self) -> None:
        """Drain GET/H2D and clear tasks at a paused, drained reset boundary."""
        for _, future in self._reads.values():
            future.result()
        for copy in self._copying.values():
            self._client.copy_completed(copy, wait=True)
        self._copying.clear()
        self._reads.clear()

    def shutdown(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=True)
        self.reset()
