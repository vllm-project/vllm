# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded Store lookup, capacity admission, and background embedding loading."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy as copy_request
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

import torch

from .data import TensorSpec, make_embedding_key
from .store_client import (
    _MOONCAKE_TENSOR_HEADER,
    EmbeddingStoreCopy,
    EmbeddingStoreOperationError,
    MooncakeEmbeddingStoreClient,
)

if TYPE_CHECKING:
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.request import Request


@dataclass
class _Lookup:
    expected: dict[str, TensorSpec]
    future: Future[tuple[dict[str, bool], float]]


class StoreLookupPrefetcher:
    def __init__(
        self,
        lookup: Callable[[Mapping[str, TensorSpec]], dict[str, bool]],
        *,
        max_items: int,
        ttl_s: float,
    ) -> None:
        self._lookup = lookup
        self._max_items = max_items
        self._ttl_s = ttl_s
        self._entries: dict[str, _Lookup] = {}
        self._retired: list[_Lookup] = []
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ec-store-lookup"
        )

    def _run(self, expected: Mapping[str, TensorSpec]) -> tuple[dict[str, bool], float]:
        return self._lookup(expected), time.monotonic()

    def submit(self, tag: str, expected: Mapping[str, TensorSpec]) -> bool:
        self._prune()
        if tag in self._entries:
            return True
        count = sum(len(entry.expected) for entry in self._entries.values())
        count += sum(len(entry.expected) for entry in self._retired)
        if not expected or count + len(expected) > self._max_items:
            return False
        snapshot = dict(expected)
        self._entries[tag] = _Lookup(
            snapshot, self._executor.submit(self._run, snapshot)
        )
        return True

    def take(
        self,
        tag: str,
        expected: Mapping[str, TensorSpec],
        *,
        wait: bool = True,
    ) -> dict[str, bool] | None:
        """Consume requested keys, retaining unused results until the original TTL."""
        entry = self._entries.get(tag)
        if entry is None or (not wait and not entry.future.done()):
            return None
        try:
            # No extra scheduling gate: wait only where normal lookup would run.
            result, completed_at = entry.future.result()
        except (EmbeddingStoreOperationError, OSError):
            self.cancel(tag)
            return None
        if time.monotonic() - completed_at > self._ttl_s:
            self.cancel(tag)
            return None
        hints = {
            key: result[key]
            for key, spec in expected.items()
            if entry.expected.get(key) == spec and key in result
        }
        for key in expected:
            entry.expected.pop(key, None)
            result.pop(key, None)
        if not entry.expected:
            self.cancel(tag)
        return hints

    def cancel(self, tag: str) -> None:
        entry = self._entries.pop(tag, None)
        if entry is not None:
            entry.future.cancel()
            if not entry.future.done():
                self._retired.append(entry)

    def _prune(self) -> None:
        self._retired = [entry for entry in self._retired if not entry.future.done()]
        now = time.monotonic()
        for tag, entry in tuple(self._entries.items()):
            if entry.future.done():
                try:
                    _, completed_at = entry.future.result()
                except Exception:
                    self.cancel(tag)
                    continue
                if now - completed_at > self._ttl_s:
                    self.cancel(tag)

    def reset(self) -> None:
        for tag in tuple(self._entries):
            self.cancel(tag)

    def shutdown(self) -> None:
        self.reset()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._retired.clear()


@dataclass(frozen=True)
class StoreLoadSpec:
    identifier: str
    output: TensorSpec
    offset: int
    request_id: str = ""


@dataclass
class _Read:
    load_id: str
    spec: StoreLoadSpec
    waiters: set[str] = field(default_factory=set)
    releases: dict[str, Callable[[bool], None]] = field(default_factory=dict)


class EncoderCacheAllocator:
    """Reserve through the core manager; keep an I/O pin across cancellation."""

    def __init__(self, manager: EncoderCacheManager, compute_budget: int) -> None:
        self._manager = manager
        self._compute_budget = compute_budget

    def select_inputs(self, request: Request, num_computed_tokens: int) -> list[int]:
        """Choose an input prefix that fits current cache capacity, including hits."""
        manager = self._manager
        available = manager.num_freeable_slots
        selected = []
        seen: set[str] = set()
        for i, feature in enumerate(request.mm_features):
            if (
                feature.mm_position.offset + feature.mm_position.length
                <= num_computed_tokens
            ):
                continue
            identifier = feature.identifier
            size = request.get_num_encoder_embeds(i)
            recorded = manager.num_embeds_by_hash.get(identifier)
            if recorded is not None and recorded != size:
                break
            if identifier in seen:
                selected.append(i)
                continue
            seen.add(identifier)
            if manager.get_cached_num_encoder_embeds(request, i) is not None:
                # Earlier hits must survive admission of the missing pictures.
                if identifier in manager.freeable:
                    if size > available:
                        break
                    available -= size
                selected.append(i)
                continue
            if feature.modality != "image":
                break
            if recorded is None:
                if size > available or size > self._compute_budget:
                    break
                available -= size
            selected.append(i)
        return selected

    def __call__(
        self,
        request: Request,
        input_ids: list[int],
        num_computed_tokens: int,
        input_end: int | None = None,
    ) -> dict[str, Callable[[bool], None]] | None:
        """Use normal cache accounting, retaining I/O references until completion."""
        manager = self._manager
        if not input_ids:
            return {}
        remaining = [
            i
            for i, feature in enumerate(request.mm_features)
            if (input_end is None or i <= input_end)
            and feature.mm_position.offset + feature.mm_position.length
            > num_computed_tokens
        ]
        missing = {
            request.mm_features[i].identifier
            for i in remaining
            if manager.get_cached_num_encoder_embeds(request, i) is None
        }
        identifiers = {request.mm_features[i].identifier for i in input_ids}
        if missing != identifiers or len(identifiers) != len(input_ids):
            return None
        if any(
            manager.get_cached_num_encoder_embeds(request, i) is not None
            for i in input_ids
        ):
            return None

        shared = {
            i
            for i in input_ids
            if request.mm_features[i].identifier in manager.num_embeds_by_hash
        }
        if any(
            manager.num_embeds_by_hash[request.mm_features[i].identifier]
            != request.get_num_encoder_embeds(i)
            for i in shared
        ):
            return None
        new = [i for i in input_ids if i not in shared]

        hold = copy_request(request)
        hold.request_id = f"ec-store-load:{uuid.uuid4()}"
        cached = [i for i in remaining if i not in input_ids]
        # Existing hits are part of the group too: do not evict them while
        # making room for its missing pictures.
        for i in cached:
            if manager.get_cached_num_encoder_embeds(
                request, i
            ) != request.get_num_encoder_embeds(i):
                return None
        for i in cached:
            manager.check_and_update_cache(hold, i)
        admitted = False
        try:
            sizes = [request.get_num_encoder_embeds(i) for i in new]
            if sum(sizes) > manager.num_freeable_slots or any(
                size > self._compute_budget for size in sizes
            ):
                return None
            planned = 0
            for i in new:
                if not manager.can_allocate(request, i, self._compute_budget, planned):
                    return None
                planned += request.get_num_encoder_embeds(i)
            for i in new:
                manager.reserve(hold, i)
            admitted = True
        finally:
            if not admitted:
                for i in cached:
                    manager.free_encoder_input(hold, i)

        completed: dict[int, bool] = {}

        def release(success: bool, i: int) -> None:
            completed[i] = success
            if success:
                if i in shared:
                    # The owning load publishes first. Pending shared loads
                    # have no extra cache reference, so a miss can roll back.
                    if not manager.check_and_update_cache(hold, i):
                        raise RuntimeError("Shared Store output was not published")
                else:
                    manager.cache_output(hold, i)
            elif i not in shared and not manager.try_rollback_allocations(hold, [i]):
                raise RuntimeError("Cannot roll back an unfinished Store allocation")
            # Keep every admitted target pinned while siblings are queued or
            # transferring. CPU ranges can be recycled independently.
            if len(completed) != len(input_ids):
                return
            for index, loaded in completed.items():
                if loaded:
                    manager.free_encoder_input(hold, index)
            for index in cached:
                manager.free_encoder_input(hold, index)

        releases: dict[str, Callable[[bool], None]] = {}
        for i in input_ids:
            releases[request.mm_features[i].identifier] = partial(release, i=i)
        return releases


class StoreLoadScheduler:
    """Own receive ranges and normal GPU allocations until loading completes."""

    def __init__(
        self,
        buffer_bytes: int,
        max_items: int,
    ) -> None:
        self._buffer_bytes, self._max_items = buffer_bytes, max_items
        self._sequence = 0
        self._entries: dict[str, _Read] = {}
        self._tried: dict[str, set[str]] = {}
        self._starts: dict[str, StoreLoadSpec] = {}

    def ensure(
        self,
        request_id: str,
        expected: Mapping[str, TensorSpec],
        reserve: Callable[[set[str]], dict[str, Callable[[bool], None]] | None],
    ) -> bool:
        """Admit a GPU group, then dispatch reads as CPU ranges become available."""
        # Keep this request's active prefix intact until its I/O completes.
        if any(request_id in entry.waiters for entry in self._entries.values()):
            return False
        new: dict[str, _Read] = {}
        tried = self._tried.setdefault(request_id, set())
        shared = set(expected) & self._entries.keys()
        if shared:
            for identifier in shared:
                entry = self._entries[identifier]
                if entry.spec.output != expected[identifier]:
                    raise ValueError("Conflicting Store output specifications")
                entry.waiters.add(request_id)
                tried.add(identifier)
        for identifier, output in expected.items():
            if identifier in tried:
                continue
            tried.add(identifier)
            size = _MOONCAKE_TENSOR_HEADER.size + output.nbytes
            if len(self._entries) >= self._max_items or size > self._buffer_bytes:
                continue
            load_id = str(self._sequence)
            self._sequence += 1
            spec = StoreLoadSpec(identifier, output, -1, request_id)
            self._entries[identifier] = _Read(load_id, spec, {request_id})
            new[identifier] = self._entries[identifier]
        # Admit each group once, including groups made entirely of shared reads.
        if new or (
            shared
            and not any(
                request_id in self._entries[identifier].releases
                for identifier in shared
            )
        ):
            releases = (
                reserve(set(expected)) if set(new) | shared == set(expected) else None
            )
            if releases is None:
                for identifier in new:
                    del self._entries[identifier]
            else:
                for identifier, release in releases.items():
                    self._entries[identifier].releases[request_id] = release
        return not any(identifier in self._entries for identifier in expected)

    def pending(self, identifier: str) -> bool:
        return identifier in self._entries

    def complete(self, results: Mapping[str, bool], copied: set[str]) -> set[str]:
        loaded = set()
        for identifier, entry in tuple(self._entries.items()):
            if entry.load_id in copied:
                self._drop(identifier, success=True)
                loaded.add(identifier)
            elif entry.load_id in results and not results[entry.load_id]:
                self._drop(identifier)
        return loaded

    def _drop(self, identifier: str, *, success: bool = False) -> None:
        entry = self._entries.pop(identifier)
        assert entry.releases
        # Publish or roll back the owning reservation before notifying sharers.
        for release in entry.releases.values():
            release(success)

    def request_finished(self, request_id: str) -> None:
        self._tried.pop(request_id, None)
        for identifier, entry in tuple(self._entries.items()):
            if entry.spec.request_id != request_id:
                release = entry.releases.pop(request_id, None)
                if release is not None:
                    release(False)
            entry.waiters.discard(request_id)
            if not entry.waiters and (
                entry.spec.offset < 0 or entry.load_id in self._starts
            ):
                self._starts.pop(entry.load_id, None)
                self._drop(identifier)

    def _dispatch(self) -> None:
        """Dispatch in arrival order, letting active I/O drain for a blocked head."""
        active = sorted(
            (entry for entry in self._entries.values() if entry.spec.offset >= 0),
            key=lambda entry: entry.spec.offset,
        )
        for entry in self._entries.values():
            if entry.spec.offset >= 0:
                continue
            size = _MOONCAKE_TENSOR_HEADER.size + entry.spec.output.nbytes
            offset = 0
            for other in active:
                if offset + size <= other.spec.offset:
                    break
                offset = (
                    other.spec.offset
                    + _MOONCAKE_TENSOR_HEADER.size
                    + other.spec.output.nbytes
                )
            if offset + size > self._buffer_bytes:
                break
            entry.spec = replace(entry.spec, offset=offset)
            self._starts[entry.load_id] = entry.spec
            active.append(entry)
            active.sort(key=lambda item: item.spec.offset)

    def metadata(self) -> dict[str, StoreLoadSpec]:
        self._dispatch()
        starts, self._starts = self._starts, {}
        return starts

    def has_pending(self) -> bool:
        return bool(self._entries)

    def reset(self) -> None:
        """Clear scheduling state at a paused, drained reset boundary."""
        self._entries.clear()
        self._tried.clear()
        self._starts.clear()


class StoreLoadWorker:
    """Read on background threads; copy normally admitted inputs on the caller."""

    def __init__(self, client: MooncakeEmbeddingStoreClient, namespace: str) -> None:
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
        *,
        lookup_hint: bool | None = None,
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
        self._reads[load_id] = spec, self._executor.submit(self._run, spec, lookup_hint)

    def _run(self, spec: StoreLoadSpec, hint: bool | None) -> bool:
        key = make_embedding_key(self._namespace, spec.identifier)
        try:
            return bool(self._client.exists(key) if hint is None else hint) and (
                self._client.read_tensor_into_buffer(key, spec.output, spec.offset)
            )
        except (EmbeddingStoreOperationError, OSError):
            return False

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
