# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded Store lookup, capacity admission, and background embedding loading."""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy as copy_request
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import zmq

from vllm import envs

from .data import TensorSpec, make_embedding_key
from .store_client import (
    _MOONCAKE_TENSOR_HEADER,
    EmbeddingStoreCopy,
    EmbeddingStoreOperationError,
    MooncakeEmbeddingStoreClient,
    _estimate_disk_staging_bytes,
)

if TYPE_CHECKING:
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.request import Request


def lookup_address(engine_id: str) -> str:
    """Share one local lookup endpoint between the scheduler and producer worker."""
    digest = hashlib.sha256(engine_id.encode()).hexdigest()[:24]
    return f"ipc://{envs.VLLM_RPC_BASE_PATH}/ec-store-lookup-{digest}"


class StoreLookupServer:
    """Serve existence queries independently of model steps, using the worker Store."""

    def __init__(self, address: str, lookup: Callable[[list[str]], dict[str, bool]]):
        self._context = zmq.Context()
        self._stop = threading.Event()
        self._address, self._lookup = address, lookup
        self._started: Future[None] = Future()
        self._bound = False
        self._thread = threading.Thread(
            target=self._run, name="ec-store-query", daemon=True
        )
        self._thread.start()
        try:
            self._started.result()
        except BaseException:
            self.close()
            raise

    def _run(self) -> None:
        socket = self._context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.bind(self._address)
            self._bound = True
            self._started.set_result(None)
            while not self._stop.is_set():
                if not socket.poll(100):
                    continue
                request = socket.recv_json()
                try:
                    result = self._lookup(request["keys"])
                    response = {"ok": True, "result": result}
                except Exception:
                    response = {"ok": False, "error": "Store lookup failed"}
                socket.send_json(response)
        except BaseException as error:
            if not self._started.done():
                self._started.set_exception(error)
            else:
                raise
        finally:
            socket.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._context.term()
        if self._bound:
            Path(self._address.removeprefix("ipc://")).unlink(missing_ok=True)
            self._bound = False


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
        """At actual use, reuse the lookup or let the caller query normally."""
        entry = self._entries.get(tag)
        if entry is None or (not wait and not entry.future.done()):
            return None
        del self._entries[tag]
        try:
            # No extra scheduling gate: wait only where normal lookup would run.
            result, completed_at = entry.future.result()
        except (EmbeddingStoreOperationError, OSError):
            return None
        if time.monotonic() - completed_at > self._ttl_s:
            return None
        return {
            key: result[key]
            for key, spec in expected.items()
            if entry.expected.get(key) == spec and key in result
        }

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
    token: str
    spec: StoreLoadSpec
    disk_bytes: int
    waiters: set[str] = field(default_factory=set)
    release: Callable[[bool], None] | None = None


class EncoderCacheAllocator:
    """Reserve through the core manager; keep an I/O pin across cancellation."""

    def __init__(self, manager: EncoderCacheManager, compute_budget: int) -> None:
        self._manager = manager
        self._compute_budget = compute_budget

    def __call__(
        self,
        request: Request,
        input_ids: list[int],
        num_computed_tokens: int,
    ) -> dict[str, Callable[[bool], None]] | None:
        """Use normal cache accounting, retaining I/O references until completion."""
        manager = self._manager
        remaining = [
            i
            for i, feature in enumerate(request.mm_features)
            if feature.mm_position.offset + feature.mm_position.length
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
            sizes = [request.get_num_encoder_embeds(i) for i in input_ids]
            if sum(sizes) > manager.num_freeable_slots or any(
                size > self._compute_budget for size in sizes
            ):
                return None
            planned = 0
            for i in input_ids:
                if not manager.can_allocate(request, i, self._compute_budget, planned):
                    return None
                planned += request.get_num_encoder_embeds(i)
            for i in input_ids:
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
                manager.cache_output(hold, i)
            else:
                if not manager.try_rollback_allocations(hold, [i]):
                    raise RuntimeError(
                        "Cannot roll back an unfinished Store allocation"
                    )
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
        disk_budget: int | None,
        disk_use_uring: bool | None,
    ) -> None:
        self._buffer_bytes, self._max_items = buffer_bytes, max_items
        self._disk_budget, self._disk_use_uring = disk_budget, disk_use_uring
        self._sequence = 0
        self._entries: dict[str, _Read] = {}
        self._tried: dict[str, set[str]] = {}
        self._starts: dict[str, StoreLoadSpec] = {}
        self._releases: set[str] = set()

    def ensure(
        self,
        request_id: str,
        expected: Mapping[str, TensorSpec],
        reserve: Callable[[set[str]], dict[str, Callable[[bool], None]] | None],
    ) -> bool:
        """Admit a GPU group, then dispatch reads as CPU ranges become available."""
        all_ready = True
        new: dict[str, _Read] = {}
        tried = self._tried.setdefault(request_id, set())
        shared = set(expected) & self._entries.keys()
        if shared:
            # Finish shared loads before pinning a new dependent group. A
            # failed shared load must remain free to roll back its allocation.
            for identifier in shared:
                entry = self._entries[identifier]
                if entry.spec.output != expected[identifier]:
                    raise ValueError("Conflicting Store output specifications")
                entry.waiters.add(request_id)
                tried.add(identifier)
            return False
        for identifier, output in expected.items():
            if identifier in tried:
                continue
            tried.add(identifier)
            size = _MOONCAKE_TENSOR_HEADER.size + output.nbytes
            disk_bytes = (
                _estimate_disk_staging_bytes(size, use_uring=self._disk_use_uring)
                if self._disk_budget is not None
                else 0
            )
            if (
                len(self._entries) >= self._max_items
                or size > self._buffer_bytes
                or (self._disk_budget is not None and disk_bytes > self._disk_budget)
            ):
                continue
            token = str(self._sequence)
            self._sequence += 1
            spec = StoreLoadSpec(identifier, output, -1, request_id)
            self._entries[identifier] = _Read(token, spec, disk_bytes, {request_id})
            new[identifier] = self._entries[identifier]
        # Admit the GPU group atomically; CPU ranges are assigned per batch.
        if new:
            releases = reserve(set(new)) if set(new) == set(expected) else None
            if releases is None:
                for identifier in new:
                    del self._entries[identifier]
            else:
                for identifier, entry in new.items():
                    entry.release = releases[identifier]
                all_ready = False
        return all_ready

    def pending(self, identifier: str) -> bool:
        return identifier in self._entries

    def complete(self, results: Mapping[str, bool], copied: set[str]) -> set[str]:
        loaded = set()
        for identifier, entry in tuple(self._entries.items()):
            if entry.token in copied:
                self._drop(identifier, success=True)
                loaded.add(identifier)
            elif entry.token in results and not results[entry.token]:
                self._drop(identifier)
        return loaded

    def _drop(self, identifier: str, *, success: bool = False) -> None:
        entry = self._entries.pop(identifier)
        assert entry.release is not None
        entry.release(success)
        self._releases.add(entry.token)

    def request_finished(self, request_id: str) -> None:
        self._tried.pop(request_id, None)
        for identifier, entry in tuple(self._entries.items()):
            entry.waiters.discard(request_id)
            if not entry.waiters and (
                entry.spec.offset < 0 or entry.token in self._starts
            ):
                self._starts.pop(entry.token, None)
                self._drop(identifier)

    def _dispatch(self) -> None:
        """Dispatch in arrival order, letting active I/O drain for a blocked head."""
        active = sorted(
            (entry for entry in self._entries.values() if entry.spec.offset >= 0),
            key=lambda entry: entry.spec.offset,
        )
        disk_bytes = sum(entry.disk_bytes for entry in active)
        for entry in self._entries.values():
            if entry.spec.offset >= 0:
                continue
            if (
                self._disk_budget is not None
                and disk_bytes + entry.disk_bytes > self._disk_budget
            ):
                break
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
            self._starts[entry.token] = entry.spec
            active.append(entry)
            active.sort(key=lambda item: item.spec.offset)
            disk_bytes += entry.disk_bytes

    def metadata(self) -> tuple[dict[str, StoreLoadSpec], set[str]]:
        self._dispatch()
        starts, self._starts = self._starts, {}
        releases, self._releases = self._releases, set()
        return starts, releases

    def has_pending(self) -> bool:
        return bool(self._releases or self._entries)

    def reset(self) -> None:
        """Clear scheduling state at a paused, drained reset boundary."""
        self._releases.update(entry.token for entry in self._entries.values())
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
        self._copied: set[str] = set()
        self._invalidated: set[str] = set()
        self._copying: dict[str, EmbeddingStoreCopy] = {}
        self._closed = False

    def submit(
        self,
        token: str,
        spec: StoreLoadSpec,
        device: torch.device | str,
        *,
        lookup_hint: bool | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("Store loader is closed")
        if token in self._reads or token in self._copied or token in self._invalidated:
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
            self._reads[token] = spec, rejected
            return
        self._reads[token] = spec, self._executor.submit(self._run, spec, lookup_hint)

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
        for token, copy in tuple(self._copying.items()):
            if self._client.copy_completed(copy) and cache is not None:
                spec, _ = self._reads[token]
                cache[spec.identifier] = copy.tensor
                if on_loaded is not None:
                    on_loaded(copy.tensor, spec.identifier)
                del self._copying[token]
                del self._reads[token]
                self._copied.add(token)
        results = {
            token: future.result()
            for token, (_, future) in self._reads.items()
            if future.done()
        }
        results.update(dict.fromkeys(self._invalidated, False))
        return results, set(self._copied)

    def consume(
        self,
        tokens: set[str],
        device: torch.device | str,
    ) -> None:
        for token in tokens - self._copied - self._copying.keys():
            spec, future = self._reads[token]
            if not future.done() or not future.result():
                raise RuntimeError("Store input was admitted before its read completed")
            copy = self._client.copy_tensor_from_buffer(
                make_embedding_key(self._namespace, spec.identifier),
                spec.output,
                spec.offset,
                torch.device(device),
            )
            self._copying[token] = copy

    def progress(
        self,
        cache: dict[str, torch.Tensor],
        device: torch.device | str,
        on_loaded: Callable[[torch.Tensor, str], None],
    ) -> tuple[dict[str, bool], set[str]]:
        self.consume(
            {
                token
                for token, (_, future) in self._reads.items()
                if future.done() and future.result()
            },
            device,
        )
        return self.poll(cache, on_loaded)

    def release(self, tokens: set[str]) -> None:
        for token in tokens:
            if token in self._copying:
                raise RuntimeError("Cannot release an active Store copy")
            read = self._reads.get(token)
            if read is not None:
                if not read[1].done():
                    raise RuntimeError("Cannot release an active Store read")
                read[1].result()
                del self._reads[token]
            self._copied.discard(token)
            self._invalidated.discard(token)

    def reset(self) -> None:
        """Drain GET/H2D and retain failed tokens until the scheduler releases them."""
        for _, future in self._reads.values():
            future.result()
        for copy in self._copying.values():
            self._client.copy_completed(copy, wait=True)
        self._invalidated.update(self._reads)
        self._invalidated.update(self._copied)
        self._copying.clear()
        self._reads.clear()
        self._copied.clear()

    def shutdown(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=True)
        self.reset()
