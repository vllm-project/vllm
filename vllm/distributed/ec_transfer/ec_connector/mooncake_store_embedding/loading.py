# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store loading: admission, payload prefetch, shared CPU memory and H2D."""

from __future__ import annotations

import array
import fcntl
import json
import mmap
import os
import socket
import struct
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy as copy_request
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from .data import StoreLoadSpec as StoreLoadSpec
from .data import TensorSpec, make_embedding_key
from .store_client import (
    _MOONCAKE_TENSOR_HEADER,
    EmbeddingStoreCopy,
    EmbeddingStoreOperationError,
    MooncakeEmbeddingStoreClient,
    create_mooncake_embedding_prefetch_client,
)

if TYPE_CHECKING:
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.request import Request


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
        self._active_requests: dict[str, Request | None] = {}

    def request_finished(self, request_id: str) -> None:
        if request_id in self._active_requests:
            self._active_requests[request_id] = None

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

        self._active_requests[request.request_id] = request
        completed: dict[int, bool] = {}

        def transfer_reference(index: int) -> None:
            target = self._active_requests.get(request.request_id)
            if target is None or target.is_finished():
                return
            identifier = request.mm_features[index].identifier
            for position in remaining:
                if request.mm_features[
                    position
                ].identifier == identifier and not manager.check_and_update_cache(
                    target, position
                ):
                    raise RuntimeError(
                        "Restored Store output disappeared before handoff"
                    )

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
                transfer_reference(i)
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
                transfer_reference(index)
                manager.free_encoder_input(hold, index)
            self._active_requests.pop(request.request_id, None)

        releases: dict[str, Callable[[bool], None]] = {}
        for i in input_ids:
            releases[request.mm_features[i].identifier] = partial(release, i=i)
        return releases


class StoreLoadScheduler:
    """Own receive ranges and normal GPU allocations until loading completes."""

    def __init__(
        self,
        buffer_bytes: int,
    ) -> None:
        self._buffer_bytes = buffer_bytes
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
            if size > self._buffer_bytes:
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

    def consume_misses(self, request_id, identifiers):
        """Remember request-scoped negative GETs before GPU admission."""
        if any(identifier in self._entries for identifier in identifiers):
            raise RuntimeError("Cannot bypass an active Store load")
        self._tried.setdefault(request_id, set()).update(identifiers)

    def pending(self, identifier: str) -> bool:
        return identifier in self._entries

    def pending_starts(
        self, request_id: str, identifiers: Mapping[str, TensorSpec]
    ) -> dict[str, StoreLoadSpec]:
        """Inspect this request's queued loads without dispatching new reads."""
        return {
            entry.load_id: entry.spec
            for identifier in identifiers
            if (entry := self._entries.get(identifier)) is not None
            and request_id in entry.waiters
            and entry.load_id in self._starts
        }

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
        self._starts.pop(entry.load_id, None)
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

    def metadata(self, ready=None) -> dict[str, StoreLoadSpec]:
        self._dispatch()
        starts = {
            key: spec
            for key, spec in self._starts.items()
            if ready is None or ready(key, spec)
        }
        for key in starts:
            del self._starts[key]
        return starts

    def live_load_ids(self):
        return {entry.load_id for entry in self._entries.values()}

    def has_pending(self) -> bool:
        return bool(self._entries)

    def reset(self) -> None:
        """Clear scheduling state at a paused, drained reset boundary."""
        self._entries.clear()
        self._tried.clear()
        self._starts.clear()


class StoreLoadWorker:
    """Read on background threads; copy normally admitted inputs on the caller."""

    def __init__(
        self,
        client: MooncakeEmbeddingStoreClient,
        namespace: str,
    ) -> None:
        self._client, self._namespace = client, namespace
        self._publishing_store_identifier: str | None = None
        self._shared_sources: dict[str, object] = {}
        self._shared_readers: dict[str, object] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="ec-store-get"
        )
        self._reads: dict[str, tuple[StoreLoadSpec, Future[bool]]] = {}
        self._copying: dict[str, EmbeddingStoreCopy] = {}
        self._closed = False

    def _copy_client(self, load_id):
        source = self._shared_sources.get(load_id)
        return source.client if source is not None else self._client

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
        for other_id, (other, future) in self._reads.items():
            if other_id in self._shared_sources:
                continue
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
        key = make_embedding_key(self._namespace, spec.identifier)
        try:
            # GET reports a missing object itself; do not issue an EXISTS RPC.
            return self._client.read_tensor_into_buffer(key, spec.output, spec.offset)
        except (EmbeddingStoreOperationError, OSError):
            return False

    def poll(
        self,
        cache: dict[str, torch.Tensor] | None = None,
        on_loaded: Callable[[torch.Tensor, str], None] | None = None,
    ) -> tuple[dict[str, bool], set[str]]:
        copied: set[str] = set()
        for load_id, copy in tuple(self._copying.items()):
            if self._copy_client(load_id).copy_completed(copy) and cache is not None:
                spec, _ = self._reads[load_id]
                cache[spec.identifier] = copy.tensor
                if on_loaded is not None:
                    self._publishing_store_identifier = spec.identifier
                    try:
                        on_loaded(copy.tensor, spec.identifier)
                    finally:
                        self._publishing_store_identifier = None
                del self._copying[load_id]
                del self._reads[load_id]
                self._shared_sources.pop(load_id, None)
                copied.add(load_id)
        results = {
            load_id: future.result()
            for load_id, (_, future) in self._reads.items()
            if future.done()
        }
        for load_id, success in results.items():
            if not success:
                del self._reads[load_id]
                self._shared_sources.pop(load_id, None)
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
            copy = self._copy_client(load_id).copy_tensor_from_buffer(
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
        for load_id, copy in self._copying.items():
            self._copy_client(load_id).copy_completed(copy, wait=True)
        self._copying.clear()
        self._reads.clear()
        self._shared_sources.clear()
        for reader in self._shared_readers.values():
            reader.close()
        self._shared_readers.clear()

    def shutdown(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=True)
        self.reset()


_RETAINED_REGIONS = []


@dataclass(frozen=True)
class MemfdDescriptor:
    engine_id: str
    size: int
    address: str


class MemfdRegion:
    """One shared CPU allocation. No CUDA calls on the creator/Scheduler."""

    def __init__(self, size):
        if type(size) is not int or size <= 0:
            raise ValueError("memfd size must be positive")
        identity = uuid.uuid4().hex
        self.descriptor = MemfdDescriptor(identity, size, "\0ec-store-" + identity)
        self._fd = os.memfd_create(
            "ec-store-" + identity, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
        )
        self._mapping = self.blocks = None
        self._is_pinned = False
        self._stop = threading.Event()
        self._server = self._thread = None
        try:
            os.ftruncate(self._fd, size)
            fcntl.fcntl(
                self._fd,
                fcntl.F_ADD_SEALS,
                fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL,
            )
            self._map(size)
            self._server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self._server.bind(self.descriptor.address)
            self._server.listen(8)
            self._server.settimeout(0.2)
            self._thread = threading.Thread(
                target=self._serve, name="ec-memfd-handles", daemon=True
            )
            self._thread.start()
        except BaseException:
            self.cleanup()
            raise

    def _map(self, size):
        self._mapping = mmap.mmap(self._fd, size, access=mmap.ACCESS_WRITE)
        self.blocks = torch.frombuffer(self._mapping, dtype=torch.uint8, count=size)

    def _serve(self):
        while not self._stop.is_set():
            try:
                connection, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._stop.is_set():
                    return
                raise
            with connection:
                connection.settimeout(2)
                try:
                    _, uid, _ = struct.unpack(
                        "3i",
                        connection.getsockopt(
                            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
                        ),
                    )
                    if uid != os.getuid():
                        continue
                    request = json.loads(connection.recv(1024))
                    if request != {"engine_id": self.descriptor.engine_id}:
                        continue
                    payload = json.dumps(
                        {
                            "engine_id": self.descriptor.engine_id,
                            "size": self.descriptor.size,
                        }
                    ).encode()
                    connection.sendmsg(
                        [payload],
                        [
                            (
                                socket.SOL_SOCKET,
                                socket.SCM_RIGHTS,
                                array.array("i", [self._fd]),
                            )
                        ],
                    )
                except (OSError, ValueError):
                    continue

    @classmethod
    def attach(cls, descriptor):
        result = cls.__new__(cls)
        result.descriptor = descriptor
        result._fd = None
        result._mapping = result.blocks = None
        result._server = result._thread = None
        result._stop = threading.Event()
        result._is_pinned = False
        received = []
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as connection:
                connection.settimeout(10)
                connection.connect(descriptor.address)
                connection.send(
                    json.dumps({"engine_id": descriptor.engine_id}).encode()
                )
                payload, ancillary, flags, _ = connection.recvmsg(
                    1024,
                    socket.CMSG_SPACE(4 * array.array("i").itemsize),
                    socket.MSG_CMSG_CLOEXEC,
                )
                for level, kind, data in ancillary:
                    if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                        values = array.array("i")
                        values.frombytes(
                            data[: len(data) - len(data) % values.itemsize]
                        )
                        received.extend(values)
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(received) != 1:
                    raise RuntimeError("Invalid memfd descriptor reply")
                if json.loads(payload) != {
                    "engine_id": descriptor.engine_id,
                    "size": descriptor.size,
                }:
                    raise RuntimeError("Memfd identity mismatch")
                result._fd = received.pop()
                if os.fstat(result._fd).st_size != descriptor.size:
                    raise RuntimeError("Memfd size mismatch")
                seals = fcntl.fcntl(result._fd, fcntl.F_GET_SEALS)
                if (
                    seals & (fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
                    != fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
                ):
                    raise RuntimeError("Unsealed shared region")
                result._map(descriptor.size)
            return result
        except BaseException:
            for fd in received:
                os.close(fd)
            result.cleanup()
            raise

    def pin_memory(self):
        if self._is_pinned:
            return
        code = torch.cuda.cudart().cudaHostRegister(
            self.blocks.data_ptr(), self.descriptor.size, 0
        )
        if code != 0:
            raise RuntimeError(f"memfd CUDA host registration failed: {code}")
        self._is_pinned = True

    def cleanup(self):
        self._stop.set()
        if self._server is not None:
            self._server.close()
        if self._thread is not None:
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                raise RuntimeError("Memfd handle server did not stop")
        if self._is_pinned:
            code = torch.cuda.cudart().cudaHostUnregister(self.blocks.data_ptr())
            if code != 0:
                if self not in _RETAINED_REGIONS:
                    _RETAINED_REGIONS.append(self)
                raise RuntimeError(
                    f"memfd CUDA unregister failed; retaining mapping: {code}"
                )
            self._is_pinned = False
        self.blocks = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


@dataclass
class _Entry:
    spec: Any
    future: Future[bool]
    request_ids: set[str]
    users: int = 0


class EmbeddingPrefetchBuffer:
    """Manage prefetch and demand ranges in one bounded registered CPU pool."""

    def __init__(
        self,
        read: Callable[..., bool],
        *,
        start: int,
        size: int,
        workers: int = 2,
        byte_limit: int | None = None,
    ) -> None:
        self._read = read
        self.start, self.size = start, size
        self.byte_limit = size if byte_limit is None else byte_limit
        if not 0 < self.byte_limit <= size:
            raise ValueError("Prefetch quota must fit within shared CPU pool")
        self._request_keys: dict[str, tuple[str, ...]] = {}
        self._demand_ranges: dict[str, tuple[int, int]] = {}
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._pending: OrderedDict[str, tuple[Any, set[str]]] = OrderedDict()
        self._consumed: set[tuple[str, str]] = set()
        self._consumed_requests: dict[str, set[str]] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="ec-store-prefetch"
        )
        self._closed = False
        self._counts = dict.fromkeys(
            (
                "submitted",
                "reclaimed_for_demand",
                "deferred_checks",
                "refills",
                "pending_cancelled",
                "ready_hits",
                "joined_inflight",
                "demand_misses",
                "negative_hits",
                "discarded_ready",
                "released_after_copy",
                "released_on_finish",
                "released_unused",
                "capacity_skips",
                "completed",
                "misses",
                "cancelled",
                "peak_bytes",
            ),
            0,
        )

    @staticmethod
    def _size(spec: Any) -> int:
        return 24 + spec.output.nbytes

    def _occupied(self, entry: _Entry) -> int:
        # A confirmed miss has no payload to protect. Keep only its bounded,
        # request-scoped result until demand consumes it or the request finishes.
        if entry.future.done():
            if entry.future.cancelled():
                return 0
            # An exceptional GET retains its range until the fatal error is
            # surfaced by _prune/reset; accounting must never mark it reusable.
            if entry.future.exception() is None and not entry.future.result():
                return 0
        return self._size(entry.spec)

    def _prune(self) -> None:
        for key, entry in tuple(self._entries.items()):
            if not entry.future.done() or entry.users:
                continue
            if entry.future.cancelled():
                del self._entries[key]
            elif not entry.future.result() and entry.request_ids:
                continue
            elif not entry.request_ids:
                del self._entries[key]
                self._counts["released_on_finish"] += 1

    def _offset(self, size: int) -> int | None:
        ranges = [
            (entry.spec.offset, self._occupied(entry))
            for entry in self._entries.values()
            if self._occupied(entry)
        ]
        ranges.extend(self._demand_ranges.values())
        offset = self.start
        for begin, length in sorted(ranges):
            if offset + size <= begin:
                return offset
            offset = max(offset, begin + length)
        return offset if offset + size <= self.start + self.size else None

    def reserve_demand(self, load_id, spec):
        """Formal reads use any free range and may reclaim unused speculation."""
        with self._lock:
            if self._closed:
                return None
            self._prune()
            if load_id in self._demand_ranges:
                return replace(spec, offset=self._demand_ranges[load_id][0])
            size = self._size(spec)
            if size > self.size:
                return None
            offset = self._offset(size)
            if offset is None:
                for identifier, entry in tuple(self._entries.items()):
                    if entry.users:
                        continue
                    if not entry.future.done() and not entry.future.cancel():
                        continue  # native GET still owns this range
                    if not entry.future.cancelled():
                        entry.future.result()  # unsafe completion is fatal
                    del self._entries[identifier]
                    self._counts["reclaimed_for_demand"] += 1
                    offset = self._offset(size)
                    if offset is not None:
                        break
            if offset is None:
                return None
            self._demand_ranges[load_id] = offset, size
            self._update_peak()
            return replace(spec, offset=offset)

    def release_demand(self, load_id):
        with self._lock:
            self._demand_ranges.pop(load_id)
            self._pump_locked()

    def _update_peak(self):
        used = sum(self._occupied(entry) for entry in self._entries.values())
        used += sum(size for _, size in self._demand_ranges.values())
        self._counts["peak_bytes"] = max(self._counts["peak_bytes"], used)

    def _submit_locked(self, spec: Any) -> bool:
        if self._closed:
            return False
        self._prune()
        existing = self._entries.get(spec.identifier)
        if (
            existing is not None
            and existing.future.done()
            and not existing.future.result()
            and spec.request_id not in existing.request_ids
        ):
            # A different request must retry: another Encoder may have
            # published this object since the earlier speculative miss.
            if existing.users:
                self._counts["capacity_skips"] += 1
                return False
            del self._entries[spec.identifier]
            existing = None
        if existing is not None:
            if existing.spec.output != spec.output:
                raise ValueError("Conflicting Store prefetch tensor specification")
            existing.request_ids.add(spec.request_id)
            self._entries.move_to_end(spec.identifier)
            return True
        size = self._size(spec)
        if (
            size > self.byte_limit
            or sum(self._occupied(entry) for entry in self._entries.values()) + size
            > self.byte_limit
        ):
            self._counts["capacity_skips"] += 1
            return False
        offset = self._offset(size)
        if offset is None:
            self._counts["capacity_skips"] += 1
            return False
        spec = replace(spec, offset=offset)
        future = self._executor.submit(self._run, spec)
        self._entries[spec.identifier] = _Entry(spec, future, {spec.request_id})
        self._counts["submitted"] += 1
        self._update_peak()
        return True

    def enqueue_request(self, request_id, outputs, skip_identifiers=()):
        """Append new requirements once; the pending FIFO survives byte backpressure."""
        with self._lock:
            if request_id in self._request_keys:
                return
            self._prune()
            self._request_keys[request_id] = tuple(outputs)
            for identifier, output in outputs.items():
                if (request_id, identifier) in self._consumed:
                    # Formal demand already took over, even if its GET finished.
                    continue
                if identifier in skip_identifiers:
                    self._mark_consumed(request_id, identifier)
                    continue
                spec = StoreLoadSpec(identifier, output, -1, request_id)
                if self._size(spec) > self.byte_limit:
                    continue
                existing = self._entries.get(identifier)
                if existing is not None:
                    if existing.spec.output != output:
                        raise ValueError("Conflicting Store prefetch specification")
                    if (
                        existing.future.done()
                        and not existing.future.result()
                        and request_id not in existing.request_ids
                    ):
                        if not existing.users:
                            del self._entries[identifier]
                        else:
                            existing = None  # append a retry after the old lease
                    else:
                        existing.request_ids.add(request_id)
                        continue
                if identifier in self._pending:
                    previous, requests = self._pending[identifier]
                    if previous.output != output:
                        raise ValueError("Conflicting Store prefetch specification")
                    requests.add(request_id)
                else:
                    self._pending[identifier] = spec, {request_id}
            self._pump_locked()

    def cancel_request(self, request_id):
        with self._lock:
            for identifier in self._consumed_requests.pop(request_id, ()):
                self._consumed.discard((request_id, identifier))
            for identifier in self._request_keys.pop(request_id, ()):
                pending = self._pending.get(identifier)
                if pending is not None:
                    pending[1].discard(request_id)
                    if not pending[1]:
                        del self._pending[identifier]
                        self._counts["pending_cancelled"] += 1
                entry = self._entries.get(identifier)
                if entry is not None:
                    entry.request_ids.discard(request_id)
                    if (
                        not entry.request_ids
                        and not entry.users
                        and entry.future.cancel()
                    ):
                        self._counts["cancelled"] += 1
            self._prune()
            self._pump_locked()

    def _pump_locked(self) -> None:
        if self._closed:
            return
        # Inspect only the queue head and accepted items, never copy/scan the
        # whole pending queue whenever a single CPU range becomes available.
        while self._pending:
            identifier, (spec, requests) = next(iter(self._pending.items()))
            if identifier in self._entries:
                break
            self._counts["deferred_checks"] += 1
            if not self._submit_locked(spec):
                break
            self._entries[identifier].request_ids.update(requests)
            del self._pending[identifier]
            self._counts["refills"] += 1

    def discard_pending(self) -> None:
        with self._lock:
            self._pending.clear()

    def _run(self, spec: Any) -> bool:
        result = self._read(spec)
        with self._lock:
            self._counts["completed" if result else "misses"] += 1
        return result

    def _mark_consumed(self, request_id, identifier):
        self._consumed.add((request_id, identifier))
        self._consumed_requests.setdefault(request_id, set()).add(identifier)

    def consume_completed_misses(self, request_id, expected):
        """Consume an entirely negative request group without borrowing buffers.

        Partial groups retain normal group reservation and mixed-hit semantics.
        Never reuse a negative result for a request that did not issue that GET.
        """
        if not expected:
            return False
        with self._lock:
            for identifier, output in expected.items():
                entry = self._entries.get(identifier)
                if (
                    entry is None
                    or request_id not in entry.request_ids
                    or entry.users
                    or not entry.future.done()
                    or entry.future.cancelled()
                ):
                    return False
                if entry.spec.output != output:
                    raise ValueError("Conflicting Store prefetch tensor specification")
                if entry.future.result():
                    return False
            for identifier in expected:
                self._mark_consumed(request_id, identifier)
                self._entries[identifier].request_ids.discard(request_id)
            self._prune()
            self._pump_locked()
            return True

    def acquire(self, spec: Any) -> tuple[Any, Future[bool]] | None:
        with self._lock:
            self._prune()
            self._mark_consumed(spec.request_id, spec.identifier)
            pending = self._pending.get(spec.identifier)
            if pending is not None:
                for request_id in pending[1]:
                    self._mark_consumed(request_id, spec.identifier)
                del self._pending[spec.identifier]
            entry = self._entries.get(spec.identifier)
            if entry is None or (
                entry.future.done()
                and not entry.future.result()
                and spec.request_id not in entry.request_ids
            ):
                self._counts["demand_misses"] += 1
                return None
            if entry.spec.output != spec.output:
                raise ValueError("Conflicting Store prefetch tensor specification")
            for request_id in entry.request_ids:
                self._mark_consumed(request_id, spec.identifier)
            entry.users += 1
            self._entries.move_to_end(spec.identifier)
            self._counts[
                ("ready_hits" if entry.future.result() else "negative_hits")
                if entry.future.done()
                else "joined_inflight"
            ] += 1
            return replace(spec, offset=entry.spec.offset), entry.future

    def release(self, identifier: str, *, copied: bool = False) -> None:
        with self._lock:
            entry = self._entries[identifier]
            if entry.users <= 0:
                raise RuntimeError("Store prefetch lease released twice")
            if not entry.future.done():
                raise RuntimeError("Release while Store prefetch GET is still running")
            entry.users -= 1
            if not entry.users:
                # All copies using these bytes are confirmed complete. This is
                # a one-use staging buffer, not a reusable embedding cache.
                # Propagate an uncertain-I/O exception before relinquishing bytes.
                if not entry.future.cancelled():
                    entry.future.result()
                del self._entries[identifier]
                self._counts[
                    "released_after_copy" if copied else "released_unused"
                ] += 1
            self._prune()
            self._pump_locked()

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._prune()
            return {
                **self._counts,
                "active_reads": sum(
                    not e.future.done() for e in self._entries.values()
                ),
                "active_unleased_reads": sum(
                    not e.future.done() and not e.users for e in self._entries.values()
                ),
                "buffered_items": sum(
                    self._occupied(e) > 0 for e in self._entries.values()
                ),
                "tracked_items": len(self._entries),
                "pending_items": len(self._pending),
                "pending_bytes": sum(
                    self._size(spec) for spec, _ in self._pending.values()
                ),
                "retained_bytes": sum(self._occupied(e) for e in self._entries.values())
                + sum(size for _, size in self._demand_ranges.values()),
                "prefetch_bytes": sum(
                    self._occupied(e) for e in self._entries.values()
                ),
                "demand_bytes": sum(size for _, size in self._demand_ranges.values()),
                "demand_items": len(self._demand_ranges),
                "prefetch_capacity_bytes": self.byte_limit,
                "leased_items": sum(e.users > 0 for e in self._entries.values()),
                "capacity_bytes": self.size,
            }

    def reset(self) -> None:
        # Called only after demand GET/H2D has drained; never free an active writer.
        with self._lock:
            self._pending.clear()
            self._request_keys.clear()
            self._consumed.clear()
            self._consumed_requests.clear()
            futures = [e.future for e in self._entries.values()]
            if self._demand_ranges or any(e.users for e in self._entries.values()):
                raise RuntimeError("Reset while Store prefetch ranges are borrowed")
        for future in futures:
            if not future.cancelled():
                future.result()
        with self._lock:
            self._entries.clear()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._pending.clear()
        self._executor.shutdown(wait=True)
        self.reset()


@dataclass(frozen=True)
class MemfdLoad:
    spec: StoreLoadSpec
    success: bool


@dataclass
class _Lease:
    spec: StoreLoadSpec
    future: Future[bool]
    dispatched: bool = False


class MemfdSchedulerPrefetch:
    def __init__(self, namespace, size, quota, *, workers=4, client=None):
        self.region = MemfdRegion(size)
        self.descriptor = self.region.descriptor
        self.client = client
        try:
            if self.client is None:
                self.client = create_mooncake_embedding_prefetch_client(size)
            self.client.register_external_read_buffer(self.region.blocks)
        except BaseException:
            if self.client is not None:
                self.client.close()
            self.region.cleanup()
            raise
        self.namespace = namespace
        self.arena = EmbeddingPrefetchBuffer(
            self._read,
            start=0,
            size=size,
            byte_limit=quota,
            workers=workers,
        )
        self._leases: dict[str, _Lease] = {}
        self._normal_loads: dict[str, _Lease] = {}
        self._demand_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="ec-memfd-demand"
        )
        self._request_sizes = {}
        self._metadata_bytes = 0
        self._metadata_limit = 64 * 1024**2
        self._metadata_backpressure = 0
        self._last_export_active = 0
        self._scheduler_miss_fastpath_count = 0

    def _read(self, spec):
        try:
            return self.client.read_tensor_into_buffer(
                make_embedding_key(self.namespace, spec.identifier),
                spec.output,
                spec.offset,
            )
        except (EmbeddingStoreOperationError, OSError):
            return False

    def ready(self, load_id: str, spec: StoreLoadSpec) -> bool:
        normal = self._normal_loads.get(load_id)
        if normal is not None:
            return normal.future.done()
        lease = self._leases.get(load_id)
        if lease is None:
            borrowed = self.arena.acquire(spec)
            if borrowed is None:
                actual = self.arena.reserve_demand(load_id, spec)
                if actual is None:
                    return False
                future = self._demand_executor.submit(self._read, actual)
                self._normal_loads[load_id] = _Lease(actual, future)
                return future.done()
            actual, future = borrowed
            lease = self._leases[load_id] = _Lease(actual, future)
        return lease.future.done()

    def complete(self, results, copied):
        for load_id in tuple(self._normal_loads):
            if load_id in copied or (load_id in results and not results[load_id]):
                self._normal_loads[load_id].future.result()
                self.arena.release_demand(load_id)
                del self._normal_loads[load_id]
        for load_id, lease in tuple(self._leases.items()):
            if load_id in copied or (load_id in results and not results[load_id]):
                self.arena.release(lease.spec.identifier, copied=load_id in copied)
                del self._leases[load_id]

    def reconcile(self, live_ids):
        for load_id, lease in tuple(self._normal_loads.items()):
            if (
                not lease.dispatched
                and load_id not in live_ids
                and (lease.future.cancel() or lease.future.done())
            ):
                if not lease.future.cancelled():
                    lease.future.result()
                self.arena.release_demand(load_id)
                del self._normal_loads[load_id]
        for load_id, lease in tuple(self._leases.items()):
            if not lease.dispatched and load_id not in live_ids and lease.future.done():
                self.arena.release(lease.spec.identifier)
                del self._leases[load_id]

    def close(self):
        self.arena.discard_pending()
        self._demand_executor.shutdown(wait=True)
        # Worker mappings own the physical pages independently; after shutdown
        # no ranges will be reused. Drain GET before releasing the RDMA mapping.
        try:
            for load_id, lease in tuple(self._normal_loads.items()):
                lease.future.result()
                self.arena.release_demand(load_id)
                del self._normal_loads[load_id]
            for lease in self._leases.values():
                lease.future.result()
                self.arena.release(lease.spec.identifier)
        except BaseException:
            # Stop Python workers, but retain the poisoned native client and
            # all mapped pages. Do not mask the original unsafe-I/O exception.
            with self.arena._lock:
                self.arena._closed = True
            self.arena._executor.shutdown(wait=True)
            raise
        self._leases.clear()
        self.arena.shutdown()
        self.client.close()  # uncertain I/O raises and retains its mapping
        self.region.cleanup()

    def add(self, request_id, outputs):
        if request_id in self._request_sizes:
            return
        size = len(
            json.dumps({k: [v.shape, v.dtype, v.nbytes] for k, v in outputs.items()})
        ) + len(request_id)
        if self._metadata_bytes + size > self._metadata_limit:
            self._metadata_backpressure += 1
            return  # Optional prefetch declined; formal reads remain available.
        self.arena.enqueue_request(
            request_id,
            outputs,
            skip_identifiers={
                lease.spec.identifier for lease in self._normal_loads.values()
            },
        )
        self._request_sizes[request_id] = size
        self._metadata_bytes += size

    def resolve_request_misses(self, request_id, expected, loading):
        """Consume known misses before admission, including previously queued loads."""
        misses = {}
        for load_id, spec in loading.pending_starts(request_id, expected).items():
            lease = self._leases.get(load_id) or self._normal_loads.get(load_id)
            if (
                lease is not None
                and not lease.dispatched
                and lease.future.done()
                and not lease.future.cancelled()
                and not lease.future.result()
            ):
                misses[load_id] = spec
        if misses:
            self.resolve_completed_misses(misses, loading)
        # Unreserved all-miss groups need no GPU targets or borrowed CPU leases.
        if (
            expected
            and not any(loading.pending(key) for key in expected)
            and self.arena.consume_completed_misses(request_id, expected)
        ):
            loading.consume_misses(request_id, expected)
            self._scheduler_miss_fastpath_count += len(expected)

    def resolve_completed_misses(self, starts, loading):
        """Finish known GET misses locally before any Worker receives the range.

        Only a completed, undispatched GET can release its CPU range here.
        Hits retain the normal Worker copy/event/ACK protocol. Reuse the
        original scheduler callbacks to roll back misses and preserve group
        pinning for mixed hits/misses.
        """
        hits, misses = {}, {}
        for load_id, spec in starts.items():
            lease = self._leases.get(load_id) or self._normal_loads.get(load_id)
            if lease is None or lease.dispatched or not lease.future.done():
                raise RuntimeError("Miss fast path requires completed undispatched GET")
            # Preserve exception propagation; an unknown error is not a miss.
            if lease.future.result():
                hits[load_id] = spec
            else:
                misses[load_id] = False
        if misses:
            self.complete(misses, set())
            loading.complete(misses, set())
            self._scheduler_miss_fastpath_count += len(misses)
        return hits

    def dispatch(self, starts):
        result = {}
        for load_id in starts:
            lease = self._leases.get(load_id) or self._normal_loads.get(load_id)
            if lease is None or not lease.future.done():
                raise RuntimeError("Dispatch requires completed Scheduler GET")
            lease.dispatched = True
            result[load_id] = MemfdLoad(lease.spec, lease.future.result())
        return result

    def cancel(self, request_id):
        self.request_finished(request_id)

    def request_finished(self, request_id):
        self.arena.cancel_request(request_id)
        self._metadata_bytes -= self._request_sizes.pop(request_id, 0)

    def stats(self):
        result = {
            **self.arena.stats(),
            "normal_active_reads": sum(
                not lease.future.done() for lease in self._normal_loads.values()
            ),
            "scheduler_side": 1,
            "borrowed_loads": len(self._leases) + len(self._normal_loads),
            "active_reads": self.arena.stats()["active_reads"]
            + sum(not lease.future.done() for lease in self._normal_loads.values()),
            "memfd_shared": 1,
            "scheduler_miss_fastpath": self._scheduler_miss_fastpath_count,
            "worker_side": 0,
            "metadata_backpressure": self._metadata_backpressure,
            "queued_request_metadata_bytes": self._metadata_bytes,
        }
        self._last_export_active = result["active_reads"]
        return result

    def has_pending(self):
        # Publish one final zero-active snapshot after background GETs drain,
        # even if no model request remains to drive another step.
        return (
            bool(self._last_export_active)
            or self.arena.stats()["active_reads"] > 0
            or any(
                not lease.dispatched
                for lease in (*self._leases.values(), *self._normal_loads.values())
            )
        )

    def reset(self):
        if self._leases or self._normal_loads:
            raise RuntimeError(
                "Reset requires all shared H2D leases to be acknowledged"
            )
        self.arena.reset()
        self._normal_loads.clear()
        self._request_sizes.clear()
        self._metadata_bytes = 0
        self._last_export_active = 0


class MemfdReader:
    def __init__(self, descriptor, device):
        self.region = MemfdRegion.attach(descriptor)
        try:
            if torch.device(device).type == "cuda":
                self.region.pin_memory()
            self.client = MooncakeEmbeddingStoreClient(
                None, read_buffer_bytes=descriptor.size
            )
            self.client._read_buffer = self.region.blocks
        except BaseException:
            self.region.cleanup()
            raise

    def close(self):
        self.client._check_healthy()
        self.client._read_buffer = None
        self.region.cleanup()


class MemfdWorkerLoader(StoreLoadWorker):
    """Only consumes completed Scheduler GETs; never allocates a private slab."""

    def __init__(self, client, namespace):
        super().__init__(client, namespace)
        self._scheduler_stats = {}

    def submit(self, *args, **kwargs):
        raise RuntimeError("memfd mode must receive Scheduler shared loads")

    def submit_memfd(self, loads, descriptor, device, stats):
        self._scheduler_stats = stats
        for load_id, load in loads.items():
            if load_id in self._reads:
                continue
            if descriptor is None:
                raise RuntimeError("Missing memfd descriptor")
            source = self._shared_readers.get(descriptor.engine_id)
            if load.success and source is None:
                source = MemfdReader(descriptor, device)
                self._shared_readers[descriptor.engine_id] = source
            future = Future()
            future.set_result(load.success)
            self._shared_sources[load_id] = source
            self._reads[load_id] = load.spec, future

    def stats(self):
        return {**self._scheduler_stats, "active_copies": len(self._copying)}
