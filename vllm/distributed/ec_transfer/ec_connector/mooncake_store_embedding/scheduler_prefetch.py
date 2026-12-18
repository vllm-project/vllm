# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned asynchronous GET into CPU memory shared with the Worker."""

from __future__ import annotations

import os
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch

from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
    ECSharedRegion,
)

from .data import make_embedding_key
from .loading import StoreLoadSpec
from .prefetch import EmbeddingPrefetchBuffer
from .store_client import (
    MooncakeEmbeddingStoreClient,
    create_mooncake_embedding_prefetch_client,
)


@dataclass(frozen=True)
class SharedPrefetchRegion:
    engine_id: str
    size: int


@dataclass(frozen=True)
class SharedPrefetchLoad:
    spec: StoreLoadSpec
    success: bool


@dataclass
class _Lease:
    spec: StoreLoadSpec
    future: Future[bool]
    dispatched: bool = False


class SchedulerEmbeddingPrefetch:
    def __init__(
        self,
        namespace: str,
        size: int,
        max_items: int,
        *,
        client=None,
        prefetch_bytes=None,
    ):
        self.descriptor = SharedPrefetchRegion("mc-prefetch-" + uuid.uuid4().hex, size)
        free = os.statvfs("/dev/shm")
        if free.f_bavail * free.f_frsize < size:
            raise RuntimeError("Insufficient /dev/shm for Scheduler prefetch CPU pool")
        self.region = ECSharedRegion(self.descriptor.engine_id, 1, size)
        self.client = client
        try:
            if self.client is None:
                self.client = create_mooncake_embedding_prefetch_client(size)
            self.client.register_external_read_buffer(
                self.region.blocks.view(torch.uint8).view(-1)
            )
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
            max_items=max_items,
            byte_limit=prefetch_bytes,
        )
        self._leases: dict[str, _Lease] = {}
        self._fallbacks: set[tuple[str, str]] = set()
        self._normal_loads: dict[str, _Lease] = {}
        self._demand_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="ec-shared-demand"
        )

    def _read(self, spec):
        from .store_client import EmbeddingStoreOperationError

        try:
            return self.client.read_tensor_into_buffer(
                make_embedding_key(self.namespace, spec.identifier),
                spec.output,
                spec.offset,
            )
        except (EmbeddingStoreOperationError, OSError):
            return False

    def update(self, candidates):
        specs = [
            StoreLoadSpec(key, output, -1, request_id)
            for request_id, outputs in candidates.items()
            for key, output in outputs.items()
        ]
        pairs = {(s.request_id, s.identifier) for s in specs}
        self._fallbacks.intersection_update(pairs)
        self.arena.update_window(
            [
                s
                for s in specs
                if (s.request_id, s.identifier) not in self._fallbacks
                and s.identifier
                not in {lease.spec.identifier for lease in self._normal_loads.values()}
            ]
        )

    def ready(self, load_id: str, spec: StoreLoadSpec) -> bool:
        normal = self._normal_loads.get(load_id)
        if normal is not None:
            return normal.future.done()
        lease = self._leases.get(load_id)
        if lease is None:
            borrowed = self.arena.acquire(spec)
            if borrowed is None:
                self._fallbacks.add((spec.request_id, spec.identifier))
                actual = self.arena.reserve_demand(load_id, spec)
                if actual is None:
                    return False
                future = self._demand_executor.submit(self._read, actual)
                self._normal_loads[load_id] = _Lease(actual, future)
                return future.done()
            actual, future = borrowed
            lease = self._leases[load_id] = _Lease(actual, future)
        return lease.future.done()

    def dispatch(self, starts):
        shared = {}
        for load_id in starts:
            lease = self._leases.get(load_id) or self._normal_loads.get(load_id)
            if lease is not None:
                lease.dispatched = True
                shared[load_id] = SharedPrefetchLoad(lease.spec, lease.future.result())
        return shared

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

    def request_finished(self, request_id):
        self.arena.release_request(request_id)
        self._fallbacks = {pair for pair in self._fallbacks if pair[0] != request_id}

    def stats(self):
        return {
            **self.arena.stats(),
            "normal_active_reads": sum(
                not lease.future.done() for lease in self._normal_loads.values()
            ),
            "scheduler_side": 1,
            "borrowed_loads": len(self._leases) + len(self._normal_loads),
            "active_reads": self.arena.stats()["active_reads"]
            + sum(not lease.future.done() for lease in self._normal_loads.values()),
        }

    def has_pending(self):
        return self.stats()["active_reads"] > 0 or any(
            not x.dispatched
            for x in (*self._leases.values(), *self._normal_loads.values())
        )

    def reset(self):
        if self._leases or self._normal_loads:
            raise RuntimeError(
                "Reset requires all shared H2D leases to be acknowledged"
            )
        self.arena.reset()
        self._fallbacks.clear()
        self._normal_loads.clear()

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


class SharedPrefetchReader:
    """Worker mapping and copy helpers. No GET or extra CPU payload allocation."""

    def __init__(self, descriptor: SharedPrefetchRegion, device):
        path = "/dev/shm/vllm_ec_" + descriptor.engine_id + ".mmap"
        if not os.path.isfile(path):
            raise RuntimeError("Scheduler prefetch mapping disappeared")
        self.region = ECSharedRegion(descriptor.engine_id, 1, descriptor.size)
        if self.region._is_creator:
            self.region.cleanup()
            raise RuntimeError("Refusing a missing Scheduler-owned mapping")
        if torch.device(device).type == "cuda":
            self.region.pin_memory()
        self.client = MooncakeEmbeddingStoreClient(
            None, read_buffer_bytes=descriptor.size
        )
        self.client._read_buffer = self.region.blocks.view(torch.uint8).view(-1)

    def close(self):
        self.client._check_healthy()
        self.client._read_buffer = None
        self.region.cleanup()
