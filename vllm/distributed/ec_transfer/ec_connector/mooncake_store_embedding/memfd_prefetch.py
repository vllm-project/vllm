# SPDX-License-Identifier: Apache-2.0
"""Scheduler GET and Worker H2D sharing one memfd-backed CPU arena."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from .loading import StoreLoadSpec, StoreLoadWorker
from .memfd_region import MemfdRegion
from .prefetch import EmbeddingPrefetchBuffer
from .scheduler_prefetch import SchedulerEmbeddingPrefetch
from .store_client import (
    MooncakeEmbeddingStoreClient,
    create_mooncake_embedding_prefetch_client,
)


@dataclass(frozen=True)
class MemfdLoad:
    spec: StoreLoadSpec
    success: bool


class MemfdSchedulerPrefetch(SchedulerEmbeddingPrefetch):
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
            max_items=None,
            byte_limit=quota,
            workers=workers,
        )
        self._leases, self._normal_loads, self._fallbacks = {}, {}, set()
        self._demand_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="ec-memfd-demand"
        )
        self._request_sizes = {}
        self._metadata_bytes = 0
        self._metadata_limit = 64 * 1024**2
        self._metadata_backpressure = 0
        self._last_export_active = 0
        self._scheduler_miss_fastpath_count = 0

    def add(self, request_id, outputs):
        import json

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
        self._fallbacks = {pair for pair in self._fallbacks if pair[0] != request_id}

    def stats(self):
        result = {
            **super().stats(),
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
        super().reset()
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
            from concurrent.futures import Future

            future = Future()
            future.set_result(load.success)
            self._shared_sources[load_id] = source
            self._reads[load_id] = load.spec, future

    def stats(self):
        return {**self._scheduler_stats, "active_copies": len(self._copying)}
