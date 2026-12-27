# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-process clients of one CPU offload cache."""

import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import count

from typing_extensions import override

from vllm.v1.kv_offload.base import (
    CommittedHits,
    LoadStoreSpec,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager


def create_cpu_offloading_clients(
    *,
    num_clients: int,
    num_chunks: int,
    cache_policy: str = "lru",
    store_threshold: int = 1,
) -> list[OffloadingManager]:
    """Create a fixed group sharing one CPU cache and one manager lock.

    Each trusted scheduler uses one client and reports its own transfers
    exactly once. All clients must use the same key space and chunk layout.
    Step results carry pool gauges and observations since the last drain.
    """
    if num_clients < 1:
        raise ValueError(f"num_clients must be positive, got {num_clients}")
    manager = CPUOffloadingManager(
        num_chunks=num_chunks,
        cache_policy=cache_policy,
        store_threshold=store_threshold,
    )
    pool = _Pool(manager)
    return [_CPUOffloadingClient(pool) for _ in range(num_clients)]


@dataclass(slots=True)
class _Pool:
    manager: CPUOffloadingManager
    lock: threading.Lock = field(default_factory=threading.Lock)
    # One sequence across all clients, including requests that reuse a local ID.
    request_ids: Iterator[int] = field(default_factory=count)


class _CPUOffloadingClient(OffloadingManager):
    def __init__(self, pool: _Pool) -> None:
        self._pool = pool
        # Each active local request ID maps to one pool ID.
        self._request_ids: dict[str, str] = {}
        # Local IDs with an unconsumed plan, including pending hits.
        self._committed_req_ids: set[str] = set()
        # A closed client can still report transfers submitted before shutdown.
        self._closed = False

    @property
    @override
    def lock(self) -> threading.Lock:
        return self._pool.lock

    def _scope(self, ctx: ReqContext) -> ReqContext:
        return replace(ctx, req_id=self._request_ids[ctx.req_id])

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        if self._closed:
            raise RuntimeError("Cannot submit a request to a closed CPU pool client")
        req_id = req_context.req_id
        assert req_id not in self._request_ids
        pool_id = str(next(self._pool.request_ids))
        context = self._pool.manager.on_new_request(
            replace(req_context, req_id=pool_id)
        )
        self._request_ids[req_id] = pool_id
        return context

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> Sequence[LookupResult]:
        # CPU lookup only probes keys and does not touch request state.
        return self._pool.manager.lookup(keys, req_context, record_sync=record_sync)

    @override
    def commit_hits(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> CommittedHits | None:
        hits = self._pool.manager.commit_hits(keys, positions, self._scope(req_context))
        if hits is None:
            self._committed_req_ids.discard(req_context.req_id)
        else:
            self._committed_req_ids.add(req_context.req_id)
        return hits

    @override
    def prepare_load(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        spec = self._pool.manager.prepare_load(
            keys, positions, self._scope(req_context)
        )
        self._committed_req_ids.discard(req_context.req_id)
        return spec

    @override
    def prepare_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        return self._pool.manager.prepare_store(
            keys, positions, self._scope(req_context), trigger=trigger, drain=drain
        )

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._pool.manager.on_request_finished(self._scope(req_context))
        self._committed_req_ids.discard(req_context.req_id)
        del self._request_ids[req_context.req_id]

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        if not self._committed_req_ids:
            self._pool.manager.finish_schedule(())
            return False
        dropped = self._committed_req_ids.difference(context.live_plan_req_ids)
        self._pool.manager.finish_schedule(
            self._request_ids[req_id] for req_id in dropped
        )
        self._committed_req_ids.difference_update(dropped)
        return False

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        # The chunks themselves hold the transfer references. The caller may
        # already have reused a completed transfer's request ID.
        return self._pool.manager.on_step_end(context)

    @override
    def reset_cache(self) -> None:
        raise RuntimeError("A single client cannot reset a shared CPU cache")

    @override
    def shutdown(self) -> None:
        """Finish this client's requests without completing their transfers."""
        with self.lock:
            self._closed = True
            for pool_id in self._request_ids.values():
                self._pool.manager.on_request_finished(ReqContext(pool_id))
            self._request_ids.clear()
            self._committed_req_ids.clear()
