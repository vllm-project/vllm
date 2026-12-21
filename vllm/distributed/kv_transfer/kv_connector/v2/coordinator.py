# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core-side V2 KV connector coordinator, held by `Scheduler`.

Owns an ordered mapping of `KVStoreConnector` instances and the `KVTransferJobs`
bookkeeping, completely independent of the V1 `KVConnectorBase_V1` hierarchy,
`KVConnectorMetadata`, and `KVConnectorOutput`.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
    JobSpec,
    KVStoreConnector,
    LookupOutcome,
    RequestInfo,
    TransferOutcomes,
)
from vllm.distributed.kv_transfer.kv_connector.v2.jobs import KVTransferJobs
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    GPUBlocks,
    GroupBlocks,
)
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.distributed.kv_transfer.kv_connector.v2.channel import EngineChannel
    from vllm.v1.core.kv_cache_manager import (
        KVCacheBlocks,
        KVCacheManager,
    )
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


def _make_request_info(
    request: "Request",
    *,
    num_computed_tokens: int | None = None,
) -> RequestInfo:
    return RequestInfo(
        request_id=request.request_id,
        num_prompt_tokens=request.num_prompt_tokens,
        num_tokens=request.num_tokens,
        num_computed_tokens=(
            request.num_computed_tokens
            if num_computed_tokens is None
            else num_computed_tokens
        ),
        num_in_flight_tokens=request.num_in_flight_tokens,
        kv_transfer_params=request.kv_transfer_params,
        kv_hints=request.kv_hints,
        session_id=request.session_id,
    )


def _gpu_blocks_from_ids(block_ids_by_group: tuple[list[int], ...]) -> GPUBlocks:
    return GPUBlocks(
        [
            GroupBlocks(group_id, 0, block_ids)
            for group_id, block_ids in enumerate(block_ids_by_group)
        ]
    )


class KVConnectorV2:
    """Scheduler-side coordinator for KV connector API V2."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_cache_manager: "KVCacheManager",
        stores: Mapping[str, KVStoreConnector],
    ):
        self._kv_cache_manager = kv_cache_manager
        self._stores: dict[str, KVStoreConnector] = dict(stores)
        self._store_list: tuple[KVStoreConnector, ...] = tuple(self._stores.values())
        _, self._hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        block_pools = [
            manager.block_pool
            for manager in kv_cache_manager.coordinator.single_type_managers
        ]
        self.jobs = KVTransferJobs(
            self._stores.keys(), block_pools, device_pool=kv_cache_manager.block_pool
        )

        # Per-request active load provider (store name) and its lookup outcome.
        self._load_store: dict[str, str] = {}
        self._loaded_groups: dict[str, tuple[int, ...]] = {}
        self._hit_sources: dict[str, dict] = {}
        # Requests with a load plan created during this schedule() pass that
        # have not yet been consumed by prepare_load().
        self._planned_loads: set[str] = set()
        # Finished requests held by one or more stores for deferred save retry:
        # request_id -> set[store_name]. Released only when the last holder drops.
        self._held_requests: dict[str, set[str]] = {}
        self._released_requests: set[str] = set()
        # Load jobs prepared during schedule() to dispatch at the end of the pass.
        self._pending_load_jobs: list[JobSpec] = []
        # Step number begun for the current schedule() pass, if already started.
        self._step_begun: int | None = None

    def bind(self, channel: "EngineChannel") -> None:
        self.jobs.bind(channel)

    def on_new_request(self, request: "Request") -> None:
        info = _make_request_info(request)
        for store in self._store_list:
            store.on_new_request(info)

    def on_request_restarted(self, request_id: str) -> None:
        self.cancel_load_plan(request_id)
        for store in self._store_list:
            store.on_request_restarted(request_id)

    def lookup_external_hit(
        self,
        request: "Request",
        local_hit_tokens: int,
        max_hit_tokens: int,
    ) -> LookupOutcome | None:
        """Consult stores in configured order; first hit wins."""
        req_id = request.request_id
        self.cancel_load_plan(req_id)
        info = _make_request_info(request)
        for name, store in self._stores.items():
            outcome = store.lookup(
                info, request.block_hashes, local_hit_tokens, max_hit_tokens
            )
            if outcome is None:
                continue
            if outcome.num_matched_tokens is None:
                return outcome
            if outcome.num_matched_tokens > 0:
                self._load_store[req_id] = name
                self._loaded_groups[req_id] = outcome.loaded_group_ids
                if outcome.hit_sources is not None:
                    self._hit_sources[req_id] = dict(outcome.hit_sources)
                self._planned_loads.add(req_id)
                return outcome
        return None

    def get_loaded_group_ids(self, request_id: str) -> tuple[int, ...]:
        return self._loaded_groups.get(request_id, ())

    def get_hit_sources(self, request_id: str) -> dict | None:
        return self._hit_sources.get(request_id)

    def cancel_load_plan(self, request_id: str) -> None:
        self._planned_loads.discard(request_id)
        store_name = self._load_store.pop(request_id, None)
        self._loaded_groups.pop(request_id, None)
        self._hit_sources.pop(request_id, None)
        if store_name is not None:
            self._stores[store_name].cancel_load_plan(request_id)

    def prepare_load(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_local_tokens: int,
        num_external_tokens: int,
    ) -> None:
        """Prepare load jobs for `request` after GPU slots are allocated."""
        req_id = request.request_id
        self._planned_loads.discard(req_id)
        if num_external_tokens <= 0:
            self.cancel_load_plan(req_id)
            return
        store_name = self._load_store.get(req_id)
        if store_name is None:
            raise RuntimeError(
                f"No V2 KV load plan for request {req_id} "
                f"with {num_external_tokens} external tokens"
            )
        block_ids_by_group = blocks.get_block_ids()
        gpu_blocks = _gpu_blocks_from_ids(block_ids_by_group)
        specs = self._stores[store_name].prepare_load(
            req_id, gpu_blocks, num_local_tokens, num_external_tokens
        )
        if not specs:
            raise RuntimeError(
                f"V2 KV store {store_name!r} returned no load jobs for "
                f"request {req_id} with {num_external_tokens} external tokens"
            )
        self._pending_load_jobs.extend(specs)

    def on_step_retained_blocks_begin(self) -> None:
        """Advance the step number right before step-retained CoW/checkpoint
        blocks are freed so they are stamped with the step that reads them."""
        if self._step_begun is None:
            self._step_begun = self.jobs.begin_step()

    def _lazy_gpu_blocks(
        self, fetch: Callable[[], tuple[list[int], ...]]
    ) -> Callable[[], GPUBlocks]:
        cached: GPUBlocks | None = None

        def resolve() -> GPUBlocks:
            nonlocal cached
            if cached is None:
                cached = _gpu_blocks_from_ids(fetch())
            return cached

        return resolve

    def on_schedule(
        self,
        scheduler_output: "SchedulerOutput",
        requests: Mapping[str, "Request"],
    ) -> None:
        """Finalize step numbering, stamp zeroed blocks, offer newly computed
        KV to stores, retry held finished-request drains, and dispatch jobs."""
        step = (
            self._step_begun if self._step_begun is not None else self.jobs.begin_step()
        )
        self._step_begun = None
        scheduler_output.kv_step = step
        if scheduler_output.new_block_ids_to_zero:
            self.jobs.mark_blocks_used_in_step(
                scheduler_output.new_block_ids_to_zero, step
            )

        specs: list[JobSpec] = []
        if self._pending_load_jobs:
            specs.extend(self._pending_load_jobs)
            self._pending_load_jobs = []

        # Cancel any load plans created in this pass whose requests were
        # skipped or deferred before GPU allocation.
        if self._planned_loads:
            for req_id in list(self._planned_loads):
                self.cancel_load_plan(req_id)

        # Retry held finished-request drains BEFORE new active saves so held
        # requests get priority on freed CPU capacity and release GPU blocks
        # promptly instead of starving behind continuous traffic.
        if self._held_requests:

            def resolve_held(req_id: str):
                req = requests.get(req_id)
                if req is None:
                    return None
                hashed = len(req.block_hashes) * self._hash_block_size
                computed = min(req.num_computed_tokens, hashed)
                resolve_blocks = self._lazy_gpu_blocks(
                    lambda r=req_id, n=req.num_computed_tokens: (
                        self._kv_cache_manager.get_block_ids_for_computed_tokens(
                            request_id=r, num_computed_tokens=n
                        )
                    )
                )
                return (
                    _make_request_info(req, num_computed_tokens=computed),
                    req.block_hashes,
                    resolve_blocks,
                )

            for store in self._store_list:
                if store.has_held_requests():
                    specs.extend(store.retry_held_saves(resolve_held))

        # Offer newly computed KV for scheduled requests. Check `wants_save()`
        # before allocating RequestInfo or closures so steady-state decode
        # steps with no eligible chunk do zero allocations.
        hash_block_size = self._hash_block_size
        stores = self._store_list
        for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
            request = requests[req_id]
            hashed_tokens = len(request.block_hashes) * hash_block_size
            num_computed_after = min(
                request.num_computed_tokens + scheduled, hashed_tokens
            )
            info: RequestInfo | None = None
            resolve_blocks: Callable[[], GPUBlocks] | None = None
            for store in stores:
                if not store.wants_save(req_id, num_computed_after):
                    continue
                if info is None:
                    info = _make_request_info(
                        request, num_computed_tokens=num_computed_after
                    )
                    resolve_blocks = self._lazy_gpu_blocks(
                        lambda r=req_id: self._kv_cache_manager.get_block_ids(r)
                    )
                assert resolve_blocks is not None
                specs.extend(
                    store.prepare_save(
                        info,
                        request.block_hashes,
                        resolve_blocks,
                        num_computed_after,
                    )
                )

        for store in stores:
            store.on_schedule_end()

        if self._held_requests:
            self._collect_released_requests()
        self.jobs.dispatch(specs, step=step)

    def _on_transfers_done(
        self, connector: str, finished: Sequence[FinishedJob]
    ) -> None:
        self._stores[connector].on_transfers_done(finished)

    def _collect_released_requests(self) -> None:
        for name, store in self._stores.items():
            released = store.take_released_requests()
            if not released:
                continue
            for req_id in released:
                owners = self._held_requests.get(req_id)
                if owners is None or name not in owners:
                    continue
                owners.remove(name)
                if not owners:
                    del self._held_requests[req_id]
                    self._released_requests.add(req_id)

    def on_request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> bool:
        """Offer a finished request's final KV to stores before its blocks are
        freed. Returns True if any store still holds the request for a later
        drain retry."""
        req_id = request.request_id
        self.cancel_load_plan(req_id)
        hashed_tokens = len(request.block_hashes) * self._hash_block_size
        num_computed = min(request.num_computed_tokens, hashed_tokens)
        info = _make_request_info(request, num_computed_tokens=num_computed)
        resolve_blocks = self._lazy_gpu_blocks(lambda: block_ids)

        holders: set[str] = set()
        final_specs: list[JobSpec] = []
        for name, store in self._stores.items():
            store_hold, store_specs = store.on_request_finished(
                info,
                request.block_hashes,
                resolve_blocks,
                num_computed,
            )
            if store_hold:
                holders.add(name)
            final_specs.extend(store_specs)
        if holders:
            self._held_requests[req_id] = holders
        if final_specs:
            # Final saves read KV produced by the last dispatched step.
            self.jobs.dispatch(final_specs, step=self.jobs.last_step)
        return bool(holders)

    def cancel_loads(self, request_id: str) -> None:
        self.cancel_load_plan(request_id)
        self.jobs.cancel_loads(request_id)

    def clear_load_state(self, request_id: str) -> None:
        self._planned_loads.discard(request_id)
        self._load_store.pop(request_id, None)
        self._loaded_groups.pop(request_id, None)
        self._hit_sources.pop(request_id, None)

    def take_outcomes(self) -> TransferOutcomes | None:
        finished_loads, failed_loads = self.jobs.take_outcomes(
            on_done=self._on_transfers_done
        )
        if self._held_requests:
            self._collect_released_requests()
        if not (finished_loads or failed_loads or self._released_requests):
            return None
        released = self._released_requests
        self._released_requests = set()
        return TransferOutcomes(
            finished_loads=finished_loads,
            failed_loads=failed_loads,
            released_requests=released,
        )

    def num_cancelled_inflight_loads(self) -> int:
        return self.jobs.num_cancelled_inflight_loads()

    def can_wait_for_reports(self) -> bool:
        """Whether the engine can sleep waiting on worker transfer reports."""
        return self.jobs.has_jobs() and not self._released_requests

    def has_pending_work(self) -> bool:
        return (
            self.jobs.has_jobs()
            or bool(self._held_requests)
            or bool(self._released_requests)
            or any(store.has_held_requests() for store in self._stores.values())
        )

    def can_reset_cache(self) -> bool:
        """Preflight check before mutating GPU or store cache on reset."""
        return (
            not self.has_pending_work()
            and not self._pending_load_jobs
            and not self._planned_loads
        )

    def reset_cache(self) -> bool:
        """Synchronously reset every store when idle. Refuses if any transfer
        job or held request is still active."""
        if not self.can_reset_cache():
            return False
        self._load_store.clear()
        self._loaded_groups.clear()
        self._hit_sources.clear()
        self._planned_loads.clear()
        ok = True
        for store in self._stores.values():
            ok = store.reset_cache() and ok
        return ok

    def get_stats(self) -> "KVConnectorStats | None":
        combined: KVConnectorStats | None = None
        for store in self._store_list:
            stats = store.get_stats()
            if stats is None or stats.is_empty():
                continue
            combined = stats if combined is None else combined.aggregate(stats)
        return combined

    def shutdown(self) -> None:
        for store in self._stores.values():
            store.shutdown()
