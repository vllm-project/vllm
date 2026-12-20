# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core-side V2 KV connector coordinator, held by `Scheduler`.

Owns an ordered mapping of `KVStoreConnector` instances and the `KVTransferJobs`
bookkeeping, completely independent of the V1 `KVConnectorBase_V1` hierarchy,
`KVConnectorMetadata`, and `KVConnectorOutput`.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    BoundaryStateOffload,
    JobSpec,
    KVStoreConnector,
    LookupOutcome,
    RequestInfo,
    SaveReason,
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
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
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


def _gpu_blocks_from_ids(
    block_ids_by_group: tuple[list[int], ...],
    *,
    first_blocks: tuple[int, ...] | None = None,
) -> GPUBlocks:
    groups: list[GroupBlocks] = []
    for group_id, block_ids in enumerate(block_ids_by_group):
        first_block = 0 if first_blocks is None else first_blocks[group_id]
        groups.append(GroupBlocks(group_id, first_block, list(block_ids)))
    return GPUBlocks(groups)


class KVConnectorV2:
    """Scheduler-side coordinator for KV connector API V2."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_cache_manager: "KVCacheManager",
        stores: Mapping[str, KVStoreConnector],
    ):
        self._vllm_config = vllm_config
        self._kv_cache_config = kv_cache_config
        self._kv_cache_manager = kv_cache_manager
        self._stores: dict[str, KVStoreConnector] = dict(stores)
        _, self._hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self._group_block_sizes = tuple(
            group.block_size for group in kv_cache_config.kv_cache_groups
        )
        block_pools = [
            manager.block_pool
            for manager in kv_cache_manager.coordinator.single_type_managers
        ]
        self.jobs = KVTransferJobs(self._stores, block_pools)

        # Per-request active load provider (store name) and its lookup outcome.
        self._load_store: dict[str, str] = {}
        self._loaded_groups: dict[str, tuple[int, ...]] = {}
        self._hit_sources: dict[str, dict] = {}
        # Load jobs prepared during schedule() to dispatch at the end of the pass.
        self._pending_load_jobs: list[JobSpec] = []
        # Step number begun for the current schedule() pass, if already started.
        self._step_begun: int | None = None

    @property
    def stores(self) -> Mapping[str, KVStoreConnector]:
        return self._stores

    def on_new_request(self, request: "Request") -> None:
        info = _make_request_info(request)
        for store in self._stores.values():
            store.on_new_request(info)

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
            if outcome is not None and outcome.num_matched_tokens > 0:
                self._load_store[req_id] = name
                self._loaded_groups[req_id] = outcome.loaded_group_ids
                if outcome.hit_sources is not None:
                    self._hit_sources[req_id] = dict(outcome.hit_sources)
                return outcome
        return None

    def get_loaded_group_ids(self, request_id: str) -> tuple[int, ...]:
        return self._loaded_groups.get(request_id, ())

    def get_hit_sources(self, request_id: str) -> dict | None:
        return self._hit_sources.get(request_id)

    def cancel_load_plan(self, request_id: str) -> None:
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
        if num_external_tokens <= 0:
            self.cancel_load_plan(req_id)
            return
        store_name = self._load_store.get(req_id)
        if store_name is None:
            return
        block_ids_by_group = blocks.get_block_ids()
        gpu_blocks = _gpu_blocks_from_ids(block_ids_by_group)
        specs = self._stores[store_name].prepare_load(
            req_id, gpu_blocks, num_local_tokens, num_external_tokens
        )
        self._pending_load_jobs.extend(specs)

    def on_step_retained_blocks_begin(self) -> None:
        """Advance the step number right before step-retained CoW/checkpoint
        blocks are freed so they are stamped with the step that reads them."""
        if self._step_begun is None:
            self._step_begun = self.jobs.begin_step()

    def on_schedule(
        self,
        scheduler_output: "SchedulerOutput",
        requests: Mapping[str, "Request"],
        boundary_state_offloads: Mapping[str, list[BoundaryStateOffload]],
    ) -> None:
        """Finalize step numbering, offer newly computed KV to stores, retry
        held finished-request drains, and dispatch all jobs on the channel."""
        step = (
            self._step_begun if self._step_begun is not None else self.jobs.begin_step()
        )
        self._step_begun = None
        scheduler_output.kv_step = step

        specs: list[JobSpec] = []
        if self._pending_load_jobs:
            specs.extend(self._pending_load_jobs)
            self._pending_load_jobs = []

        # Offer newly computed KV for scheduled requests and boundary states.
        candidate_req_ids = set(scheduler_output.num_scheduled_tokens)
        candidate_req_ids.update(
            req_id for req_id in boundary_state_offloads if req_id in requests
        )
        for req_id in candidate_req_ids:
            request = requests[req_id]
            scheduled = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            hashed_tokens = len(request.block_hashes) * self._hash_block_size
            num_computed_after = min(
                request.num_computed_tokens + scheduled, hashed_tokens
            )
            block_ids_by_group = self._kv_cache_manager.get_block_ids(req_id)
            gpu_blocks = _gpu_blocks_from_ids(block_ids_by_group)
            info = _make_request_info(request, num_computed_tokens=num_computed_after)
            req_boundaries = boundary_state_offloads.get(req_id, ())
            for store in self._stores.values():
                specs.extend(
                    store.prepare_save(
                        info,
                        request.block_hashes,
                        gpu_blocks,
                        num_computed_after,
                        req_boundaries,
                        SaveReason.COMPUTED,
                    )
                )

        # Retry any held finished-request drains now that space may be free.
        def resolve_held(req_id: str):
            req = requests.get(req_id)
            if req is None:
                return None
            hashed = len(req.block_hashes) * self._hash_block_size
            computed = min(req.num_computed_tokens, hashed)
            block_ids = self._kv_cache_manager.get_block_ids_for_computed_tokens(
                request_id=req_id, num_computed_tokens=req.num_computed_tokens
            )
            return (
                _make_request_info(req, num_computed_tokens=computed),
                req.block_hashes,
                _gpu_blocks_from_ids(block_ids),
            )

        for store in self._stores.values():
            if store.has_held_requests():
                specs.extend(store.retry_held_saves(resolve_held))
            store.on_schedule_end()

        self.jobs.dispatch(specs, step=step)

    def on_request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        finished_partial_tails: Sequence[tuple[int, int, int]] = (),
    ) -> bool:
        """Offer a finished request's final KV to stores before its blocks are
        freed. Returns True if any store still holds the request for a later
        drain retry."""
        req_id = request.request_id
        self.cancel_load_plan(req_id)
        hashed_tokens = len(request.block_hashes) * self._hash_block_size
        num_computed = min(request.num_computed_tokens, hashed_tokens)
        info = _make_request_info(request, num_computed_tokens=num_computed)
        gpu_blocks = _gpu_blocks_from_ids(block_ids)

        hold = False
        final_specs: list[JobSpec] = []
        for store in self._stores.values():
            store_hold, store_specs = store.on_request_finished(
                info,
                request.block_hashes,
                gpu_blocks,
                num_computed,
                (),
                finished_partial_tails,
            )
            hold |= store_hold
            final_specs.extend(store_specs)
        if final_specs:
            # Final saves read KV produced by the last dispatched step.
            self.jobs.dispatch(final_specs, step=self.jobs.last_step)
        return hold

    def cancel_loads(self, request_id: str) -> None:
        self.cancel_load_plan(request_id)
        self.jobs.cancel_loads(request_id)

    def clear_load_state(self, request_id: str) -> None:
        self._load_store.pop(request_id, None)
        self._loaded_groups.pop(request_id, None)
        self._hit_sources.pop(request_id, None)

    def take_outcomes(self) -> TransferOutcomes | None:
        return self.jobs.take_outcomes()

    def has_pending_work(self) -> bool:
        return self.jobs.has_jobs() or any(
            store.has_held_requests() for store in self._stores.values()
        )

    def can_reset_cache(self) -> bool:
        """Preflight check before mutating GPU or store cache on reset."""
        return not self.has_pending_work() and not self._pending_load_jobs

    def reset_cache(self) -> bool:
        """Synchronously reset every store when idle. Refuses if any transfer
        job or held request is still active."""
        if not self.can_reset_cache():
            return False
        self._load_store.clear()
        self._loaded_groups.clear()
        self._hit_sources.clear()
        ok = True
        for store in self._stores.values():
            ok = store.reset_cache() and ok
        return ok

    def take_events(self) -> list["KVCacheEvent"]:
        events: list[KVCacheEvent] = []
        for store in self._stores.values():
            events.extend(store.take_events())
        return events

    def get_stats(self) -> "KVConnectorStats | None":
        combined: KVConnectorStats | None = None
        for store in self._stores.values():
            stats = store.get_stats()
            if stats is None or stats.is_empty():
                continue
            if combined is None:
                combined = stats
            else:
                combined.aggregate(stats)
        return combined

    def shutdown(self) -> None:
        for store in self._stores.values():
            store.shutdown()
