# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import NamedTuple

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (  # noqa: E501
    StoreJobSink,
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.boundary import (  # noqa: E501
    build_aligned_boundary_store_jobs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.candidates import (  # noqa: E501
    StoreCandidates,
    add_store_job,
    final_swa_tail_start_chunk,
    select_store_candidates,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
    OffloadPolicy,
    StoreRetry,
    StoreTrigger,
)

logger = init_logger(__name__)

# A drain declined after this many completed transfers is abandoned: the tier
# cannot make room for it. Idle steps waiting on an in-flight transfer do not
# count; with no completions, the drain ends when its source blocks are reused.
_MAX_DRAIN_DECLINES = 64


class _OfferResult(NamedTuple):
    """What one offer pass did."""

    # Nothing remains to offer, so a drain of the request is complete.
    done: bool
    # (group index, chunk) pairs past the stored progress that a reused source
    # block dropped. Always empty for a running request.
    dropped: frozenset[tuple[int, int]] = frozenset()
    # A store job was made, so this pass advanced the request's tail.
    progressed: bool = False
    retry_reason: StoreRetry = StoreRetry.NO_SPACE


@dataclass(slots=True)
class _DrainAttempts:
    declines: int = 0
    # A transfer can finish several steps before the manager answers.
    transfers_completed: bool = False

    def should_abandon(self, reason: StoreRetry, sink: StoreJobSink) -> bool:
        self.transfers_completed |= sink.transfers_completed
        if reason is StoreRetry.PENDING:
            return False
        no_more_room = reason is StoreRetry.NO_SPACE and not sink.may_free_room
        if self.transfers_completed or no_more_room:
            self.declines += 1
            self.transfers_completed = False
        return no_more_room or self.declines >= _MAX_DRAIN_DECLINES


class OnComputeStoreHandler(StoreTriggerHandler):
    """Stores computed chunks and retained recurrent states at request finish."""

    trigger = StoreTrigger.ON_COMPUTE

    def __init__(
        self,
        config: SchedulerOffloadConfig,
        events_tracker: OffloadingEventsTracker,
    ):
        super().__init__(config, events_tracker)
        # req_id -> per group, the index of the next chunk to offer.
        self._next_stored_chunk_idxs: dict[ReqId, list[int]] = {}
        # Finished requests whose unstored tail is still offered.
        self._draining: set[ReqId] = set()
        # Per draining request, the chunks a reused source block dropped.
        self._dropped_chunks: dict[ReqId, set[tuple[int, int]]] = {}
        self._drain_attempts: dict[ReqId, _DrainAttempts] = defaultdict(_DrainAttempts)

    @override
    def on_load_scheduled(
        self,
        req_status: RequestOffloadState,
        num_cached_tokens: int,
    ) -> None:
        # Skip prefix-hit chunks for block-level policy; for
        # request-level, the next stored chunk stays at 0 so all
        # chunks (including hits) are offloaded.
        # Round down: after a partial-tail hit the last chunk is only
        # checkpointed up to the hit, so it must still be offered.
        if req_status.offloading_context.policy != OffloadPolicy.CHUNK_LEVEL:
            return
        self._next_stored_chunk_idxs[req_status.req.request_id] = [
            num_cached_tokens // group_config.tokens_per_chunk
            for group_config in self._config.kv_group_configs
        ]

    @override
    def on_request_removed(self, req_id: ReqId) -> None:
        self._next_stored_chunk_idxs.pop(req_id, None)
        self._forget_drain(req_id)

    @override
    def on_request_restarted(self, req_id: ReqId) -> None:
        # Offer every chunk again.
        self._next_stored_chunk_idxs.pop(req_id, None)
        self._forget_drain(req_id)

    @override
    def on_load_failed(self, req_status: RequestOffloadState) -> None:
        # Core has already truncated computed tokens to the surviving prefix.
        # Lower the cursor so the recomputed suffix can be offered again.
        # Request-level policy still offers every chunk, including hits.
        if req_status.offloading_context.policy != OffloadPolicy.CHUNK_LEVEL:
            return
        req_id = req_status.req.request_id
        floor = [
            req_status.req.num_computed_tokens // group_config.tokens_per_chunk
            for group_config in self._config.kv_group_configs
        ]
        next_idxs = self._next_stored_chunk_idxs.get(req_id)
        if next_idxs is None:
            self._next_stored_chunk_idxs[req_id] = floor
            return
        for config_group_idx, chunk_floor in enumerate(floor):
            next_idxs[config_group_idx] = min(next_idxs[config_group_idx], chunk_floor)

    @override
    def reset(self) -> None:
        # Active requests store again from chunk 0.
        for next_idxs in self._next_stored_chunk_idxs.values():
            next_idxs[:] = [0] * len(next_idxs)
        self._draining.clear()
        self._dropped_chunks.clear()
        self._drain_attempts.clear()

    def _forget_drain(self, req_id: ReqId) -> None:
        self._draining.discard(req_id)
        self._dropped_chunks.pop(req_id, None)
        self._drain_attempts.pop(req_id, None)

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        next_idxs = self._next_stored_chunk_idxs.get(req_status.req.request_id)
        if next_idxs is None:
            return 0
        # The final SWA tail at finish can start below the stored progress.
        tail_start = final_swa_tail_start_chunk(
            self._config, req_status, config_group_idx
        )
        if tail_start is None:
            return next_idxs[config_group_idx]
        return min(next_idxs[config_group_idx], tail_start)

    def _next_idxs(self, req_status: RequestOffloadState) -> list[int]:
        """The next chunk to offer in each group."""
        req_id = req_status.req.request_id
        next_idxs = self._next_stored_chunk_idxs.get(req_id)
        if next_idxs is None:
            next_idxs = [0] * len(req_status.group_states)
            # The chunks this admission's own lookup confirmed are readable
            # from the offload tiers need not be stored again. This also
            # covers a sibling connector (e.g. the decode side of PD) loading
            # the prefix into the GPU cache instead of this connector. Lookup
            # starts after any GPU hit, so it cannot certify that local prefix.
            if (
                req_status.offloading_context.policy == OffloadPolicy.CHUNK_LEVEL
                and req_status.num_locally_computed_tokens == 0
                and req_status.num_offload_hit_tokens > 0
            ):
                # The hit boundary in chunks for this admission, as recorded by
                # update_num_hit_chunks().
                next_idxs = [
                    group_state.num_hit_chunks
                    for group_state in req_status.group_states
                ]
            self._next_stored_chunk_idxs[req_id] = next_idxs
        return next_idxs

    def _advance_stored_idx(
        self, req_status: RequestOffloadState, num_offloadable_tokens: int
    ) -> None:
        next_idxs = self._next_idxs(req_status)
        for config_group_idx, (group_config, group_state) in enumerate(
            zip(self._config.kv_group_configs, req_status.group_states)
        ):
            # max(): the finish-time clamp can lower num_offloadable_tokens, and
            # the index must not move back past chunks already stored.
            next_idxs[config_group_idx] = max(
                next_idxs[config_group_idx],
                req_status.storable_chunks(
                    group_config, group_state, num_offloadable_tokens
                ),
            )

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        # Drains first: a finished request's source blocks are already free,
        # so deferring one can lose it outright. A request that finished this
        # step is offered here too.
        finished = scheduler_output.finished_req_ids or ()
        for req_id in list(chain(finished, self._draining)):
            req_status = req_states.get(req_id)
            if req_status is None:
                self._forget_drain(req_id)
                continue
            result = self._offer(req_status, scheduler_output, sink, drain=True)
            dropped = self._dropped_chunks.setdefault(req_id, set())
            dropped |= result.dropped
            if result.done:
                if dropped:
                    logger.warning(
                        "Request %s: dropping %d unstored chunk(s) whose "
                        "source blocks were reused",
                        req_id,
                        len(dropped),
                    )
                    sink.record_dropped_chunks(len(dropped))
                self._forget_drain(req_id)
                continue
            if result.progressed:
                self._drain_attempts.pop(req_id, None)
            else:
                attempts = self._drain_attempts[req_id]
                if attempts.should_abandon(result.retry_reason, sink):
                    logger.warning(
                        "Request %s: abandoning its drain after %d declined pass(es)",
                        req_id,
                        attempts.declines,
                    )
                    if dropped:
                        sink.record_dropped_chunks(len(dropped))
                    sink.record_allocation_failure()
                    self._forget_drain(req_id)
                    continue
            self._draining.add(req_id)

        for req_id in scheduler_output.num_scheduled_tokens:
            if req_id in finished:
                continue
            req_status = req_states.get(req_id)
            if req_status is not None:
                self._offer(req_status, scheduler_output, sink, drain=False)

        # Recurrent groups are not in the chunk drain. The finish callback
        # snapshotted the last retained decode block before Core freed it.
        finished_boundary_state_offloads = {}
        for req_id in finished:
            req_status = req_states.get(req_id)
            if req_status is not None and req_status.finished_boundary_state_offloads:
                finished_boundary_state_offloads[req_id] = (
                    req_status.finished_boundary_state_offloads
                )
        if finished_boundary_state_offloads:
            build_aligned_boundary_store_jobs(
                self._config,
                self._events_tracker,
                finished_boundary_state_offloads,
                req_states,
                sink,
                finished_source=True,
            )

    @override
    def draining_req_ids(self) -> Collection[ReqId]:
        return self._draining

    def _offer(
        self,
        req_status: RequestOffloadState,
        scheduler_output: SchedulerOutput,
        sink: StoreJobSink,
        *,
        drain: bool,
    ) -> _OfferResult:
        """Offer the request's next chunks and make their store job.

        Returns:
            Whether nothing remains to offer, the pending chunks this pass
            dropped because a source block was reused, and whether a store job
            was made.

        """
        req_id = req_status.req.request_id
        next_idxs = self._next_idxs(req_status)
        candidates = select_store_candidates(
            self._config,
            scheduler_output,
            req_status,
            next_idxs,
        )
        dropped = (
            self._dropped_pending_chunks(req_status, next_idxs, candidates)
            if drain
            else frozenset()
        )
        num_offloadable_tokens = candidates.num_offloadable_tokens
        new_offload_keys = candidates.keys
        group_store_ranges = candidates.group_ranges

        if not new_offload_keys:
            self._advance_stored_idx(req_status, num_offloadable_tokens)
            return _OfferResult(True, dropped)

        store_output = sink.prepare_store(
            new_offload_keys,
            candidates.positions,
            req_status.make_req_context(),
            drain=drain,
        )
        if store_output is None:
            if not drain:
                # A drain is offered again next step; only a live request's
                # declined offer is reported.
                logger.warning("Request %s: cannot store chunks", req_id)
                sink.record_allocation_failure()
            return _OfferResult(False, dropped)

        if store_output.keys_to_retry:
            # Each group's range ends at its first chunk to retry, which is
            # offered again on the next step.
            key_chunks = dict(zip(new_offload_keys, candidates.key_chunks, strict=True))
            for key in store_output.keys_to_retry:
                assert key in key_chunks, "A key to retry was not offered"
                config_group_idx, chunk_idx = key_chunks[key]
                start_chunk_idx, end_chunk_idx = group_store_ranges[config_group_idx]
                group_store_ranges[config_group_idx] = (
                    start_chunk_idx,
                    min(end_chunk_idx, chunk_idx),
                )
            retried_keys = set(store_output.keys_to_retry)
            assert all(
                (key in retried_keys)
                == (chunk_idx >= group_store_ranges[config_group_idx][1])
                for key, (config_group_idx, chunk_idx) in key_chunks.items()
            ), "The keys to retry are not each group's offered keys from its cut"
            assert retried_keys.isdisjoint(store_output.keys_to_store), (
                "A key is both stored and retried"
            )

        if not store_output.keys_to_store:
            for config_group_idx, (_, num_chunks) in enumerate(group_store_ranges):
                next_idxs[config_group_idx] = max(
                    next_idxs[config_group_idx], num_chunks
                )
            return _OfferResult(
                not store_output.keys_to_retry,
                dropped,
                retry_reason=store_output.retry_reason,
            )

        for config_group_idx, (_, num_chunks) in enumerate(group_store_ranges):
            next_idxs[config_group_idx] = max(next_idxs[config_group_idx], num_chunks)

        # Blocks that a running request cannot free are watched only once it
        # finishes.
        add_store_job(
            self._config,
            self._events_tracker,
            req_status,
            new_offload_keys,
            candidates.positions,
            candidates.key_chunks,
            store_output,
            sink,
        )
        return _OfferResult(not store_output.keys_to_retry, dropped, True)

    def _dropped_pending_chunks(
        self,
        req_status: RequestOffloadState,
        start_chunk_idxs: Sequence[int],
        candidates: StoreCandidates,
    ) -> frozenset[tuple[int, int]]:
        """The chunks past the stored progress that hold a 0.

        Groups that free running blocks are skipped: a 0 there can be a
        reused gap block rather than a dropped store.
        Any other group's storable chunks are fully allocated, so a 0 there
        can only come from the drain zeroing a chunk whose source block was
        reused.
        Reading the block table rather than the offered keys keeps this
        independent of how the candidates are filtered.

        Args:
            req_status: the request of the pass.
            start_chunk_idxs: for each group, the stored progress before the
                pass.
            candidates: the selection of the pass.

        """
        blocks_per_chunk = self._config.blocks_per_chunk
        dropped: set[tuple[int, int]] = set()
        for config_group_idx, (group_config, group_state, (_, num_chunks)) in enumerate(
            zip(
                self._config.kv_group_configs,
                req_status.group_states,
                candidates.group_ranges,
            )
        ):
            if group_config.frees_running_blocks or group_config.requires_cow_source:
                continue
            block_ids = group_state.block_ids
            for chunk_idx in range(start_chunk_idxs[config_group_idx], num_chunks):
                chunk_start = chunk_idx * blocks_per_chunk
                if any(
                    block_ids[j] == 0
                    for j in range(chunk_start, chunk_start + blocks_per_chunk)
                ):
                    dropped.add((config_group_idx, chunk_idx))
        return frozenset(dropped)
