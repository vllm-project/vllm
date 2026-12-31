# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from itertools import chain
from typing import NamedTuple

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.base import (  # noqa: E501
    StoreJobSink,
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.boundary import (  # noqa: E501
    build_aligned_boundary_store_jobs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.candidates import (  # noqa: E501
    StoreCandidates,
    add_store_job,
    decode_alignment,
    final_swa_tail_start_chunk,
    select_store_candidates,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import OffloadKey, OffloadPolicy, StoreTrigger

logger = init_logger(__name__)

# Count declined passes after transfer completions. A store resets the
# count. If nothing can free room, abandon the drain on that pass even
# without a completion.
_MAX_DRAIN_DECLINES = 64
# The chunks past the offload limit that are remembered for a later hit. Older
# ones are forgotten, and a hit then leaves them out of the chunk-level tiers.
_MAX_UNOFFERED_KEYS = 65536


class _OfferResult(NamedTuple):
    """What one offer pass did."""

    # Nothing remains to offer, so a drain of the request is complete.
    done: bool
    # (group index, chunk) pairs past the stored progress that a reused source
    # block dropped. Always empty for a running request.
    dropped: frozenset[tuple[int, int]] = frozenset()
    # A store job was made, so this pass advanced the request's tail.
    progressed: bool = False


class OnComputeStoreHandler(StoreTriggerHandler):
    """Stores computed chunks and retained recurrent states at request finish."""

    trigger = StoreTrigger.ON_COMPUTE

    def __init__(
        self,
        config: SchedulerOffloadConfig,
        events_tracker: OffloadingEventsTracker,
    ):
        super().__init__(config, events_tracker)
        self._decode_alignments = tuple(
            decode_alignment(config, group) for group in config.kv_group_configs
        )
        # req_id -> per group, the index of the next chunk to offer.
        self._next_stored_chunk_idxs: dict[ReqId, list[int]] = {}
        self._tokens_per_chunk = tuple(
            g.tokens_per_chunk for g in config.kv_group_configs
        )
        # First token count at which any computed chunk can advance.
        self._next_offer_tokens: dict[ReqId, int] = {}
        # Finished requests whose unstored tail is still offered.
        self._draining: set[ReqId] = set()
        # Per draining request, the chunks a reused source block dropped.
        self._dropped_chunks: dict[ReqId, set[tuple[int, int]]] = {}
        # Per draining request, consecutive passes that made no store job.
        self._drain_declines: dict[ReqId, int] = {}
        # Chunks that finished requests computed past their offload limit.
        self._unoffered_keys: OrderedDict[OffloadKey, None] = OrderedDict()

    @override
    def on_request_admitted(
        self,
        req_status: RequestOffloadState,
        num_hit_tokens: int,
    ) -> None:
        # Start at the hit boundary: ON_HIT offers the chunks the hit reads.
        # Round down: after a partial-tail hit the last chunk is only
        # checkpointed up to the hit, so it must still be offered.
        req_id = req_status.req.request_id
        next_idxs = [
            num_hit_tokens // group_config.tokens_per_chunk
            for group_config in self._config.kv_group_configs
        ]
        # A hit can end in chunks that no request offered. They are still new.
        if self._unoffered_keys:
            for i, group_state in enumerate(req_status.group_states):
                keys = group_state.offload_keys
                idx = min(next_idxs[i], len(keys))
                while idx and keys[idx - 1] in self._unoffered_keys:
                    idx -= 1
                    del self._unoffered_keys[keys[idx]]
                    next_idxs[i] = idx
        # A preempted request can hit chunks that it computed itself and that
        # were declined. They are still new.
        if (previous := self._next_stored_chunk_idxs.get(req_id)) is not None:
            next_idxs = [min(pair) for pair in zip(previous, next_idxs, strict=True)]
        self._next_stored_chunk_idxs[req_id] = next_idxs
        self._next_offer_tokens.pop(req_id, None)

    @override
    def on_request_removed(self, req_id: ReqId) -> None:
        self._next_stored_chunk_idxs.pop(req_id, None)
        self._next_offer_tokens.pop(req_id, None)
        self._forget_drain(req_id)

    @override
    def on_request_restarted(self, req_id: ReqId) -> None:
        # Keep the progress: on_request_admitted() lowers it to the next hit.
        self._forget_drain(req_id)

    @override
    def on_load_failed(self, req_status: RequestOffloadState) -> None:
        # Core has already truncated computed tokens to the surviving prefix.
        # Lower the cursor so the recomputed suffix can be offered again.
        # Request-level policy still offers every chunk, including hits.
        if req_status.offloading_context.policy != OffloadPolicy.CHUNK_LEVEL:
            return
        req_id = req_status.req.request_id
        self._next_offer_tokens.pop(req_id, None)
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
        self._next_offer_tokens.clear()
        self._draining.clear()
        self._dropped_chunks.clear()
        self._drain_declines.clear()

    def _forget_drain(self, req_id: ReqId) -> None:
        self._draining.discard(req_id)
        self._dropped_chunks.pop(req_id, None)
        self._drain_declines.pop(req_id, None)

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        next_idxs = self._next_stored_chunk_idxs.get(req_status.req.request_id)
        if next_idxs is None:
            return 0
        # The final SWA tail at finish can start below the stored progress.
        tail_start = final_swa_tail_start_chunk(
            self._config,
            req_status,
            config_group_idx,
            self._decode_alignments[config_group_idx],
        )
        if tail_start is None:
            return next_idxs[config_group_idx]
        return min(next_idxs[config_group_idx], tail_start)

    @staticmethod
    def _advance_stored_idx(
        next_idxs: list[int], group_store_ranges: Sequence[tuple[int, int]]
    ) -> None:
        # The finish-time clamp can lower the end below the stored progress.
        for i, (_, end) in enumerate(group_store_ranges):
            next_idxs[i] = max(next_idxs[i], end)

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        self._build_chunk_jobs(scheduler_output, req_states, sink)

        # Recurrent groups are not in the chunk drain. The finish callback
        # snapshotted the last retained decode block before Core freed it.
        finished_boundary_state_offloads = {}
        for req_id in scheduler_output.finished_req_ids or ():
            req_status = req_states.get(req_id)
            if req_status is not None:
                self._remember_unoffered(req_status)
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

    def _remember_unoffered(self, req_status: RequestOffloadState) -> None:
        """Remember the computed chunks past the request's offload limit.
        With offload_prompt_only, these are the decode chunks of a turn. The
        next turn hits them as prompt chunks."""
        num_tokens = req_status.req.num_computed_tokens
        num_offered_tokens = req_status.num_offloadable_tokens(num_tokens)
        for group_config, group_state in zip(
            self._config.kv_group_configs, req_status.group_states
        ):
            keys = group_state.offload_keys
            for chunk_idx in range(
                req_status.storable_chunks(
                    group_config, group_state, num_offered_tokens
                ),
                req_status.storable_chunks(group_config, group_state, num_tokens),
            ):
                self._unoffered_keys[keys[chunk_idx]] = None
        while len(self._unoffered_keys) > _MAX_UNOFFERED_KEYS:
            self._unoffered_keys.popitem(last=False)

    def _build_chunk_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
        *,
        eligible: Collection[ReqId] | None = None,
    ) -> None:
        # Drains first: a finished request's source blocks are already free,
        # so deferring one can lose it outright. A request that finished this
        # step is offered here too.
        finished = scheduler_output.finished_req_ids or ()
        for req_id in list(chain(finished, self._draining)):
            if eligible is not None and req_id not in eligible:
                continue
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
                self._drain_declines.pop(req_id, None)
            elif sink.transfers_completed or not sink.may_free_room:
                declines = self._drain_declines.get(req_id, 0) + 1
                if declines >= _MAX_DRAIN_DECLINES or not sink.may_free_room:
                    logger.warning(
                        "Request %s: abandoning its drain after %d declined pass(es)",
                        req_id,
                        declines,
                    )
                    if dropped:
                        sink.record_dropped_chunks(len(dropped))
                    sink.record_allocation_failure()
                    self._forget_drain(req_id)
                    continue
                self._drain_declines[req_id] = declines
            self._draining.add(req_id)

        next_offer_tokens = (
            self._next_offer_tokens if self.trigger is StoreTrigger.ON_COMPUTE else None
        )
        for req_id, num_scheduled in scheduler_output.num_scheduled_tokens.items():
            if req_id in finished or (eligible is not None and req_id not in eligible):
                continue
            req_status = req_states.get(req_id)
            if req_status is None:
                continue
            if (
                next_offer_tokens is not None
                and req_status.req.num_computed_tokens + num_scheduled
                < next_offer_tokens.get(req_id, 0)
            ):
                continue
            self._offer(req_status, scheduler_output, sink, drain=False)

    @override
    def draining_req_ids(self) -> Collection[ReqId]:
        return self._draining

    @override
    def needs_write_candidates(self, scheduler_output: SchedulerOutput) -> bool:
        return bool(scheduler_output.finished_req_ids or self._draining)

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
        next_idxs = self._next_stored_chunk_idxs.get(req_id)
        if next_idxs is None:
            # A request can drain without a full block table at admission.
            next_idxs = [0] * len(req_status.group_states)
            self._next_stored_chunk_idxs[req_id] = next_idxs
        candidates = select_store_candidates(
            self._config, scheduler_output, req_status, next_idxs
        )
        result = self._store_candidates(
            req_status, next_idxs, candidates, sink, drain=drain
        )
        if not drain:
            # Use the cursors after retries. ON_HIT has its own offer path.
            self._update_next_offer_tokens(req_status, next_idxs)
        return result

    def _update_next_offer_tokens(
        self, req_status: RequestOffloadState, next_idxs: Sequence[int]
    ) -> None:
        next_tokens = sys.maxsize
        for idx, size in zip(next_idxs, self._tokens_per_chunk, strict=True):
            threshold = (idx + 1) * size
            if threshold < next_tokens:
                next_tokens = threshold
        req = req_status.req
        # A streaming turn can raise the prompt limit but not the explicit cap.
        limit = (
            req_status.max_offload_tokens
            if req.resumable
            else req_status.offload_token_limit
        )
        if limit is not None and next_tokens > limit:
            next_tokens = sys.maxsize
        self._next_offer_tokens[req.request_id] = next_tokens

    def _store_candidates(
        self,
        req_status: RequestOffloadState,
        next_idxs: list[int],
        candidates: StoreCandidates | None,
        sink: StoreJobSink,
        *,
        drain: bool,
    ) -> _OfferResult:
        req_id = req_status.req.request_id
        if candidates is None:
            # Only the drain path checks the done flag.
            return _OfferResult(True)

        dropped = (
            self._dropped_pending_chunks(req_status, next_idxs, candidates)
            if drain
            else frozenset()
        )
        new_offload_keys = candidates.keys
        group_store_ranges = candidates.group_ranges

        if not new_offload_keys:
            self._advance_stored_idx(next_idxs, group_store_ranges)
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

        self._advance_stored_idx(next_idxs, group_store_ranges)
        if not store_output.keys_to_store:
            return _OfferResult(not store_output.keys_to_retry, dropped)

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
