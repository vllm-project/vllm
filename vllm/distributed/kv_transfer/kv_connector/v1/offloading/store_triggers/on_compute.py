# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Collection, Mapping, Sequence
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
    final_swa_tail_start_chunk,
    select_store_candidates,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    OffloadKey,
    OffloadPolicy,
    StoreTrigger,
)

logger = init_logger(__name__)

# A drain that stores nothing for this many consecutive passes is abandoned:
# the tier cannot make room, and the request state would otherwise be retained
# indefinitely. Only passes that call prepare_store and get nothing count.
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
        # Per draining request, consecutive passes that made no store job.
        self._drain_declines: dict[ReqId, int] = {}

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
    def reset(self) -> None:
        # Active requests store again from chunk 0.
        self._next_stored_chunk_idxs.clear()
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
            self._config, req_status, config_group_idx
        )
        if tail_start is None:
            return next_idxs[config_group_idx]
        return min(next_idxs[config_group_idx], tail_start)

    def _next_idxs(self, req_status: RequestOffloadState) -> list[int]:
        """The next chunk to offer in each group, created at 0."""
        req_id = req_status.req.request_id
        next_idxs = self._next_stored_chunk_idxs.get(req_id)
        if next_idxs is None:
            next_idxs = [0] * len(req_status.group_states)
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
                self._drain_declines.pop(req_id, None)
            else:
                declines = self._drain_declines.get(req_id, 0) + 1
                if declines >= _MAX_DRAIN_DECLINES:
                    logger.warning(
                        "Request %s: abandoning its drain after %d passes "
                        "without a store",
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
        blocks_per_chunk = self._config.blocks_per_chunk
        req_id = req_status.req.request_id
        req = req_status.req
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
            new_offload_keys, req_status.make_req_context(), drain=drain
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
            return _OfferResult(not store_output.keys_to_retry, dropped)

        ordered_keys_to_store = tuple(dict.fromkeys(store_output.keys_to_store))
        keys_to_store = set(ordered_keys_to_store)

        store_chunks: list[list[tuple[int, OffloadKey]]] = [
            [] for _ in group_store_ranges
        ]
        for key, (group_idx, chunk_idx) in zip(
            new_offload_keys, candidates.key_chunks, strict=True
        ):
            if key in keys_to_store:
                store_chunks[group_idx].append((chunk_idx, key))

        group_sizes: list[int] = []
        block_indices: list[int] = []
        src_block_ids: list[int] = []
        fenced_block_ids: list[int] = []
        deferred_fence_block_ids: list[int] = []
        for group_config, group_state, chunks in zip(
            self._config.kv_group_configs,
            req_status.group_states,
            store_chunks,
        ):
            is_sliding_window = group_config.sliding_window_size_in_chunks is not None
            block_ids = group_state.block_ids
            num_group_blocks = 0
            start_gpu_block_idx: int | None = None
            for chunk_idx, offload_key in chunks:
                self._events_tracker.record_store(
                    req, group_config, chunk_idx, offload_key
                )

                gpu_block_idx = chunk_idx * blocks_per_chunk
                if start_gpu_block_idx is None:
                    start_gpu_block_idx = gpu_block_idx
                for i in range(blocks_per_chunk):
                    block_id = block_ids[gpu_block_idx + i]
                    # Keep null pages inside the chunk as placeholders so
                    # later blocks retain their logical offsets in the CPU
                    # chunk. The null GPU block is zeroed and can be copied
                    # safely; it must not be fenced as a live allocation.
                    src_block_ids.append(block_id)
                    num_group_blocks += 1
                    if block_id == 0:
                        continue
                    if is_sliding_window:
                        fenced_block_ids.append(block_id)
                    else:
                        deferred_fence_block_ids.append(block_id)

            group_sizes.append(num_group_blocks)
            block_indices.append(start_gpu_block_idx or 0)

        for config_group_idx, (_, num_chunks) in enumerate(group_store_ranges):
            next_idxs[config_group_idx] = max(next_idxs[config_group_idx], num_chunks)

        # the non-sliding window blocks will be watched only
        # when the request finishes
        sink.add_job(
            req_id,
            ordered_keys_to_store,
            GPULoadStoreSpec(
                src_block_ids,
                group_sizes=group_sizes,
                block_indices=block_indices,
            ),
            store_output.store_spec,
            fenced_block_ids=fenced_block_ids or None,
            deferred_fence_block_ids=deferred_fence_block_ids,
        )
        return _OfferResult(not store_output.keys_to_retry, dropped, True)

    def _dropped_pending_chunks(
        self,
        req_status: RequestOffloadState,
        start_chunk_idxs: Sequence[int],
        candidates: StoreCandidates,
    ) -> frozenset[tuple[int, int]]:
        """The dense-group chunks past the stored progress that hold a 0.

        A dense group's storable chunks are fully allocated, so a 0 there can
        only come from the drain zeroing a chunk whose source block was
        reused. Reading the block table rather than the offered keys keeps
        this independent of how the candidates are filtered.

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
            if (
                group_config.sliding_window_size_in_chunks is not None
                or group_config.requires_cow_source
            ):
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
