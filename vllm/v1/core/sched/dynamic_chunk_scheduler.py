# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V1 schedulers reconciling multi-byte macro-steps and chunk-clock KV bounds."""

from vllm.v1.core.chunk_clock_kv_manager import (
    ChunkBoundTracker,
    ChunkClockKVManager,
    ChunkClockSlidingWindowManager,
    get_chunk_tracker,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput


class DynamicChunkScheduler(Scheduler):
    """V1 scheduler for dual-clock dynamic-chunking models."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.chunk_tracker: ChunkBoundTracker = get_chunk_tracker(self.cache_config)
        self._chunk_managers: list[
            ChunkClockKVManager | ChunkClockSlidingWindowManager
        ] = []
        self._step_prefill_reqs: dict[int, set[str]] = {}
        self._in_flight_prefill_bytes: dict[str, int] = {}
        self._untrimmed_prefill_reqs: set[str] = set()
        coordinator = getattr(self.kv_cache_manager, "coordinator", None)
        managers = (
            getattr(coordinator, "single_type_managers", ()) if coordinator else ()
        )
        for mgr in managers:
            if isinstance(mgr, (ChunkClockKVManager, ChunkClockSlidingWindowManager)):
                mgr.bind_tracker(self.chunk_tracker)
                self._chunk_managers.append(mgr)

    def _prepare_prefill_and_bounds(self) -> set[str]:
        prefill_ids: set[str] = set()
        has_mgrs = bool(self._chunk_managers)
        budget = int(self.max_num_scheduled_tokens)
        inflight_map = self._in_flight_prefill_bytes
        tracker = self.chunk_tracker
        for req in self.running:
            rid = req.request_id
            rem_prompt = req.num_prompt_tokens - req.num_computed_tokens
            if rem_prompt > 0:
                prefill_ids.add(rid)
                if has_mgrs:
                    tracker.on_schedule_prefill(
                        rid, inflight_map.get(rid, 0) + min(rem_prompt, budget)
                    )
            elif has_mgrs:
                in_flight = (
                    inflight_map.get(rid, 0) + req.num_output_placeholder_steps + 1
                )
                tracker.on_schedule_decode(rid, in_flight)
        if self.waiting:
            for req in self.waiting:
                rid = req.request_id
                rem_prompt = req.num_prompt_tokens - req.num_computed_tokens
                if rem_prompt > 0:
                    prefill_ids.add(rid)
                    if has_mgrs:
                        tracker.on_schedule_prefill(
                            rid, inflight_map.get(rid, 0) + min(rem_prompt, budget)
                        )
                elif has_mgrs:
                    tracker.on_schedule_decode(rid, inflight_map.get(rid, 0) + 1)
        return prefill_ids

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        prefill_candidates = self._prepare_prefill_and_bounds()
        out = super().schedule(throttle_prefills)
        step_pf = (
            prefill_candidates & set(out.num_scheduled_tokens)
            if prefill_candidates
            else set()
        )
        self._step_prefill_reqs[id(out)] = step_pf
        for rid in step_pf:
            self._in_flight_prefill_bytes[rid] = self._in_flight_prefill_bytes.get(
                rid, 0
            ) + int(out.num_scheduled_tokens[rid])
            self._untrimmed_prefill_reqs.add(rid)
        if self.chunk_tracker.pending_overwrites:
            overwrites: dict[str, tuple[list[int], ...]] = {}
            for req_id in list(self.chunk_tracker.pending_overwrites):
                if req_id in out.num_scheduled_tokens:
                    self.chunk_tracker.pending_overwrites.discard(req_id)
                    overwrites[req_id] = tuple(
                        [b.block_id for b in mgr.req_to_blocks.get(req_id, ())]
                        for mgr in self._chunk_managers
                    )
            if overwrites:
                out.block_table_overwrites = overwrites
        return out

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        prefill_reqs = self._step_prefill_reqs.pop(id(scheduler_output), set())
        for rid in prefill_reqs:
            rem = self._in_flight_prefill_bytes.get(rid, 0) - int(
                scheduler_output.num_scheduled_tokens.get(rid, 0)
            )
            if rem > 0:
                self._in_flight_prefill_bytes[rid] = rem
            else:
                self._in_flight_prefill_bytes.pop(rid, None)

        sampled_list = model_runner_output.sampled_token_ids or ()
        req_index_map = {
            rid: idx for idx, rid in enumerate(model_runner_output.req_ids)
        }

        for req_id in scheduler_output.num_scheduled_tokens:
            if req_id in prefill_reqs:
                continue
            request = self.requests.get(req_id)
            if request is None or req_id not in req_index_map:
                continue
            r_idx = req_index_map[req_id]
            gen_ids = sampled_list[r_idx] if r_idx < len(sampled_list) else ()
            k = len(gen_ids)

            output_is_stale = (
                request.is_finished()
                or request.num_stale_output_tokens > 0
                or getattr(request, "drop_stale_output", False)
            )
            if output_is_stale:
                continue

            delta = k - 1
            if delta != 0:
                request.num_computed_tokens = max(
                    request.num_prompt_tokens, request.num_computed_tokens + delta
                )

            if request.num_output_placeholder_steps > 0:
                if k == 0:
                    request.num_output_placeholder_steps -= 1
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= 1
                elif k > 1 and request.num_output_placeholders > 0:
                    request.num_output_placeholders += k - 1

        committed_list = model_runner_output.committed_chunks_per_req
        if committed_list and self._chunk_managers:
            inflight_map = self._in_flight_prefill_bytes
            tracker = self.chunk_tracker
            for req_id, exact_chunks in zip(
                model_runner_output.req_ids, committed_list
            ):
                req = self.requests.get(req_id)
                if req is None or req.is_finished():
                    continue
                pf_inflight = inflight_map.get(req_id, 0)
                in_flight = pf_inflight + req.num_output_placeholder_steps + 1
                tight_slots = tracker.on_step_settled(req_id, exact_chunks, in_flight)
                if req_id in prefill_reqs or (
                    pf_inflight == 0 and req_id in self._untrimmed_prefill_reqs
                ):
                    did_trim = False
                    for mgr in self._chunk_managers:
                        if mgr.trim_to_chunks(req_id, tight_slots) is not None:
                            did_trim = True
                    if did_trim:
                        tracker.pending_overwrites.add(req_id)
                    if (
                        pf_inflight == 0
                        and req.num_computed_tokens >= req.num_prompt_tokens
                    ):
                        self._untrimmed_prefill_reqs.discard(req_id)

        engine_outputs = super().update_from_output(
            scheduler_output, model_runner_output
        )

        if len(self.chunk_tracker.committed) != len(self.requests):
            for req_id in list(self.chunk_tracker.committed):
                if req_id not in self.requests:
                    self.chunk_tracker.remove_request(req_id)
                    self._in_flight_prefill_bytes.pop(req_id, None)
                    self._untrimmed_prefill_reqs.discard(req_id)

        return engine_outputs


class DynamicChunkAsyncScheduler(DynamicChunkScheduler, AsyncScheduler):
    """Asynchronous V1 scheduler for dual-clock dynamic-chunking models."""
