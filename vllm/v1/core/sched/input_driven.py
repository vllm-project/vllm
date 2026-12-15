# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduling of the input-driven persistent-state stream mode.

A model that declares the mode runs each input of a request whole in one row
and feeds none of the row's tokens back. `Scheduler` mixes in
`InputDrivenSchedulerMixin` and calls it only for such a model.
"""

import itertools
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from vllm.config import SchedulerConfig
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput
from vllm.v1.engine.input_driven import (
    changed_fixed_parameter,
    refused_parameter,
    refused_stream_parameter,
)
from vllm.v1.request import Request, RequestStatus, StreamEnd, StreamingUpdate
from vllm.v1.token_buffer import TokenBuffer
from vllm.v1.utils import ConstantList

logger = init_logger(__name__)


class InputStep:
    """The budgets and scheduled requests of the step `Scheduler.schedule`
    builds, as the input-driven mode reads and updates them. The scheduler
    reuses one."""

    __slots__ = (
        "token_budget",
        "input_budget",
        "encoder_compute_budget",
        "draft_slots",
        "num_encoder_inputs",
        "scheduled_timestamp",
        "new_reqs",
        "running_reqs",
        "req_to_new_blocks",
        "num_scheduled_tokens",
        "scheduled_encoder_inputs",
    )

    def __init__(self) -> None:
        self.token_budget = 0
        self.input_budget = 0
        self.encoder_compute_budget = 0
        self.draft_slots = 0
        # Encoder inputs scheduled in the step.
        self.num_encoder_inputs = 0
        self.scheduled_timestamp = 0.0
        self.new_reqs: list[Request] = []
        self.running_reqs: list[Request] = []
        self.req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        self.num_scheduled_tokens: dict[str, int] = {}
        self.scheduled_encoder_inputs: dict[str, list[int]] = {}

    def begin(
        self,
        *,
        token_budget: int,
        input_budget: int,
        encoder_compute_budget: int,
        draft_slots: int,
        scheduled_timestamp: float,
        new_reqs: list[Request],
        running_reqs: list[Request],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        num_scheduled_tokens: dict[str, int],
        scheduled_encoder_inputs: dict[str, list[int]],
    ) -> None:
        """Start a step with its budgets and the containers it fills."""
        self.token_budget = token_budget
        self.input_budget = input_budget
        self.encoder_compute_budget = encoder_compute_budget
        self.draft_slots = draft_slots
        self.num_encoder_inputs = 0
        self.scheduled_timestamp = scheduled_timestamp
        self.new_reqs = new_reqs
        self.running_reqs = running_reqs
        self.req_to_new_blocks = req_to_new_blocks
        self.num_scheduled_tokens = num_scheduled_tokens
        self.scheduled_encoder_inputs = scheduled_encoder_inputs

    def end(self) -> None:
        """Drop the step's requests once `Scheduler.schedule` no longer needs
        the step, so that the scheduler keeps no request alive between steps;
        the containers passed to `begin` stay with `Scheduler.schedule`."""
        self.new_reqs = []
        self.running_reqs = []
        self.req_to_new_blocks = {}
        self.num_scheduled_tokens = {}
        self.scheduled_encoder_inputs = {}


class InputDrivenSchedulerMixin:
    """The `Scheduler` methods of the input-driven stream mode: the arrival
    checks and queue of a stream's inputs, the walk that schedules each input
    whole in precedence order, promotion, and the end of each row."""

    # Provided by `Scheduler`.
    input_driven: bool
    row_bound: int | None
    is_encoder_decoder: bool
    state_reads_positions: bool
    collect_stats: bool
    scheduler_config: SchedulerConfig
    max_model_len: int
    max_num_scheduled_tokens: int
    max_num_encoder_input_tokens: int
    max_num_active_reqs: int
    num_sampled_tokens_per_step: int
    num_lookahead_tokens: int
    scheduler_reserve_full_isl: bool
    policy: SchedulingPolicy
    _pause_state: PauseState
    encoder_cache_manager: EncoderCacheManager
    kv_cache_manager: KVCacheManager
    requests: dict[str, Request]
    running: list[Request]
    waiting: RequestQueue
    kv_holding_waiting: RequestQueue
    deferred_waiting: set[Request]
    resumed_streaming_sessions: set[Request]
    num_waiting_for_streaming_input: int
    ended_state_streams: list[tuple[Request, RequestError | None]]
    refused_requests: list[tuple[Request, RequestError]]
    deferred_inputs: dict[Request, None]
    kv_allocation_error_reqs: dict[str, RequestError]
    rejected_input_reqs: dict[str, RequestError]
    if TYPE_CHECKING:

        def _plan_encoder_inputs(
            self,
            request: Request,
            num_computed_tokens: int,
            num_new_tokens: int,
            encoder_compute_budget: int,
            shift_computed_tokens: int,
            *,
            publication_inputs: list[int] | None = None,
        ) -> tuple[
            list[int], int, int, list[int], list[int], list[tuple[str, int]]
        ]: ...

        def _allocate_encoder_inputs(
            self,
            request: Request,
            local_input_ids: list[int],
            external_load_ids: list[int],
            duplicate_input_ids: list[int],
            pending_evictions: list[tuple[str, int]],
        ) -> None: ...

        def _set_kv_fetch_stage(self, request: Request, stage: str | None) -> None: ...

        def _unreserve_parked(self, request: Request) -> None: ...

        def _update_request_as_session(
            self, session: Request, update: StreamingUpdate
        ) -> bool: ...

        def _end_parked_stream(
            self,
            request: Request,
            status: RequestStatus,
            error: RequestError | None = None,
        ) -> None: ...

        def _free_request(
            self, request: Request, delay_free_blocks: bool = False
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]: ...

    def _add_input_driven_request(
        self, request: Request, existing: Request | None
    ) -> bool:
        """Check `request`, an ADD to an input-driven model, against the
        request `existing` under its id, and queue, refuse or end what the
        mode handles.

        Returns:
            Whether `request` is handled; otherwise `add_request` adds it.

        """
        if existing is not None and existing.resumable:
            self._add_stream_input(existing, request)
            return True
        if existing is None and not request.resumable:
            if (error := self._plain_request_refusal(request)) is not None:
                request.status = RequestStatus.FINISHED_ERROR
                self.refused_requests.append((request, error))
                return True
        elif existing is None:
            if (end := self._input_end(request, None)) is not None:
                # The input that opens the stream ends it: nothing is held.
                request.status = end.status
                self.ended_state_streams.append((request, end.error))
                return True
            request.accepted_position_length = request.num_prompt_tokens
        return False

    def _add_stream_input(self, stream: Request, request: Request) -> None:
        """Check `request`, an input or the close of the input-driven stream
        `stream`, and queue it, fold it as the first input, or end the stream
        with it."""
        assert stream.streaming_queue is not None
        if self._end_entry(stream) is not None:
            # An input or close after the stream's end entry is dropped.
            return
        update = StreamingUpdate.from_request(request)
        if update is None:
            end: StreamEnd | None = StreamEnd(RequestStatus.FINISHED_STOPPED)
        else:
            end = self._input_end(request, stream)
        if end is not None:
            self._queue_entry(stream, end)
            return
        assert update is not None
        stream.accepted_position_length += request.num_prompt_tokens
        if stream.num_computed_tokens == 0 and not stream.num_tokens:
            # The first input of an admitted stream becomes its prompt.
            self._update_request_as_session(stream, update)
            return
        self._queue_entry(stream, update)

    def _queue_entry(self, stream: Request, entry: StreamingUpdate | StreamEnd) -> None:
        """Append `entry`, an input or the end entry of an input-driven stream,
        to the stream's queue and act on the queue's head: promote an input, or
        finish the stream at once at an end entry that it has reached with no
        row in flight. An idle stream that receives an input runs again."""
        assert stream.streaming_queue is not None
        stream.streaming_queue.append(entry)
        self._promote_input(stream)
        if (end := self._finishing_end(stream)) is not None:
            self._end_parked_stream(stream, end.status, end.error)
        elif stream.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            # An idle stream runs again.
            self.kv_holding_waiting.remove_request(stream)
            self.deferred_waiting.discard(stream)
            stream.status = RequestStatus.RUNNING
            self.running.append(stream)
            self.num_waiting_for_streaming_input -= 1

    @staticmethod
    def _end_entry(stream: Request) -> StreamEnd | None:
        """The end entry of an input-driven stream, always its last queued."""
        queue = stream.streaming_queue
        if queue and isinstance(last := queue[-1], StreamEnd):
            return last
        return None

    @staticmethod
    def _holds_input(request: Request) -> bool:
        """Whether an input-driven request holds an input it has not
        scheduled."""
        return request.num_computed_tokens < request.num_tokens

    def _has_accepted_work(self, stream: Request) -> bool:
        """Whether an input-driven stream holds or queues an accepted input or
        has a row in flight."""
        return (
            self._holds_input(stream)
            or bool(stream.streaming_queue)
            or stream.num_in_flight_tokens > 0
        )

    def _finishing_end(self, stream: Request) -> StreamEnd | None:
        """The end entry that an input-driven stream finishes at now: the
        entry heads the stream's queue, the stream holds no input and it has
        no row in flight; otherwise None."""
        queue = stream.streaming_queue
        if not queue or stream.num_in_flight_tokens > 0 or self._holds_input(stream):
            return None
        # Promotion takes every input that reaches the head of such a queue.
        end = queue[0]
        assert isinstance(end, StreamEnd)
        return end

    def _input_end(self, request: Request, stream: Request | None) -> StreamEnd | None:
        """The end entry that `request`, an input of an input-driven stream,
        becomes if it carries a refused or changed parameter, would take the
        stream past `max_model_len`, or cannot fit an otherwise empty step;
        None if it passes these checks.

        Args:
            request: The arriving input.
            stream: The stream the input continues, or None for the input
                that opens it.

        """
        params = request.sampling_params
        refusal = refused_stream_parameter(params, request.lora_request)
        if (
            refusal is None
            and stream is not None
            and params is not None
            and stream.sampling_params is not None
        ):
            refusal = changed_fixed_parameter(params, stream.sampling_params)
        if refusal is not None:
            return StreamEnd(RequestStatus.FINISHED_ERROR, refusal.to_request_error())
        # The length the accepted inputs reach, or the compacted layout, frontier token
        # and input.
        num_tokens = request.num_prompt_tokens
        if stream is None:
            length = num_tokens
        elif self.state_reads_positions:
            length = stream.accepted_position_length + num_tokens
        else:
            length = min(stream.num_tokens, 1) + num_tokens
        if length + self.num_sampled_tokens_per_step > self.max_model_len:
            return StreamEnd(RequestStatus.FINISHED_LENGTH_CAPPED)
        if (error := self._input_fit_error(request)) is not None:
            return StreamEnd(RequestStatus.FINISHED_ERROR, error)
        return None

    def _plain_request_refusal(self, request: Request) -> RequestError | None:
        """The error that refuses `request`, a plain request of an
        input-driven model, at its ADD, or None."""
        refusal = refused_parameter(request.sampling_params, request.lora_request)
        if refusal is not None:
            return refusal.to_request_error()
        return self._input_fit_error(request)

    def _input_fit_error(self, request: Request) -> RequestError | None:
        """The error for an input of an input-driven model that repeats an
        identifier with different embedding counts or cannot fit an otherwise
        empty step, or None."""
        if not self.is_encoder_decoder:
            # A step selects the features in order and compares a repeat's
            # count with its first; the budget tests count the repeat once.
            num_embeds: dict[str, int] = {}
            for feature in request.mm_features:
                count = feature.mm_position.get_num_embeds()
                first = num_embeds.setdefault(feature.identifier, count)
                if first != count:
                    return RequestError(
                        code="validation_error",
                        message="The input repeats the multimodal identifier "
                        f"{feature.identifier!r} with {first} and {count} embeddings",
                    )
        num_tokens = request.num_prompt_tokens
        for name, budget in (
            ("token budget", self.max_num_scheduled_tokens),
            ("input budget", self.scheduler_config.max_num_batched_tokens),
        ):
            if num_tokens > budget:
                return RequestError(
                    code="validation_error",
                    message=f"The input's {num_tokens} tokens exceed the {name} "
                    f"of one step ({budget})",
                )
        features = request.mm_features
        if not self.is_encoder_decoder:
            # A step encodes an item that repeats in the input once.
            features = list({f.identifier: f for f in features}.values())
        total_embeds = sum(f.mm_position.get_num_embeds() for f in features)
        for name, budget in (
            ("encoder compute budget", self.max_num_encoder_input_tokens),
            ("encoder cache", self.encoder_cache_manager.cache_size),
        ):
            if total_embeds > budget:
                return RequestError(
                    code="validation_error",
                    message=f"The input's multimodal items need {total_embeds} "
                    f"encoder embeddings, more than the {name} of one step "
                    f"({budget})",
                )
        return None

    def queue_stream_end(
        self,
        request_id: str,
        status: RequestStatus,
        error: RequestError | None = None,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> None:
        """End the held input-driven stream `request_id` with an input that the
        engine core's ADD guards or preprocessing rejected: the end entry
        follows the accepted inputs, or ends the stream at once into
        `ended_state_streams`."""
        stream = self.requests.get(request_id)
        if stream is not None and stream.resumable and self._end_entry(stream) is None:
            self._queue_entry(stream, StreamEnd(status, error, mm_cache_miss_hashes))

    def _input_eligible(self, request: Request) -> bool:
        """Whether no gate other than a budget holds back the input of
        `request` where the walk reaches it: a running stream's held input,
        or a waiting first input or plain request."""
        if (
            request.request_id in self.kv_allocation_error_reqs
            or request.request_id in self.rejected_input_reqs
        ):
            return False
        if request.status == RequestStatus.RUNNING:
            return self._pause_state != PauseState.PAUSED_ALL
        if self._pause_state != PauseState.UNPAUSED:
            return False
        # A first input converts its admission's reservation; a plain request
        # needs a free row.
        num_row_holders = (
            len(self.running)
            + self.num_waiting_for_streaming_input
            + len(self.resumed_streaming_sessions)
        )
        return (
            request in self.resumed_streaming_sessions
            or num_row_holders < self.max_num_active_reqs
        )

    def _promote_input(self, request: Request) -> None:
        """Make the head of an input-driven request's queue its held input once
        it holds none and has run its first input: bind the request to the
        compacted layout, the frontier token and the input.

        An end entry at the head stays queued: the stream finishes at it once
        it has no row in flight (`_finishing_end`).
        """
        queue = request.streaming_queue
        if (
            not queue
            or not isinstance(update := queue[0], StreamingUpdate)
            or request.num_computed_tokens == 0
            or self._holds_input(request)
        ):
            return
        queue.popleft()
        if request.mm_features and not self.is_encoder_decoder:
            # An encoder-decoder request released its items once scheduled.
            self.encoder_cache_manager.free(request)
        num_replaced = request.num_tokens
        layout = TokenBuffer((request._all_token_ids[-1],))
        layout.extend(update.prompt_token_ids or ())
        # Bind new lists: scheduler outputs already built keep the old ones.
        request.prompt_token_ids = layout
        request._all_token_ids = TokenBuffer(layout)
        request.all_token_ids = ConstantList(request._all_token_ids)
        # An encoder-decoder item sits at position 0 of every layout.
        shift = 0 if self.is_encoder_decoder else 1
        mm_features = update.mm_features or []
        for mm_feature in mm_features:
            mm_feature.mm_position = replace(
                mm_feature.mm_position, offset=mm_feature.mm_position.offset + shift
            )
        request.mm_features = list(mm_features)
        request.num_prompt_tokens = len(layout)
        request.num_computed_tokens = 1
        request.block_hashes = []
        request.arrival_time = update.arrival_time
        if self.state_reads_positions:
            request.position_offset += num_replaced - 1

    def _schedule_inputs(self, step: InputStep) -> None:
        """Walk the inputs that requests hold, in precedence order, within the
        budgets of `step`: the deferred inputs, then the held inputs of the
        other running streams in the order of `running`, then the inputs of
        the other requests in the waiting queue in its order.

        The walk passes over an input that is not eligible or that core
        rejects, schedules whole each eligible input that fits and stops at
        the first eligible input that does not fit. The eligible inputs it
        leaves unscheduled are deferred and take their place among deferred
        inputs in precedence order.
        """
        deferred = self.deferred_inputs
        # The groups are fixed before the walk, which visits each request once.
        walk = itertools.chain(
            list(deferred),
            [r for r in self.running if r not in deferred and self._holds_input(r)],
            [r for r in self.waiting if r not in deferred and self._holds_input(r)],
        )
        left: list[Request] = []
        for request in walk:
            if not self._input_eligible(request):
                continue
            if left or not self._schedule_input(request, step):
                left.append(request)
            else:
                deferred.pop(request, None)
        if step.new_reqs:
            self.waiting.remove_requests(step.new_reqs)
        if new := [r for r in left if r not in deferred]:
            deferred.update(dict.fromkeys(new))
            if self.policy == SchedulingPolicy.PRIORITY:
                # The sort is stable: equal priorities keep their order.
                self.deferred_inputs = dict.fromkeys(
                    sorted(deferred, key=lambda r: r.priority)
                )

    def _schedule_input(self, request: Request, step: InputStep) -> bool:
        """Schedule whole the input an input-driven request holds: the held
        input of a running stream, or a first input or a plain request that
        it admits from the waiting queue, which `_schedule_inputs` then
        removes from the queue.

        Returns:
            Whether the input fits the step or is rejected, so that the walk
            continues past it. An input that fits but whose KV allocation
            fails is not scheduled, and its request is recorded in
            `kv_allocation_error_reqs`; an input that reuses a cached
            identifier with another embedding count is not scheduled, and its
            request is recorded in `rejected_input_reqs`.

        """
        num_new_tokens = request.num_tokens - request.num_computed_tokens
        # Whole or not at all; the arrival check keeps every input within
        # the position clamp.
        if num_new_tokens > min(
            step.token_budget, step.input_budget - step.draft_slots
        ):
            return False
        encoder_inputs_to_schedule: list[int] = []
        external_load_encoder_input: list[int] = []
        duplicate_encoder_inputs: list[int] = []
        encoder_evictions: list[tuple[str, int]] = []
        new_encoder_compute_budget = step.encoder_compute_budget
        if request.has_encoder_inputs:
            # The plan's evictions take effect only when the input is scheduled.
            (
                encoder_inputs_to_schedule,
                num_encoded_tokens,
                new_encoder_compute_budget,
                external_load_encoder_input,
                duplicate_encoder_inputs,
                encoder_evictions,
            ) = self._plan_encoder_inputs(
                request,
                # An encoder-decoder layout encodes its items at position 0.
                0 if self.is_encoder_decoder else request.num_computed_tokens,
                num_new_tokens,
                step.encoder_compute_budget,
                0,
            )
            if num_encoded_tokens != num_new_tokens:
                self._release_encoder_selection(request)
                # A rejected input neither fits nor stops the walk, and its request is
                # no longer eligible.
                return request.request_id in self.rejected_input_reqs
        num_encoder_tokens = 0
        if self.is_encoder_decoder and encoder_inputs_to_schedule:
            num_encoder_tokens = sum(
                request.get_num_encoder_embeds(i) for i in encoder_inputs_to_schedule
            )
        new_blocks = self.kv_cache_manager.allocate_slots(
            request,
            num_new_tokens,
            num_lookahead_tokens=self.num_lookahead_tokens,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=self.scheduler_reserve_full_isl,
            has_scheduled_reqs=bool(self.running),
        )
        if new_blocks is None:
            # A broken invariant, not a shortage that a later step relieves, so the
            # request is neither deferred nor preempted; the next update ends it.
            if request.has_encoder_inputs:
                self._release_encoder_selection(request)
            logger.error(
                "Request %s: the KV cache could not allocate the slots of an "
                "input that fits the step; ending the request.",
                request.request_id,
            )
            self.kv_allocation_error_reqs[request.request_id] = RequestError(
                code="kv_allocation_failed",
                message="The KV cache could not allocate the slots of the "
                "request's input",
                retryable=False,
            )
            return True

        request_id = request.request_id
        if request.status == RequestStatus.RUNNING:
            step.running_reqs.append(request)
            step.req_to_new_blocks[request_id] = new_blocks
        else:
            # Admitted as the waiting loop admits a request.
            self.deferred_waiting.discard(request)
            self.resumed_streaming_sessions.discard(request)
            self.running.append(request)
            if self.collect_stats:
                request.record_event(
                    EngineCoreEventType.SCHEDULED, step.scheduled_timestamp
                )
            if request.prefill_stats and request.num_preemptions <= 0:
                request.prefill_stats.set(
                    num_prompt_tokens=request.num_prompt_tokens,
                    num_local_cached_tokens=0,
                    num_external_cached_tokens=0,
                )
            step.new_reqs.append(request)
            step.req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                request_id
            )
            request.status = RequestStatus.RUNNING
            self._set_kv_fetch_stage(request, None)
            self._unreserve_parked(request)
        step.num_scheduled_tokens[request_id] = num_new_tokens
        step.token_budget -= num_new_tokens
        step.input_budget -= num_new_tokens + step.draft_slots
        if encoder_inputs_to_schedule:
            step.scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
            step.num_encoder_inputs += len(encoder_inputs_to_schedule)
            step.encoder_compute_budget = new_encoder_compute_budget
        if encoder_inputs_to_schedule or external_load_encoder_input:
            self._allocate_encoder_inputs(
                request,
                encoder_inputs_to_schedule,
                external_load_encoder_input,
                duplicate_encoder_inputs,
                encoder_evictions,
            )
        return True

    def _release_encoder_selection(self, request: Request) -> None:
        """Keep nothing of an encoder selection for `request` that the step
        does not schedule: release the cache entries it referenced. The plan
        has already put back the entries it would have evicted."""
        if not self.is_encoder_decoder:
            # An encoder-decoder selection references nothing.
            self.encoder_cache_manager.free(request)

    def _encoder_inputs_freed_at_schedule(self) -> bool:
        """Whether the model is an input-driven encoder-decoder model. The step
        that schedules one of its requests' inputs, which runs whole, takes the
        input's encoder-cache slots and `_update_after_schedule` releases them,
        so a request holds none outside `schedule`. The encoder-decoder manager
        does not record what it released, so no later free may run."""
        return self.input_driven and self.is_encoder_decoder

    @staticmethod
    def _stop_row(request: Request, token_ids: list[int]) -> tuple[list[int], bool]:
        """Test the tokens of a row of an input-driven model, in order, for a
        stop; at the first, finish the request and drop the tokens after it.

        Returns:
            The tokens to publish and whether the row stopped.

        """
        params = request.sampling_params
        assert params is not None
        for i, token_id in enumerate(token_ids):
            if token_id == params.eos_token_id:
                request.status = RequestStatus.FINISHED_STOPPED
            elif token_id in params.stop_token_ids_set:
                request.status = RequestStatus.FINISHED_STOPPED
                request.stop_reason = token_id
            else:
                continue
            return token_ids[: i + 1], True
        return token_ids, False

    def _settle_stream(self, stream: Request, outputs: list[EngineCoreOutput]) -> bool:
        """After the last row in flight of an input-driven stream that holds no
        input, finish it at its end entry, publishing its terminal output to
        `outputs`, or make it idle.

        Returns:
            Whether the stream left `running`; the caller enqueues an idle one.

        """
        if (end := self._finishing_end(stream)) is not None:
            stream.status = end.status
            kv_transfer_params, ec_transfer_params = self._free_request(stream)
            outputs.append(
                EngineCoreOutput(
                    request_id=stream.request_id,
                    new_token_ids=[],
                    finish_reason=stream.get_finished_reason(),
                    events=stream.take_events(),
                    kv_transfer_params=kv_transfer_params,
                    ec_transfer_params=ec_transfer_params,
                    trace_headers=stream.trace_headers,
                    error=end.error,
                    terminal=True,
                    mm_cache_miss_hashes=end.mm_cache_miss_hashes,
                )
            )
            return True
        if self._has_accepted_work(stream):
            return False
        stream.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        self.num_waiting_for_streaming_input += 1
        return True

    def _add_row_bound_errors(
        self, req_ids: Iterable[str], request_errors: dict[str, RequestError]
    ) -> None:
        """Record in `request_errors` the error of each unfinished request in
        `req_ids`, whose row returned more tokens than the row bound."""
        # A request whose row also failed ends once, as an overflow.
        for req_id in req_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            logger.warning(
                "Request %s: a row returned more than "
                "persistent_state_max_row_output_tokens=%d tokens.",
                req_id,
                self.row_bound,
            )
            request_errors[req_id] = RequestError(
                code="row_bound_exceeded",
                message="The row returned more tokens than "
                f"persistent_state_max_row_output_tokens ({self.row_bound})",
                retryable=False,
            )
