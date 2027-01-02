# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import copy
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from vllm.lora.request import LoRARequest
from vllm.outputs import (
    STREAM_FINISHED,
    CompletionOutput,
    PoolingOutput,
    PoolingRequestOutput,
    RequestError,
    RequestOutput,
    SamplingMask,
    WeightVersionSpan,
)
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers import TokenizerLike
from vllm.tracing import (
    SpanAttributes,
    SpanKind,
    extract_trace_context,
    instrument_manual,
)
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.utils.gc_utils import gc_untrack
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.detokenizer import IncrementalDetokenizer
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import (
    IterationStats,
    LoRARequestStates,
    RequestSpecDecodeMetrics,
    RequestStateStats,
    SchedulerStats,
)
from vllm.v1.outputs import LogprobsLists, SamplingMaskLists

if TYPE_CHECKING:
    from vllm.v1.engine.admission_control import SharedAdmissionStats

# shared empty CPU tensor used as a placeholder pooling output
EMPTY_CPU_TENSOR = torch.empty(0, device="cpu")


class RequestOutputCollector:
    """Collects streamed RequestOutputs per individual request,
    for hand-off to the consuming asyncio generate task.

    When streaming deltas, RequestOutputs are merged if the
    producer gets ahead of the consumer.
    """

    def __init__(self, output_kind: RequestOutputKind, request_id: str):
        self.aggregate = output_kind == RequestOutputKind.DELTA
        self.request_id = request_id
        self.output: RequestOutput | PoolingRequestOutput | None = None
        # Raised once the pending output has been consumed.
        self.error: Exception | None = None
        self.ready = asyncio.Event()

        self._input_stream_task: asyncio.Task | None = None

    def put(self, output: RequestOutput | PoolingRequestOutput | Exception) -> None:
        """Non-blocking put operation."""
        if isinstance(output, Exception):
            self.error = output
            self.ready.set()
        elif self.error is not None and output.finished:
            # An n>1 sibling finished after the failure. Delivering this would
            # end the request without raising the error.
            return
        elif self.output is None:
            self.output = output
            self.ready.set()
        elif isinstance(self.output, RequestOutput) and isinstance(
            output, RequestOutput
        ):
            # This ensures that request outputs with different request indexes
            # (if n > 1) do not override each other.
            self.output.add(output, aggregate=self.aggregate)
        elif isinstance(self.output, PoolingRequestOutput) and isinstance(
            output, PoolingRequestOutput
        ):
            self.output = output

    async def get(self) -> RequestOutput | PoolingRequestOutput:
        """Get operation blocks on put event."""
        while (output := self.get_nowait()) is None:
            await self.ready.wait()
        return output

    def get_nowait(self) -> RequestOutput | PoolingRequestOutput | None:
        """Non-blocking get operation."""
        output = self.output
        if output is not None:
            self.output = None
            self.ready.clear()
        elif (error := self.error) is not None:
            self.error = None
            self.ready.clear()
            raise error
        return output

    def close(self):
        if self._input_stream_task is not None:
            self._input_stream_task.cancel()
        self._input_stream_task = None

    def __del__(self):
        if (task := self._input_stream_task) is not None:
            task.get_loop().call_soon_threadsafe(task.cancel)
            self._input_stream_task = None


def _is_chunk_boundary(output: RequestOutput | PoolingRequestOutput | None) -> bool:
    """Whether the output marks the end of a streaming-input chunk: a
    finish_reason on a request that has not finished."""
    return (
        isinstance(output, RequestOutput)
        and not output.finished
        and any(completion.finished() for completion in output.outputs)
    )


def _is_close_end(output: RequestOutput | PoolingRequestOutput | Exception) -> bool:
    """Whether the output is the terminal output that a persistent-state
    stream's close produces: completions, at least one, each a stop with no
    tokens, which a stop row, holding its stop token, is not."""
    return (
        isinstance(output, RequestOutput)
        and output.finished
        and bool(output.outputs)
        and all(
            completion.finish_reason == "stop" and not completion.token_ids
            for completion in output.outputs
        )
    )


class StreamingInputOutputCollector(RequestOutputCollector):
    """Collector for streaming-input requests. Doesn't merge across input
    chunk boundaries (a finish_reason on a non-finished output)."""

    def __init__(
        self,
        output_kind: RequestOutputKind,
        request_id: str,
        persistent_state_stream_mode: str = "turn",
    ):
        super().__init__(output_kind, request_id)
        self._backlog: deque[RequestOutput] = deque()
        # A persistent-state stream's input credits: one returns when the
        # consumer takes the output that ends a turn.
        self.credits: asyncio.Semaphore | None = None
        self.input_driven = persistent_state_stream_mode == "input_driven"
        self._close_error: Exception | None = None

    def fail_at_close(self, error: Exception) -> None:
        """Fail the stream with `error` in place of the terminal output that
        its close produces; an end that core processes first, such as a stop
        row, a failed row or an abort, reaches the consumer instead."""
        self._close_error = error

    def put(self, output: RequestOutput | PoolingRequestOutput | Exception) -> None:
        if self.error is not None and self.input_driven:
            # The stream has ended behind the outputs it holds.
            return
        if self._close_error is not None and _is_close_end(output):
            output = self._close_error
        if not isinstance(output, Exception) and (
            self._backlog or _is_chunk_boundary(self.output)
        ):
            assert isinstance(output, RequestOutput)
            if self._backlog and not _is_chunk_boundary(self._backlog[-1]):
                self._backlog[-1].add(output, aggregate=self.aggregate)
            else:
                self._backlog.append(output)
            return
        super().put(output)

    def get_nowait(self) -> RequestOutput | PoolingRequestOutput | None:
        output = super().get_nowait()
        if self._backlog:
            self.output = self._backlog.popleft()
            self.ready.set()
        self._return_credit(output)
        return output

    def _return_credit(
        self, output: RequestOutput | PoolingRequestOutput | None
    ) -> None:
        if self.credits is not None and _is_chunk_boundary(output):
            self.credits.release()


@dataclass(slots=True)
class OutputProcessorOutput:
    request_outputs: list[RequestOutput | PoolingRequestOutput]
    reqs_to_abort: list[str]


@dataclass(slots=True)
class StreamingUpdate:
    """Streaming input update data for output processor.

    Contains the incremental prompt data to be applied to a request state
    when the current sub-request completes.
    """

    prompt: str | None
    prompt_token_ids: list[int] | None
    arrival_time: float
    final: bool = False


class RequestState:
    def __init__(
        self,
        request_id: str,
        external_req_id: str,
        parent_req: ParentRequest | None,
        request_index: int,
        lora_request: LoRARequest | None,
        output_kind: RequestOutputKind,
        prompt: str | None,
        prompt_token_ids: list[int] | None,
        prompt_embeds: torch.Tensor | None,
        logprobs_processor: LogprobsProcessor | None,
        detokenizer: IncrementalDetokenizer | None,
        max_tokens_param: int | None,
        arrival_time: float,
        queue: RequestOutputCollector | None,
        collect_stats: bool,
        stream_interval: int,
        top_p: float | None = None,
        n: int | None = None,
        temperature: float | None = None,
        stream_input: bool = False,
        remote_prefill_cached_tokens: int | None = None,
        state_stream: bool = False,
    ):
        self.request_id = request_id
        self.external_req_id = external_req_id
        self.parent_req = parent_req
        self.request_index = request_index
        self.lora_request = lora_request
        self.lora_name = lora_request.lora_name if lora_request is not None else None
        self.output_kind = output_kind
        self.prompt = prompt
        # The same list as every other holder of this prompt, so hiding it from
        # the cyclic GC here covers them all.
        self.prompt_token_ids = gc_untrack(prompt_token_ids)
        self.prompt_embeds = prompt_embeds
        self.prompt_len = length_from_prompt_token_ids_or_embeds(
            self.prompt_token_ids, self.prompt_embeds
        )
        self.logprobs_processor = logprobs_processor
        self.detokenizer = detokenizer
        self.max_tokens_param = max_tokens_param
        self.top_p = top_p
        self.n = n
        self.temperature = temperature
        self.is_prefilling = True
        self.queue = queue
        self.num_cached_tokens = 0
        self.num_cache_creation_tokens = 0
        self.remote_prefill_cached_tokens = remote_prefill_cached_tokens
        # Accumulate verification steps until this sequence finishes.
        self.spec_decode_metrics: RequestSpecDecodeMetrics | None = None

        self.stats = (
            RequestStateStats(arrival_time=arrival_time) if collect_stats else None
        )

        # Routed experts accumulation (prompt + sample chunks)
        self.routed_experts_chunks: list[np.ndarray] = []
        self.aux_objects: list[tuple[str, int, int]] | None = None
        self.sampling_mask_chunks: list[SamplingMaskLists] = []
        # (weight version, first output-token index) for each span.
        self.weight_version_starts: list[tuple[str, int]] = []

        # Stream Interval
        self.stream_interval = stream_interval
        self.sent_tokens_offset = 0  # Offset of sent tokens

        # Streaming input queue
        self.streaming_input = stream_input
        # Output tokens before this offset belong to earlier input chunks.
        self.streaming_output_start = 0
        self._previous_prompt: tuple[str | None, list[int] | None, int] | None = None
        self._restart_detokenizer = False
        self.input_chunk_queue: deque[StreamingUpdate] | None = (
            deque() if stream_input else None
        )
        # A persistent-state stream: each input replaces its history, and only
        # the engine core's terminal output ends it.
        self.state_stream = state_stream

    def apply_streaming_update(self, update: StreamingUpdate) -> None:
        self.streaming_input = not update.final
        if self.state_stream:
            self._start_turn(update)
        else:
            self._extend_prompt(update)
        assert self.prompt_token_ids is not None
        self.prompt_len = len(self.prompt_token_ids)
        if self.stats is not None:
            self.stats.arrival_time = update.arrival_time
        self.is_prefilling = True

    def observe_prefill(self, output: EngineCoreOutput) -> None:
        if self._previous_prompt is not None:
            # The scheduler ends a dropped update with an empty LENGTH output.
            if output.finish_reason == FinishReason.LENGTH and not output.new_token_ids:
                self.prompt, self.prompt_token_ids, self.streaming_output_start = (
                    self._previous_prompt
                )
                self.prompt_len = len(self.prompt_token_ids or ())
            elif self._restart_detokenizer:
                assert self.detokenizer is not None
                self.detokenizer.restart_after_prompt(self.prompt_token_ids or [])
            self._previous_prompt = None

        stats = output.prefill_stats

        # The prefill worker's count overrides decode cache hits
        if self.remote_prefill_cached_tokens is not None:
            self.num_cached_tokens = self.remote_prefill_cached_tokens
        elif stats is not None:
            self.num_cached_tokens = stats.num_cached_tokens

        if stats is None:
            return

        self.num_cache_creation_tokens = stats.num_cache_creation_tokens
        if self.parent_req is not None:
            self.parent_req.observe_prefill(
                self.num_cached_tokens, self.num_cache_creation_tokens
            )

    def _extend_prompt(self, update: StreamingUpdate) -> None:
        """Append the previous chunk's output and the new input to the prompt."""
        # Keep the previous prompt until the scheduler accepts this turn.
        self._previous_prompt = (
            self.prompt,
            self.prompt_token_ids,
            self.streaming_output_start,
        )
        if update.prompt:
            self.prompt = (
                (self.prompt + update.prompt) if self.prompt else update.prompt
            )
        assert self.detokenizer is not None
        output_token_ids = self.detokenizer.output_token_ids
        # Match the scheduler: keep all output tokens but the last sampled one.
        # Build a new list since prior outputs hold a reference to the current one.
        self.prompt_token_ids = gc_untrack(
            [
                *(self.prompt_token_ids or ()),
                *output_token_ids[self.streaming_output_start : -1],
                *(update.prompt_token_ids or ()),
            ]
        )
        # Re-sending the dropped token (as Voxtral realtime does) leaves the
        # context as the detokenizer already has it.
        self._restart_detokenizer = update.prompt_token_ids != output_token_ids[-1:]
        self.streaming_output_start = len(output_token_ids)

    def _start_turn(self, update: StreamingUpdate) -> None:
        """The new input replaces the prompt; per-turn output state restarts."""
        self.prompt = update.prompt
        self.prompt_token_ids = gc_untrack(update.prompt_token_ids or [])
        if self.detokenizer is not None:
            self.detokenizer.start_turn(update.prompt_token_ids)
        if self.logprobs_processor is not None:
            self.logprobs_processor.start_turn()
        self.routed_experts_chunks.clear()
        self.sampling_mask_chunks.clear()
        self.weight_version_starts.clear()
        self.sent_tokens_offset = 0

    @classmethod
    def from_new_request(
        cls,
        tokenizer: TokenizerLike | None,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None,
        request_index: int,
        queue: RequestOutputCollector | None,
        collect_stats: bool,
        stream_interval: int,
        persistent_state: bool = False,
    ) -> "RequestState":
        remote_prefill_cached_tokens = None
        if sampling_params := request.sampling_params:
            # In a remote prefill scenario, report cached tokens
            # as cache hit rate on the remote P worker.
            if sampling_params.extra_args:
                kv_transfer_params = sampling_params.extra_args.get(
                    "kv_transfer_params"
                )
                if kv_transfer_params and kv_transfer_params.get("do_remote_prefill"):
                    cached = kv_transfer_params.get("remote_prefill_cached_tokens")
                    if isinstance(cached, int):
                        remote_prefill_cached_tokens = cached
            if not sampling_params.detokenize:
                tokenizer = None
            output_kind = sampling_params.output_kind
            if sampling_params.stream_interval is not None:
                # clamp to the engine-level stream interval.
                stream_interval = max(sampling_params.stream_interval, stream_interval)
            logprobs_processor = LogprobsProcessor.from_new_request(
                tokenizer=tokenizer,
                request=request,
            )
            detokenizer = IncrementalDetokenizer.from_new_request(
                tokenizer=tokenizer,
                request=request,
            )
            max_tokens_param = sampling_params.max_tokens
            top_p = sampling_params.top_p
            n = sampling_params.n
            temperature = sampling_params.temperature
        else:
            logprobs_processor = None
            detokenizer = None
            max_tokens_param = None
            top_p = None
            n = None
            temperature = None
            assert request.pooling_params is not None
            output_kind = request.pooling_params.output_kind

        assert request.external_req_id is not None
        state_stream = persistent_state and request.resumable
        state = cls(
            request_id=request.request_id,
            external_req_id=request.external_req_id,
            parent_req=parent_req,
            request_index=request_index,
            lora_request=request.lora_request,
            output_kind=output_kind,
            prompt=prompt,
            prompt_token_ids=request.prompt_token_ids,
            prompt_embeds=request.prompt_embeds,
            logprobs_processor=logprobs_processor,
            detokenizer=detokenizer,
            max_tokens_param=max_tokens_param,
            top_p=top_p,
            n=n,
            temperature=temperature,
            arrival_time=request.arrival_time,
            queue=queue,
            collect_stats=collect_stats,
            stream_interval=stream_interval,
            # An admitted state stream has no prompt yet; it waits for its
            # first input as a parked stream does.
            stream_input=request.resumable
            and not (state_stream and not request.prompt_token_ids),
            remote_prefill_cached_tokens=remote_prefill_cached_tokens,
            state_stream=state_stream,
        )
        if state.stats is not None and sampling_params is not None:
            state.stats.is_watermarked = bool(sampling_params.watermarking)
            state.stats.is_watermark_skipped = sampling_params._watermarking_skipped
        return state

    def make_request_output(
        self,
        new_token_ids: list[int],
        pooling_output: torch.Tensor | None,
        finish_reason: FinishReason | None,
        stop_reason: int | str | None,
        kv_transfer_params: dict[str, Any] | None = None,
        ec_transfer_params: dict[str, Any] | None = None,
        error: RequestError | None = None,
        flush: bool = False,
    ) -> RequestOutput | PoolingRequestOutput | None:
        finished = finish_reason is not None
        final_only = self.output_kind == RequestOutputKind.FINAL_ONLY

        if not finished and final_only:
            # Only the final output is required in FINAL_ONLY mode.
            return None

        if pooling_output is not None:
            return self._new_request_output(
                self.external_req_id,
                [self._new_pooling_output(pooling_output)],
                finished,
                error=error,
                num_cached_tokens=self.num_cached_tokens,
                num_cache_creation_tokens=self.num_cache_creation_tokens,
            )

        if self.stream_interval > 1:
            assert self.detokenizer is not None

            # Send output request only when
            # 1. It has finished, or
            # 2. It is the first token, or
            # 3. It has reached the stream interval number of tokens, or
            # 4. Held-back tokens are being flushed
            if not (
                finished
                or flush
                or self.sent_tokens_offset == 0
                or self.detokenizer.num_output_tokens() - self.sent_tokens_offset
                >= self.stream_interval
            ):
                return None

            if self.output_kind == RequestOutputKind.DELTA:
                # Send tokens from the offset in DELTA mode, otherwise all
                # tokens are sent.
                new_token_ids = self.detokenizer.output_token_ids[
                    self.sent_tokens_offset :
                ]
                self.sent_tokens_offset = self.detokenizer.num_output_tokens()

        external_req_id = self.external_req_id
        num_cached_tokens = self.num_cached_tokens
        num_cache_creation_tokens = self.num_cache_creation_tokens

        output = self._new_completion_output(new_token_ids, finish_reason, stop_reason)

        if self.parent_req is None:
            outputs = [output]
        else:
            outputs, finished = self.parent_req.get_outputs(self.request_id, output)
            if not outputs:
                return None
            external_req_id = self.parent_req.external_req_id
            if self.parent_req.num_cached_tokens is not None:
                num_cached_tokens = self.parent_req.num_cached_tokens
                num_cache_creation_tokens = self.parent_req.num_cache_creation_tokens

        return self._new_request_output(
            external_req_id,
            outputs,
            finished,
            kv_transfer_params,
            ec_transfer_params,
            num_cached_tokens=num_cached_tokens,
            num_cache_creation_tokens=num_cache_creation_tokens,
        )

    def flush_held_tokens(self) -> RequestOutput | PoolingRequestOutput | None:
        """Output for the tokens held back by the stream interval, if any."""
        if (
            self.stream_interval > 1
            and self.output_kind == RequestOutputKind.DELTA
            and self.detokenizer is not None
            and self.detokenizer.num_output_tokens() > self.sent_tokens_offset
        ):
            return self.make_request_output([], None, None, None, flush=True)
        return None

    def _new_request_output(
        self,
        external_req_id: str,
        outputs: list[CompletionOutput] | list[PoolingOutput],
        finished: bool,
        kv_transfer_params: dict[str, Any] | None = None,
        ec_transfer_params: dict[str, Any] | None = None,
        error: RequestError | None = None,
        *,
        num_cached_tokens: int,
        num_cache_creation_tokens: int,
    ) -> RequestOutput | PoolingRequestOutput:
        # If prompt embeds were used, put placeholder prompt token ids
        prompt_token_ids = self.prompt_token_ids
        if prompt_token_ids is None and self.prompt_embeds is not None:
            prompt_token_ids = [0] * len(self.prompt_embeds)
        assert prompt_token_ids is not None

        first_output = outputs[0]
        if isinstance(first_output, PoolingOutput):
            assert len(outputs) == 1
            return PoolingRequestOutput(
                request_id=external_req_id,
                outputs=first_output,
                num_cached_tokens=num_cached_tokens,
                prompt_token_ids=prompt_token_ids,
                finished=finished,
                error=error,
            )
        assert self.logprobs_processor is not None
        if self.output_kind == RequestOutputKind.DELTA:
            # Side effect: logprobs processor forgets prompt logprobs
            prompt_logprobs = self.logprobs_processor.pop_prompt_logprobs()
            prompt_token_id_logprobs = (
                self.logprobs_processor.pop_prompt_token_id_logprobs()
            )
        else:
            prompt_logprobs = self.logprobs_processor.prompt_logprobs
            prompt_token_id_logprobs = self.logprobs_processor.prompt_token_id_logprobs

        return RequestOutput(
            request_id=external_req_id,  # request_id is what was provided externally
            lora_request=self.lora_request,
            prompt=self.prompt,
            prompt_token_ids=prompt_token_ids,
            prompt_logprobs=prompt_logprobs,
            prompt_token_id_logprobs=prompt_token_id_logprobs,
            outputs=cast(list[CompletionOutput], outputs),
            finished=finished,
            kv_transfer_params=kv_transfer_params,
            ec_transfer_params=ec_transfer_params,
            num_cached_tokens=num_cached_tokens,
            num_cache_creation_tokens=num_cache_creation_tokens,
            metrics=copy.copy(self.stats),
        )

    def _new_completion_output(
        self,
        token_ids: list[int],
        finish_reason: FinishReason | None,
        stop_reason: int | str | None,
    ) -> CompletionOutput:
        assert self.detokenizer is not None
        assert self.logprobs_processor is not None
        finished = finish_reason is not None
        delta = self.output_kind == RequestOutputKind.DELTA

        # Prepare text and token_ids, based on delta mode
        text = self.detokenizer.get_next_output_text(finished, delta)
        if not delta:
            token_ids = self.detokenizer.output_token_ids

        # Prepare logprobs, based on delta mode
        logprobs = self.logprobs_processor.logprobs
        if delta and logprobs:
            num_new_tokens = len(token_ids)
            # Avoid [-0:], which returns the full accumulated history when a
            # delta contains no new token IDs. [:0] preserves the concrete
            # list or FlatLogprobs representation while returning no entries.
            logprobs = logprobs[-num_new_tokens:] if num_new_tokens else logprobs[:0]

        sampling_mask = None
        if (delta or finished) and self.sampling_mask_chunks:
            sampling_mask = SamplingMask(
                [
                    position
                    for chunk in self.sampling_mask_chunks
                    for position in chunk.to_nested_list()
                ]
            )
            if delta:
                self.sampling_mask_chunks.clear()

        # Concatenate routed experts on finish
        routed_experts = None
        if finished and self.routed_experts_chunks:
            routed_experts = np.concatenate(self.routed_experts_chunks, axis=0)

        return CompletionOutput(
            index=self.request_index,
            text=text,
            token_ids=token_ids,
            routed_experts=routed_experts,
            aux_objects=self.aux_objects,
            sampling_mask=sampling_mask,
            logprobs=logprobs,
            cumulative_logprob=self.logprobs_processor.cumulative_logprob,
            finish_reason=str(finish_reason) if finished else None,
            stop_reason=stop_reason if finished else None,
            spec_decode_metrics=self.spec_decode_metrics if finished else None,
            weight_versions=self._weight_version_spans() if finished else None,
        )

    def track_weight_version(self, weight_version: str) -> None:
        """Start a span when the weight version changes."""
        assert self.detokenizer is not None
        starts = self.weight_version_starts
        if not starts or starts[-1][0] != weight_version:
            starts.append((weight_version, self.detokenizer.num_output_tokens()))

    def _weight_version_spans(self) -> list[WeightVersionSpan] | None:
        assert self.detokenizer is not None
        num_tokens = self.detokenizer.num_output_tokens()
        starts = self.weight_version_starts
        if not starts and num_tokens:
            return None  # No label was reported for these tokens.
        ends = [start for _, start in starts[1:]] + [num_tokens]
        return [WeightVersionSpan(v, s, e) for (v, s), e in zip(starts, ends)]

    def _new_pooling_output(self, pooling_output: torch.Tensor) -> PoolingOutput:
        return PoolingOutput(data=pooling_output)


class OutputProcessor:
    """Process EngineCoreOutputs into RequestOutputs."""

    def __init__(
        self,
        tokenizer: TokenizerLike | None,
        *,
        collect_stats: bool,
        stream_interval: int = 1,
        tracing_enabled: bool = False,
        admission_stats: "SharedAdmissionStats | None" = None,
        persistent_state: bool = False,
        persistent_state_stream_mode: str = "turn",
    ):
        self.collect_stats = collect_stats
        self.tokenizer = tokenizer
        self.stream_interval = stream_interval
        self.request_states: dict[str, RequestState] = {}
        self.parent_requests: dict[str, ParentRequest] = {}
        self.external_req_ids: defaultdict[str, list[str]] = defaultdict(list)
        self.lora_states = LoRARequestStates(collect_stats)
        self.tracing_enabled = tracing_enabled
        self.admission_stats = admission_stats
        self.persistent_state = persistent_state
        self.input_driven = persistent_state_stream_mode == "input_driven"

    def get_num_unfinished_requests(self):
        return len(self.request_states)

    def has_request(self, request_id: str) -> bool:
        return request_id in self.request_states

    def get_num_queued_tokens(self) -> int:
        """Total prompt tokens of requests currently in the prefill phase.

        Uses `prompt_len` rather than remaining prefill work because the
        scheduler's `num_computed_tokens` is not propagated to the API
        server until prefill completes.  See `SchedulerConfig` docs.
        """
        return sum(
            req.prompt_len for req in self.request_states.values() if req.is_prefilling
        )

    def has_unfinished_requests(self) -> bool:
        return len(self.request_states) > 0

    def propagate_error(self, e: Exception):
        """Propagate error to all generate() tasks."""
        for _, state in self.request_states.items():
            assert state.queue is not None
            state.queue.put(e)

    def abort_requests(self, request_ids: Iterable[str], internal: bool) -> list[str]:
        """Abort a list of requests.

        The request_ids may be either external request IDs (those passed to
        InputProcessor.process_inputs()) or internal request IDs (those randomly
        generated when creating the EngineCoreRequest).

        If an external request ID is provided, and that external request ID
        was used for multiple requests, all requests associated with that external
        request ID are aborted.

        In the case of parallel sampling, a request ID may be used to identify
        a parent request, in which case the associated child requests are aborted
        also.
        """
        internal_req_ids = []
        for request_id in request_ids:
            if internal:
                # Internal ID - this may be a parent request
                internal_req_ids.append(request_id)

                # Remove internal ID from the external->internal mapping
                if req_state := self.request_states.get(request_id):
                    external_req_id = req_state.external_req_id
                    internal_ids = self.external_req_ids[external_req_id]
                    internal_ids.remove(request_id)
                    if not internal_ids:
                        del self.external_req_ids[external_req_id]
            elif internal_ids := self.external_req_ids.pop(request_id, []):
                # External ID - abort all requests in the external->internal mapping
                internal_req_ids.extend(internal_ids)

        request_ids_to_abort = []
        for request_id in internal_req_ids:
            req_state = self.request_states.pop(request_id, None)
            if req_state is not None:
                self.lora_states.request_finished(request_id, req_state.lora_name)
                request_ids_to_abort.append(request_id)
                # Produce final abort output.
                if req_state.queue is not None and (
                    request_output := req_state.make_request_output(
                        new_token_ids=[],
                        # Set pooling_output is not None to
                        # correctly enter the abort pooling branch
                        pooling_output=EMPTY_CPU_TENSOR
                        if req_state.detokenizer is None
                        else None,
                        finish_reason=FinishReason.ABORT,
                        stop_reason=None,
                        kv_transfer_params=None,
                        ec_transfer_params=None,
                    )
                ):
                    req_state.queue.put(request_output)
            elif parent := self.parent_requests.get(request_id):
                # Abort children prior to removing the parent.
                if parent.child_requests:
                    child_reqs = list(parent.child_requests)
                    child_reqs = self.abort_requests(child_reqs, internal=True)
                    request_ids_to_abort.extend(child_reqs)
                self.parent_requests.pop(request_id, None)
        self._update_admission_stats()
        return request_ids_to_abort

    def add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None = None,
        request_index: int = 0,
        queue: RequestOutputCollector | None = None,
    ) -> None:
        request_id = request.request_id
        req_state = self.request_states.get(request_id)
        if req_state is not None:
            self._update_streaming_request_state(req_state, request, prompt)
            return

        req_state = RequestState.from_new_request(
            tokenizer=self.tokenizer,
            request=request,
            prompt=prompt,
            parent_req=parent_req,
            request_index=request_index,
            queue=queue,
            collect_stats=self.collect_stats,
            stream_interval=self.stream_interval,
            persistent_state=self.persistent_state,
        )
        self.request_states[request_id] = req_state
        if parent_req:
            self.parent_requests[parent_req.request_id] = parent_req

        # Track the external_req_id -> [internal_req_id, ...] mapping
        self.external_req_ids[req_state.external_req_id].append(request_id)
        self._update_admission_stats()

    def _update_streaming_request_state(
        self, req_state: RequestState, request: EngineCoreRequest, prompt: str | None
    ) -> None:
        """Queue a streaming update instead of immediately applying it."""
        if not request.resumable and req_state.state_stream:
            # The engine core's terminal output ends the stream, after any input it
            # still runs.
            return
        if not request.resumable:
            # Final request - just mark completion, don't add its dummy tokens.
            if req_state.input_chunk_queue is None:
                # Engine already finished - emit final output and clean up.
                self._finish_request(req_state)
                if req_state.queue is not None:
                    # Emit a final output with finished=True
                    # to unblock the generate() loop.
                    req_state.queue.put(STREAM_FINISHED)
            elif req_state.input_chunk_queue:
                req_state.input_chunk_queue[-1].final = True
            else:
                req_state.streaming_input = False
            return

        update = StreamingUpdate(
            prompt=prompt,
            prompt_token_ids=request.prompt_token_ids,
            arrival_time=request.arrival_time,
        )

        # Apply request updates now if the last input already completed.
        if req_state.input_chunk_queue is None:
            req_state.apply_streaming_update(update)
            req_state.input_chunk_queue = deque()
        else:
            # Queue the streaming update otherwise.
            req_state.input_chunk_queue.append(update)

    def process_outputs(
        self,
        engine_core_outputs: list[EngineCoreOutput],
        engine_core_timestamp: float | None = None,
        iteration_stats: IterationStats | None = None,
        weight_version: str | None = None,
        packed_logprobs: LogprobsLists | None = None,
        first_output_idx: int = 0,
    ) -> OutputProcessorOutput:
        """Process the EngineCoreOutputs:
        1) Compute stats for logging
        2) Detokenize
        3) Create and handle RequestOutput objects:
            * If there is a queue (for usage with AsyncLLM),
              put the RequestOutput objects into the queue for
              handling by the per-request generate() tasks.

            * If there is no queue (for usage with LLMEngine),
              return a list of RequestOutput objects.

        NOTE FOR DEVELOPERS

        vLLM V1 minimizes the number of python loops over the full
        batch to ensure system overheads are minimized. This is the
        only function that should loop over EngineCoreOutputs.

        If you need to touch every element of the batch, do it from
        within the loop below.
        """
        request_outputs: list[RequestOutput | PoolingRequestOutput] = []
        reqs_to_abort: list[str] = []
        for output_idx, engine_core_output in enumerate(
            engine_core_outputs, first_output_idx
        ):
            req_id = engine_core_output.request_id
            req_state = self.request_states.get(req_id)
            if req_state is None:
                # Ignore output for already-aborted request.
                continue

            error = engine_core_output.error
            if error is not None and req_state.queue is not None:
                # Rejected on arrival or, at the shutdown deadline, cut off.
                if held_output := req_state.flush_held_tokens():
                    req_state.queue.put(held_output)
                req_state.queue.put(error.to_exception())
                self._finish_request(req_state)
                if req_state.streaming_input:
                    # Input chunks sent since may re-create the session.
                    reqs_to_abort.append(req_id)
                if not req_state.is_prefilling:
                    self._record_finished(
                        req_state,
                        engine_core_output,
                        FinishReason.ERROR,
                        iteration_stats,
                    )
                continue

            if engine_core_output.remaining_prefill_tokens is not None:
                # Prefill progress only; carries no output.
                continue

            # 1) Compute stats for this iteration.
            self._update_stats_from_output(
                req_state, engine_core_output, engine_core_timestamp, iteration_stats
            )

            new_token_ids = engine_core_output.new_token_ids
            pooling_output = engine_core_output.pooling_output
            finish_reason = engine_core_output.finish_reason
            stop_reason = engine_core_output.stop_reason
            kv_transfer_params = engine_core_output.kv_transfer_params
            ec_transfer_params = engine_core_output.ec_transfer_params
            if engine_core_output.routed_experts is not None:
                req_state.routed_experts_chunks.append(
                    engine_core_output.routed_experts
                )
            if engine_core_output.aux_objects is not None:
                req_state.aux_objects = engine_core_output.aux_objects

            if req_state.is_prefilling:
                req_state.observe_prefill(engine_core_output)
                req_state.is_prefilling = False

            stats = engine_core_output.spec_decode_stats
            if stats is not None:
                if req_state.spec_decode_metrics is None:
                    req_state.spec_decode_metrics = RequestSpecDecodeMetrics.new(
                        stats.num_spec_tokens
                    )
                for drafted, accepted, verified in stats.steps:
                    req_state.spec_decode_metrics.observe(
                        drafted, accepted, verified, detailed=stats.detailed
                    )

            request_error = None
            if (
                req_state.detokenizer is None
                and engine_core_output.mm_cache_miss_hashes
                and finish_reason == FinishReason.ERROR
            ):
                request_error = RequestError(
                    code="multimodal_cache_miss",
                    message="Multi-modal processor cache miss.",
                    retryable=True,
                )
                pooling_output = EMPTY_CPU_TENSOR

            if pooling_output is None:
                assert req_state.detokenizer is not None
                assert req_state.logprobs_processor is not None
                if new_token_ids and weight_version is not None:
                    req_state.track_weight_version(weight_version)
                # 2) Detokenize the token ids into text and perform stop checks.
                num_prev_tokens = req_state.detokenizer.num_output_tokens()
                # A completion report decodes every token.
                stop_string = req_state.detokenizer.update(
                    new_token_ids, finish_reason == FinishReason.STOP
                )
                if stop_string:
                    finish_reason = FinishReason.STOP
                    stop_reason = stop_string
                    self._trim_surplus_tokens(
                        req_state, engine_core_output, num_prev_tokens
                    )

                if engine_core_output.new_sampling_mask is not None:
                    req_state.sampling_mask_chunks.append(
                        engine_core_output.new_sampling_mask
                    )

                # 3) Compute sample and prompt logprobs for request,
                # if required.
                req_state.logprobs_processor.update_from_output(
                    engine_core_output, packed_logprobs, output_idx
                )

            streaming_chunk_boundary = req_state.streaming_input and (
                finish_reason not in (FinishReason.ABORT, FinishReason.ERROR)
            )
            if req_state.state_stream:
                # Only the engine core knows whether a finish ended the stream.
                streaming_chunk_boundary = not engine_core_output.terminal

            # 4) Create and handle RequestOutput objects.
            if request_output := req_state.make_request_output(
                new_token_ids,
                pooling_output,
                finish_reason,
                stop_reason,
                kv_transfer_params,
                ec_transfer_params,
                error=request_error,
            ):
                if streaming_chunk_boundary:
                    request_output.finished = False

                if req_state.queue is not None:
                    # AsyncLLM: put into queue for handling by generate().
                    req_state.queue.put(request_output)
                else:
                    # LLMEngine: return list of RequestOutputs.
                    request_outputs.append(request_output)

            # Free completed requests.
            if finish_reason is not None:
                if streaming_chunk_boundary:
                    if req_state.input_chunk_queue:
                        update = req_state.input_chunk_queue.popleft()
                        req_state.apply_streaming_update(update)
                    else:
                        req_state.input_chunk_queue = None
                else:
                    self._finish_request(req_state)
                    if (
                        req_state.streaming_input and not engine_core_output.terminal
                    ) or not engine_core_output.finished:
                        # EngineCore may still have the request: a stop string
                        # was detected here, or an in-flight streaming-input
                        # chunk may re-create the session.
                        reqs_to_abort.append(req_id)

                    self._record_finished(
                        req_state, engine_core_output, finish_reason, iteration_stats
                    )

        return OutputProcessorOutput(
            request_outputs=request_outputs,
            reqs_to_abort=reqs_to_abort,
        )

    @staticmethod
    def _trim_surplus_tokens(
        req_state: RequestState, output: EngineCoreOutput, num_prev_tokens: int
    ) -> None:
        """Drop new tokens generated past a stop string matched by the
        detokenizer, e.g. when multiple tokens are accepted in one step."""
        assert req_state.detokenizer is not None
        num_kept = req_state.detokenizer.num_output_tokens() - num_prev_tokens
        num_dropped = len(output.new_token_ids) - num_kept
        if num_dropped <= 0:
            return
        del output.new_token_ids[num_kept:]
        if output.new_sampling_mask is not None:
            output.new_sampling_mask = output.new_sampling_mask.slice_request(
                0, num_kept
            )
        if output.routed_experts is not None:
            req_state.routed_experts_chunks[-1] = output.routed_experts[:-num_dropped]

    def _finish_request(self, req_state: RequestState) -> None:
        req_id = req_state.request_id
        self.request_states.pop(req_id)

        internal_ids = self.external_req_ids[req_state.external_req_id]
        internal_ids.remove(req_id)
        if not internal_ids:
            del self.external_req_ids[req_state.external_req_id]

        # Remove parent request if applicable.
        parent_req = req_state.parent_req
        if parent_req:
            parent_req.child_requests.discard(req_id)
            if not parent_req.child_requests:
                self.parent_requests.pop(parent_req.request_id, None)
        self._update_admission_stats()

    def _record_finished(
        self,
        req_state: RequestState,
        engine_core_output: EngineCoreOutput,
        finish_reason: FinishReason,
        iteration_stats: IterationStats | None,
    ) -> None:
        """Record the per-request stats and trace of a finished request."""
        self._update_stats_from_finished(req_state, finish_reason, iteration_stats)
        if self.tracing_enabled:
            self.do_tracing(engine_core_output, req_state, iteration_stats)

    def _update_admission_stats(self) -> None:
        if self.admission_stats is not None:
            self.admission_stats.set_num_requests(self.get_num_unfinished_requests())

    def update_scheduler_stats(self, scheduler_stats: SchedulerStats | None):
        self.lora_states.update_scheduler_stats(scheduler_stats)

    def do_tracing(
        self,
        engine_core_output: EngineCoreOutput,
        req_state: RequestState,
        iteration_stats: IterationStats | None,
    ) -> None:
        assert req_state.stats is not None
        assert iteration_stats is not None

        metrics = req_state.stats
        arrival_time_ns = int(metrics.arrival_time * 1e9)
        trace_context = extract_trace_context(engine_core_output.trace_headers)
        prompt_length = length_from_prompt_token_ids_or_embeds(
            req_state.prompt_token_ids, req_state.prompt_embeds
        )

        # Calculate timing metrics
        e2e_time = iteration_stats.iteration_timestamp - metrics.arrival_time
        queued_time = metrics.scheduled_ts - metrics.queued_ts
        prefill_time = metrics.first_token_ts - metrics.scheduled_ts
        decode_time = metrics.last_token_ts - metrics.first_token_ts
        inference_time = metrics.last_token_ts - metrics.scheduled_ts

        # Build attributes dict
        attributes: dict[str, Any] = {
            SpanAttributes.GEN_AI_LATENCY_TIME_TO_FIRST_TOKEN: (
                metrics.first_token_latency
            ),
            SpanAttributes.GEN_AI_LATENCY_E2E: e2e_time,
            SpanAttributes.GEN_AI_LATENCY_TIME_IN_QUEUE: queued_time,
            SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS: prompt_length,
            SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: (
                metrics.num_generation_tokens
            ),
            SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL: prefill_time,
            SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_DECODE: decode_time,
            SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_INFERENCE: inference_time,
            SpanAttributes.GEN_AI_REQUEST_ID: req_state.external_req_id,
        }

        # Add optional request parameters
        if req_state.top_p:
            attributes[SpanAttributes.GEN_AI_REQUEST_TOP_P] = req_state.top_p
        if req_state.max_tokens_param:
            attributes[SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS] = (
                req_state.max_tokens_param
            )
        if req_state.temperature:
            attributes[SpanAttributes.GEN_AI_REQUEST_TEMPERATURE] = (
                req_state.temperature
            )
        if req_state.n:
            attributes[SpanAttributes.GEN_AI_REQUEST_N] = req_state.n

        instrument_manual(
            span_name="llm_request",
            start_time=arrival_time_ns,
            attributes=attributes,
            context=trace_context,
            kind=SpanKind.SERVER,
        )

    def _update_stats_from_output(
        self,
        req_state: RequestState,
        engine_core_output: EngineCoreOutput,
        engine_core_timestamp: float | None,
        iteration_stats: IterationStats | None,
    ):
        if iteration_stats is None:
            return

        assert engine_core_timestamp is not None
        assert req_state.stats is not None
        iteration_stats.update_from_output(
            engine_core_output,
            engine_core_timestamp,
            req_state.is_prefilling,
            req_state.stats,
            self.lora_states,
            req_state.lora_name,
            input_driven=self.input_driven,
        )

    def _update_stats_from_finished(
        self,
        req_state: RequestState,
        finish_reason: FinishReason | None,
        iteration_stats: IterationStats | None,
    ):
        if iteration_stats is None:
            return

        assert finish_reason is not None
        assert req_state.stats is not None
        iteration_stats.update_from_finished_request(
            finish_reason=finish_reason,
            request_id=req_state.external_req_id,
            num_prompt_tokens=req_state.prompt_len,
            max_tokens_param=req_state.max_tokens_param,
            req_stats=req_state.stats,
            num_cached_tokens=req_state.num_cached_tokens,
        )
        self.lora_states.request_finished(req_state.request_id, req_state.lora_name)

        ParentRequest.observe_finished_request(
            req_state.parent_req, iteration_stats, req_state.stats.num_generation_tokens
        )
