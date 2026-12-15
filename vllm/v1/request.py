# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.utils.gc_utils import gc_untrack
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.metrics.spec_decode import SpecDecodeOutputStats
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.structured_output.request import StructuredOutputRequest
from vllm.v1.token_buffer import TokenBuffer
from vllm.v1.utils import ConstantList

if TYPE_CHECKING:
    from vllm.lora.request import LoRARequest
    from vllm.outputs import RequestError
    from vllm.v1.core.kv_cache_utils import BlockHash


@dataclass(slots=True)
class StreamingUpdate:
    """Lightweight data for streaming session continuation.

    Contains only the fields needed to update an existing streaming session
    with new input data.
    """

    mm_features: list[MultiModalFeatureSpec] | None
    prompt_token_ids: list[int] | None
    max_tokens: int
    arrival_time: float
    sampling_params: SamplingParams | None

    @classmethod
    def from_request(cls, request: "Request") -> "StreamingUpdate | None":
        if not request.resumable:
            return None
        return cls(
            mm_features=request.mm_features,
            prompt_token_ids=request.prompt_token_ids,
            max_tokens=request.max_tokens,
            arrival_time=request.arrival_time,
            sampling_params=request.sampling_params,
        )


@dataclass(slots=True)
class StreamEnd:
    """The end entry of an input-driven stream: its close, or the input that
    ends it, with the status and error the stream finishes with and, for a
    multimodal cache miss, the missed hashes its terminal output carries."""

    status: "RequestStatus"
    error: "RequestError | None" = None
    mm_cache_miss_hashes: list[str] | None = None


class Request:
    def __init__(
        self,
        request_id: str,
        prompt_token_ids: list[int] | np.ndarray | None,
        sampling_params: SamplingParams | None,
        pooling_params: PoolingParams | None,
        client_index: int = 0,
        arrival_time: float | None = None,
        prompt_embeds: torch.Tensor | None = None,
        prompt_is_token_ids: list[bool] | None = None,
        mm_features: list[MultiModalFeatureSpec] | None = None,
        lora_request: "LoRARequest | None" = None,
        cache_salt: str | None = None,
        priority: int = 0,
        trace_headers: Mapping[str, str] | None = None,
        block_hasher: Callable[["Request"], list["BlockHash"]] | None = None,
        resumable: bool = False,
        session_id: str | None = None,
        reasoning_ended: bool | None = None,
        reasoning_parser_kwargs: dict[str, Any] | None = None,
        abort_immediately: bool = False,
        kv_hints: KvHintsEnvelope | None = None,
        block_hashes: list["BlockHash"] | None = None,
        continuation: bool = False,
    ) -> None:
        self.request_id = request_id
        self.client_index = client_index
        self.priority = priority
        self.sampling_params = sampling_params
        self.pooling_params = pooling_params
        self.lora_request = lora_request
        self.structured_output_request = StructuredOutputRequest.from_sampling_params(
            sampling_params
        )
        if self.structured_output_request is not None:
            self.structured_output_request.reasoning_ended = reasoning_ended
            self.structured_output_request.reasoning_parser_kwargs = (
                reasoning_parser_kwargs
            )
        self.arrival_time = arrival_time if arrival_time is not None else time.time()

        self.status = RequestStatus.WAITING
        self.events: list[EngineCoreEvent] = []
        self.stop_reason: int | str | None = None

        # P/D: Connector-specific KV transfer parameters.
        self.kv_transfer_params: dict[str, Any] | None = None
        # Aux outputs: the object listing the final output carries.
        self.aux_objects: list[tuple[str, int, int]] | None = None
        # E/P/D: Connector-specific encoder-cache transfer parameters.
        self.ec_transfer_params: dict[str, Any] | None = None
        # P/D: M-RoPE position delta the KV producer's worker computed for the
        # prompt, reported to the decode instance in kv_transfer_params.
        self.mrope_position_delta: int | None = None

        if pooling_params is not None:
            # Pooling models.
            self.max_tokens = 1
        elif sampling_params is not None:
            # Generative models.
            assert sampling_params.max_tokens is not None
            self.max_tokens = sampling_params.max_tokens
            if self.structured_output_request is not None:
                self.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR

            if sampling_params.extra_args is not None:
                # Parallel samples can share SamplingParams. Each request owns
                # one dict so all its connectors observe the same updates.
                params = sampling_params.extra_args.get("kv_transfer_params")
                if params is not None:
                    self.kv_transfer_params = params.copy()
                self.ec_transfer_params = sampling_params.extra_args.get(
                    "ec_transfer_params"
                )
                self.kv_cache_report_mode = sampling_params.extra_args.get(
                    "kv_cache_report_mode", "incremental"
                )
            else:
                self.kv_cache_report_mode = "incremental"
        else:
            raise ValueError("sampling_params and pooling_params can't both be unset")

        # An int32 ndarray from the frontends is copied, not read per token.
        self.prompt_token_ids: list[int] | None = (
            TokenBuffer(prompt_token_ids) if prompt_token_ids is not None else None
        )
        self.prompt_embeds = prompt_embeds
        # Per-position mask used in mixed-mode (chat completion with
        # prompt_embeds). `None` except when both `prompt_token_ids` and
        # `prompt_embeds` are set and their positions are interleaved.
        self.prompt_is_token_ids = prompt_is_token_ids
        # Cache per-block prompt-embed hashes to avoid rehashing the same
        # tensor slices when generating extra keys.
        self._prompt_embeds_per_block_hashes: dict[tuple[int, int], bytes] = {}
        self.num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
            self.prompt_token_ids, prompt_embeds
        )
        self._output_token_ids: list[int] = []
        if self.prompt_token_ids is None:
            self._all_token_ids: list[int] = TokenBuffer([0] * self.num_prompt_tokens)
        elif self.prompt_is_token_ids is None:
            self._all_token_ids = TokenBuffer(self.prompt_token_ids)
        else:
            # Mixed-mode prompt: positions covered by prompt_embeds hold a sentinel
            # special token id that may lie outside the embedding. Zero them, matching
            # the no-token-ids case above, so embedding gathers over these placeholder
            # ids stay in bounds; the actual inputs come from prompt_embeds.
            self._all_token_ids = TokenBuffer(
                t if is_tok else 0
                for t, is_tok in zip(self.prompt_token_ids, self.prompt_is_token_ids)
            )

        # Used in async scheduling.
        self.num_output_placeholders = 0
        # In-flight steps that added to num_output_placeholders.
        self.num_output_placeholder_steps = 0
        # Tokens of output in flight when the request was preempted: delivered
        # on return, but must not mutate the reset counters.
        self.num_stale_output_tokens = 0
        # Drop the stale output instead, for same-step preempt + resume
        # (reset_prefix_cache).
        self.drop_stale_output = False

        # Tokens of steps whose output is not yet processed (async scheduling
        # and PP run ahead of the GPU); `num_computed_tokens` counts them
        # optimistically.
        self.num_in_flight_tokens = 0

        # V2+PP+async: Enforces `pp_size` cadence between same-request decode steps
        # so the worker's broadcast slot ring stays consistent.
        self.next_decode_eligible_step = 0

        # Seq of the most recent step this request was scheduled in; fences
        # deferred block freeing (see Scheduler._free_request_blocks).
        self.last_sched_seq = 0

        self.spec_token_ids: list[int] = []
        self.num_computed_tokens = 0
        self.cache_salt: str | None = cache_salt

        # Multi-modal related
        self.mm_features = mm_features or []

        # Read-only views
        # Prevent directly appending to these lists since
        # they should also be updated simultaneously.
        self.output_token_ids = ConstantList(self._output_token_ids)
        self.all_token_ids = ConstantList(self._all_token_ids)
        # Holds only ints and grows with the context: hide it from the cyclic GC.
        # It is only ever mutated in place.
        gc_untrack(self._output_token_ids)
        # trace_headers
        self.trace_headers = trace_headers
        self.session_id = session_id
        self.kv_hints = kv_hints

        # True if this request is scheduled as a non-final prefill chunk.
        self.is_prefill_chunk = False

        # Block-aligned token position of a proven shared prefix worth pinning
        # in the (sparse) prefix cache; 0 means none. Set at admission for
        # hybrid/Mamba models when a shared prefix is detected (Marconi-style).
        self.shared_prefix_boundary = 0
        # DeepSeek-V4.1 only: SWA bounded replay. The request holds no
        # sliding-window KV below this position; 0 when nothing replays.
        self.replay_start = 0

        # The number of NaNs in logits. A value greater than 0
        # indicates that the output is corrupted
        self.num_nans_in_logits = 0

        # The number of times this request has been preempted by the scheduler.
        self.num_preemptions = 0

        self.prefill_stats: PrefillStats | None = PrefillStats()
        # Prefill tokens left at the last progress report; 0 before the first.
        self.last_prefill_progress = 0

        # Verification counts since the last emitted EngineCoreOutput. A step
        # without output (e.g. diffusion with no accepted tokens) stays pending.
        self.pending_spec_decode_steps: list[tuple[int, int, int]] | None = None

        # Prompt block hashes precomputed by the frontend; the hasher continues
        # from the first block they don't cover. Hidden from the cyclic GC: it
        # only holds bytes, one per block.
        self.block_hashes: list[BlockHash] = gc_untrack(block_hashes or [])
        # Store the block hasher without binding self to avoid creating a
        # reference cycle (Request -> partial -> Request) that prevents
        # immediate garbage collection via reference counting.
        self._block_hasher: Callable[[Request], list[BlockHash]] | None = block_hasher
        self.update_block_hashes()

        self.has_failed_kv_load = False
        self.prefix_cache_hit_limit = self.get_prefix_cache_hit_limit()

        # Used for streaming
        self.resumable = resumable
        # None entry in the queue means finished. An input-driven stream ends
        # its queue with a StreamEnd instead.
        self.streaming_queue: deque[StreamingUpdate | StreamEnd | None] | None = None
        # An input of an admitted persistent-state stream.
        self.continuation = continuation
        # Tokens compaction dropped; the worker adds it to each position.
        self.position_offset = 0
        # The positions an input-driven stream's accepted inputs reach: the sum
        # of their lengths.
        self.accepted_position_length = 0

        # If True, request should be aborted immediately after being added to
        # the scheduler so the connector's request_finished hook runs.
        self.abort_immediately = abort_immediately

    @classmethod
    def from_engine_core_request(
        cls,
        request: EngineCoreRequest,
        block_hasher: Callable[["Request"], list["BlockHash"]] | None,
        block_hashes: list["BlockHash"] | None = None,
    ) -> "Request":
        return cls(
            request_id=request.request_id,
            client_index=request.client_index,
            prompt_token_ids=request.prompt_token_ids,
            prompt_embeds=request.prompt_embeds,
            prompt_is_token_ids=request.prompt_is_token_ids,
            mm_features=request.mm_features,
            sampling_params=request.sampling_params,
            pooling_params=request.pooling_params,
            arrival_time=request.arrival_time,
            lora_request=request.lora_request,
            cache_salt=request.cache_salt,
            priority=request.priority,
            trace_headers=request.trace_headers,
            block_hasher=block_hasher,
            resumable=request.resumable,
            session_id=request.session_id,
            kv_hints=request.kv_hints,
            reasoning_ended=request.reasoning_ended,
            reasoning_parser_kwargs=request.reasoning_parser_kwargs,
            abort_immediately=request.abort_immediately,
            block_hashes=block_hashes,
            continuation=request.continuation,
        )

    def append_output_token_ids(
        self,
        token_ids: int | list[int],
    ) -> None:
        if isinstance(token_ids, int):
            self._output_token_ids.append(token_ids)
            self._all_token_ids.append(token_ids)
        else:
            self._output_token_ids.extend(token_ids)
            self._all_token_ids.extend(token_ids)

        self.update_block_hashes()

    def update_block_hashes(self) -> None:
        """Compute block hashes for any new full blocks and append them."""
        if self._block_hasher is not None:
            self.block_hashes.extend(self._block_hasher(self))

    def truncate_block_hashes(
        self, hash_block_size: int, num_hash_lookahead_tokens: int
    ) -> None:
        """Discard hashes invalidated by truncating the request's tokens."""
        num_valid_hashes = (
            max(0, self.num_tokens - num_hash_lookahead_tokens) // hash_block_size
        )
        del self.block_hashes[num_valid_hashes:]
        self._prompt_embeds_per_block_hashes.clear()

    def truncate_prompt(
        self, stop: int, hash_block_size: int, num_hash_lookahead_tokens: int
    ) -> None:
        """Shorten an unscheduled prompt to its first `stop` tokens.

        The cut must be inside the prompt and must not split a multimodal item.
        """
        if self.prompt_token_ids is not None:
            del self.prompt_token_ids[stop:]
        if self.prompt_embeds is not None:
            self.prompt_embeds = self.prompt_embeds[:stop]
        if self.prompt_is_token_ids is not None:
            self.prompt_is_token_ids = self.prompt_is_token_ids[:stop]
        del self._all_token_ids[stop:]
        self.num_prompt_tokens = stop
        self.mm_features = [f for f in self.mm_features if f.mm_position.offset < stop]
        self.truncate_block_hashes(hash_block_size, num_hash_lookahead_tokens)

    @property
    def use_structured_output(self) -> bool:
        return self.structured_output_request is not None

    @property
    def prefill_token_ids(self) -> list[int]:
        """All token ids, as the prompt_token_ids object itself while they hold
        the same tokens, so that pickling both sends them once."""
        prompt = self.prompt_token_ids
        if (
            prompt is not None
            and self.prompt_is_token_ids is None
            and len(prompt) == len(self._all_token_ids)
        ):
            return prompt
        return self._all_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self._all_token_ids)

    @property
    def num_tokens_with_spec(self) -> int:
        return len(self._all_token_ids) + len(self.spec_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self._output_token_ids)

    @property
    def num_encoder_inputs(self) -> int:
        return len(self.mm_features)

    @property
    def has_encoder_inputs(self) -> bool:
        return self.num_encoder_inputs > 0

    def get_max_cache_hit_length(self, bound: int | None = None) -> int:
        """Longest prefix cache hit allowed, optionally tightened by bound."""
        # The last token is always recomputed to produce logits.
        limits = (self.num_tokens - 1, self.prefix_cache_hit_limit, bound)
        return min(limit for limit in limits if limit is not None)

    @property
    def skip_reading_external_kv(self) -> bool:
        # KV connector hits are not bounded by prefix_cache_hit_limit, so a
        # bounded request reuses only the local prefix cache.
        return self.prefix_cache_hit_limit is not None or self.has_failed_kv_load

    def get_prefix_cache_hit_limit(self) -> int | None:
        """Number of leading tokens that may be read from the prefix cache:
        0 when the request skips cache reads, the first scored prompt row for
        prompt scoring, or None when unbounded.
        See docs/training/prompt_token_id_logprobs.md."""
        params = self.sampling_params or self.pooling_params
        if params is not None and params.skip_reading_prefix_cache:
            return 0
        sp = self.sampling_params
        if sp is not None and (
            sp.prompt_logprobs is not None or sp.prompt_logprob_token_ids is not None
        ):
            return sp.prompt_logprob_start or 0
        return None

    def is_finished(self) -> bool:
        return RequestStatus.is_finished(self.status)

    def get_finished_reason(self) -> FinishReason | None:
        return RequestStatus.get_finished_reason(self.status)

    def get_num_encoder_embeds(self, input_id: int) -> int:
        assert input_id < len(self.mm_features)
        return self.mm_features[input_id].mm_position.get_num_embeds()

    def record_event(
        self,
        event_type: EngineCoreEventType,
        timestamp: float | None = None,
    ) -> None:
        self.events.append(EngineCoreEvent.new_event(event_type, timestamp))

    def take_events(self) -> list[EngineCoreEvent] | None:
        if not self.events:
            return None
        events, self.events = self.events, []
        return events

    def take_spec_decode_stats(
        self, num_spec_tokens: int, detailed: bool
    ) -> SpecDecodeOutputStats | None:
        if self.pending_spec_decode_steps is None:
            return None
        steps, self.pending_spec_decode_steps = self.pending_spec_decode_steps, []
        return SpecDecodeOutputStats(num_spec_tokens, detailed, steps)

    def take_prefill_progress(self) -> int | None:
        """Return the prefill tokens left, or None if no report is due.

        A report is due once 1/32 of the prompt is computed since the last one,
        or when the work left has grown (after a preemption).
        """
        computed = self.num_computed_tokens - self.num_in_flight_tokens
        remaining = self.num_tokens - computed
        progress = self.last_prefill_progress - remaining
        if remaining <= 0 or 0 <= progress < self.num_tokens / 32:
            return None
        self.last_prefill_progress = remaining
        return remaining

    def take_prefill_stats(self) -> PrefillStats | None:
        if self.prefill_stats is None:
            return None
        prefill_stats = self.prefill_stats
        self.prefill_stats = None
        return prefill_stats

    def __lt__(self, other: "Request") -> bool:
        """Compare two requests based on priority, arrival time, and request ID.
        Used in priority scheduling.
        """
        if self.priority != other.priority:
            return self.priority < other.priority
        if self.arrival_time != other.arrival_time:
            return self.arrival_time < other.arrival_time
        if self.request_id != other.request_id:
            return self.request_id < other.request_id
        return id(self) < id(other)


class RequestStatus(enum.IntEnum):
    """Status of a request."""

    WAITING = enum.auto()
    WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR = enum.auto()
    WAITING_FOR_REMOTE_KVS = enum.auto()
    WAITING_FOR_STREAMING_REQ = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    # Note: anything after PREEMPTED will be considered
    # as a finished status.
    FINISHED_STOPPED = enum.auto()
    FINISHED_LENGTH_CAPPED = enum.auto()
    FINISHED_ABORTED = enum.auto()
    FINISHED_IGNORED = enum.auto()
    FINISHED_ERROR = enum.auto()
    FINISHED_REPETITION = enum.auto()
    # An input-driven plain request whose row was applied.
    FINISHED_INPUT_COMPLETE = enum.auto()

    def __str__(self) -> str:
        return self.name

    @staticmethod
    def is_finished(status: "RequestStatus") -> bool:
        return status > RequestStatus.PREEMPTED

    @staticmethod
    def get_finished_reason(status: "RequestStatus") -> FinishReason | None:
        return _FINISHED_REASON_MAP.get(status)


# Mapping of finished statuses to their finish reasons.
# NOTE: The ignored requests are the requests whose prompt lengths
# are longer than the model's length cap. Therefore, the stop
# reason should also be "length" as in OpenAI API.
_FINISHED_REASON_MAP = {
    RequestStatus.FINISHED_STOPPED: FinishReason.STOP,
    RequestStatus.FINISHED_LENGTH_CAPPED: FinishReason.LENGTH,
    RequestStatus.FINISHED_ABORTED: FinishReason.ABORT,
    RequestStatus.FINISHED_IGNORED: FinishReason.LENGTH,
    RequestStatus.FINISHED_ERROR: FinishReason.ERROR,
    RequestStatus.WAITING_FOR_STREAMING_REQ: FinishReason.STOP,
    RequestStatus.FINISHED_REPETITION: FinishReason.REPETITION,
    RequestStatus.FINISHED_INPUT_COMPLETE: FinishReason.INPUT_COMPLETE,
}
