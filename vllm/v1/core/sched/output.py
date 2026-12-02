# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

from vllm.multimodal.utils import strip_covered_mm_data
from vllm.utils.gc_utils import untrack_long_lists
from vllm.v1.metrics.iteration_workload import ScheduledWorkload

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import torch

    from vllm.distributed.aux_output_connector.connector import (
        AuxOutputConnectorMetadata,
    )
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorMetadata
    from vllm.distributed.ec_transfer.ec_events import ECCacheEvent
    from vllm.distributed.kv_transfer.kv_checksum.checksum import KVChecksumScheduled
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
    from vllm.lora.request import LoRARequest
    from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.request import Request
else:
    AuxOutputConnectorMetadata = object
    ECConnectorMetadata = object
    KVChecksumScheduled = object
    KVConnectorMetadata = object
    KVCacheBlockCopy = object
    LoRARequest = object
    MultiModalFeatureSpec = object
    PoolingParams = object
    SamplingParams = object
    Request = object


@dataclass
class NewRequestData:
    req_id: str
    prompt_token_ids: list[int] | None
    mm_features: list[MultiModalFeatureSpec]
    sampling_params: SamplingParams | None
    pooling_params: PoolingParams | None
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    lora_request: LoRARequest | None
    # All the tokens to prefill: the prompt, plus any generated tokens on resume.
    prefill_token_ids: list[int]
    # Only rows (and flags) from prompt position `prompt_embeds_offset` on.
    prompt_embeds: "torch.Tensor | None" = None
    prompt_is_token_ids: list[bool] | None = None
    prompt_embeds_offset: int = 0
    # DeepSeek-V4.1 only: SWA bounded replay; see Request.replay_start.
    replay_start: int = 0
    # `prefill_token_ids` holds the request's token ids from this position on.
    # With `SchedulerConfig.trim_new_request_token_ids` the scheduler drops the
    # positions no worker reads (see `trim_new_request_data`); 0 ships all of
    # them.
    prefill_token_start: int = 0
    # The prompt length, set when `prompt_token_ids` is not shipped.
    num_prompt_tokens: int | None = None

    @classmethod
    def from_request(
        cls,
        request: Request,
        block_ids: tuple[list[int], ...],
        prefill_token_ids: list[int],
        uses_mrope: bool = False,
        strip_computed_prompt_embeds: bool = False,
    ) -> "NewRequestData":
        prompt_embeds = request.prompt_embeds
        is_token_ids = request.prompt_is_token_ids
        offset = 0
        if strip_computed_prompt_embeds and prompt_embeds is not None:
            offset = min(request.num_computed_tokens, len(prompt_embeds))
            prompt_embeds = prompt_embeds[offset:]
            is_token_ids = is_token_ids and is_token_ids[offset:]
        return cls(
            req_id=request.request_id,
            prompt_token_ids=request.prompt_token_ids,
            mm_features=strip_covered_mm_data(
                request.mm_features,
                request.num_computed_tokens,
                uses_mrope=uses_mrope,
            ),
            sampling_params=request.sampling_params,
            pooling_params=request.pooling_params,
            block_ids=block_ids,
            num_computed_tokens=request.num_computed_tokens,
            lora_request=request.lora_request,
            prompt_embeds=prompt_embeds,
            prompt_is_token_ids=is_token_ids,
            prompt_embeds_offset=offset,
            prefill_token_ids=prefill_token_ids,
            replay_start=request.replay_start,
        )

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # Workers receive these by pickle and keep them only for this step.
        untrack_long_lists((self.prompt_is_token_ids, *self.block_ids))

    @property
    def prompt_len(self) -> int:
        if self.num_prompt_tokens is not None:
            return self.num_prompt_tokens
        if self.prompt_token_ids is not None:
            return len(self.prompt_token_ids)
        if self.prompt_embeds is not None:
            return self.prompt_embeds_offset + self.prompt_embeds.shape[0]
        return 0

    @property
    def prefill_len(self) -> int:
        """Number of token ids the model runner prefills (prompt + resumed
        output), counting the positions trimmed before `prefill_token_start`."""
        return self.prefill_token_start + len(self.prefill_token_ids)

    def __repr__(self) -> str:
        prompt_embeds_shape = (
            self.prompt_embeds.shape if self.prompt_embeds is not None else None
        )
        return (
            f"NewRequestData("
            f"req_id={self.req_id},"
            f"prompt_token_ids={self.prompt_token_ids},"
            f"prefill_token_ids={self.prefill_token_ids},"
            f"prefill_token_start={self.prefill_token_start},"
            f"mm_features={self.mm_features},"
            f"sampling_params={self.sampling_params},"
            f"block_ids={self.block_ids},"
            f"num_computed_tokens={self.num_computed_tokens},"
            f"lora_request={self.lora_request},"
            f"prompt_embeds_shape={prompt_embeds_shape},"
            f"prompt_embeds_offset={self.prompt_embeds_offset}"
            ")"
        )

    # Version of __repr__ with the prompt data obfuscated
    def anon_repr(self) -> str:
        prompt_token_ids_len = (
            len(self.prompt_token_ids) if self.prompt_token_ids is not None else None
        )
        prompt_embeds_shape = (
            self.prompt_embeds.shape if self.prompt_embeds is not None else None
        )
        return (
            f"NewRequestData("
            f"req_id={self.req_id},"
            f"prompt_token_ids_len={prompt_token_ids_len},"
            f"prefill_token_ids_len={len(self.prefill_token_ids)},"
            f"prefill_token_start={self.prefill_token_start},"
            f"mm_features={self.mm_features},"
            f"sampling_params={self.sampling_params},"
            f"block_ids={self.block_ids},"
            f"num_computed_tokens={self.num_computed_tokens},"
            f"lora_request={self.lora_request},"
            f"prompt_embeds_shape={prompt_embeds_shape},"
            f"prompt_embeds_offset={self.prompt_embeds_offset}"
            ")"
        )


def needs_full_token_ids(sampling_params: "SamplingParams") -> bool:
    """Whether a worker reads a request's token ids before its first
    uncomputed position for these sampling params: the prompt bincount of the
    penalties, prompt logprobs, the thinking-budget scan from position 0 and
    the bad-words lookback. Structured output is excluded as well, so that no
    grammar-related reader is ever handed a partial history. Every other
    per-request worker-side reader starts at `num_computed_tokens`.
    """
    return (
        sampling_params.repetition_penalty != 1.0
        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
        or sampling_params.prompt_logprobs is not None
        or sampling_params.thinking_token_budget is not None
        or bool(sampling_params.bad_words_token_ids)
        or sampling_params.structured_outputs is not None
    )


def trim_new_request_data(new_req: NewRequestData, request: "Request") -> bool:
    """Drop the token ids a worker never reads from a new request's data.

    The model runner reads a new request's ids from `num_computed_tokens` on
    (prefill inputs, the prefill lookahead, sampled-token writes) unless a
    reader of earlier positions is active, so a request admitted after a
    prefix-cache hit or a KV transfer only needs its uncomputed tail. The
    prompt list itself is not shipped either (only its length). Pooling,
    multimodal, prompt-embeds and resumable (streaming-input) requests are
    never trimmed. Engine-wide readers (M-RoPE, token-history speculators,
    watermarking, custom logits processors) are excluded by the caller
    (`Scheduler`). Call this after every engine-side consumer (KV, EC and aux
    output connectors) has seen the full data: it replaces the lists, never
    mutates them. Returns whether the prefill token ids were trimmed.
    """
    sampling_params = request.sampling_params
    if (
        sampling_params is None
        or request.pooling_params is not None
        or request.mm_features
        or request.prompt_embeds is not None
        or request.resumable
        or needs_full_token_ids(sampling_params)
    ):
        return False
    if new_req.prompt_token_ids is not None:
        new_req.num_prompt_tokens = len(new_req.prompt_token_ids)
        new_req.prompt_token_ids = None
    start = new_req.num_computed_tokens
    token_ids = new_req.prefill_token_ids
    if start <= 0 or new_req.prefill_token_start != 0 or start >= len(token_ids):
        return False
    new_req.prefill_token_ids = token_ids[start:]
    new_req.prefill_token_start = start
    return True


@dataclass
class CachedRequestData:
    req_ids: list[str]
    # NOTE(woosuk): new_token_ids is only used for pipeline parallelism.
    # When PP is not used, new_token_ids will be empty.
    new_token_ids: list[list[int]]
    # Blocks to append to the request's existing block IDs.
    new_block_ids: list[tuple[list[int], ...] | None]
    num_computed_tokens: list[int]
    num_output_tokens: list[int]

    # Version of dataclass repr with token IDs obfuscated.
    def anon_repr(self) -> str:
        new_token_ids_lens = [len(toks) for toks in self.new_token_ids]
        return (
            f"CachedRequestData("
            f"req_ids={self.req_ids},"
            f"new_token_ids_lens={new_token_ids_lens},"
            f"new_block_ids={self.new_block_ids},"
            f"num_computed_tokens={self.num_computed_tokens},"
            f"num_output_tokens={self.num_output_tokens}"
            f")"
        )

    def __repr__(self) -> str:
        return self.anon_repr()

    @property
    def num_reqs(self) -> int:
        return len(self.req_ids)

    @cached_property
    def _req_id_to_num_output_tokens(self) -> dict[str, int]:
        """Cache mapping of req_id to num_output_tokens for O(1) lookup.

        This cached property is safe because CachedRequestData instances
        are created fresh each scheduling iteration and not mutated during
        computation of iteration details.
        """
        return dict(zip(self.req_ids, self.num_output_tokens))

    def is_context_phase(self, req_id: str) -> bool:
        num_output_tokens = self._req_id_to_num_output_tokens.get(req_id)
        return num_output_tokens is not None and num_output_tokens == 0

    @classmethod
    def make_empty(cls) -> "CachedRequestData":
        return cls(
            req_ids=[],
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )


@dataclass(slots=True)
class IterationDetails:
    """Scheduled prefill/decode request and input counts."""

    num_prefill_requests: int = 0
    num_prefill_tokens: int = 0
    num_decode_requests: int = 0
    num_decode_tokens: int = 0
    num_encoder_inputs: int = 0
    num_encoder_output_tokens: int = 0
    # Only with --enable-logging-iteration-details.
    scheduled_workload: ScheduledWorkload | None = None

    # Temporary aliases for existing EngineCore and worker profiler consumers.
    @property
    def num_ctx_requests(self) -> int:
        return self.num_prefill_requests

    @property
    def num_ctx_tokens(self) -> int:
        return self.num_prefill_tokens

    @property
    def num_generation_requests(self) -> int:
        return self.num_decode_requests

    @property
    def num_generation_tokens(self) -> int:
        return self.num_decode_tokens


@dataclass(slots=True)
class KVConnectorBlockState:
    """Scheduler-local block state offered to a producer-side KV connector."""

    # Requests scheduled this step and requests with a boundary-state hand-off.
    req_ids: set[str]
    # Resolve on access to avoid copying tables the connector never reads.
    resolve_block_ids: Callable[[str], tuple[list[int], ...]]
    # Exact Mamba boundary-state hand-offs.
    boundary_state_offloads: dict[str, list[tuple[int, int, int]]]

    def get_block_ids(self, req_id: str) -> tuple[list[int], ...] | None:
        if req_id not in self.req_ids:
            return None
        return self.resolve_block_ids(req_id)


@dataclass
class SchedulerOutput:
    # list of the requests that are scheduled for the first time.
    # We cache the request's data in each worker process, so that we don't
    # need to re-send it every scheduling step.
    scheduled_new_reqs: list[NewRequestData]
    # list of the requests that have been scheduled before.
    # Since the request's data is already cached in the worker processes,
    # we only send the diff to minimize the communication cost.
    scheduled_cached_reqs: CachedRequestData

    # req_id -> num_scheduled_tokens
    # Number of tokens scheduled for each request.
    num_scheduled_tokens: dict[str, int]
    # Total number of tokens scheduled for all requests.
    # Equal to sum(num_scheduled_tokens.values())
    total_num_scheduled_tokens: int
    # req_id -> spec_token_ids
    # If a request does not have any spec decode tokens, it will not be
    # included in the dictionary.
    scheduled_spec_decode_tokens: dict[str, list[int]]
    # req_id -> encoder input indices that need processing.
    # E.g., if a request has [0, 1], it could mean the vision encoder needs
    # to process that the request's 0-th and 1-th images in the current step.
    scheduled_encoder_inputs: dict[str, list[int]]

    # Request IDs that are finished in between the previous and the current
    # steps. This is used to notify the workers about the finished requests
    # so that they can free the cached states for those requests.
    finished_req_ids: set[str]
    # list of mm_hash strings associated with the encoder outputs to be
    # freed from the encoder cache.
    free_encoder_mm_hashes: list[str]

    # Request-local CPU payload updates: None releases a consumed input; a
    # payload restores it for re-encoding after KV-load rollback. GPU embeddings
    # and the feature's identifier/placeholder metadata are unaffected.
    encoder_input_updates: dict[str, dict[int, "MultiModalKwargsItem | None"]] = field(
        default_factory=dict
    )

    # Optional scheduling-time snapshot, before worker-side token adjustments.
    iteration_details: IterationDetails | None = None

    # Request IDs that are preempted in this step.
    # Only used for v2 model runner.
    preempted_req_ids: set[str] | None = None

    # Whether any of the scheduled requests use structured output.
    # Set only in async scheduling case.
    has_structured_output_requests: bool = False

    # Whether any scheduled request uses structured output with speculative
    # decoding. Set only in async scheduling case.
    has_structured_output_spec_decode: bool = False

    # Whether the scheduled requests have all the output tokens they
    # need to perform grammar bitmask computation.
    pending_structured_output_tokens: bool = False

    # KV Cache Connector metadata.
    kv_connector_metadata: KVConnectorMetadata | None = None

    # Whether any scheduled request consumes KV that the connector loads
    # synchronously during this step (load_async=False).
    has_sync_kv_loads: bool = False

    # Whether async KV loads or sends are in flight, so workers should poll
    # the connector for finished transfers between steps.
    has_pending_kv_transfers: bool = False

    # KV blocks the workers checksum this step, when KV checksums are enabled.
    kv_checksum_scheduled: KVChecksumScheduled | None = None

    # Execution-auxiliary output control metadata consumed by the worker connector.
    aux_output_connector_metadata: AuxOutputConnectorMetadata | None = None

    # EC Cache Connector metadata
    ec_connector_metadata: ECConnectorMetadata | None = None
    # Block IDs freshly allocated from the pool during this scheduling step.
    # The worker zeros the corresponding GPU memory before the blocks are used,
    # preventing stale NaN/data from corrupting attention or SSM computation.
    new_block_ids_to_zero: list[int] | None = None

    # CoW copies to apply after zeroing new blocks and before forward.
    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None

    # Explicit per-Mamba-group prefill checkpoint exports:
    # group_id -> {req_id: (query_offset, block_id)}.
    # None when no request exports a prefill checkpoint in this step.
    mamba_prefill_checkpoints: dict[int, dict[str, tuple[int, int]]] | None = None

    # Scheduler-local; always None by the time this reaches a worker.
    kv_connector_block_state: KVConnectorBlockState | None = None

    # KV checksums of producer requests finished since the last step, for
    # connectors that send them in their own messages. Scheduler-local.
    kv_checksums_to_send: dict[str, bytes] | None = None

    # Dynamic speculative decoding: optimal K chosen by scheduler.
    # Number of spec tokens to schedule for the next step.
    num_spec_tokens_to_schedule: int = 0

    # Whether no scheduled request can use the drafts proposed after this step
    # (non-final prefill chunks, or requests sure to reach max_tokens), so the
    # drafter can skip proposing them.
    skip_drafts: bool = False

    # Publish these events once this step's worker output is processed, even
    # when the step schedules no tokens but frees encoder cache entries.
    encoder_cache_events: "list[ECCacheEvent] | None" = None
    encoder_cache_epoch: int = 0

    @classmethod
    def make_empty(cls) -> "SchedulerOutput":
        return cls(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
        )

    def shares_requests_with(self, other: "SchedulerOutput") -> bool:
        """Whether any request is scheduled in both this step and `other`."""
        return not self.num_scheduled_tokens.keys().isdisjoint(
            other.num_scheduled_tokens
        )


@dataclass(slots=True)
class GrammarOutput:
    # ids of structured output requests.
    structured_output_request_ids: list[str]
    # Bitmask ordered as structured_output_request_ids.
    grammar_bitmask: "npt.NDArray[np.int32]"
