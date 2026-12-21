# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, TYPE_CHECKING

from vllm.config.ec_manager_config import EncoderCacheManagerMetadata
from vllm.multimodal.utils import strip_covered_mm_data
from vllm.utils.gc_utils import untrack_long_lists

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import torch

    from vllm.distributed.aux_output_connector.connector import (
        AuxOutputConnectorMetadata,
    )
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorMetadata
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
    prompt_embeds: "torch.Tensor | None" = None
    prompt_is_token_ids: list[bool] | None = None

    # Only used for v2 model runner.
    prefill_token_ids: list[int] | None = None
    # DeepSeek-V4.1 only: SWA bounded replay; see Request.replay_start.
    replay_start: int = 0
    # Only used for v2 model runner: `prefill_token_ids` holds the request's
    # token ids from this position on. The scheduler trims the positions the
    # workers never read (see `trim_new_request_data`); 0 ships all of them.
    prefill_token_start: int = 0
    # The prompt length, set when `prompt_token_ids` is not shipped.
    num_prompt_tokens: int | None = None
    # DSA-DP owner card in the TP group (models/kimi_k3/nvidia/ops/dsa_dp.py), or -1.
    dsa_owner: int = -1

    @classmethod
    def from_request(
        cls,
        request: Request,
        block_ids: tuple[list[int], ...],
        prefill_token_ids: list[int] | None = None,
        uses_mrope: bool = False,
    ) -> "NewRequestData":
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
            prompt_embeds=request.prompt_embeds,
            prompt_is_token_ids=request.prompt_is_token_ids,
            prefill_token_ids=prefill_token_ids,
            replay_start=request.replay_start,
            dsa_owner=getattr(request, "dsa_owner", -1),
        )

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # Workers receive these by pickle and keep them only for this step.
        untrack_long_lists(
            (
                self.prompt_token_ids,
                self.prefill_token_ids,
                self.prompt_is_token_ids,
                *self.block_ids,
            )
        )

    @property
    def prompt_len(self) -> int:
        if self.num_prompt_tokens is not None:
            return self.num_prompt_tokens
        if self.prompt_token_ids is not None:
            return len(self.prompt_token_ids)
        if self.prompt_embeds is not None:
            return self.prompt_embeds.shape[0]
        return 0

    @property
    def prefill_len(self) -> int:
        """Number of token ids the v2 model runner prefills (prompt + replay)."""
        assert self.prefill_token_ids is not None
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
            f"prompt_embeds_shape={prompt_embeds_shape}"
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
        prefill_token_ids_len = (
            len(self.prefill_token_ids) if self.prefill_token_ids is not None else None
        )
        return (
            f"NewRequestData("
            f"req_id={self.req_id},"
            f"prompt_token_ids_len={prompt_token_ids_len},"
            f"prefill_token_ids_len={prefill_token_ids_len},"
            f"prefill_token_start={self.prefill_token_start},"
            f"mm_features={self.mm_features},"
            f"sampling_params={self.sampling_params},"
            f"block_ids={self.block_ids},"
            f"num_computed_tokens={self.num_computed_tokens},"
            f"lora_request={self.lora_request},"
            f"prompt_embeds_shape={prompt_embeds_shape}"
            ")"
        )


def needs_full_token_ids(sampling_params: "SamplingParams") -> bool:
    """Whether a v2 worker reads a request's token ids before its first
    uncomputed position: the prompt bincount of the penalties, prompt
    logprobs, the thinking-budget scan from position 0, and the bad-words
    lookback. Every other worker-side reader starts at `num_computed_tokens`.
    """
    return (
        sampling_params.repetition_penalty != 1.0
        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
        or sampling_params.prompt_logprobs is not None
        or sampling_params.thinking_token_budget is not None
        or bool(sampling_params.bad_words_token_ids)
    )


def trim_new_request_data(new_req: NewRequestData, request: "Request") -> bool:
    """Drop the token ids a v2 worker never reads from a new request's data.

    The worker reads a new request's ids from `num_computed_tokens` on (prefill
    inputs, the prefill lookahead, sampled-token writes) unless a reader of
    earlier positions is active, so a request admitted after a prefix-cache hit
    or a KV transfer only needs its uncomputed tail; the full prompt list is
    shipped only for pooling, multimodal and prompt-embeds requests. Engine-wide
    readers (M-RoPE, n-gram drafting, watermarking, custom logits processors)
    are excluded by the caller. Call this after every engine-side consumer
    (KV connectors) has seen the full data: it replaces the lists, never
    mutates them. Returns whether the token ids were trimmed.
    """
    sampling_params = request.sampling_params
    if (
        sampling_params is None
        or request.pooling_params is not None
        or request.mm_features
        or request.prompt_embeds is not None
        or request.resumable
    ):
        return False
    if new_req.prompt_token_ids is not None:
        new_req.num_prompt_tokens = len(new_req.prompt_token_ids)
        new_req.prompt_token_ids = None
    start = new_req.num_computed_tokens
    token_ids = new_req.prefill_token_ids
    if (
        start <= 0
        or token_ids is None
        or new_req.prefill_token_start != 0
        or start >= len(token_ids)
        or needs_full_token_ids(sampling_params)
    ):
        return False
    new_req.prefill_token_ids = token_ids[start:]
    new_req.prefill_token_start = start
    return True


@dataclass
class CachedRequestData:
    req_ids: list[str]
    # For request ids not in resumed_req_ids, new_block_ids will be appended to
    # the request's block IDs. For those in the set, new_block_ids will be used as the
    # request's block IDs instead of appending to the existing block IDs.
    resumed_req_ids: set[str]
    # NOTE(woosuk): new_token_ids is only used for pipeline parallelism.
    # When PP is not used, new_token_ids will be empty.
    new_token_ids: list[list[int]]
    # MRV1-only: For requests not scheduled in the last step, propagate the token ids
    # to the connector. Won't contain requests scheduled in the prior step.
    all_token_ids: dict[str, list[int]]
    new_block_ids: list[tuple[list[int], ...] | None]
    num_computed_tokens: list[int]
    num_output_tokens: list[int]

    # Version of dataclass repr with token IDs obfuscated.
    def anon_repr(self) -> str:
        new_token_ids_lens = [len(toks) for toks in self.new_token_ids]
        all_token_ids_lens = {
            req_id: len(toks) for req_id, toks in self.all_token_ids.items()
        }
        return (
            f"CachedRequestData("
            f"req_ids={self.req_ids},"
            f"resumed_req_ids={self.resumed_req_ids},"
            f"new_token_ids_lens={new_token_ids_lens},"
            f"all_token_ids_lens={all_token_ids_lens},"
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
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )


@dataclass
class ScheduledEncoderInputStats:
    """Stats for encoder inputs scheduled in one iteration."""

    num_inputs: int = 0
    output_tokens: int = 0


@dataclass
class KVConnectorBlockState:
    """Scheduler-local block state offered to a producer-side KV connector."""

    # Requests scheduled this step and requests with a boundary-state hand-off.
    req_ids: set[str]
    # Resolve on access to avoid copying tables the connector never reads.
    resolve_block_ids: Callable[[str], tuple[list[int], ...]]
    # Exact Mamba "align" boundary-state hand-offs.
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

    scheduled_encoder_input_stats: ScheduledEncoderInputStats | None = None

    # Request IDs that are preempted in this step.
    # Only used for v2 model runner.
    preempted_req_ids: set[str] | None = None

    # Whether any of the scheduled requests use structured output.
    # Set only in async scheduling case.
    has_structured_output_requests: bool = False

    # Whether the scheduled requests have all the output tokens they
    # need to perform grammar bitmask computation.
    pending_structured_output_tokens: bool = False

    # Used for adjusting acceptance rate calculation.
    num_invalid_spec_tokens: dict[str, int] | None = None

    # KV Cache Connector metadata.
    kv_connector_metadata: KVConnectorMetadata | None = None

    # Whether any scheduled request consumes KV that the connector loads
    # synchronously during this step (load_async=False).
    has_sync_kv_loads: bool = False

    # Execution-auxiliary output control metadata consumed by the worker connector.
    aux_output_connector_metadata: AuxOutputConnectorMetadata | None = None

    # EC Cache Connector metadata
    ec_connector_metadata: ECConnectorMetadata | None = None
    # EC Cache Manager metadata
    ec_manager_metadata: EncoderCacheManagerMetadata | None = None

    # Prefill context parallelism across DP ranks (v1/core/sched/pfcp.py
    # PfcpStepOutput): the step's slice plan, owner requests and helper pseudo
    # requests. None when no pooled request runs this step.
    pfcp: Any = None
    # Block IDs freshly allocated from the pool during this scheduling step.
    # The worker zeros the corresponding GPU memory before the blocks are used,
    # preventing stale NaN/data from corrupting attention or SSM computation.
    new_block_ids_to_zero: list[int] | None = None

    # CoW copies to apply after zeroing new blocks and before forward.
    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None

    # Single block-table entries of running requests to overwrite after this
    # step's appends: req_id -> [(kv_cache_group_id, column, block_id), ...].
    # Mamba "align" places a running request's snapshot block below its initial
    # state this way (CacheConfig.mamba_internal_snapshot); only the V2 model
    # runner applies them.
    block_table_writes: dict[str, list[tuple[int, int, int]]] | None = None

    # Scheduler-local; always None by the time this reaches a worker.
    kv_connector_block_state: KVConnectorBlockState | None = None

    # Dynamic speculative decoding: optimal K chosen by scheduler.
    # Number of spec tokens to schedule for the next step.
    num_spec_tokens_to_schedule: int = 0

    # Deprecated: cascade attention has been removed, so this is always empty.
    # Kept for out-of-tree schedulers and workers.
    num_common_prefix_blocks: list[int] = field(default_factory=list)

    # Whether no scheduled request can use the drafts proposed after this step
    # (non-final prefill chunks, or requests sure to reach max_tokens), so the
    # drafter can skip proposing them.
    skip_drafts: bool = False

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


@dataclass
class GrammarOutput:
    # ids of structured output requests.
    structured_output_request_ids: list[str]
    # Bitmask ordered as structured_output_request_ids.
    grammar_bitmask: "npt.NDArray[np.int32]"
    # Per request, ordered as structured_output_request_ids: how many leading
    # drafts the bitmask constrained. `grammar_bitmask` fills every row after
    # the first -1 placeholder with the all-permissive `_full_mask`, so drafts
    # from this index on must not be accepted. None invalidates every draft.
    num_acceptable_drafts: list[int] | None = None
