# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from array import array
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
    # One int32 array per KV cache group.
    packed_block_ids: "tuple[array[int], ...]"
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

    @classmethod
    def from_request(
        cls,
        request: Request,
        packed_block_ids: "tuple[array[int], ...]",
        prefill_token_ids: list[int],
        uses_mrope: bool = False,
        strip_computed_prompt_embeds: bool = False,
        cached_encoder_input_ids: set[int] | None = None,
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
                cached_encoder_input_ids=cached_encoder_input_ids,
            ),
            sampling_params=request.sampling_params,
            pooling_params=request.pooling_params,
            packed_block_ids=packed_block_ids,
            num_computed_tokens=request.num_computed_tokens,
            lora_request=request.lora_request,
            prompt_embeds=prompt_embeds,
            prompt_is_token_ids=is_token_ids,
            prompt_embeds_offset=offset,
            prefill_token_ids=prefill_token_ids,
            replay_start=request.replay_start,
        )

    @property
    def block_ids(self) -> tuple[list[int], ...]:
        """Read-only view of `packed_block_ids` as lists, converted on first access."""
        return self._block_id_lists

    @cached_property
    def _block_id_lists(self) -> tuple[list[int], ...]:
        block_ids = tuple(list(group) for group in self.packed_block_ids)
        untrack_long_lists(block_ids)
        return block_ids

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("_block_id_lists", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # Workers receive these by pickle and keep them only for this step.
        untrack_long_lists((self.prompt_is_token_ids,))

    @property
    def prompt_len(self) -> int:
        if self.prompt_token_ids is not None:
            return len(self.prompt_token_ids)
        if self.prompt_embeds is not None:
            return self.prompt_embeds_offset + self.prompt_embeds.shape[0]
        return 0

    def __repr__(self) -> str:
        prompt_embeds_shape = (
            self.prompt_embeds.shape if self.prompt_embeds is not None else None
        )
        return (
            f"NewRequestData("
            f"req_id={self.req_id},"
            f"prompt_token_ids={self.prompt_token_ids},"
            f"prefill_token_ids={self.prefill_token_ids},"
            f"mm_features={self.mm_features},"
            f"sampling_params={self.sampling_params},"
            f"packed_block_ids={self.packed_block_ids},"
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
            f"mm_features={self.mm_features},"
            f"sampling_params={self.sampling_params},"
            f"packed_block_ids={self.packed_block_ids},"
            f"num_computed_tokens={self.num_computed_tokens},"
            f"lora_request={self.lora_request},"
            f"prompt_embeds_shape={prompt_embeds_shape},"
            f"prompt_embeds_offset={self.prompt_embeds_offset}"
            ")"
        )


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
    # Whether any earlier or current step still has an unverified sync KV load.
    has_inflight_sync_kv_loads: bool = False

    def get_block_ids(self, req_id: str) -> tuple[list[int], ...] | None:
        if req_id not in self.req_ids:
            return None
        return self.resolve_block_ids(req_id)


@dataclass
class RepairWork:
    """Worker-facing descriptor of one scheduler-admitted repair-only step.

    The scheduler's RecoveryPlan carries the accounting (spans, the
    equivalent-token charge); this is the execution geometry the model
    runner needs: which request, which physical span, how deep the layer
    range runs, and the extent to restore at commit.
    """

    request_id: str
    # [rollback_boundary, corrupt_end): the physical token span.
    repair_span: tuple[int, int]
    # Exclusive layer limit: the repair executes layers [0, layer_end).
    layer_end: int
    # The pre-failure external computed count C: num_computed_tokens is
    # restored to this at the repair commit.
    restored_extent: int
    # The plan identity: echoed on the RepairResultReport for the stale /
    # duplicate rejection at _consume_repair_result.
    plan_id: int = -1
    # The execution epoch (the scheduler step that admitted this work).
    epoch: int = -1
    # The OWNERSHIP AUTHORIZATION: the scheduler-authoritative physical KV
    # block ids covering repair_span, snapshotted from KVCacheManager at
    # the admission that built this work. The worker reconstructs the
    # expected physical slots from THESE ids (independent of the worker's
    # own block table and slot mapping) and refuses the repair unless the
    # worker geometry agrees exactly: two consistently-corrupted worker
    # structures cannot authorize a foreign KV write. Single KV cache
    # group only (the derivation asserts it).
    expected_write_block_ids: tuple[int, ...] = ()


@dataclass
class SchedulerOutput:
    # list of requests installed or reinstalled on workers for this step (initial
    # admission, preempted requests resumed after re-admission, or streaming
    # requests receiving a new turn).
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

    # Request-local CPU payload updates: None releases a consumed input.
    # GPU embeddings and the feature's identifier/placeholder metadata are
    # unaffected.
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

    # req_id -> the repair-only execution descriptor. None on ordinary
    # steps; a non-None dict means every scheduled request this step is a
    # scheduler-admitted hole repair (v1: repair steps are exclusive).
    repair_works: dict[str, RepairWork] | None = None

    # Requests whose scheduler-side num_computed_tokens moved other than
    # by the ordinary step advance (a repair-plan rollback, a commit
    # restoration, a fallback truncation). The worker stages the echoed
    # value over its GPU-side count for exactly these rows; the ordinary
    # advance is deliberately absent -- under async scheduling with
    # speculative decoding the echoed count is an optimistic upper bound
    # and the on-device post_update rejection correction is the truth.
    rewound_req_ids: set[str] = field(default_factory=set)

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
