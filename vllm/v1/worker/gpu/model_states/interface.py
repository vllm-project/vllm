# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from typing import Any, ClassVar, cast

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.interfaces import (
    SupportsEncoderCudaGraph,
    supports_encoder_cudagraph,
)
from vllm.tasks import GenerationTask
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup


class ModelSpecificAttnMetadata:
    """Base class for model-specific attention metadata."""

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        return {}

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        return {}


class ModelState(ABC):
    supports_prompt_embeds: ClassVar[bool] = False
    """Whether this state implements user-provided prompt embeddings."""

    supports_trimmed_new_requests: ClassVar[bool] = False
    """Whether this state reads a new request's token ids only from its first
    uncomputed position on, so the scheduler may ship just that tail
    (`SchedulerConfig.trim_new_request_token_ids`). A state that reads the
    prompt list or earlier positions (n-gram/lookback context, prefix-LM
    ranges, diffusion prompt lengths) keeps this False, and the runner then
    refuses the option at start-up."""

    positions_depend_on_encoder: bool = False
    """Whether the positions this state prepares depend on encoder outputs.
    Only the first PP stage runs the encoder, so later stages take the
    positions from it."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = model
        self.device = device

        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.inputs_embeds_size = self.model_config.get_inputs_embeds_size()
        self.dtype = self.model_config.dtype

        self.supports_mm_inputs = encoder_cache is not None
        if encoder_cache is not None:
            enable_encoder_cuda_graph = (
                not self.model_config.enforce_eager
                and vllm_config.compilation_config.cudagraph_mm_encoder
                and supports_encoder_cudagraph(model)
            )
            cudagraph_manager = (
                EncoderCudaGraphManager(
                    vllm_config=vllm_config,
                    device=device,
                    dtype=self.dtype,
                    model=cast(SupportsEncoderCudaGraph, model),
                )
                if enable_encoder_cuda_graph
                else None
            )

            self.encoder_cache = encoder_cache
            observability_config = vllm_config.observability_config
            self.encoder_runner = EncoderRunner(
                model=self.model,
                max_num_tokens=self.max_num_tokens,
                hidden_size=self.inputs_embeds_size,
                encoder_cache=encoder_cache,
                dtype=self.dtype,
                device=self.device,
                cudagraph_manager=cudagraph_manager,
                enable_timing=bool(
                    observability_config
                    and observability_config.enable_mm_processor_stats
                ),
            )

    @property
    def max_model_len(self) -> int:
        # Auto-fit can reduce the limit after model state initialization.
        return self.model_config.max_model_len

    def get_supported_generation_tasks(self) -> tuple[GenerationTask, ...]:
        from vllm.model_executor.models.interfaces import (
            supports_realtime,
            supports_transcription,
        )
        from vllm.model_executor.models.interfaces_base import is_text_generation_model

        supported_tasks = list[GenerationTask]()
        if is_text_generation_model(self.model):
            supported_tasks.append("generate")
        if supports_transcription(self.model):
            if self.model.supports_transcription_only:
                return ("transcription",)
            supported_tasks.append("transcription")
        if supports_realtime(self.model):
            supported_tasks.append("realtime")
        return tuple(supported_tasks)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        return None

    def get_mrope_position_delta(self, req_index: int) -> int | None:
        """M-RoPE position delta of the request at `req_index`, or None if the
        model does not use M-RoPE."""
        return None

    def remove_request(self, req_id: str) -> None:
        return None

    def apply_staged_writes(self) -> None:
        return None

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        """Hook run after the KV cache tensors are allocated and bound."""
        return None

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture the CUDA graphs this state runs inside the model's forward,
        on `stream`: the model graphs' capture stream."""
        return None

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        """Cudagraph support of attention groups this ModelState builds outside
        `init_attn_backend` (e.g. encoder-only layers).

        Returns the minimum support level and its backend name. The default of
        `ALWAYS` imposes no extra constraint on the runner's cudagraph mode.
        """
        return AttentionCGSupport.ALWAYS, None

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Hook run on real batches before the forward pass (after block tables
        are gathered). Used by mamba prefix caching to pre-copy state
        across block boundaries. No-op by default."""
        return None

    def launch_state_precopy(self) -> None:
        """Launch the state pre-copy that `preprocess_state` staged. The runner
        calls it right before the forward, after the KV connector's
        `pre_forward`: a synchronous (same-step) connector load writes state
        blocks outside the CUDA streams and has landed only once `pre_forward`
        returns. No-op by default."""
        return None

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        return None

    # ------------------------------------------------------------------
    # Specialized-backend hooks (vllm/v1/specialized_backend). Every default
    # keeps the runner's stock behaviour; a model state overrides them only when
    # its specialized backend is selected.
    # ------------------------------------------------------------------

    def defers_step_prep(
        self,
        batch_req_state: Any,
        batch_desc: Any,
        input_buffers: Any = None,
        req_states: Any = None,
    ) -> bool:
        """Asked before the runner prepares a step's inputs (only without PCP,
        fast prefill or adaptive verification): whether this state's
        `prepare_attn` fills everything the runner would launch kernels for
        (`is_padding` under VLLM_MOE_SKIP_PADDING, input ids, positions,
        sequence lengths, the expanded index mapping and local positions,
        logits indices, the gathered block tables, the slot mappings and the
        DCP local lengths), so the runner launches none of them. The runner
        passes its `InputBuffers` and `RequestState`. False: the stock input
        preparation."""
        return False

    def stage_step_inputs(self, h2d: Any) -> None:
        """Called in the runner's `prepare_inputs` when `defers_step_prep`
        returned True, before the step's host-to-device copy is flushed: the
        state may `h2d.stage(...)` host arrays its deferred preparation reads,
        so its kernel reads device copies sent with the step's other inputs.
        No-op by default."""
        return None

    def prefetch_step_inputs(self) -> bool:
        """Whether the runner copies a step's small host input arrays (index
        mapping, logits offsets, query start locations and whatever
        `stage_step_inputs` adds) in one batched copy on a side stream
        (`buffer_utils.PrefetchedH2D`) instead of one copy each on the main
        stream. Asked once, after the model state is built. False: the stock
        copies."""
        return False

    fast_step_prep: bool = False
    """Whether the runner's per-step input preparation uses its faster launches,
    which keep every value: the step-prep, block-table, slot-mapping, DCP-length,
    post-update, draft-scatter and Mamba align kernels launch with programmatic
    dependent launch (where the device supports it); the slot mappings pad with
    one program per 1024 slots; post-update stores the sampled tokens in one
    vectorized pass; the align copies size their tiles to the batch and take
    the accepted counts from the sampled counts; the requests' prefill lengths
    and sampling parameters are device copies (refreshed only when a request
    is added); the drafts are scattered by one kernel and gathered only when
    read; and a step builds no attention metadata for the draft layers of a
    speculator that never reads it (`reads_target_draft_attn_metadata`).
    Read once, after the model state is built. False: the stock launches."""

    @property
    def step_prep_pdl(self) -> bool:
        """`fast_step_prep` on a device with programmatic dependent launch
        (checked once; read on every step)."""
        if not self.fast_step_prep:
            return False
        cached = self.__dict__.get("_step_prep_pdl")
        if cached is None:
            from vllm.platforms import current_platform

            cached = self.__dict__["_step_prep_pdl"] = (
                current_platform.is_arch_support_pdl()
            )
        return cached

    identity_logits_gather: bool = False
    """Whether the runner may sample the hidden states as a view when every
    query token is a logits row (decode with uniform drafts), instead of
    gathering them with the identity `logits_indices`. The values are the
    same; a state opts in only when nothing writes the sampled hidden states
    in place (e.g. a logits processor that scales its input as logits)."""

    def graph_output_buffers(self) -> dict[str, torch.Tensor]:
        """Persistent output buffers the captured graphs of this state write in
        place (name -> tensor): `"hidden_states"` and `"aux_hidden_states.<i>"`
        for aux output `i`. The CUDA-graph runner keeps them as its persistent
        outputs (each must hold every captured size's rows), so a captured step
        that wrote them needs no output copy. Empty: the stock output copies."""
        return {}

    def set_graph_output_sinks(self, sinks: dict[str, torch.Tensor]) -> bool:
        """Offer buffers the model's captured forward should write its outputs
        into, from a consumer of those outputs: `"aux_hidden_states"`, a
        `[rows, num_aux * hidden_size]` buffer whose column block `i` takes aux
        output `i` (e.g. the DFlash drafter's staged context rows). Returns
        whether the state took them (and then reports them through
        `graph_output_buffers`). False by default."""
        return False

    @abstractmethod
    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor | None:
        """Prepare the `inputs_embeds` tensor for the current forward pass."""
        raise NotImplementedError

    def dummy_inputs_embeds(
        self, num_tokens: int, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Pre-allocated inputs_embeds buffer for dummy runs.

        Holds the embeddings of `input_ids` when given; otherwise the contents
        are unused.
        """
        return None

    def execute_mm_encoder(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> None:
        """Run the multi-modal encoder and cache its outputs by `mm_hash`.

        The encode half of `get_mm_embeddings`, without the gather, for callers
        that run no language model.
        """
        mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(
            scheduled_encoder_inputs
        )
        if mm_kwargs:
            with self.encoder_runner.timed_encoder_operation(
                scheduled_encoder_inputs.keys()
            ):
                encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
            self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))

    def gather_mm_embeddings(
        self, input_batch: InputBatch, draft_lookahead: int = 0
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Gather cached multimodal embeddings."""
        return self.encoder_runner.gather_mm_embeddings(
            input_batch.req_ids,
            input_batch.num_tokens,
            input_batch.num_scheduled_tokens,
            input_batch.query_start_loc_np,
            input_batch.prefill_len_np,
            input_batch.num_computed_tokens_np,
            draft_lookahead=draft_lookahead,
        )

    @abstractmethod
    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        """Wrap or replace the default sampler.

        Called after model loading with the already-constructed base
        `Sampler`.  Return `None` to keep the defaults, or
        `(sampler, rejection_sampler | None)` to override.
        """
        return None

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project the sampled hidden states to the logits fed to the sampler."""
        return cast(Any, self.model).compute_logits(hidden_states)

    def dummy_sampler_run(self, sampler: Any, hidden_states: torch.Tensor) -> bool:
        """Run a model-specific sampler profiling pass.

        Return `True` to skip the default dummy sampler run.
        """
        return False

    num_new_sampled_tokens_per_step: int = 1
    """New tokens sampled on each decode step 
    (excluding accepted draft tokens, a.k.a num bonus tokens)."""
