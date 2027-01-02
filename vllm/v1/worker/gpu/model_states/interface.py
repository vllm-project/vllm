# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any, ClassVar, cast

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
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
from vllm.v1.worker.utils import AttentionGroup, StateGroupLayout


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

    positions_depend_on_encoder: bool = False
    """Whether the positions this state prepares depend on encoder outputs.
    Only the first PP stage runs the encoder, so later stages take the
    positions from it."""

    postprocess_writes_kv: bool = False
    """Whether `postprocess_state` writes to KV cache pages."""

    _state_group_layouts: tuple[StateGroupLayout, ...] = ()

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
    def state_group_layouts(self) -> tuple[StateGroupLayout, ...]:
        """The pages of each state group; empty for a model without one.

        The runner sets it once it binds a KV cache allocation, before
        `initialize_kv_cache` and `capture_cudagraphs`, and clears it when it
        releases that allocation (the profiling teardown, or shutdown); sleep
        and wake keep it. It stays unchanged for the allocation's life:
        `extend_kv_cache` rebinds the layers to views of the same pages, not
        the layout. Read it in those hooks and keep only what a graph needs,
        and do not retain a layout or its tensors past `clear_cudagraphs` or
        `shutdown`.

        A component's page count is `tensor.shape[0]`. It covers every block
        id the allocation can address and the scheduler assigns, which is the
        reservation capacity under the extensible KV cache, otherwise the
        allocated block count. A held request's page keeps its block id and
        address until the request's terminal finish, so a graph may reach it
        by block id at replay. Under the extensible KV cache core guarantees
        memory only behind block id 0 at capture (two blocks for a
        block-outermost layout, and a capture after wake follows a recommit)
        and other pages may have none, so a capture addresses only block id 0
        or memory the model owns, and takes held pages' block ids as per-step
        data.
        """
        return self._state_group_layouts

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

    def release_inner_cudagraphs(self) -> None:
        return None

    def prepare_execution_memory(self) -> None:
        """Allocate the long-lived working memory this state's steps keep.

        Called once, before the profiling forward pass and before any KV
        cache exists, so that memory profiling counts what it leaves
        allocated. Allocate only what is kept; do not capture CUDA graphs or
        enter memory pools here.
        """
        return None

    def needs_cudagraph_capture(self) -> bool:
        """Whether this state captures CUDA graphs in `capture_cudagraphs`.

        Answer from configuration alone: the runner can ask before any KV
        cache exists, and asks more than once. Return the same value on every
        call, and `False` on a platform where this state cannot capture.
        """
        return False

    def capture_cudagraphs(
        self,
        *,
        graph_pool: Any,
        stream: torch.cuda.Stream,
        profile_only: bool,
    ) -> None:
        """Capture the CUDA graphs this state runs outside the model's
        forward, into `graph_pool` and on `stream`.

        Called by `GPUModelRunner.capture_model` when
        `needs_cudagraph_capture()` returns `True`. `graph_pool` is valid only
        during the call. With `profile_only`, the capture is measured for the
        graph-memory estimate and then released through `clear_cudagraphs`.
        Finish every warm-up and replay this call started before returning or
        raising.

        This runs at the profiling, serving and after-wake captures, each
        against that allocation's `state_group_layouts`. A capture addresses
        only block id 0 or memory the model owns, because other pages may have
        no memory behind them until the runner extends the KV cache, and
        reaches a held request's page by its block id at replay, which then
        needs no recapture when the cache grows.
        """
        return None

    def clear_cudagraphs(self) -> None:
        """Release the graphs `capture_cudagraphs` captured and whatever else
        was kept from the KV cache they ran on. Must tolerate a state that
        captured nothing.

        Called by `GPUModelRunner.release_graphs`, and before the runner
        recaptures the graphs after a wake, when `needs_cudagraph_capture()`
        returns `True`.
        """
        return None

    def post_warmup(self) -> None:
        """Hook run at the end of the worker's warmup, after the stages that
        run the model and before the worker resets the random seed. After a
        capture the workspace is locked, so this must not enlarge it."""
        return None

    def shutdown(self) -> None:
        """Hook run when the runner shuts down, before it releases the KV
        cache. It must tolerate a state whose initialization did not
        complete."""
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

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        return None

    def take_failed_requests(self) -> set[str] | None:
        """Ids of the requests whose state this step could not advance; the
        runner asks once, after `postprocess_state`."""
        return None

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
            with (
                self.encoder_runner.timed_encoder_operation(
                    scheduled_encoder_inputs.keys()
                ),
                get_ec_transfer().time_encoder_forward()
                if has_ec_transfer()
                else nullcontext(),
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

    def full_graph_returns_outputs(self) -> bool:
        """Whether a FULL CUDA graph of the model returns its own output
        tensors, rather than copying them into buffers shared by all graphs."""
        return False

    def update_draft_decode_metadata(
        self, attn_groups: list[list[AttentionGroup]], attn_metadata: dict[str, Any]
    ) -> bool:
        """Refresh the draft's decode attention metadata of all `attn_groups`
        in place. False, with nothing done, to leave it to the groups' own
        `update_draft_decode_metadata`."""
        return False

    def prepare_draft_inputs(
        self, shared: dict[str, Any], groups: list[dict[str, Any]]
    ) -> bool:
        """Run `prepare_dflash_inputs(**shared, **group)` for every group of
        the DFlash draft's KV cache. False, with nothing done, to leave it to
        the speculator."""
        return False

    def draft_context_rows(self) -> torch.Tensor | None:
        """Rows of the last target forward that a draft model's context K/V
        needs, as row indices of the batch, or None for every row.

        A model that runs its last layers on a subset of the rows (DeepSeek-V4.1's
        decoder SWA bounded replay) leaves the other rows' hidden states
        uncomputed, and a sliding-window drafter whose window fits that subset
        reads no context K/V of the other rows."""
        return None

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

    def select_sample_hidden_states(
        self, hidden_states: torch.Tensor, input_batch: InputBatch
    ) -> torch.Tensor:
        """The rows of `hidden_states` that are projected to logits."""
        return hidden_states[input_batch.logits_indices]

    def take_draft_counts(
        self, input_batch: InputBatch
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(drafted, verified) draft tokens per request, when the custom sampler
        already counted them for this step."""
        return None

    def post_update_done(self, sampled_tokens: torch.Tensor) -> bool:
        """Whether the custom sampler already ran the runner's `post_update`
        for these sampled tokens."""
        return False

    def dummy_sampler_run(self, sampler: Any, hidden_states: torch.Tensor) -> bool:
        """Run a model-specific sampler profiling pass.

        Return `True` to skip the default dummy sampler run.
        """
        return False

    num_new_sampled_tokens_per_step: int = 1
    """New tokens sampled on each decode step 
    (excluding accepted draft tokens, a.k.a num bonus tokens)."""
