# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOTE: Coding style guide for this file:
This model runner is shared by all models: text and multimodal, generative
and embedding, public and private. As a result, this file must only contain
code that is common to every model. Model-specific behavior belongs in the
appropriate model-specific files.

In other words:
* Be paranoid about changing this file. It should remain stable.
* Be even more paranoid about adding new lines. It should remain minimal.

Even for shared features (for example, different parallelism modes), keep the
complexity out of this path. The less common the feature, the more it should be
hidden. Prefer utility functions defined elsewhere and call them from here,
instead of embedding feature-specific logic directly.
"""

import contextlib
import functools
import gc
import os
import sys
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphWrapper,
    is_breakable_cudagraph_enabled,
)
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat, CUDAGraphWrapper
from vllm.compilation.wrapper import (
    compile_model_with_stock_torch,
    remove_bytecode_hooks,
)
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.aux_output_connector.fields import FieldCaptureContext
from vllm.triton_utils import triton
from vllm.distributed.aux_output_connector.worker import (
    AuxOutputWorkerConnector,
    get_aux_output_connector,
)
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pp_group,
    single_pp_stage,
)
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.layers.mamba.checkpoint import (
    align_mamba_prefill_checkpoints,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.layers.quantization.online.lm_head import (
    refresh_quantized_lm_heads,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.model_loader.utils import (
    get_draft_load_config,
    log_layer_backends,
)
from vllm.model_executor.models.interfaces import requires_raw_input_tokens
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import (
    MultiModalBudget,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_utils import DeviceMemoryProfiler, format_gib
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    async_tensor_h2d,
    current_stream,
)
from vllm.v1.conf_compute_utils import install as install_conf_compute_copy_patches
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ECConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.watermarking import create_watermarker
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.watermarking.spec_decode import (
    create_sampler_watermarker,
    speculative_target_watermark_key,
)
from vllm.v1.worker.extensible_kv_cache import (
    ExtensibleKVCache,
    kv_cache_export_handle_types,
)
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu.async_utils import (
    AsyncOutput,
    AsyncPoolingOutput,
    StepTimingCollector,
    new_d2h_stream,
)
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    build_slot_mappings_by_layer,
    get_kv_cache_layer_configs,
    init_attn_backend,
    init_kv_cache,
    warn_if_kv_cache_dtype_recipe_unused,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import set_default_max_concurrency
from vllm.v1.worker.gpu.cp_utils import (
    check_attention_cp_compatibility,
    prepare_dcp_local_seq_lens,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    has_compiled_submodule,
    make_cudagraph_stats,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    profile_cudagraph_memory as _profile_cudagraph_memory,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu import drs as _drs_mod
from vllm.v1.worker.gpu.drs import DrsStep
from vllm.v1.worker.gpu.drs import tail_flag as drs_tail_flag
from vllm.v1.worker.gpu.drs import tail_engaged as drs_tail_engaged
from vllm.v1.worker.gpu.ec_connector import get_ec_connector
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.host_pinned_kv import alloc_registered_host_tensor
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    _np1_step_prep_kernel,
    np1_grid,
    np1_set,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    get_num_drafted_and_verified,
    post_update,
    post_update_num_computed_tokens,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
    set_dummy_context,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    create_lora_capture_hook,
    get_lora_capture_cases,
    get_num_active_loras_for_dispatch,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.sample.batch_shard import (
    BatchSharder,
    all_to_all_vocab_shards,
    batch_sharded_sampling_enabled,
    gather_sampler_output,
)
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.topk_topp_sampler import (
    maybe_reserve_topk_topp_workspace,
)
from vllm.v1.worker.gpu.shutdown import free_before_shutdown
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from vllm.v1.worker.gpu.spec_decode.draft_early_exit import DraftEarlyExit
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import (
    DraftTokensHandler,
    get_drafter_hidden_states,
)
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm.v1.worker.gpu.ubatch_utils import (
    UBatchRunner,
    UBatchState,
    maybe_build_ubatch_runner,
)
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import (
    KVBlockZeroer,
    clear_layer_kv_caches,
    copy_kv_cache_blocks_inplace,
    get_uniform_decode_token_count,
)
from vllm.v1.worker.workspace import lock_workspace, use_workspace_lane

from vllm.v1.worker.gpu import k31_ab as _k31_ab

_K31_R2D = "vllm.models.kimi_k3.nvidia.specialized_decode.runtime.r2d"
logger = init_logger(__name__)


def _drf_ctx_early() -> bool:
    """K31_DRF_CTX_EARLY (default 0), read per step through K31_AB."""
    from vllm.v1.worker.gpu import k31_ab

    return (k31_ab.env("K31_DRF_CTX_EARLY", "0") or "0").strip() not in ("", "0")


def _overlap_step_prep(fn):
    """K31_STEP_PREP_OVERLAP: `execute_model` from its start to `_join_step_prep`
    launches on a side stream, from the point where the previous step's draft layers
    are done with the buffers it writes."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not self._fork_step_prep():
            return fn(self, *args, **kwargs)
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._join_step_prep()  # the paths that run no forward

    return wrapper


def _env_int(name: str, default: int) -> int:
    import os

    try:
        return int(os.environ.get(name, str(default)) or default)
    except ValueError:
        return default


# K31_HP_DG (default 1 = on): skip the re-gather of the drafts that only
# set_draft_tokens' width reads (no structured outputs, no PP).
_SKIP_DRAFT_REGATHER = _env_int("K31_HP_DG", 1) > 0


class GPUModelRunner(LoRAModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self._k31_ring = None  # VLLM_K31_SWA_RING (set by initialize_kv_cache)
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self._draft_workspace_lane = int(
            self.speculative_config is not None
            and self.speculative_config.uses_separate_workspace_lane
        )
        # Early drafter context step (K31_SE2, a DFlash/DSpark speculator's
        # early_ctx_launch): it starts at the end of the target's lm_head, on a
        # side stream.
        self._early_ctx_pending: tuple | None = None
        self._early_ctx_hooked = False
        self._early_ctx_target_full = False
        self.jit_warmup_registry = JitWarmupRegistry(vllm_config)

        self.device = device
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # Lazily initialized in _init_kv_zero_meta() when the KV cache needs
        # zeroing (e.g. hybrid models with fp8 KV cache).
        self.kv_block_zeroer: KVBlockZeroer | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        masked = self.model_config.masked_token_ids
        self.masked_token_ids = (
            torch.tensor(masked, dtype=torch.int64, device=self.device)
            if masked
            else None
        )
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        self.output_copy_stream = new_d2h_stream(self.device)
        if current_platform.is_confidential_compute():
            install_conf_compute_copy_patches()

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank

        # Size the UVA buffer pools to the max number of concurrent in-flight
        # steps. Must run before any pooled buffer is constructed
        set_default_max_concurrency(vllm_config.max_concurrent_batches)

        # PP broadcast/recv helper. Runs the collective on a side stream.
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Dual batch overlap. Created in initialize_kv_cache(), once everything
        # it runs the microbatched forward with exists.
        self.ubatch_runner: UBatchRunner | None = None

        # Detect EP all2all peer faults to prevent emitting corrupted output.
        # Only meaningful for MoE + DP with an FT-capable all2all backend.
        self.check_ep_fault = False
        if self.dp_size > 1 and self.model_config.is_moe:
            self.check_ep_fault = get_ep_all2all_manager().support_fault_tolerance

        # Decode context parallelism.
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
        self.uses_inputs_embeds = (
            self.supports_mm_inputs or self.model_config.enable_prompt_embeds
        )
        self.encoder_cache = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()
        self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)

        self.num_speculative_steps = vllm_config.num_speculative_tokens
        num_prefill_lookahead = max(1, vllm_config.num_prefill_lookahead_tokens)
        use_dense_all_token_ids = (
            self.speculative_config is not None
            and self.speculative_config.speculator_config.prefer_dense_token_history
        )

        # General request states.
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
            num_prefill_lookahead=num_prefill_lookahead,
            use_dense_all_token_ids=use_dense_all_token_ids,
        )

        # Speculative decoding.
        self.speculator = None
        self.use_aux_hidden_state_outputs = False
        if self.speculative_config is not None:
            if self.is_last_pp_rank:
                self.speculator = init_speculator(
                    self.vllm_config, self.device, self.req_states
                )

            self.use_aux_hidden_state_outputs = (
                self.speculative_config.uses_aux_hidden_states
            )
        # The speculator's draft early exit state, if it stops drafting early.
        self.draft_early_exit: DraftEarlyExit | None = getattr(
            self.speculator, "early_exit", None
        )

        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(self.device)
        self._sg_flags: frozenset = frozenset()  # K31_SNAP flags (drs.sg_flags_for)

        # Built before memory profiling; block tables are attached at KV init.
        self.pcp_manager = pcp.maybe_build_pcp_manager(
            self.vllm_config,
            self.device,
            self.supports_mm_inputs,
            cls=self.pcp_manager_cls,
        )
        if self.speculator is not None:
            # The speculator must share PCP partitioning before profile_run,
            # which runs before the KV cache (and its block tables) exist.
            self.speculator.pcp_manager = self.pcp_manager

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        self.step_timing = StepTimingCollector()
        self.adaptive_verification: AdaptiveVerificationManager | None = None
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
        )
        self.fast_prefill: FastPrefillHelper | None = None
        if self.use_pp:
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                num_speculative_steps=self.num_speculative_steps,
                device=self.device,
            )

        # Samplers and decode_query_len created in load_model() after
        # model_state exists (num_new_sampled_tokens_per_step from ModelState).
        self.sampler: Sampler | None = None
        self.rejection_sampler: RejectionSampler | None = None
        self.batch_sharder: BatchSharder | None = None
        self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
        self.structured_outputs_worker: StructuredOutputsWorker | None = None
        self.cudagraph_manager: ModelCudaGraphManager | None = None

        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        self.lora_capture_cases = [0]
        if self.lora_config:
            self.lora_capture_cases = get_lora_capture_cases(
                self.lora_config, self.compilation_config
            )

        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)
        # The AuxOutput Connector owns R3 capture, copying, and storage.
        self.aux_output_connector: AuxOutputWorkerConnector | None = None

        set_offloader(create_offloader(self.vllm_config.offload_config))
        # K31_NP1 (default off): the next-step preparation in one launch.
        self._np1 = _Np1Runner() if _np1_env_mode() is not None else None
        # K31_DRS (default off; opt-in K31_DRS=1; DP = 1 and PP = 1 only): the device-resident decode
        # step (drs.py).
        self._drs = DrsStep.create(self)
        self._drs_pending: dict | None = None
        self._drs_capturing = False
        self._np1_last_tensors: dict | None = None
        # K31_STEP_PREP_OVERLAP: the side stream, the main stream while the
        # preparation is forked, and the last sampled batch (its tensors are used
        # after the fork point: kept until the next preparation has allocated).
        self._prep_overlap = envs.K31_STEP_PREP_OVERLAP and self.dp_size > 1
        self._prep_stream: torch.cuda.Stream | None = None
        self._prep_main: torch.cuda.Stream | None = None
        self._prep_last_batch: InputBatch | None = None

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len
        if self.speculator is not None:
            self.speculator.update_max_model_len(max_model_len)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # Do not rely on pooling_runner here, since this information is needed
            # on the first PP rank, while pooling_runner is only initialized
            # on the last PP rank.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        weights_allocation_context: AbstractContextManager | None = None,
        runtime_allocation_context: AbstractContextManager | None = None,
        **kwargs,
    ) -> None:
        time_before_load = time.perf_counter()
        if model is None and load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        weights_ctx = weights_allocation_context or nullcontext()
        with weights_ctx, DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info_once("Loading model from scratch...")

            # Capture warmup providers selected while constructing the model.
            with self.jit_warmup_registry.activate():
                self.model = model or model_loader.load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.vllm_config.model_config,
                )
            log_layer_backends(self.model, self.vllm_config.model_config)
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )

            if self.use_aux_hidden_state_outputs:
                assert self.speculative_config is not None
                set_eagle3_aux_hidden_state_layers(
                    self.model, self.speculative_config, self.use_pp
                )
                if self.pp_handler is not None:
                    self.pp_handler.configure_aux_hidden_state_relay(self.model)
            if isinstance(self.speculator, DraftModelSpeculator):
                with self.draft_context(), self.jit_warmup_registry.activate():
                    self.speculator.load_model(self.model)
                    assert self.speculative_config is not None
                    log_layer_backends(
                        self.speculator.model,
                        self.speculative_config.draft_model_config,
                    )
                    # The drafter never runs its MoE layers in this mode.
                    if not self.speculative_config.prefill_context_kv_only:
                        eplb_models_added = self.eplb.maybe_register_speculator(
                            self.speculator,
                            self.speculative_config,
                            load_dummy_weights,
                        )
                    self.speculator.free_unused_weights(self.model)
            # K31_EMBED_HOST (opt-in): the input embedding to Grace host memory, inside
            # this profiler window so model_memory_usage (and the KV budget) sees the
            # freed HBM. See vllm/models/kimi_k3/nvidia/embed_host.py.
            if os.environ.get("K31_EMBED_HOST", "0") not in ("", "0"):
                from vllm.models.kimi_k3.nvidia.embed_host import (
                    install as _k31_embed_host,
                )

                _k31_embed_host(self.model, getattr(self.speculator, "model", None))
        time_after_load = time.perf_counter()

        self.model_memory_usage = m.consumed_memory
        logger.info(
            "Model loading took %s GiB memory and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        runtime_ctx = runtime_allocation_context or nullcontext()
        with runtime_ctx:
            self._init_runtime_state(
                eplb_models_added=eplb_models_added,
                load_dummy_weights=load_dummy_weights,
            )

    def _init_runtime_state(
        self,
        *,
        eplb_models_added: bool,
        load_dummy_weights: bool,
    ) -> None:
        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )
        if self.pp_handler is not None:
            self.pp_handler.relay_positions = (
                self.model_state.positions_depend_on_encoder
            )

        self.decode_query_len = (
            self.vllm_config.num_spec_tokens_for_verification
            + self.model_state.num_new_sampled_tokens_per_step
        )

        draft_logits = (
            self.speculator.draft_logits
            if isinstance(self.speculator, DraftModelSpeculator)
            else None
        )
        if self.parallel_config.enable_batch_sharded_sampling:
            if batch_sharded_sampling_enabled(self.vllm_config, self.model):
                self.batch_sharder = BatchSharder(
                    max_num_reqs=self.max_num_reqs,
                    max_num_logits_per_req=self.decode_query_len,
                    device=self.device,
                    adaptive_verification_enabled=(
                        self.speculative_config is not None
                        and self.speculative_config.enable_adaptive_verification
                    ),
                    draft_logits=draft_logits,
                )
                logger.info("Batch-sharded sampling enabled.")
            else:
                logger.warning_once(
                    "Disabling batch-sharded sampling: %s does not implement "
                    "compute_logits_local",
                    type(self.model).__name__,
                )

        # Initialize samplers. Model states may override via custom_sampler().
        config_processors = self.model_config.logits_processors or ()
        custom_logits_processors = build_custom_logits_processors(
            self.vllm_config, self.req_states, self.is_pooling_model, config_processors
        )
        if self.is_last_pp_rank and not self.is_pooling_model:
            # Speculative verification and seeded sampling use native top-k/top-p
            # masking even when target-only sampling uses FlashInfer's fused sampler.
            if current_platform.is_rocm() or current_platform.is_cuda():
                from vllm.v1.worker.gpu.sample.topk_topp_sampler import (
                    register_top_k_top_p_warmups,
                )

                with self.jit_warmup_registry.activate():
                    register_top_k_top_p_warmups()

            sampler_kwargs: dict[str, Any] = {
                "vllm_config": self.vllm_config,
                "max_num_reqs": self.max_num_reqs,
                "vocab_size": self.vocab_size,
                "device": self.device,
                "req_states": self.req_states,
                "logprobs_mode": self.model_config.logprobs_mode,
                "num_speculative_tokens": self.decode_query_len,
                "use_fp64_gumbel": self.model_config.use_fp64_gumbel,
                "enable_trace_replay": self.model_config.enable_trace_replay,
                "return_sampling_mask": self.model_config.return_sampling_mask,
                "custom_logits_processors": custom_logits_processors,
            }
            if self.vllm_config.watermark_config is None:
                self.sampler = Sampler(**sampler_kwargs)
            else:
                wm_config = self.vllm_config.watermark_config
                watermarker = create_watermarker(wm_config)
                if self.speculative_config is not None:
                    watermarker = create_sampler_watermarker(
                        watermarker, self.speculative_config.draft_sample_method
                    )
                self.sampler = GPUWatermarkSampler(
                    watermarker,
                    deduplicate_contexts=wm_config.deduplicate_contexts,
                    deduplicate_contexts_max_history=(
                        wm_config.deduplicate_contexts_max_history
                    ),
                    **sampler_kwargs,
                )
            custom = self.model_state.custom_sampler(self.sampler)

            if custom:
                assert draft_logits is None or draft_logits.row_mapping is None, (
                    "A custom rejection sampler cannot read batch-sharded draft logits"
                )
                self.vllm_config._check_supports_watermarking(custom_sampler=True)
                self.sampler, self.rejection_sampler = custom
            elif self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                    watermark_key=speculative_target_watermark_key(
                        self.vllm_config.watermark_config
                    ),
                )
            self.prompt_logprobs_worker = PromptLogprobsWorker(
                self.max_num_reqs,
                self.device,
                logprobs_mode=self.model_config.logprobs_mode,
            )
            self.structured_outputs_worker = StructuredOutputsWorker(
                vocab_size=self.vocab_size, mask_stride=self.decode_query_len
            )

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)
        eplb_models_added |= self.eplb.maybe_register_model(
            self.model, self.model_config
        )
        self.eplb.maybe_start_async_loop(eplb_models_added, load_dummy_weights)

        if not self.is_first_pp_rank:
            # For non-first PP ranks, create intermediate tensors sized
            # for the max capture size so they can be sliced per batch.
            # Save as persistent member so runtime can copy received data
            # into the same addresses that the CUDA graphs captured.
            assert self.pp_handler is not None
            self.intermediate_tensors = self.pp_handler.allocate_intermediate_tensors(
                self.model,
                self.model_config.dtype,
                self.max_num_tokens,
                self.model_config.mrope_num_dims,
            )

        get_offloader().post_init()

        if self.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
            compile_model_with_stock_torch(self.model, self.vllm_config)

    @property
    def dp_size(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_size

    @property
    def dp_rank(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_rank

    def get_model(self) -> nn.Module:
        return self.model

    def get_draft_model(self) -> nn.Module | None:
        speculator = self.speculator
        if not isinstance(speculator, DraftModelSpeculator):
            return None
        return speculator.model

    @contextmanager
    def draft_context(self) -> Generator[None]:
        """Build and run the draft model in its own workspace lane and as the
        only pipeline stage: it runs whole on the last PP rank."""
        with use_workspace_lane(self._draft_workspace_lane), single_pp_stage():
            yield

    def on_target_weights_replaced(self) -> None:
        # Called whenever the target's weights are replaced (reload, weight
        # transfer), so draft weights derived from them must follow.
        draft_model = self.get_draft_model()
        if draft_model is not None:
            with set_current_vllm_config(self.vllm_config):
                refresh_quantized_lm_heads(draft_model)
                # Drafts that precompute weights from the target's (e.g. a
                # folded LM head) re-derive them in place.
                refresh = getattr(draft_model, "refresh_derived_weights", None)
                if refresh is not None:
                    refresh()

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload weights in place."""
        state = getattr(self, "model_state", None)
        language = getattr(state, "language_model", None)
        runtime = getattr(language, "specialized_decode", None)
        hybrid = getattr(runtime, "hybrid", None)
        modules = getattr(hybrid, "tpmoe", None)
        if modules and getattr(modules.get(1), "owner_gp", None) is not None:
            # GenPhase captures independently packed weights and routing tables.
            raise RuntimeError("Restart the decode worker to replace GenPhase weights")
        refresh = None
        stem_cache = getattr(runtime, "stem_cache", None)
        if stem_cache is not None:
            prepare = getattr(
                getattr(state, "recoverssm", None), "prepare_weight_reload", None
            )
            refresh = prepare(self, runtime) if prepare is not None else None
            if self.execute_model_state is not None:
                raise RuntimeError("Cannot reload weights between forward and sampling")
            stem_cache.invalidate()
        vllm_config = self.vllm_config
        model = self.get_model()
        spec = vllm_config.speculative_config
        draft_config = spec.draft_model_config if spec is not None else None
        # Reload an in-checkpoint draft (e.g. MTP) before the target so the
        # target wins on shared tensors, matching cold start.
        if (
            weights_iterator is None
            and (draft_model := self.get_draft_model()) is not None
            and spec is not None
            and not spec.prefill_context_kv_only
            and draft_config is not None
            and draft_config is not vllm_config.model_config
            and draft_config.model == vllm_config.model_config.model
        ):
            draft_vllm_config = spec.apply_draft_overrides(vllm_config)
            with self.draft_context(), set_current_vllm_config(draft_vllm_config):
                reload_weights(
                    draft_vllm_config,
                    draft_model,
                    None,
                    weights_path,
                    is_checkpoint_format,
                    model_config=draft_config,
                    load_config=get_draft_load_config(draft_vllm_config),
                )
        reload_weights(
            vllm_config, model, weights_iterator, weights_path, is_checkpoint_format
        )
        self.on_target_weights_replaced()
        self.reset_encoder_cache()
        self.reset_mm_cache()
        if refresh is not None:
            refresh()
        # Nested model hooks can run more than once. Only restore the fast
        # graph after the entire in-place update has completed successfully.
        if stem_cache is not None:
            stem_cache.refresh(runtime)

    @functools.cached_property
    def main_stream(self) -> torch.cuda.Stream:
        return current_stream()

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        encoder_runner = getattr(self.model_state, "encoder_runner", None)
        return encoder_runner.get_encoder_timing_stats() if encoder_runner else {}

    def get_kv_cache_layer_configs(self):
        warn_if_kv_cache_dtype_recipe_unused(self.vllm_config)
        configs = get_kv_cache_layer_configs(self.vllm_config)
        # A draft running at DCP=1 under a DCP target keeps a replicated cache.
        if (
            isinstance(self.speculator, DraftModelSpeculator)
            and self.speculator.dcp_size == 1
            and self.dcp_size > 1
        ):
            for name in self.speculator.draft_attn_layer_names & configs.keys():
                config = configs[name]
                configs[name] = replace(
                    config, spec=replace(config.spec, dcp_sharded=False)
                )
        return configs

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
        extensible: bool = False,
    ) -> None:
        """Initialize the KV cache and everything that depends on its layout.

        With `extensible=True`, num_blocks is a capacity: address space is
        reserved for it but only the null block is committed before capture.
        """
        # GPUWorker finalizes the PD interleave before KV cache initialization.
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        np1 = getattr(self, "_np1", None)
        if np1 is not None:
            np1.layout, np1.layout_failed = None, False
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self.extensible_kv_cache: ExtensibleKVCache | None = None
        if extensible:
            self.extensible_kv_cache = ExtensibleKVCache(
                kv_cache_config,
                self.device,
                self.cache_config.get_resolved_kv_cache_layout(),
                export_handle_types=kv_cache_export_handle_types(self.vllm_config),
            )

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            # Cross-attention block tables need to index encoder tokens, which
            # can exceed the decoder's max_model_len.
            block_table_max_model_len = max(
                block_table_max_model_len,
                self.scheduler_config.max_num_encoder_input_tokens,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        kv_cache_groups = kv_cache_config.kv_cache_groups
        max_num_blocks_per_group = [
            g.block_table_width(self.vllm_config, block_table_max_model_len)
            for g in kv_cache_groups
        ]

        target_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            # Adaptive verification validates target attention separately.
            target_attn_layer_names = {
                layer_name
                for group in self.kv_cache_config.kv_cache_groups
                for layer_name in group.layer_names
            } - self.speculator.draft_attn_layer_names
        draft_attn_layer_names = None
        no_attn_metadata_layer_names: set[str] = set()
        if isinstance(self.speculator, DraftModelSpeculator):
            draft_attn_layer_names = self.speculator.draft_attn_layer_names
            if self.speculator.speculative_config.prefill_context_kv_only:
                no_attn_metadata_layer_names = draft_attn_layer_names
        # Metadata builders select attention kernels that need JIT warmup.
        with self.jit_warmup_registry.activate():
            (
                self.attn_groups,
                attn_cg_support,
                self.kernel_block_sizes,
            ) = init_attn_backend(
                self.kv_cache_config,
                self.vllm_config,
                self.device,
                draft_layer_names=draft_attn_layer_names,
                no_attn_metadata_layer_names=no_attn_metadata_layer_names,
            )
        additional_attn_cg_support = self.model_state.get_additional_cg_support()
        attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
        # The speculator clears the flag at load time when the checkpoint has
        # no confidence head, so it holds the effective value.
        self.adaptive_verification = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=getattr(
                self.speculator, "enable_adaptive_verification", False
            ),
            attn_groups=self.attn_groups,
            req_states=self.req_states,
            query_start_loc=self.input_buffers.query_start_loc,
            num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            max_total_logits=get_max_chunk_logits(self.vocab_size),
            vllm_config=self.vllm_config,
            target_layer_names=target_attn_layer_names,
            additional_attn_cg_support=additional_attn_cg_support,
            copy_admitted_drafts_to_host=self.batch_sharder is not None,
        )
        if self.adaptive_verification is not None and self.draft_early_exit is not None:
            self.adaptive_verification.enable_draft_early_exit(self.draft_early_exit)

        # VLLM_K31_SWA_RING (opt-in): the drafter's sliding-window
        # groups address a decode-local ring (block size R, row = ring slot).
        from vllm.v1.worker.gpu import k31_swa_ring

        self._k31_ring = k31_swa_ring.setup(self, kv_cache_config)
        block_sizes = [g.block_size for g in kv_cache_groups]
        if self._k31_ring is not None:
            k31_swa_ring.check_attn_groups(self._k31_ring, self.attn_groups)
            for gid in self._k31_ring.groups:
                block_sizes[gid] = self._k31_ring.R
                max_num_blocks_per_group[gid] = k31_swa_ring.block_table_width(
                    self._k31_ring,
                    gid,
                    block_table_max_model_len,
                    kv_cache_groups[gid].manager_cls.block_table_token_alignment,
                )
        self.block_tables = BlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            slot_mapping_enabled=[g.uses_slot_mapping for g in kv_cache_groups],
            dcp_sharded=[g.dcp_sharded for g in kv_cache_groups],
            sliding_window_reach=[g.sliding_window_reach for g in kv_cache_groups],
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
        )
        if self.pcp_manager is not None:
            self.pcp_manager.set_block_tables(self.block_tables)
        self.ubatch_runner = maybe_build_ubatch_runner(
            self.vllm_config,
            self.device,
            self.model_state,
            self.attn_groups,
            self.kv_cache_config,
            self.max_num_reqs,
        )
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
        )
        piecewise_capture_available = bool(
            is_breakable_cudagraph_enabled(self.vllm_config.compilation_config)
            or has_compiled_submodule(self.model)
        )
        if self.adaptive_verification is not None:
            self.compilation_config.cudagraph_mode = resolve_adaptive_cudagraph_mode(
                self.compilation_config.cudagraph_mode,
                piecewise_capture_available=piecewise_capture_available,
            )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.decode_query_len,
            kv_cache_config=self.kv_cache_config,
            max_num_reqs=self.max_num_reqs,
            is_profiling=is_profiling,
            piecewise_capture_available=piecewise_capture_available,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(
                self.decode_query_len
            ),
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
        )
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
                self.cudagraph_manager, self.max_num_tokens
            )
        check_attention_cp_compatibility(self.vllm_config, target_attn_layer_names)
        if isinstance(self.speculator, DraftModelSpeculator):
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
                self.kernel_block_sizes,
            )
        if self._k31_ring is not None:
            # VLLM_K31_SWA_RING: the ring groups' metadata builders page by R.
            for groups in self.attn_groups + getattr(self.speculator, "attn_groups", []):
                for group in groups:
                    if group.kv_cache_group_id not in self._k31_ring.groups:
                        continue
                    for builder in group.metadata_builders:
                        if hasattr(builder, "block_size"):
                            builder.block_size = self._k31_ring.R
        if self.speculator is not None:
            # After set_attn, so the speculator can size its cudagraph mode
            # to its own attention support.
            self.speculator.init_cudagraph_manager(cudagraph_mode)

        allocate_fn: Callable[[int], torch.Tensor] | None = None
        if self.extensible_kv_cache is not None:
            allocate_fn = self.extensible_kv_cache.allocate
        elif self.cache_config.kv_cache_host_pinned:
            allocate_fn = alloc_registered_host_tensor

        # Capture warmup providers that depend on allocated KV-cache strides.
        with self.jit_warmup_registry.activate():
            kv_caches_dict = init_kv_cache(
                self.compilation_config.static_forward_context,
                self.kv_cache_config,
                self.device,
                self.kernel_block_sizes,
                self.vllm_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
                block_tables=self.block_tables,
                # Draft groups build their own metadata, so they map the views too.
                attn_groups=(
                    g
                    for groups in self.attn_groups
                    + getattr(self.speculator, "attn_groups", [])
                    for g in groups
                ),
                allocate=allocate_fn,
            )
        self.kv_caches = [
            cache for cache in kv_caches_dict.values() if cache.device == self.device
        ]
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
        if self._k31_ring is not None:
            # VLLM_K31_SWA_RING: kernel_block_stride is known only after the KV
            # bind, and the speculator's groups only after set_attn.
            from vllm.v1.worker.gpu import k31_swa_ring

            k31_swa_ring.check_attn_groups(
                self._k31_ring,
                self.attn_groups + getattr(self.speculator, "attn_groups", []),
            )

        if is_profiling:
            self.kv_connector = NO_OP_KV_CONNECTOR
        else:
            self.kv_caches_by_layer = kv_caches_dict
            self.kv_connector = get_kv_connector(
                self.vllm_config,
                self.kv_cache_config,
                kv_caches_dict,
                self.output_copy_stream,
            )

            # AuxOutput connector requires resolved kv_cache_config.
            if self.vllm_config.aux_output_config.enabled:
                if self.aux_output_connector is None:
                    self.aux_output_connector = get_aux_output_connector(
                        self.model, self.vllm_config
                    )
                self.aux_output_connector.initialize_output_storage(kv_cache_config)

    def _init_kv_zero_meta(self) -> None:
        """Build KV-block zeroing metadata; invoked from gpu_worker."""
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            attn_groups_iter=(g for groups in self.attn_groups for g in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        skip_eplb: bool = False,
        is_profile: bool = False,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
        num_active_loras: int | None = None,
        allow_skip_drafts: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )

        # Create a dummy scheduler output. Standalone AR speculation adds
        # one correction slot per request during prefill. The scheduler
        # accounts for these slots, while dummy runs bypass the scheduler.
        # Adjust the dummy token count only when the expanded draft batch
        # would exceed the token budget.
        num_reqs = min(num_tokens, self.max_num_reqs)
        if uniform_decode:
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
        elif self.speculator is not None:
            assert self.speculative_config is not None
            draft_slots = self.speculative_config.max_num_new_slots_for_drafting
            # Every request needs its query tokens plus its draft slots.
            tokens_per_req = self.speculator.num_query_per_req + draft_slots
            num_reqs = min(num_reqs, self.max_num_tokens // tokens_per_req)
            num_tokens = min(num_tokens, self.max_num_tokens - num_reqs * draft_slots)
        # The block tables only fit max_model_len tokens per request, but
        # max_num_batched_tokens can exceed num_reqs * max_model_len (e.g.
        # after auto-fit lowers max_model_len).
        num_tokens = min(num_tokens, num_reqs * self.max_model_len)

        assert num_tokens <= self.max_num_tokens, (
            f"Dummy run with {num_tokens} tokens exceeds max_num_batched_tokens "
            f"({self.max_num_tokens})"
        )

        # Distribute the remainder evenly so no dummy request exceeds
        # ceil(num_tokens / num_reqs) <= max_model_len tokens.

        num_tokens_per_request = [
            num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs)
            for i in range(num_reqs)
        ]

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens
        dummy_scheduler_output.num_spec_tokens_to_schedule = self.num_speculative_steps
        dummy_scheduler_output.skip_drafts = allow_skip_drafts

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        if num_active_loras is None:
            num_active_loras = (
                self.lora_config.max_loras if self.lora_config is not None else 0
            )
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens=np.array(num_tokens_per_request, dtype=np.int32),
            num_sampled_tokens=None,
            remove_lora=True,
            num_active_loras=num_active_loras,
        ):
            # Execute the model.
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                randomize_inputs=randomize_inputs,
            )
        self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        self.execute_model_state = None

        self.step_timing.forward_end()

        # A partitioned profile ran only this rank's token shard, so restore the
        # global extent before sampling and drafting, like a real step.
        draft_hidden_states = hidden_states
        if (
            self.pcp_manager is not None
            and input_batch.pcp is not None
            and input_batch.pcp.global_num_tokens is not None
            and hidden_states is not None
        ):
            hidden_states, aux_hidden_states, input_batch = (
                self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
            )

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            self.step_timing.drafter_start()
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                all_false = torch.zeros(
                    input_batch.num_tokens, dtype=torch.bool, device="cpu"
                )
                mm_inputs = [], all_false

            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(
                    self.sampler, input_batch.idx_mapping
                )
            with self.draft_context():
                self.speculator.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings_by_layer,
                    last_hidden_states=spec_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=torch.ones(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    num_rejected=torch.zeros(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    last_sampled=self.req_states.last_sampled_tokens,
                    next_prefill_tokens=self.req_states.next_prefill_tokens,
                    temperature=self.sampler.sampling_states.draft_temperature.gpu,
                    seeds=self.sampler.sampling_states.seeds.gpu,
                    dp_sync_state=dp_sync_state,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                    num_speculative_tokens=num_spec_tokens,
                )
            self.step_timing.drafter_end()

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.sampler is not None
        if self.model_state.dummy_sampler_run(self.sampler, hidden_states):
            return
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        maybe_reserve_topk_topp_workspace(
            self.vllm_config, logits.device, logits.shape[-1]
        )
        dummy_input_batch = InputBatch.make_dummy(
            num_reqs, num_reqs, self.input_buffers
        )

        # Default pass: compiles the kernels the first real step uses (logits in
        # the model dtype, no per-request processing).
        self.sampler(logits, dummy_input_batch)
        if current_platform.is_cpu():
            # The CPU worker sizes the KV cache from process RSS, which would
            # keep the extra pass's buffers, and has no warmup OOM to prevent.
            return
        # Warmup-param pass: warmup_kernels (run after the KV cache is sized)
        # pays for the fp32 logits pipeline, so the profiled peak must too.
        warmup_params = SamplingParams.for_sampler_warmup()
        for req_idx in range(num_reqs):
            self.sampler.add_request(req_idx, warmup_params)
        self.sampler.apply_staged_writes()
        self.sampler(logits, dummy_input_batch)

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    @torch.inference_mode()
    def profile_run(self, randomize_inputs: bool = False) -> None:
        if self.vllm_config.aux_output_config.enabled:
            self.aux_output_connector = get_aux_output_connector(
                self.model, self.vllm_config
            )
        if self.supports_mm_inputs and self.is_first_pp_rank:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                mm_budget = MultiModalBudget(
                    self.vllm_config, self.mm_registry, enable_cache=False
                )
                dummy_mm_inputs = mm_budget.get_dummy_encoder_profile_inputs()
                self.model_state.encoder_runner.profile_encoder_cache(
                    dummy_mm_inputs, mm_budget
                )

        # IDX-DX slabs are allocated here, inside the memory profile and before the
        # KV cache / P GPUSEG segment take the free HBM (k31_idx_rs.prealloc; collective over
        # the DP group, every rank of which runs profile_run).
        if self.dp_size > 1:
            from vllm.v1.attention.ops import k31_idx_rs as _k31_idx_rs

            if _k31_idx_rs.ENV_SET:
                _k31_idx_rs.prealloc(self.max_model_len, self.max_num_tokens)

        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens,
            skip_attn=True,
            is_profile=True,
            randomize_inputs=randomize_inputs,
        )

        # Only run sampler/pooler on last PP rank (non-last ranks return None).
        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                self._dummy_pooler_run(hidden_states)

        torch.accelerator.synchronize()
        del hidden_states, sample_hidden_states
        self.reset_encoder_cache()
        gc.collect()

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        if self.pooling_runner is not None:
            self.pooling_runner.clear()
        self.ec_connector.reset()

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        if self.pooling_runner is not None:
            self.pooling_runner.release_late_interaction_query_cache(query_keys)

    @torch.inference_mode()
    def profile_cudagraph_memory(self) -> int:
        """Estimate the GPU memory required to capture CUDA graphs."""
        if self.cache_config.enable_extensible_kv_cache:
            # The extensible KV cache measures the capture footprint after warmup.
            return 0
        # Runs before the KV cache exists, outside compile_or_warm_up_model.
        with self.eplb.suppress():
            return _profile_cudagraph_memory(self)

    def needs_cudagraph_capture(self) -> bool:
        """Whether capture_model() has any CUDA graphs left to capture."""
        return (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        ) or (
            self.cudagraph_manager is not None
            and self.cudagraph_manager.needs_capture()
        )

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        assert self.cudagraph_manager is not None
        capture_encoder = (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        )
        capture_decoder = self.cudagraph_manager.needs_capture()
        if not capture_encoder and not capture_decoder:
            logger.warning(
                "Skipping encoder and decoder CUDA graph capture. To enable "
                "encoder capture, ensure `cudagraph_mm_encoder` is enabled; "
                "to enable decoder capture, ensure `cudagraph_mode` is not `NONE`."
            )
            return 0

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()
        with freeze_gc_for_cudagraph_capture():
            torch.accelerator.empty_cache()
            start_free_gpu_memory = torch.accelerator.get_memory_info()[0]

            with self.maybe_setup_dummy_loras(self.lora_config):
                if capture_encoder:
                    self.model_state.encoder_runner.capture()

                if capture_decoder:
                    input_buffers = self.input_buffers
                    if self.pcp_manager is not None:
                        input_buffers = self.pcp_manager.input_buffers
                    self.cudagraph_manager.capture(
                        self.model,
                        self.model_state,
                        input_buffers,
                        self.intermediate_tensors,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        pcp_manager=self.pcp_manager,
                        use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
                        lora_capture_hook=create_lora_capture_hook(
                            self.lora_config, self
                        ),
                        pp_handler=self.pp_handler,
                    )
                    self.model_state.capture_inner_cudagraphs(
                        input_buffers,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        self.cudagraph_manager.capture_stream,
                    )
                    if (
                        not profile_only
                        and self.dp_size in (4, 6, 8)
                        and self.dcp_size == 8
                        and getattr(self.speculator, "_markov_publisher", None)
                        is not None
                    ):
                        from .spec_decode.k31_peer import adapter

                        adapter.prepare(self)
                    if self.speculator is not None:
                        owner = getattr(self.speculator, "_k31_owners", None)
                        if owner is not None:
                            owner.capturing = not profile_only
                        try:
                            with self.draft_context():
                                self.speculator.capture()
                        finally:
                            if owner is not None:
                                owner.capturing = False
                    if self.adaptive_verification is not None and not profile_only:
                        self.profile_adaptive_verification()
                        # Release the profiling runs' activations, or the
                        # allocator cache is counted as graph memory below.
                        torch.accelerator.empty_cache()
                    self.kv_connector.reset_capture_state()

            # Warmup activations stay cached on the capture streams, which
            # nothing allocates from after capture; release them.
            torch.accelerator.empty_cache()
            end_free_gpu_memory = torch.accelerator.get_memory_info()[0]

        if not profile_only:
            # Lock workspace to prevent resizing during execution. A resize after
            # capture frees the static cuda graph buffer.
            lock_workspace()

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    @torch.inference_mode()
    def profile_adaptive_verification(self) -> None:
        """Seed adaptive verification's cost curves from timed dummy runs, which
        read KV context from the committed blocks."""
        assert self.adaptive_verification is not None
        assert self.cudagraph_manager is not None
        with self.step_timing.collect() as timings:
            for batch in self.adaptive_verification.batches_to_profile(
                self.cudagraph_manager.captured_token_counts()
            ):
                self._dummy_run(**batch, skip_eplb=True)
        self.adaptive_verification.set_initial_cost_curves(timings)

    def _remove_request(self, req_id: str) -> bool:
        # Call model_state.remove_request *before* req_states.remove_request
        # so the model_state can still look up the slot index.
        self.model_state.remove_request(req_id)
        self.draft_tokens_handler.discard(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        if self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        if self.pooling_runner is not None:
            # Preempted docs keep their query-use reservation until rescheduled.
            self.pooling_runner.on_requests_finished(finished_req_ids)
        if self.speculator is not None and finished_req_ids:
            self.speculator.on_requests_finished(finished_req_ids)
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        # Sorted so every TP rank frees request slots in the same order.
        # Features like batch-sharded sampling derive rank request ownership
        # from the slot index.
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(self, has_forward: bool = True):
        # For non-last PP ranks, update decode requests with sampler output from
        # the prior step in which they were scheduled (pp_size steps ago).
        if self.pp_handler is not None:
            outputs = self.pp_handler.get_prev_sampled_outputs(has_forward)
            if outputs is not None:
                self.postprocess_sampled(**outputs)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id

            # Streaming input update: request already exists from a prior
            # chunk. Remove old state so it can be cleanly re-added below
            # with the updated prompt_token_ids and mm_features.
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )
            req_index = self.req_states.req_id_to_index[req_id]
            if self.adaptive_verification is not None:
                self.adaptive_verification.add_request(req_index)
            if self.speculator is not None:
                self.speculator.add_request(req_index, new_req_data)

            if self.pooling_runner is not None:
                assert new_req_data.pooling_params is not None
                self.pooling_runner.add_request(
                    req_id,
                    req_index,
                    new_req_data.pooling_params,
                    new_req_data.prompt_token_ids,
                )

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            self.model_state.add_request(req_index, new_req_data)
            mrope_position_delta = self.model_state.get_mrope_position_delta(req_index)
            if mrope_position_delta is not None:
                self.kv_connector.record_mrope_position_delta(
                    req_id, mrope_position_delta
                )
            block_ids = new_req_data.packed_block_ids
            if self._k31_ring is not None:
                # VLLM_K31_SWA_RING: the drafter groups' row is the ring slot.
                block_ids = self._k31_ring.on_new_request(
                    req_index, new_req_data.num_computed_tokens, block_ids
                )
            self.block_tables.append_block_ids(req_index, block_ids, overwrite=True)
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(req_index, new_req_data.sampling_params)
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, new_req_data.sampling_params
                )

        if scheduler_output.scheduled_new_reqs:
            self.req_states.apply_staged_writes()
            self.model_state.apply_staged_writes()
            if self.sampler is not None:
                self.sampler.apply_staged_writes()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        for req_id, num_computed_tokens, req_new_block_ids in zip(
            reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            if self._k31_ring is not None:
                req_new_block_ids = self._k31_ring.filter_cached(req_new_block_ids)
            if req_new_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )

        # Update CPU num_computed_prefill_tokens.
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

        # Zero GPU memory for freshly allocated cache blocks to prevent
        # stale NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)

        # Apply copy-on-write block copies for partial prefix-cache hits, after
        # zeroing new blocks and before the forward pass reads them.
        if scheduler_output.kv_cache_block_copies:
            copy_kv_cache_blocks_inplace(
                self.kv_caches,
                self.kv_cache_config.num_blocks,
                scheduler_output.kv_cache_block_copies,
            )

        # VLLM_K31_SWA_RING: drafter windows of requests entering the batch move
        # from their staging blocks into their rings before this step's forward.
        if self._k31_ring is not None:
            if scheduler_output.has_sync_kv_loads and self._k31_ring.has_pending():
                # A same-step (sync) KV load lands after these copies: the ring
                # expects async loads (as the M3 R2 decode's store / NIXL).
                logger.warning_once(
                    "VLLM_K31_SWA_RING with sync KV loads: a drafter window copied "
                    "before its load lands; use async KV loads on ring pools"
                )
            self._k31_ring.run_copies(self.kv_caches_by_layer)

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple["BatchReqState | None", int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, decode_graph_eligible=True
            )

        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(
            num_tokens_per_req, draft_tokens, self.decode_query_len
        )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
        max_seq_len_np = None
        if self.use_pp and has_prefill:
            # consumed by the PP `compute_need_sampled_mask` for batches with prefill.
            max_seq_len_np = self.req_states.max_seq_len[idx_mapping_np]

        num_draft_tokens_np = None
        if draft_tokens:
            num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
            num_draft_tokens_np = np.fromiter(
                num_drafts_iter, dtype=np.int32, count=num_reqs
            )
            if self.adaptive_verification is not None:
                num_toks = self.adaptive_verification.get_num_tokens(
                    num_scheduled_tokens, num_draft_tokens_np, idx_mapping_np
                )

        prefill_runs_as_decode_np = None
        decode_graph_eligible = not has_prefill
        if has_prefill and self.pcp_manager is None:
            # One new prompt token over existing context (possibly padded with
            # placeholder drafts) runs as a decode. PCP partitions prefill rows.
            num_new_tokens = num_scheduled_tokens
            if num_draft_tokens_np is not None:
                num_new_tokens = num_new_tokens - num_draft_tokens_np
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
            decode_graph_eligible = bool(
                (prefill_runs_as_decode_np | ~is_prefilling_np).all()
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            num_draft_tokens_np=num_draft_tokens_np,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0
        is_padding = self.input_buffers.is_padding[:num_tokens_after_padding]
        if envs.VLLM_MOE_SKIP_PADDING:
            is_padding[:num_tokens].fill_(False)
            is_padding[num_tokens:].fill_(True)

        req_ids = batch_req_state.req_ids
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = async_tensor_h2d(
            idx_mapping_np, device=self.device, dtype=torch.int64
        )
        num_reqs = len(req_ids)

        # Get the number of draft tokens for each request.
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_draft_tokens_per_req = None
        if not draft_tokens and self.model_state.num_new_sampled_tokens_per_step == 1:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
            cu_num_logits = torch.arange(
                num_reqs + 1, device=self.device, dtype=torch.int32
            )
            expanded_idx_mapping = idx_mapping
            expanded_local_pos = torch.zeros(
                num_reqs, dtype=torch.int32, device=self.device
            )
        else:
            num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            # combine_sampled_and_draft_tokens places a request's logits rows
            # at [query_end - num_logits, query_end). Fewer query rows than
            # that would silently select the preceding request's hidden states.
            assert (num_scheduled_tokens_np >= num_logits).all()
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            cu_num_logits = async_tensor_h2d(cu_num_logits_np, device=self.device)

        # The general branch also serves a no-draft batch with k != 1, and
        # compact_batch's budget is only primed when drafts are scheduled.
        adaptive_verification = self.adaptive_verification if draft_tokens else None
        num_scheduled_tokens_upper_bound = num_scheduled_tokens_np
        num_admitted_draft_tokens = None
        if adaptive_verification is not None:
            # num_scheduled_tokens represents the draft budget evenly distributed across
            # all verification requests, `reallocate_drafts` will unevenly assign the
            # draft budget to requests on the GPU side only.
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )

        # Get query_start_loc.
        # num_reqs_padded is None for PIECEWISE graphs (no request padding needed)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
        # Pad for full CUDA graph mode.
        # Some attention backends like FA3 require query_start_loc to be non-decreasing.
        query_start_loc_np[num_reqs + 1 :] = num_tokens
        query_start_loc = self.input_buffers.query_start_loc
        async_tensor_h2d(query_start_loc_np, out=query_start_loc)
        if adaptive_verification is not None:
            (
                cu_num_logits,
                query_start_loc,
                total_num_draft_tokens,
                num_admitted_draft_tokens,
            ) = adaptive_verification.reallocate_drafts(idx_mapping)
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
        if num_draft_tokens_per_req is not None:
            expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                idx_mapping, total_num_logits, cu_num_logits, self.decode_query_len
            )
        query_start_loc_np = query_start_loc_np[: num_reqs_padded + 1]
        query_start_loc = query_start_loc[: num_reqs_padded + 1]

        # Get prefill tokens if any.
        if batch_req_state.has_prefill:
            prepare_prefill_inputs(
                self.input_buffers.input_ids,
                self.req_states.next_prefill_tokens,
                idx_mapping,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.prefill_len.gpu,
                self.req_states.num_computed_tokens.gpu,
            )

        # Prepare positions and seq_lens.
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
        logits_indices = combine_sampled_and_draft_tokens(
            self.input_buffers.input_ids,
            idx_mapping,
            self.req_states.last_sampled_tokens,
            query_start_loc,
            seq_lens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens,
            cu_num_logits,
            total_num_logits,
            self.model_state.num_new_sampled_tokens_per_step,
            launch=self.req_states.launch_after_drafts,
        )

        fast_prefill = None
        if self.fast_prefill is not None:
            fast_prefill = self.fast_prefill.prepare(
                logits_indices,
                num_reqs,
                cu_num_logits_np,
                batch_req_state.has_prefill,
                batch_desc,
                num_active_loras=num_active_loras,
            )

        # CPU upper bound on seq_lens; padded entries left at zero.
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_upper_bound,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            # prompt_lens is only used in R-SWA case.
            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]

        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_upper_bound,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            num_admitted_draft_tokens=num_admitted_draft_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=prompt_lens,
            fast_prefill=fast_prefill,
            max_query_len=(
                int(num_scheduled_tokens_upper_bound.max())
                if adaptive_verification is not None
                else None
            ),
            mamba_prefill_checkpoints=align_mamba_prefill_checkpoints(
                scheduler_output.mamba_prefill_checkpoints, req_ids
            ),
        )
        if self.pcp_manager is not None:
            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)
        return input_batch

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if self.pcp_manager is not None:
            return self.pcp_manager.prepare_attn(input_batch)

        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=self.req_states.num_computed_tokens.gpu,
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch, valid_state_slots: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_table_provider = self.pcp_manager or self.block_tables
        block_tables = block_table_provider.get_dummy_block_tables(
            input_batch.num_reqs_after_padding
        )
        if valid_state_slots:
            state_slots = torch.arange(
                1, input_batch.num_reqs + 1, dtype=torch.int32, device=self.device
            )
            for block_table in block_tables:
                block_table[: input_batch.num_reqs, 0].copy_(state_slots)
        slot_mappings = block_table_provider.get_dummy_slot_mappings(
            input_batch.num_tokens_after_padding
        )
        return block_tables, slot_mappings

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        if getattr(self, "_k31_peer_verifier", None) is not None:
            from .spec_decode.k31_peer import adapter

            result = adapter.sample(self, hidden_states, input_batch, grammar_output)
            if result is not None:
                return result
        owner = getattr(self.speculator, "_k31_owners", None)
        if owner is not None and owner.dirty:
            owner.restore_fast(1)
        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:
            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # The hidden states must be gathered in rank-owner-sorted order
            # before computing the partial-vocab logits, so that the all-to-all
            # produces full-vocab logits for just the locally-owned requests.
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_vocab_shards(
                local_logits,
                shard_metadata.num_logits_per_rank,
                shard_metadata.num_local_logits,
            )
            logits = logits[:, : self.vocab_size]
        else:
            sample_hidden_states = self.model_state.select_sample_hidden_states(
                hidden_states, input_batch
            )
            logits = self.model_state.compute_sample_logits(sample_hidden_states)

        if self.masked_token_ids is not None:
            logits.index_fill_(-1, self.masked_token_ids, float("-inf"))

        # A diffusion prefill has no logit rows even when a bitmask row
        # arrived for it.
        if grammar_output is not None and logits.shape[0] > 0:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )

        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            # This rank owns no requests this step. It contributes an
            # all-padding block to the gather below.
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            direct_context = (
                getattr(self.speculator, "_direct_context_batch", None) is input_batch
            )
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
                num_drafts=(
                    self.draft_early_exit.num_drafted_per_req
                    if self.draft_early_exit is not None
                    else None
                ),
                **(
                    {"count_bank": self.req_states.draft_tokens}
                    if direct_context
                    else {}
                ),
            )

        if shard_metadata is not None:
            # Gather the sharded sampler outputs from the TP ranks into a single
            # sampler output.
            assert self.sampler is not None
            sampler_output = gather_sampler_output(
                sampler_output,
                shard_metadata,
                device=self.device,
                global_batch=global_input_batch,
                local_batch=input_batch,
                gather_num_nans=self.sampler.compute_nans,
                logprobs_dims=self.sampler.get_logprobs_dims(
                    global_input_batch.idx_mapping_np
                ),
            )

        assert sampler_output is not None
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def _sg_hfork_stream(self) -> torch.cuda.Stream:
        s = getattr(self, "_sg_hfork", None)
        if s is None:
            s = self._sg_hfork = torch.cuda.Stream(self.device)
        return s

    def _early_ctx_fire(self, *, before_sampling: bool = False) -> None:
        """Start this step's early drafter context step (current stream: the end
        of the target's lm_head GEMM) on the speculator's side stream."""
        pending, self._early_ctx_pending = self._early_ctx_pending, None
        if pending is None or self.speculator is None:
            return
        with use_workspace_lane(self._draft_workspace_lane):
            self.speculator.early_ctx_launch(  # type: ignore[attr-defined]
                *pending,
                allow_direct=before_sampling
                and self._can_fuse_draft_counts(pending[0]),
            )

    def _early_ctx_install_hook(self) -> None:
        """Wrap the target logits processor's gather (the step after its lm_head
        GEMM; the specialized decode's Lamport gather when installed) so that a
        pending early context step starts right before it."""
        if self._early_ctx_hooked:
            return
        self._early_ctx_hooked = True
        model = self.model
        lp = getattr(model, "logits_processor", None)
        if lp is None and hasattr(model, "get_language_model"):
            lp = getattr(model.get_language_model(), "logits_processor", None)
        if lp is None or not hasattr(lp, "_gather_logits"):
            logger.warning(
                "Early drafter context step: no target logits gather to hook; it "
                "starts after sampling"
            )
            return
        stock = lp._gather_logits
        runner = self

        def gather(logits, *args, **kwargs):
            if runner._early_ctx_pending is not None:
                runner._early_ctx_fire(before_sampling=True)
            return stock(logits, *args, **kwargs)

        lp._gather_logits = gather
        logger.info("Early drafter context step: starts at the target logits gather")

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,  # May include -1 for masked entries
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        # Drafts received from the last PP rank (non-last ranks only).
        draft_tokens: torch.Tensor | None = None,
    ) -> None:
        # Update the number of computed tokens.
        output_bin_counts = None
        if self.is_last_pp_rank:
            assert self.sampler is not None
            output_bin_counts = self.sampler.penalties_state.output_bin_counts
        if not self.model_state.post_update_done(sampled_tokens):
            post_update(
                idx_mapping,
                self.req_states.num_computed_tokens.gpu,
                self.req_states.last_sampled_tokens,
                output_bin_counts,
                sampled_tokens,
                num_sampled,
                num_rejected,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.total_len.gpu,
                draft_tokens,
                self.req_states.draft_tokens,
            )

        self.model_state.postprocess_state(
            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
        )

    def _merge_ec_connector_no_forward(
        self, scheduler_output: SchedulerOutput, output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        """Let the EC connector send/recv on a step with no work to run."""
        return ModelRunnerOutput.with_ec_conn_output(
            output,
            self.ec_connector.no_forward(scheduler_output).ec_connector_output,
        )

    def _fork_step_prep(self) -> bool:
        if (
            not self._prep_overlap
            or self.speculator is None
            # These read the batch's token ids or logits indices, the new drafts or
            # their confidences while preparing.
            or self.fast_prefill is not None
            or self.pcp_manager is not None
            or self.adaptive_verification is not None
            or self._np1 is not None
        ):
            return False
        take = getattr(self.speculator, "take_inputs_read", None)
        inputs_read = take() if take is not None else None
        if inputs_read is None:
            return False
        if self._prep_stream is None:
            self._prep_stream = torch.cuda.Stream(self.device)
            logger.info("K31_STEP_PREP_OVERLAP engaged")
        self._prep_stream.wait_event(inputs_read)
        self._prep_main = torch.cuda.current_stream()
        self.req_states.after_drafts = []
        torch.cuda.set_stream(self._prep_stream)
        return True

    def _join_step_prep(self) -> None:
        main, self._prep_main = self._prep_main, None
        if main is None:
            return
        torch.cuda.set_stream(main)
        assert self._prep_stream is not None
        main.wait_stream(self._prep_stream)
        launches, self.req_states.after_drafts = self.req_states.after_drafts, None
        for launch in launches or ():
            launch()

    @torch.inference_mode()
    @_overlap_step_prep
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        # Drain transfers that still read pages this step may reuse.
        self.kv_connector.handle_preemptions(scheduler_output)
        if _k31_ab.ENABLED:
            _k31_ab.step_start()  # P14 (b): this step's forward arm, from its own tick
        # Join the previous step's side-stream post-sample state update, if any
        # (a model state's join_post_sample) before this step's GPU work.
        join_post_sample = getattr(self.model_state, "join_post_sample", None)
        if join_post_sample is not None:
            join_post_sample()
        if _drs_mod.DUMP is not None:
            _drs_mod.DUMP.flush()
        # K31_R2D_KFREE: dummy batches own no request (no
        # scratch waves); the first SchedulerOutput carrying the scheduler's
        # scratch reserve binds it.
        k31_r2d = sys.modules.get(_K31_R2D)
        if k31_r2d is not None and k31_r2d.KFREE:
            k31_r2d.kf_dummy(dummy_run)
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
            k31_scratch = getattr(scheduler_output, "k31_kfree_scratch", None)
            if (
                k31_scratch is not None
                and k31_r2d is not None
                and k31_r2d.KFREE
                and not k31_r2d.kfree_on()
            ):
                k31_r2d.kfree_bind(
                    k31_scratch, getattr(self.model_state, "_mamba_ctx", None)
                )
            # Before update_requests zeroes new blocks and applies CoW copies.
            self.kv_connector.finalize_loaded_kv(scheduler_output)
            # Update the request states.
            has_forward = scheduler_output.total_num_scheduled_tokens > 0
            self.update_pp_decode_requests(has_forward)
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            if self.encoder_cache is not None:
                # add_requests initializes RoPE positions from CPU metadata first.
                for req_id, updates in scheduler_output.encoder_input_updates.items():
                    self.encoder_cache.update_encoder_inputs(req_id, updates)
            self.block_tables.apply_staged_writes()
            if self.aux_output_connector is not None:
                # Register this step before the GPU forward.
                self.aux_output_connector.begin_step(
                    scheduler_output.aux_output_connector_metadata
                )
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                output = self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )
                return self.kv_connector.add_kv_checksums(output)

        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len: int | None = max(scheduler_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            scheduler_output, dummy_run
        )
        if batch_req_state is not None:
            num_toks = batch_req_state.num_tokens
            if not batch_req_state.decode_graph_eligible:
                # A query-length bound alone would admit a short prefill.
                max_query_len = None
            if self.pcp_manager is not None:
                num_toks = self.pcp_manager.get_num_tokens_for_dispatch(
                    batch_req_state.num_scheduled_tokens,
                    batch_req_state.is_prefilling_np,
                )

        num_active_loras = 0
        if self.lora_config:
            req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            num_active_loras = get_num_active_loras_for_dispatch(
                self.lora_config, self.lora_state, req_ids, dummy_run
            )

        skip_compiled = False
        if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Encoder-decoder models such as Whisper should run eager/non-compiled
            # when encoder inputs are scheduled, because this step updates
            # cross-attention cache with dynamic encoder outputs.
            skip_compiled = True

        # IDX-RS (PF-IDX2): this rank's deepest prefill request
        # rides the DP sync (vllm/v1/attention/ops/k31_idx_rs.py).
        k31_rs_desc = None
        if self.dp_size > 1:
            from vllm.v1.attention.ops import k31_idx_rs as _k31_idx_rs

            if _k31_idx_rs.ENV_SET:
                if _k31_idx_rs.SIZES is None:  # IDX-DX slab sizes
                    _k31_idx_rs.SIZES = (
                        int(self.max_model_len),
                        int(self.max_num_tokens),
                    )
                k31_rs_desc = _k31_idx_rs.descriptor(
                    batch_req_state, dummy_run or is_profile
                )
        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            k31_rs_desc=k31_rs_desc,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
            real_step=not dummy_run,
        )

        tail_args = (
            scheduler_output, intermediate_tensors, dummy_run,
            skip_attn_for_dummy_run, is_profile, context_len,
            valid_dummy_state_slots, randomize_inputs, batch_req_state, batch_desc,
            dp_sync_state, num_toks, num_reqs, uniform_tok_count, num_active_loras,
            skip_compiled,
        )  # fmt: skip
        if (
            self._drs is not None
            and not dummy_run
            and batch_desc.num_tokens != 0
            and self._drs.defer(
                self, scheduler_output, batch_req_state, batch_desc, dp_sync_state,
                tail_args,
            )
        ):
            # K31_DRS: this step's GPU work runs (or replays) in sample_tokens.
            return None
        return self._execute_model_tail(*tail_args)

    def _execute_model_tail(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None,
        dummy_run: bool,
        skip_attn_for_dummy_run: bool,
        is_profile: bool,
        context_len: int,
        valid_dummy_state_slots: bool,
        randomize_inputs: bool,
        batch_req_state: "BatchReqState | None",
        batch_desc: BatchExecutionDescriptor,
        dp_sync_state: DPSyncState | None,
        num_toks: int,
        num_reqs: int,
        uniform_tok_count: int | None,
        num_active_loras: int,
        skip_compiled: bool,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
            return self.kv_connector.add_kv_checksums(output)

        cudagraph_stats = None
        np1_plan = None
        hfork = None  # K31_SG_TAIL hfork branch (composite captures only)
        if not dummy_run:
            assert batch_req_state is not None
            if self.adaptive_verification is not None and self.pcp_manager is None:
                num_toks = self.adaptive_verification.refill_draft_budget(
                    batch_desc,
                    dp_sync_state,
                    num_toks,
                    decode_graph_eligible=batch_req_state.decode_graph_eligible,
                )
                batch_req_state = batch_req_state._replace(num_tokens=num_toks)
            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            cudagraph_stats = make_cudagraph_stats(
                batch_desc, num_toks, batch_req_state.decode_graph_eligible
            )
            if self._np1 is not None:
                np1_plan = self._np1.begin(
                    self, scheduler_output, batch_req_state, batch_desc
                )
            if np1_plan is not None and not np1_plan.shadow:
                # The inputs, block tables, slot mappings and the Mamba align
                # preprocess are written; the state pre-copy reads them.
                input_batch = np1_plan.input_batch
                block_tables = np1_plan.block_tables
                slot_mappings = np1_plan.slot_mappings
                if drs_tail_flag("hfork"):
                    # K31_SG_TAIL hfork: the attention-metadata launches below read
                    # only what the K31_NP1 kernel wrote, not the Mamba pre-copy:
                    # run them on a branch from here, joined before the forward.
                    hfork = self._sg_hfork_stream()
                    hfork.wait_stream(torch.cuda.current_stream())
                    drs_tail_engaged("hfork", "metadata branch")
                self.model_state.np1_precopy(input_batch)
            else:
                input_batch = self.prepare_inputs(
                    scheduler_output, batch_req_state, batch_desc, num_active_loras
                )
                block_tables, slot_mappings = self.prepare_attn(input_batch)
                # Mamba prefix-cache pre-copy: migrate recurrent state across block
                # boundaries before the forward. Runs only on real batches, and
                # before model_state.prepare_attn gathers num_accepted_tokens so the
                # boundary reset is visible to the attention metadata.
                self.model_state.preprocess_state(
                    input_batch,
                    block_tables,
                    self.kv_cache_config,
                    self.req_states.num_computed_tokens.gpu,
                )
                if np1_plan is not None:
                    self._np1.stock_inputs_ready(self, np1_plan, input_batch)

            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                    np.diff(input_batch.cu_num_logits_np),
                )
                self._set_active_loras(*lora_inputs)
        else:
            # No actual tokens to run. A dummy run for DP or memory profiling.
            # DP padding can exceed max_model_len; split so each dummy request
            # fits a block-table row (bounded by max_num_reqs).
            needed_num_reqs = max(
                batch_desc.num_reqs or num_reqs,
                cdiv(batch_desc.num_tokens, self.max_model_len),
            )
            dummy_num_reqs = min(needed_num_reqs, self.max_num_reqs)
            partition_profile = (
                self.pcp_manager is not None
                and self.pcp_manager.should_partition_profile(is_profile)
            )
            input_batch = InputBatch.make_dummy(
                dummy_num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
                max_query_len=batch_desc.max_query_len,
                uniform_token_count=(
                    dp_sync_state.uniform_token_count
                    if dp_sync_state is not None
                    else (
                        uniform_tok_count
                        if batch_desc.cg_mode != CUDAGraphMode.PIECEWISE
                        else None
                    )
                ),
                # Profiling and warmup must route the dummy tokens to experts
                # so MoE memory is measured and MoE kernels are exercised.
                is_padding=not is_profile,
                # Only PCP memory profiling without MoE token gathering needs
                # fresh prefills so each rank profiles its own token shard.
                is_prefill=partition_profile,
            )
            if randomize_inputs:
                # All-zero input_ids route every token to the same experts.
                input_batch.input_ids.random_(0, self.vocab_size)
            if self.pcp_manager is not None:
                input_batch, dp_sync_state = (
                    self.pcp_manager.prepare_inputs_for_capture_or_profile(
                        input_batch, batch_desc, dp_sync_state
                    )
                )
            if skip_attn_for_dummy_run:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata must be prepared for dummy runs when using "
                    "FULL cudagraph mode."
                )
                block_tables, slot_mappings = None, None
            else:
                block_tables, slot_mappings = self.prepare_dummy_attn(
                    input_batch, valid_dummy_state_slots
                )
                if context_len:
                    if self.extensible_kv_cache is not None:
                        num_blocks = self.extensible_kv_cache.num_committed_blocks
                    else:
                        num_blocks = self.kv_cache_config.num_blocks
                    set_dummy_context(
                        input_batch,
                        self.block_tables,
                        context_len,
                        self.kv_cache_config.num_blocks_per_group(num_blocks),
                        self.max_model_len,
                        input_block_tables=block_tables,
                    )

        if np1_plan is not None and not np1_plan.shadow and self.dcp_size > 1:
            input_batch.dcp_local_seq_lens = self.input_buffers.dcp_local_seq_lens[
                : input_batch.num_reqs_after_padding
            ]
        elif self.dcp_size > 1 and not (dummy_run and skip_attn_for_dummy_run):
            input_buffers = self.input_buffers
            if self.pcp_manager is not None:
                input_buffers = self.pcp_manager.input_buffers
            input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
                input_buffers.dcp_local_seq_lens,
                input_batch.seq_lens,
                input_batch.num_reqs,
                self.dcp_size,
                self.dcp_rank,
                self.cp_interleave,
                num_reqs_padded=input_batch.num_reqs_after_padding,
            )

        attn_metadata = None
        slot_mappings_by_layer = None
        ubatch_state: UBatchState | None = None
        if batch_desc.num_ubatches > 1:
            assert self.ubatch_runner is not None
            assert block_tables is not None and slot_mappings is not None
            ubatch_state = self.ubatch_runner.prepare(
                input_batch,
                block_tables,
                slot_mappings,
                batch_desc,
                dp_sync_state,
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
        elif not (dummy_run and skip_attn_for_dummy_run):
            assert slot_mappings is not None
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            assert block_tables is not None
            attn_groups = self.attn_groups
            if dummy_run and is_profile and not valid_dummy_state_slots:
                # Mamba layers take a cheap warmup path with no metadata;
                # attention metadata is still built so those kernels tune.
                # valid_dummy_state_slots runs the real Mamba kernels on distinct
                # state slots; the caller must restore that state afterwards.
                attn_groups = [
                    [g for g in groups if not isinstance(g.kv_cache_spec, MambaSpec)]
                    for groups in attn_groups
                ]
            if np1_plan is not None:
                np1_set(np1_plan)
            hctx = (
                torch.cuda.stream(hfork) if hfork is not None else contextlib.nullcontext()
            )
            try:
                with hctx:
                    attn_metadata = self.model_state.prepare_attn(
                        input_batch,
                        batch_desc.cg_mode,
                        block_tables,
                        slot_mappings,
                        attn_groups,
                        self.kv_cache_config,
                        # FULL replay reads capture-time metadata buffers. Re-stage
                        # them from the zeroed dummy block tables instead of retaining
                        # state indices from the previous real batch.
                        for_capture=dummy_run
                        and batch_desc.cg_mode == CUDAGraphMode.FULL,
                    )
            finally:
                if np1_plan is not None:
                    np1_set(None)
                if hfork is not None:
                    torch.cuda.current_stream().wait_stream(hfork)
            if np1_plan is not None:
                self._np1.finish(self, np1_plan, input_batch)

        self._join_step_prep()
        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if self.uses_inputs_embeds and self.is_first_pp_rank:
            # Prepare inputs_embeds (MM encoder outputs and/or prompt_embeds
            # overlay). Only first PP rank prepares them.
            if dummy_run:
                # Obtain embeddings of correct shape for compiled model. The
                # model reads these instead of input_ids, so embed the random ids.
                inputs_embeds = self.model_state.dummy_inputs_embeds(
                    input_batch.num_tokens_after_padding,
                    input_ids if randomize_inputs else None,
                )
            else:
                scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
                if self.supports_mm_inputs and self.lora_config is not None:
                    set_active_mm_loras(
                        model=self.model,
                        lora_manager=self.lora_manager,
                        encoder_cache=self.encoder_cache,
                        req_id_to_index=self.req_states.req_id_to_index,
                        lora_state=self.lora_state,
                        scheduled_encoder_inputs=scheduled_encoder_inputs,
                    )
                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )
            if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
                input_ids = None

        model_inputs = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": None,
            # NOTE: Values returned by `prepare_inputs` will override the default
            # values above.
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
        if not self.is_first_pp_rank:
            # Update for non-first PP ranks.
            if not requires_raw_input_tokens(self.model):
                model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            assert intermediate_tensors is not None
            assert self.intermediate_tensors is not None
            assert self.pp_handler is not None
            model_inputs["intermediate_tensors"] = (
                self.pp_handler.prepare_intermediate_tensors(
                    self.intermediate_tensors,
                    None if dummy_run else intermediate_tensors,
                    model_inputs["positions"],
                    input_batch,
                )
            )
            del intermediate_tensors

        # Update the EPLB meta.
        ubatch_slices = ubatch_state.slices if ubatch_state is not None else None
        num_eplb_tokens = input_batch.num_tokens
        if (
            os.environ.get("K31_EPLB_DECODE_ONLY") == "1"
            and input_batch.num_tokens > input_batch.num_reqs * self.decode_query_len
        ):
            # Opt-in (K31_EPLB_DECODE_ONLY=1): steps that carry prefill rows record no
            # expert load, so the EPLB window (and placement) follows decode / verify
            # routing; prefill token counts would otherwise dominate it.
            num_eplb_tokens = 0
        self.eplb.prepare_forward(
            self.model_config,
            num_eplb_tokens,
            ubatch_slices,
            input_batch.has_prefill,
        )

        self.step_timing.record_batch(
            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL
        )
        self.step_timing.forward_start()

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            if not self._drs_capturing:  # K31_DRS calls it around its launch
                self.kv_connector.pre_forward(
                    scheduler_output, input_batch, attn_metadata=attn_metadata
                )
            if getattr(self.cudagraph_manager, "_moon_graph", None) is not None:
                model_output = self.cudagraph_manager.run_fullgraph(
                    batch_desc, input_batch=input_batch
                )
            else:
                model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            # For piecewise and eager mode, just call model().
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                num_active_loras=batch_desc.num_active_loras,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=dp_sync_state
                and dp_sync_state.num_tokens_across_dp,
                batch_descriptor=batch_descriptor,
                ubatch_slices=ubatch_slices,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
            ):
                self.kv_connector.pre_forward(
                    scheduler_output, input_batch, attn_metadata=attn_metadata
                )
                if ubatch_state is not None:
                    assert self.ubatch_runner is not None
                    model_output = self.ubatch_runner.run(
                        self.model, model_inputs, ubatch_state
                    )
                elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    # Run the PIECEWISE graph (compiled PW cudagraph or breakable
                    # cudagraph, chosen inside run_pw_graph). cg_mode is only
                    # PIECEWISE after the cudagraph manager exists.
                    assert self.cudagraph_manager is not None
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model, model_inputs
                    )
                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)

        if not self._drs_capturing:
            self.kv_connector.finish_forward()

        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                if self.pp_handler is not None:
                    model_output = self.pp_handler.add_upstream_aux_hidden_states(
                        model_inputs["intermediate_tensors"], model_output
                    )
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output

        finished_req_ids = scheduler_output.finished_req_ids
        # The early context step reads the aux hidden states on a side stream: only
        # a FULL graph's persistent output buffers (an eager forward's are freed
        # after the step).
        self._early_ctx_target_full = batch_desc.cg_mode == CUDAGraphMode.FULL
        # Propose no drafts (K=0) when no DP rank's scheduled requests can use them.
        skip_drafts = (
            dp_sync_state.skip_drafts
            if dp_sync_state is not None
            else scheduler_output.skip_drafts
        )
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            dp_sync_state=dp_sync_state,
            finished_req_ids=finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
            num_spec_tokens_to_schedule=(
                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
        )
        if _k31_ab.ENABLED:
            # P14 (b): the arm of the forward this state carries (sample_tokens pins it)
            self._k31_ab_pin = (self.execute_model_state, _k31_ab.step_arm())

        if not self.is_last_pp_rank:
            # Non-last PP rank: return IntermediateTensors for sending. The first
            # num_tokens rows of each tensor hold all its unpadded tokens, also of
            # a sequence-parallel shard, as PPHandler.copy_received expects; the
            # next stage pads for its own CUDA graphs.
            assert output_intermediate_tensors is not None
            assert self.pp_handler is not None
            output_intermediate_tensors = self.pp_handler.relay_aux_hidden_states(
                model_inputs["intermediate_tensors"], output_intermediate_tensors
            )
            return self.pp_handler.send_positions(
                output_intermediate_tensors, model_inputs["positions"]
            )[: input_batch.num_tokens]
        return None

    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
        if self._drs_pending is not None:
            assert self._drs is not None and grammar_output is None
            return self._drs.run(self, grammar_output)
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None
        if _k31_ab.ENABLED:
            # P14 (b): eager K31_AB reads of this step (HeadGather, drafter context
            # fork) and the drafter replays follow the arm its forward ran.
            st_arm = getattr(self, "_k31_ab_pin", (None, None))
            if st_arm[0] is self.execute_model_state:
                _k31_ab.pin(st_arm[1])

        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        self.execute_model_state = None
        if self._prep_overlap:
            self._prep_last_batch = input_batch

        if not self.is_last_pp_rank:
            # Non-last PP rank: hidden_states is None because this rank produced
            # IntermediateTensors instead of final hidden states. Receive the
            # sampled tokens broadcast from the last rank and update local state.
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.global_batch
            assert self.pp_handler is not None
            all_decode_next = self.pp_handler.receive(
                input_batch, recv_drafts=num_spec_tokens > 0
            )
            # Optimistically update num_computed_tokens for entire batch here.
            # Will be adjusted for rejections if necessary in update_requests.
            self.postprocess_num_computed_tokens(input_batch)
            if not all_decode_next:
                # Might contain non-final prefill chunks, which will be scheduled
                # in the immediate next step (rather than in pp_size steps).
                self.model_state.postprocess_state(input_batch.idx_mapping, 0)

            # Post-step KV connector related operations.
            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            # The first PP rank holds the encoder cache, so pass its EC output on.
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            output = ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)
            return self.kv_connector.add_kv_checksums(output)

        # Last rank: sample tokens
        assert hidden_states is not None
        draft_hidden_states = hidden_states
        if self.pcp_manager is not None:
            hidden_states, aux_hidden_states, input_batch = (
                self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
            )

        # K31_DRF_CTX_EARLY (default 0; K31_AB-readable, decided per step
        # on the host): 1 forks the drafter context step at the end of the target
        # FULL graph (before the verify lm_head, so the lm_head is cover too) and
        # also at DP > 1, where stock runs it eagerly on the main stream before the
        # draft graph. Same side-stream graph, same inputs (aux states, slots), same
        # join (propose); only the fork moves earlier by the lm_head.
        ctx_early = _drf_ctx_early()
        if (
            getattr(self.speculator, "_early_ctx_mode", 0)
            and self._early_ctx_target_full
            and num_spec_tokens > 0
            and input_batch.num_draft_tokens > 0
            and aux_hidden_states
            and self.pcp_manager is None
            and (self.dp_size == 1 or ctx_early)
        ):
            self._early_ctx_pending = (input_batch, aux_hidden_states)
            defer = getattr(self.model_state, "defer_to_logits_input", None)
            if (
                ctx_early
                and defer is not None
                and defer(
                    dp_sync_state,
                    functools.partial(self._early_ctx_fire, before_sampling=True),
                )
            ):
                pass  # K31_DRF_CTX_LMHEAD_FIRST: the lm_head forks it
            elif ctx_early:
                # Fork now: the current stream is at the end of the target graph.
                with use_workspace_lane(self._draft_workspace_lane):
                    launched = self.speculator.early_ctx_launch(  # type: ignore[attr-defined]
                        input_batch,
                        aux_hidden_states,
                        allow_direct=self._can_fuse_draft_counts(input_batch),
                    )
                self._early_ctx_pending = None
                if launched:
                    from vllm.v1.worker.gpu import k31_ab

                    k31_ab.note("drf_ctx_early")
                    if not getattr(self, "_drf_ctx_early_logged", False):
                        self._drf_ctx_early_logged = True
                        logger.info(
                            "K31_DRF_CTX_EARLY engaged: drafter context step forked "
                            "at the target end (dp_size %d, %d requests)",
                            self.dp_size,
                            input_batch.num_reqs,
                        )
            else:
                # Started by the target logits gather hook (end of the lm_head GEMM).
                self._early_ctx_install_hook()
        # K31_LMHEAD_TP4: the model state reads this step's DP agreement while
        # it computes the sample logits (cleared after, so no other logits call sees it).
        self.model_state.sample_dp_sync_state = dp_sync_state
        try:
            sampler_output, num_sampled, num_rejected = self.sample(
                hidden_states, input_batch, grammar_output
            )
        finally:
            self.model_state.sample_dp_sync_state = None
        if self._early_ctx_pending is not None:  # the hook did not run: start it now
            self._early_ctx_fire()

        if self.pp_handler is not None:
            # Broadcast to non-last PP ranks (handles spec decode multi-token).
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )

        assert self.prompt_logprobs_worker is not None
        prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
            self.model.compute_logits,
            hidden_states,
            input_batch,
            self.req_states.all_token_ids.gpu,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.prompt_len.np,
        )
        prompt_token_id_logprobs_dict = (
            self.prompt_logprobs_worker.compute_prompt_token_id_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.prompt_len.np,
            )
        )

        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=None,
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
            cudagraph_stats=cudagraph_stats,
        )
        pending_aux_output = None
        if self.aux_output_connector is not None:
            pending_aux_output = self.aux_output_connector.prepare_output(
                input_batch, FieldCaptureContext(hidden_states=hidden_states)
            )

        packed_counts = getattr(sampler_output, "draft_counts", None)
        if packed_counts is None:
            num_drafted_tokens_per_req, num_verified_tokens_per_req = (
                self._get_num_drafted_and_verified(input_batch)
            )
        else:
            num_drafted_tokens_per_req, num_verified_tokens_per_req = (
                packed_counts.unbind(0)
            )
        # Start async output copy here so that it can overlap with speculator proposal.
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
            check_ep_fault=self.check_ep_fault,
            pending_aux_output=pending_aux_output,
            num_drafted_tokens_per_req=num_drafted_tokens_per_req,
            num_verified_tokens_per_req=num_verified_tokens_per_req,
            take_kv_transfer_results=self.kv_connector.transfer_results_taker(),
        )

        # Collect KV transfer results now; finalize saves after the drafter runs.
        defer_kv_finalize = self.speculator is not None
        model_runner_output.kv_connector_output = self.kv_connector.post_forward(
            finished_req_ids, defer_finalize=defer_kv_finalize
        )

        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        # The encoder runner exists only on the first PP rank, so later ranks
        # have no cached embeddings to gather.
        if (
            self.speculator is not None
            and self.speculator.supports_mm_inputs
            and self.model_state.supports_mm_inputs
        ):
            # Get cached multimodal embeddings for draft forward.
            # NOTE: This is done here because postprocess updates
            # num_computed_prefill_tokens.
            # The EAGLE/MTP drafter reads one position ahead of the target.
            # TODO(TheEpicDolphin): Gather MM embeddings for all speculative
            # steps during multi-module MTP.
            mm_inputs = self.model_state.gather_mm_embeddings(
                input_batch, draft_lookahead=1
            )

        # Postprocess results and update request states.
        # NOTE: This is intentionally done after creating the AsyncOutput,
        # ensuring that `copy_event` is recorded before calling postprocess.
        # This sequencing may slightly reduce latency as async D2H copy does not
        # need to wait for the postprocess to finish.
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )

        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.prepare_propose(
                    input_batch, num_sampled, num_rejected, self.sampler
                )
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
            # K31_SG_TAIL pctx (STEPGLUE-4): per-request word, frozen at its first step.
            self.speculator._pctx_on = "pctx" in self._sg_flags
            with self.draft_context():
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.draft_temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                )
            early_ctx_join = getattr(self.speculator, "early_ctx_join", None)
            if early_ctx_join is not None:  # one that propose did not join
                early_ctx_join()
            if self.pcp_manager is not None:
                self.pcp_manager.sync_drafts(
                    draft_tokens, input_batch.idx_mapping, self.speculator.draft_logits
                )
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            if self.draft_early_exit is not None:
                self.draft_early_exit.record_num_drafted(
                    input_batch.idx_mapping, num_spec_tokens
                )
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_confidences(
                    self.speculator.draft_token_confidence_probs, input_batch
                )

        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None)
            if not (
                _SKIP_DRAFT_REGATHER
                and self.speculator is not None
                and self.pp_handler is None
                and not input_batch.has_structured_output_reqs
            ):
                draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
            # else (K31_HP_DG): the draft tokens just scattered to these rows, same
            # shape; set_draft_tokens only reads the width (no structured outputs)
            # and no PP rank reads them, so the re-gather has no reader.
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, draft_tokens[:, :num_spec_tokens]
            )
            # Drafts aren't used when none were proposed this step (e.g. skip_drafts).
            if self.pp_handler is not None and num_spec_tokens > 0:
                self.pp_handler.broadcast_drafts(draft_tokens)

        join_eager = getattr(self.model_state, "join_eager_commit", None)
        if join_eager is not None:
            join_eager()
        if defer_kv_finalize:
            self.kv_connector.finalize_step()
        model_runner_output.ec_connector_output = ec_connector_output
        if _drs_mod.DUMP is not None and input_batch.num_draft_tokens > 0:
            _drs_mod.DUMP.mark(self, input_batch, "stock")

        if self.speculator is not None and self.kv_connector.requires_step_completion:
            # The output copy was enqueued before the drafter's KV writes.
            async_output.wait_for_stream(self.main_stream)

        return self.kv_connector.add_kv_checksums(async_output)

    def _can_fuse_draft_counts(self, batch: InputBatch) -> bool:
        # Normal, unsharded K=5 rejection only. DRS handles counters separately.
        if (
            batch.num_reqs != 2
            or 2 not in getattr(self.speculator, "_direct_context_graphs", {})
            or self._drs_capturing
            or getattr(self, "_k31_peer_verifier", None) is not None
            or self.batch_sharder is not None
            or type(self.rejection_sampler) is not RejectionSampler
            or self.rejection_sampler.sampler.req_states is not self.req_states
            or self.pp_handler is not None
            or not getattr(self.speculator, "_early_ctx_mode", 0)
            or self.dcp_size != 8
            or getattr(self.speculator, "dcp_size", 0) != 1
            or self.model_state.num_new_sampled_tokens_per_step != 1
            or batch.num_draft_tokens_per_req is None
        ):
            return False
        ids, cu = batch.idx_mapping, batch.cu_num_logits
        bank = self.req_states.draft_tokens
        return (
            ids.shape == (batch.num_reqs,)
            and cu.shape == (batch.num_reqs + 1,)
            and bank.ndim == 2
            and bank.shape[1] == 5
            and bank.is_cuda
            and bank.device == ids.device == cu.device
            and bank.dtype == ids.dtype == torch.int64
            and cu.dtype == torch.int32
            and bank.is_contiguous()
            and ids.is_contiguous()
            and cu.is_contiguous()
        )

    def _get_num_drafted_and_verified(
        self, input_batch: InputBatch
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Drafted and verified draft tokens per request.

        Must run before the drafter overwrites the draft tokens being verified.
        """
        if self.speculator is None or input_batch.num_draft_tokens_per_req is None:
            return None, None
        counts = self.model_state.take_draft_counts(input_batch)
        if counts is not None:
            return counts
        num_drafted, num_verified = get_num_drafted_and_verified(
            self.req_states.draft_tokens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.model_state.num_new_sampled_tokens_per_step,
        )
        if self.draft_early_exit is not None:
            num_drafted = self.draft_early_exit.clamp_num_drafted(
                num_drafted, input_batch.idx_mapping
            )
            num_verified = torch.minimum(num_verified, num_drafted)
        return num_drafted, num_verified

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()

    @torch.inference_mode()
    @step_eplb_after()
    def pool(self) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        cudagraph_stats = self.execute_model_state.cudagraph_stats
        self.execute_model_state = None

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)

        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            output = ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)
            return self.kv_connector.add_kv_checksums(output)

        assert self.pooling_runner is not None
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        # Build the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
        )
        async_output = AsyncPoolingOutput(
            model_runner_output=model_runner_output,
            pooler_output=pooler_output,
            finished_mask=finished_mask,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        self.postprocess_num_computed_tokens(input_batch)
        return self.kv_connector.add_kv_checksums(async_output)

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        # Update the number of computed tokens.
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            input_batch.query_start_loc,
        )

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        if self.eplb_state is not None:
            self.eplb_state.stop_async_loop()
        torch.accelerator.synchronize()
        if current_platform.is_rocm():
            # RCCL's ncclCommAbort waits for live graphs that captured the comm:
            # https://github.com/ROCm/rocm-systems/issues/13018
            CUDAGraphWrapper.clear_all_graphs()
            BreakableCUDAGraphWrapper.clear_all_graphs()
        if self.aux_output_connector is not None:
            self.aux_output_connector.close()
        set_offloader(None)
        self.cudagraph_manager = None
        self.fast_prefill = None
        self.pooling_runner = None
        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "kv_caches_by_layer"):
            self.kv_caches_by_layer.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        if hasattr(self, "model_state") and self.model_state.supports_mm_inputs:
            self.model_state.encoder_runner.clear()
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        # Detach the layer-level KV/state cache tensors before dropping the
        # models; the model objects can outlive this runner.
        # Their compiled modules' bytecode hooks would keep them alive: by the
        # time LLMEngine's finalizer runs, the top-level model may be gone.
        speculator = getattr(self, "speculator", None)
        if speculator is not None:
            speculator.shutdown()
            self.speculator = None
            self.draft_early_exit = None
        if hasattr(self, "model"):
            clear_layer_kv_caches(self.model.modules())
            remove_bytecode_hooks(self.model)
            del self.model
        # Its views do not keep it alive, and the runner can outlive shutdown
        # (an in-process engine), so unmap the extensible KV cache explicitly.
        if (kv_cache := getattr(self, "extensible_kv_cache", None)) is not None:
            kv_cache.free()
            self.extensible_kv_cache = None

        gc.collect()
        # cuBLAS workspaces created during capture would keep the graph pool alive.
        if current_platform.is_cuda():
            torch._C._cuda_clearCublasWorkspaces()
        torch.accelerator.empty_cache()
        logger.debug("Cleaned up model weights, KV caches, and workspace")

    ########### EPLB methods start ###########
    @property
    def eplb_state(self):
        return self.eplb.state

    @eplb_state.setter
    def eplb_state(self, state) -> None:
        self.eplb.state = state

    @property
    def eep_eplb_suppressed(self) -> bool:
        return self.eplb.suppressed

    @eep_eplb_suppressed.setter
    def eep_eplb_suppressed(self, suppressed: bool) -> None:
        self.eplb.suppressed = suppressed

    def setup_eplb_from_mapping(
        self, expanded_physical_to_logical: torch.Tensor
    ) -> None:
        self.eplb.setup_from_mapping(self.model_config, expanded_physical_to_logical)

    ########### EPLB methods end ###########

    # Out-of-tree hardware runners can select a PCP manager class.
    @property
    def pcp_manager_cls(self) -> type[pcp.PCPManager]:
        return pcp.PCPManager


# ---------------------------------------------------------------------------
# K31_NP1: the next-step preparation in one launch (`_np1_step_prep_kernel`).
# K31_NP1=1 serves every eligible step with it; K31_NP1_CHECK=1 instead runs
# it into copies beside the stock path and compares every output bit for bit.
# K31_NP1_SWITCH=<file> (with either) re-reads off / on / check from that file
# between steps. Default off: none of this runs. K31_S21N8=1 raises the cap on
# the request count of a served step from 4 to 8 (K31_NP1_MAX_REQS still sets
# the count) when the tensor-parallel size is at most 8. With
# VLLM_KIMI_K3_LOW_LATENCY_DECODE: K31_NP1=1, K31_S21N8=1 and K31_NP1_MAX_REQS=8
# by default (setting a variable still wins).
# ---------------------------------------------------------------------------


def _np1_env_mode() -> str | None:
    import os

    if os.environ.get("K31_NP1_CHECK", "0") not in ("", "0"):
        return "check"
    ll = "1" if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE else "0"
    if os.environ.get("K31_NP1", ll) not in ("", "0"):
        return "on"
    return None


# A claimed site whose launch reads the output of another claimed site.
_NP1_COUPLED = {"dcploc": "idxmd"}


class _Np1Plan:
    """One step's claimed launch sites. In comparison mode (`shadow`) nothing
    is claimed: the stock path runs and the claims are only checked."""

    __slots__ = (
        "claims",
        "tensors",
        "shadow",
        "granted",
        "seen",
        "observed",
        "problems",
        "input_batch",
        "block_tables",
        "slot_mappings",
        "check",
    )

    def __init__(self, claims, tensors, shadow):
        self.claims = claims
        self.tensors = tensors
        self.shadow = shadow
        self.granted: set = set()
        self.seen: dict = {}
        self.observed: dict = {}
        self.problems: list = []
        self.input_batch = None
        self.block_tables = None
        self.slot_mappings = None
        self.check = None

    def claim(self, key, params) -> bool:
        expected = self.claims.get(key)
        if expected is None:
            return False
        if key in self.seen:
            self.problems.append(("twice", key))
            return False
        self.seen[key] = params
        ok = expected == params
        if not ok:
            self.problems.append(("params", key, expected, params))
        if self.shadow:
            return False
        dep = _NP1_COUPLED.get(key[0])
        if dep is not None:
            # In-place on the output of `dep`: follows `dep`'s decision.
            return (dep,) + tuple(key[1:]) in self.granted
        if ok:
            self.granted.add(key)
        return ok

    def observe(self, key, tensor) -> None:
        if self.shadow:
            self.observed[key] = tensor

    def unseen(self) -> list:
        return [k for k in self.claims if k not in self.seen]


class _Np1Layout:
    """The tables of `_np1_step_prep_kernel` for this runner's buffers and
    metadata builders (built once the builders are bound)."""

    def __init__(self, runner, max_reqs: int = 4) -> None:
        from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
        from vllm.model_executor.layers.attention.sparse_mla_attention import (
            SparseMLACommonMetadataBuilder,
        )
        from vllm.v1.attention.backends.mla import indexer as indexer_mod
        from vllm.v1.attention.backends.utils import PAD_SLOT_ID
        from vllm.v1.worker.gpu import input_batch as ib

        dev = runner.device
        bt = runner.block_tables
        ms = runner.model_state
        q = runner.decode_query_len
        self.q = q
        self.maxr = max_reqs
        self.ok = False
        self.reason = ""
        ng = bt.num_kv_cache_groups
        if ng == 0 or bt.has_sliding_window_groups:
            self.reason = "no or sliding-window kv cache groups"
            return
        out = [0] * ib.NP1_O_LEN
        inp = [0] * ib.NP1_I_LEN
        ints = [0] * ib.NP1_N_LEN
        persist: dict[str, torch.Tensor] = {}

        def put_out(slot, name, t):
            out[slot] = t.data_ptr()
            persist[name] = t

        buf = runner.input_buffers
        put_out(ib.NP1_O_IS_PADDING, "is_padding", buf.is_padding)
        put_out(ib.NP1_O_QSL, "query_start_loc", buf.query_start_loc)
        put_out(ib.NP1_O_POSITIONS, "positions", buf.positions)
        put_out(ib.NP1_O_SEQ_LENS, "seq_lens", buf.seq_lens)
        put_out(ib.NP1_O_INPUT_IDS, "input_ids", buf.input_ids)
        put_out(ib.NP1_O_SLOTS, "slot_mappings", bt.slot_mappings)
        ints[ib.NP1_N_SLOT_STRIDE] = bt.slot_mappings.stride(0)
        rs = runner.req_states
        inp[ib.NP1_I_NC] = rs.num_computed_tokens.gpu.data_ptr()
        inp[ib.NP1_I_LAST] = rs.last_sampled_tokens.data_ptr()
        inp[ib.NP1_I_DRAFT] = rs.draft_tokens.data_ptr()
        ints[ib.NP1_N_DRAFT_STRIDE] = rs.draft_tokens.stride(0)
        if rs.last_sampled_tokens.stride(0) != 1 or rs.draft_tokens.stride(1) != 1:
            self.reason = "request state layout"
            return
        self.has_dcp = runner.dcp_size > 1
        if self.has_dcp:
            put_out(ib.NP1_O_DCP_LOCAL, "dcp_local_seq_lens", buf.dcp_local_seq_lens)
        for g, t in enumerate(bt.input_block_tables):
            persist[f"input_block_table_{g}"] = t

        # Mamba align state (KDA): preprocess, accepted tokens, aligned indices.
        self.has_mamba = bool(getattr(ms, "prefix_caching", False))
        nmg, nslot, mamba_bs, align_bs = 0, 1, 1, 1
        mamba_gids: list[int] = []
        if self.has_mamba:
            ctx = getattr(ms, "_mamba_ctx", None)
            if (
                ctx is None
                or not ctx.is_initialized
                or ctx.replayssm is not None
                or getattr(ms, "_use_replayssm_trackers", False)
                or ms.cache_config.mamba_block_size is None
            ):
                self.reason = "mamba context"
                return
            aligned = ctx.aligned_state_indices
            mamba_gids = list(ctx.mamba_group_ids)
            nmg = len(mamba_gids)
            if nmg != ctx.num_groups or nmg > 8:
                self.reason = "mamba groups"
                return
            nslot = aligned.shape[2]
            mamba_bs = ms.cache_config.mamba_block_size
            align_bs = ctx.block_size
            for i, gid in enumerate(mamba_gids):
                ints[ib.NP1_N_MAMBA_GID + i] = gid
            ints[ib.NP1_N_ALIGNED_S0] = aligned.stride(0)
            ints[ib.NP1_N_ALIGNED_S1] = aligned.stride(1)
            ints[ib.NP1_N_ALIGNED_S2] = aligned.stride(2)
            ints[ib.NP1_N_MAMBA_STRIDE] = ctx.block_table_stride_req
            inp[ib.NP1_I_SIDX] = ms._mamba_state_idx_gpu.data_ptr()
            inp[ib.NP1_I_NACC] = ms.num_accepted_tokens_gpu.data_ptr()
            put_out(ib.NP1_O_SIDX, "mamba_state_idx", ms._mamba_state_idx_gpu)
            put_out(ib.NP1_O_SRC_COL, "mamba_src_col", ms._mamba_src_col_gpu)
            put_out(ib.NP1_O_SRC_OFF, "mamba_src_off", ms._mamba_src_off_gpu)
            put_out(ib.NP1_O_NACC, "num_accepted_tokens", ms.num_accepted_tokens_gpu)
            put_out(ib.NP1_O_ALIGNED, "aligned_state_indices", aligned)
            self.aligned = aligned

        # The metadata builders, in build order.
        self.kda: list = []  # (builder, mamba group index)
        self.indexers: list = []  # (builder, kv group, attention group)
        self.kernel_tables: list = []  # (attention group, kv group)
        self.mla_first = None
        rec_rows = None
        for gid, groups in enumerate(runner.attn_groups):
            for ag in groups:
                b = ag.get_metadata_builder(0)
                if getattr(ag, "kernel_block_size", None) is not None:
                    self.kernel_tables.append((ag, gid))
                if isinstance(b, KimiK3KDAMetadataBuilder):
                    if (
                        not self.has_mamba
                        or gid not in mamba_gids
                        or not b.use_recoverssm
                        or not b.use_full_cuda_graph
                        or b.recoverssm_num_accepted_tokens is None
                        or getattr(b, "recoverssm_record_rows", None) is None
                        or b.spec_state_indices_tensor.shape[1] > nslot
                    ):
                        self.reason = "KDA builder not served"
                        return
                    self.kda.append((b, mamba_gids.index(gid)))
                    if rec_rows is None:
                        rec_rows = b.recoverssm_record_rows
                    elif rec_rows is not b.recoverssm_record_rows:
                        self.reason = "per-builder record rows"
                        return
                elif isinstance(b, indexer_mod.DeepseekV32IndexerMetadataBuilder):
                    self.indexers.append((b, gid, ag))
                elif (
                    isinstance(b, SparseMLACommonMetadataBuilder)
                    and self.mla_first is None
                ):
                    self.mla_first = b
        if len(self.kda) > 4 or len(self.indexers) > 2 or len(self.kernel_tables) > 8:
            self.reason = "too many builders"
            return
        for k, (b, gi) in enumerate(self.kda):
            s = b.spec_state_indices_tensor
            put_out(ib.NP1_O_KDA + 3 * k, f"kda{k}_state", s)
            put_out(ib.NP1_O_KDA + 3 * k + 1, f"kda{k}_qsl", b.spec_query_start_loc)
            put_out(ib.NP1_O_KDA + 3 * k + 2, f"kda{k}_accepted", b.num_accepted_tokens)
            inp[ib.NP1_I_KDA_NACC + k] = b.recoverssm_num_accepted_tokens.data_ptr()
            ints[ib.NP1_N_KDA + 4 * k] = gi
            ints[ib.NP1_N_KDA + 4 * k + 1] = s.stride(0)
            ints[ib.NP1_N_KDA + 4 * k + 2] = s.stride(1)
            ints[ib.NP1_N_KDA + 4 * k + 3] = s.shape[1]
        self.has_rec_rows = rec_rows is not None
        if rec_rows is not None:
            put_out(ib.NP1_O_REC_ROWS, "record_rows", rec_rows)
        self.has_rpt = self.mla_first is not None
        if self.mla_first is not None:
            put_out(
                ib.NP1_O_REQ_PER_TOKEN,
                "req_id_per_token",
                self.mla_first.req_id_per_token_buffer,
            )
        widths = [t.shape[1] for t in bt.input_block_tables]
        kt_of: dict[int, tuple[int, int]] = {}
        for m, (ag, gid) in enumerate(self.kernel_tables):
            nb = ag.kv_cache_spec.block_size // ag.kernel_block_size
            alpha = ag.kernel_block_stride or nb
            kt = ag.kernel_block_table[0]
            put_out(ib.NP1_O_KT + m, f"kernel_table{m}", kt)
            ints[ib.NP1_N_KT + 5 * m] = gid
            ints[ib.NP1_N_KT + 5 * m + 1] = nb
            ints[ib.NP1_N_KT + 5 * m + 2] = alpha
            ints[ib.NP1_N_KT + 5 * m + 3] = kt.stride(0)
            ints[ib.NP1_N_KT + 5 * m + 4] = widths[gid] * nb
            if kt.shape[1] < widths[gid] * nb:
                self.reason = "kernel table width"
                return
            kt_of[id(ag)] = (nb, alpha)
        self.idx_dcp = False
        self.idx_slots = False
        for k, (b, gid, ag) in enumerate(self.indexers):
            if (
                not b.supports_varlen
                or b.compress_ratio != 1
                or b.use_adaptive_verification
                or b.use_pcp
                or b.dcp_world_size != runner.dcp_size
                or b.cp_kv_cache_interleave_size != runner.cp_interleave
                or (runner.dcp_size > 1 and not indexer_mod._FUSED_DCP_LOCALIZE)
            ):
                self.reason = "indexer builder not served"
                return
            nb, alpha = kt_of.get(id(ag), (1, 1))
            base = ib.NP1_O_IDX + 8 * k
            put_out(base, f"idx{k}_seq", b.decode_seq_lens_buffer)
            put_out(base + 1, f"idx{k}_bt", b.expanded_block_table_buffer)
            put_out(base + 2, f"idx{k}_lens", b.decode_lens_buffer)
            put_out(base + 3, f"idx{k}_ind", b.decode_indices_buffer)
            put_out(base + 4, f"idx{k}_perreq", b.per_req_decode_lens_buffer)
            if runner.dcp_size > 1:
                put_out(base + 5, f"idx{k}_global", b.global_decode_seq_lens_buffer)
            sm = getattr(b, "slot_mapping_buffer", None)
            if sm is not None:
                put_out(base + 6, f"idx{k}_slots", sm)
            ints[ib.NP1_N_IDX + 8 * k] = gid
            ints[ib.NP1_N_IDX + 8 * k + 1] = b.expanded_block_table_buffer.stride(0)
            ints[ib.NP1_N_IDX + 8 * k + 2] = widths[gid] * nb
            ints[ib.NP1_N_IDX + 8 * k + 3] = b.decode_seq_lens_buffer.numel()
            ints[ib.NP1_N_IDX + 8 * k + 4] = nb
            ints[ib.NP1_N_IDX + 8 * k + 5] = alpha
            ints[ib.NP1_N_IDX + 8 * k + 6] = b.kv_cache_spec.block_size
            ints[ib.NP1_N_IDX + 8 * k + 7] = sm.numel() if sm is not None else 0
            if b.expanded_block_table_buffer.shape[1] < widths[gid] * nb:
                self.reason = "indexer block table width"
                return
            self.idx_dcp = runner.dcp_size > 1
            if k == 0:
                self.idx_slots = sm is not None
            elif self.idx_slots != (sm is not None):
                self.reason = "indexer slot mappings"
                return
        self.persist = persist
        self.out_list = out
        self.in_list = inp
        self.int_list = ints
        self.out_tab = torch.tensor(out, dtype=torch.int64, device=dev)
        self.in_tab = torch.tensor(inp, dtype=torch.int64, device=dev)
        self.int_tab = torch.tensor(ints, dtype=torch.int64, device=dev)
        arena = ib.np1_arena_layout(q, self.maxr)
        self.arena = arena
        chunk = 4096
        cap = max(
            [b.decode_seq_lens_buffer.numel() for b, _, _ in self.indexers]
            + [ints[ib.NP1_N_IDX + 8 * k + 7] for k in range(len(self.indexers))]
            + [1]
        )
        self.nch = triton.cdiv(bt.slot_mappings.shape[1], chunk)
        self.nch_idx = triton.cdiv(cap, chunk)
        block = 1024
        self.kt_ch = max(
            [
                triton.cdiv(ints[ib.NP1_N_KT + 5 * m + 4], block)
                for m in range(len(self.kernel_tables))
            ]
            + [1]
        )
        self.ebt_ch = max(
            [
                triton.cdiv(ints[ib.NP1_N_IDX + 8 * k + 2], block)
                for k in range(len(self.indexers))
            ]
            + [1]
        )
        self.ng = ng
        self.nkt = len(self.kernel_tables)
        self.nib = len(self.indexers)
        import vllm.envs as envs

        self.consts = dict(
            Q=q,
            NR=self.maxr,
            BT=triton.next_power_of_2(self.maxr * q),
            BR=triton.next_power_of_2(self.maxr + 1),
            NG=ng,
            NMG=nmg,
            NSLOT=nslot,
            NSLOT_P2=triton.next_power_of_2(nslot),
            MAMBA_BS=mamba_bs,
            ALIGN_BS=align_bs,
            NKB=len(self.kda),
            NIB=self.nib,
            NKT=self.nkt,
            IDX_DCP=self.idx_dcp,
            IDX_SLOTS=self.idx_slots,
            SKIP_PADDING=bool(envs.VLLM_MOE_SKIP_PADDING),
            HAS_MAMBA=self.has_mamba,
            HAS_DCP=self.has_dcp,
            HAS_REC_ROWS=self.has_rec_rows,
            HAS_REQ_PER_TOKEN=self.has_rpt,
            CP_SIZE=bt.cp_size,
            CP_INTERLEAVE=bt.cp_interleave,
            PAD_ID=PAD_SLOT_ID,
            A_IDX=arena["idx"],
            A_CU=arena["cu"],
            A_EIDX=arena["eidx"],
            A_LOGITS=arena["logits"],
            A_EPOS=arena["epos"],
            A_NACC=arena["nacc"],
            A_NCOMP=arena["ncomp"],
            CHUNK=chunk,
            NCH=self.nch,
            NCH_IDX=self.nch_idx,
            KT_CH=self.kt_ch,
            EBT_CH=self.ebt_ch,
            BLOCK=block,
            num_warps=4,
        )
        self.skip_padding = self.consts["SKIP_PADDING"]
        self.compiled = None
        self.const_values: list = []
        self.ok = True

    def describe(self) -> str:
        return (
            f"{self.ng} kv cache groups, mamba {self.has_mamba} "
            f"({self.consts['NMG']} groups, {self.consts['NSLOT']} slots), "
            f"{len(self.kda)} KDA builders, {self.nib} indexer builders "
            f"(slots {self.idx_slots}, dcp {self.idx_dcp}), {self.nkt} kernel "
            f"tables, record rows {self.has_rec_rows}, req-per-token {self.has_rpt}, "
            f"request slots {self.maxr}"
        )

    def claims(self, runner, num_reqs: int, idx_ptr: int) -> dict:
        """Each claimed launch site's parameters this step (as the stock call
        would pass them). Only the request-slot tensor changes between steps
        of one request count."""
        cache = self.__dict__.setdefault("_claims_cache", {})
        base = cache.get(num_reqs)
        if base is None:
            base = cache[num_reqs] = self._claims(runner, num_reqs, 0)
        c = dict(base)
        if self.has_mamba:
            c[("nacc",)] = (num_reqs, idx_ptr)
        if self.has_rec_rows:
            c[("rows", self.persist["record_rows"].data_ptr())] = (num_reqs, idx_ptr)
        return c

    def _claims(self, runner, num_reqs: int, idx_ptr: int) -> dict:
        from vllm.v1.worker.gpu import input_batch as ib

        bt = runner.block_tables
        buf = runner.input_buffers
        t = num_reqs * self.q
        qsl = buf.query_start_loc.data_ptr()
        seq = buf.seq_lens.data_ptr()
        c: dict = {}
        if self.has_mamba:
            c[("nacc",)] = (num_reqs, idx_ptr)
            c[("aligned",)] = (num_reqs, seq)
            a = self.aligned
            for b, gi in self.kda:
                s = b.spec_state_indices_tensor
                c[("stage", s.data_ptr())] = (
                    num_reqs,
                    num_reqs,
                    a.data_ptr() + gi * a.stride(0) * a.element_size(),
                    a.stride(1),
                    a.stride(2),
                    qsl,
                    b.recoverssm_num_accepted_tokens.data_ptr(),
                    b.spec_query_start_loc.data_ptr(),
                    b.num_accepted_tokens.data_ptr(),
                    s.shape[1],
                )
        c[("ncomp",)] = (num_reqs, seq, qsl)
        if self.has_rec_rows:
            rows = self.persist["record_rows"]
            c[("rows", rows.data_ptr())] = (num_reqs, idx_ptr)
        for ag, gid in self.kernel_tables:
            src = bt.input_block_tables[gid]
            nb = ag.kv_cache_spec.block_size // ag.kernel_block_size
            c[("kbt", ag.kernel_block_table[0].data_ptr())] = (
                src.data_ptr(),
                num_reqs,
                src.shape[1],
                nb,
                ag.kernel_block_stride or nb,
            )
        sm = self.persist["slot_mappings"]
        for k, (b, gid, ag) in enumerate(self.indexers):
            kt = ag.kernel_block_table
            table = (
                kt[0]
                if getattr(ag, "kernel_block_size", None) is not None
                else bt.input_block_tables[gid]
            )
            cols = self.int_list[ib.NP1_N_IDX + 8 * k + 2]
            if self.idx_slots:
                c[("cslot", b.slot_mapping_buffer.data_ptr())] = (
                    t,
                    sm.data_ptr() + gid * sm.stride(0) * sm.element_size(),
                    qsl,
                    seq,
                    table.data_ptr(),
                    table.stride(0),
                    b.kv_cache_spec.block_size,
                    1,
                    b.dcp_world_size,
                    b.cp_kv_cache_interleave_size,
                )
            dsl = b.decode_seq_lens_buffer
            c[("idxmd", dsl.data_ptr())] = (
                qsl,
                seq,
                table.data_ptr(),
                num_reqs,
                t,
                dsl.numel(),
                table.stride(0),
                b.expanded_block_table_buffer.stride(0),
                cols,
            )
            if self.idx_dcp:
                c[("dcploc", dsl.data_ptr())] = (
                    t,
                    b.global_decode_seq_lens_buffer.data_ptr(),
                    b.dcp_world_size,
                    b.dcp_rank,
                    b.cp_kv_cache_interleave_size,
                )
        if self.has_rpt:
            out = self.mla_first.req_id_per_token_buffer
            c[("t2r", out.data_ptr())] = (qsl, num_reqs, t, t)
        return c


class _Np1Runner:
    """The runner side of K31_NP1: mode, eligibility, the launch, the fast
    InputBatch, and the comparison mode's bookkeeping."""

    def __init__(self) -> None:
        import os

        self.env_mode = _np1_env_mode()
        self.switch = os.environ.get("K31_NP1_SWITCH") or None
        ll = envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
        self.wide = os.environ.get("K31_S21N8", "1" if ll else "0") == "1"
        self.max_reqs = min(
            max(_env_int("K31_NP1_MAX_REQS", 8 if ll else 3), 1), 8 if self.wide else 4
        )
        self.neg = os.environ.get("K31_NP1_CHECK_NEG", "0") not in ("", "0")
        self.fast_launch = os.environ.get("K31_NP1_FAST_LAUNCH", "1") not in ("", "0")
        self.mode = self.env_mode
        self._switch_t = 0.0
        self._switch_mtime = None
        self.layout: _Np1Layout | None = None
        self.layout_failed = False
        self.stats = dict(
            fast=0, checked=0, ineligible=0, problems=0, unseen=0,
            mismatched_steps=0, neg=0, neg_caught=0,
        )  # fmt: skip
        self.mm_names: list[str] = []
        self.mm_total = None
        self.last_log = 0

    def current_mode(self) -> str | None:
        if self.env_mode is None:
            return None
        if self.switch is not None:
            import os
            import time

            now = time.monotonic()
            if now - self._switch_t > 0.2:
                self._switch_t = now
                try:
                    st = os.stat(self.switch)
                    if st.st_mtime_ns != self._switch_mtime:
                        self._switch_mtime = st.st_mtime_ns
                        with open(self.switch) as f:
                            word = f.read().strip()
                        if word in ("off", "on", "check"):
                            if word != self.mode:
                                self._maybe_log(force=True)
                                logger.info("K31_NP1 mode: %s -> %s", self.mode, word)
                            self.mode = word
                except OSError:
                    pass
        return self.mode

    def _eligible(self, runner, so, brs, bd, nreq: int, q: int) -> bool:
        """A uniform speculative decode step of 1..max_reqs requests in a FULL
        graph, without the features whose preparation the kernel does not do."""
        if nreq < 1 or nreq > self.max_reqs:
            return False
        if brs.has_prefill or brs.num_draft_tokens_np is None:
            return False
        if bd.cg_mode != CUDAGraphMode.FULL or bd.num_ubatches != 1:
            return False
        t = nreq * q
        if (bd.num_reqs or nreq) != nreq or bd.num_tokens != t or brs.num_tokens != t:
            return False
        if (
            runner.pcp_manager is not None
            or runner.use_pp
            or runner.lora_config
            or runner.adaptive_verification is not None
            or runner.fast_prefill is not None
            or runner.model_config.rswa_window is not None
            or runner.model_state.num_new_sampled_tokens_per_step != 1
            or not so.scheduled_spec_decode_tokens
        ):
            return False
        if not (brs.num_scheduled_tokens == q).all():
            return False
        return bool((brs.num_draft_tokens_np == q - 1).all())

    def _get_layout(self, runner, mode):
        lay = self.layout
        if lay is not None or self.layout_failed:
            return lay
        from vllm.v1.worker.gpu import input_batch as ib

        wide = self.wide and runner.parallel_config.tensor_parallel_size <= 8
        lay = _Np1Layout(runner, ib.NP1_MAX_REQS_WIDE if wide else ib.NP1_MAX_REQS)
        if not lay.ok:
            if lay.reason == "KDA builder not served" and self.stats["ineligible"] < 64:
                return None  # builders not bound yet: retry on a later step
            self.layout_failed = True
            logger.warning("K31_NP1 stays off: %s", lay.reason)
            return None
        self.layout = lay
        logger.info("K31_NP1 (%s): %s", mode, lay.describe())
        return lay

    def begin(self, runner, so, brs, bd):
        """This step's plan (fast path or comparison), or None (stock path)."""
        mode = self.current_mode()
        if mode is None or mode == "off":
            return None
        q = runner.decode_query_len
        nreq = len(brs.req_ids)
        if not self._eligible(runner, so, brs, bd, nreq, q):
            self.stats["ineligible"] += 1
            return None
        lay = self._get_layout(runner, mode)
        if lay is None:
            return None
        if nreq > lay.maxr:
            self.stats["ineligible"] += 1
            return None
        shadow = mode == "check"
        dev = runner.device
        arena = torch.empty(lay.arena["len"], dtype=torch.int64, device=dev)
        bt = runner.block_tables
        num_rows = max(nreq, bt._num_dirty_rows)
        out_tab, dst_ptrs, copies = lay.out_tab, bt.input_block_table_ptrs, None
        if shadow:
            # Run on copies of the outputs (their contents now: the stock path
            # leaves untouched entries as they are, so must the kernel).
            copies = {n: t.clone() for n, t in lay.persist.items()}
            moved = {t.data_ptr(): copies[n].data_ptr() for n, t in lay.persist.items()}
            out_list = [moved.get(p, p) if p else 0 for p in lay.out_list]
            out_tab = torch.tensor(out_list, dtype=torch.int64, device=dev)
            dst_ptrs = torch.tensor(
                [copies[f"input_block_table_{g}"].data_ptr() for g in range(lay.ng)],
                dtype=torch.uint64,
                device=dev,
            )
        idx = [int(x) for x in brs.idx_mapping_np] + [-1] * (8 - nreq)
        nb = bt.num_blocks.gpu
        args = (
            out_tab, lay.in_tab, lay.int_tab, arena, nb, nb.stride(0),
            runner.req_states.prefill_len.gpu, bt.block_table_ptrs, dst_ptrs,
            bt.block_table_strides, bt.block_sizes_tensor, bt.slot_mapping_enabled,
            bt.dcp_sharded, nreq, num_rows, idx[0], idx[1], idx[2], idx[3], idx[4],
            idx[5], idx[6], idx[7], runner.input_buffers.seq_lens.shape[0],
            bt.slot_mappings.shape[1],
            runner.dcp_size, runner.dcp_rank, runner.cp_interleave,
        )  # fmt: skip
        grid = _np1_grid(lay, nreq, num_rows)
        if lay.compiled is not None:
            # The compiled kernel's own launcher: every argument keeps the
            # specialization it was compiled for (16-byte aligned tensors,
            # unspecialized integers).
            lay.compiled[(grid[0], 1, 1)](*args, *lay.const_values)
        else:
            k = _np1_step_prep_kernel[grid](*args, **lay.consts)
            if self.fast_launch and k is not None:
                names = _np1_step_prep_kernel.arg_names[len(args) :]
                lay.const_values = [lay.consts[n] for n in names]
                lay.compiled = k
        a = lay.arena
        t = nreq * q
        tensors = dict(
            idx=arena[a["idx"] : a["idx"] + nreq],
            cu=arena[a["cu"] :].view(torch.int32)[: nreq + 1],
            eidx=arena[a["eidx"] : a["eidx"] + t],
            logits=arena[a["logits"] : a["logits"] + t],
            epos=arena[a["epos"] :].view(torch.int32)[:t],
            nacc=arena[a["nacc"] :].view(torch.int32)[:nreq],
            ncomp=arena[a["ncomp"] :].view(torch.int32)[:nreq],
        )
        if shadow:
            plan = _Np1Plan({}, tensors, True)
            plan.check = (copies, arena)
            plan.input_batch = self._input_batch(runner, so, brs, bd, tensors)
            if self.neg and (self.stats["checked"] + 1) % 100 == 0:
                copies["positions"][0] += 1  # negative control: must be caught
            return plan
        bt._num_dirty_rows = nreq
        if runner._drs is not None:  # K31_DRS keeps the captured arena
            runner._np1_last_tensors = tensors
        plan = _Np1Plan(
            lay.claims(runner, nreq, tensors["idx"].data_ptr()), tensors, False
        )
        plan.input_batch = self._input_batch(runner, so, brs, bd, tensors)
        plan.block_tables = tuple(b[:nreq] for b in bt.input_block_tables)
        plan.slot_mappings = bt.slot_mappings[:, :t]
        self.stats["fast"] += 1
        return plan

    def _input_batch(self, runner, so, brs, bd, tensors) -> InputBatch:
        """`GPUModelRunner.prepare_inputs` of an eligible step, with the device
        tensors the kernel wrote."""
        buf = runner.input_buffers
        req_ids = brs.req_ids
        nreq = len(req_ids)
        num_tokens = brs.num_tokens
        nsched = brs.num_scheduled_tokens
        idx_np = brs.idx_mapping_np
        ndraft = brs.num_draft_tokens_np
        total_draft = int(ndraft.sum())
        cu_np = np.empty(nreq + 1, dtype=np.int32)
        cu_np[0] = 0
        np.cumsum(ndraft + 1, out=cu_np[1:])
        qsl_np = np.empty(runner.max_num_reqs + 1, dtype=np.int32)
        qsl_np[0] = 0
        np.cumsum(nsched, out=qsl_np[1 : nreq + 1])
        qsl_np[nreq + 1 :] = num_tokens
        nc_np = runner.req_states.num_computed_tokens_np[idx_np]
        ub_np = np.zeros(nreq, dtype=np.int32)
        np.add(nc_np, nsched, out=ub_np)
        return InputBatch(
            req_ids=req_ids,
            num_reqs=nreq,
            num_reqs_after_padding=nreq,
            idx_mapping=tensors["idx"],
            idx_mapping_np=idx_np,
            expanded_idx_mapping=tensors["eidx"],
            expanded_local_pos=tensors["epos"],
            num_scheduled_tokens=nsched,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens,
            num_draft_tokens=total_draft,
            num_draft_tokens_per_req=ndraft,
            num_admitted_draft_tokens=None,
            query_start_loc=buf.query_start_loc[: nreq + 1],
            query_start_loc_np=qsl_np[: nreq + 1],
            seq_lens=buf.seq_lens[:nreq],
            seq_lens_cpu_upper_bound=torch.from_numpy(ub_np),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=nc_np,
            prefill_len_np=brs.prefill_len_np,
            num_computed_prefill_tokens_np=brs.num_computed_prefill_tokens_np,
            is_prefilling_np=brs.is_prefilling_np,
            has_prefill=brs.has_prefill,
            prefill_runs_as_decode_np=brs.prefill_runs_as_decode_np,
            decode_graph_eligible=brs.decode_graph_eligible,
            max_seq_len_np=brs.max_seq_len_np,
            input_ids=buf.input_ids[:num_tokens],
            positions=buf.positions[:num_tokens],
            is_padding=buf.is_padding[:num_tokens],
            logits_indices=tensors["logits"],
            cu_num_logits=tensors["cu"],
            cu_num_logits_np=cu_np,
            has_structured_output_reqs=so.has_structured_output_requests,
            prompt_lens=None,
            fast_prefill=None,
            max_query_len=None,
        )

    def stock_inputs_ready(self, runner, plan, input_batch) -> None:
        """Comparison mode: the claims as the stock call sites will pass them."""
        lay = self.layout
        plan.claims = lay.claims(
            runner, input_batch.num_reqs, input_batch.idx_mapping.data_ptr()
        )

    def finish(self, runner, plan, ib_s) -> None:
        lay = self.layout
        unseen = plan.unseen()
        if plan.problems or unseen:
            self.stats["problems"] += len(plan.problems)
            self.stats["unseen"] += len(unseen)
            if self.stats["problems"] + self.stats["unseen"] <= 20:
                logger.warning(
                    "K31_NP1 claim problems: %s unseen: %s",
                    plan.problems[:4],
                    unseen[:4],
                )
        if not plan.shadow:
            self._maybe_log()
            return
        # Comparison: every output, bit for bit.
        copies, arena = plan.check
        mine = plan.input_batch
        pairs: list = []
        names: list = []
        for n, real in lay.persist.items():
            names.append(n)
            pairs.append((copies[n], real))
        tens = plan.tensors
        for n, real in (
            ("idx_mapping", ib_s.idx_mapping),
            ("cu_num_logits", ib_s.cu_num_logits),
            ("expanded_idx_mapping", ib_s.expanded_idx_mapping),
            ("expanded_local_pos", ib_s.expanded_local_pos),
            ("logits_indices", ib_s.logits_indices),
        ):
            names.append(n)
            pairs.append(
                (
                    tens[
                        {
                            "idx_mapping": "idx",
                            "cu_num_logits": "cu",
                            "expanded_idx_mapping": "eidx",
                            "expanded_local_pos": "epos",
                            "logits_indices": "logits",
                        }[n]
                    ],
                    real,
                )
            )
        for key, n in ((("nacc",), "nacc"), (("ncomp",), "ncomp")):
            obs = plan.observed.get(key)
            names.append(n)
            pairs.append((tens[n], obs))
        diffs = []
        host_bad = 0
        for a, b in pairs:
            if b is None or a.shape != b.shape or a.dtype != b.dtype:
                host_bad += 1
                diffs.append(torch.ones((), dtype=torch.int64, device=a.device))
            else:
                diffs.append((a != b).sum())
        # The host fields of the fast InputBatch.
        for f in (
            "num_reqs", "num_reqs_after_padding", "num_tokens",
            "num_tokens_after_padding", "num_draft_tokens", "has_prefill",
            "decode_graph_eligible", "max_query_len",
        ):  # fmt: skip
            if getattr(mine, f) != getattr(ib_s, f):
                host_bad += 1
        for f in (
            "idx_mapping_np", "num_scheduled_tokens", "num_draft_tokens_per_req",
            "query_start_loc_np", "num_computed_tokens_np", "prefill_len_np",
            "num_computed_prefill_tokens_np", "is_prefilling_np", "cu_num_logits_np",
        ):  # fmt: skip
            x, y = getattr(mine, f), getattr(ib_s, f)
            if x is None or y is None:
                host_bad += int((x is None) != (y is None))
            elif x.shape != y.shape or not np.array_equal(x, y):
                host_bad += 1
        if not torch.equal(
            mine.seq_lens_cpu_upper_bound, ib_s.seq_lens_cpu_upper_bound
        ):
            host_bad += 1
        for f in (
            "query_start_loc",
            "seq_lens",
            "input_ids",
            "positions",
            "is_padding",
        ):
            x, y = getattr(mine, f), getattr(ib_s, f)
            if x.data_ptr() != y.data_ptr() or x.shape != y.shape:
                host_bad += 1
        counts = torch.stack(diffs)
        if self.mm_total is None or self.mm_names != names:
            self.mm_names = names
            self.mm_total = torch.zeros(
                len(names), dtype=torch.int64, device=counts.device
            )
        self.mm_total += counts
        self.stats["checked"] += 1
        key = f"checked_r{mine.num_reqs}"
        self.stats[key] = self.stats.get(key, 0) + 1
        bad_claims = len(plan.problems) + len(unseen)
        neg_step = self.neg and self.stats["checked"] % 100 == 0
        per_name = counts.tolist()
        step_bad = sum(per_name)
        if neg_step:
            self.stats["neg"] += 1
            pos = per_name[names.index("positions")]
            self.stats["neg_caught"] += int(pos > 0)
            step_bad -= pos
            self.mm_total[names.index("positions")] -= pos
        if step_bad or host_bad or bad_claims:
            self.stats["mismatched_steps"] += 1
            if self.stats["mismatched_steps"] <= 20:
                logger.warning(
                    "K31_NP1 check: step mismatch: device %s host %d claims %d (%s)",
                    {n: int(c) for n, c in zip(names, per_name) if c},
                    host_bad,
                    bad_claims,
                    plan.problems[:2] + unseen[:2],
                )
        self._maybe_log()

    def _maybe_log(self, force: bool = False) -> None:
        n = self.stats["fast"] + self.stats["checked"]
        if force or n in (1, 10, 100) or n - self.last_log >= 1000:
            self.last_log = n
            mm = ""
            if self.mm_total is not None:
                tot = self.mm_total.tolist()
                mm = " mismatches %d %s" % (
                    sum(tot),
                    {k: v for k, v in zip(self.mm_names, tot) if v},
                )
            logger.info("K31_NP1 stats %s%s", self.stats, mm)


def _np1_grid(lay: _Np1Layout, nreq: int, num_rows: int) -> tuple[int]:
    c = lay.consts
    return np1_grid(
        lay.ng, c["NMG"], c["NKB"], lay.nib, lay.nkt, lay.nch, lay.nch_idx,
        nreq, num_rows, lay.q, lay.kt_ch, lay.ebt_ch,
    )  # fmt: skip


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync_state: DPSyncState | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    num_spec_tokens_to_schedule: int


class BatchReqState(NamedTuple):
    """CPU request state for a scheduled batch, in batch (sorted) order."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs]
    # May be less than scheduler_output.total_num_scheduled_tokens:
    # adaptive verification trims the draft budget before running.
    num_tokens: int
    num_draft_tokens_np: np.ndarray | None  # [num_reqs], None if no drafts
    idx_mapping_np: np.ndarray  # [num_reqs]
    prefill_len_np: np.ndarray  # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]
    is_prefilling_np: np.ndarray  # [num_reqs]
    max_seq_len_np: np.ndarray | None  # [num_reqs], None in non-pp case
    has_prefill: bool
    prefill_runs_as_decode_np: np.ndarray | None  # [num_reqs]
    decode_graph_eligible: bool


def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
) -> list[str]:
    # Order verification/decode -> short_extend -> prefill;
    # split_decodes_and_prefills relies on decode-like requests leading.
    key = lambda r: (
        not draft_tokens.get(r),
        (num := num_tokens_per_req[r]) != decode_query_len,
        num,
    )
    return sorted(num_tokens_per_req, key=key)
