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

import functools
import gc
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn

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
from vllm.distributed.aux_output_connector.worker import (
    AuxOutputWorkerConnector,
    attach_aux_output_connector,
)
from vllm.distributed.parallel_state import (
    check_parallel_groups_used,
    get_dcp_group,
    get_pp_group,
    get_tp_group,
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
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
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
from vllm.v1.worker.gpu.ec_connector import get_ec_connector
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.host_pinned_kv import alloc_registered_host_tensor
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    post_update,
    post_update_num_computed_tokens,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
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
from vllm.v1.worker.gpu.spec_decode.av_profiler import (
    run_adaptive_verification_profiling,
)
from vllm.v1.worker.gpu.spec_decode.draft_early_exit import DraftEarlyExit
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
)
from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
    DummyMambaSlotPlan,
    _plan_dummy_writable_blocks,
    populate_dummy_mamba_state_slots,
    set_dummy_probe_context,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.tree_core import (
    SpecTreeInputs,
    TreeRejectionSampler,
    bind_tree_attention_layers,
    build_dummy_tree_probe_paths,
    clear_tree_kv_commit_ptr_cache,
    commit_accepted_tree_states,
    create_tree_verifier,
    validate_tree_runner_config,
)
from vllm.v1.worker.gpu.spec_decode.utils import (
    DraftTokensHandler,
    get_drafter_hidden_states,
)
from vllm.v1.worker.gpu.spec_decode.verification_plan import (
    DPModeForecast,
    ProposalMode,
    StepVerificationPlan,
    VerifyLayout,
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

logger = init_logger(__name__)


class GPUModelRunner(LoRAModelRunnerMixin):
    spec_tree_inputs: SpecTreeInputs | None = None
    adaptive_verification: AdaptiveVerificationManager | None = None
    _probe_mamba_plan: DummyMambaSlotPlan | None = None
    _probe_pool0_ref_shape: tuple[int, int] = (0, 1)

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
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
        self.dcp_size = self.parallel_config.max_dcp_size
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
        if (
            self.speculative_config is not None
            and self.speculative_config.tree_num_drafts is not None
        ):
            validate_tree_runner_config(self.vllm_config)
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
        self._probe_kv_touched_ranges: dict[int, int] | None = None
        self._probe_mamba_plan: DummyMambaSlotPlan | None = None
        self._probe_pool0_ref_shape: tuple[int, int] = (0, 1)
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
        self.spec_tree_inputs: SpecTreeInputs | None = None
        self.tree_rejection_sampler: TreeRejectionSampler | None = None
        self._tree_attn_layers: list[tuple[int, str, Any, Any]] = []
        self._force_ordinary_verify: bool = False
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
        self._dummy_opts: _DummyRunOptions | None = None

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)
        # The AuxOutput Connector owns R3 capture, copying, and storage.
        self.aux_output_connector: AuxOutputWorkerConnector | None = None

        set_offloader(create_offloader(self.vllm_config.offload_config))

    @contextmanager
    def ordinary_verify_warmup(self) -> Generator[None, None, None]:
        """Temporarily route warmup steps through ordinary causal verification."""
        prev = self._force_ordinary_verify
        self._force_ordinary_verify = True
        try:
            yield
        finally:
            self._force_ordinary_verify = prev

    @property
    def supports_mixed_prefill_tree_verify(self) -> bool:
        """Whether target attention supports TREE verification alongside prefill."""
        return (
            self.spec_tree_inputs is None
            or self.model_state.supports_mixed_prefill_tree_verify
        )

    def get_tree_scratch_memory_bytes(self) -> int:
        """Exact persistent GPU bytes required for tree KV scratch buffers."""
        if self.spec_tree_inputs is None:
            return 0
        return self.spec_tree_inputs.scratch_bytes(
            self.max_num_tokens, self.dtype, model_state=self.model_state
        )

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
            check_parallel_groups_used(self.model, self.parallel_config)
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
            self.spec_tree_inputs, self.tree_rejection_sampler = create_tree_verifier(
                self.vllm_config,
                self.speculator,
                self.sampler,
                self.model_state,
                self.max_num_reqs,
                self.num_speculative_steps + 1,
                self.dtype,
                self.device,
                batch_sharded=self.batch_sharder is not None,
                has_custom_logits_processors=bool(custom_logits_processors),
                has_custom_sampler=custom is not None,
                draft_layer_names=(
                    set(self.speculator.draft_attn_layer_names)
                    if isinstance(self.speculator, DraftModelSpeculator)
                    else frozenset()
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
            enable_adaptive_verification=bool(
                self.speculator is not None
                and self.speculator.enable_adaptive_verification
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
            is_tree_mode=self.spec_tree_inputs is not None,
            dp_size=self.vllm_config.parallel_config.data_parallel_size,
            supports_chain_mode=bool(
                self.speculator is not None and self.speculator.supports_dual_chain_mode
            ),
            chain_num_drafts=(
                self.speculator.chain_num_drafts if self.speculator is not None else 0
            ),
            supports_mixed_prefill_tree_verify=self.supports_mixed_prefill_tree_verify,
            temperature_np=(
                self.sampler.sampling_states.temperature.np
                if self.sampler is not None and hasattr(self.sampler, "sampling_states")
                else None
            ),
        )
        if self.adaptive_verification is not None and self.draft_early_exit is not None:
            self.adaptive_verification.enable_draft_early_exit(self.draft_early_exit)

        self.block_tables = BlockTables(
            block_sizes=[g.block_size for g in kv_cache_groups],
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
            device=self.device,
            target_layer_names=target_attn_layer_names,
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
        if self.adaptive_verification is not None and (
            not cudagraph_mode.has_full_cudagraphs()
            or not self.vllm_config.get_varlen_decode_cudagraph_token_sizes(
                self.decode_query_len
            )
        ):
            raise ValueError(
                "Adaptive verification requires non-empty full decode CUDA "
                f"graphs, but resolved cudagraph_mode={cudagraph_mode.name} "
                "with no varlen decode capture sizes. Pass "
                "enable_adaptive_verification=false in the speculative config."
            )
        ordinary_decode_query_len = (
            self.model_state.num_new_sampled_tokens_per_step
            + self.speculator.chain_num_drafts
            if (
                self.speculator is not None and self.speculator.supports_dual_chain_mode
            )
            else None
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
            enable_tree_verify=self.spec_tree_inputs is not None,
            ordinary_decode_query_len=ordinary_decode_query_len,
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

        if self.spec_tree_inputs is not None:
            self._tree_attn_layers = bind_tree_attention_layers(
                self.vllm_config,
                self.attn_groups,
                target_attn_layer_names,
                self.max_num_tokens,
                self.dtype,
                self.device,
                target_impls=self.spec_tree_inputs._target_impls,
                model_state=self.model_state,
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
            if (connector := attach_aux_output_connector(self)) is not None:
                connector.initialize_output_storage(kv_cache_config)

    def _build_kv_block_zeroer(self, *, include_draft: bool = False) -> KVBlockZeroer:
        draft_attn_groups = (
            self.speculator.attn_groups
            if include_draft and isinstance(self.speculator, DraftModelSpeculator)
            else []
        )
        return KVBlockZeroer(
            self.device,
            attn_groups_iter=(
                g for groups in self.attn_groups + draft_attn_groups for g in groups
            ),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    def _init_kv_zero_meta(self) -> None:
        """Build KV-block zeroing metadata; invoked from gpu_worker."""
        self.kv_block_zeroer = self._build_kv_block_zeroer()

    def _dummy_probe_extra_write_tokens(self) -> int:
        if self.speculator is None or self.speculative_config is None:
            return 0
        return max(
            int(self.speculative_config.max_num_new_slots_for_drafting),
            int(self.speculator.num_query_per_req),
        )

    def _broadcast_tree_proposal(
        self,
        draft_tokens: torch.Tensor,
        num_reqs: int,
        *,
        include_tree_parents: bool = True,
    ) -> torch.Tensor:
        """Broadcast authoritative proposal tokens, parents, and scores from rank 0."""
        assert self.speculator is not None
        tp_group = get_tp_group()
        draft_tokens = draft_tokens.contiguous()
        tp_group.broadcast(draft_tokens, src=0)
        if include_tree_parents:
            parents = self.speculator.tree_parents_out
            if parents is not None:
                tp_group.broadcast(parents[:num_reqs], src=0)
        if (
            self.adaptive_verification is not None
            and (confs := self.speculator.draft_token_confidence_probs) is not None
        ):
            tp_group.broadcast(confs[:num_reqs], src=0)
        return draft_tokens

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        num_reqs: int | None = None,
        skip_eplb: bool = False,
        is_profile: bool = False,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
        num_active_loras: int | None = None,
        allow_skip_drafts: bool = False,
        dummy_is_padding: bool | None = None,
        dummy_opts: "_DummyRunOptions | None" = None,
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
        explicit_num_reqs = num_reqs is not None
        req_count = (
            min(num_reqs, num_tokens, self.max_num_reqs)
            if num_reqs is not None
            else min(num_tokens, self.max_num_reqs)
        )
        if uniform_decode:
            req_count = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
            if self.speculator is not None:
                req_count = min(req_count, GPUModelRunner._max_spec_dummy_reqs(self))
                num_tokens = req_count * self.decode_query_len
        elif self.speculator is not None:
            assert self.speculative_config is not None
            draft_slots = self.speculative_config.max_num_new_slots_for_drafting
            req_count = min(req_count, GPUModelRunner._max_spec_dummy_reqs(self))
            num_tokens = min(num_tokens, self.max_num_tokens - req_count * draft_slots)
        # The block tables only fit max_model_len tokens per request, but
        # max_num_batched_tokens can exceed num_reqs * max_model_len (e.g.
        # after auto-fit lowers max_model_len).
        req_count = max(1, req_count)
        num_tokens = min(num_tokens, req_count * self.max_model_len)

        assert num_tokens <= self.max_num_tokens, (
            f"Dummy run with {num_tokens} tokens exceeds max_num_batched_tokens "
            f"({self.max_num_tokens})"
        )

        # Distribute the remainder evenly so no dummy request exceeds
        # ceil(num_tokens / num_reqs) <= max_model_len tokens.

        num_tokens_per_request = [
            num_tokens // req_count + (i >= req_count - num_tokens % req_count)
            for i in range(req_count)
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
        try:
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
                # Scope dummy-only overrides on self so execute_model's signature
                # stays compatible with out-of-tree runner subclasses.
                opts = dummy_opts
                if dummy_is_padding is not None and (
                    opts is None or opts.is_padding is None
                ):
                    opts = (
                        _DummyRunOptions(is_padding=dummy_is_padding)
                        if opts is None
                        else replace(opts, is_padding=dummy_is_padding)
                    )
                if explicit_num_reqs:
                    opts = (
                        _DummyRunOptions(active_reqs=req_count)
                        if opts is None
                        else replace(opts, active_reqs=req_count)
                    )
                self._dummy_opts = opts
                try:
                    dummy_out = self.execute_model(
                        dummy_scheduler_output,
                        intermediate_tensors=intermediate_tensors,
                        dummy_run=True,
                        skip_attn_for_dummy_run=skip_attn,
                        is_profile=is_profile,
                        context_len=context_len,
                        valid_dummy_state_slots=valid_dummy_state_slots,
                        randomize_inputs=randomize_inputs,
                    )
                finally:
                    self._dummy_opts = None
        finally:
            self.kv_connector.set_disabled(False)

        # Non-last PP ranks and all-zero DP no-forward rounds produce no output.
        if not self.is_last_pp_rank or dummy_out is not None:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        block_tables = self.execute_model_state.block_tables
        actual_tree_verify = self.execute_model_state.run_tree_verify
        writable_blocks_staged = self.execute_model_state.probe_writable_blocks_staged
        self.execute_model_state = None

        if self.step_timing.is_collecting and hidden_states is not None:
            # Price target LM-head projection for realistic sampled rows:
            # pure verification probes project all T rows, while mixed/prefill
            # rows with q > decode_query_len project only 1 bonus row each.
            num_sched = input_batch.num_scheduled_tokens[: input_batch.num_reqs]
            if len(num_sched) > 0 and int(num_sched.max()) > self.decode_query_len:
                n_logits = int(
                    np.where(num_sched > self.decode_query_len, 1, num_sched).sum()
                )
            else:
                n_logits = input_batch.num_tokens
            n_logits = min(n_logits, hidden_states.shape[0])
            chunk = max(1, get_max_chunk_logits(self.vocab_size))
            for lo in range(0, n_logits, chunk):
                self.model_state.compute_sample_logits(hidden_states[lo : lo + chunk])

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
            draft_hidden_states = hidden_states

        spec_hidden_states: torch.Tensor | None = None
        if self.speculator is not None:
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )

        staged_num_sampled: torch.Tensor | None = None
        staged_num_rejected: torch.Tensor | None = None
        if (
            actual_tree_verify
            and writable_blocks_staged
            and self.spec_tree_inputs is not None
            and not skip_attn
            and block_tables is not None
            and opts is not None
            and opts.tree_parents is not None
        ):
            q_lens = input_batch.num_scheduled_tokens[: input_batch.num_reqs]
            committed_tokens, paths, path_lens = build_dummy_tree_probe_paths(
                q_lens,
                opts.tree_parents,
                self.spec_tree_inputs.num_rows,
                opts.tree_max_depth,
                opts.tree_path_variant,
            )
            rejected_cpu = (
                torch.from_numpy(q_lens.astype(np.int32, copy=False)) - path_lens
            ).clamp_min(0)
            input_batch.spec_tree_path = paths.to(self.device, non_blocking=True)
            staged_num_sampled = path_lens.to(self.device, non_blocking=True)
            input_batch.spec_tree_path_len = staged_num_sampled
            staged_num_rejected = rejected_cpu.to(self.device, non_blocking=True)
            self.step_timing.commit_start(committed_tokens=committed_tokens)
            commit_accepted_tree_states(
                self._tree_attn_layers,
                input_batch,
                attn_metadata,
                block_tables,
                self.req_states.prefill_len.gpu,
                draft_hidden_states=draft_hidden_states,
                spec_hidden_states=spec_hidden_states,
                aux_hidden_states=aux_hidden_states,
                drafter_consumes_only_aux=bool(
                    self.speculator is not None
                    and self.speculator.consumes_only_aux_hidden_states
                ),
                mask_prefill=False,
                model_state=self.model_state,
            )
            self.step_timing.commit_end()

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            assert spec_hidden_states is not None
            self.step_timing.drafter_start()
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                all_false = torch.zeros(
                    input_batch.num_tokens, dtype=torch.bool, device="cpu"
                )
                mm_inputs = [], all_false

            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(
                    self.sampler, input_batch.idx_mapping
                )
            num_sampled_arg = (
                staged_num_sampled
                if staged_num_sampled is not None
                else torch.ones(
                    input_batch.num_reqs, dtype=torch.int32, device=self.device
                )
            )
            num_rejected_arg = (
                staged_num_rejected
                if staged_num_rejected is not None
                else torch.zeros(
                    input_batch.num_reqs, dtype=torch.int32, device=self.device
                )
            )
            temp_arg = (
                self.sampler.sampling_states.temperature.gpu
                if self.spec_tree_inputs is not None
                else self.sampler.sampling_states.draft_temperature.gpu
            )
            probe_prop_mode = (
                opts.proposal_mode
                if (opts is not None and opts.proposal_mode is not None)
                else (
                    dp_sync_state.agreed_proposal_mode
                    if dp_sync_state is not None
                    else None
                )
            )
            with self.draft_context():
                draft_tokens = self.speculator.propose_for_mode(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings_by_layer,
                    last_hidden_states=spec_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=num_sampled_arg,
                    num_rejected=num_rejected_arg,
                    last_sampled=self.req_states.last_sampled_tokens,
                    next_prefill_tokens=self.req_states.next_prefill_tokens,
                    temperature=temp_arg,
                    seeds=self.sampler.sampling_states.seeds.gpu,
                    dp_sync_state=dp_sync_state,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                    num_speculative_tokens=num_spec_tokens,
                    proposal_mode=probe_prop_mode,
                )
            self.step_timing.set_draft_full_cudagraph(
                self.speculator.last_draft_cg_mode == CUDAGraphMode.FULL
            )
            if (
                opts is not None
                and opts.is_av_probe
                and self.spec_tree_inputs is not None
                and num_spec_tokens > 0
                and get_tp_group().world_size > 1
            ):
                self._broadcast_tree_proposal(
                    draft_tokens,
                    input_batch.num_reqs,
                    include_tree_parents=probe_prop_mode != ProposalMode.CHAIN,
                )
            self.step_timing.drafter_end()
            if (
                dp_sync_state is not None
                and dp_sync_state.agreed_proposal_mode is not None
                and self.adaptive_verification is not None
                and not (opts is not None and opts.is_av_probe)
            ):
                self.adaptive_verification.on_dp_idle_round_completed(
                    dp_sync_state.agreed_proposal_mode,
                    dp_sync_state.serving_round,
                )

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
        attach_aux_output_connector(self)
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
                        spec_tree_inputs=self.spec_tree_inputs,
                    )
                    self.model_state.capture_inner_cudagraphs(
                        input_buffers,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        self.cudagraph_manager.capture_stream,
                    )
                    if self.speculator is not None:
                        with self.draft_context():
                            self.speculator.capture()
                    # Defer AV calibration while an extensible KV cache is
                    # shrunk to its temporary pre-extension minimum;
                    # extend_kv_cache() profiles the final committed pool right
                    # after capture finishes. Short-circuit before reading
                    # extensible_kv_cache so non-AV/profile-only paths and
                    # minimal test runners never depend on it.
                    if (
                        self.adaptive_verification is not None
                        and not profile_only
                        and not (
                            (ext_kv := self.extensible_kv_cache) is not None
                            and ext_kv.num_committed_blocks
                            <= ext_kv.min_committed_blocks
                        )
                    ):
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

    def _num_committed_kv_blocks(self) -> int:
        return int(
            self.extensible_kv_cache.num_committed_blocks
            if self.extensible_kv_cache is not None
            else self.kv_cache_config.num_blocks
        )

    def _max_spec_dummy_reqs(self) -> int:
        if self.speculator is None or self.speculative_config is None:
            return self.max_num_reqs
        num_q = (
            0
            if getattr(self.speculator, "context_kv_only", False)
            else self.speculator.num_query_per_req
        )
        tokens_per_req = max(
            1, num_q + self.speculative_config.max_num_new_slots_for_drafting
        )
        return min(self.max_num_reqs, max(1, self.max_num_tokens // tokens_per_req))

    def _can_stage_dummy_writable_blocks(
        self,
        num_reqs: int,
        query_len: int,
        context_len: int,
        *,
        extra_write_tokens: int = 0,
        committed_blocks: int | None = None,
        max_model_len: int | None = None,
        skip_drafts: bool = False,
    ) -> bool:
        """Check whether committed KV capacity fits disjoint non-null probe pages."""
        committed = (
            self._num_committed_kv_blocks()
            if committed_blocks is None
            else int(committed_blocks)
        )
        reserved_pool0 = (
            self._probe_mamba_plan.reserved_pool0_blocks
            if self._probe_mamba_plan is not None
            else 1
        )
        probe_ref_ctx, probe_decode_width = self._probe_pool0_ref_shape
        speculator = getattr(self, "speculator", None)
        draft_layer_names = (
            speculator.draft_attn_layer_names
            if isinstance(speculator, DraftModelSpeculator)
            else None
        )
        spec_q_per_req = (
            0 if skip_drafts else getattr(speculator, "num_query_per_req", 0)
        )
        draft_extra_query = (
            int(spec_q_per_req)
            if isinstance(spec_q_per_req, int) and spec_q_per_req > 0
            else 0
        )
        return (
            _plan_dummy_writable_blocks(
                self.block_tables,
                self.kv_cache_config.num_blocks_per_group(committed),
                num_reqs=num_reqs,
                query_len=query_len,
                context_len=context_len,
                max_model_len=(
                    self.max_model_len if max_model_len is None else int(max_model_len)
                ),
                input_block_tables=self.block_tables.input_block_tables,
                kv_cache_groups=self.kv_cache_config.kv_cache_groups,
                avoid_null_block=True,
                extra_write_tokens=0 if skip_drafts else extra_write_tokens,
                reserved_pool0_blocks=reserved_pool0,
                ref_context_len=probe_ref_ctx,
                decode_width=probe_decode_width,
                dcp_size=self.vllm_config.parallel_config.max_dcp_size,
                draft_layer_names=draft_layer_names,
                draft_extra_query=draft_extra_query,
            )
            is not None
        )

    def _zero_probe_blocks(
        self,
        start_blk: int,
        end_blk: int,
        ranges: dict[int, int] | None = None,
        *,
        block_ids: list[int] | None = None,
    ) -> None:
        """Zero touched manager blocks across target & draft."""
        committed = self._num_committed_kv_blocks()
        if committed <= 0:
            return
        if block_ids is not None:
            resolved_ids = sorted(
                {int(b) for b in block_ids if 0 <= int(b) < committed}
            )
        else:
            intervals = sorted(ranges.items()) if ranges else [(start_blk, end_blk)]
            resolved_ids = [
                b
                for lo, hi in intervals
                for b in range(max(start_blk, int(lo)), min(int(hi), committed))
            ]
        if resolved_ids:
            has_draft_attn = isinstance(self.speculator, DraftModelSpeculator) and bool(
                self.speculator.attn_groups
            )
            zeroer = (
                self._build_kv_block_zeroer(include_draft=True)
                if has_draft_attn
                else (self.kv_block_zeroer or self._build_kv_block_zeroer())
            )
            zeroer.zero_block_ids(resolved_ids)

    @torch.inference_mode()
    def profile_adaptive_verification(self) -> None:
        """Seed adaptive verification's cost curves from timed dummy runs."""
        run_adaptive_verification_profiling(self)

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
        if self.adaptive_verification is not None:
            self.adaptive_verification.remove_request(req_idx)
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
            if self.spec_tree_inputs is not None:
                self.spec_tree_inputs.reset_request(req_index)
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
            self.block_tables.append_block_ids(
                req_index, new_req_data.packed_block_ids, overwrite=True
            )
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
        min_num_output_tokens = reqs.min_num_output_tokens
        min_num_output_tokens_np = self.req_states.min_num_output_tokens
        for i, (req_id, num_computed_tokens, req_new_block_ids) in enumerate(
            zip(reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids)
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            if min_num_output_tokens is not None:
                min_num_output_tokens_np[req_index] = min_num_output_tokens[i]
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
        needs_av_ordering = self.adaptive_verification is not None
        req_ids = sort_batch_req_ids(
            num_tokens_per_req,
            draft_tokens,
            self.decode_query_len,
            self.req_states if needs_av_ordering else None,
            strip_prefill_drafts=needs_av_ordering,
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

        if num_draft_tokens_np is not None and self.adaptive_verification is not None:
            num_toks = self.adaptive_verification.get_num_tokens(
                num_scheduled_tokens,
                num_draft_tokens_np,
                idx_mapping_np,
                decode_graph_eligible=decode_graph_eligible,
            )
        elif (
            num_draft_tokens_np is not None
            and self.spec_tree_inputs is not None
            and not self._force_ordinary_verify
            and int(num_draft_tokens_np.sum()) > 0
            and not self.supports_mixed_prefill_tree_verify
            and has_prefill
        ):
            # Strip branching tree drafts when a decode-only tree backend
            # encounters mixed prefill so ordinary verification runs cleanly
            # without crashing or reinterpreting siblings as a chain.
            num_scheduled_tokens = num_scheduled_tokens - num_draft_tokens_np
            num_draft_tokens_np = np.zeros_like(num_draft_tokens_np)
            num_toks = int(num_scheduled_tokens.sum())
            max_query_len = int(num_scheduled_tokens.max()) if num_reqs > 0 else 0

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
        if self.adaptive_verification is not None:
            self.adaptive_verification.last_per_req_draft_ub = None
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
            ) = adaptive_verification.reallocate_drafts(
                idx_mapping, cu_num_logits=cu_num_logits
            )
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
        tight_scheduled_ub = num_scheduled_tokens_upper_bound
        if (
            adaptive_verification is not None
            and num_draft_tokens_per_req is not None
            and adaptive_verification.last_per_req_draft_ub is not None
        ):
            tight_scheduled_ub = (
                num_scheduled_tokens_upper_bound
                - num_draft_tokens_per_req
                + adaptive_verification.last_per_req_draft_ub
            )
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            tight_scheduled_ub,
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
            num_computed_prefill_tokens_np=(
                batch_req_state.num_computed_prefill_tokens_np
            ),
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
                batch_desc.max_query_len
                if (
                    batch_desc.cg_mode == CUDAGraphMode.FULL
                    and batch_desc.max_query_len is not None
                )
                else (
                    int(tight_scheduled_ub.max())
                    if adaptive_verification is not None
                    else None
                )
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
        *,
        run_tree_verify: bool | None = None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        use_tree_sampler = (
            input_batch.num_draft_tokens > 0
            if run_tree_verify is None
            else run_tree_verify
        )
        is_tree_sample = bool(
            self.spec_tree_inputs is not None
            and input_batch.spec_tree_parents is not None
            and use_tree_sampler
        )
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
        if is_tree_sample:
            assert self.tree_rejection_sampler is not None
            sampler_output = self.tree_rejection_sampler(logits, input_batch)
        elif input_batch.num_reqs == 0:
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

    def _compute_local_mode_forecast(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: Any,
        ctx_lens_np: np.ndarray,
    ) -> DPModeForecast:
        """Compute rank-local `{SKIP, CHAIN, TREE}` mode forecast."""
        av_mgr = self.adaptive_verification
        assert av_mgr is not None
        raw_drafts_np = batch_req_state.num_draft_tokens_np
        non_drafts_np = (
            batch_req_state.num_scheduled_tokens - raw_drafts_np
            if raw_drafts_np is not None
            else batch_req_state.num_scheduled_tokens
        )
        return av_mgr.prepare_mode_forecast(
            num_reqs=len(batch_req_state.req_ids),
            slots=batch_req_state.idx_mapping_np,
            num_non_draft_tokens=non_drafts_np,
            ctx_lens_np=ctx_lens_np,
            prefill_lens_np=batch_req_state.prefill_len_np,
            scheduler_skip_drafts=scheduler_output.skip_drafts,
            num_spec_tokens_to_schedule=scheduler_output.num_spec_tokens_to_schedule,
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        num_dummy_reqs: int | None = None,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        # Drain transfers that still read pages this step may reuse.
        self.kv_connector.handle_preemptions(scheduler_output)
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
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

        dummy_opts = self._dummy_opts if dummy_run else None
        av_mgr = self.adaptive_verification
        if self.spec_tree_inputs is None or self._force_ordinary_verify:
            use_tree_verify = False
        elif dummy_run:
            use_tree_verify = bool(dummy_opts is not None and dummy_opts.tree_verify)
        else:
            assert self.speculator is not None
            resolved_av = (
                av_mgr.resolve_verify_layout_and_query_cap(
                    max_query_len,
                    num_bonus=self.model_state.num_new_sampled_tokens_per_step,
                    chain_num_drafts=self.speculator.chain_num_drafts,
                )
                if av_mgr is not None
                else None
            )
            if resolved_av is not None:
                use_tree_verify, max_query_len = resolved_av
            else:
                num_draft_tokens_np = (
                    batch_req_state.num_draft_tokens_np
                    if batch_req_state is not None
                    else None
                )
                use_tree_verify = bool(
                    num_draft_tokens_np is not None and np.any(num_draft_tokens_np > 0)
                )

        # Prepare rank-local `{SKIP, CHAIN, TREE}` forecast before DP sync so
        # `DP=1` and `DP>1` execute one unified deterministic consensus policy
        # without adding any extra DP collective.
        local_mode_forecast: DPModeForecast | None = None
        dp_mode_forecast: DPModeForecast | None = None
        dp_mode_policy_state = None
        dp_forced_proposal_mode = None
        use_unified_mode = (
            av_mgr is not None
            and av_mgr.uses_unified_mode_policy
            and av_mgr.cost_tables is not None
            and not (dummy_opts is not None and dummy_opts.is_av_probe)
            and (self.dp_size > 1 or not (is_profile or skip_attn_for_dummy_run))
        )
        # On DP=1, next-step mode selection does not participate in any DP
        # collective and is not needed until after target forward submission,
        # so defer it behind GPU launch to overlap host scoring with verify.
        defer_dp1_mode_plan = bool(
            use_unified_mode
            and not dummy_run
            and batch_req_state is not None
            and self.dp_size == 1
        )
        if use_unified_mode and not defer_dp1_mode_plan:
            assert av_mgr is not None
            if not dummy_run and batch_req_state is not None:
                local_mode_forecast = self._compute_local_mode_forecast(
                    scheduler_output,
                    batch_req_state,
                    self.req_states.num_computed_tokens_np[
                        batch_req_state.idx_mapping_np
                    ],
                )
            elif self.dp_size > 1:
                local_mode_forecast = av_mgr.make_idle_dp_forecast()
            if self.dp_size > 1:
                dp_mode_forecast = local_mode_forecast
                dp_mode_policy_state = av_mgr.mode_policy_state
                dp_forced_proposal_mode = av_mgr.forced_proposal_mode

        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
            tree_verify=use_tree_verify,
            is_dp_idle=dummy_run
            and not (
                dummy_opts is not None
                and (dummy_opts.is_av_probe or dummy_opts.is_padding is False)
            ),
            mode_forecast=dp_mode_forecast,
            mode_policy_state=dp_mode_policy_state,
            forced_proposal_mode=dp_forced_proposal_mode,
        )

        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            output = self._merge_ec_connector_no_forward(scheduler_output, empty_output)
            return self.kv_connector.add_kv_checksums(output)

        cudagraph_stats = None
        effective_context_len = 0
        probe_writable_blocks_staged = False
        probe_staging_failed = False
        verification_plan: StepVerificationPlan | None = None
        step_verify_layout: VerifyLayout | None = None
        step_dp_forced_tree_zero = False
        step_is_probe_verify = False
        if not dummy_run:
            assert batch_req_state is not None
            if av_mgr is not None:
                num_toks = av_mgr.refill_draft_budget(
                    batch_desc,
                    dp_sync_state,
                    num_toks,
                    decode_graph_eligible=batch_req_state.decode_graph_eligible,
                )
                batch_req_state = batch_req_state._replace(num_tokens=num_toks)
                step_verify_layout = (
                    av_mgr.pending_verify_layout or VerifyLayout.ORDINARY_ZERO
                )
                step_dp_forced_tree_zero = av_mgr.pending_dp_forced_tree_zero
                step_is_probe_verify = av_mgr.pending_is_probe_verify
                if use_unified_mode and not defer_dp1_mode_plan:
                    verification_plan = av_mgr.resolve_and_build_step_plan(
                        local_forecast=local_mode_forecast,
                        dp_sync_state=dp_sync_state,
                        scheduler_skip_drafts=scheduler_output.skip_drafts,
                        num_spec_tokens_to_schedule=(
                            scheduler_output.num_spec_tokens_to_schedule
                        ),
                    )
            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            cudagraph_stats = make_cudagraph_stats(
                batch_desc, num_toks, batch_req_state.decode_graph_eligible
            )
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
            # A graph's request count is its worst case; callers that time a
            # batch shape ask for fewer requests and the rest stay padding.
            needed_num_reqs = max(
                num_dummy_reqs or batch_desc.num_reqs or num_reqs,
                cdiv(batch_desc.num_tokens, self.max_model_len),
                # Padding must still fit the graph's per-request query bound.
                cdiv(
                    batch_desc.num_tokens,
                    batch_desc.max_query_len or batch_desc.num_tokens,
                ),
            )
            dummy_num_reqs = min(
                needed_num_reqs, self.max_num_reqs, batch_desc.num_tokens
            )
            partition_profile = (
                self.pcp_manager is not None
                and self.pcp_manager.should_partition_profile(is_profile)
            )
            dummy_active_reqs = (
                dummy_opts.active_reqs if dummy_opts is not None else None
            )
            dummy_is_padding = dummy_opts.is_padding if dummy_opts is not None else None
            effective_is_padding = (
                (not is_profile) if dummy_is_padding is None else dummy_is_padding
            )
            input_batch = InputBatch.make_dummy(
                dummy_num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
                max_query_len=batch_desc.max_query_len,
                uniform_token_count=(
                    batch_desc.uniform_token_count
                    if batch_desc.uniform_token_count is not None
                    else (
                        dp_sync_state.uniform_token_count
                        if dp_sync_state is not None
                        else (
                            uniform_tok_count
                            if batch_desc.cg_mode
                            not in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE)
                            else None
                        )
                    )
                ),
                # Profiling and warmup must route the dummy tokens to experts
                # so MoE memory is measured and MoE kernels are exercised.
                is_padding=effective_is_padding,
                # Only PCP memory profiling without MoE token gathering needs
                # fresh prefills so each rank profiles its own token shard.
                is_prefill=partition_profile,
                num_reqs_after_padding=batch_desc.num_reqs,
                num_active_reqs=dummy_active_reqs,
                num_active_tokens=(
                    num_toks
                    if (dummy_active_reqs is not None or not effective_is_padding)
                    else None
                ),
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
                mamba_plan = self._probe_mamba_plan if valid_dummy_state_slots else None
                block_tables, slot_mappings = self.prepare_dummy_attn(
                    input_batch, valid_dummy_state_slots and mamba_plan is None
                )
                avoid_null = bool(
                    dummy_opts is not None and dummy_opts.avoid_null_block
                )
                if (
                    context_len
                    or avoid_null
                    or self._probe_kv_touched_ranges is not None
                ):
                    num_blocks = self._num_committed_kv_blocks()
                    reserved_pool0 = (
                        mamba_plan.reserved_pool0_blocks
                        if mamba_plan is not None
                        else (
                            1 + input_batch.num_reqs if valid_dummy_state_slots else 1
                        )
                    )
                    probe_ref_ctx, probe_decode_width = self._probe_pool0_ref_shape
                    draft_layer_names = (
                        self.speculator.draft_attn_layer_names
                        if isinstance(self.speculator, DraftModelSpeculator)
                        else None
                    )
                    spec_q_per_req = (
                        0
                        if scheduler_output.skip_drafts
                        else getattr(self.speculator, "num_query_per_req", 0)
                    )
                    draft_extra_query = (
                        int(spec_q_per_req)
                        if isinstance(spec_q_per_req, int) and spec_q_per_req > 0
                        else 0
                    )
                    effective_context_len, touched = set_dummy_probe_context(
                        input_batch,
                        self.block_tables,
                        context_len,
                        self.kv_cache_config.num_blocks_per_group(num_blocks),
                        self.max_model_len,
                        input_block_tables=block_tables,
                        kv_cache_groups=self.kv_cache_config.kv_cache_groups,
                        avoid_null_block=avoid_null,
                        extra_write_tokens=(
                            self._dummy_probe_extra_write_tokens()
                            if (avoid_null and not scheduler_output.skip_drafts)
                            else 0
                        ),
                        reserved_pool0_blocks=reserved_pool0,
                        touched_pool0_ranges=self._probe_kv_touched_ranges,
                        ref_context_len=probe_ref_ctx,
                        decode_width=probe_decode_width,
                        dcp_size=self.vllm_config.parallel_config.max_dcp_size,
                        draft_layer_names=draft_layer_names,
                        draft_extra_query=draft_extra_query,
                    )
                    if touched >= 0:
                        probe_writable_blocks_staged = avoid_null and touched > 0
                    elif avoid_null:
                        probe_staging_failed = True
                        if slot_mappings is not None:
                            slot_mappings.fill_(PAD_SLOT_ID)
                if mamba_plan is not None:
                    populate_dummy_mamba_state_slots(
                        input_batch, block_tables, mamba_plan
                    )

        if self.dcp_size > 1 and not (dummy_run and skip_attn_for_dummy_run):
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
        attn_for_capture = (
            dummy_run
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and effective_context_len == 0
            and self._probe_kv_touched_ranges is None
        )
        run_tree_verify = False
        if (
            self.spec_tree_inputs is not None
            and not self._force_ordinary_verify
            and slot_mappings is not None
        ):
            dummy_tree_override = bool(
                dummy_opts is not None and dummy_opts.tree_verify
            )
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                run_tree_verify = bool(batch_desc.tree_verify)
            elif dummy_run:
                run_tree_verify = bool(
                    dp_sync_state.tree_verify
                    if dp_sync_state is not None
                    and dp_sync_state.tree_verify is not None
                    else (batch_desc.tree_verify or dummy_tree_override)
                )
            elif verification_plan is not None:
                run_tree_verify = verification_plan.run_tree_verify
            elif defer_dp1_mode_plan and step_verify_layout is not None:
                run_tree_verify = step_verify_layout == VerifyLayout.TREE
            else:
                run_tree_verify = input_batch.num_draft_tokens > 0
            if run_tree_verify:
                self.spec_tree_inputs.prepare_batch(
                    input_batch,
                    slot_mappings,
                    None if dummy_run else self.req_states.prefill_len.gpu,
                    dummy=dummy_run and not dummy_tree_override,
                )
        if batch_desc.num_ubatches > 1:
            assert self.ubatch_runner is not None
            assert block_tables is not None and slot_mappings is not None
            ubatch_state = self.ubatch_runner.prepare(
                input_batch,
                block_tables,
                slot_mappings,
                batch_desc,
                dp_sync_state,
                for_capture=attn_for_capture,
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
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                self.kv_cache_config,
                for_capture=attn_for_capture,
            )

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
        self.eplb.prepare_forward(
            self.model_config,
            input_batch.num_tokens,
            ubatch_slices,
            input_batch.has_prefill,
        )

        if probe_staging_failed:
            self.step_timing.discard()
        else:
            probe_mode_val = (
                dummy_opts.proposal_mode
                if (dummy_opts is not None and dummy_opts.proposal_mode is not None)
                else (
                    verification_plan.proposal_mode
                    if verification_plan is not None
                    else None
                )
            )
            self.step_timing.record_batch(
                input_batch,
                batch_desc.cg_mode == CUDAGraphMode.FULL,
                context_len=effective_context_len,
                skip_drafts=scheduler_output.skip_drafts,
                tree_verify=run_tree_verify,
                proposal_mode=probe_mode_val,
            )
            self.step_timing.forward_start()

        av_skip_drafts = False
        if not dummy_run and self.adaptive_verification is not None:
            av_skip_drafts = self.adaptive_verification.on_step_start(
                input_batch,
                batch_desc,
                dp_sync_state,
                scheduler_skip_drafts=scheduler_output.skip_drafts,
                num_spec_tokens_to_schedule=(
                    scheduler_output.num_spec_tokens_to_schedule
                ),
                tree_verify=run_tree_verify,
                verification_plan=verification_plan,
                verify_layout=step_verify_layout,
                defer_proposal_plan=defer_dp1_mode_plan,
            )

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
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
                query_start_loc_cpu=torch.from_numpy(
                    input_batch.query_start_loc_np[: input_batch.num_reqs + 1]
                ),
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

        self.kv_connector.finish_forward()

        if defer_dp1_mode_plan:
            assert av_mgr is not None and batch_req_state is not None
            local_mode_forecast = self._compute_local_mode_forecast(
                scheduler_output, batch_req_state, input_batch.num_computed_tokens_np
            )
            verification_plan = av_mgr.resolve_and_build_step_plan(
                local_forecast=local_mode_forecast,
                dp_sync_state=None,
                scheduler_skip_drafts=scheduler_output.skip_drafts,
                num_spec_tokens_to_schedule=(
                    scheduler_output.num_spec_tokens_to_schedule
                ),
                verify_layout=step_verify_layout,
                is_dp_forced_tree_zero=step_dp_forced_tree_zero,
                is_probe_verify=step_is_probe_verify,
            )
            av_mgr.bind_live_proposal_plan(
                verification_plan,
                input_batch=input_batch,
                scheduler_skip_drafts=scheduler_output.skip_drafts,
                num_spec_tokens_to_schedule=(
                    scheduler_output.num_spec_tokens_to_schedule
                ),
            )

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
        # Propose no drafts (K=0) when no DP rank's scheduled requests can use them,
        # or when adaptive verification determines bypassing drafts is faster.
        if verification_plan is not None:
            scheduled_spec_width = verification_plan.proposal_width
        else:
            skip_drafts = (
                dp_sync_state.skip_drafts
                if dp_sync_state is not None
                else (scheduler_output.skip_drafts or av_skip_drafts)
            )
            scheduled_spec_width = (
                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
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
            num_spec_tokens_to_schedule=scheduled_spec_width,
            block_tables=block_tables,
            run_tree_verify=run_tree_verify,
            probe_writable_blocks_staged=probe_writable_blocks_staged,
            verification_plan=verification_plan,
        )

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
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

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
        block_tables = self.execute_model_state.block_tables
        run_tree_verify = self.execute_model_state.run_tree_verify
        verification_plan = self.execute_model_state.verification_plan
        self.execute_model_state = None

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

        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states,
            input_batch,
            grammar_output,
            run_tree_verify=run_tree_verify,
        )
        # End live verify timing after lm_head + RejectionSampler so their
        # token-count-dependent latency is priced inside `_kappa_verify`.
        if self.adaptive_verification is not None:
            self.adaptive_verification.record_live_verify_end()

        spec_hidden_states: torch.Tensor | None = None
        if self.speculator is not None:
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )

        # Deferred path-only KV commit & accepted-path hidden/position compaction.
        if (
            self.spec_tree_inputs is not None
            and input_batch.spec_tree_path is not None
            and input_batch.spec_tree_path_len is not None
            and block_tables is not None
        ):
            assert self.speculator is not None
            num_decode_reqs = int(np.count_nonzero(~input_batch.is_prefilling_np))
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_live_commit_start(num_decode_reqs)
            commit_path_len = commit_accepted_tree_states(
                self._tree_attn_layers,
                input_batch,
                attn_metadata,
                block_tables,
                self.req_states.prefill_len.gpu,
                draft_hidden_states=draft_hidden_states,
                spec_hidden_states=spec_hidden_states,
                aux_hidden_states=aux_hidden_states,
                drafter_consumes_only_aux=(
                    self.speculator.consumes_only_aux_hidden_states
                ),
                model_state=self.model_state,
            )
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_live_commit_end(commit_path_len)
            # Step the online tree IRLS estimator outside the commit timing
            # pair and outside draft_context() (target TP group).
            num_tree_eligible = min(int(input_batch.num_draft_tokens), num_decode_reqs)
            is_probe_v = bool(
                verification_plan is not None and verification_plan.is_probe_verify
            )
            tree_bank_obs = self._count_decode_temperature_banks(
                input_batch, num_tree_eligible
            )
            self.speculator.step_tree_estimator(
                input_batch,
                self.req_states.prefill_len.gpu,
                num_eligible_reqs=num_tree_eligible,
                force_probe_refit=is_probe_v,
                bank_obs_counts=tree_bank_obs,
            )
            if self.adaptive_verification is not None and num_tree_eligible > 0:
                self.adaptive_verification.record_mode_graded(
                    VerifyLayout.TREE,
                    bank_obs_counts=tree_bank_obs,
                    is_probe_verify=is_probe_v,
                )
        elif (
            verification_plan is not None
            and verification_plan.is_chain_verify
            and input_batch.num_draft_tokens > 0
        ):
            assert self.speculator is not None
            num_decode_reqs = int(np.count_nonzero(~input_batch.is_prefilling_np))
            num_chain_eligible = min(int(input_batch.num_draft_tokens), num_decode_reqs)
            chain_bank_obs = self._count_decode_temperature_banks(
                input_batch, num_chain_eligible
            )
            self.speculator.step_chain_estimator(
                input_batch,
                num_sampled,
                num_rejected,
                num_eligible_reqs=num_chain_eligible,
                force_probe_refit=verification_plan.is_probe_verify,
                bank_obs_counts=chain_bank_obs,
            )
            if self.adaptive_verification is not None and num_chain_eligible > 0:
                self.adaptive_verification.record_mode_graded(
                    VerifyLayout.ORDINARY_CHAIN,
                    bank_obs_counts=chain_bank_obs,
                    is_probe_verify=verification_plan.is_probe_verify,
                )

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
            self.req_states.prompt_len.gpu,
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
            aux_hidden = (
                (hidden_states, aux_hidden_states)
                if aux_hidden_states is not None
                else hidden_states
            )
            pending_aux_output = self.aux_output_connector.prepare_output(
                input_batch, FieldCaptureContext(hidden_states=aux_hidden)
            )

        num_drafted_tokens_per_req, num_verified_tokens_per_req = (
            self._get_num_drafted_and_verified(input_batch)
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

        publish_spec_tokens = (
            verification_plan.effective_publish_width
            if verification_plan is not None
            else num_spec_tokens
        )
        draft_tokens: torch.Tensor | None = None
        if self.speculator is not None:
            assert self.sampler is not None
            self.speculator.prepare_propose(
                input_batch, num_sampled, num_rejected, self.sampler
            )
            assert spec_hidden_states is not None
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_live_draft_start()
            plan_prop_mode = (
                verification_plan.proposal_mode
                if verification_plan is not None
                else None
            )
            with self.draft_context():
                draft_tokens = self.speculator.propose_for_mode(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    (
                        self.sampler.sampling_states.temperature.gpu
                        if self.spec_tree_inputs is not None
                        else self.sampler.sampling_states.draft_temperature.gpu
                    ),
                    self.sampler.sampling_states.seeds.gpu,
                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                    proposal_mode=plan_prop_mode,
                )
            if self.pcp_manager is not None:
                self.pcp_manager.sync_drafts(
                    draft_tokens, input_batch.idx_mapping, self.speculator.draft_logits
                )
            # Dual CHAIN head already pads [chain_num_drafts:N_tree] with -1;
            # only fill the tail when publish width shrinks below what the head
            # wrote.
            already_chain_padded = (
                plan_prop_mode == ProposalMode.CHAIN
                and self.speculator.supports_dual_chain_mode
                and publish_spec_tokens == self.speculator.chain_num_drafts
            )
            if (
                publish_spec_tokens < self.num_speculative_steps
                and not already_chain_padded
            ):
                draft_tokens[:, publish_spec_tokens:] = -1
            if (
                self.spec_tree_inputs is not None
                and publish_spec_tokens > 0
                and get_tp_group().world_size > 1
            ):
                draft_tokens = self._broadcast_tree_proposal(
                    draft_tokens,
                    input_batch.num_reqs,
                    include_tree_parents=plan_prop_mode != ProposalMode.CHAIN,
                )
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_live_draft_end()
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            if self.draft_early_exit is not None:
                self.draft_early_exit.record_num_drafted(
                    input_batch.idx_mapping, publish_spec_tokens
                )
            if (
                publish_spec_tokens > 0
                and plan_prop_mode != ProposalMode.CHAIN
                and self.spec_tree_inputs is not None
                and (tree_parents := self.speculator.tree_parents_out) is not None
            ):
                self.spec_tree_inputs.parents_by_req[input_batch.idx_mapping] = (
                    tree_parents[: input_batch.num_reqs]
                )
            if self.adaptive_verification is not None:
                self.adaptive_verification.on_drafts_proposed(
                    self.speculator.draft_token_confidence_probs,
                    input_batch,
                    publish_spec_tokens,
                    proposal_mode=plan_prop_mode,
                    producer_round=(
                        verification_plan.producer_round
                        if verification_plan is not None
                        else None
                    ),
                )

        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None). Reuse the local
            # proposal tensor when neither structured-output async copy nor PP
            # broadcast needs a fresh unaliased gather allocation.
            if (
                draft_tokens is None
                or input_batch.has_structured_output_reqs
                or self.pp_handler is not None
            ):
                draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, draft_tokens[:, :publish_spec_tokens]
            )
            # Drafts aren't used when none were proposed this step (e.g. skip_drafts).
            if self.pp_handler is not None and publish_spec_tokens > 0:
                self.pp_handler.broadcast_drafts(draft_tokens)

        if defer_kv_finalize:
            self.kv_connector.finalize_step()
        model_runner_output.ec_connector_output = ec_connector_output

        if self.speculator is not None and self.kv_connector.requires_step_completion:
            # The output copy was enqueued before the drafter's KV writes.
            async_output.wait_for_stream(self.main_stream)

        return self.kv_connector.add_kv_checksums(async_output)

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
        draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
        # -1 marks a draft slot without a draft token.
        num_drafted = (draft_tokens != -1).sum(dim=-1)
        if self.draft_early_exit is not None:
            num_drafted = self.draft_early_exit.clamp_num_drafted(
                num_drafted, input_batch.idx_mapping
            )
        num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
        num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
        num_verified = torch.minimum(num_in_forward, num_drafted)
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
        self._tree_attn_layers.clear()
        self.spec_tree_inputs = None
        self.tree_rejection_sampler = None
        clear_tree_kv_commit_ptr_cache()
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

    def _count_decode_temperature_banks(
        self, input_batch: InputBatch, num_eligible: int
    ) -> tuple[int, int] | None:
        """Lower-bound greedy (T==0) and stochastic (T>0) admitted decode rows.

        Without a D2H sync of GPU admission counts, a tight AV draft budget
        `G = input_batch.num_draft_tokens` across mixed-temperature rows leaves
        per-bank admission ambiguous unless `G` exceeds the opposite bank's
        post-compaction draft capacity. Return `None` when neither bank is
        individually guaranteed so `OnlineAcceptanceEstimator` uses the global
        refit counter without advancing or resetting an unadmitted bank.
        """
        if num_eligible <= 0:
            return (0, 0)
        decode_mask = ~input_batch.is_prefilling_np
        per_req_drafts = (
            self.adaptive_verification.last_per_req_draft_ub
            if (
                self.adaptive_verification is not None
                and self.adaptive_verification.last_per_req_draft_ub is not None
            )
            else input_batch.num_draft_tokens_per_req
        )
        if per_req_drafts is not None:
            decode_mask = decode_mask & (per_req_drafts > 0)
        decode_slots = input_batch.idx_mapping_np[decode_mask]
        if decode_slots.size == 0:
            return (0, 0)
        if self.sampler is None:
            return None
        is_stoch = self.sampler.sampling_states.temperature.np[decode_slots] > 0.0
        n_stoch = int(np.count_nonzero(is_stoch))
        n_greedy = int(decode_slots.size) - n_stoch
        if n_greedy == 0 or n_stoch == 0:
            if per_req_drafts is not None:
                caps = per_req_drafts[decode_mask]
                cap_total = int(caps.sum())
                budget = int(input_batch.num_draft_tokens)
                if budget < cap_total:
                    max_k = int(caps.max())
                    min_rows = (
                        min(int(decode_slots.size), (budget + max_k - 1) // max_k)
                        if budget > 0 and max_k > 0
                        else 0
                    )
                    return (min_rows, 0) if n_stoch == 0 else (0, min_rows)
            return (min(num_eligible, n_greedy), min(num_eligible, n_stoch))
        if per_req_drafts is None:
            return None
        caps = per_req_drafts[decode_mask]
        cap_stoch = int(caps[is_stoch].sum())
        cap_greedy = int(caps[~is_stoch].sum())
        budget = int(input_batch.num_draft_tokens)
        if budget >= cap_greedy + cap_stoch:
            return (n_greedy, n_stoch)
        g_greedy = max(0, budget - cap_stoch)
        g_stoch = max(0, budget - cap_greedy)
        if g_greedy == 0 and g_stoch == 0:
            return None
        max_k_greedy = int(caps[~is_stoch].max())
        max_k_stoch = int(caps[is_stoch].max())
        min_greedy = (
            min(n_greedy, (g_greedy + max_k_greedy - 1) // max_k_greedy)
            if g_greedy > 0
            else 0
        )
        min_stoch = (
            min(n_stoch, (g_stoch + max_k_stoch - 1) // max_k_stoch)
            if g_stoch > 0
            else 0
        )
        return (min_greedy, min_stoch)

    # Out-of-tree hardware runners can select a PCP manager class.
    @property
    def pcp_manager_cls(self) -> type[pcp.PCPManager]:
        return pcp.PCPManager


@dataclass(slots=True)
class _DummyRunOptions:
    """Scoped per-call dummy-run overrides passed into execute_model."""

    active_reqs: int | None = None
    is_padding: bool | None = None
    tree_verify: bool = False
    tree_parents: list[int] | None = None
    tree_max_depth: int = 1
    tree_path_variant: int = 0
    avoid_null_block: bool = False
    is_av_probe: bool = False
    proposal_mode: ProposalMode | None = None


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
    block_tables: tuple[torch.Tensor, ...] | None = None
    run_tree_verify: bool = False
    probe_writable_blocks_staged: bool = False
    verification_plan: StepVerificationPlan | None = None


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
    req_states: RequestState | None = None,
    *,
    strip_prefill_drafts: bool = False,
) -> list[str]:
    # Order verification/decode -> short_extend -> prefill;
    # split_decodes_and_prefills relies on decode-like requests leading, and
    # adaptive verification requires elastic decode rows to precede prefill
    # rows whose scheduler-padded placeholder drafts are stripped.
    if req_states is None:
        key = lambda r: (
            not draft_tokens.get(r),
            (num := num_tokens_per_req[r]) != decode_query_len,
            num,
        )
        return sorted(num_tokens_per_req, key=key)

    req_id_to_index = req_states.req_id_to_index
    num_computed_prefill = req_states.num_computed_prefill_tokens
    prefill_lens = req_states.prefill_len.np

    def key_with_state(r: str) -> tuple[int, bool, bool, int, int]:
        idx = req_id_to_index[r]
        computed = int(num_computed_prefill[idx])
        is_prefilling = computed < int(prefill_lens[idx])
        num = num_tokens_per_req[r]
        num_drafts = len(draft_tokens.get(r, ()))
        if not is_prefilling:
            tier = 0
        elif computed > 0 and num - num_drafts == 1:
            tier = 0 if (num_drafts > 0 and not strip_prefill_drafts) else 1
        else:
            tier = 2
        has_ver_drafts = tier == 0 and num_drafts > 0
        non_draft = num - num_drafts if is_prefilling else num
        return (
            tier,
            not has_ver_drafts,
            not (tier < 2 and num == decode_query_len),
            non_draft,
            num,
        )

    return sorted(num_tokens_per_req, key=key_with_state)
