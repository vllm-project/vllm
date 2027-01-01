# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import os
import queue
import signal
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Sequence, Sized
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from enum import IntEnum
from functools import cached_property, partial
from inspect import isclass, signature
from logging import DEBUG
from multiprocessing.queues import Queue
from typing import Any, TypeVar, cast, get_args

import msgspec
import pydantic
import zmq

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.config.pooler import POOLER_CONFIG_LOG_FIELDS
from vllm.config.utils import hash_config
from vllm.config.watermarking import warn_watermarking_override
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    stateless_destroy_torch_distributed_process_group,
)
from vllm.distributed.aux_output_connector.connector import send_listed_abort_outputs
from vllm.distributed.aux_output_connector.params import prepare_object_request
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    measure_encoder_output_widths,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    measure_mrope_position_limit,
    validate_transferred_mrope_position_delta,
)
from vllm.distributed.weight_transfer.state import WeightVersionState
from vllm.envs import enable_envs_cache
from vllm.exceptions import VLLMValidationError
from vllm.logger import configure_logging, init_logger
from vllm.logging_utils.dump_input import dump_engine_exception
from vllm.lora.request import LoRARequest
from vllm.multimodal.cache import (
    MultiModalCacheMissError,
    engine_receiver_cache_from_config,
)
from vllm.outputs import RequestError
from vllm.tasks import POOLING_TASKS, SupportedTask
from vllm.tracing import instrument, maybe_init_worker_tracer
from vllm.transformers_utils.config import maybe_register_config_serialize_by_value
from vllm.utils import numa_utils
from vllm.utils.gc_utils import (
    freeze_gc_heap,
    maybe_attach_gc_debug_callback,
)
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.utils.network_utils import make_zmq_socket
from vllm.utils.system_utils import decorate_logs, set_process_title
from vllm.utils.watch_dog import get_watch_dog, start_watch_dog
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_planning import (
    finalize_extensible_kv_cache,
    get_global_kv_cache_groups,
    plan_kv_cache,
    resolve_mamba_block_size,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    frontend_block_hashes,
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
    update_kv_cache_capacity,
    verify_persistent_state_groups,
)
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    get_kv_cache_kind,
)
from vllm.v1.engine import (
    EEP_NOTIFICATION_CALL_ID,
    CheckpointState,
    EEPNotificationType,
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreReadyResponse,
    EngineCoreRequest,
    EngineCoreRequestType,
    EngineHealthState,
    FinishReason,
    KVCacheGroupMetadata,
    PauseMode,
    PrefixHashConfig,
    ReconfigureDistributedRequest,
    ReconfigureRankType,
    UtilityOutput,
    UtilityResult,
    checkpoint_resources,
)
from vllm.v1.engine.input_driven import (
    ParameterRefusal,
    logits_processors_refusal,
    refused_stream_parameter,
)
from vllm.v1.engine.tensor_ipc import TensorIpcReceiver
from vllm.v1.engine.utils import (
    EngineHandshakeMetadata,
    EngineZmqAddresses,
    SignalCallback,
    get_physical_gpu_ids_for_local_dp_rank,
)
from vllm.v1.executor import Executor
from vllm.v1.fault_tolerance.engine_core_sentinel import (
    FT_UTILITY_METHOD,
    EngineCoreSentinel,
    FaultTolerancePause,
    fault_tolerant_wrapper,
)
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.metrics.stats import SchedulerIterationDetails, SchedulerStats
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder, bytestr
from vllm.v1.structured_output import StructuredOutputManager
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)


HANDSHAKE_TIMEOUT_MINS = 5

ENGINE_SHUTTING_DOWN_ERROR = RequestError(
    code="engine_shutting_down",
    message="Server is shutting down. Please retry on another instance.",
    retryable=True,
)

_R = TypeVar("_R")  # Return type for collective_rpc


def _unappliable_state_input(request: Request) -> str | None:
    """Why the scheduler cannot fold `request`, a non-close input of a state
    stream, or None: it has no tokens to schedule, or embeddings the fold
    drops."""
    if request.prompt_embeds is not None:
        return "prompt_embeds is not supported for this model"
    if not request.prompt_token_ids:
        return "An input of this stream carries no prompt tokens"
    return None


class EngineCore:
    """Inner loop of vLLM's Engine."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        collect_stats: bool,
        executor_fail_callback: Callable | None = None,
        include_finished_set: bool = False,
    ):
        # Process checkpoint lifecycle (prepare/restore).
        self._checkpoint_state = CheckpointState.RUNNING
        self._checkpoint_error: str | None = None
        self._checkpoint_release_weights = False
        # Whether the workers' extensible KV cache holds nothing to keep.
        self._kv_cache_reclaimable = False

        # plugins need to be loaded at the engine/scheduler level too
        from vllm.plugins import load_general_plugins

        load_general_plugins()

        self.vllm_config = vllm_config
        if not vllm_config.parallel_config.data_parallel_rank_local:
            logger.info(
                "Initializing a V1 LLM engine (v%s) with config: %s",
                VLLM_VERSION,
                vllm_config,
            )

        self.collect_stats = collect_stats
        # Opaque weight version supplied by the caller.
        self._weight_version = WeightVersionState()

        # Setup Model.
        self.model_executor = executor_class(vllm_config)
        self._pooler_config_logged = False
        if executor_fail_callback is not None:
            self.model_executor.register_failure_callback(executor_fail_callback)

        self.available_gpu_memory_for_kv_cache = -1

        try:
            if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
                self._eep_scale_up_before_kv_init()

            measure_encoder_output_widths(vllm_config, self.collective_rpc)

            # Setup KV Caches and update CacheConfig after profiling.
            kv_cache_config = self._initialize_kv_caches(vllm_config)
        except BaseException:
            # Otherwise module-level state keeps an in-process model alive.
            try:
                self.model_executor.shutdown()
            except Exception:
                logger.exception("Executor shutdown after failed startup failed")
            raise
        self.structured_output_manager = StructuredOutputManager(vllm_config)

        # Setup scheduler.
        Scheduler = vllm_config.scheduler_config.get_scheduler_cls()

        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )

        self.scheduler: SchedulerInterface = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=self.structured_output_manager,
            include_finished_set=include_finished_set,
            collect_stats=self.collect_stats,
            block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
        )
        self._initialize_effective_attention_block_size()
        self.use_spec_decode = vllm_config.speculative_config is not None
        self.check_for_draft_tokens = (
            self.use_spec_decode or vllm_config.model_config.is_diffusion
        )
        if self.scheduler.connector is not None:
            self.model_executor.init_kv_output_aggregator(self.scheduler.connector)
        if self.scheduler.ec_connector is not None:
            self.model_executor.init_ec_output_aggregator()

        self.mm_receiver_cache = engine_receiver_cache_from_config(vllm_config)

        kv_connector = self.scheduler.get_kv_connector()
        self._set_kv_connector_handshake_metadata()

        # Setup batch queue for pipeline parallelism.
        # Batch queue for scheduled batches. This enables us to asynchronously
        # schedule and execute batches, and is required by pipeline parallelism
        # to eliminate pipeline bubbles.
        self.batch_queue_size = vllm_config.max_concurrent_batches
        self.batch_queue: (
            deque[tuple[Future[ModelRunnerOutput], SchedulerOutput, Future[Any]]] | None
        ) = None
        if self.batch_queue_size > 1:
            logger.debug("Batch queue is enabled with size %d", self.batch_queue_size)
            self.batch_queue = deque(maxlen=self.batch_queue_size)
        # Step awaiting prior outputs before sampling (see step_with_batch_queue).
        self.deferred_step: tuple[SchedulerOutput, Future[Any]] | None = None
        # Not with DP, whose busy loop runs a dummy batch on idle steps.
        parallel_config = vllm_config.parallel_config
        self._pp_admission = (
            self.batch_queue_size > 1
            and parallel_config.pipeline_parallel_size > 1
            and parallel_config.data_parallel_size == 1
        )

        self.is_mm_encoder_only = vllm_config.is_mm_encoder_only
        self.is_pooling_model = vllm_config.model_config.runner_type == "pooling"

        self.request_block_hasher: Callable[[Request], list[BlockHash]] | None = None
        # Lets frontends hash prompt blocks; see EngineCoreRequest.block_hashes.
        self.prefix_hash_config: PrefixHashConfig | None = None
        if vllm_config.cache_config.enable_prefix_caching or kv_connector is not None:
            caching_hash_fn = get_hash_fn_by_name(
                vllm_config.cache_config.prefix_caching_hash_algo
            )
            init_none_hash(caching_hash_fn)

            self.request_block_hasher = get_request_block_hasher(
                hash_block_size,
                caching_hash_fn,
                vllm_config.num_hash_lookahead_tokens,
                kv_cache_utils.num_prompt_embeds_hash_threads(vllm_config),
            )
            self.prefix_hash_config = PrefixHashConfig(
                hash_algo=vllm_config.cache_config.prefix_caching_hash_algo,
                hash_block_size=hash_block_size,
                none_hash=kv_cache_utils.NONE_HASH,
                num_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
            )

        self.step_fn = (
            self.step if self.batch_queue is None else self.step_with_batch_queue
        )
        scheduler_config = vllm_config.scheduler_config
        self.async_scheduling = scheduler_config.async_scheduling
        self.prefill_schedule_interval = scheduler_config.prefill_schedule_interval
        # Steps that scheduled tokens; empty schedule() calls don't count.
        self.num_executed_steps = 0

        self.aborts_queue = queue.Queue[list[str]]()

        self._idle_state_callbacks: list[Callable] = []

        # Mark the startup heap as static so that it's ignored by GC.
        # Reduces pause times of oldest generation collections.
        freeze_gc_heap()
        # If enable, attach GC debugger after static variable freeze.
        maybe_attach_gc_debug_callback()
        # Enable environment variable cache (e.g. assume no more
        # environment variable overrides after this point)
        enable_envs_cache()

    @instrument(span_name="Prepare model")
    def _initialize_kv_caches(self, vllm_config: VllmConfig) -> KVCacheConfig:
        start = time.time()

        # Get all kv cache needed by the model
        layer_configs = self.model_executor.get_kv_cache_layer_configs()
        mamba_block_size = resolve_mamba_block_size(vllm_config, layer_configs)
        if mamba_block_size is not None:
            vllm_config.cache_config.mamba_block_size = mamba_block_size
            self.model_executor.set_mamba_block_size(mamba_block_size)
            layer_configs = self.model_executor.get_kv_cache_layer_configs()

        # Resolve the KV cache layout before memory profiling: workers that
        # capture full cudagraphs initialize a minimal KV cache during it.
        # Attention-free models resolve the default so layout reads never precede
        # resolution.
        if vllm_config.cache_config.enable_extensible_kv_cache:
            # Disable it, everywhere, where it cannot be used.
            executor = self.model_executor
            reason = executor.extensible_kv_cache_unsupported_reason(layer_configs)
            if reason is not None:
                executor.disable_extensible_kv_cache(reason)
        layout = resolve_kv_cache_layout(
            vllm_config,
            self.model_executor.get_supported_kv_cache_layouts(),
            [lc for layers in layer_configs for lc in layers.values()],
        )

        global_kv_cache_groups = get_global_kv_cache_groups(vllm_config, layer_configs)
        vllm_config.adjust_dcp_kv_cache_interleave_size(global_kv_cache_groups)
        self.model_executor.set_kv_cache_layout(
            layout.name, vllm_config.parallel_config.cp_kv_cache_interleave_size
        )

        has_kv_cache = any(layer_configs)
        if has_kv_cache:
            if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
                # NOTE(yongji): should already be set
                # during _eep_scale_up_before_kv_init
                assert self.available_gpu_memory_for_kv_cache > 0
                available_gpu_memory = [self.available_gpu_memory_for_kv_cache] * len(
                    layer_configs
                )
            else:
                # Profiles the peak memory usage of the model to determine how
                # much memory can be allocated for kv cache.
                available_gpu_memory = self.model_executor.determine_available_memory()
                self.available_gpu_memory_for_kv_cache = available_gpu_memory[0]
        else:
            # Attention free models don't need memory for kv cache
            available_gpu_memory = [0] * len(layer_configs)

        assert len(layer_configs) == len(available_gpu_memory)

        # Track max_model_len before KV cache config to detect auto-fit changes
        max_model_len_before = vllm_config.model_config.max_model_len

        scheduler_kv_cache_config, worker_configs = plan_kv_cache(
            vllm_config, layer_configs, available_gpu_memory, global_kv_cache_groups
        )
        if not scheduler_kv_cache_config.kv_cache_groups:
            vllm_config.resolve_unchunked_prefill(no_kv_cache=True)

        # Workers were started before memory profiling and cache discovery.
        max_model_len_after = vllm_config.model_config.max_model_len
        if max_model_len_after != max_model_len_before:
            self.collective_rpc("update_max_model_len", args=(max_model_len_after,))

        verify_persistent_state_groups(vllm_config, scheduler_kv_cache_config)
        vllm_config.cache_config.num_gpu_blocks = scheduler_kv_cache_config.num_blocks
        kv_cache_groups = scheduler_kv_cache_config.kv_cache_groups
        if kv_cache_groups:
            # Exclude groups that opt out of prefix caching (e.g. a circular
            # buffer, a 1-block/req scratch buffer with a small ring block):
            # their small block_size would otherwise drag the global block_size
            # below the real allocator block size and desync it from mamba.
            participating = [
                g.block_size for g in kv_cache_groups if g.prefix_cacheable
            ]
            vllm_config.cache_config.block_size = min(
                participating
                if participating
                else [g.block_size for g in kv_cache_groups]
            )
        # With an extensible KV cache, `num_blocks` is the reserved capacity
        # until the post-warmup measurement below.
        extensible = vllm_config.cache_config.enable_extensible_kv_cache
        if kv_cache_groups and not extensible:
            update_kv_cache_capacity(vllm_config, scheduler_kv_cache_config)

        vllm_config.validate_block_size()

        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            scheduler_kv_cache_config, vllm_config
        )
        cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
            scheduler_kv_cache_config,
            vllm_config,
            scheduler_block_size,
            hash_block_size,
        )
        for config in (scheduler_kv_cache_config, *worker_configs):
            config.hash_block_size = hash_block_size
            config.cache_hit_alignment_tokens = cache_hit_alignment_tokens

        self.model_executor.initialize_from_config(worker_configs)
        compilation_times = []
        if not envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            compilation_times = self.model_executor.compile_or_warm_up_model()
        if extensible:
            num_blocks = finalize_extensible_kv_cache(
                vllm_config, scheduler_kv_cache_config, compilation_times
            )
            max_model_len = vllm_config.model_config.max_model_len
            if max_model_len != max_model_len_after:
                self.collective_rpc("update_max_model_len", args=(max_model_len,))
            self.model_executor.extend_kv_cache(num_blocks)

        kv_transfer_config = vllm_config.kv_transfer_config
        if (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_transfer_instance
        ):
            measure_mrope_position_limit(vllm_config, self.collective_rpc)
            self.collective_rpc("notify_kv_cache_ready")

        elapsed = time.time() - start
        compile_time = vllm_config.compilation_config.compilation_time
        encoder_compile_time = vllm_config.compilation_config.encoder_compilation_time
        if encoder_compile_time > 0:
            logger.info_once(
                "init engine (profile, create kv cache, warmup model) took "
                "%.2f s (compilation: %.2f s — language_model: %.2f s, "
                "encoder: %.2f s)",
                elapsed,
                compile_time + encoder_compile_time,
                compile_time,
                encoder_compile_time,
            )
        elif compile_time > 0:
            logger.info_once(
                "init engine (profile, create kv cache, warmup model) took "
                "%.2f s (compilation: %.2f s)",
                elapsed,
                compile_time,
            )
        else:
            logger.info_once(
                "init engine (profile, create kv cache, warmup model) took %.2f s",
                elapsed,
            )
        return scheduler_kv_cache_config

    def _initialize_effective_attention_block_size(self) -> None:
        cache_config = self.vllm_config.cache_config
        cache_config.effective_attention_block_size = None
        cache_manager = getattr(self.scheduler, "kv_cache_manager", None)
        if cache_manager is None:
            return
        block_sizes = {
            block_size
            for group, block_size in zip(
                cache_manager.kv_cache_config.kv_cache_groups,
                cache_manager.group_block_sizes,
                strict=True,
            )
            if issubclass(group.manager_cls, FullAttentionManager)
        }
        cache_config.effective_attention_block_size = (
            block_sizes.pop() if len(block_sizes) == 1 else None
        )

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        supported_tasks = self.model_executor.supported_tasks
        self._log_pooler_config(supported_tasks)
        return supported_tasks

    def _log_pooler_config(self, supported_tasks: tuple[SupportedTask, ...]) -> None:
        if self._pooler_config_logged:
            return

        model_config = self.vllm_config.model_config
        pooler_config = model_config.pooler_config
        if (
            self.vllm_config.parallel_config.data_parallel_rank_local
            or model_config.runner_type != "pooling"
            or pooler_config is None
        ):
            return

        supported_pooling_tasks = tuple(
            sorted(set(supported_tasks) & set(POOLING_TASKS))
        )
        if not supported_pooling_tasks:
            return

        self._pooler_config_logged = True
        task_set = set(supported_pooling_tasks)
        use_activation = pooler_config.use_activation
        if use_activation is None:
            use_activation = True
        sources = getattr(model_config, "_pooler_config_sources", {})
        pooling_type_field = (
            "seq_pooling_type"
            if task_set & {"embed", "classify"}
            else "tok_pooling_type"
        )

        def log_field(name: str, field: str) -> str:
            value = (
                use_activation
                if field == "use_activation"
                else getattr(pooler_config, field)
            )
            source = sources.get(field, "unknown")
            return f"{name}={value}(source={source})"

        log_items = [("pooling_type", pooling_type_field)]
        log_items.extend(
            (field, field)
            for field in POOLER_CONFIG_LOG_FIELDS
            if field != pooling_type_field
        )
        config_fields = ", ".join(log_field(name, field) for name, field in log_items)

        logger.info_once(
            "Resolved pooling config: %s, supported_tasks=%s",
            config_fields,
            supported_pooling_tasks,
        )

    def get_kv_cache_group_metadata(self) -> list[dict[str, int | str | None]]:
        """Return serializable KV cache metadata for external event consumers
        (e.g., Dynamo). This function has no call sites within vLLM but needs to
        be kept.
        """
        return [asdict(group) for group in self._kv_cache_group_metadata()]

    def _kv_cache_group_metadata(self) -> list[KVCacheGroupMetadata]:
        kv_cache_config = getattr(self.scheduler, "kv_cache_config", None)
        if kv_cache_config is None:
            return []

        kv_cache_manager = cast(Any, self.scheduler).kv_cache_manager
        return [
            KVCacheGroupMetadata(
                group_idx=group_idx,
                kind=get_kv_cache_kind(
                    group.manager_config, group.kv_cache_specs.values()
                ).value,
                block_size=block_size,
                sliding_window=getattr(
                    group.manager_config.params, "sliding_window", None
                ),
            )
            for group_idx, (group, block_size) in enumerate(
                zip(
                    kv_cache_config.kv_cache_groups,
                    kv_cache_manager.group_block_sizes,
                    strict=True,
                )
            )
        ]

    def add_request(self, request: Request, request_wave: int = 0):
        """Add request to the scheduler.

        `request_wave`: indicate which wave of requests this is expected to
        belong to in DP case
        """
        # Validate the request_id type.
        if not isinstance(request.request_id, str):
            raise TypeError(
                f"request_id must be a string, got {type(request.request_id)}"
            )

        if request.kv_transfer_params is not None and (
            not self.scheduler.get_kv_connector()
        ):
            logger.warning(
                "Got kv_transfer_params, but no KVConnector found. "
                "Disabling KVTransfer for this request."
            )

        if (
            request.ec_transfer_params is not None
            and self.scheduler.get_ec_connector() is None
        ):
            logger.warning(
                "Got ec_transfer_params, but no ECConnector found. "
                "Disabling ECTransfer for this request."
            )

        self.scheduler.add_request(request)
        if self.scheduler.has_unrecomputable_state:
            # A plain request of an input-driven model.
            refused = self.scheduler.refused_requests
            while refused:
                self._refuse_request(*refused.pop())
        if request.abort_immediately:
            # Immediately abort so the connector's request_finished hook runs
            # to free any pre-admission KV-transfer resources.
            self.abort_requests([request.request_id])

    def abort_requests(self, request_ids: list[str]) -> list[Request]:
        """Abort requests from the scheduler."""
        # TODO: The scheduler doesn't really need to know the
        # specific finish reason, TBD whether we propagate that
        # (i.e. client-aborted vs stop criteria met).
        return self.scheduler.finish_requests(
            request_ids, RequestStatus.FINISHED_ABORTED
        )

    def admit_stream(self, request: EngineCoreRequest) -> str | None:
        """Admit a persistent-state stream before any input, or return the
        refusal reason."""
        if not self.scheduler.has_unrecomputable_state:
            raise ValueError("admit_stream is not supported for this model")
        if self.scheduler.has_request(request.request_id):
            self._end_held_stream(request.request_id, RequestStatus.FINISHED_ERROR)
            return "duplicate_request_id"
        # Refuse before preprocessing, which starts compiling any grammar.
        if self._refused_stream_parameter(request) is not None:
            return "validation_error"
        if (
            reason := self.scheduler.stream_admission_refusal(request=request)
        ) is not None:
            return reason
        if request.prompt_token_ids is None:
            # A utility call carries no packed prompt; the first input brings one.
            request.prompt_token_ids = []
        req, _ = self.preprocess_add_request(request)
        return self.scheduler.admit_stream(req)

    @property
    def _input_driven(self) -> bool:
        """Whether the model declares the input-driven stream mode."""
        model_config = self.vllm_config.model_config
        return model_config.persistent_state_stream_mode == "input_driven"

    def _refused_stream_parameter(
        self, request: Request | EngineCoreRequest
    ) -> ParameterRefusal | None:
        """For an input-driven model, what refuses the admission of a stream
        that `request` admits or opens: a field, an adapter or a loaded custom
        logits processor; None otherwise."""
        if not self._input_driven:
            return None
        refusal = refused_stream_parameter(
            request.sampling_params, request.lora_request
        )
        if refusal is not None:
            return refusal
        return self._logits_processors_refusal

    @cached_property
    def _logits_processors_refusal(self) -> ParameterRefusal | None:
        # Read once: the processors a model loads are fixed at startup, and an
        # entry-point scan costs milliseconds of the busy loop.
        return logits_processors_refusal(self.vllm_config.model_config)

    def _end_held_stream(
        self,
        request_id: str,
        status: RequestStatus,
        error: RequestError | None = None,
    ) -> None:
        """End a held persistent-state request; a process engine core also
        publishes its terminal output."""
        self.scheduler.finish_requests(request_id, status)

    def _refuse_request(self, request: Request, error: RequestError) -> None:
        """Raise the refusal of a request that the scheduler refused at its
        ADD; a process engine core publishes it instead."""
        raise error.to_exception()

    def _held_state(self, streams_only: bool) -> str:
        """The ids of the held persistent-state streams, or of every held
        persistent-state request, joined; empty when none is held."""
        scheduler = self.scheduler
        if not scheduler.has_unrecomputable_state:
            return ""
        return ", ".join(
            scheduler.held_state_streams()
            if streams_only
            else scheduler.held_state_requests()
        )

    def _refuse_while_state_held(self, operation: str, streams_only: bool) -> None:
        if held := self._held_state(streams_only):
            raise RuntimeError(
                f"Cannot {operation} while persistent-state requests are held: {held}"
            )

    @contextmanager
    def log_error_detail(self, scheduler_output: SchedulerOutput):
        """Execute the model and log detailed info on failure."""
        try:
            yield
        except Exception as err:
            # We do not want to catch BaseException here since we're only
            # interested in dumping info when the exception is due to an
            # error from execute_model itself.

            # NOTE: This method is exception-free
            dump_engine_exception(
                self.vllm_config, scheduler_output, self.scheduler.make_stats()
            )
            raise err

    def _untimed_iteration_details(
        self, scheduler_output: SchedulerOutput | None
    ) -> SchedulerIterationDetails | None:
        """Details of a finished iteration that the output worker does not time."""
        enable_details = (
            self.vllm_config.observability_config.enable_logging_iteration_details
            # With GPU timing the worker returns the iteration's record later.
            and not self.vllm_config.gpu_iteration_timing
        )
        if not self.collect_stats or not enable_details:
            return None
        # 0-token step: DPEngineCoreProc logs the dummy batch it runs instead
        # (avoids double-log).
        if (
            scheduler_output is not None
            and scheduler_output.total_num_scheduled_tokens == 0
        ):
            return None

        iteration_index = getattr(self, "_iteration_index", 0)
        # scheduler_output=None marks a DP dummy iteration.
        if scheduler_output is None:
            iteration_details = SchedulerIterationDetails(
                iteration_index=iteration_index,
                num_ctx_requests=0,
                num_ctx_tokens=0,
                num_generation_requests=0,
                num_generation_tokens=0,
                is_dummy=True,
            )
        else:
            details = scheduler_output.iteration_details
            assert details is not None
            iteration_details = SchedulerIterationDetails(
                iteration_index=iteration_index,
                num_ctx_requests=details.num_ctx_requests,
                num_ctx_tokens=details.num_ctx_tokens,
                num_generation_requests=details.num_generation_requests,
                num_generation_tokens=details.num_generation_tokens,
                num_encoder_inputs=details.num_encoder_inputs,
                num_encoder_output_tokens=details.num_encoder_output_tokens,
                scheduled_workload=details.scheduled_workload,
            )
        self._iteration_index = iteration_index + 1
        return iteration_details

    def _make_iteration_details_stats(
        self, iteration_details: SchedulerIterationDetails
    ) -> SchedulerStats:
        stats = self.scheduler.make_stats() or SchedulerStats()
        stats.iteration_records = [iteration_details]
        return stats

    def _attach_iteration_details(
        self,
        outputs: dict[int, EngineCoreOutputs],
        iteration_details: SchedulerIterationDetails | None,
    ) -> None:
        if iteration_details is None:
            return

        if (eco := next(iter(outputs.values()), None)) is None:
            outputs[0] = eco = EngineCoreOutputs()
        if eco.scheduler_stats is None:
            eco.scheduler_stats = self._make_iteration_details_stats(iteration_details)
        else:
            # Replaces the worker output's (empty) list rather than extending it.
            eco.scheduler_stats.iteration_records = [iteration_details]

    def _attach_weight_version(self, outputs: dict[int, EngineCoreOutputs]) -> None:
        # Weight versions change only while generation is paused.
        for eco in outputs.values():
            eco.weight_version = self._weight_version.current

    def _should_throttle_prefills(self) -> bool:
        """Whether to defer prefills this step, to run them every Nth step.
        Overridden by the DP engine core to align across ranks."""
        interval = self.prefill_schedule_interval
        return interval > 1 and self.num_executed_steps % interval != 0

    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        """Schedule, execute, and make output.

        Returns tuple of outputs and a flag indicating whether the model
        was executed.
        """
        # Check for any requests remaining in the scheduler - unfinished,
        # or finished and not yet removed from the batch.
        if not self.scheduler.has_requests():
            return {}, False
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        if scheduler_output.total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)
        iteration_details = self._untimed_iteration_details(scheduler_output)

        # Before processing the model output, process any aborts that happened
        # during the model execution.
        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._attach_iteration_details(engine_core_outputs, iteration_details)
        self._attach_weight_version(engine_core_outputs)

        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0

    def _wait_for_new_request(self, batch_queue: deque) -> bool:
        """PP, with a free batch slot: wait on the oldest batch, but return True
        as soon as a request is added, to schedule it into the slot."""
        return (
            (self._pp_admission and self.deferred_step is None)
            and len(batch_queue) < self.batch_queue_size
            and self._handle_inputs_while_waiting(batch_queue[-1][0], stop_on_add=True)
        )

    def _wait_for_output(self, future: Future[Any]) -> Any:
        """Wait for a step's model output, meanwhile handling inputs if possible."""
        self._handle_inputs_while_waiting(future)
        return future.result()

    def _handle_inputs_while_waiting(
        self, future: Future[Any], stop_on_add: bool = False
    ) -> bool:
        """Handle inputs until the output is ready. Returns True if `stop_on_add`
        and a request was added first."""
        return False

    def post_step(self, model_executed: bool) -> None:
        # When using async scheduling we can't get draft token ids in advance,
        # so we update draft token ids in the worker process and don't
        # need to update draft token ids here.
        if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
            draft_token_ids = self.model_executor.take_draft_token_ids()
            if draft_token_ids is not None:
                self.scheduler.update_draft_token_ids(draft_token_ids)

    def step_with_batch_queue(
        self,
    ) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        """Schedule and execute batches with the batch queue.
        Note that if nothing to output in this step, None is returned.

        The execution flow is as follows:
        1. Try to schedule a new batch if the batch queue is not full.
        If a new batch is scheduled, directly return an empty engine core
        output. In other words, fulfilling the batch queue has a higher priority
        than getting model outputs.
        2. If there is no new scheduled batch, meaning that the batch queue
        is full or no other requests can be scheduled, we block until the first
        batch in the job queue is finished.
        3. Update the scheduler from the output.
        """
        batch_queue = self.batch_queue
        assert batch_queue is not None

        # Try to schedule a new batch if the batch queue is not full, but
        # the scheduler may return an empty batch if all requests are scheduled.
        # Note that this is not blocking.
        assert len(batch_queue) < self.batch_queue_size

        model_executed = False
        # Workers need a deferred step's sample_tokens() before the next step.
        if self.deferred_step is None and self.scheduler.should_schedule():
            scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
            with self.log_error_detail(scheduler_output):
                exec_future = self.model_executor.execute_model(
                    scheduler_output, non_block=True
                )
            if not self.is_mm_encoder_only:
                model_executed = scheduler_output.total_num_scheduled_tokens > 0
            if model_executed:
                self.num_executed_steps += 1

            if self.is_pooling_model or not model_executed:
                # No sampling required (no requests scheduled).
                future = cast(Future[ModelRunnerOutput], exec_future)
            else:
                if not scheduler_output.pending_structured_output_tokens:
                    if scheduler_output.has_structured_output_spec_decode:
                        draft_token_ids = self.model_executor.take_draft_token_ids()
                        if draft_token_ids is not None:
                            self.scheduler.update_draft_token_ids_in_output(
                                draft_token_ids, scheduler_output
                            )
                    # We aren't waiting for any tokens, get any grammar output
                    # and sample immediately.
                    grammar_output = self.scheduler.get_grammar_bitmask(
                        scheduler_output
                    )
                    future = self.model_executor.sample_tokens(
                        grammar_output, non_block=True
                    )
                else:
                    # We need to defer sampling until we have processed the model
                    # outputs from the prior steps.
                    self.deferred_step = (scheduler_output, exec_future)

            if self.deferred_step is None:
                # Add this step's future to the queue.
                batch_queue.appendleft((future, scheduler_output, exec_future))
                if len(batch_queue) < self.batch_queue_size and (
                    model_executed or self.scheduler.should_schedule()
                ):
                    # Don't block on next worker response unless the queue is full
                    # or there are no more requests to schedule.
                    return None, model_executed

        elif not batch_queue:
            # Queue is empty. We should not reach here since this method should
            # only be called when the scheduler contains requests or the queue
            # is non-empty.
            return None, False

        if self._wait_for_new_request(batch_queue):
            # Schedule the newly arrived request into the free slot.
            return None, model_executed

        # Block until the next result is available.
        future, scheduler_output, exec_model_fut = batch_queue.pop()
        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)
            if model_output is None:
                # None from sample_tokens() implies that the original execute_model()
                # call failed - raise that exception.
                exec_model_fut.result()
                raise RuntimeError("unexpected error")
        iteration_details = self._untimed_iteration_details(scheduler_output)

        # Before processing the model output, process any aborts that happened
        # during the model execution.
        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._attach_iteration_details(engine_core_outputs, iteration_details)
        self._attach_weight_version(engine_core_outputs)

        # NOTE(nick): We can either handle the deferred tasks here or save
        # in a field and do it immediately once step_with_batch_queue is
        # re-called. The latter slightly favors TTFT over TPOT/throughput.
        # With async scheduling depth > 2, wait until no queued step shares a
        # request with the deferred one.
        if self.deferred_step is not None and not any(
            so.shares_requests_with(self.deferred_step[0]) for _, so, _ in batch_queue
        ):
            deferred_scheduler_output, exec_future = self.deferred_step
            self.deferred_step = None
            # Update the deferred scheduler output before computing its grammar
            # bitmask.
            if deferred_scheduler_output.has_structured_output_spec_decode:
                draft_token_ids = self.model_executor.take_draft_token_ids()
                if draft_token_ids is not None:
                    # Update the draft token ids in the scheduler output while
                    # preserving the worker-provided draft slots.
                    self.scheduler.update_draft_token_ids_in_output(
                        draft_token_ids, deferred_scheduler_output
                    )
            # We now have the tokens needed to compute the bitmask for the
            # deferred request. Get the bitmask and call sample tokens.
            grammar_output = self.scheduler.get_grammar_bitmask(
                deferred_scheduler_output
            )
            future = self.model_executor.sample_tokens(grammar_output, non_block=True)
            batch_queue.appendleft((future, deferred_scheduler_output, exec_future))

        return engine_core_outputs, model_executed

    def _process_aborts_queue(self):
        if not self.aborts_queue.empty():
            request_ids = []
            while not self.aborts_queue.empty():
                ids = self.aborts_queue.get_nowait()
                # Should be a list here, but also handle string just in case.
                request_ids.extend((ids,) if isinstance(ids, str) else ids)
            # More efficient to abort all as a single batch.
            self.abort_requests(request_ids)

    def shutdown(self):
        logger.debug_once("[shutdown] EngineCore: tearing down local resources")
        self.structured_output_manager.clear_backend()
        if self.model_executor:
            self.model_executor.shutdown()
        if self.scheduler:
            self.scheduler.shutdown()

        # Undo the gc.freeze() from __init__ so that the objects allocated
        # during engine startup (model weights, KV caches, etc.) become
        # visible to the garbage collector again. Without this, deleting
        # the engine in-process (e.g. unit tests) leaks GPU memory.
        gc.unfreeze()
        # Tear down distributed state initialized in this EngineCore process
        # before it exits and release cached memory.
        cleanup_dist_env_and_memory()
        logger.debug_once("[shutdown] EngineCore: local resource teardown complete")

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ):
        self.model_executor.profile(
            is_start,
            profile_prefix,
            delay_iterations=delay_iterations,
            max_iterations=max_iterations,
            profiler_kwargs=profiler_kwargs,
        )

    def reset_mm_cache(self):
        # NOTE: Since this is mainly for debugging, we don't attempt to
        # re-sync the internal caches (P0 sender, P1 receiver)
        if self.scheduler.has_unfinished_requests():
            logger.warning(
                "Resetting the multi-modal cache when requests are "
                "in progress may lead to desynced internal caches."
            )

        # The cache either exists in EngineCore or WorkerWrapperBase
        if self.mm_receiver_cache is not None:
            self.mm_receiver_cache.clear_cache()

        self.model_executor.reset_mm_cache()

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        return self.scheduler.reset_prefix_cache(
            reset_running_requests, reset_connector
        )

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings computed with old weights are not reused.
        Clears both the scheduler's cache manager and the GPU model runner's cache.
        """
        # NOTE: Since this is mainly for debugging, we don't attempt to
        # re-sync the internal caches (P0 sender, P1 receiver)
        if self.scheduler.has_unfinished_requests():
            logger.warning(
                "Resetting the encoder cache when requests are "
                "in progress may lead to desynced internal caches."
            )

        # Reset the scheduler's encoder cache manager (logical state)
        self.scheduler.reset_encoder_cache()
        # Reset the GPU model runner's encoder cache (physical storage)
        self.model_executor.reset_encoder_cache()

    def _set_kv_connector_handshake_metadata(self) -> None:
        # If a KV connector is initialized for scheduler, we want to collect
        # handshake metadata from all workers so the connector in the scheduler
        # will have the full context
        kv_connector = self.scheduler.get_kv_connector()
        if kv_connector is not None:
            # Collect and store KV connector xfer metadata from workers
            # (after KV cache registration)
            xfer_handshake_metadata = (
                self.model_executor.get_kv_connector_handshake_metadata()
            )

            if xfer_handshake_metadata:
                # xfer_handshake_metadata is list of dicts from workers
                # Each dict already has structure {(pp_rank, tp_rank): metadata}
                # Merge all worker dicts into a single dict
                content: dict[tuple[int, int], Any] = {}
                for worker_dict in xfer_handshake_metadata:
                    if worker_dict is not None:
                        content.update(worker_dict)
                kv_connector.set_xfer_handshake_metadata_pp_aware(content)

    def _reset_caches(
        self,
        reset_running_requests: bool = True,
        reset_connector: bool = True,
        reset_mm_cache: bool = True,
    ) -> None:
        # reset_connector=True so external connectors clear alongside
        # local caches, matching the pause_generation(clear_cache=True)
        # contract. No-op when no connector is configured.
        # A held state request refuses the reset however running requests
        # are treated, since the reset discards its pages.
        self._refuse_while_state_held("reset caches", streams_only=False)
        if not self.reset_prefix_cache(
            reset_running_requests=reset_running_requests,
            reset_connector=reset_connector,
        ):
            raise RuntimeError("Failed to reset the KV connector cache.")
        if reset_mm_cache:
            self.reset_mm_cache()
        self.reset_encoder_cache()

    def _finish_pause(
        self, clear_cache: bool, reset_connector: bool, reset_mm_cache: bool
    ) -> None:
        # The drain of a checkpoint prepare is complete. A failure leaves the
        # engine FAILED instead of serving, as nothing waits on this pause.
        preparing = self._checkpoint_state == CheckpointState.PREPARING
        try:
            # A completed pause promises an idle device: nothing else waits on
            # the last dummy batch an idle DP rank launches.
            self.model_executor.collective_rpc("synchronize_device")
            if clear_cache:
                self._reset_caches(
                    reset_connector=reset_connector, reset_mm_cache=reset_mm_cache
                )
                self._set_kv_cache_reclaimable(True)
            if self.vllm_config.aux_output_config.enabled:
                aux_connector = self.scheduler.aux_output_connector  # type: ignore
                if (metadata := aux_connector.flush_metadata()) is not None:
                    self.collective_rpc("flush_aux_output", args=(metadata,))
            if preparing:
                checkpoint_resources.prepare(self, self._checkpoint_release_weights)
                self._checkpoint_state = CheckpointState.PREPARED
        except Exception as e:
            if not preparing:
                raise
            self._fail_checkpoint(e)

    def pause_scheduler(
        self,
        mode: PauseMode = "abort",
        clear_cache: bool = True,
        reset_connector: bool = True,
        reset_mm_cache: bool = True,
    ) -> Future | None:
        """Pause generation; behavior depends on mode.

        All pause modes queue new adds -- "abort" and "keep" skip step();
        "wait" allows step() so in-flight requests can drain.

        - `abort`: Set PAUSED_NEW, abort all requests, wait for abort
          outputs to be sent (when running with output_queue), optionally
          clear caches, then complete the returned Future.
        - `wait`: Set PAUSED_NEW (queue adds, keep stepping); when drained,
          optionally clear caches, then complete the returned Future.
        - `keep`: Set PAUSED_ALL; return a Future that completes when the
          output queue is empty.

        `reset_connector` and `reset_mm_cache` decide whether clearing caches
        also resets the KV connector's cache and the multimodal processor cache.
        """
        if mode not in get_args(PauseMode):
            raise ValueError(f"Invalid pause mode: {mode}")
        if mode == "wait":
            raise ValueError("'wait' mode can't be used in inproc-engine mode")
        if clear_cache and mode != "abort":
            self._refuse_while_state_held("clear the cache", streams_only=False)

        if mode == "abort":
            self.scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)

        pause_state = PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
        self.scheduler.set_pause_state(pause_state)
        if clear_cache and not reset_connector:
            # Pending connector stores still read the KV cache that a sleep
            # discards. Step until they finish, as EngineCoreProc does before
            # it completes a pause.
            while self.scheduler.has_requests() or self.batch_queue:
                _, model_executed = self.step_fn()
                self.post_step(model_executed)
                if not model_executed:
                    time.sleep(0.001)
        self._finish_pause(clear_cache, reset_connector, reset_mm_cache)

        return None

    def resume_scheduler(self) -> None:
        """Resume the scheduler and flush any requests queued while paused."""
        if not self._checkpoint_state.is_restored:
            raise RuntimeError(
                f"Cannot resume scheduling while the checkpoint state is "
                f"{self._checkpoint_state}"
            )
        if self.model_executor.is_sleeping:
            # Memory is partly asleep; wake_up resumes once it is all resident.
            logger.debug("Resume deferred until wake_up: the engine is asleep.")
            return
        self._set_kv_cache_reclaimable(False)
        self.scheduler.set_pause_state(PauseState.UNPAUSED)
        if self._checkpoint_state == CheckpointState.RESTORING:
            self._checkpoint_state = CheckpointState.RUNNING

    def _set_kv_cache_reclaimable(self, reclaimable: bool) -> None:
        """Tell the workers whether their extensible KV cache holds nothing to
        keep, as from a pause that cleared it until the resume, so that a weight
        reload may borrow its memory."""
        if reclaimable == self._kv_cache_reclaimable:
            return
        self._kv_cache_reclaimable = reclaimable
        executor = self.model_executor
        if executor.vllm_config.cache_config.enable_extensible_kv_cache:
            executor.collective_rpc("set_kv_cache_reclaimable", args=(reclaimable,))

    def is_scheduler_paused(self) -> bool:
        """Return whether the scheduler is in any pause state."""
        return self.scheduler.pause_state != PauseState.UNPAUSED

    def sleep(
        self,
        level: int = 1,
        mode: PauseMode = "abort",
        reset_connector: bool = True,
    ) -> None | Future:
        """Put the engine to sleep at the specified level.

        Args:
            level: Sleep level.
                - Level 0: Pause scheduling only. Requests are still accepted
                           but not processed. No GPU memory changes.
                - Level 1: Offload model weights to CPU, discard KV cache.
                - Level 2: Discard model parameters and KV cache.
            mode: Pause mode - how to deal with any existing requests, see
                documentation of pause_scheduler method.
            reset_connector: Also reset the KV connector's cache; see
                `LLM.sleep`.

        """
        if self._checkpoint_state != CheckpointState.RUNNING:
            raise RuntimeError(
                f"Cannot sleep while the checkpoint state is {self._checkpoint_state}"
            )
        # Pause scheduler before sleeping.
        clear_prefix_cache = level >= 1
        pause_future = self.pause_scheduler(
            mode=mode,
            clear_cache=clear_prefix_cache,
            reset_connector=reset_connector,
        )
        if level < 1:
            return pause_future

        # Level 1+: Delegate to executor for GPU memory management
        model_executor = self.model_executor
        if pause_future is None:
            model_executor.sleep(level)
            return None

        future = Future[Any]()

        def pause_complete(f: Future):
            try:
                f.result()  # propagate any exception
                future.set_result(model_executor.sleep(level))
            except Exception as e:
                future.set_exception(e)

        logger.info("Waiting for in-flight requests to complete before sleeping...")
        pause_future.add_done_callback(pause_complete)
        return future

    def wake_up(self, tags: list[str] | None = None) -> bool:
        """Wake up the engine from sleep.

        Args:
            tags: Tags to wake up. Use ["scheduling"] for level 0 wake up.

        Returns:
            Whether all executor memory is resident again (fully awake).

        """
        if not self._checkpoint_state.is_restored:
            raise RuntimeError(
                f"Cannot wake up while the checkpoint state is {self._checkpoint_state}"
            )
        if tags is not None and "scheduling" in tags:
            # Remove "scheduling" from tags if there are other tags to process.
            tags = [t for t in tags if t != "scheduling"]

        was_sleeping = self.model_executor.is_sleeping
        if tags is None or tags:
            self.model_executor.wake_up(tags)
            if tags is None or "kv_cache" in tags:
                # Peers must load the re-registered KV cache.
                self._set_kv_connector_handshake_metadata()

        # Partial wakes intentionally keep the remaining allocations asleep.
        # Resume scheduling only once all executor memory is resident again.
        fully_awake = not self.model_executor.is_sleeping
        if fully_awake:
            if was_sleeping and self.scheduler.has_unrecomputable_state:
                # The in-tree sleep backends restore memory at its old
                # addresses, which keeps the model state's graphs valid; a
                # backend that does not would invalidate them.
                self.collective_rpc("recapture_model_state_graphs")
            self.resume_scheduler()
        return fully_awake

    def release_kv_cache_memory(self, reset_connector: bool = True) -> None:
        """Discard KV cache physical memory. Requires a completed pause
        and all executor memory to be resident. Kept requests are recomputed
        after wake-up. `reset_connector` is as for `sleep`.
        """
        self._refuse_while_state_held("release the KV cache", streams_only=False)
        if not (
            self.is_scheduler_paused()
            and not self.scheduler.has_requests()
            and not self.batch_queue
        ):
            raise RuntimeError(
                "release_kv_cache_memory() requires a completed pause first"
            )
        if self.model_executor.is_sleeping:
            raise RuntimeError(
                "release_kv_cache_memory() requires all executor memory to be resident"
            )
        self._reset_caches(reset_connector=reset_connector)
        self.model_executor.discard(("kv_cache",))

    def checkpoint_state(self) -> tuple[CheckpointState, str | None]:
        return self._checkpoint_state, self._checkpoint_error

    def _fail_checkpoint(self, error: Exception) -> None:
        logger.exception("Process checkpoint lifecycle failed")
        self._checkpoint_state = CheckpointState.FAILED
        self._checkpoint_error = str(error)

    def is_sleeping(self) -> bool:
        """Check if engine is sleeping at any level."""
        return self.is_scheduler_paused() or self.model_executor.is_sleeping

    def is_inference_ready(self) -> bool:
        """Whether the engine can accept and process new requests: it is not
        paused (including for a checkpoint) or asleep, and no weight update has
        left the weights incomplete."""
        return not self.is_sleeping() and not any(
            self.collective_rpc("has_incomplete_weight_update")
        )

    def execute_dummy_batch(self):
        self.model_executor.execute_dummy_batch()

    def compute_weight_checksums(self, model: str = "target") -> list[dict[str, str]]:
        return self.collective_rpc("compute_weight_checksums", args=(model,))

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_executor.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_executor.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_executor.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_executor.pin_lora(lora_id)

    def save_sharded_state(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> None:
        self.model_executor.save_sharded_state(
            path=path, pattern=pattern, max_size=max_size
        )

    def collective_rpc(
        self,
        method: str | Callable[..., _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> list[_R]:
        return self.model_executor.collective_rpc(method, timeout, args, kwargs)

    def set_weight_version(
        self, weight_version: str, from_finish: bool = False
    ) -> None:
        self._weight_version.set(weight_version, from_finish=from_finish)

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self._weight_version.finish(weight_version, self.collective_rpc)

    def get_weight_version(self) -> str:
        """Return the latest committed weight version."""
        return self._weight_version.current

    def get_weight_info(self) -> tuple[str, str]:
        return self._weight_version.get_info(self.collective_rpc)

    def preprocess_add_request(self, request: EngineCoreRequest) -> tuple[Request, int]:
        """Preprocess the request.

        This function could be directly used in input processing thread to allow
        request initialization running in parallel with Model forward
        """
        # Note on thread safety: no race condition.
        # `mm_receiver_cache` is reset at the end of LLMEngine init,
        # and will only be accessed in the input processing thread afterwards.
        if self.mm_receiver_cache is not None and request.mm_features:
            request.mm_features = self.mm_receiver_cache.get_and_update_features(
                request.mm_features
            )

        # The sender cache has already been updated, even for rejected requests.
        if (pooling_params := request.pooling_params) is not None:
            supported_pooling_tasks = [
                task for task in self.get_supported_tasks() if task in POOLING_TASKS
            ]
            if pooling_params.task not in supported_pooling_tasks:
                raise VLLMValidationError(
                    f"Unsupported task: {pooling_params.task!r} "
                    f"Supported tasks: {supported_pooling_tasks}",
                    parameter="task",
                )
            # Frontends without input processing (the Rust frontend) send the
            # request's own values; resolving them again is a no-op.
            pooling_params.verify(self.vllm_config.model_config)

        lora_config = self.vllm_config.lora_config
        params = request.sampling_params
        if lora_config is not None and params is not None:
            lora_config.validate_prompt_logprobs(params)

        watermark_config = self.vllm_config.watermark_config
        # Greedy decoding and trace replay cannot be watermarked; leave their
        # flag as the frontend resolved it.
        if (
            watermark_config
            and watermark_config.enforce
            and params
            and params.temperature != 0
            and params.trace_decode_token_ids is None
        ):
            if params.watermarking is False:
                warn_watermarking_override()
            params.watermarking = True

        prepare_object_request(self.vllm_config, request)
        frontend_hashes = frontend_block_hashes(request, self.prefix_hash_config)
        req = Request.from_engine_core_request(
            request, self.request_block_hasher, frontend_hashes
        )
        if req.kv_transfer_params:
            validate_transferred_mrope_position_delta(self.vllm_config, req)
        # A continuation keeps its stream's grammar, so it compiles none.
        if req.use_structured_output and not request.continuation:
            # Note on thread safety: no race condition.
            # `grammar_init` is invoked in the input processing thread and, to
            # admit a persistent-state stream, in the core loop. If both build
            # the same backend first, either one serves. For
            # `structured_output_manager`, each request is independent and
            # grammar compilation is async. Scheduler always checks grammar
            # compilation status before scheduling request.
            self.structured_output_manager.grammar_init(req)
        return req, request.current_wave

    def _eep_scale_up_before_kv_init(self):
        raise NotImplementedError

    def _eep_send_engine_core_notification(
        self, notification_type: EEPNotificationType
    ):
        raise NotImplementedError


class EngineShutdownState(IntEnum):
    RUNNING = 0
    REQUESTED = 1
    SHUTTING_DOWN = 2


# Input types that EngineCoreProc handles while waiting for a step's output.
# Others are deferred until the step completes.
_INPUTS_HANDLED_DURING_STEP = (
    EngineCoreRequestType.ADD,
    EngineCoreRequestType.ABORT,
    EngineCoreRequestType.EXECUTOR_FAILED,
    EngineCoreRequestType.WAKEUP,
)
# While waiting for a step's output, how long to busy-poll for new inputs
# before falling back to a blocking wait for the output.
_INPUT_SPIN_DURATION_S = 1.0
# With a free batch slot, how often to check for new requests after spinning.
_INPUT_POLL_INTERVAL_S = 0.001


class EngineCoreProc(EngineCore):
    """ZMQ-wrapper for running EngineCore in background process."""

    ENGINE_CORE_DEAD = b"ENGINE_CORE_DEAD"
    addresses: EngineZmqAddresses
    # Whether _report_idle() last reported the engine as idle.
    _reported_idle = False

    @instrument(span_name="EngineCoreProc init")
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        handshake_address: str,
        executor_class: type[Executor],
        collect_stats: bool,
        client_handshake_address: str | None = None,
        tensor_queue: Queue | None = None,
        *,
        engine_index: int = 0,
    ):
        self.input_queue = queue.Queue[tuple[EngineCoreRequestType, Any]]()
        self.output_queue = queue.Queue[tuple[int, EngineCoreOutputs] | bytes]()
        # Inputs taken from input_queue while waiting for a step's output that
        # must not be handled until the step completes (see _wait_for_output).
        self._deferred_inputs = deque[tuple[EngineCoreRequestType, Any]]()

        executor_fail_callback = lambda: self.input_queue.put_nowait(
            (EngineCoreRequestType.EXECUTOR_FAILED, b"")
        )

        self.engine_index = engine_index
        identity = self.engine_index.to_bytes(length=2, byteorder="little")
        self.engines_running = False
        self.shutdown_state = EngineShutdownState.RUNNING
        # Monotonic time at which shutdown aborts the remaining requests.
        self._shutdown_deadline = float("inf")
        self.reject_new_requests = False
        # Restores suffix this id, which already has the DP rank.
        kv_transfer_config = vllm_config.kv_transfer_config
        self._startup_kv_engine_id = (
            kv_transfer_config.engine_id if kv_transfer_config is not None else None
        )

        # Receiver for tensor IPC
        self.tensor_ipc_receiver: TensorIpcReceiver | None = None
        if tensor_queue is not None:
            self.tensor_ipc_receiver = TensorIpcReceiver(tensor_queue)
            logger.info("Using tensor IPC queue for multimodal tensor sharing")

        with self._perform_handshakes(
            handshake_address,
            identity,
            local_client,
            vllm_config,
            client_handshake_address,
        ) as addresses:
            # Set up data parallel environment.
            self.has_coordinator = addresses.coordinator_output is not None
            self.frontend_stats_publish_address = (
                addresses.frontend_stats_publish_address
            )
            logger.debug(
                "Has DP Coordinator: %s, stats publish address: %s",
                self.has_coordinator,
                self.frontend_stats_publish_address,
            )
            internal_dp_balancing = (
                self.has_coordinator
                and not vllm_config.parallel_config.data_parallel_external_lb
            )
            # Only publish request queue stats to coordinator for "internal"
            # and "hybrid" LB modes.
            self.publish_dp_lb_stats = internal_dp_balancing
            self.last_counts = (0, 0)

            self.addresses = addresses
            self.process_input_queue_block = True
            if (kv_events_config := vllm_config.kv_events_config) is not None:
                kv_events_config._frontend_endpoint = addresses.kv_events
            self._init_data_parallel(vllm_config)

            super().__init__(
                vllm_config,
                executor_class,
                collect_stats,
                executor_fail_callback,
                internal_dp_balancing,
            )

            # Initialize fault tolerance settings.
            self.enable_fault_tolerance = (
                vllm_config.parallel_config.enable_fault_tolerance
            )
            if self.enable_fault_tolerance:
                self.ft_sentinel = EngineCoreSentinel(
                    engine=self,
                    parallel_config=vllm_config.parallel_config,
                )

            # Cache the tasks for the ready response: the handshake below must not
            # wait on a worker RPC.
            self.get_supported_tasks()

            # Background Threads and Queues for IO. These enable us to
            # overlap ZMQ socket IO with GPU since they release the GIL,
            # and to overlap some serialization/deserialization with the
            # model forward pass.
            # Threads handle Socket <-> Queues and core_busy_loop uses Queue.
            ready_event = threading.Event()
            input_thread = threading.Thread(
                target=self.process_input_sockets,
                args=(
                    addresses.inputs,
                    addresses.coordinator_input,
                    identity,
                    ready_event,
                ),
                daemon=True,
            )
            input_thread.start()

            self.output_thread = threading.Thread(
                target=self.process_output_sockets,
                args=(
                    addresses.outputs,
                    addresses.coordinator_output,
                    self.engine_index,
                ),
                daemon=True,
            )
            self.output_thread.start()

            # Don't complete handshake until DP coordinator ready message is
            # received.
            while not ready_event.wait(timeout=10):
                if not input_thread.is_alive():
                    raise RuntimeError("Input socket thread died during startup")
                assert addresses.coordinator_input is not None
                logger.info("Waiting for READY message from DP Coordinator...")

            # Send initial scheduler stats so that the scheduler-state gauges
            # are exported before the first request.
            if (stats := self.scheduler.make_stats()) is not None:
                self.output_queue.put_nowait(
                    (0, EngineCoreOutputs(scheduler_stats=stats))
                )

            # Completes once the drain does, which for DP happens in the busy loop.
            if vllm_config.model_config.checkpoint_prepare_on_startup and (
                refusal := self.checkpoint_prepare()
            ):
                raise RuntimeError(refusal)

    @contextmanager
    def _perform_handshakes(
        self,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        vllm_config: VllmConfig,
        client_handshake_address: str | None,
    ) -> Generator[EngineZmqAddresses, None, None]:
        """Perform startup handshakes.

        For DP=1 or offline mode, this is with the colocated front-end process.

        For DP>1 with internal load-balancing this is with the shared front-end
        process which may reside on a different node.

        For DP>1 with external or hybrid load-balancing, two handshakes are
        performed:
            - With the rank 0 front-end process which retrieves the
              DP Coordinator ZMQ addresses and DP process group address.
            - With the colocated front-end process which retrieves the
              client input/output socket addresses.
        with the exception of the rank 0 and colocated engines themselves which
        don't require the second handshake.

        Here, "front-end" process can mean the process containing the engine
        core client (which is the API server process in the case the API
        server is not scaled out), OR the launcher process running the
        run_multi_api_server() function in serve.py.
        """
        input_ctx = zmq.Context()
        is_local = local_client and client_handshake_address is None
        headless = not local_client
        handshake = self._perform_handshake(
            input_ctx,
            handshake_address,
            identity,
            is_local,
            headless,
            vllm_config,
            vllm_config.parallel_config,
        )
        if client_handshake_address is None:
            # We only need to handshake with one party.
            with handshake as addresses:
                yield addresses
        else:
            # We need to handshake with rank 0 front-end and our colocated frontend.
            assert local_client
            local_handshake = self._perform_handshake(
                input_ctx, client_handshake_address, identity, True, False, vllm_config
            )
            with handshake as addresses, local_handshake as client_addresses:
                # 1. Obtain DP Coordinator zmq address and DP process group address
                #    (addresses).
                # 2. Add front-end input/output addresses from colocated front-end
                #    (client_addresses).
                addresses.inputs = client_addresses.inputs
                addresses.outputs = client_addresses.outputs
                addresses.kv_events = client_addresses.kv_events
                yield addresses

        # Update config which may have changed from the handshake
        vllm_config.__post_init__()

    @contextmanager
    def _perform_handshake(
        self,
        ctx: zmq.Context,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        headless: bool,
        vllm_config: VllmConfig,
        parallel_config_to_update: ParallelConfig | None = None,
    ) -> Generator[EngineZmqAddresses, None, None]:
        with make_zmq_socket(
            ctx,
            handshake_address,
            zmq.DEALER,
            identity=identity,
            linger=5000,
            bind=False,
        ) as handshake_socket:
            # Register engine with front-end.
            addresses = self.startup_handshake(
                handshake_socket, local_client, headless, parallel_config_to_update
            )
            yield addresses

            # Send ready message.
            ready_msg = {
                "status": "READY",
                "local": local_client,
                "headless": headless,
            }
            # Include config hash for DP configuration validation
            if vllm_config.parallel_config.data_parallel_size > 1:
                ready_msg["parallel_config_hash"] = hash_config(
                    vllm_config.parallel_config
                )
            if vllm_config.parallel_config.enable_elastic_ep:
                ready_msg["coord_store_port"] = (
                    vllm_config.parallel_config._coord_store_port
                )
                ready_msg["elastic_ep_max_dp_size"] = (
                    vllm_config.parallel_config.elastic_ep_max_dp_size
                )
                ready_msg["num_redundant_experts"] = (
                    vllm_config.parallel_config.eplb_config.num_redundant_experts
                )

            handshake_socket.send(msgspec.msgpack.encode(ready_msg))

    @staticmethod
    def startup_handshake(
        handshake_socket: zmq.Socket,
        local_client: bool,
        headless: bool,
        parallel_config: ParallelConfig | None = None,
    ) -> EngineZmqAddresses:
        # Send registration message.
        handshake_socket.send(
            msgspec.msgpack.encode(
                {
                    "status": "HELLO",
                    "local": local_client,
                    "headless": headless,
                }
            )
        )

        # Receive initialization message.
        logger.debug("Waiting for init message from front-end.")
        if not handshake_socket.poll(timeout=HANDSHAKE_TIMEOUT_MINS * 60_000):
            raise RuntimeError(
                "Did not receive response from front-end "
                f"process within {HANDSHAKE_TIMEOUT_MINS} "
                f"minutes"
            )
        init_bytes = handshake_socket.recv()
        num_redundant_experts: int | None = None
        if (
            envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH
            and parallel_config is not None
            and parallel_config.data_parallel_external_lb
        ):
            from vllm.distributed.elastic_ep.external_elastic_ep import (
                ExternalElasticEPScaleUpHandshakeMetadata,
            )

            scale_up_message = msgspec.msgpack.decode(
                init_bytes, type=ExternalElasticEPScaleUpHandshakeMetadata
            )
            init_message = scale_up_message.engine_metadata
            num_redundant_experts = scale_up_message.num_redundant_experts
            parallel_config.elastic_ep_max_dp_size = (
                scale_up_message.elastic_ep_max_dp_size
            )
        else:
            init_message = msgspec.msgpack.decode(
                init_bytes, type=EngineHandshakeMetadata
            )
        logger.debug("Received init message: %s", init_message)

        if parallel_config is not None:
            for key, value in init_message.parallel_config.items():
                setattr(parallel_config, key, value)
            if num_redundant_experts is not None:
                parallel_config.eplb_config.num_redundant_experts = (
                    num_redundant_experts
                )

        return init_message.addresses

    @staticmethod
    def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
        """Launch EngineCore busy loop in background process."""
        vllm_config: VllmConfig = kwargs["vllm_config"]
        if logging_config := getattr(vllm_config, "logging_config", None):
            configure_logging(logging_config)

        # Ensure we can serialize transformer config after spawning
        maybe_register_config_serialize_by_value()

        engine_core: EngineCoreProc | None = None
        signal_callback: SignalCallback | None = None
        clean_shutdown = False
        try:
            parallel_config: ParallelConfig = vllm_config.parallel_config
            data_parallel = parallel_config.data_parallel_size > 1 or dp_rank > 0
            if data_parallel:
                parallel_config.data_parallel_rank_local = local_dp_rank
                process_title = f"EngineCore_DP{dp_rank}"
            else:
                process_title = "EngineCore"
            set_process_title(process_title)
            maybe_init_worker_tracer("vllm.engine_core", "engine_core", process_title)
            decorate_logs()
            if parallel_config.numa_bind:
                numa_utils.log_current_affinity_state(process_title)

            if data_parallel and vllm_config.kv_transfer_config is not None:
                # modify the engine_id and append the dp_rank to it to ensure
                # that the kv_transfer_config is unique for each DP rank.
                vllm_config.kv_transfer_config.engine_id = (
                    f"{vllm_config.kv_transfer_config.engine_id}_dp{dp_rank}"
                )
                logger.debug(
                    "Setting kv_transfer_config.engine_id to %s",
                    vllm_config.kv_transfer_config.engine_id,
                )

            # declare engine core as None and register signal handler before
            # engine_core initialization in case engine core process is terminated
            # in the middle of initialization. For example, frontend process exits
            # unexpectedly, if signal handler is not registered, engine core process
            # will use default signal handler which will terminate the process
            # silently. If engine core model executor has been initialized, it will
            # not be terminated asap. Register signal handler early and only log a
            # message will make engine core process alive. engine core process and
            # its subprocesses(model executor processes) will be force killed in
            # CoreEngineProcManager.shutdown.
            engine_core = None
            # A termination signal can arrive while engine_core is still being
            # constructed. At that point the request cannot be recorded on
            # engine_core, so keep it in its own flag and apply it later.
            shutdown_requested = False

            def wakeup_engine():
                # Wakes up idle engine via input_queue when shutdown is requested
                # Not safe in a signal handler - we may interrupt the main thread
                # while it is holding the non-reentrant input_queue.mutex
                assert engine_core is not None
                engine_core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

            def signal_handler(signum, frame):
                nonlocal shutdown_requested
                signal_name = signal.Signals(signum).name
                logger.info(
                    "[shutdown] EngineCore: trigger received signal=%s",
                    signal_name,
                )
                if (
                    signum == signal.SIGTERM
                    and vllm_config.watchdog_config.dump_on_termination
                ):
                    get_watch_dog().handle_failure(signal_name)
                # Record the request first so it survives the construction window.
                shutdown_requested = True
                if engine_core is not None:
                    engine_core.shutdown_state = EngineShutdownState.REQUESTED
                # signal_callback is armed only after engine_core exists. Don't
                # trigger it earlier: it is one-shot, and a wakeup cannot be
                # delivered while there is no input_queue to wake.
                # For more info: https://github.com/vllm-project/vllm/pull/52299#pullrequestreview-5370255271
                if signal_callback is not None:
                    signal_callback.trigger()

            signal.signal(signal.SIGTERM, signal_handler)
            signal.signal(signal.SIGINT, signal_handler)

            parallel_config.data_parallel_index = dp_rank
            if data_parallel and vllm_config.model_config.is_moe:
                # Set data parallel rank for this engine process.
                parallel_config.data_parallel_rank = dp_rank
                engine_core = DPEngineCoreProc(*args, **kwargs)
            else:
                # Non-MoE DP ranks are completely independent, so treat like DP=1.
                # Note that parallel_config.data_parallel_index will still reflect
                # the original DP rank.
                parallel_config.reconfigure_for_independent_dp_rank()
                engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)

            assert engine_core is not None

            # Apply a signal received during construction before entering the
            # loop. run_busy_loop calls _handle_shutdown first, so the loop exits
            # right away instead of blocking on an idle input_queue.
            if shutdown_requested:
                engine_core.shutdown_state = EngineShutdownState.REQUESTED

            # Arm the wakeup callback only now that input_queue exists, so a
            # later signal can still wake an idle busy loop.
            signal_callback = SignalCallback(wakeup_engine)

            start_watch_dog(f"engine_{dp_rank}", vllm_config.watchdog_config, logger)
            engine_core.run_busy_loop()

        except SystemExit as e:
            logger.info_once("[shutdown] EngineCore: exiting busy loop")
            clean_shutdown = (
                e.code in (None, 0)
                and engine_core is not None
                and engine_core.shutdown_state == EngineShutdownState.SHUTTING_DOWN
                and not engine_core.has_work()
                and engine_core.vllm_config.shutdown_timeout == 0
            )
            raise
        except Exception as e:
            if engine_core is None:
                logger.exception("EngineCore failed to start.")
            else:
                logger.exception("EngineCore encountered a fatal error.")
                engine_core._send_engine_dead()
            raise e
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            if signal_callback is not None:
                signal_callback.stop()
            if engine_core is not None:
                engine_core.shutdown()
            if clean_shutdown:
                from vllm.platforms import current_platform

                if current_platform.is_rocm():
                    # Cleanup above already unfreezes and collects the heap.
                    # Freeze the surviving graph to skip another slow cyclic-GC
                    # scan during finalization; process exit reclaims it.
                    gc.freeze()

    def _init_data_parallel(self, vllm_config: VllmConfig):
        pass

    def check_health_generate(self) -> EngineHealthState:
        """Health check served by the busy loop between steps.

        A busy engine adds no GPU work; an idle one runs the forward probe.
        """
        if self.is_sleeping():
            return EngineHealthState.SLEEPING
        if self.has_work():
            return EngineHealthState.BUSY
        self._probe_forward()
        return EngineHealthState.OK

    def _probe_forward(self) -> None:
        self.model_executor.probe_forward()

    def has_work(self) -> bool:
        """Returns true if the engine should be stepped."""
        return (
            self.engines_running
            or self.scheduler.has_requests()
            or bool(self.batch_queue)
        )

    def is_running(self) -> bool:
        """Returns true if shutdown has not been requested."""
        return self.shutdown_state == EngineShutdownState.RUNNING

    @fault_tolerant_wrapper
    def run_busy_loop(self):
        """Core busy loop of the EngineCore."""
        while self._handle_shutdown():
            # 1) Poll the input queue until there is work to do.
            self._process_input_queue()
            # Publish request counts before and after GPU step to ensure freshness.
            self._maybe_publish_request_counts()
            # 2) Step the engine core and return the outputs.
            self._process_engine_step()
            self._maybe_publish_request_counts()

        raise SystemExit

    def _maybe_publish_request_counts(self):
        if not self.publish_dp_lb_stats:
            return

        # Publish our request counts (if they've changed).
        counts = self.scheduler.get_request_counts()
        if counts != self.last_counts:
            self.last_counts = counts
            stats = SchedulerStats(
                *counts, kv_cache_usage=self.scheduler.get_kv_cache_usage()
            )
            self.output_queue.put_nowait((-1, EngineCoreOutputs(scheduler_stats=stats)))

    def _process_input_queue(self):
        """Exits when an engine step needs to be performed."""
        # Inputs deferred during the last step precede anything still queued.
        while self._deferred_inputs:
            self._handle_client_request(*self._deferred_inputs.popleft())

        waited = False
        while not self.has_work() and self.is_running():
            # Notify callbacks waiting for engine to become idle.
            self._notify_idle_state_callbacks()
            self._report_idle(True)
            if self.input_queue.empty():
                # Drain aborts queue; all aborts are also processed via input_queue.
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
                if logger.isEnabledFor(DEBUG):
                    logger.debug("EngineCore waiting for work.")
                    waited = True
            block = self.process_input_queue_block
            try:
                with get_watch_dog().disable():
                    req = self.input_queue.get(block=block)
                self._handle_client_request(*req)
            except queue.Empty:
                break
            if not block:
                break

        if waited:
            logger.debug("EngineCore loop active.")

        # Handle any more client requests.
        while not self.input_queue.empty():
            req = self.input_queue.get_nowait()
            self._handle_client_request(*req)

        if self._reported_idle and self.has_work():
            self._report_idle(False)

    def _report_idle(self, idle: bool) -> None:
        """Send stat loggers the scheduler stats when the engine stops or
        resumes stepping."""
        if idle == self._reported_idle:
            return
        self._reported_idle = idle
        if (
            self.vllm_config.observability_config.enable_logging_iteration_details
            and (stats := self.scheduler.make_stats()) is not None
        ):
            stats.engine_idle = idle
            self.output_queue.put_nowait((0, EngineCoreOutputs(scheduler_stats=stats)))

    def execute_dummy_batch(self) -> None:
        records = self.model_executor.execute_dummy_batch()
        # No request output carries the iteration records a dummy batch returns.
        if records and (stats := self.scheduler.make_stats()) is not None:
            stats.iteration_records = records
            self.output_queue.put_nowait((0, EngineCoreOutputs(scheduler_stats=stats)))

    def _process_engine_step(self) -> bool:
        """Called only when there are unfinished local requests."""
        get_watch_dog().feed()

        # Step the engine core.
        outputs, model_executed = self.step_fn()
        # Put EngineCoreOutputs into the output queue.
        for output in outputs.items() if outputs else ():
            self.output_queue.put_nowait(output)
        # Post-step hook.
        self.post_step(model_executed)

        # If no model execution happened but there is still scheduler work
        # (e.g. WAITING_FOR_REMOTE_KVS or delayed KV connector frees), yield
        # the GIL briefly to allow background transfer threads to make progress.
        if not model_executed and self.scheduler.has_requests():
            time.sleep(0.001)

        return model_executed

    def _notify_idle_state_callbacks(self) -> None:
        while self._idle_state_callbacks:
            callback = self._idle_state_callbacks.pop()
            callback(self)

    def _handle_shutdown(self) -> bool:
        # Check if shutdown was requested and handle it
        if self.shutdown_state == EngineShutdownState.RUNNING:
            return True

        if self.shutdown_state == EngineShutdownState.REQUESTED:
            shutdown_timeout = self.vllm_config.shutdown_timeout
            mode = "abort" if shutdown_timeout == 0 else "drain"

            logger.info(
                "[shutdown] EngineCore: start mode=%s timeout=%ds "
                "in-flight requests count=%d",
                mode,
                shutdown_timeout,
                self.scheduler.get_num_unfinished_requests(),
            )

            # A repeated signal must not extend the deadline.
            self._shutdown_deadline = min(
                self._shutdown_deadline, time.monotonic() + shutdown_timeout
            )
            self.shutdown_state = EngineShutdownState.SHUTTING_DOWN
            if (ec_connector := self.scheduler.get_ec_connector()) is not None:
                ec_connector.request_shutdown()

        if time.monotonic() >= self._shutdown_deadline:
            aborted_reqs = self.scheduler.finish_requests(
                None, RequestStatus.FINISHED_ABORTED
            )
            if aborted_reqs:
                logger.info(
                    "[shutdown] EngineCore: aborting in-flight requests count=%d",
                    len(aborted_reqs),
                )
                for request in aborted_reqs:
                    self._send_finish_outputs_to_client(
                        [request.request_id],
                        request.client_index,
                        FinishReason.ERROR,
                        ENGINE_SHUTTING_DOWN_ERROR,
                        terminal=self.scheduler.has_unrecomputable_state
                        and request.resumable,
                    )

        # Exit when no work remaining
        if not self.has_work():
            logger.info(
                "[shutdown] EngineCore: request processing complete; "
                "starting resource teardown"
            )
            return False

        return True

    def _handle_inputs_while_waiting(
        self, future: Future[Any], stop_on_add: bool = False
    ) -> bool:
        """Handle new requests and aborts while waiting for a step's output."""
        poll: Callable[[], bool] | None = getattr(future, "poll", None)
        wait_briefly: Callable[[Sized, float], None] | None = getattr(
            future, "wait_briefly", None
        )
        if poll is not None and wait_briefly is not None:
            pending_inputs = self.input_queue.queue
            spin_deadline = time.monotonic() + _INPUT_SPIN_DURATION_S
            while not self._deferred_inputs and not poll():
                if pending_inputs:
                    req = self.input_queue.get_nowait()
                    # Some kinds of request must wait until the step completes.
                    if req[0] in _INPUTS_HANDLED_DURING_STEP:
                        self._handle_client_request(*req)
                        if stop_on_add and req[0] == EngineCoreRequestType.ADD:
                            return True
                    else:
                        self._deferred_inputs.append(req)
                elif time.monotonic() < spin_deadline:
                    # Spin on something cheaper than poll(), to leave the GIL
                    # free more of the time for the input and output threads.
                    wait_briefly(pending_inputs, spin_deadline)
                elif stop_on_add:
                    # A new request could use the free batch slot, so keep
                    # checking, but without holding the GIL.
                    time.sleep(_INPUT_POLL_INTERVAL_S)
                else:
                    # Long-running step: stop busy-looping and block until the
                    # output arrives. Later inputs are handled after the step.
                    break
        return False

    def _handle_client_request(
        self, request_type: EngineCoreRequestType, request: Any
    ) -> None:
        """Dispatch request from client."""
        if request_type == EngineCoreRequestType.WAKEUP:
            return
        elif request_type == EngineCoreRequestType.ADD:
            req, request_wave = request
            if (
                self._drop_unknown_continuation(req)
                or self._reject_add(req)
                or self._guard_state_stream_add(req)
            ):
                return
            self.add_request(req, request_wave)
            if self.scheduler.has_unrecomputable_state:
                self._publish_ended_state_streams()
        elif request_type == EngineCoreRequestType.ABORT:
            self.abort_requests(request)
        elif request_type == EngineCoreRequestType.UTILITY:
            client_idx, call_id, method_name, args = request
            if self._reject_utility_in_shutdown(client_idx, call_id, method_name):
                return
            output = UtilityOutput(call_id)
            # Lazily look-up utility method so that failure will be handled/returned.
            get_result = lambda: (
                (method := getattr(self, method_name))
                and method(*self._convert_msgspec_args(method, args))
            )
            enqueue_output = lambda out: self.output_queue.put_nowait(
                (client_idx, EngineCoreOutputs(utility_output=out))
            )
            self._invoke_utility_method(method_name, get_result, output, enqueue_output)
        elif request_type == EngineCoreRequestType.REJECTED_STREAM_INPUT:
            self._reject_preprocessed_input(*request)
        elif request_type == EngineCoreRequestType.EXECUTOR_FAILED:
            raise RuntimeError("Executor failed.")
        elif request_type == EngineCoreRequestType.FT_PAUSE:
            if self.ft_sentinel.pause_requested:
                self.model_executor.collective_rpc(
                    "handle_ft_command",
                    args=(FaultToleranceRequest(instruction="pause", params={}),),
                    timeout=self.ft_sentinel.engine_recovery_timeout_sec,
                )
                raise FaultTolerancePause
        else:
            logger.error(
                "Unrecognized input request type encountered: %s", request_type
            )

    def _reject_add(self, request: Request) -> bool:
        """Reject new requests with a retryable error while the engine is
        shutting down or paused."""
        if self.shutdown_state != EngineShutdownState.RUNNING:
            error = ENGINE_SHUTTING_DOWN_ERROR
        elif self.reject_new_requests:
            error = RequestError(
                code="engine_paused",
                message="Generation is paused. Please retry after it resumes.",
                retryable=True,
            )
        else:
            return False
        # KV cleanup markers and inputs to open streaming sessions are not new work.
        if request.abort_immediately or self.scheduler.has_request(request.request_id):
            return False

        logger.debug(
            "EngineCore: rejecting new request request_id=%s code=%s",
            request.request_id,
            error.code,
        )
        self._send_finish_outputs_to_client(
            [request.request_id],
            request.client_index,
            FinishReason.ERROR,
            error,
            terminal=self.scheduler.has_unrecomputable_state and request.resumable,
        )
        if request.kv_transfer_params:
            # Let the KV connector free any remote blocks held for it.
            request.abort_immediately = True
            self.add_request(request)
        return True

    def _drop_unknown_continuation(self, request: Request | EngineCoreRequest) -> bool:
        """Drop an input of a persistent-state stream core no longer holds,
        or whose id names a held single request."""
        scheduler = self.scheduler
        return (
            request.continuation
            and scheduler.has_unrecomputable_state
            and not scheduler.holds_stream(request.request_id)
        )

    def _guard_state_stream_add(self, request: Request) -> bool:
        """Handle an ADD of a state model that would break a held request or
        that the scheduler cannot apply, and an opener that skipped
        `admit_stream`; return whether the ADD is handled."""
        scheduler = self.scheduler
        if not scheduler.has_unrecomputable_state:
            return False
        req_id = request.request_id
        if not request.continuation and scheduler.has_request(req_id):
            # The opener would merge into the held one.
            self._end_held_stream(req_id, RequestStatus.FINISHED_ERROR)
            return True
        if not request.resumable:
            return False
        problem = _unappliable_state_input(request)
        # An input-driven stream holds no structured outputs, and the scheduler
        # makes an input that carries any a stream-ending input.
        if (
            problem is None
            and request.continuation
            and not self._input_driven
            and scheduler.changes_structured_outputs(request)
        ):
            problem = "structured_outputs cannot change within a stream"
        if problem is not None:
            error = RequestError(code="validation_error", message=problem)
            if request.continuation:
                self._end_stream_at_input(req_id, RequestStatus.FINISHED_ERROR, error)
            else:
                self._send_finish_outputs_to_client(
                    [req_id], request.client_index, FinishReason.ERROR, error, True
                )
            return True
        if request.continuation:
            return False
        if (refusal := self._refused_stream_parameter(request)) is not None:
            # Before the pause and capacity.
            self._send_finish_outputs_to_client(
                [req_id],
                request.client_index,
                FinishReason.ERROR,
                refusal.to_request_error(),
                True,
            )
            return True
        if (reason := scheduler.open_stream(request)) is not None:
            error = RequestError(
                code=reason,
                message=f"The stream was not admitted: {reason}.",
                retryable=True,
            )
            self._send_finish_outputs_to_client(
                [req_id], request.client_index, FinishReason.ERROR, error, True
            )
        else:
            # The end of an input-driven opener that its own input ended.
            self._publish_ended_state_streams()
        return True

    def _end_held_stream(
        self,
        request_id: str,
        status: RequestStatus,
        error: RequestError | None = None,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> None:
        """End a held persistent-state stream whose input was rejected, and
        publish its terminal output once it is freed."""
        for stream in self.scheduler.finish_requests(request_id, status):
            self._send_terminal_output(stream, error, mm_cache_miss_hashes)

    def _end_stream_at_input(
        self,
        request_id: str,
        status: RequestStatus,
        error: RequestError | None = None,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> None:
        """End the held stream `request_id` with an input of it that core
        cannot apply or that preprocessing rejected: a turn stream at once, an
        input-driven stream behind the inputs it accepted before."""
        if not self._input_driven:
            self._end_held_stream(request_id, status, error, mm_cache_miss_hashes)
            return
        self.scheduler.queue_stream_end(request_id, status, error, mm_cache_miss_hashes)
        self._publish_ended_state_streams(mm_cache_miss_hashes)

    def _publish_ended_state_streams(
        self, mm_cache_miss_hashes: list[str] | None = None
    ) -> None:
        """Publish the terminal output of each state stream that the scheduler
        ended and freed while it handled this ADD, with the hashes that the
        ADD's cache miss names, if any."""
        # Published at this ADD's boundary.
        ended = self.scheduler.ended_state_streams
        for stream, error in ended:
            self._send_terminal_output(stream, error, mm_cache_miss_hashes)
        ended.clear()

    def _refuse_request(self, request: Request, error: RequestError) -> None:
        # Not terminal, as no output of a plain request.
        self._send_finish_outputs_to_client(
            [request.request_id], request.client_index, FinishReason.ERROR, error
        )

    def abort_requests(self, request_ids: list[str]) -> list[Request]:
        aborted = super().abort_requests(request_ids)
        if self.scheduler.has_unrecomputable_state:
            # Published after the free; an id no longer held finishes nothing
            # and publishes nothing.
            self._send_abort_outputs([r for r in aborted if r.resumable])
        return aborted

    def _reject_preprocessed_input(
        self,
        request: EngineCoreRequest,
        error: RequestError | None,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> None:
        """Give an input that preprocessing rejected the outcome its ADD would
        get from the ordered guards; a stream's state cannot replay the input,
        so even a retryable cache miss ends it."""
        req_id = request.request_id
        scheduler = self.scheduler
        if self._drop_unknown_continuation(request):
            return
        if request.continuation:
            self._end_stream_at_input(
                req_id, RequestStatus.FINISHED_ERROR, error, mm_cache_miss_hashes
            )
            return
        if scheduler.has_request(req_id):
            self._end_held_stream(
                req_id,
                RequestStatus.FINISHED_ERROR,
                mm_cache_miss_hashes=mm_cache_miss_hashes,
            )
            return
        # A single request keeps the ordinary rejection output.
        self._send_finish_outputs_to_client(
            [req_id],
            request.client_index,
            FinishReason.ERROR,
            error,
            request.resumable,
            mm_cache_miss_hashes,
        )

    def _send_terminal_output(
        self,
        stream: Request,
        error: RequestError | None = None,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> None:
        finish_reason = stream.get_finished_reason()
        assert finish_reason is not None
        self._send_finish_outputs_to_client(
            [stream.request_id],
            stream.client_index,
            finish_reason,
            error,
            # Every output of a plain request of an input-driven model carries
            # `terminal` false.
            terminal=stream.resumable or not self._input_driven,
            mm_cache_miss_hashes=mm_cache_miss_hashes,
        )

    def _reject_utility_in_shutdown(
        self, client_idx: int, call_id: int, method_name: str
    ) -> bool:
        if self.shutdown_state == EngineShutdownState.RUNNING:
            return False

        logger.warning(
            "[shutdown] EngineCore: rejecting utility call method=%s",
            method_name,
        )
        if method_name == "admit_stream":
            # A refusal the client may retry, as for an ADD in `_reject_add`.
            output = UtilityOutput(
                call_id, result=UtilityResult(ENGINE_SHUTTING_DOWN_ERROR.code)
            )
        else:
            output = UtilityOutput(call_id, failure_message="Server shutting down")
        self.output_queue.put_nowait(
            (client_idx, EngineCoreOutputs(utility_output=output))
        )
        return True

    @staticmethod
    def _invoke_utility_method(
        name: str, get_result: Callable, output: UtilityOutput, enqueue_output: Callable
    ):
        try:
            result = get_result()
            if isinstance(result, Future):
                # Defer utility output handling until future completion.
                callback = lambda future: EngineCoreProc._invoke_utility_method(
                    name, future.result, output, enqueue_output
                )
                result.add_done_callback(callback)
                return
            output.result = UtilityResult(result)
        except Exception as e:
            logger.exception("Invocation of %s method failed", name)
            output.failure_message = f"Call to {name} method failed: {str(e)}"
        enqueue_output(output)

    @staticmethod
    def _convert_msgspec_args(method, args):
        """If a provided arg type doesn't match corresponding target method
        arg type, try converting to msgspec object."""
        if not args:
            return args
        arg_types = signature(method).parameters.values()
        assert len(args) <= len(arg_types)
        return tuple(
            msgspec.convert(v, type=p.annotation)
            if isclass(p.annotation)
            and issubclass(p.annotation, msgspec.Struct)
            and not isinstance(v, p.annotation)
            else v
            for v, p in zip(args, arg_types)
        )

    def _send_engine_dead(self):
        """Send EngineDead status to the EngineCoreClient."""
        # Put ENGINE_CORE_DEAD in the queue.
        self.output_queue.put_nowait(EngineCoreProc.ENGINE_CORE_DEAD)

        # Wait until msg sent by the daemon before shutdown.
        self.output_thread.join(timeout=5.0)
        if self.output_thread.is_alive():
            logger.fatal(
                "vLLM shutdown signal from EngineCore failed "
                "to send. Please report this issue."
            )

    def _config_hash(self) -> str | None:
        """`hash_config()` of the initialized config, the hash part of a
        frontend's `system_fingerprint`. Like the frontend, never fail startup
        over the fingerprint."""
        try:
            return hash_config(self.vllm_config)
        except Exception:
            return None

    def _make_ready_response(self) -> EngineCoreReadyResponse:
        parallel_config = self.vllm_config.parallel_config
        scheduler_config = self.vllm_config.scheduler_config
        mm_config = self.vllm_config.model_config.multimodal_config
        supported_tasks = self.get_supported_tasks()
        return EngineCoreReadyResponse(
            max_model_len=self.vllm_config.model_config.max_model_len,
            num_gpu_blocks=self.vllm_config.cache_config.num_gpu_blocks or 0,
            block_size=self.vllm_config.cache_config.block_size,
            mamba_block_size=self.vllm_config.cache_config.mamba_block_size,
            effective_attention_block_size=(
                self.vllm_config.cache_config.effective_attention_block_size
            ),
            dp_stats_address=self.frontend_stats_publish_address,
            dtype=str(self.vllm_config.model_config.dtype).removeprefix("torch."),
            vllm_version=VLLM_VERSION,
            world_size=self.vllm_config.parallel_config.world_size,
            data_parallel_size=parallel_config.data_parallel_size,
            kv_cache_size_tokens=self.vllm_config.cache_config.kv_cache_size_tokens,
            kv_cache_max_concurrency=(
                self.vllm_config.cache_config.kv_cache_max_concurrency
            ),
            tensor_parallel_size=parallel_config.tensor_parallel_size,
            pipeline_parallel_size=parallel_config.pipeline_parallel_size,
            decode_context_parallel_size=parallel_config.decode_context_parallel_size,
            data_parallel_rank=self.engine_index,
            max_num_seqs=scheduler_config.max_num_seqs,
            max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
            instance_id=self.vllm_config.instance_id,
            supports_lora=self.vllm_config.lora_config is not None,
            supported_tasks=supported_tasks,
            pooling_task=self.vllm_config.model_config.get_pooling_task(
                supported_tasks
            ),
            max_loras=(
                self.vllm_config.lora_config.max_loras
                if self.vllm_config.lora_config is not None
                else 0
            ),
            kv_events_config=self.scheduler.get_kv_event_publisher_config(),
            weight_transfer_backend=(
                self.vllm_config.weight_transfer_config.backend
                if self.vllm_config.weight_transfer_config is not None
                else None
            ),
            enable_sleep_mode=self.vllm_config.model_config.enable_sleep_mode,
            supports_draft_weight_updates=(
                self.model_executor.supports_draft_weight_updates()
                if self.vllm_config.weight_transfer_config is not None
                else False
            ),
            coord_store_port=parallel_config._coord_store_port,
            coordinator_input_address=self.addresses.coordinator_input,
            coordinator_output_address=self.addresses.coordinator_output,
            vllm_config=(
                # fallback=str is needed to handle e.g. torch.dtype, as in the
                # Python `/server_info`.
                pydantic.TypeAdapter(VllmConfig).dump_python(
                    self.vllm_config, mode="json", fallback=str
                )
                if envs.VLLM_SERVER_DEV_MODE
                else None
            ),
            prefix_hash_config=self.prefix_hash_config,
            cache_config_info=self.vllm_config.cache_config.metrics_info(),
            config_hash=self._config_hash(),
            enable_expert_parallel=parallel_config.enable_expert_parallel,
            supports_prompt_logprobs=(
                not self.vllm_config.cache_config.kv_sharing_fast_prefill
            ),
            allow_missing_mm_embeddings=(
                mm_config is not None and mm_config.allow_missing_mm_embeddings
            ),
            is_kv_consumer=(
                self.vllm_config.kv_transfer_config is not None
                and self.vllm_config.kv_transfer_config.is_kv_consumer
            ),
            writes_aux_objects=(
                self.vllm_config.aux_output_config.enabled
                and self.vllm_config.aux_output_config.object_key_prefix is not None
            ),
            max_mm_embeds_per_request=getattr(
                self.scheduler, "max_mm_embeds_per_request", None
            ),
            device_type=self.vllm_config.device_config.device_type,
            kv_connectors=(
                self.vllm_config.kv_transfer_config.connector_names()
                if self.vllm_config.kv_transfer_config is not None
                else []
            ),
            kv_cache_metrics=self.vllm_config.observability_config.kv_cache_metrics,
            kv_cache_groups=self._kv_cache_group_metadata(),
        )

    def process_input_sockets(
        self,
        input_addresses: list[str],
        coord_input_address: str | None,
        identity: bytes,
        ready_event: threading.Event,
    ):
        """Input socket IO thread."""
        # Msgpack serialization decoding with optional tensor IPC receiver.
        # An in-process worker reads prompt embeddings from pinned memory.
        config = self.vllm_config
        add_request_decoder = MsgpackDecoder(
            EngineCoreRequest,
            share_mem=not config.model_config.enable_prompt_embeds
            or config.parallel_config.distributed_executor_backend != "uni",
            oob_tensor_provider=self.tensor_ipc_receiver,
        )
        generic_decoder = MsgpackDecoder(oob_tensor_provider=self.tensor_ipc_receiver)

        with ExitStack() as stack, zmq.Context() as ctx:
            input_sockets = [
                stack.enter_context(
                    make_zmq_socket(
                        ctx, input_address, zmq.DEALER, identity=identity, bind=False
                    )
                )
                for input_address in input_addresses
            ]
            if coord_input_address is None:
                coord_socket = None
            else:
                coord_socket = stack.enter_context(
                    make_zmq_socket(
                        ctx,
                        coord_input_address,
                        zmq.XSUB,
                        identity=identity,
                        bind=False,
                    )
                )
                # Send subscription message to coordinator.
                coord_socket.send(b"\x01")

            # Register sockets with poller.
            poller = zmq.Poller()
            if coord_socket is not None:
                # Wait for coordinator READY before registering on front-end sockets.
                assert coord_socket.recv() == b"READY"
                poller.register(coord_socket, zmq.POLLIN)

            ready_response = self._make_ready_response()
            ready_payload = msgspec.msgpack.encode(ready_response)
            for input_socket in input_sockets:
                # Send initial message to each input socket - this is required
                # before the front-end ROUTER socket can send input messages
                # back to us.
                input_socket.send(ready_payload)
                poller.register(input_socket, zmq.POLLIN)

            ready_event.set()
            del ready_event
            while True:
                for input_socket, _ in poller.poll():
                    # (RequestType, RequestData)
                    type_frame, *data_frames = input_socket.recv_multipart(copy=False)
                    # NOTE(yongji): ignore READY message sent by DP coordinator
                    # that is used to notify newly started engines
                    if type_frame.buffer == b"READY":
                        assert input_socket == coord_socket
                        continue
                    request_type = EngineCoreRequestType(bytes(type_frame.buffer))

                    # Deserialize the request data.
                    request: Any
                    if request_type == EngineCoreRequestType.ADD:
                        req: EngineCoreRequest = add_request_decoder.decode(data_frames)
                        try:
                            request = self.preprocess_add_request(req)
                        except MultiModalCacheMissError as e:
                            # P0/P1 shadow drift -- return a retryable signal (P0
                            # drops the stale entry, client resends with data).
                            self._handle_mm_cache_miss(req, e)
                            continue
                        except VLLMValidationError as e:
                            # Report request validation errors without terminating
                            # the engine.
                            self._handle_request_validation_error(req, e)
                            continue
                        except Exception:
                            self._handle_request_preproc_error(req)
                            continue
                    elif request_type == EngineCoreRequestType.UTILITY:
                        request = generic_decoder.decode(data_frames)
                        client_idx, call_id, method, args = request
                        if method == FT_UTILITY_METHOD:
                            self.ft_sentinel.handle_command(
                                client_idx, call_id, args[0]
                            )
                            continue
                    else:
                        request = generic_decoder.decode(data_frames)

                        if request_type == EngineCoreRequestType.ABORT:
                            # Aborts are added to *both* queues, allows us to eagerly
                            # process aborts while also ensuring ordering in the input
                            # queue to avoid leaking requests. This is ok because
                            # aborting in the scheduler is idempotent.
                            self.aborts_queue.put_nowait(request)

                    # Push to input queue for core busy loop.
                    self.input_queue.put_nowait((request_type, request))

    def process_output_sockets(
        self, output_paths: list[str], coord_output_path: str | None, engine_index: int
    ):
        """Output socket IO thread."""
        # Msgpack serialization encoding.
        encoder = MsgpackEncoder()
        # Send buffers to reuse.
        reuse_buffers: list[bytearray] = []
        # Payload buffers that can't be reused yet because zmq may still be
        # sending them.
        # Buffers of the zero-copy tensor/ndarray frames don't need tracking
        # here: zmq itself holds a reference to each until it's done with it.
        pending = deque[tuple[zmq.MessageTracker, bytearray]]()

        # We must set linger to ensure the ENGINE_CORE_DEAD
        # message is sent prior to closing the socket.
        with ExitStack() as stack, zmq.Context() as ctx:
            sockets = [
                stack.enter_context(
                    make_zmq_socket(ctx, output_path, zmq.PUSH, linger=4000)
                )
                for output_path in output_paths
            ]
            coord_socket = (
                stack.enter_context(
                    make_zmq_socket(
                        ctx, coord_output_path, zmq.PUSH, bind=False, linger=4000
                    )
                )
                if coord_output_path is not None
                else None
            )
            max_reuse_bufs = len(sockets) + 1

            while True:
                output = self.output_queue.get()
                if output == EngineCoreProc.ENGINE_CORE_DEAD:
                    for socket in sockets:
                        socket.send(output)
                    break
                assert not isinstance(output, bytes)
                client_index, outputs = output
                outputs.engine_index = engine_index

                if client_index == -1:
                    # Don't reuse buffer for coordinator message
                    # which will be very small.
                    assert coord_socket is not None
                    coord_socket.send_multipart(encoder.encode(outputs))
                    continue

                # Reclaim buffers that zmq is finished with.
                while pending and pending[-1][0].done:
                    reclaimed = pending.pop()[1]
                    if len(reuse_buffers) < max_reuse_bufs:
                        reuse_buffers.append(reclaimed)

                buffer = reuse_buffers.pop() if reuse_buffers else bytearray()
                buffers = encoder.encode_into(outputs, buffer)
                tracker = self._send_msg_tracking_payload(
                    sockets[client_index], buffers
                )
                if not tracker.done:
                    pending.appendleft((tracker, buffer))
                elif len(reuse_buffers) < max_reuse_bufs:
                    # Limit the number of buffers to reuse.
                    reuse_buffers.append(buffer)

    def _handle_mm_cache_miss(
        self, request: EngineCoreRequest, err: MultiModalCacheMissError
    ) -> None:
        """Return a retryable response for a P0/P1 cache-drift miss; a state
        stream's input takes the ordered rejection instead.

        Surfaces every drifted hash via `EngineCoreOutput.mm_cache_miss_hashes` so
        the frontend drops them from its sender cache and the client resends with
        data (see `MultiModalCacheMissError`). Logged at warning, not exception,
        because it is expected and self-healing.
        """
        logger.warning(
            "Multi-modal cache miss for request %s (mm_hashes=%s): P0/P1 cache "
            "drift; returning a retryable response so the items are resent with data.",
            request.request_id,
            err.mm_hashes,
        )
        # A single request keeps the ordinary output, which carries no error.
        error = (
            RequestError(
                code="multimodal_cache_miss",
                message="Multi-modal processor cache miss.",
                retryable=True,
            )
            if request.continuation or request.resumable
            else None
        )
        if self._route_stream_input_rejection(request, error, list(err.mm_hashes)):
            return
        self.output_queue.put_nowait(
            (
                request.client_index,
                EngineCoreOutputs(
                    engine_index=self.engine_index,
                    finished_requests={request.request_id},
                    outputs=[
                        EngineCoreOutput(
                            request_id=request.request_id,
                            new_token_ids=[],
                            finish_reason=FinishReason.ERROR,
                            mm_cache_miss_hashes=err.mm_hashes,
                        )
                    ],
                ),
            )
        )

    @staticmethod
    def _send_msg_tracking_payload(
        socket: zmq.Socket, buffers: Sequence[bytestr]
    ) -> zmq.MessageTracker:
        """Send `buffers` as a zero-copy multipart message, returning a tracker
        for the *first* frame.

        Used instead of `Socket.send_multipart()` because we reuse the buffer
        passed to `MsgpackEncoder.encode_into()`: `send_multipart()` returns a
        tracker for the last frame only.
        """
        more_flag = zmq.SNDMORE if len(buffers) > 1 else 0
        tracker = socket.send(buffers[0], more_flag, copy=False, track=True)
        if more_flag:
            socket.send_multipart(buffers[1:], copy=False)
        return tracker

    def _handle_request_preproc_error(self, request: EngineCoreRequest) -> None:
        """Log and return a request-scoped error response for exceptions raised
        from the add request preprocessing in the input socket processing thread.
        """
        logger.exception(
            "Unexpected error pre-processing request %s", request.request_id
        )
        if not self._route_stream_input_rejection(request, None):
            self._send_error_outputs_to_client(
                [request.request_id], request.client_index
            )

    def _handle_request_validation_error(
        self, request: EngineCoreRequest, error: VLLMValidationError
    ) -> None:
        logger.info("Request %s failed validation: %s", request.request_id, error)
        request_error = RequestError(code="validation_error", message=str(error))
        if not self._route_stream_input_rejection(request, request_error):
            self._send_finish_outputs_to_client(
                [request.request_id],
                request.client_index,
                FinishReason.ERROR,
                request_error,
            )

    def _route_stream_input_rejection(
        self,
        request: EngineCoreRequest,
        error: RequestError | None,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> bool:
        """Hand a rejected input of a persistent-state stream to the core
        loop, which ends the stream it holds after freeing it."""
        route = request.continuation or self.scheduler.has_unrecomputable_state
        if route:
            self.input_queue.put_nowait(
                (
                    EngineCoreRequestType.REJECTED_STREAM_INPUT,
                    (request, error, mm_cache_miss_hashes),
                )
            )
        return route

    def pause_scheduler(
        self,
        mode: PauseMode = "abort",
        clear_cache: bool = True,
        reset_connector: bool = True,
        reset_mm_cache: bool = True,
    ) -> Future | None:
        """Pause generation; behavior depends on mode.

        All pause modes queue new adds -- "abort" and "keep" skip step();
        "wait" allows step() so in-flight requests can drain.

        - `abort`: Set PAUSED_NEW, abort all requests, wait for abort
          outputs to be sent (when running with output_queue), optionally
          clear caches, then complete the returned Future.
        - `wait`: Set PAUSED_NEW (queue adds, keep stepping); when drained,
          optionally clear caches, then complete the returned Future.
        - `keep`: Set PAUSED_ALL; return a Future that completes when the
          output queue is empty.
        """
        if mode not in get_args(PauseMode):
            raise ValueError(f"Invalid pause mode: {mode}")
        if clear_cache and mode != "abort":
            # A "wait" mode drains single requests, not streams.
            self._refuse_while_state_held("clear the cache", mode == "wait")

        def engine_idle_callback(engine: "EngineCoreProc", future: Future[Any]) -> None:
            try:
                engine._finish_pause(clear_cache, reset_connector, reset_mm_cache)
            except Exception as e:
                future.set_exception(e)
            else:
                future.set_result(None)

        if mode == "abort":
            aborted_reqs = self.scheduler.finish_requests(
                None, RequestStatus.FINISHED_ABORTED
            )
            self._send_abort_outputs(aborted_reqs)

        pause_state = PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
        self.scheduler.set_pause_state(pause_state)

        if self._pause_complete():
            self._finish_pause(clear_cache, reset_connector, reset_mm_cache)
            return None

        future = Future[Any]()
        self._idle_state_callbacks.append(partial(engine_idle_callback, future=future))
        return future

    def pause_generation(
        self, mode: PauseMode = "abort", clear_cache: bool = True
    ) -> Future | None:
        """`pause_scheduler` for a user pause: "abort" and "wait" also reject
        new requests with a retryable error until resume, rather than queue
        them. Other pauses (e.g. sleep) leave this policy unchanged.

        "keep" also keeps the multimodal processor cache, which the requests it
        keeps may still read and which does not depend on the weights.
        `clear_cache` still clears the prefix and encoder caches."""
        future = self.pause_scheduler(mode, clear_cache, reset_mm_cache=mode != "keep")
        self.reject_new_requests = mode != "keep"
        return future

    def resume_scheduler(self) -> None:
        # After the checkpoint guard, so a refused resume keeps rejecting.
        super().resume_scheduler()
        self.reject_new_requests = False

    def checkpoint_prepare(
        self, mode: PauseMode = "wait", release_weights: bool = False
    ) -> str | None:
        """Drain with `mode`, then release the KV cache (and model weights
        when `release_weights` is True) and what a process checkpoint must not
        contain, such as communicator state. The state becomes PREPARED once
        the drain completes. Repeating with the same `release_weights` is a
        no-op.

        Returns:
            Why the engine cannot prepare, with nothing changed, or None.

        """
        state = self._checkpoint_state
        if state in (CheckpointState.PREPARING, CheckpointState.PREPARED):
            if release_weights != self._checkpoint_release_weights:
                return (
                    f"Cannot prepare with release_weights={release_weights} "
                    f"while checkpoint is {state} with "
                    f"release_weights={self._checkpoint_release_weights}"
                )
            return None
        if state != CheckpointState.RUNNING:
            return f"Cannot prepare while the checkpoint state is {state}"
        if not self.vllm_config.model_config.enable_sleep_mode:
            return "Preparing for a checkpoint requires --enable-sleep-mode"
        if self.model_executor.is_sleeping:
            return "Preparing for a checkpoint requires an awake engine"
        kv_connector = self.scheduler.get_kv_connector()
        if kv_connector is not None and not kv_connector.supports_checkpoint(
            self.vllm_config
        ):
            return (
                f"{type(kv_connector).__name__} does not support process "
                "checkpoints with this configuration"
            )
        if release_weights and any(self.collective_rpc("has_incomplete_weight_update")):
            return "Preparing for a checkpoint requires completed weight updates"
        if mode != "abort" and (held := self._held_state(streams_only=True)):
            # Its drain ignores parked streams.
            return f"Preparing for a checkpoint requires no held streams: {held}"
        self._checkpoint_state = CheckpointState.PREPARING
        self._checkpoint_release_weights = release_weights
        try:
            self.pause_generation(mode=mode, clear_cache=False)
        except Exception:
            # Raised for an invalid mode, before anything is paused.
            self._checkpoint_state = CheckpointState.RUNNING
            self._checkpoint_release_weights = False
            raise
        return None

    def checkpoint_restore(self) -> None:
        """Bring back what preparing released, wake memory and resume
        scheduling. Repeating is a no-op."""
        state = self._checkpoint_state
        if state.is_restored:
            return
        if state != CheckpointState.PREPARED:
            raise RuntimeError(f"Cannot restore while the checkpoint state is {state}")
        logger.info("Restoring from a process checkpoint")
        self._checkpoint_state = CheckpointState.RESTORING
        try:
            checkpoint_resources.restore(
                self,
                self._checkpoint_release_weights,
                self._startup_kv_engine_id,
            )
            self._checkpoint_release_weights = False
        except Exception as e:
            self._fail_checkpoint(e)
            raise

    def _pause_complete(self) -> bool:
        """Returns True if the pause has fully completed and the caller can
        return `None` synchronously; False if the pause is still pending
        and the caller should register an idle-state callback to finish it.
        """
        return not self.has_work()

    def _send_finish_outputs_to_client(
        self,
        req_ids: list[str],
        client_index: int,
        finish_reason: FinishReason,
        error: RequestError | None = None,
        terminal: bool = False,
        mm_cache_miss_hashes: list[str] | None = None,
    ) -> None:
        outputs = [
            EngineCoreOutput(
                req_id,
                [],
                finish_reason=finish_reason,
                error=error,
                terminal=terminal,
                mm_cache_miss_hashes=mm_cache_miss_hashes,
            )
            for req_id in req_ids
        ]
        eco = EngineCoreOutputs(finished_requests=req_ids, outputs=outputs)
        self.output_queue.put_nowait((client_index, eco))

    def _send_error_outputs_to_client(
        self, req_ids: list[str], client_index: int
    ) -> None:
        self._send_finish_outputs_to_client(req_ids, client_index, FinishReason.ERROR)

    def _send_abort_outputs(self, aborted_reqs: list[Request]) -> None:
        if self.vllm_config.aux_output_config.enabled:
            aborted_reqs = send_listed_abort_outputs(aborted_reqs, self.output_queue)
        # TODO(nick) this will be moved inside the scheduler
        if aborted_reqs:
            # Map client_index to list of request_ids that belong to that client.
            by_client = defaultdict[tuple[int, bool], set[str]](set)
            for request in aborted_reqs:
                # An aborted state stream ends.
                terminal = self.scheduler.has_unrecomputable_state and request.resumable
                by_client[request.client_index, terminal].add(request.request_id)
            for (client_index, terminal), req_ids in by_client.items():
                self._send_finish_outputs_to_client(
                    list(req_ids), client_index, FinishReason.ABORT, terminal=terminal
                )


class DPEngineCoreProc(EngineCoreProc):
    """ZMQ-wrapper for running EngineCore in background process
    in a data parallel context."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        handshake_address: str,
        executor_class: type[Executor],
        collect_stats: bool,
        client_handshake_address: str | None = None,
        tensor_queue: Queue | None = None,
    ):
        assert vllm_config.model_config.is_moe, (
            "DPEngineCoreProc should only be used for MoE models"
        )

        self.dp_sync_interval = vllm_config.parallel_config.dp_sync_interval

        # Counts forward-passes of the model so that we can synchronize
        # finished with DP peers every N steps.
        self.step_counter = 0
        self.current_wave = 0

        # Two-phase pause protocol state. When pending_pause is True, the
        # engine keeps stepping (dummy batches) while waiting for all DP
        # ranks to also set pending_pause. Once all ranks agree via
        # all-reduce, ignore_start_dp_wave is set so that stale
        # START_DP_WAVE messages cannot re-wake the engines.
        self.pending_pause = False
        self.ignore_start_dp_wave = False

        from vllm.distributed.elastic_ep.elastic_state import ElasticEPScalingState

        self.eep_scaling_state: ElasticEPScalingState | None = None

        # Initialize the engine.
        dp_rank = vllm_config.parallel_config.data_parallel_rank
        super().__init__(
            vllm_config,
            local_client,
            handshake_address,
            executor_class,
            collect_stats,
            client_handshake_address,
            engine_index=dp_rank,
            tensor_queue=tensor_queue,
        )

    def _init_data_parallel(self, vllm_config: VllmConfig):
        # Configure GPUs and stateless process group for data parallel.
        parallel_config = vllm_config.parallel_config
        dp_rank = parallel_config.data_parallel_rank
        dp_size = parallel_config.data_parallel_size
        local_dp_rank = parallel_config.data_parallel_rank_local

        assert dp_size > 1
        assert local_dp_rank is not None
        assert 0 <= local_dp_rank <= dp_rank < dp_size

        self.dp_rank = dp_rank
        self.dp_size = dp_size
        dp_group, dp_store = parallel_config.stateless_init_dp_group(return_store=True)
        self.dp_group, self.dp_store = dp_group, dp_store

    def shutdown(self):
        super().shutdown()
        if dp_group := getattr(self, "dp_group", None):
            stateless_destroy_torch_distributed_process_group(dp_group)

    def _pause_complete(self) -> bool:
        """Two-phase DP-aware pause.

        Phase 1: Set local pause state and `pending_pause` flag. If the
        engines are idle, kick-start them by setting `engines_running` to
        True so ranks enter the stepping loop and reach the all-reduce
        consensus checkpoint in `_has_global_unfinished_reqs`.

        Phase 2 (in `_has_global_unfinished_reqs`): Once the all-reduce
        confirms that **all** ranks have `pending_pause` set, collectively
        stop stepping and set `ignore_start_dp_wave` so that stale
        `START_DP_WAVE` messages cannot re-wake any engine.
        """
        self.pending_pause = True
        self.engines_running = True

        return False

    def add_request(self, request: Request, request_wave: int = 0):
        super().add_request(request, request_wave)
        if self.has_coordinator:
            if request_wave > self.current_wave:
                self.current_wave = request_wave
            if (
                not self.engines_running
                and not request.abort_immediately  # needs no model execution
                and self.scheduler.pause_state == PauseState.UNPAUSED
            ):
                # Engines alone start waves: have the coordinator wake the others.
                self.engines_running = True
                self.output_queue.put_nowait(
                    (-1, EngineCoreOutputs(start_wave=self.current_wave))
                )

    def resume_scheduler(self):
        if self.pending_pause or (self.engines_running and self.ignore_start_dp_wave):
            raise RuntimeError(
                "resume_scheduler called while pause is still in "
                "flight. Wait for the pause future to resolve before "
                "resuming."
            )
        if self.model_executor.is_sleeping:
            # Keep the wave state for the resume that wake_up makes.
            logger.debug("Resume deferred until wake_up: the engine is asleep.")
            return
        # Set at pause consensus, so all ranks take the same branch.
        if not self.ignore_start_dp_wave:
            logger.debug("Resume called while engines are not paused, ignoring.")
            return

        super().resume_scheduler()
        self.ignore_start_dp_wave = False

        # Barrier: wait for all DP ranks to have resumed (and cleared
        # ignore_start_dp_wave) before any rank starts stepping. Uses
        # the existing all-reduce which is safe because engines are
        # stopped.
        has_global_unfinished = ParallelConfig.has_unfinished_dp(
            self.dp_group, self.scheduler.has_unfinished_requests()
        )

        # Once a scale_down has disabled the DP coordinator, resume into
        # always-running — no coordinator wake-up is available.
        if has_global_unfinished or (
            self.enable_fault_tolerance and self.ft_sentinel.coordinator_disabled
        ):
            self.engines_running = True

    def _probe_forward(self) -> None:
        """Liveness only: the reply proves the busy loop is not wedged.

        A dummy batch here would run outside the DP wave and could deadlock
        against a peer's wave collectives.
        """

    def barrier(self):
        """Blocking barrier on the DP process group (test-only utility)."""
        import torch.distributed as dist

        dist.barrier(group=self.dp_group)

    def _handle_client_request(
        self, request_type: EngineCoreRequestType, request: Any
    ) -> None:
        if request_type == EngineCoreRequestType.START_DP_WAVE:
            if self.ignore_start_dp_wave:
                return
            new_wave, exclude_eng_index = request
            if exclude_eng_index != self.engine_index and (
                new_wave >= self.current_wave
            ):
                self.current_wave = new_wave
                if not self.engines_running:
                    logger.debug(
                        "EngineCore starting idle loop for wave %d.",
                        new_wave,
                    )
                    self.engines_running = True
        else:
            super()._handle_client_request(request_type, request)

    def _maybe_publish_request_counts(self):
        if not self.publish_dp_lb_stats:
            return

        # Publish our request counts (if they've changed), stamped with the
        # lockstep-synchronized step counter and wave number.
        counts = self.scheduler.get_request_counts()
        if counts != self.last_counts:
            self.last_counts = counts
            stats = SchedulerStats(
                *counts,
                kv_cache_usage=self.scheduler.get_kv_cache_usage(),
                step_counter=self.step_counter,
                current_wave=self.current_wave,
            )
            self.output_queue.put_nowait((-1, EngineCoreOutputs(scheduler_stats=stats)))

    def _should_throttle_prefills(self) -> bool:
        # Throttle new prefills to cadence-aligned steps for DP balancing.
        # step_counter is identical across DP ranks. On a fresh wave the
        # counter is 0, so prefills are admitted immediately after idle.
        return (
            self.prefill_schedule_interval > 1
            and self.step_counter % self.prefill_schedule_interval != 0
        )

    @fault_tolerant_wrapper
    def run_busy_loop(self):
        """Core busy loop of the EngineCore for data parallel case."""
        # Loop until process is sent a SIGINT or SIGTERM
        while self._handle_shutdown():
            # 1) Poll the input queue until there is work to do.
            was_running = self.engines_running
            self._process_input_queue()
            # Publish request counts before and after GPU step to ensure freshness.
            self._maybe_publish_request_counts()

            if self.eep_scaling_state is not None:
                state = self.eep_scaling_state
                if state.commit_requested or not state.is_ready_for_switch():
                    state.progress()
                if state.is_complete():
                    if state.worker_type == "removing":
                        raise SystemExit
                    if (
                        state.worker_type == "new"
                        and self.vllm_config.parallel_config.data_parallel_external_lb
                    ):
                        # An independently launched rank has no external utility
                        # caller to join the post-commit resume barrier.
                        self.resume_scheduler()
                    self.process_input_queue_block = True
                    self.eep_scaling_state = None
                elif not state.commit_requested and state.is_ready_for_switch():
                    self.process_input_queue_block = True

            executed = self._process_engine_step()
            # Submit deferred sampling before a dummy forward can overwrite
            # the worker's pending execution state.
            while self.deferred_step is not None:
                executed |= self._process_engine_step()
            self._maybe_publish_request_counts()

            local_unfinished_reqs = self.scheduler.has_unfinished_requests()
            if not executed:
                if not local_unfinished_reqs and not self.engines_running:
                    # All engines are idle.
                    continue

                # Execute a dummy pass when no ready requests ran, unless the
                # engine is sleeping.
                elif not self.model_executor.is_sleeping:
                    self.execute_dummy_batch()
                    iteration_details = self._untimed_iteration_details(None)
                    if iteration_details is not None and not self.has_coordinator:
                        stats = self._make_iteration_details_stats(iteration_details)
                        self.output_queue.put_nowait(
                            (0, EngineCoreOutputs(scheduler_stats=stats))
                        )

            # 3) All-reduce operation to determine global unfinished reqs.
            self.engines_running = self._has_global_unfinished_reqs(
                local_unfinished_reqs
            )

            if not self.engines_running:
                if self.dp_rank == 0 or not self.has_coordinator:
                    # Notify client that we are pausing the loop.
                    logger.debug(
                        "Wave %d finished, pausing engine loop.", self.current_wave
                    )
                    # In the coordinator case, dp rank 0 sends updates to the
                    # coordinator. Otherwise (offline spmd case), each rank
                    # sends the update to its colocated front-end process.
                    client_index = -1 if self.has_coordinator else 0
                    self.output_queue.put_nowait(
                        (
                            client_index,
                            EngineCoreOutputs(wave_complete=self.current_wave),
                        )
                    )
                # Increment wave count and reset step counter.
                self.current_wave += 1
                self.step_counter = 0
            elif (
                not was_running
                and self.has_coordinator
                and self.dp_rank == 0
                and not self.pending_pause
            ):
                # Mirror of the wave_complete notification above: the
                # coordinator must observe this edge too rather than assume
                # that a START_DP_WAVE it sent was acted upon, since a paused
                # engine discards it.
                self.output_queue.put_nowait(
                    (-1, EngineCoreOutputs(start_wave=self.current_wave))
                )

        raise SystemExit

    def _has_global_unfinished_reqs(self, local_unfinished: bool) -> bool:
        # Sync step 1 too: an idle pause needs one dummy batch, not a full interval.
        self.step_counter += 1
        scheduler_state = self.scheduler.collect_dp_state()
        if scheduler_state is None and (
            self.step_counter != 1 and self.step_counter % self.dp_sync_interval != 0
        ):
            return True

        has_unfinished, pause_consensus, scheduler_states = (
            self.vllm_config.parallel_config.sync_dp_state(
                self.dp_group,
                has_unfinished=local_unfinished,
                pending_pause=self.pending_pause,
                scheduler_state=scheduler_state,
            )
        )
        if scheduler_states is not None:
            self.scheduler.update_dp_state(
                scheduler_states, all_idle=not has_unfinished
            )

        if pause_consensus:
            self.ignore_start_dp_wave = True
            self.pending_pause = False
            logger.debug("DP pause consensus reached, ignoring START_DP_WAVE.")
        elif (
            self.enable_fault_tolerance
            and self.ft_sentinel.coordinator_disabled
            and not self.ignore_start_dp_wave
        ):
            # Coordinator disabled: never idle-pause; engines keep stepping
            # unless generation is paused.
            return True

        return has_unfinished

    def reinitialize_distributed(
        self, reconfig_request: ReconfigureDistributedRequest
    ) -> str:
        from copy import deepcopy

        from vllm.distributed.elastic_ep.elastic_state import ElasticEPScalingState

        new_parallel_config = deepcopy(self.vllm_config.parallel_config)
        old_dp_size = new_parallel_config.data_parallel_size
        new_parallel_config.data_parallel_size = reconfig_request.new_data_parallel_size
        if (
            reconfig_request.new_data_parallel_rank
            != ReconfigureRankType.KEEP_CURRENT_RANK
        ):
            new_parallel_config.data_parallel_rank = (
                reconfig_request.new_data_parallel_rank
            )
        new_parallel_config.data_parallel_master_ip = (
            reconfig_request.new_data_parallel_master_ip
        )
        new_parallel_config.data_parallel_master_port = (
            reconfig_request.new_data_parallel_master_port
        )
        new_parallel_config._data_parallel_master_port_list = (
            reconfig_request.new_data_parallel_master_port_list
        )
        new_parallel_config._coord_store_port = reconfig_request.coord_store_port

        is_scale_down = reconfig_request.new_data_parallel_size < old_dp_size
        is_shutdown = (
            reconfig_request.new_data_parallel_rank
            == ReconfigureRankType.SHUTDOWN_CURRENT_RANK
        )

        if self.eep_scaling_state is not None:
            raise RuntimeError("Elastic EP reconfiguration is already active")

        state = ElasticEPScalingState(
            model_executor=self.model_executor,
            engine_core=self,
            vllm_config=self.vllm_config,
            new_parallel_config=new_parallel_config,
            worker_type="removing" if is_shutdown else "existing",
            scale_type="scale_down" if is_scale_down else "scale_up",
            reconfig_request=reconfig_request,
        )
        self.eep_scaling_state = state

        self.process_input_queue_block = False
        logger.info(
            "[Elastic EP] Received reconfiguration request and starting scaling up/down"
        )
        return state.ready_key

    def commit_prepared_elastic_ep(self) -> None:
        state = self.eep_scaling_state
        if state is None or state.commit_requested or not state.is_ready_for_switch():
            raise RuntimeError("No prepared Elastic EP reconfiguration is ready")
        state.commit_requested = True
        self.process_input_queue_block = False
        logger.info("[Elastic EP] Committing prepared reconfiguration")

    def _eep_send_engine_core_notification(
        self, notification_type: EEPNotificationType
    ):
        """Send notifications to EngineCoreClient, which can then forward
        the notifications to other engine core processes. It is used for:
        1) In scale down: removing core engines to notify EngineCoreClient
           so EngineCoreClient can release their ray placement groups;
        2) Both scale up/down: to notify EngineCoreClient that existing
           core engines have already switched to the new parallel setup.
        """
        dp_rank = self.vllm_config.parallel_config.data_parallel_rank
        notification_data = (notification_type.value, dp_rank)
        outputs = EngineCoreOutputs(
            utility_output=UtilityOutput(
                call_id=EEP_NOTIFICATION_CALL_ID,
                result=UtilityResult(notification_data),
            )
        )
        outputs.engine_index = self.engine_index

        if hasattr(self, "output_thread") and self.output_thread.is_alive():
            self.output_queue.put_nowait((0, outputs))
        else:
            encoder = MsgpackEncoder()
            ctx = zmq.Context.instance()
            with make_zmq_socket(
                ctx, self.addresses.outputs[0], zmq.PUSH, linger=4000
            ) as socket:
                socket.send_multipart(encoder.encode(outputs))

    def _eep_scale_up_before_kv_init(self):
        from vllm.distributed.elastic_ep.elastic_state import ElasticEPScalingState

        self.ignore_start_dp_wave = True
        state = ElasticEPScalingState(
            model_executor=self.model_executor,
            engine_core=self,
            vllm_config=self.vllm_config,
            new_parallel_config=self.vllm_config.parallel_config,
            worker_type="new",
            scale_type="scale_up",
            reconfig_request=None,
        )
        if self.eep_scaling_state is not None:
            raise RuntimeError("Elastic EP reconfiguration is already active")
        self.eep_scaling_state = state
        state.run_pre_kv_init_states()
        self.process_input_queue_block = False


class EngineCoreActorMixin:
    """Ray actor for running EngineCore in a data parallel context."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        addresses: EngineZmqAddresses,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        if logging_config := getattr(vllm_config, "logging_config", None):
            configure_logging(logging_config)

        # Initialize tracer for distributed tracing if configured.
        maybe_init_worker_tracer(
            instrumenting_module_name="vllm.engine_core",
            process_kind="engine_core",
            process_name=f"DPEngineCoreActor_DP{dp_rank}",
        )

        self.addresses = addresses
        vllm_config.parallel_config.data_parallel_index = dp_rank
        vllm_config.parallel_config.data_parallel_rank_local = local_dp_rank

        self._set_nixl_side_channel_host()

        # Set CUDA_VISIBLE_DEVICES as early as possible in actor life cycle
        # NOTE: in MP we set CUDA_VISIBLE_DEVICES at process creation time,
        # and this cannot be done in the same way for Ray because:
        # 1) Ray manages life cycle of all ray workers (including
        # DPEngineCoreActor)
        # 2) Ray sets CUDA_VISIBLE_DEVICES based on num_gpus configuration
        # To bypass 2, we need to also set
        # RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES, but vLLM workers created
        # thereafter would have CUDA_VISIBLE_DEVICES set, which is sticky:
        # https://github.com/ray-project/ray/blob/e752fc319ddedd9779a0989b6d3613909bad75c9/python/ray/_private/worker.py#L456
        # This is problematic because when the vLLM worker (a Ray actor)
        # executes a task, it indexes into the sticky CUDA_VISIBLE_DEVICES
        # rather than directly using the GPU ID, potentially resulting in
        # index out of bounds error. See:
        # https://github.com/ray-project/ray/pull/40461/files#diff-31e8159767361e4bc259b6d9883d9c0d5e5db780fcea4a52ead4ee3ee4a59a78R1860
        # and get_accelerator_ids_for_accelerator_resource() in worker.py
        # of ray.
        self._set_visible_devices(vllm_config, local_dp_rank)

    @staticmethod
    def _set_nixl_side_channel_host():
        import ray

        # The driver-side value is excluded from Ray actor env propagation.
        # Fill in an actor-local default while preserving explicit overrides.
        os.environ.setdefault(
            "VLLM_NIXL_SIDE_CHANNEL_HOST", ray.util.get_node_ip_address()
        )

    def _set_visible_devices(self, vllm_config: VllmConfig, local_dp_rank: int):
        from vllm.platforms import current_platform

        device_control_env_var = current_platform.device_control_env_var
        self._set_assigned_physical_gpu_ids(
            vllm_config, local_dp_rank, device_control_env_var
        )

    def _set_assigned_physical_gpu_ids(
        self,
        vllm_config: VllmConfig,
        local_dp_rank: int,
        device_control_env_var: str,
    ):
        world_size = vllm_config.parallel_config.world_size
        try:
            physical_gpu_ids = get_physical_gpu_ids_for_local_dp_rank(
                device_control_env_var,
                local_dp_rank,
                world_size,
                user_assigned_gpu_ids=(
                    vllm_config.parallel_config.assigned_physical_gpu_ids
                ),
            )
            vllm_config.parallel_config.assigned_physical_gpu_ids = physical_gpu_ids
            vllm_config.parallel_config.assigned_visible_device_ids = None
        except IndexError as e:
            raise Exception(
                f"Error computing assigned_physical_gpu_ids: "
                f"local range: [{local_dp_rank * world_size}, "
                f"{(local_dp_rank + 1) * world_size}) "
                f'base value: "{os.getenv(device_control_env_var)}"'
            ) from e

    @contextmanager
    def _perform_handshakes(
        self,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        vllm_config: VllmConfig,
        client_handshake_address: str | None,
    ):
        """For Ray, we don't need to actually perform handshake.
        All addresses information is known before the actor creation.
        Therefore, we simply yield these addresses.
        """
        yield self.addresses

    def wait_for_init(self):
        """Wait until the engine core is initialized.

        This is just an empty method. When ray.get() on this method
        (or any other method of the actor) returns, it is guaranteed
        that actor creation (i.e., __init__) is complete.
        """
        pass

    def run(self):
        """Run the engine core busy loop."""
        try:
            self.run_busy_loop()  # type: ignore[attr-defined]
        except SystemExit:
            logger.debug("EngineCore exiting.")
            raise
        except Exception:
            logger.exception("EngineCore encountered a fatal error.")
            raise
        finally:
            self.shutdown()  # type: ignore[attr-defined]


class DPMoEEngineCoreActor(EngineCoreActorMixin, DPEngineCoreProc):
    """Used for MoE model data parallel cases."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        addresses: EngineZmqAddresses,
        executor_class: type[Executor],
        collect_stats: bool,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        vllm_config.parallel_config.data_parallel_rank = dp_rank

        EngineCoreActorMixin.__init__(
            self, vllm_config, addresses, dp_rank, local_dp_rank
        )
        DPEngineCoreProc.__init__(
            self, vllm_config, local_client, "", executor_class, collect_stats
        )


class EngineCoreActor(EngineCoreActorMixin, EngineCoreProc):
    """Used for non-MoE and/or non-DP cases."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        addresses: EngineZmqAddresses,
        executor_class: type[Executor],
        collect_stats: bool,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        vllm_config.parallel_config.reconfigure_for_independent_dp_rank()
        EngineCoreActorMixin.__init__(
            self, vllm_config, addresses, dp_rank, local_dp_rank
        )
        EngineCoreProc.__init__(
            self,
            vllm_config,
            local_client,
            "",
            executor_class,
            collect_stats,
            engine_index=dp_rank,
        )
