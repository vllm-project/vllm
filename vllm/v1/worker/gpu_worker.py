# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A GPU worker class."""

import copy
import gc
import os
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from datetime import timedelta
from fnmatch import filter as fnmatch_filter
from types import NoneType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.distributed import ReduceOp

import vllm.envs as envs
from vllm.config import (
    CUDAGraphMode,
    VllmConfig,
    set_current_vllm_config,
    update_config,
)
from vllm.config.compilation import CompilationMode
from vllm.config.profiler import validate_profile_prefix
from vllm.device_allocator import get_mem_allocator_instance
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
    set_custom_all_reduce,
)
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    ensure_ec_transfer_shutdown,
    get_ec_transfer,
    has_ec_transfer,
)
from vllm.distributed.eplb.eplb_utils import override_envs_for_eplb
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
)
from vllm.distributed.parallel_state import (
    checkpoint_prepare_distributed_state,
    checkpoint_restore_distributed_state,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
    get_world_group,
    resume_device_comms,
    suspend_device_comms,
)
from vllm.distributed.pp_transport import PPTransport
from vllm.distributed.utils import all_reduce_int
from vllm.distributed.weight_transfer import (
    WeightTransferEngine,
    WeightTransferEngineFactory,
    WeightUpdateState,
)
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.quantization.online.lm_head import (
    restore_quantized_lm_heads,
    share_source_lm_heads,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.base_loader import (
    BaseModelLoader,
    get_bound_model_loader,
    unbind_model_loader,
)
from vllm.model_executor.model_loader.reload.staging import mark_staging_thread
from vllm.model_executor.model_loader.weight_checksum import WeightCheckerModel
from vllm.model_executor.model_loader.weight_utils import (
    release_checkpoint_page_cache,
)
from vllm.model_executor.warmup.kernel_warmup import kernel_warmup
from vllm.multimodal.gpu_ipc_memory import reserve_mm_ipc_gpu_memory
from vllm.platforms import current_platform
from vllm.preload.model_share import (
    ModelShareEngine,
    abort_async_model_load,
    wait_for_async_model_load,
)
from vllm.preload.utils import ExternalWeightCharges
from vllm.profiler.wrapper import (
    create_graph_capture_profiler,
    create_worker_profiler,
    validate_worker_profiler_config,
)
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.tracing import instrument, startup_timing
from vllm.triton_utils import HAS_TRITON
from vllm.utils.extensible_tensor import granule_size
from vllm.utils.flashinfer import warn_if_flashinfer_kernels_missing
from vllm.utils.gc_utils import freeze_gc_heap, maybe_attach_gc_debug_callback
from vllm.utils.gpu_sync_debug import enable_gpu_sync_check, with_gpu_sync_check
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import (
    MemoryProfilingResult,
    MemorySnapshot,
    PeakTracker,
    active_peak_tracker,
    format_gib,
    memory_profiling,
)
from vllm.utils.torch_utils import (
    set_random_seed,
    set_torch_threads_for_runtime,
)
from vllm.utils.vmm_driver import vmm_unavailable_reason
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ModelRunnerOutput,
)
from vllm.v1.utils import report_usage_stats
from vllm.v1.worker.extensible_kv_cache import (
    extend_kv_cache,
    kv_cache_export_handle_types,
    kv_cache_lent_for_weight_update,
    measure_kv_cache_blocks,
    pad_kv_cache_segments,
    registers_kv_cache_memory,
)
from vllm.v1.worker.iteration_timing import (
    finish_iteration_timing,
    make_iteration_timer,
    start_iteration_timing,
    time_dummy_batch,
)
from vllm.v1.worker.sentinel.gpu_worker_sentinel import WorkerSentinel
from vllm.v1.worker.startup_plan import (
    maybe_apply_startup_plan,
    maybe_save_startup_plan,
)
from vllm.v1.worker.weight_checker import (
    compute_worker_weight_checksums,
    reset_worker_weights,
    weight_checker_conflict,
)
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase
from vllm.v1.worker.workspace import current_workspace_manager, init_workspace_manager

from ...model_executor.model_loader import TensorizerLoader
from .gpu.cudagraph_utils import has_compiled_submodule
from .gpu.warmup import (
    preserve_serving_state,
    run_kv_cache_sizing_warmup,
    warmup_kernels,
)
from .utils import request_memory

logger = init_logger(__name__)


def _bound_model_loader(model_runner: "GPUModelRunner") -> BaseModelLoader | None:
    """The loader that loaded the runner's model, if it recorded itself."""
    return get_bound_model_loader(getattr(model_runner, "model", None))


def _min_across_ranks(value: int) -> int:
    """Minimum of value over the world group: every rank of this engine and of
    those that run in lockstep with it (MoE data parallel, external launcher)."""
    return all_reduce_int(get_world_group().cpu_group, value)


def _num_workspace_lanes(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    return (
        2 if spec_config is not None and spec_config.uses_separate_workspace_lane else 1
    )


def maybe_rocm_profiling_fallback(profile_result: MemoryProfilingResult) -> int | None:
    """Memory in bytes to size the KV cache from when profiling measured a
    release on ROCm, or None to keep what profiling measured.

    The measurement is the drop in free device memory across startup, so it comes
    out negative when anything else on the device released memory meanwhile. Torch
    reserved is process local, so it stands in as a lower bound instead of refusing
    to start. Kept to ROCm, where the AMD CI groups hit this, following #45490.
    """
    if profile_result.total_consumed >= 0 or not current_platform.is_rocm():
        return None

    baseline = profile_result.before_create
    after_profile = profile_result.after_profile
    torch_reserved = max(after_profile.torch_memory - baseline.torch_memory, 0)
    logger.warning(
        "Free memory grew by %s GiB during profiling (initial %s GiB, current "
        "%s GiB). Sizing the KV cache from the %s GiB torch reserved instead of "
        "the profiling difference.",
        format_gib(-profile_result.total_consumed),
        format_gib(baseline.free_memory),
        format_gib(after_profile.free_memory),
        format_gib(torch_reserved),
    )
    return torch_reserved


if TYPE_CHECKING:
    from vllm.device_allocator.sleep_mode_backend import SleepModeBackend
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


# Above PyTorch's 20 MiB segment for 1-10 MiB requests: at 20 a freed segment
# is oversize, is never reused, and fills the device.
_MAX_SPLIT_SIZE_MB = 21


class Worker(WorkerBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ):
        startup_timing.start(rank)
        self._validate_triton()

        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        self._external_weight_charges = ExternalWeightCharges()

        # configure float32 matmul precision according to vLLM env.
        precision = envs.VLLM_FLOAT32_MATMUL_PRECISION
        torch.set_float32_matmul_precision(precision)

        self.elastic_ep_executor = self._make_elastic_ep_executor()
        self.worker_sentinel: WorkerSentinel | None = None
        if self.parallel_config.enable_fault_tolerance:
            self.worker_sentinel = WorkerSentinel(worker=self)

        # Weight transfer engine is created in `load_model` once the model
        # is available, since the engine needs a reference to the model.
        self.weight_transfer_engine: WeightTransferEngine | None = None
        self._weight_update_active = False
        # State of each update target (is_draft) not left COMMITTED.
        self._weight_update_states: dict[bool, WeightUpdateState] = {}
        self._weight_update_is_draft = False
        # `stage_weights` runs on one background thread; the latest call wins.
        self._staging_executor: ThreadPoolExecutor | None = None
        self._staging_future: Future | None = None
        # Set by the engine while a pause has emptied the KV cache.
        self._kv_cache_reclaimable = False
        # Keeps the KV cache lent to the active weight update until it ends.
        self._weight_update_kv_cache_loan = ExitStack()

        # Worker profiler. Enabled and configured through profiler_config.
        # Profiler wrapper is created lazily in profile() when start is called,
        # so we have all the information needed for proper trace naming.
        self.profiler: Any | None = None
        self.profiler_config = vllm_config.profiler_config
        self._validate_profiler_config()

        # Chosen by VLLM_PP_TRANSPORT in load_model; None without PP.
        self._pp_transport: PPTransport | None = None

        # Resolved lazily on first sleep/wake; persists worker-process state.
        self._sleep_mode_backend: SleepModeBackend | None = None

        # Set on the worker that times engine iterations.
        self.iteration_timer = make_iteration_timer(vllm_config, rank)
        self.model_share_engine: ModelShareEngine | None = None

    def _validate_triton(self) -> None:
        """Validate Triton availability for the runner used by this worker."""
        if not HAS_TRITON and not current_platform.uses_standalone_cpu_model_runner():
            raise ValueError("vLLM's model runner requires Triton.")

    def _validate_profiler_config(self) -> None:
        validate_worker_profiler_config(self.profiler_config)

    def _make_elastic_ep_executor(self):
        """Construct elastic EP lazily so platform workers can opt out."""
        from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor

        return ElasticEPScalingExecutor(self)

    @property
    def sleep_mode_backend(self) -> "SleepModeBackend":
        if self._sleep_mode_backend is None:
            from vllm.device_allocator.sleep_mode_backend import (
                SleepModeBackendFactory,
            )

            self._sleep_mode_backend = SleepModeBackendFactory.create_backend(
                self.vllm_config.model_config
            )
        return self._sleep_mode_backend

    def _get_sleep_parameters(self, model: nn.Module) -> dict[str, nn.Parameter]:
        parameters = dict(model.named_parameters())
        draft = self.get_draft_model()
        if draft is not None:
            shared = {id(parameter) for parameter in parameters.values()}
            parameters.update(
                (f"draft.{name}", parameter)
                for name, parameter in draft.named_parameters()
                if id(parameter) not in shared
            )
        return parameters

    def _discardable_parameters(self, model: nn.Module) -> set[int]:
        """Storage of the parameters the weight update rewrites."""
        storage = {
            name: parameter.untyped_storage().data_ptr()
            for name, parameter in self._get_sleep_parameters(model).items()
        }
        preserved: set[int] = set()
        for pattern in self.model_config.sleep_preserve_parameter_names:
            matches = fnmatch_filter(storage, pattern)
            if not matches and pattern != "draft.*":
                raise ValueError(f"No parameter matches sleep retention: {pattern}")
            preserved.update(storage[name] for name in matches)
        draft_names = fnmatch_filter(storage, "draft.*")
        patterns = self.model_config.sleep_preserve_parameter_names
        if draft_names and not any(fnmatch_filter(draft_names, p) for p in patterns):
            logger.warning_once(
                "Level 2 sleep discards draft model weights; reload_weights "
                "restores only a draft stored in the target's checkpoint "
                "(e.g. MTP). Unless the draft is updated "
                "separately, set --sleep-preserve-parameter-names 'draft.*' "
                "to keep them."
            )
        return set(storage.values()) - preserved

    def sleep(self, level: int = 1) -> None:
        aux_connector = getattr(self.model_runner, "aux_output_connector", None)
        if aux_connector is not None:
            aux_connector.flush()

        if loader := _bound_model_loader(self.model_runner):
            loader.on_sleep(level)

        torch.accelerator.synchronize()
        free_bytes_before_sleep = torch.accelerator.get_memory_info()[0]
        # Level 2 keeps everything the weight update doesn't rewrite.
        discardable = (
            self._discardable_parameters(self.model_runner.model)
            if level == 2
            else set()
        )

        if has_kv_transfer_group():
            get_kv_transfer_group().unregister_kv_caches()
        # An extensible KV cache lives outside the allocator pool; keep its
        # reservation so views and graphs stay valid.
        extensible_kv_cache = getattr(self.model_runner, "extensible_kv_cache", None)
        if extensible_kv_cache is not None:
            extensible_kv_cache.release_physical()
        self.sleep_mode_backend.suspend(discardable)
        if self.vllm_config.model_config.enable_nccl_comm_suspend:
            suspend_device_comms()

        torch.accelerator.synchronize()
        deadline = time.monotonic() + (5.0 if current_platform.is_rocm() else 0)
        while True:
            free_bytes_after_sleep, total = torch.accelerator.get_memory_info()
            freed_bytes = free_bytes_after_sleep - free_bytes_before_sleep
            if freed_bytes >= 0 or time.monotonic() >= deadline:
                break
            time.sleep(0.1)

        used_bytes = total - free_bytes_after_sleep
        assert freed_bytes >= 0, "Memory usage increased after sleeping."
        logger.info(
            "Sleep mode freed %s GiB memory, %s GiB memory is still in use.",
            format_gib(freed_bytes),
            format_gib(used_bytes),
        )

    def wake_up(self, tags: list[str] | None = None) -> None:
        self.sleep_mode_backend.resume(tags)
        wake_kv_cache = tags is None or "kv_cache" in tags
        # Back the extensible KV cache before the connector re-registers it.
        extensible_kv_cache = getattr(self.model_runner, "extensible_kv_cache", None)
        if extensible_kv_cache is not None and wake_kv_cache:
            extensible_kv_cache.recommit()
        if has_kv_transfer_group() and wake_kv_cache:
            get_kv_transfer_group().restore_kv_caches()
        if self.vllm_config.model_config.enable_nccl_comm_suspend:
            resume_device_comms()

        self.synchronize_device()

        if loader := _bound_model_loader(self.model_runner):
            loader.on_wake_up(tags)

    def discard(self, tags: tuple[str, ...]) -> None:
        if has_kv_transfer_group() and "kv_cache" in tags:
            get_kv_transfer_group().unregister_kv_caches()
        # Outside the allocator pool, like in sleep.
        extensible_kv_cache = getattr(self.model_runner, "extensible_kv_cache", None)
        if extensible_kv_cache is not None and "kv_cache" in tags:
            extensible_kv_cache.release_physical()
        self.sleep_mode_backend.discard(tags)

    def checkpoint_prepare(self) -> None:
        aux_connector = getattr(self.model_runner, "aux_output_connector", None)
        if aux_connector is not None:
            aux_connector.flush()
        # Connectors are created after the communicators, so release them first.
        if has_kv_transfer_group():
            get_kv_transfer_group().checkpoint_prepare()
        checkpoint_prepare_distributed_state()

    def checkpoint_restore(self, kv_engine_id: str | None = None) -> None:
        if kv_engine_id is not None:
            assert self.vllm_config.kv_transfer_config is not None
            self.vllm_config.kv_transfer_config.engine_id = kv_engine_id
        checkpoint_restore_distributed_state()
        if has_kv_transfer_group():
            get_kv_transfer_group().checkpoint_restore()

    def apply_snapshot_device_map(self, target_gpu: int | str) -> None:
        current_platform.remap_device(
            target_gpu,
            self.device.index if self.device and self.device.index is not None else 0,
        )

    def weight_checker_conflict(
        self, model: WeightCheckerModel, reset: bool
    ) -> str | None:
        return weight_checker_conflict(self, model, reset)

    def compute_weight_checksums(
        self, model: WeightCheckerModel = "target"
    ) -> dict[str, str]:
        return compute_worker_weight_checksums(self, model)

    def reset_weights(self, model: WeightCheckerModel = "target") -> None:
        reset_worker_weights(self, model)

    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager:
        if tag == "kv_cache" and self.vllm_config.cache_config.kv_cache_host_pinned:
            self._check_host_pinned_kv_cache()
            # The KV cache is registered host memory, outside any pool.
            return nullcontext()

        if (
            current_platform.is_cuda_alike()
            and not self.vllm_config.model_config.enable_cumem_allocator
        ):
            return nullcontext()

        if (
            current_platform.is_xpu()
            and not self.vllm_config.model_config.enable_sleep_mode
        ):
            return nullcontext()

        if current_platform.is_cpu():
            return nullcontext()

        return get_mem_allocator_instance().use_memory_pool(tag=tag)

    def _check_host_pinned_kv_cache(self) -> None:
        """See CacheConfig.kv_cache_host_pinned. Integrated (unified-memory)
        GPUs only: on every other part the GPU has its own memory, and the KV
        cache belongs there."""
        if not (
            current_platform.is_cuda()
            and current_platform.is_integrated_gpu(self.local_rank)
        ):
            raise ValueError(
                "kv_cache_host_pinned is only supported on integrated "
                "(unified-memory) GPUs such as GB10 / DGX Spark or Thor, whose "
                "device memory the NIC cannot register for RDMA."
            )
        if self.vllm_config.model_config.enable_sleep_mode:
            # The host mapping cannot be released while keeping the virtual
            # address that the KV views and captured CUDA graphs point to.
            raise ValueError(
                "kv_cache_host_pinned is not supported with enable_sleep_mode."
            )
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is None or kv_transfer_config.kv_connector is None:
            # It only speeds up KV transfers; without them decode just pays the
            # cost of host memory (7-10% TPOT at long contexts on GB10).
            raise ValueError(
                "kv_cache_host_pinned only speeds up KV transfers and needs a KV "
                "connector (kv_transfer_config)."
            )
        if (
            kv_transfer_config is not None
            and kv_transfer_config.kv_buffer_device == "cpu"
        ):
            # The KV cache is already in host memory: a host staging buffer
            # would only add a copy, and the deferred block release needs CUDA.
            raise ValueError(
                "kv_cache_host_pinned is not supported with kv_buffer_device='cpu'."
            )
        if self.vllm_config.attention_config.hisparse_config is not None:
            raise ValueError("kv_cache_host_pinned is not supported with HiSparse.")

    @contextmanager
    def _scoped_allocator_max_split(self, max_split_size_mb: int):
        """Limit CUDA/ROCm allocator splitting, restoring settings on exit."""
        if (
            not current_platform.is_cuda_alike()
            or torch.cuda.memory.get_allocator_backend() != "native"
        ):
            yield
            return

        get_settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
        if get_settings is not None:
            original_settings = get_settings()
        else:
            original_settings = torch.cuda.memory._snapshot()["allocator_settings"][
                "PYTORCH_CUDA_ALLOC_CONF"
            ]

        # The setter resets other allocator options unless they are included.
        prefix = original_settings.strip().rstrip(",")
        settings = f"max_split_size_mb:{max_split_size_mb}"
        if prefix:
            settings = f"{prefix},{settings}"
        try:
            torch._C._accelerator_setAllocatorSettings(settings)
            yield
        finally:
            torch._C._accelerator_setAllocatorSettings(original_settings)

    @instrument(span_name="Init device")
    def init_device(self):
        if self.device_config.device_type == "cuda":
            # This env var set by Ray causes exceptions with graph building.
            os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
            parallel_config = self.parallel_config
            self.local_rank = parallel_config.get_local_gpu_index(self.local_rank)

            # Publish the logical-to-physical mapping for topology queries
            # such as NIC affinity and P2P checks.
            assigned_physical_gpu_ids = parallel_config.assigned_physical_gpu_ids
            if assigned_physical_gpu_ids is not None:
                from vllm.platforms.interface import set_assigned_physical_gpu_ids

                set_assigned_physical_gpu_ids(
                    assigned_physical_gpu_ids,
                    parallel_config.assigned_visible_device_ids,
                )
                assert self.local_rank < len(assigned_physical_gpu_ids), (
                    f"local_rank {self.local_rank} is out of bounds for "
                    f"assigned_physical_gpu_ids {assigned_physical_gpu_ids}"
                )
                # NOTE(patch pr45026): local_world_size is derived from
                # parallel_config.nnodes, which is only set for the "mp"
                # multi-node backend. With the "ray"/"external_launcher"
                # backends nnodes stays 1, so local_world_size collapses to
                # the full world_size and this check wrongly fires on
                # cross-node deployments. assigned_physical_gpu_ids is already
                # per-node and the local_rank bound above fully validates the
                # mapping for these backends, so skip the check for them.
                if parallel_config.distributed_executor_backend not in (
                    "ray",
                    "external_launcher",
                ):
                    assert self.parallel_config.local_world_size <= len(
                        assigned_physical_gpu_ids
                    ), (
                        f"local_world_size ({self.parallel_config.local_world_size})"
                        " exceeds assigned_physical_gpu_ids count "
                        f"({len(assigned_physical_gpu_ids)})"
                    )
            else:
                # Before initialization, unnamed MIG devices count as one GPU.
                torch.cuda.init()
                assert self.local_rank < torch.accelerator.device_count(), (
                    f"DP adjusted local rank {self.local_rank} is out of "
                    f"bounds for {torch.accelerator.device_count()} devices."
                )

            visible_device_index = (
                current_platform.logical_device_id_to_visible_device_id(self.local_rank)
            )
            self.device = torch.device(f"cuda:{visible_device_index}")
            torch.accelerator.set_device_index(self.device)
            # Run the worker on a dedicated non-default stream after device setup.
            stream = torch.Stream(device=self.device)
            stream.wait_stream(torch.accelerator.current_stream())
            torch.accelerator.set_stream(stream)

            current_platform.check_if_supports_dtype(self.model_config.dtype)

            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            # This ensures NCCL buffers are allocated before we measure
            # available memory
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )

            warn_if_flashinfer_kernels_missing()

            # Set random seed.
            set_random_seed(self.model_config.seed)

            # Initialize shared locality resources before weight loading and capture.
            from vllm.distributed.localization import (
                maybe_init_localized_resources,
            )

            self.localized_resources = maybe_init_localized_resources(self.device)

            # cuBLAS(Lt) asks CUDA for its handle memory directly. When torch's own
            # cudaMalloc fails, torch frees its unused cache and retries, but a cuBLAS
            # request never triggers that because torch doesn't see it. Profiling can
            # grow torch's cache until the GPU is full, and the first cuBLAS call would
            # then fail even though torch holds idle memory it could have given back.
            # Create the handles now, before the snapshot, so they count as baseline
            # like the NCCL buffers. mm uses cuBLAS; linear with a bias uses cuBLASLt.
            x = torch.ones(16, 16, dtype=self.model_config.dtype, device=self.device)
            torch.mm(x, x)
            torch.nn.functional.linear(x, x, x[0])
            del x

            # Collect garbage, then freeze the startup heap so that later gc.collect()
            # calls (weight loading, memory profiling, KV cache sizing) skip it. It is
            # unfrozen by the first CUDA graph capture, or at the latest by
            # compile_or_warm_up_model, which then refreezes the final heap.
            freeze_gc_heap()

            # Now take memory snapshot after NCCL is initialized
            torch.accelerator.empty_cache()

            # Weights from external model loader process
            with self._external_weight_charges.track():
                external_weight_memory = get_model_loader(
                    self.load_config
                ).get_external_weight_memory(self.vllm_config)

            # take current memory snapshot after external weights are ready
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            if self.cache_config.enable_extensible_kv_cache:
                # Read as the final sizing reads the free memory it compares.
                self.init_free_memory = current_platform.free_device_memory(self.device)
            self.requested_memory = request_memory(
                init_snapshot, self.cache_config, external_weight_memory
            )
            logger.debug("worker init memory snapshot: %r", self.init_snapshot)
            logger.debug(
                "worker requested memory: %sGiB", format_gib(self.requested_memory)
            )
        else:
            raise RuntimeError(f"Unsupported device type: {self.device_config.device}")

        self._init_workspace_and_model_runner()

    def _init_workspace_and_model_runner(self) -> None:
        """Set up the workspace manager, build the model runner, report usage."""
        # DSpark target and draft CUDA graphs retain workspace views concurrently.
        pc = self.vllm_config.parallel_config
        # all-reduce-overlap runs both microbatches on one stream: one workspace set.
        per_ubatch = pc.enable_dbo and pc.dbo_schedule != "all-reduce-overlap"
        num_ubatches = 2 if per_ubatch else 1
        init_workspace_manager(
            self.device,
            num_ubatches,
            _num_workspace_lanes(self.vllm_config),
            # Scratch holds no state across steps: discard it on sleep.
            alloc_context=lambda: self._maybe_get_memory_pool_context("workspace"),
        )
        with self._maybe_get_memory_pool_context(tag="runtime"):
            self.model_runner: GPUModelRunner = self._make_model_runner()
        if self.rank == 0:
            # If usage stat is enabled, collect relevant info.
            report_usage_stats(self.vllm_config)

    def _make_model_runner(self) -> "GPUModelRunner":
        """Construct the platform's model runner; subclasses override this."""
        if self.vllm_config.is_mm_encoder_only:
            from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

            return MMEncoderModelRunner(self.vllm_config, self.device)
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        return GPUModelRunner(self.vllm_config, self.device)

    def handle_ft_command(self, ft_request):
        assert self.worker_sentinel is not None
        return self.worker_sentinel.handle_command(ft_request)

    # FIXME(youkaichao & ywang96): Use TorchDispatchMode instead of memory pool
    # to hijack tensor allocation.
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        @contextmanager
        def weights_allocation_context():
            with (
                self._maybe_get_memory_pool_context(tag="weights"),
                self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB),
                self._external_weight_charges.track(),
            ):
                yield

        # Fingerprint before loading: model init and process_weights_after_loading
        # may mutate cache_config or hf_config.quantization_config.
        if not load_dummy_weights and self.vllm_config.model_share_config is not None:
            self.model_share_engine = ModelShareEngine.from_config(
                self.vllm_config,
                export=self.vllm_config.model_share_config.export,
            )
            self.model_share_engine.pull_before_load()

        with set_current_vllm_config(self.vllm_config):
            self.model_runner.load_model(
                load_dummy_weights=load_dummy_weights,
                weights_allocation_context=weights_allocation_context(),
                runtime_allocation_context=self._maybe_get_memory_pool_context(
                    tag="runtime"
                ),
            )

        if (
            self.vllm_config.load_config.release_weight_page_cache
            and not load_dummy_weights
        ):
            # After the drafter too, which may read the same checkpoint files,
            # and after every rank, so that a rank still loading keeps the
            # pages it prefetched.
            get_world_group().barrier()
            release_checkpoint_page_cache()

        if self._external_weight_charges.fallback_bytes:
            self.requested_memory = self._resolve_requested_memory()
            logger.info(
                "Updated engine memory budget after disk fallback: %s GiB",
                format_gib(self.requested_memory),
            )

        if self._pp_transport is None:
            # After init_device, so memory profiling counts its buffers.
            from vllm.distributed.pp_transport import create_pp_transport

            self._pp_transport = create_pp_transport(
                self.vllm_config,
                self.model_runner.intermediate_tensors,
                self.model_runner.pp_handler,
            )

        if has_ec_transfer():
            get_ec_transfer().start_worker_services()

        if self.vllm_config.weight_transfer_config is not None:
            self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
                self.vllm_config.weight_transfer_config,
                self.vllm_config,
                self.device,
                self.model_runner.get_model(),
            )

        # Preserve parallel weight loading, then use serving's thread count
        # for profiling and compilation so Dynamo's global-state guards remain
        # valid when requests arrive.
        set_torch_threads_for_runtime()

    def update_config(self, overrides: dict[str, Any]) -> None:
        """Apply config overrides to the worker, its model runner and the
        shared VllmConfig."""
        allowed_config_names = {"load_config", "model_config"}
        for config_name, config_overrides in overrides.items():
            if config_name not in allowed_config_names:
                allowed = ", ".join(sorted(allowed_config_names))
                raise ValueError(
                    f"Config override '{config_name}' is not supported. "
                    f"Supported configs: {allowed}"
                )
            config = getattr(self.vllm_config, config_name)
            new_config = update_config(config, config_overrides)
            setattr(self.vllm_config, config_name, new_config)
            setattr(self.model_runner, config_name, new_config)
            setattr(self, config_name, new_config)

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        # Kernel-format weights are copied into place, needing no room.
        kv_cache_loan = (
            kv_cache_lent_for_weight_update(
                getattr(self.model_runner, "extensible_kv_cache", None),
                self.model_runner.get_model(),
                reclaimable=self._kv_cache_reclaimable,
                fail_if_short=True,
            )
            if is_checkpoint_format
            else nullcontext()
        )
        with kv_cache_loan, set_current_vllm_config(self.vllm_config):
            self.model_runner.reload_weights(
                weights_iterator, weights_path, is_checkpoint_format
            )
        if self.vllm_config.load_config.release_weight_page_cache:
            # No barrier: a reload need not run on every rank of the world
            # group, which spans engines under MoE data parallelism.
            release_checkpoint_page_cache()

    def set_kv_cache_reclaimable(self, reclaimable: bool) -> None:
        """Whether the KV cache holds nothing to keep, so that a weight update
        may borrow its memory; see `EngineCore._set_kv_cache_reclaimable`."""
        self._kv_cache_reclaimable = reclaimable

    def _profile_attention_for_pinned_kv(self) -> None:
        """Extend the profile with attention, for a pinned KV size only.

        `profile_run` forwards with `skip_attn=True`: there is no KV cache
        yet, so the attention kernels never run and neither their activations
        nor the device memory their first launch takes reach the profile. Under
        `gpu_memory_utilization` that is harmless -- what the profile missed
        lands in the slice the utilization fraction left unallocated. A pinned
        `kv_cache_memory_bytes` has no such slice, so the same bytes are
        spent twice and the rank OOMs in the middle of a request.

        Build the same minimal KV cache the CUDA graph profiling uses and run a
        ladder of batch widths through it, so the surrounding
        `memory_profiling` block sees the attention path. The ladder is not
        redundant with its widest rung: the caching allocator keeps whole
        segments per size class, so a served mix of widths costs more than the
        widest one alone.

        Best effort -- a backend that cannot serve a dummy attention forward
        leaves the estimate where it was, which is no worse than skipping this
        entirely.
        """
        max_tokens = self.model_runner.max_num_tokens
        # Widest first, so a backend that refuses the narrow shapes still
        # contributes the rung that dominates the peak.
        widths = sorted(
            {max(1, max_tokens * n // 8) for n in range(1, 9)} | {1}, reverse=True
        )
        from vllm.v1.worker.gpu.cudagraph_utils import (
            _init_minimal_kv_cache_for_profiling,
            _teardown_profiling_state,
        )

        runner = self.model_runner
        try:
            with set_current_vllm_config(self.vllm_config):
                _init_minimal_kv_cache_for_profiling(runner)
        except Exception:
            logger.warning(
                "Could not build a profiling KV cache to forward attention "
                "against, so the profile keeps excluding the attention path. "
                "The pinned kv_cache_memory_bytes is checked against an "
                "estimate that is known to be low; leave headroom for it.",
                exc_info=True,
            )
            return

        # Serving rebuilds the allocator pool from scratch: the profiling run's
        # segments are released before the KV cache is allocated, and what the
        # pool then has to re-reserve for the same shapes is what this measures.
        # Against the warm pool profile_run leaves, it would report none of it.
        gc.collect()
        torch.accelerator.empty_cache()
        reserved_before = torch.accelerator.memory_reserved(self.device)
        allocated_before = torch.accelerator.memory_allocated(self.device)
        # The reset below also clears the peak ``memory_profiling`` reads on
        # exit, and profile_run's own peak (encoder cache, sampler) can sit
        # above the ladder's. Keep it so the pinned check takes the larger one.
        self._pinned_profile_run_peak_bytes = torch.accelerator.max_memory_allocated(
            self.device
        )
        torch.accelerator.reset_peak_memory_stats(self.device)
        try:
            for num_tokens in widths:
                try:
                    runner._dummy_run(num_tokens, is_profile=True)
                except Exception:
                    logger.warning(
                        "Attention profiling forward at %d tokens failed; "
                        "continuing with the other widths.",
                        num_tokens,
                        exc_info=True,
                    )
            # What the allocator had to hold, not just what was live at once.
            # ``memory_profiling`` accounts for the live peak alone, which is
            # the right call where the utilization slice absorbs the difference.
            self._pinned_allocator_overhead_bytes = max(
                0,
                (torch.accelerator.max_memory_reserved(self.device) - reserved_before)
                - (
                    torch.accelerator.max_memory_allocated(self.device)
                    - allocated_before
                ),
            )
        finally:
            _teardown_profiling_state(runner)

    def _apply_pinned_kv_cache_memory(
        self,
        kv_cache_memory_bytes: int,
        profile_result: Any,
        cudagraph_memory_estimate: int,
    ) -> int:
        """Check a pinned KV size against the profile and report it."""
        allocator_overhead = getattr(self, "_pinned_allocator_overhead_bytes", 0)
        # The attention ladder reset the peak counter, so add back whatever of
        # profile_run's peak the final measurement no longer reflects.
        non_kv_cache_memory = profile_result.non_kv_cache_memory + max(
            0,
            getattr(self, "_pinned_profile_run_peak_bytes", 0)
            - profile_result.after_profile.torch_peak,
        )
        # Manual control deliberately ignores gpu_memory_utilization, so the
        # budget is the whole free device, not the utilization slice.
        fits_kv_cache_memory_bytes = (
            self.init_snapshot.free_memory
            - non_kv_cache_memory
            - cudagraph_memory_estimate
            - allocator_overhead
        )
        if kv_cache_memory_bytes > fits_kv_cache_memory_bytes:
            # Refuse rather than quietly serve a smaller cache: a pinned size is
            # an explicit capacity decision, and halving it behind the
            # operator's back hides the one number this option exists to
            # control. Starting anyway is worse -- the bytes are spent either
            # way, and the rank OOMs once traffic reaches the peak just
            # measured.
            raise ValueError(
                f"kv_cache_memory_bytes={kv_cache_memory_bytes} "
                f"({format_gib(kv_cache_memory_bytes)} GiB) does not fit on "
                f"this rank. Of {format_gib(self.init_snapshot.free_memory)} "
                f"GiB free at startup the model needs "
                f"{format_gib(non_kv_cache_memory)} GiB for "
                f"weights, workspaces and its activation peak"
                + (
                    f", {format_gib(cudagraph_memory_estimate)} GiB for CUDA graphs"
                    if cudagraph_memory_estimate
                    else ""
                )
                + (
                    f" and {format_gib(allocator_overhead)} GiB the caching "
                    f"allocator holds beyond that peak"
                    if allocator_overhead
                    else ""
                )
                + f", leaving {format_gib(fits_kv_cache_memory_bytes)} GiB. Set "
                f"--kv-cache-memory-bytes={int(fits_kv_cache_memory_bytes)} or "
                f"lower, or give this rank more room (fewer layers on it, a "
                f"smaller max_num_batched_tokens or max_model_len). That figure "
                f"is an upper bound, not a safe setting: the profile runs "
                f"against a minimal KV cache, so peaks that scale with context "
                f"length are not in it. Leave headroom below it."
            )

        self.available_kv_cache_memory_bytes = kv_cache_memory_bytes
        logger.info(
            "Initial free memory %s GiB, reserved %s GiB for KV Cache as "
            "specified by kv_cache_memory_bytes config (profiled non-KV usage "
            "%s GiB, %s GiB left unused). This does not respect the "
            "gpu_memory_utilization config.",
            format_gib(self.init_snapshot.free_memory),
            format_gib(kv_cache_memory_bytes),
            format_gib(non_kv_cache_memory),
            format_gib(fits_kv_cache_memory_bytes - kv_cache_memory_bytes),
        )
        return reserve_mm_ipc_gpu_memory(
            kv_cache_memory_bytes,
            self.model_config.multimodal_config,
            getattr(self.parallel_config, "_api_process_count", 1),
        )

    def _reserve_dbo_workspaces(self) -> None:
        # DBO runs the target model on lane 0. The DSpark draft runs outside
        # the microbatch runner, so its lane only needs microbatch 0.
        current_workspace_manager().reserve_ubatch_workspaces(lane=0)

    @torch.inference_mode()
    def determine_available_memory(self) -> int:
        """Profiles the peak memory usage of the model to determine how much
        memory can be used for KV cache without OOMs.

        The engine will first conduct a profiling of the existing memory usage.
        Then, it calculates the free memory that can be used for KV cache in
        bytes.

        Tip:
            You may limit the usage of GPU memory
            by adjusting the `gpu_memory_utilization` parameter.

        """
        pinned_kv_cache_memory_bytes = self.cache_config.kv_cache_memory_bytes
        maybe_apply_startup_plan(self)

        # A startup plan restores the size a fully profiled earlier boot of this
        # exact configuration measured, so it keeps the fast path the plan
        # exists for. Only a size the operator pinned is measured below.
        if pinned_kv_cache_memory_bytes is None and (
            kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes
        ):
            # still need a profile run which compiles the model for
            # max_num_batched_tokens
            with set_current_vllm_config(self.vllm_config):
                self.model_runner.profile_run(
                    randomize_inputs=self.randomize_dummy_inputs
                )
                self._reserve_dbo_workspaces()

            msg = (
                f"Initial free memory {format_gib(self.init_snapshot.free_memory)} "
                f"GiB, reserved {format_gib(kv_cache_memory_bytes)} GiB memory for "
                "KV Cache as specified by kv_cache_memory_bytes config and "
                "skipped memory profiling. This does not respect the "
                "gpu_memory_utilization config. Only use kv_cache_memory_bytes "
                "config when you want manual control of KV cache memory "
                "size. If OOM'ed, check the difference of initial free "
                "memory between the current run and the previous run "
                "where kv_cache_memory_bytes is suggested and update it "
                "correspondingly."
            )
            logger.info(msg)
            return reserve_mm_ipc_gpu_memory(
                kv_cache_memory_bytes,
                self.model_config.multimodal_config,
                getattr(self.parallel_config, "_api_process_count", 1),
            )

        # Pinning the KV size decides how much memory the cache takes, not how
        # much the rest of the model needs: weights, workspaces and the
        # activation peak are still there, and the profiling run below is what
        # measures them. So it runs either way and kv_cache_memory_bytes is
        # checked against the result, rather than trusted blind -- skipping the
        # profile left the operator with no number to size the pin against, and
        # a pin that does not fit surfaces much later as an OOM mid-request.
        kv_cache_memory_bytes = self.cache_config.kv_cache_memory_bytes

        # Execute a forward pass with dummy inputs to profile the memory usage
        # of the model.
        with (
            memory_profiling(
                self.init_snapshot,
                weights_memory=int(self.model_runner.model_memory_usage),
            ) as profile_result,
            set_current_vllm_config(self.vllm_config),
        ):
            # Workspaces (e.g. the MoE workspace) grow in steps during this pass,
            # freeing each smaller buffer. Without a split limit, a later small
            # allocation can be carved out of a freed multi-GiB block and pin the
            # whole segment past the empty_cache() in memory_profiling, so it is
            # counted as consumed and taken from the KV cache. Blocks above the
            # limit are never split, so they stay releasable. Exits before
            # memory_profiling measures, restoring the original limit.
            with self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB):
                self.model_runner.profile_run(
                    randomize_inputs=self.randomize_dummy_inputs
                )
                if not kv_cache_memory_bytes:
                    self._reserve_dbo_workspaces()
            if kv_cache_memory_bytes:
                # Outside the split limit, so the allocator overhead the
                # ladder measures comes from the settings serving runs with.
                self._profile_attention_for_pinned_kv()
                # Attention backends take workspaces too and only the ladder
                # runs them, so snapshot the peer microbatch workspaces after
                # it.
                self._reserve_dbo_workspaces()

        # Profile CUDA graph memory if graphs will be captured. The runner
        # decides itself, since encoder graphs don't depend on cudagraph_mode.
        # ROCm is included: #44825 moved the profiler to
        # torch.accelerator.get_memory_info (reliable on ROCm, as used by
        # the AMD-CI mem tests), and graph_pool_handle resolves to the same
        # torch.cuda handle the live capture path already uses on ROCm.
        # The estimate is a throwaway capture pass; skip it when the flag
        # says its result is not applied.
        cudagraph_memory_estimate = 0
        may_capture_graphs = (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        )
        if may_capture_graphs and envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:
            cudagraph_memory_estimate = self.model_runner.profile_cudagraph_memory()

        init_free_memory = self.init_snapshot.free_memory
        free_gpu_memory = profile_result.after_profile.free_memory
        rocm_fallback = maybe_rocm_profiling_fallback(profile_result)
        if rocm_fallback is None:
            # NOTE(woosuk): Here we assume that the other processes using the same
            # GPU did not change their memory usage during the profiling.
            assert init_free_memory >= free_gpu_memory, (
                "Error in memory profiling. "
                f"Initial free memory {format_gib(init_free_memory)} GiB, "
                f"current free memory {format_gib(free_gpu_memory)} GiB. "
                "This happens when other processes sharing the same container "
                "release GPU memory while vLLM is profiling during initialization. "
                "To fix this, ensure consistent GPU memory allocation or "
                "isolate vLLM in its own container."
            )
        else:
            profile_result.total_consumed = rocm_fallback
            profile_result.non_kv_cache_memory = (
                profile_result.total_consumed + profile_result.transient_peak_headroom
            )

        if not self.cache_config.enable_extensible_kv_cache:
            # The extensible KV cache measures the serving growth after warmup.
            floor = current_platform.kv_cache_transient_reserve_bytes(self.vllm_config)
            shortfall = floor - profile_result.transient_peak_headroom
            if shortfall > 0:
                logger.info_once(
                    "KV cache sizing keeps %s GiB free for serving transients "
                    "(platform floor; the profile run peaked at %s GiB)",
                    format_gib(floor),
                    format_gib(profile_result.transient_peak_headroom),
                )
                profile_result.transient_peak_headroom += shortfall
                profile_result.non_kv_cache_memory += shortfall

        self.total_consumed = profile_result.total_consumed
        self.peak_activation_memory = (
            profile_result.transient_peak_headroom + cudagraph_memory_estimate
        )
        self.cudagraph_memory_estimate = cudagraph_memory_estimate

        self.available_kv_cache_memory_bytes = (
            self.requested_memory
            - profile_result.non_kv_cache_memory
            - cudagraph_memory_estimate
        )

        if kv_cache_memory_bytes:
            return self._apply_pinned_kv_cache_memory(
                kv_cache_memory_bytes,
                profile_result,
                cudagraph_memory_estimate,
            )

        unrequested_memory = self.init_snapshot.free_memory - self.requested_memory
        logger.debug(
            "Initial free memory: %s GiB; Requested memory: %f (util), %s GiB",
            format_gib(self.init_snapshot.free_memory),
            self.cache_config.resolved_gpu_memory_utilization,
            format_gib(self.requested_memory),
        )
        logger.debug(
            "Free memory after profiling: %s GiB (total), %s GiB (within requested)",
            format_gib(free_gpu_memory),
            format_gib(free_gpu_memory - unrequested_memory),
        )
        logger.debug(profile_result)
        logger.info_once(
            "Available KV cache memory: %s GiB",
            format_gib(self.available_kv_cache_memory_bytes),
        )

        if cudagraph_memory_estimate > 0:
            total_mem = self.init_snapshot.total_memory
            current_util = self.cache_config.resolved_gpu_memory_utilization
            cg_util_delta = cudagraph_memory_estimate / total_mem
            equiv_util = round(current_util - cg_util_delta, 4)
            suggested_util = min(
                round(current_util + cg_util_delta, 4),
                1.0,
            )
            logger.info(
                "CUDA graph memory profiling is enabled (default since "
                "v0.21.0). The current --gpu-memory-utilization=%.4f is "
                "equivalent to --gpu-memory-utilization=%.4f without "
                "CUDA graph memory profiling. To maintain the same "
                "effective KV cache size as before, increase "
                "--gpu-memory-utilization to %.4f. To disable, set "
                "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0.",
                current_util,
                equiv_util,
                suggested_util,
            )
        elif (
            may_capture_graphs
            and not envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
            and not self.cache_config.enable_extensible_kv_cache
        ):
            # The extensible KV cache measures the capture footprint after
            # warmup, so the disabled estimate loses nothing there.
            logger.warning(
                "CUDA graph memory profiling is disabled "
                "(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0). "
                "Without it, CUDA graph memory is not accounted for "
                "during KV cache allocation, which may require lowering "
                "--gpu-memory-utilization to avoid OOM. Consider "
                "re-enabling it (the default as of v0.21.0)."
            )

        return reserve_mm_ipc_gpu_memory(
            int(self.available_kv_cache_memory_bytes),
            self.model_config.multimodal_config,
            getattr(self.parallel_config, "_api_process_count", 1),
        )

    def get_kv_connector_handshake_metadata(
        self,
    ) -> dict[tuple[int, int], KVConnectorHandshakeMetadata] | None:
        """Get KV connector metadata from this worker if available.

        Returned dict is keyed by `(pp_rank, tp_rank)`. Under PCP without DCP,
        the other PCP ranks hold copies of PCP rank 0's KV cache, so only PCP
        rank 0 reports.
        """
        if not has_kv_transfer_group():
            return None

        connector = get_kv_transfer_group()
        # Return None for connectors that don't need to exchange handshake
        # metadata across workers.
        if (metadata := connector.get_handshake_metadata()) is None:
            return None

        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tp_group().rank_in_group
        parallel_config = self.vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size > 1:
            pcp_rank = get_pcp_group().rank_in_group
            if parallel_config.decode_context_parallel_size > 1:
                tp_rank += pcp_rank * parallel_config.tensor_parallel_size
            elif pcp_rank > 0:
                return None
        return {(pp_rank, tp_rank): metadata}

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return self.model_runner.get_kv_cache_layer_configs()

    def update_max_model_len(self, max_model_len: int) -> None:
        """Update max_model_len after auto-fit to GPU memory.
        This is called when max_model_len=-1 is used and the engine
        automatically determines the maximum context length that fits
        in GPU memory. Workers need to update their cached max_model_len
        to match the engine's decision.
        """
        self.model_config.max_model_len = max_model_len
        if self.model_runner is not None:
            self.model_runner.update_max_model_len(max_model_len)
        logger.debug("Updated max_model_len to %d", max_model_len)

    @instrument(span_name="Allocate KV cache")
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate GPU KV cache with the specified kv_cache_config."""
        # Update local config with adjusted num blocks after profiling,
        # so that it's available to the warmup stage.
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks

        # Adopt the engine core's layout and prefix-cache granularity; workers
        # spawned after resolution (e.g. elastic EP scale-up) only see them
        # through the config.
        if kv_cache_config.kv_cache_layout is not None:
            record_kv_cache_layout(self.cache_config, kv_cache_config.kv_cache_layout)
        self.cache_config.hash_block_size = kv_cache_config.hash_block_size
        self.cache_config.cache_hit_alignment_tokens = (
            kv_cache_config.cache_hit_alignment_tokens
        )

        # Init kv cache connector here, because it requires
        # `kv_cache_config`.
        # NOTE(Kuntai): This need to be done before `initialize_kv_cache`,
        # because `initialize_kv_cache` will inject kv cache groups not
        # related to kv cache connector (e.g. kv cache sharing layers).
        allocation_context = self._maybe_get_memory_pool_context(tag="kv_cache")
        if self.cache_config.enable_extensible_kv_cache:
            kv_cache_config = pad_kv_cache_segments(
                kv_cache_config,
                self.cache_config.get_resolved_kv_cache_layout(),
                granule_size(torch.accelerator.current_device_index()),
                registers_memory=registers_kv_cache_memory(self.vllm_config),
            )
            # The connector is created in `extend_kv_cache`, once the
            # memory it registers is final.
            self._kv_cache_config = kv_cache_config
        else:
            ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
            # If the connector provides a custom memory pool (e.g. Mooncake
            # NVLink/BAREX), use it for KV cache allocation; otherwise fall
            # back to the standard CuMem pool.
            if has_kv_transfer_group():
                mem_pool_context = get_kv_transfer_group().get_mem_pool_context()
                if mem_pool_context is not None:
                    allocation_context = mem_pool_context

        # Offload KV-init state, except on XPU, whose outermost pool would win.
        runtime_pool = (
            nullcontext()
            if current_platform.is_xpu()
            else self._maybe_get_memory_pool_context(tag="runtime")
        )
        with runtime_pool:
            if self.cache_config.enable_extensible_kv_cache:
                self.model_runner.initialize_kv_cache(
                    kv_cache_config,
                    kv_cache_allocation_context=allocation_context,
                    extensible=True,
                )
                # Warmup commits blocks as it goes; keep the profiled activation
                # peak free for the steps it runs.
                kv_cache = self.model_runner.extensible_kv_cache
                assert kv_cache is not None
                kv_cache.reserved_headroom_bytes = getattr(
                    self, "peak_activation_memory", 0
                )
                # Every rank must warm up the same shapes.
                kv_cache.warmup_committable_blocks = _min_across_ranks(
                    kv_cache.committable_blocks()
                )
            else:
                self.model_runner.initialize_kv_cache(
                    kv_cache_config, kv_cache_allocation_context=allocation_context
                )

        # Build KV-zero metadata outside the CuMem pool so the bookkeeping
        # GPU tensors (seg_addrs, block-id buffers) use the standard PyTorch
        # allocator and are not discarded during sleep/wake cycles.
        if kv_cache_config.needs_kv_cache_zeroing and hasattr(
            self.model_runner, "_init_kv_zero_meta"
        ):
            self.model_runner._init_kv_zero_meta()

    def extensible_kv_cache_unsupported_reason(self) -> str | None:
        # Every rank must reach the same decision: one that keeps the feature
        # would wait in the block-count all-reduces for one that dropped it.
        reason = vmm_unavailable_reason(kv_cache_export_handle_types(self.vllm_config))
        if all_reduce_int(
            get_world_group().cpu_group, int(reason is not None), ReduceOp.MAX
        ):
            return reason or "another rank cannot use it"
        return None

    def disable_extensible_kv_cache(self) -> None:
        self.cache_config.enable_extensible_kv_cache = False
        self.requested_memory = self._resolve_requested_memory()

    def _resolve_requested_memory(self) -> int:
        fallback_bytes = self._external_weight_charges.fallback_bytes
        snapshot = self.init_snapshot
        if fallback_bytes:
            # init_snapshot was taken while the daemon still held the
            # fallen-back weights; a removed charge means that memory is
            # free again, so count it as available for the validation.
            snapshot = copy.copy(snapshot)
            snapshot.free_memory += fallback_bytes
        return request_memory(
            snapshot,
            self.cache_config,
            self._external_weight_charges.current_bytes,
        )

    def extend_kv_cache(self, num_blocks: int) -> None:
        """Commit the final size of an extensible KV cache."""
        extend_kv_cache(self.model_runner, self._kv_cache_config, num_blocks)
        self.cache_config.num_gpu_blocks = num_blocks
        if getattr(self.model_runner, "adaptive_verification", None) is not None:
            # Capture profiled step costs with only a block or two committed,
            # so their KV reads hit L2; profile again against the final cache.
            self.model_runner.profile_adaptive_verification()

    @instrument(span_name="Warmup (GPU)")
    def compile_or_warm_up_model(self) -> CompilationTimes:
        # Warmup forwards record expert load like real ones.
        with self.model_runner.eplb.suppress():
            return self._compile_or_warm_up_model()

    def _compile_or_warm_up_model(self) -> CompilationTimes:
        if self.cache_config.enable_extensible_kv_cache:
            # Track the transient peak of the warmup steps themselves; they
            # reach shapes (spec-decode drafts, encoder batches) profiling
            # does not, and `measure_kv_cache_blocks` keeps that peak free.
            # One-off autotuning is excluded by kernel_warmup, and a compile
            # by the tracker.
            peak_tracker_token = active_peak_tracker.set(PeakTracker(self.device))
        warmup_sizes: list[int] = []

        if (
            self.vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE
            and has_compiled_submodule(self.model_runner.get_model())
        ):
            # warm up sizes that are not in cudagraph capture sizes,
            # but users still want to compile for better performance,
            # e.g. for the max-num-batched token size in chunked prefill.
            compile_sizes = self.vllm_config.compilation_config.compile_sizes
            warmup_sizes = compile_sizes.copy() if compile_sizes is not None else []  # type: ignore[assignment]
            cg_capture_sizes: list[int] = []

            if self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
                cg_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
                cg_capture_sizes = [] if cg_sizes is None else cg_sizes
                warmup_sizes = [x for x in warmup_sizes if x not in cg_capture_sizes]

            compile_ranges = self.vllm_config.compilation_config.get_compile_ranges()
            # For each compile_range, if none of the batch sizes
            # in warmup_sizes or cudagraph_capture_sizes are in the range,
            # add the end of the range to ensure compilation/warmup.
            all_sizes = set(cg_capture_sizes)
            all_sizes.update([x for x in warmup_sizes if isinstance(x, int)])
            for compile_range in compile_ranges:
                if not any(x in compile_range for x in all_sizes):
                    warmup_sizes.append(compile_range.end)

        # We skip EPLB here since we don't want to record dummy metrics
        for size in sorted(warmup_sizes, reverse=True):
            logger.info("Compile and warming up model for size %d", size)
            self.model_runner._dummy_run(
                size,
                skip_eplb=True,
                remove_lora=False,
                randomize_inputs=self.randomize_dummy_inputs,
            )
        self.model_runner.maybe_remove_all_loras(self.model_runner.lora_config)

        if self.model_share_engine is not None:
            self.model_share_engine.pull_before_warmup(self.model_runner.get_model())

        # Warmup and tune the kernels used during model execution before
        # cuda graph capture.
        kernel_warmup(self)

        # An extensible KV cache is sized from the peak of these full-batch
        # steps, so they also run when JIT warmup is off (enforce_eager).
        if (
            self.vllm_config.kernel_config.enable_jit_warmup
            or self.cache_config.enable_extensible_kv_cache
        ):
            # A workspace resize after capture frees what the graphs point at.
            warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)
        if self.cache_config.enable_extensible_kv_cache:
            kv_cache = self.model_runner.extensible_kv_cache
            assert kv_cache is not None
            # The blocks warmup_kernels committed hold garbage and can take
            # nearly all the memory warmup may commit: release them, so the
            # sizing steps and capture run beside only the null block.
            kv_cache.commit(kv_cache.min_committed_blocks, shrink=True)
            # Blocks committed for the steps' prompts would take the memory they
            # measure, so their KV goes to the null block.
            with preserve_serving_state(self.model_runner):
                run_kv_cache_sizing_warmup(
                    self.model_runner, self.execute_model, self.sample_tokens
                )
            # Measure before capture, whose persistent allocations would
            # hide part of the peak from a later peak - current.
            kv_cache.record_transient_peak()
            active_peak_tracker.reset(peak_tracker_token)
            # Sliding-window attention loads the null block under mask, where a
            # NaN would still propagate: remap it to drop the steps' KV.
            kv_cache.release_physical()
            kv_cache.recommit()

        cuda_graph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            with (
                startup_timing.phase("CUDA graph capture"),
                self._get_cudagraph_capture_context(),
            ):
                cuda_graph_memory_bytes = self.model_runner.capture_model()

        # Compare actual vs estimated CUDA graph memory (if we did profiling)
        if (
            hasattr(self, "cudagraph_memory_estimate")
            and self.cudagraph_memory_estimate > 0
        ):
            GiB = lambda b: round(b / GiB_bytes, 2)
            diff = abs(cuda_graph_memory_bytes - self.cudagraph_memory_estimate)
            logger.info(
                "CUDA graph pool memory: %s GiB (actual), %s GiB (estimated), "
                "difference: %s GiB (%.1f%%).",
                GiB(cuda_graph_memory_bytes),
                GiB(self.cudagraph_memory_estimate),
                GiB(diff),
                100 * diff / max(cuda_graph_memory_bytes, 1),
            )

        if self.cache_config.kv_cache_memory_bytes is None and hasattr(
            self, "peak_activation_memory"
        ):
            # Suggests optimal kv cache memory size if we rely on
            # memory_profiling to guess the kv cache memory size which
            # provides peak_activation_memory and a few other memory
            # consumption. `memory_profiling` does not consider
            # CUDAGraph memory size and may not utilize all gpu memory.
            # Users may want fine-grained control to specify kv cache
            # memory size.

            # empirically observed that the memory profiling may
            # slightly underestimate the memory consumption.
            # So leave a small buffer (=150MiB) to avoid OOM.
            redundancy_buffer_memory = 150 * (1 << 20)

            non_kv_cache_memory = (
                self.total_consumed
                + self.peak_activation_memory
                + cuda_graph_memory_bytes
            )
            kv_cache_memory_bytes_to_gpu_limit = (
                self.init_snapshot.free_memory
                - non_kv_cache_memory
                - redundancy_buffer_memory
            )
            kv_cache_memory_bytes_to_requested_limit = (
                int(self.requested_memory)
                - non_kv_cache_memory
                - redundancy_buffer_memory
            )

            msg = (
                f"Free memory on device "
                f"({format_gib(self.init_snapshot.free_memory)}/"
                f"{format_gib(self.init_snapshot.total_memory)} GiB) on startup. "
                f"Desired GPU memory utilization is "
                f"({self.cache_config.resolved_gpu_memory_utilization}, "
                f"{format_gib(self.requested_memory)} GiB). "
                f"Actual usage is {format_gib(self.total_consumed)} "
                f"GiB for consumed memory (weights + non-torch), "
                f"{format_gib(self.peak_activation_memory)} GiB "
                f"for peak activation, and {format_gib(cuda_graph_memory_bytes)} "
                f"GiB for CUDAGraph memory. Replace gpu_memory_utilization "
                f"config with `--kv-cache-memory="
                f"{kv_cache_memory_bytes_to_requested_limit}` "
                f"({format_gib(kv_cache_memory_bytes_to_requested_limit)} GiB) to fit "
                f"into requested memory, or `--kv-cache-memory="
                f"{kv_cache_memory_bytes_to_gpu_limit}` "
                f"({format_gib(kv_cache_memory_bytes_to_gpu_limit)} GiB) to fully "
                f"utilize gpu memory. Current kv cache memory in use is "
                f"{format_gib(self.available_kv_cache_memory_bytes)} GiB. "
                f"A pinned value is checked against a profile that also covers "
                f"attention and allocator overhead, which this estimate does "
                f"not, so the second value can be refused at startup; the "
                f"refusal reports the value that fits."
            )

            logger.info(msg)

            maybe_save_startup_plan(self, kv_cache_memory_bytes_to_requested_limit)

        if not self.model_runner.is_pooling_model:
            # Every PP rank runs an attention-bearing forward here, so lazily
            # built attention state is ready before the sync check below.
            max_num_reqs = min(
                self.scheduler_config.max_num_seqs,
                self.scheduler_config.max_num_batched_tokens,
            )
            # Take the hidden states from a dummy forward pass so they have
            # the LM head's input size (e.g. OPT projects to a smaller size).
            _, sample_hidden_states = self.model_runner._dummy_run(
                num_tokens=max_num_reqs, skip_eplb=True
            )
            if get_pp_group().is_last_rank:
                # Warm up the sampler and keep its max-batch buffers (e.g. the
                # fp32 logits copy) cached after the empty_cache() in
                # capture_model(), so later steps reuse them instead of
                # reserving a new, larger block at each new batch size.
                assert sample_hidden_states is not None
                self.model_runner._dummy_sampler_run(hidden_states=sample_hidden_states)
            del sample_hidden_states

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(
            self.model_config.seed, self.parallel_config.data_parallel_index
        )

        # Eagerly trigger inductor's once-per-process lazy inits during
        # warmup (rather than on a later compile cache-miss at runtime).
        c_config = self.compilation_config
        if c_config.mode != CompilationMode.NONE and c_config.backend == "inductor":
            from vllm.compilation.compiler_interface import (
                trigger_inductor_lazy_init,
            )

            trigger_inductor_lazy_init(self.device)

        if current_platform.is_rocm():
            from vllm._aiter_ops import rocm_aiter_ops

            rocm_aiter_ops.log_untuned_gemm_shapes()

        wait_for_async_model_load(self.model_runner.model)
        startup_timing.dump()

        if self.model_share_engine is not None:
            self.model_share_engine.push_warmup_caches()
            self.model_share_engine.share(self.model_runner.get_model())

        # All warmup is done — start monitoring for unexpected JIT
        # compilations that would cause latency spikes during inference.
        self._maybe_activate_jit_monitor()

        # Unfreeze and run GC (also frees cyclic garbage objects since init_device),
        # then refreeze so that GC won't scan static objects (model weights, KV caches,
        # CUDA graphs) during inference.
        gc.unfreeze()
        freeze_gc_heap()
        maybe_attach_gc_debug_callback()

        # Warmup / first-compile is done — activate the `VLLM_GPU_SYNC_CHECK`
        # gate so subsequent `execute_model` / `sample_tokens` calls enforce it.
        enable_gpu_sync_check()

        num_kv_blocks = None
        if self.cache_config.enable_extensible_kv_cache:
            kv_cache = self.model_runner.extensible_kv_cache
            assert kv_cache is not None
            # Every rank must size the KV cache identically.
            num_kv_blocks = _min_across_ranks(
                measure_kv_cache_blocks(
                    kv_cache,
                    self.vllm_config,
                    self.device,
                    init_free_memory=self.init_free_memory,
                    requested_memory=int(self.requested_memory),
                )
            )

        return CompilationTimes(
            language_model=self.compilation_config.compilation_time,
            encoder=self.compilation_config.encoder_compilation_time,
            num_kv_blocks=num_kv_blocks,
        )

    def _maybe_activate_jit_monitor(self) -> None:
        # When JIT warmup is disabled (e.g. enforce_eager), runtime JIT
        # compilation is expected, so monitoring would only produce noise
        # (or spurious errors in "error" mode).
        if not self.vllm_config.kernel_config.enable_jit_warmup:
            return

        from vllm.utils.jit_monitor import activate as activate_jit_monitor

        activate_jit_monitor(
            mode=self.observability_config.jit_monitor_mode,
            verbose=self.observability_config.jit_monitor_verbose,
        )

    def _get_cudagraph_capture_context(self) -> AbstractContextManager[None]:
        """Let the configured profiler observe CUDA graph capture."""
        if self.profiler is None:
            if not self.model_runner.needs_cudagraph_capture():
                return nullcontext()
            self.profiler = create_graph_capture_profiler(
                self.profiler_config, global_rank=self.rank
            )
            if self.profiler is None:
                return nullcontext()
        return self.profiler.capture_cuda_graphs()

    def reset_mm_cache(self) -> None:
        self.model_runner.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        self.model_runner.reset_encoder_cache()

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_draft_model(self) -> nn.Module | None:
        return self.model_runner.get_draft_model()

    def has_resident_draft_config(self) -> bool:
        spec = self.speculative_config
        return (
            spec is not None
            and spec.draft_model_config is not None
            and not spec.prefill_context_kv_only
        )

    def get_resident_draft_model(self) -> nn.Module | None:
        return self.get_draft_model() if self.has_resident_draft_config() else None

    def supports_draft_weight_updates(self) -> bool:
        engine = self.weight_transfer_engine
        return (
            engine is not None
            and engine.supports_draft_weight_update
            and self.get_resident_draft_model() is not None
        )

    def _set_draft_weight_update_target(self) -> None:
        assert self.weight_transfer_engine is not None

        draft_model = self.get_draft_model()
        if draft_model is None:
            raise RuntimeError(
                "Draft model weight update requested, but no draft model is configured."
            )

        speculative_config = self.speculative_config
        if speculative_config is None or speculative_config.draft_model_config is None:
            raise RuntimeError(
                "Draft model weight update requested, but no draft model "
                "config is configured."
            )

        self.weight_transfer_engine.set_weight_update_target(
            draft_model, speculative_config.draft_model_config
        )

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_runner.get_supported_tasks()

    def get_compilation_match_table(self) -> dict[str, int]:
        from vllm.compilation.passes.vllm_inductor_pass import get_match_table

        return get_match_table()

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        """Get encoder timing stats from model runner."""
        return self.model_runner.get_encoder_timing_stats()

    def annotate_profile(self, scheduler_output):
        # add trace annotation so that we can easily distinguish
        # context/generation request numbers in each iteration.
        # A context request is a request that has not yet generated any tokens
        if not self.profiler:
            return nullcontext()

        self.profiler.step()
        if not self.profiler.should_annotate:
            return nullcontext()

        iteration_details = scheduler_output.iteration_details
        assert iteration_details is not None

        if self.vllm_config.profiler_config.detailed_trace_annotation:
            # Compute roofline-model metrics per request, split by phase
            # (context vs generation). These help estimate compute and
            # memory intensity from the trace.
            #
            # Per-request quantities:
            #   query_len = number of scheduled (new) tokens for this request
            #   seq_len   = total sequence length (computed + scheduled tokens)
            #
            # Aggregated across requests in each phase
            # (ctx_=context, gen_=generation):
            #   seq_len_sum = sum of seq_len   (total KV length)
            #   qq_compute  = sum of query_len*query_len
            #                 (proxy for QK^T compute cost)
            #   qk_compute  = sum of query_len*seq_len
            #                 (proxy for QK^T compute cost for decode and
            #                  chunked prefill)
            #   total_scheduled_tokens = scheduled tokens across all requests
            ctx_seq_len_sum = 0
            ctx_qq_compute = 0
            ctx_qk_compute = 0
            gen_seq_len_sum = 0
            gen_qq_compute = 0
            gen_qk_compute = 0
            total_scheduled_tokens = 0

            # Build a map of req_id -> num_computed_tokens for all requests
            new_req_ids = {
                new_req.req_id for new_req in scheduler_output.scheduled_new_reqs
            }
            num_computed_tokens_ids = {
                new_req.req_id: new_req.num_computed_tokens
                for new_req in scheduler_output.scheduled_new_reqs
            }
            for req_id, num_computed_tokens in zip(
                scheduler_output.scheduled_cached_reqs.req_ids,
                scheduler_output.scheduled_cached_reqs.num_computed_tokens,
            ):
                num_computed_tokens_ids[req_id] = num_computed_tokens

            # Accumulate per-phase metrics
            for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
                query_len = num_tokens
                total_scheduled_tokens += query_len
                seq_len = num_computed_tokens_ids.get(req_id, 0) + query_len
                if (
                    scheduler_output.scheduled_cached_reqs.is_context_phase(req_id)
                    or req_id in new_req_ids
                ):
                    ctx_seq_len_sum += seq_len
                    ctx_qq_compute += query_len * query_len
                    ctx_qk_compute += query_len * seq_len
                else:
                    gen_seq_len_sum += seq_len
                    gen_qq_compute += query_len * query_len
                    gen_qk_compute += query_len * seq_len
            annotation = "".join(
                [
                    "execute_",
                    str(total_scheduled_tokens),
                    "_context_",
                    str(iteration_details.num_ctx_requests),
                    "(sq",
                    str(iteration_details.num_ctx_tokens),
                    "sk",
                    str(ctx_seq_len_sum),
                    "sqsq",
                    str(ctx_qq_compute),
                    "sqsk",
                    str(ctx_qk_compute),
                    ")_generation_",
                    str(iteration_details.num_generation_requests),
                    "(sq",
                    str(iteration_details.num_generation_tokens),
                    "sk",
                    str(gen_seq_len_sum),
                    "sqsq",
                    str(gen_qq_compute),
                    "sqsk",
                    str(gen_qk_compute),
                    ")",
                ]
            )
        else:
            annotation = "".join(
                [
                    "execute_context_",
                    str(iteration_details.num_ctx_requests),
                    "(",
                    str(iteration_details.num_ctx_tokens),
                    ")",
                    "_generation_",
                    str(iteration_details.num_generation_requests),
                    "(",
                    str(iteration_details.num_generation_tokens),
                    ")",
                ]
            )
        return self.profiler.annotate_context_manager(annotation)

    @torch.inference_mode()
    @with_gpu_sync_check
    @finish_iteration_timing
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return self.model_runner.sample_tokens(grammar_output)

    @torch.inference_mode()
    @with_gpu_sync_check
    @start_iteration_timing
    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        # Wait for the previous step's sends so this forward pass cannot
        # overwrite buffers they are still reading.
        if self._pp_transport is not None:
            self._pp_transport.wait_sends()

        intermediate_tensors = None
        forward_pass = scheduler_output.total_num_scheduled_tokens > 0
        if forward_pass and not get_pp_group().is_first_rank:
            assert self._pp_transport is not None
            intermediate_tensors = self._pp_transport.recv(get_pp_group())

        with self.annotate_profile(scheduler_output):
            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )
            if self.model_runner.is_pooling_model and output is None:
                output = self.model_runner.pool()
            if isinstance(
                output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType
            ):
                return output

        assert isinstance(output, IntermediateTensors)
        parallel_config = self.vllm_config.parallel_config
        assert (
            parallel_config.distributed_executor_backend != "external_launcher"
            and not get_pp_group().is_last_rank
        )

        assert self._pp_transport is not None
        self._pp_transport.send(output.tensors, get_pp_group())

        if self.model_runner.is_pooling_model:
            return self.model_runner.pool()
        return None

    def next_kv_transfer_poll_time(self) -> float | None:
        return self.model_runner.kv_connector.next_poll_time()

    def poll_kv_transfers(self) -> None:
        self.model_runner.kv_connector.poll()

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.model_runner.take_draft_token_ids()

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ):
        # Check if profiling is enabled
        if self.profiler_config is None or self.profiler_config.profiler is None:
            raise RuntimeError(
                "Profiling is not enabled. Please set --profiler-config to enable "
                "profiling. Example: "
                "'--profiler-config.profiler=torch --profiler-config.torch_profiler_dir"
                "=YOUR_DIR_PATH_TO_DUMP_TRACE'"
            )

        if is_start:
            validate_profile_prefix(profile_prefix)

            # Generate the trace name by combining prefix with comprehensive rank suffix
            from vllm.distributed.utils import get_worker_rank_suffix

            rank_suffix = get_worker_rank_suffix(global_rank=self.rank)

            # Build the full trace name
            if profile_prefix:
                trace_name = f"{profile_prefix}_{rank_suffix}"
            else:
                trace_name = rank_suffix

            # Create the profiler wrapper only on the first start call
            if self.profiler is None:
                self.profiler = create_worker_profiler(
                    self.profiler_config,
                    worker_name=trace_name,
                    local_rank=self.local_rank,
                    profiler_kwargs=profiler_kwargs,
                )

            self.profiler.set_output_name(trace_name)
            self.profiler.set_profiler_kwargs(profiler_kwargs)
            self.profiler.start(
                delay_iterations=delay_iterations,
                max_iterations=max_iterations,
            )
        else:
            if self.profiler is None:
                logger.warning("Profiler was not started, nothing to stop.")
                return
            try:
                self.profiler.stop()
            finally:
                if self.profiler_config.profiler == "proton" and not (
                    self.profiler.has_cuda_graph_session
                ):
                    # Proton output names are fixed when the wrapper is constructed.
                    # Recreate it so the next profile_prefix is honored.
                    self.profiler = None

    @property
    def randomize_dummy_inputs(self) -> bool:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return (
            envs.VLLM_RANDOMIZE_DP_DUMMY_INPUTS
            and self.parallel_config.data_parallel_size > 1
        )

    @time_dummy_batch  # returns the iteration records that have completed
    def execute_dummy_batch(self) -> None:
        self.model_runner._dummy_run(
            self.model_runner.decode_query_len,
            uniform_decode=True,
            randomize_inputs=self.randomize_dummy_inputs,
            num_active_loras=0,
            allow_skip_drafts=True,
        )

    def probe_forward(self) -> str | None:
        try:
            # Not execute_dummy_batch: its timer drains the iteration records,
            # which only the engine's own dummy batches report.
            self.model_runner._dummy_run(
                self.model_runner.decode_query_len,
                uniform_decode=True,
                num_active_loras=0,
            )
            self.synchronize_device()
        except Exception as e:
            logger.exception("Forward probe failed")
            # The engine keeps serving: undo the dummy run's connector disable.
            self.model_runner.kv_connector.set_disabled(False)
            return repr(e)
        return None

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_runner.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_runner.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_runner.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_runner.pin_lora(lora_id)

    def check_health(self) -> None:
        # worker will always be healthy as long as it's running.
        return

    def save_sharded_state(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> None:
        from vllm.model_executor.model_loader import ShardedStateLoader

        ShardedStateLoader.save_model(
            self.model_runner.model,
            path,
            pattern=pattern,
            max_size=max_size,
        )

    def save_tensorized_model(self, tensorizer_config: "TensorizerConfig") -> None:
        TensorizerLoader.save_model(
            self.get_model(),
            tensorizer_config=tensorizer_config,
            model_config=self.model_config,
        )

    def _check_weight_transfer_engine(self) -> None:
        if self.weight_transfer_engine is None:
            raise RuntimeError(
                "Weight transfer not configured. "
                "Please set weight_transfer_config to enable weight transfer."
            )

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        """Initialize weight transfer mechanism.
        For NCCL backend, this creates a process group with the trainer.

        Args:
            init_info: Dictionary containing backend-specific initialization info

        """
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None
        # Parse dict into backend-specific typed dataclass
        typed_init_info = self.weight_transfer_engine.parse_init_info(init_info)
        self._drop_staging()  # a new trainer session drops the old stage
        self.weight_transfer_engine.init_transfer_engine(typed_init_info)

    def shutdown_weight_transfer_engine(self) -> None:
        """Release a trainer connection without shutting down inference."""
        if self._weight_update_active:
            raise RuntimeError(
                "Cannot release a trainer connection during a weight update"
            )
        self._drop_staging()
        if self.weight_transfer_engine is not None:
            self.weight_transfer_engine.shutdown()

    def stage_weights(self, update_info: dict | list[dict]) -> None:
        """Start the engine's `stage_weights` on a background thread and return.

        It runs while the engine serves; `start_weight_update` waits for it. A
        later call overwrites the earlier staged version.
        """
        self._check_weight_transfer_engine()
        engine = self.weight_transfer_engine
        assert engine is not None
        if self._weight_update_active:
            raise RuntimeError(
                "stage_weights cannot be called during a weight update; call it "
                "before start_weight_update"
            )
        typed_update_info = engine.parse_update_info(
            self._local_update_info(update_info)
        )
        if not engine.supports_staging:
            return
        if self._staging_executor is None:
            device_index = self.device.index if self.device is not None else None

            def init_thread() -> None:
                # The CUDA device is per thread.
                if device_index is not None:
                    torch.accelerator.set_device_index(device_index)
                mark_staging_thread()

            self._staging_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="vllm-stage-weights",
                initializer=init_thread,
            )
        self._staging_future = self._staging_executor.submit(
            engine.stage_weights, typed_update_info
        )

    def staging_status(self) -> tuple[bool, str | None]:
        """(done, error) of the last `stage_weights`.

        Returns the error instead of raising it: a per-rank RPC error would
        leave the other ranks' replies unread.
        """
        future = self._staging_future
        if future is None:
            return True, None
        if not future.done():
            return False, None
        error = future.exception()
        return True, None if error is None else repr(error)

    def _drop_staging(self) -> None:
        """Wait for staging in flight and drop it.

        Logs a failed stage instead of raising: the frontends raise it before
        any rank starts, and a raise here would split the ranks.
        """
        if (future := self._staging_future) is None:
            return
        self._staging_future = None
        if (error := future.exception()) is not None:
            logger.warning("stage_weights failed; applying unstaged: %r", error)

    def has_incomplete_weight_update(self) -> bool:
        return bool(self._weight_update_states)

    def get_weight_update_state(self) -> str:
        return WeightUpdateState.worst(self._weight_update_states.values()).value

    def start_weight_update(self) -> None:
        """Start a weight update session, restarting if one is already active.

        Delegates preparation to the configured weight transfer engine.
        """
        with set_current_vllm_config(self.vllm_config):
            self._start_weight_update()

    def start_draft_weight_update(self) -> None:
        """Like start_weight_update, but retargets the engine at the speculative
        draft model for this session.
        """
        with set_current_vllm_config(self.vllm_config):
            self._start_weight_update(is_draft=True)

    def _start_weight_update(self, is_draft: bool = False) -> None:
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None
        self._drop_staging()

        if is_draft and not self.weight_transfer_engine.supports_draft_weight_update:
            raise RuntimeError(
                f"{type(self.weight_transfer_engine).__name__} does not support "
                "draft model weight updates."
            )
        speculative_config = self.vllm_config.speculative_config
        if (
            is_draft
            and speculative_config is not None
            and speculative_config.prefill_context_kv_only
        ):
            raise RuntimeError(
                "Draft model weight updates are not supported with "
                "prefill_context_kv_only, which frees draft weights."
            )

        if self._weight_update_active:
            self._end_weight_update(refresh=False)

        draft_model = self.get_draft_model() if is_draft else None
        try:
            if is_draft:
                self._set_draft_weight_update_target()
            if draft_model is not None:
                # Load through the unquantized target head, as without
                # draft_lm_head_quantization; finish re-derives the copies.
                share_source_lm_heads(draft_model)
            # Starting may already move weights; only a successful finish
            # restores them.
            self._weight_update_states[is_draft] = WeightUpdateState.INCOMPLETE
            self.weight_transfer_engine.start_weight_update()
        except BaseException:
            if is_draft in self._weight_update_states:
                self._weight_update_states[is_draft] = WeightUpdateState.POISONED
            self.weight_transfer_engine.reset_weight_update_target()
            if draft_model is not None:
                restore_quantized_lm_heads(draft_model, refresh=False)
            raise
        # Engines may receive kernel-format weights, needing no room; so warn
        # rather than fail when short.
        self._weight_update_kv_cache_loan.enter_context(
            kv_cache_lent_for_weight_update(
                getattr(self.model_runner, "extensible_kv_cache", None),
                draft_model or self.model_runner.get_model(),
                reclaimable=self._kv_cache_reclaimable,
                fail_if_short=False,
            )
        )
        self._weight_update_active = True
        self._weight_update_is_draft = is_draft

    def update_weights(self, update_info: dict | list[dict]) -> None:
        """Receive one weight update chunk from the trainer.

        start_weight_update must be called before update_weights and
        finish_weight_update must be called after all chunks have been sent.
        Every chunk loads into whichever model the session's start_weight_update
        / start_draft_weight_update call selected.

        Args:
            update_info: Backend-specific update info, or a list indexed by
                global worker rank across data parallel replicas.

        """
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None

        if not self._weight_update_active:
            raise RuntimeError(
                "start_weight_update must be called before update_weights."
            )

        with set_current_vllm_config(self.vllm_config):
            try:
                self.weight_transfer_engine.update_weights(
                    self._local_update_info(update_info)
                )
            except BaseException:
                self._end_weight_update(refresh=False)
                raise

    def _local_update_info(self, update_info: dict | list[dict]) -> dict:
        """This worker's entry of a list indexed by global worker rank."""
        if not isinstance(update_info, list):
            return update_info
        parallel_config = self.vllm_config.parallel_config
        return update_info[
            parallel_config.data_parallel_index * parallel_config.world_size + self.rank
        ]

    def _end_weight_update(self, refresh: bool) -> None:
        assert self.weight_transfer_engine is not None
        self._weight_update_active = False
        if not refresh:
            self._weight_update_states[self._weight_update_is_draft] = (
                WeightUpdateState.POISONED
            )
        self._weight_update_kv_cache_loan.close()
        self.weight_transfer_engine.reset_weight_update_target()
        if self._weight_update_is_draft and (
            (draft_model := self.get_draft_model()) is not None
        ):
            restore_quantized_lm_heads(draft_model, refresh=refresh)

    def finish_weight_update(self) -> None:
        """Finish the current weight update session."""
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None

        if not self._weight_update_active:
            raise RuntimeError(
                "finish_weight_update called without a matching start_weight_update."
            )

        with set_current_vllm_config(self.vllm_config):
            try:
                self.weight_transfer_engine.finish_weight_update()
                self._end_weight_update(refresh=True)
                # Weight transfer bypasses GPUModelRunner.reload_weights().
                if not self._weight_update_is_draft:
                    self.model_runner.on_target_weights_replaced()
            except BaseException:
                if self._weight_update_active:
                    self._end_weight_update(refresh=False)
                else:
                    self._weight_update_states[self._weight_update_is_draft] = (
                        WeightUpdateState.POISONED
                    )
                raise
            self._weight_update_states.pop(self._weight_update_is_draft, None)

    def shutdown(self) -> None:
        if (model_runner := getattr(self, "model_runner", None)) is not None and (
            eplb_state := getattr(model_runner, "eplb_state", None)
        ) is not None:
            eplb_state.stop_async_loop()

        gc.unfreeze()

        # has_kv_transfer_group can be None during interpreter shutdown.
        if ensure_kv_transfer_shutdown is not None:
            ensure_kv_transfer_shutdown()
        if ensure_ec_transfer_shutdown is not None:
            ensure_ec_transfer_shutdown()
        if self.profiler is not None:
            self.profiler.shutdown()

        if staging_executor := getattr(self, "_staging_executor", None):
            staging_executor.shutdown(wait=False, cancel_futures=True)
        if weight_transfer_engine := getattr(self, "weight_transfer_engine", None):
            weight_transfer_engine.shutdown()

        if model_share_engine := getattr(self, "model_share_engine", None):
            model_share_engine.shutdown()
            self.model_share_engine = None

        self.elastic_ep_executor.shutdown()

        # Release GPU resources held by the model runner so that memory
        # can be reclaimed when running in-process
        if model_runner := getattr(self, "model_runner", None):
            model = getattr(model_runner, "model", None)
            abort_async_model_load(model)
            unbind_model_loader(model)
            model_runner.shutdown()

        # Finish communicator retirement before distributed shutdown. Release
        # model-runner graphs first because live graphs can block NCCL abort.
        if (worker_sentinel := getattr(self, "worker_sentinel", None)) is not None:
            worker_sentinel.shutdown()

        # Release kept-alive cumem pools while the pluggable allocator wrappers
        # and callbacks are still alive, so MemPool teardown is not deferred to
        # interpreter finalization (pytorch/pytorch#145168).
        if current_platform.is_cuda_alike():
            from vllm.device_allocator.cumem import CuMemAllocator

            if CuMemAllocator.instance is not None:
                CuMemAllocator.instance.release_pools()

    def elastic_ep_execute(self, execute_method: str, *args, **kwargs):
        return self.elastic_ep_executor.execute(execute_method, *args, **kwargs)


def init_worker_distributed_environment(
    vllm_config: VllmConfig,
    rank: int,
    distributed_init_method: str | None = None,
    local_rank: int = -1,
    backend: str = "nccl",
) -> None:
    """Initialize the distributed environment."""
    parallel_config = vllm_config.parallel_config
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    init_batch_invariance()
    override_envs_for_eplb(
        parallel_config,
        moe_backend=getattr(vllm_config.kernel_config, "moe_backend", None),
    )
    set_custom_all_reduce(not parallel_config.disable_custom_all_reduce)
    if (
        parallel_config.dcp_comm_backend == "flashinfer_a2a_fused"
        and parallel_config.decode_context_parallel_size > 1
    ):
        # FlashInfer's DCP workspace needs this process-wide backend, which
        # must be selected before any communicator allocates.
        from vllm.distributed.device_communicators.symm_mem import (
            select_nccl_symm_mem_backend,
        )

        select_nccl_symm_mem_backend()

    init_method = distributed_init_method or "env://"

    timeout = None
    if parallel_config.distributed_timeout_seconds is not None:
        timeout = timedelta(seconds=parallel_config.distributed_timeout_seconds)

    init_distributed_environment(
        parallel_config.world_size,
        rank,
        init_method,
        local_rank,
        backend,
        timeout,
    )

    ensure_model_parallel_initialized(
        parallel_config.tensor_parallel_size,
        parallel_config.pipeline_parallel_size,
        parallel_config.prefill_context_parallel_size,
        parallel_config.max_dcp_size,
    )

    # Init ec connector here before KV caches init
    # NOTE: We do not init KV caches for Encoder-only instance in EPD disagg mode
    ensure_ec_transfer_initialized(vllm_config)
