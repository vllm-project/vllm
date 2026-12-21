# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

import torch
import torch.nn as nn

import vllm.ir
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.multimodal.cache import worker_receiver_cache_from_config
from vllm.tracing import instrument
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.utils.system_utils import update_environment_variables
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    record_kv_cache_layout,
)
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.connector import (
        AuxOutputConnectorMetadata,
    )
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
else:
    AuxOutputConnectorMetadata = object
    SchedulerOutput = object
    GrammarOutput = object
    AsyncModelRunnerOutput = object
    ModelRunnerOutput = object

logger = init_logger(__name__)

_R = TypeVar("_R")

_CUDA_GRAPH_CAPTURE_START_HOOKS = (
    "before_cuda_graph_capture",
    "before_cudagraph_capture",
    "on_cuda_graph_capture_start",
    "on_cuda_graph_capture_begin",
    "on_cudagraph_capture_start",
    "on_cudagraph_capture_begin",
    "pre_cuda_graph_capture",
    "start_cuda_graph_capture",
)
_CUDA_GRAPH_CAPTURE_END_HOOKS = (
    "after_cuda_graph_capture",
    "after_cudagraph_capture",
    "on_cuda_graph_capture_end",
    "on_cuda_graph_capture_finish",
    "on_cuda_graph_capture_done",
    "on_cudagraph_capture_end",
    "on_cudagraph_capture_finish",
    "on_cudagraph_capture_done",
    "post_cuda_graph_capture",
    "post_cudagraph_capture",
    "end_cuda_graph_capture",
    "finish_cuda_graph_capture",
)
_CAPTURE_HOOK_DEPTH_ATTR = "_worker_extension_capture_hook_depth"


def _find_capture_hook(
    target: Any, names: tuple[str, ...]
) -> Callable[..., Any] | None:
    for name in names:
        hook = getattr(target, name, None)
        if callable(hook):
            return hook
    return None


@contextmanager
def worker_extension_cuda_graph_capture_hooks(
    worker: Any, extension_cls: type | None = None
):
    """Let worker extensions pause CUDA work around graph capture."""
    if getattr(worker, _CAPTURE_HOOK_DEPTH_ATTR, 0) > 0:
        yield
        return

    target = extension_cls if extension_cls is not None else worker
    start = _find_capture_hook(target, _CUDA_GRAPH_CAPTURE_START_HOOKS)
    end = _find_capture_hook(target, _CUDA_GRAPH_CAPTURE_END_HOOKS)

    def invoke(hook: Callable[..., Any]) -> None:
        if extension_cls is not None:
            hook(worker)
        else:
            hook()

    setattr(worker, _CAPTURE_HOOK_DEPTH_ATTR, 1)
    started = False
    try:
        if start is not None:
            invoke(start)
        started = True
        yield
    finally:
        try:
            if started and end is not None:
                invoke(end)
        finally:
            setattr(worker, _CAPTURE_HOOK_DEPTH_ATTR, 0)


class CompilationTimes(NamedTuple):
    language_model: float
    encoder: float
    num_kv_blocks: int | None = None
    """KV cache blocks that fit in the memory measured after warmup, reported
    by workers with an extensible KV cache."""


class WorkerBase:
    """Worker interface that allows vLLM to cleanly separate implementations for
    different hardware. Also abstracts control plane communication, e.g., to
    communicate request metadata to other workers.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        """Initialize common worker components.

        Args:
            vllm_config: Complete vLLM configuration
            local_rank: Local device index
            rank: Global rank in distributed setup
            distributed_init_method: Distributed initialization method
            is_driver_worker: Whether this worker handles driver
                responsibilities

        """
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.device_config = vllm_config.device_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self.compilation_config = vllm_config.compilation_config

        from vllm.platforms import current_platform

        self.current_platform = current_platform

        self.parallel_config.rank = rank
        self.local_rank = local_rank
        self.rank = rank
        self.distributed_init_method = distributed_init_method
        self.is_driver_worker = is_driver_worker

        # Device and model state
        self.device: torch.device | None = None
        self.model_runner: nn.Module | None = None

        # Set after the initial CUDA graph capture phase finishes.
        self.cuda_graph_capture_done = threading.Event()

        # IR op priority and torch-wrap state are constant for the worker's
        # lifetime.
        vllm_config.kernel_config.ir_op_priority.set_default()
        vllm.ir.set_default_torch_wrap(
            vllm_config.compilation_config.ir_enable_torch_wrap
        )

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """Get specifications for KV cache implementation."""
        raise NotImplementedError

    def set_mamba_block_size(self, mamba_block_size: int) -> None:
        """Assign the Mamba block size resolved by the core."""
        self.vllm_config.cache_config.mamba_block_size = mamba_block_size

    def get_supported_kv_cache_layouts(self) -> list[str]:
        """Layout names every attention backend supports, most preferred first."""
        backends = get_current_attn_backends(self.vllm_config)
        return [layout.name for layout in get_supported_kv_cache_layouts(backends)]

    def set_kv_cache_layout(
        self, kv_cache_layout: str, cp_kv_cache_interleave_size: int
    ) -> None:
        """Assign the KV cache layout and CP interleave size resolved by the core."""
        record_kv_cache_layout(self.vllm_config.cache_config, kv_cache_layout)
        self.vllm_config.parallel_config.cp_kv_cache_interleave_size = (
            cp_kv_cache_interleave_size
        )

    def wait_for_cuda_graph_capture(self) -> None:
        """Block until the initial CUDA graph capture phase has completed."""
        self.cuda_graph_capture_done.wait()

    def compile_or_warm_up_model(self) -> CompilationTimes:
        """Prepare model for execution through compilation/warmup.

        Returns:
            Compilation times (language_model, encoder) in seconds, and the
            measured KV cache size for an extensible KV cache.

        """
        raise NotImplementedError

    def extensible_kv_cache_unsupported_reason(self) -> str | None:
        """Why this worker cannot back an extensible KV cache, or None."""
        return f"{type(self).__name__} does not support the extensible KV cache"

    def disable_extensible_kv_cache(self) -> None:
        self.vllm_config.cache_config.enable_extensible_kv_cache = False

    def extend_kv_cache(self, num_blocks: int) -> None:
        """Commit the final size of an extensible KV cache."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support the extensible KV cache."
        )

    def check_health(self) -> None:
        """Basic health check (override for device-specific checks)."""
        return

    def next_kv_transfer_poll_time(self) -> float | None:
        """When `poll_kv_transfers()` is next due between RPCs
        (`time.monotonic()`), or None if it isn't needed."""
        return None

    def poll_kv_transfers(self) -> None:
        """Collect finished KV transfers for the next model output."""
        return

    def probe_forward(self) -> str | None:
        """Readiness probe for `/health_generate`: run a dummy forward pass and
        wait for it to complete on the device.

        Returns:
            None if the probe passed, else the error. Errors are returned, not
            raised, so the executor reads every worker's reply and its reply
            queues stay in step.

        """
        return f"{type(self).__name__} does not implement probe_forward"

    def notify_kv_cache_ready(self) -> None:
        """Finish startup device work before notifying the worker connector."""
        if has_kv_transfer_group():
            self.synchronize_device()
            get_kv_transfer_group().on_kv_cache_ready()

    def synchronize_device(self) -> None:
        """Block until in-flight device work completes; backends outside
        `torch.accelerator` must override with their own wait."""
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()

    def init_device(self) -> None:
        """Initialize device state, such as loading the model or other on-device
        memory allocations.
        """
        raise NotImplementedError

    def reset_mm_cache(self) -> None:
        reset_fn = getattr(self.model_runner, "reset_mm_cache", None)
        if callable(reset_fn):
            reset_fn()

    def flush_aux_output(self, metadata: AuxOutputConnectorMetadata) -> None:
        connector = getattr(self.model_runner, "aux_output_connector", None)
        if connector is not None:
            connector.begin_step(metadata)

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        release_fn = getattr(
            self.model_runner, "release_late_interaction_query_cache", None
        )
        if callable(release_fn):
            release_fn(query_keys)

    def get_model(self) -> nn.Module:
        raise NotImplementedError

    def supports_draft_weight_updates(self) -> bool:
        """Whether this worker can update its configured speculative model."""
        return False

    def has_incomplete_weight_update(self) -> bool:
        """Whether a weight update started and has not finished successfully,
        so the model weights may be incomplete."""
        return False

    def apply_model(self, fn: Callable[[nn.Module], _R]) -> _R:
        """Apply a function on the model inside this worker."""
        return fn(self.get_model())

    def get_model_inspection(self) -> str:
        """Return a transformers-style hierarchical view of the model."""
        from vllm.model_inspection import format_model_inspection

        return format_model_inspection(self.get_model())

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Load model onto target device."""
        raise NotImplementedError

    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        """If this method returns None, sample_tokens should be called immediately after
        to obtain the ModelRunnerOutput.

        Note that this design may be changed in future if/when structured outputs
        parallelism is re-architected.
        """
        raise NotImplementedError

    def sample_tokens(
        self, grammar_output: GrammarOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        """Should be called immediately after execute_model iff it returned None."""
        raise NotImplementedError

    def add_lora(self, lora_request: LoRARequest) -> bool:
        raise NotImplementedError

    def remove_lora(self, lora_id: int) -> bool:
        raise NotImplementedError

    def pin_lora(self, lora_id: int) -> bool:
        raise NotImplementedError

    def list_loras(self) -> set[int]:
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size from model configuration."""
        return self.model_config.get_vocab_size()

    def shutdown(self) -> None:
        """Clean up resources held by the worker."""
        return


class WorkerWrapperBase:
    """This class represents one process in an executor/engine. It is responsible
    for lazily initializing the worker and handling the worker's lifecycle.
    We first instantiate the WorkerWrapper, which remembers the worker module
    and class name. Then, when we call `update_environment_variables`, and the
    real initialization happens in `init_worker`.
    """

    def __init__(
        self,
        rpc_rank: int = 0,
        global_rank: int | None = None,
    ) -> None:
        """Initialize the worker wrapper with the given vllm_config and rpc_rank.
        Note: rpc_rank is the rank of the worker in the executor. In most cases,
        it is also the rank of the worker in the distributed group. However,
        when multiple executors work together, they can be different.
        e.g. in the case of SPMD-style offline inference with TP=2,
        users can launch 2 engines/executors, each with only 1 worker.
        All workers have rpc_rank=0, but they have different ranks in the TP
        group.
        """
        self.rpc_rank: int = rpc_rank
        self.global_rank: int = self.rpc_rank if global_rank is None else global_rank

        # Initialized after init_worker is called
        self.worker: WorkerBase
        self.vllm_config: VllmConfig
        self._worker_extension_cls: type | None = None

    def shutdown(self) -> None:
        if self.worker is not None:
            hook = getattr(self._worker_extension_cls, "destroy_worker_extension", None)
            if callable(hook):
                try:
                    hook(self.worker)
                except Exception:
                    # Don't raise: callers still need to run their own teardown.
                    logger.exception("Worker extension destroy hook failed.")
            self.worker.shutdown()

    def update_environment_variables(
        self,
        envs_list: list[dict[str, str]],
    ) -> None:
        envs = envs_list[self.rpc_rank]
        update_environment_variables(envs)

    @instrument(span_name="Worker init")
    def init_worker(self, all_kwargs: list[dict[str, Any]]) -> None:
        """Here we inject some common logic before initializing the worker.
        Arguments are passed to the worker class constructor.
        """
        kwargs = all_kwargs[self.rpc_rank]

        vllm_config: VllmConfig | None = kwargs.get("vllm_config")
        assert vllm_config is not None, (
            "vllm_config is required to initialize the worker"
        )
        self.vllm_config = vllm_config

        vllm_config.enable_trace_function_call_for_thread()

        from vllm.plugins import load_general_plugins

        load_general_plugins()

        # Let the platform replace core Triton kernels before any worker or
        # model code can launch them.
        from vllm.platforms import current_platform

        current_platform.register_triton_kernel_overrides()

        parallel_config = vllm_config.parallel_config
        if isinstance(parallel_config.worker_cls, str):
            worker_class: type[WorkerBase] = resolve_obj_by_qualname(
                parallel_config.worker_cls
            )
        else:
            raise ValueError(
                "passing worker_cls is no longer supported. "
                "Please pass keep the class in a separate module "
                "and pass the qualified name of the class as a string."
            )

        worker_extension_cls: type | None = None
        if parallel_config.worker_extension_cls:
            worker_extension_cls = resolve_obj_by_qualname(
                parallel_config.worker_extension_cls
            )
            extended_calls = []
            if worker_extension_cls not in worker_class.__bases__:
                # check any conflicts between worker and worker_extension_cls
                for attr in dir(worker_extension_cls):
                    if attr.startswith("__"):
                        continue
                    assert not hasattr(worker_class, attr), (
                        f"Worker class {worker_class} already has an attribute"
                        f" {attr}, which conflicts with the worker"
                        f" extension class {worker_extension_cls}."
                    )
                    if callable(getattr(worker_extension_cls, attr)):
                        extended_calls.append(attr)
                # dynamically inherit the worker extension class
                worker_class.__bases__ = worker_class.__bases__ + (
                    worker_extension_cls,
                )
                logger.info(
                    "Injected %s into %s for extended collective_rpc calls %s",
                    worker_extension_cls,
                    worker_class,
                    extended_calls,
                )

        assigned_physical_gpu_ids = kwargs.pop("assigned_physical_gpu_ids", None)
        if assigned_physical_gpu_ids is not None:
            vllm_config.parallel_config.assigned_physical_gpu_ids = (
                assigned_physical_gpu_ids
            )

        shared_worker_lock = kwargs.pop("shared_worker_lock", None)
        self.mm_receiver_cache = worker_receiver_cache_from_config(
            vllm_config,
            shared_worker_lock,
        )

        with set_current_vllm_config(self.vllm_config):
            # To make vLLM config available during worker initialization
            self.worker = worker_class(**kwargs)
            self._worker_extension_cls = worker_extension_cls

    def initialize_from_config(self, kv_cache_configs: list[Any]) -> None:
        kv_cache_config = kv_cache_configs[self.global_rank]
        assert self.vllm_config is not None
        with set_current_vllm_config(self.vllm_config):
            self.worker.initialize_from_config(kv_cache_config)

    def determine_available_memory(self) -> int:
        with worker_extension_cuda_graph_capture_hooks(
            self.worker, self._worker_extension_cls
        ):
            return self.worker.determine_available_memory()

    def compile_or_warm_up_model(self) -> CompilationTimes:
        with worker_extension_cuda_graph_capture_hooks(
            self.worker, self._worker_extension_cls
        ):
            return self.worker.compile_or_warm_up_model()

    def extend_kv_cache(self, num_blocks: int) -> None:
        # The KV connector created here reads the current config.
        assert self.vllm_config is not None
        with set_current_vllm_config(self.vllm_config):
            self.worker.extend_kv_cache(num_blocks)

    def init_device(self):
        assert self.vllm_config is not None
        with set_current_vllm_config(self.vllm_config):
            # To make vLLM config available during device initialization
            self.worker.init_device()
            hook = getattr(self._worker_extension_cls, "init_worker_extension", None)
            if callable(hook):
                hook(self.worker)

    def __getattr__(self, attr: str):
        return getattr(self.worker, attr)

    def _apply_mm_cache(self, scheduler_output: SchedulerOutput) -> None:
        mm_cache = self.mm_receiver_cache
        if mm_cache is None:
            return

        for req_data in scheduler_output.scheduled_new_reqs:
            req_data.mm_features = mm_cache.get_and_update_features(
                req_data.mm_features
            )

    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self._apply_mm_cache(scheduler_output)

        return self.worker.execute_model(scheduler_output)

    def reset_mm_cache(self) -> None:
        mm_receiver_cache = self.mm_receiver_cache
        if mm_receiver_cache is not None:
            mm_receiver_cache.clear_cache()

        self.worker.reset_mm_cache()
