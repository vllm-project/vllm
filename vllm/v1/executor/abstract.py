# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future
from functools import cached_property
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.ec_transfer.ec_connector.utils import ECOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
)
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.tasks import SupportedTask
from vllm.tracing import instrument
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.engine import ReconfigureDistributedRequest
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.metrics.stats import SchedulerIterationDetails
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase

logger = init_logger(__name__)

_R = TypeVar("_R")

# Memory-pool tags managed by sleep/wake_up/discard.
SLEEP_TAGS = frozenset(("weights", "kv_cache"))

FailureCallback = Callable[[], None]


def _check_worker_profile_kwargs(worker_cls: str, kwargs: dict[str, int]) -> None:
    """Raise if the worker's `profile` cannot accept the given overrides."""
    params = inspect.signature(resolve_obj_by_qualname(worker_cls).profile).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    if unsupported := [name for name in kwargs if name not in params]:
        raise ValueError(
            f"Worker class {worker_cls} does not support per-session profiling "
            f"overrides: {', '.join(unsupported)}"
        )


class Executor(ABC):
    """Abstract base class for vLLM executors.

    An executor is responsible for executing the model on one device,
    or it can be a distributed executor that can execute the model on multiple devices.
    """

    uses_ray: bool = False  # whether the executor uses Ray for orchestration.
    supports_pp: bool = False  # whether the executor supports PP
    is_failed: bool = False
    _lifecycle_rpc_timeout: float | None = None

    @staticmethod
    def get_class(vllm_config: VllmConfig) -> type["Executor"]:
        executor_class: type[Executor]
        parallel_config = vllm_config.parallel_config
        distributed_executor_backend = parallel_config.distributed_executor_backend
        # distributed_executor_backend must be set in VllmConfig.__post_init__
        if isinstance(distributed_executor_backend, type):
            if not issubclass(distributed_executor_backend, Executor):
                raise TypeError(
                    "distributed_executor_backend must be a subclass of "
                    f"Executor. Got {distributed_executor_backend}."
                )
            executor_class = distributed_executor_backend
        elif distributed_executor_backend == "ray":
            from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

            executor_class = RayExecutorV2
        elif distributed_executor_backend == "mp":
            from vllm.v1.executor.multiproc_executor import MultiprocExecutor

            executor_class = MultiprocExecutor
        elif distributed_executor_backend == "uni":
            from vllm.v1.executor.uniproc_executor import UniProcExecutor

            executor_class = UniProcExecutor
        elif distributed_executor_backend == "external_launcher":
            # TODO: make v1 scheduling deterministic
            # to support external launcher
            executor_class = ExecutorWithExternalLauncher
        elif isinstance(distributed_executor_backend, str):
            executor_class = resolve_obj_by_qualname(distributed_executor_backend)
            if not issubclass(executor_class, Executor):
                raise TypeError(
                    "distributed_executor_backend must be a subclass of "
                    f"Executor. Got {executor_class}."
                )
        else:
            raise ValueError(
                f"Unknown distributed executor backend: {distributed_executor_backend}"
            )
        return executor_class

    @instrument(span_name="Executor init")
    def __init__(
        self,
        vllm_config: VllmConfig,
    ) -> None:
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
        self._failure_lock = Lock()
        self.failure_callback: FailureCallback | None = None
        self._init_executor()
        self.sleeping_tags: set[str] = set()
        self.kv_output_aggregator: KVOutputAggregator | None = None
        self.ec_output_aggregator: ECOutputAggregator | None = None

    @abstractmethod
    def _init_executor(self) -> None:
        raise NotImplementedError

    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        """Initialize the KV caches on the underlying workers."""
        self.collective_rpc("initialize_from_config", args=(kv_cache_configs,))

    def compile_or_warm_up_model(self) -> list[CompilationTimes]:
        """Compile/warm up the model and capture cudagraphs on workers."""
        compilation_times: list[CompilationTimes] = self.collective_rpc(
            "compile_or_warm_up_model"
        )
        # Propagate compilation time from workers back to the main process.
        # With TP>1, compilation happens in worker processes, so the main
        # process config is never updated. Use max across workers since they
        # compile in parallel.
        if compilation_times:
            self.vllm_config.compilation_config.compilation_time = max(
                t.language_model for t in compilation_times
            )
            self.vllm_config.compilation_config.encoder_compilation_time = max(
                t.encoder for t in compilation_times
            )
        return compilation_times

    def extensible_kv_cache_unsupported_reason(
        self, layer_configs: list[dict[str, KVCacheLayerConfig]]
    ) -> str | None:
        """Why the extensible KV cache cannot be used on some worker, if so."""
        if not any(layer_configs):
            return "the model has no KV cache"
        unsupported: list[str | None] = self.collective_rpc(
            "extensible_kv_cache_unsupported_reason"
        )
        return next((r for r in unsupported if r), None)

    def disable_extensible_kv_cache(self, reason: str) -> None:
        """Turn the extensible KV cache off here and on every worker."""
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if (
            kv_transfer_config is not None
            and KVCacheAccess.EXPORTS_FD in kv_transfer_config.kv_cache_access()
        ):
            raise RuntimeError(
                "A KV connector (e.g. LMCacheMPConnector with "
                "lmcache.mp.use_vmm_api) imports the KV cache through POSIX file "
                f"descriptors, which needs the extensible KV cache, but {reason}."
            )
        logger.warning(
            "Disabling the extensible KV cache: %s. The KV cache will be sized "
            "from profiling estimates instead of measured memory.",
            reason,
        )
        self.vllm_config.cache_config.enable_extensible_kv_cache = False
        self.collective_rpc("disable_extensible_kv_cache")

    def extend_kv_cache(self, num_blocks: int) -> None:
        """Commit the final size of an extensible KV cache on the workers."""
        self.collective_rpc("extend_kv_cache", args=(num_blocks,))

    def register_failure_callback(self, callback: FailureCallback):
        """Register a function to be called if the executor enters a permanent
        failed state.
        """
        with self._failure_lock:
            if not self.is_failed:
                self.failure_callback = callback
                return
        callback()

    def raise_if_failed(self) -> None:
        if self.is_failed:
            raise RuntimeError("Executor failed and must be restarted.")

    def _stop_failed(self) -> None:
        with self._failure_lock:
            if self.is_failed:
                return
            self.is_failed = True
            callback, self.failure_callback = self.failure_callback, None
        try:
            self._shutdown_on_failure()
        except Exception:
            logger.exception("Failed to shut down the executor after a worker failure")
        finally:
            if callback is not None:
                callback()

    def _shutdown_on_failure(self) -> None:
        """Stop workers owned by the executor before notifying the engine."""

    def _on_lifecycle_validation_rpc_error(self) -> None:
        """Handle a validation RPC that could not collect all worker replies."""

    def determine_available_memory(self) -> list[int]:  # in bytes
        return self.collective_rpc("determine_available_memory")

    def get_kv_cache_layer_configs(self) -> list[dict[str, KVCacheLayerConfig]]:
        return self.collective_rpc("get_kv_cache_layer_configs")

    def set_mamba_block_size(self, mamba_block_size: int) -> None:
        """Publish the Mamba block size resolved for the whole model."""
        self.collective_rpc("set_mamba_block_size", args=(mamba_block_size,))

    def get_supported_kv_cache_layouts(self) -> list[list[str]]:
        """Layouts each worker's backends support, most preferred first."""
        return self.collective_rpc("get_supported_kv_cache_layouts")

    def set_kv_cache_layout(
        self, layout_name: str, cp_kv_cache_interleave_size: int
    ) -> None:
        """Publish the resolved KV cache layout and CP interleave size."""
        self.collective_rpc(
            "set_kv_cache_layout", args=(layout_name, cp_kv_cache_interleave_size)
        )

    @overload
    def collective_rpc(
        self,
        method: str | Callable[[WorkerBase], _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: Literal[False] = False,
    ) -> list[_R]:
        pass

    @overload
    def collective_rpc(
        self,
        method: str | Callable[[WorkerBase], _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: Literal[True] = True,
    ) -> Future[list[_R]]:
        pass

    @abstractmethod
    def collective_rpc(
        self,
        method: str | Callable[[WorkerBase], _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
    ) -> list[_R] | Future[list[_R]]:
        """Execute an RPC call on all workers.

        Args:
            method: Name of the worker method to execute, or a callable that
                is serialized and sent to all workers to execute.

                If the method is a callable, it should accept an additional
                `self` argument, in addition to the arguments passed in `args`
                and `kwargs`. The `self` argument will be the worker object.
            timeout: Maximum time in seconds to wait for execution. Raises a
                [`TimeoutError`][] on timeout. `None` means wait indefinitely.
            args: Positional arguments to pass to the worker method.
            kwargs: Keyword arguments to pass to the worker method.
            non_block: If `True`, returns a list of Futures instead of waiting
                for the results.

        Returns:
            A list containing the results from each worker.

        Note:
            It is recommended to use this API to only pass control messages,
            and set up data-plane communication to pass data.

        """
        raise NotImplementedError

    def get_kv_connector_handshake_metadata(
        self,
    ) -> list[dict[tuple[int, int], KVConnectorHandshakeMetadata]]:
        return self.collective_rpc("get_kv_connector_handshake_metadata")

    @overload
    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: Literal[False] = False
    ) -> ModelRunnerOutput | None:
        pass

    @overload
    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: Literal[True] = True
    ) -> Future[ModelRunnerOutput | None]:
        pass

    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        output = self.collective_rpc(  # type: ignore[call-overload]
            "execute_model", args=(scheduler_output,), non_block=non_block
        )
        return output[0]

    @overload
    def sample_tokens(
        self, grammar_output: GrammarOutput | None, non_block: Literal[False] = False
    ) -> ModelRunnerOutput:
        pass

    @overload
    def sample_tokens(
        self, grammar_output: GrammarOutput | None, non_block: Literal[True] = True
    ) -> Future[ModelRunnerOutput]:
        pass

    def sample_tokens(
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        output = self.collective_rpc(  # type: ignore[call-overload]
            "sample_tokens", args=(grammar_output,), non_block=non_block
        )
        return output[0]

    def execute_dummy_batch(self) -> list[SchedulerIterationDetails] | None:
        """Returns the iteration records the output worker has completed."""
        return self.collective_rpc("execute_dummy_batch")[0]

    def probe_forward(self) -> None:
        # Unlike execute_dummy_batch, wait for every rank: PP stages other
        # than the output rank fail independently.
        errors: list[str | None] = self.collective_rpc(
            "probe_forward", timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        )
        for rank, error in enumerate(errors):
            if error is not None:
                raise RuntimeError(f"Forward probe failed on worker {rank}: {error}")

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        output: list[DraftTokenIds] = self.collective_rpc("take_draft_token_ids")
        return output[0]

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ):
        kwargs: dict[str, Any] = {}
        if delay_iterations is not None:
            kwargs["delay_iterations"] = delay_iterations
        if max_iterations is not None:
            kwargs["max_iterations"] = max_iterations
        if profiler_kwargs is not None:
            kwargs["profiler_kwargs"] = profiler_kwargs
        if kwargs:
            # Reject before dispatch: a failing collective_rpc may leave
            # unread worker replies queued.
            _check_worker_profile_kwargs(
                self.vllm_config.parallel_config.worker_cls, kwargs
            )
        self.collective_rpc(
            "profile",
            args=(is_start, profile_prefix),
            kwargs=kwargs or None,
        )

    def save_sharded_state(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> None:
        self.collective_rpc(
            "save_sharded_state",
            kwargs=dict(path=path, pattern=pattern, max_size=max_size),
        )

    @abstractmethod
    def check_health(self) -> None:
        """Checks if the executor is healthy. If not, it should raise an
        exception."""
        raise NotImplementedError

    def shutdown(self) -> None:
        """Shutdown the executor."""
        self.collective_rpc("shutdown")

    def init_kv_output_aggregator(self, connector: "KVConnectorBase") -> None:
        """Init KVOutputAggregator."""
        self.kv_output_aggregator = KVOutputAggregator.from_connector(
            connector, self.parallel_config.world_size
        )

    def init_ec_output_aggregator(self) -> None:
        self.ec_output_aggregator = ECOutputAggregator()

    @cached_property  # Avoid unnecessary RPC calls
    def supported_tasks(self) -> tuple[SupportedTask, ...]:
        output: list[tuple[SupportedTask, ...]]
        output = self.collective_rpc("get_supported_tasks")
        return output[0]

    def supports_draft_weight_updates(self) -> bool:
        worker_support: list[bool] = self.collective_rpc(
            "supports_draft_weight_updates"
        )
        return all(worker_support)

    def add_lora(self, lora_request: LoRARequest) -> bool:
        assert lora_request.lora_int_id > 0, "lora_id must be greater than 0."
        return all(self.collective_rpc("add_lora", args=(lora_request,)))

    def remove_lora(self, lora_id: int) -> bool:
        assert lora_id > 0, "lora_id must be greater than 0."
        return all(self.collective_rpc("remove_lora", args=(lora_id,)))

    def pin_lora(self, lora_id: int) -> bool:
        assert lora_id > 0, "lora_id must be greater than 0."
        return all(self.collective_rpc("pin_lora", args=(lora_id,)))

    def list_loras(self) -> set[int]:
        sets: list[set[int]] = self.collective_rpc("list_loras")
        for s in sets:
            assert s == sets[0], "All workers should have the same LORAs."
        return sets[0]

    def reset_mm_cache(self) -> None:
        """Reset the multi-modal cache in each worker."""
        self.collective_rpc("reset_mm_cache")

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache in each worker to clear cached encoder outputs."""
        self.collective_rpc("reset_encoder_cache")

    @property
    def is_sleeping(self) -> bool:
        return bool(self.sleeping_tags)

    @property
    def _lifecycle_worker_count(self) -> int:
        return self.parallel_config.world_size

    def _lifecycle_rpc(
        self,
        method: str | Callable,
        *,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> list[Any]:
        timeout = self._lifecycle_rpc_timeout or envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        results = self.collective_rpc(
            method, timeout=timeout, args=args, kwargs=kwargs
        )
        expected = self._lifecycle_worker_count
        if not isinstance(results, list) or len(results) != expected:
            name = method if isinstance(method, str) else method.__name__
            raise RuntimeError(f"{name} did not return all {expected} worker replies")
        self.raise_if_failed()
        return results

    def _validate_lifecycle(self, method: str | Callable, *args: Any) -> None:
        try:
            results = self._lifecycle_rpc(method, args=args)
        except Exception:
            self._on_lifecycle_validation_rpc_error()
            raise
        errors = [f"rank {rank}: {error}" for rank, error in results if error is not None]
        if errors:
            name = method if isinstance(method, str) else method.__name__
            operation = name.removeprefix("_").removeprefix("validate_")
            raise ValueError(f"{operation} validation failed: {'; '.join(errors)}")

    def _execute_lifecycle(
        self, method: str, *, args: tuple = (), kwargs: dict | None = None
    ) -> None:
        try:
            self._lifecycle_rpc(method, args=args, kwargs=kwargs)
        except Exception:
            self._stop_failed()
            raise

    def sleep(self, level: int = 1):
        self.raise_if_failed()
        if "weights" in self.sleeping_tags:
            logger.warning("Executor is already sleeping.")
            return
        time_before_sleep = time.perf_counter()
        if level == 2 and self.model_config.sleep_preserve_parameter_names:
            self._validate_lifecycle("validate_sleep", level)
        self._execute_lifecycle("sleep", kwargs=dict(level=level))
        time_after_sleep = time.perf_counter()
        self.sleeping_tags |= SLEEP_TAGS
        logger.info(
            "It took %.6f seconds to fall asleep.", time_after_sleep - time_before_sleep
        )

    def wake_up(self, tags: list[str] | None = None):
        self.raise_if_failed()
        if not self.is_sleeping:
            logger.warning("Executor is not sleeping.")
            return
        tags = tags or None
        if tags:
            for tag in tags:
                if tag not in self.sleeping_tags:
                    logger.warning(
                        "Tag %s is not in sleeping tags %s", tag, self.sleeping_tags
                    )
                    return
        time_before_wakeup = time.perf_counter()
        self._execute_lifecycle("wake_up", kwargs=dict(tags=tags))
        time_after_wakeup = time.perf_counter()
        logger.info(
            "It took %.6f seconds to wake up tags %s.",
            time_after_wakeup - time_before_wakeup,
            tags if tags is not None else self.sleeping_tags,
        )
        if tags:
            self.sleeping_tags.difference_update(tags)
        else:
            self.sleeping_tags.clear()

    def discard(
        self, tags: tuple[str, ...], *, before_discard: Callable[[], None] | None = None
    ) -> None:
        self.raise_if_failed()
        tags_to_discard = set(tags) - self.sleeping_tags
        if not tags_to_discard:
            logger.warning("Tags %s are already sleeping.", tags)
            return
        discard_tags = tuple(sorted(tags_to_discard))
        self._validate_lifecycle("validate_discard", discard_tags)
        if before_discard is not None:
            before_discard()
        time_before_discard = time.perf_counter()
        self._execute_lifecycle("discard", args=(discard_tags,))
        self.sleeping_tags.update(tags_to_discard)
        time_after_discard = time.perf_counter()
        logger.info(
            "It took %.6f seconds to discard tags %s.",
            time_after_discard - time_before_discard,
            tags_to_discard,
        )

    def reinitialize_distributed(
        self, reconfig_request: ReconfigureDistributedRequest
    ) -> None:
        raise NotImplementedError

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        """Whether the executor supports async scheduling."""
        return False


from vllm.v1.executor.uniproc_executor import (  # noqa: E402
    ExecutorWithExternalLauncher as _ExecutorWithExternalLauncher,
)
from vllm.v1.executor.uniproc_executor import (  # noqa: E402
    UniProcExecutor as _UniProcExecutor,
)

# For backwards compatibility.
UniProcExecutor = _UniProcExecutor
ExecutorWithExternalLauncher = _ExecutorWithExternalLauncher
