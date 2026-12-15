# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
import weakref
from collections.abc import Callable, Mapping
from copy import copy
from typing import Any

import torch.nn as nn
from typing_extensions import TypeVar

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.config.profiler import (
    validate_profile_iteration_bounds,
    validate_profile_prefix,
)
from vllm.distributed import stateless_destroy_torch_distributed_process_group
from vllm.distributed.parallel_state import get_dp_group
from vllm.distributed.weight_transfer.state import WeightUpdateState
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import ProfilerAlreadyActiveError, VLLMValidationError
from vllm.inputs import EngineInput, PromptType
from vllm.logger import configure_logging_if_needed, init_logger
from vllm.lora.dp_manager import resolve_dp_lora_mode
from vllm.lora.request import LoRARequest
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.outputs import PoolingRequestOutput, RequestError, RequestOutput
from vllm.pooling_params import PoolingParams
from vllm.renderers import renderer_from_config
from vllm.renderers.inputs.preprocess import extract_prompt_components
from vllm.sampling_params import SamplingParams
from vllm.tasks import SupportedTask
from vllm.tokenizers import TokenizerLike
from vllm.tracing import init_tracer
from vllm.usage.usage_lib import UsageContext
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, PauseMode
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.executor import Executor
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.metrics.loggers import StatLoggerFactory, StatLoggerManager
from vllm.v1.metrics.reader import Metric, get_metrics_snapshot
from vllm.v1.metrics.stats import IterationStats
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.worker_base import WorkerBase

logger = init_logger(__name__)

_R = TypeVar("_R", default=Any)


class LLMEngine:
    """Legacy LLMEngine for backwards compatibility."""

    # The model's `persistent_state_stream_mode`; set from the model config.
    persistent_state_stream_mode: str = "turn"

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        aggregate_engine_logging: bool = False,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        multiprocess_mode: bool = False,
    ) -> None:
        if (
            not multiprocess_mode
            and vllm_config.model_config.checkpoint_prepare_on_startup
        ):
            # Only an engine core in its own process prepares at startup.
            raise ValueError(
                "checkpoint_prepare_on_startup requires "
                "VLLM_ENABLE_V1_MULTIPROCESSING=1"
            )
        if resolve_dp_lora_mode(vllm_config.lora_config, vllm_config.parallel_config):
            raise ValueError(
                "Data-parallel LoRA for MoE models requires AsyncLLM or vllm serve."
            )
        configure_logging_if_needed(vllm_config.logging_config)
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.persistent_state_stream_mode = (
            self.model_config.persistent_state_stream_mode
        )
        self.observability_config = vllm_config.observability_config

        tracing_endpoint = self.observability_config.otlp_traces_endpoint
        if tracing_endpoint is not None:
            init_tracer("vllm.llm_engine", tracing_endpoint)

        self.log_stats = log_stats
        # Tracing reads the collected stats without enabling stat logging.
        self.collect_stats = log_stats or tracing_endpoint is not None

        parallel_config = vllm_config.parallel_config
        executor_backend = parallel_config.distributed_executor_backend

        self.external_launcher_dp = (
            parallel_config.data_parallel_size > 1
            and executor_backend == "external_launcher"
        )
        # important: init dp group before init the engine_core
        # In the decoupled engine case this is handled in EngineCoreProc.
        if (
            not multiprocess_mode
            and parallel_config.data_parallel_size > 1
            and not self.external_launcher_dp
        ):
            self.dp_group = parallel_config.stateless_init_dp_group()
        else:
            self.dp_group = None
        self.should_execute_dummy_batch = False

        self.renderer = renderer = renderer_from_config(self.vllm_config)

        # Convert EngineInput --> EngineCoreRequest.
        self.input_processor = InputProcessor(self.vllm_config, renderer)
        # lora_int_id -> (lora_name, lora_path) of every adapter seen so far.
        self._lora_adapters: dict[int, tuple[str, str]] = {}

        # Converts EngineCoreOutputs --> RequestOutput.
        self.output_processor = OutputProcessor(
            renderer.tokenizer,
            collect_stats=self.collect_stats,
            stream_interval=self.vllm_config.scheduler_config.stream_interval,
            tracing_enabled=tracing_endpoint is not None,
        )

        # EngineCore (gets EngineCoreRequests and gives EngineCoreOutputs)
        # Hand the renderer to the client. In multiprocess mode the client
        # starts the MM warmup only after engine-core fork (the why is in
        # BaseRenderer.start_mm_warmup_in_background); InprocClient takes no
        # renderer, so MM warmup stays inside renderer.warmup() there.
        self.engine_core = EngineCoreClient.make_client(
            multiprocess_mode=multiprocess_mode,
            asyncio_mode=False,
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=self.collect_stats,
            renderer=renderer,
        )
        self._profile_session_active = False

        self.logger_manager: StatLoggerManager | None = None
        if self.log_stats:
            self.logger_manager = StatLoggerManager(
                vllm_config=vllm_config,
                custom_stat_loggers=stat_loggers,
                enable_default_loggers=log_stats,
                aggregate_engine_logging=aggregate_engine_logging,
            )
            self.logger_manager.log_engine_initialized()

        if not multiprocess_mode:
            # for v0 compatibility
            self.model_executor = self.engine_core.engine_core.model_executor

            # Capture the model while reachable so the finalizer can drop the
            # bytecode hooks pinning it (frees GPU memory on engine deletion).
            model = self._get_driver_model_for_cleanup()
            if model is not None:
                self._finalizer = weakref.finalize(
                    self, LLMEngine._cleanup_instance_caches, weakref.ref(model)
                )

        if self.external_launcher_dp:
            # If we use DP in external launcher mode, we reuse the
            # existing DP group used for data communication.
            self.dp_group = get_dp_group().cpu_group

        # Don't keep the dummy data in memory
        self.reset_mm_cache()

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        disable_log_stats: bool = False,
    ) -> "LLMEngine":
        return cls(
            vllm_config=vllm_config,
            executor_class=Executor.get_class(vllm_config),
            log_stats=(not disable_log_stats),
            usage_context=usage_context,
            stat_loggers=stat_loggers,
            multiprocess_mode=envs.VLLM_ENABLE_V1_MULTIPROCESSING,
        )

    @classmethod
    def from_engine_args(
        cls,
        engine_args: EngineArgs,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        enable_multiprocessing: bool = False,
    ) -> "LLMEngine":
        """Creates an LLM engine from the engine arguments."""
        # Create the engine configs.
        vllm_config = engine_args.create_engine_config(usage_context)
        executor_class = Executor.get_class(vllm_config)

        if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
            logger.debug("Enabling multiprocessing for LLMEngine.")
            enable_multiprocessing = True

        # Create the LLMEngine.
        return cls(
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=not engine_args.disable_log_stats,
            usage_context=usage_context,
            stat_loggers=stat_loggers,
            multiprocess_mode=enable_multiprocessing,
        )

    def get_num_unfinished_requests(self) -> int:
        return self.output_processor.get_num_unfinished_requests()

    def has_unfinished_requests(self) -> bool:
        has_unfinished = self.output_processor.has_unfinished_requests()
        if self.dp_group is None:
            return has_unfinished or self.engine_core.dp_engines_running()
        return self.has_unfinished_requests_dp(has_unfinished)

    def has_unfinished_requests_dp(self, has_unfinished: bool) -> bool:
        aggregated_has_unfinished = ParallelConfig.has_unfinished_dp(
            self.dp_group, has_unfinished
        )
        if not has_unfinished and aggregated_has_unfinished:
            self.should_execute_dummy_batch = True
        return aggregated_has_unfinished

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        if not hasattr(self, "_supported_tasks"):
            # Cache the result
            self._supported_tasks = self.engine_core.get_supported_tasks()

        return self._supported_tasks

    def abort_request(self, request_ids: list[str], internal: bool = False) -> None:
        """Remove request_ids from EngineCore and Detokenizer."""
        request_ids = self.output_processor.abort_requests(request_ids, internal)
        self.engine_core.abort_requests(request_ids)

    def add_request(
        self,
        request_id: str,
        prompt: EngineCoreRequest | PromptType | EngineInput,
        params: SamplingParams | PoolingParams,
        arrival_time: float | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        session_id: str | None = None,
        prompt_text: str | None = None,
        kv_hints: KvHintsEnvelope | None = None,
    ) -> str:
        # Validate the request_id type.
        if not isinstance(request_id, str):
            raise TypeError(f"request_id must be a string, got {type(request_id)}")

        # Process raw inputs into the request.
        if isinstance(prompt, EngineCoreRequest):
            logger.warning_once(
                "Passing EngineCoreRequest to LLMEngine.generate() and .add_requests() "
                "is deprecated and will be removed in the future. You should "
                "instead pass the outputs of Renderer.render_cmpl() or "
                "Renderer.render_chat()."
            )

            request = prompt
            if request_id != request.request_id:
                logger.warning_once(
                    "LLMEngine.add_request() was passed a request_id parameter that "
                    "does not match the EngineCoreRequest.request_id attribute. The "
                    "latter will be used, and the former will be ignored."
                )
            request_params = request.params
            if isinstance(request_params, SamplingParams):
                # This request object is owned by the engine from here on.
                self.input_processor.apply_watermarking(
                    request_params,
                    self.input_processor.resolve_watermarking(request_params),
                )
        else:
            request = self.input_processor.process_inputs(
                request_id,
                prompt,
                params,
                supported_tasks=self.get_supported_tasks(),
                arrival_time=arrival_time,
                lora_request=lora_request,
                tokenization_kwargs=tokenization_kwargs,
                trace_headers=trace_headers,
                priority=priority,
                session_id=session_id,
                kv_hints=kv_hints,
            )
            prompt_text, _, _ = extract_prompt_components(self.model_config, prompt)

        # Surface validation errors synchronously before registering request state.
        lora_config = self.vllm_config.lora_config
        if lora_config is not None and request.sampling_params is not None:
            try:
                lora_config.validate_prompt_logprobs(request.sampling_params)
            except VLLMValidationError:
                if request.mm_features:
                    self.renderer.queue_mm_cache_invalidations(
                        [f.mm_hash or f.identifier for f in request.mm_features]
                    )
                raise

        if request.lora_request is not None:
            self._register_lora(request.lora_request)
        self.input_processor.assign_request_id(request)

        req_id = request.request_id

        # Use cloned params that may have been updated in process_inputs()
        params = request.params

        n = params.n if isinstance(params, SamplingParams) else 1

        if n == 1:
            # Make a new RequestState and queue.
            self.output_processor.add_request(request, prompt_text, None, 0)
            # Add the request to EngineCore.
            self._add_to_engine_core(request, req_id)
            return req_id

        # Fan out child requests (for n>1).
        parent_req = ParentRequest(request)
        for idx in range(n):
            request_id, child_params = parent_req.get_child_info(idx)
            child_request = request if idx == n - 1 else copy(request)
            child_request.request_id = request_id
            child_request.sampling_params = child_params

            # Make a new RequestState and queue.
            self.output_processor.add_request(
                child_request, prompt_text, parent_req, idx
            )
            # Add the request to EngineCore.
            self._add_to_engine_core(child_request, req_id)

        return req_id

    def _add_to_engine_core(self, request: EngineCoreRequest, req_id: str) -> None:
        """Add `request` to the engine core. If that raises for an input-driven
        model, abort `req_id`, the id of `request` or of its parent; re-raise."""
        try:
            self.engine_core.add_request(request)
        except BaseException:
            # The in-process engine core raises a plain request of an input-driven model
            # that it refuses at its ADD; drop what was registered for it.
            if self.persistent_state_stream_mode == "input_driven":
                self.abort_request([req_id], internal=True)
            raise

    def step(self) -> list[RequestOutput | PoolingRequestOutput]:
        if self.should_execute_dummy_batch:
            self.should_execute_dummy_batch = False
            self.engine_core.execute_dummy_batch()
            return []

        # 1) Get EngineCoreOutput from the EngineCore.
        with record_function_or_nullcontext("llm_engine step: get_output"):
            outputs = self.engine_core.get_output()
            if self.dp_group is not None and not getattr(
                self.engine_core, "last_step_model_executed", True
            ):
                # Each DP rank joins one forward's DP sync per step; a step that
                # ran no forward joins with a dummy batch, as DPEngineCoreProc.
                self.engine_core.execute_dummy_batch()

        # 2) Process EngineCoreOutputs.
        with record_function_or_nullcontext("llm_engine step: process_outputs"):
            # Before processing, which drops a request that core refused.
            refusal = self._held_request_refusal(outputs.outputs)
            iteration_stats = (
                IterationStats() if self.collect_stats and outputs.outputs else None
            )
            processed_outputs = self.output_processor.process_outputs(
                outputs.outputs,
                engine_core_timestamp=outputs.timestamp,
                iteration_stats=iteration_stats,
                weight_version=outputs.weight_version,
                packed_logprobs=outputs.packed_logprobs,
            )

            mm_processor_cache = self.renderer.mm_processor_cache
            if mm_processor_cache is not None:
                for engine_core_output in outputs.outputs:
                    if engine_core_output.mm_cache_miss_hashes:
                        for mm_hash in engine_core_output.mm_cache_miss_hashes:
                            mm_processor_cache.invalidate(mm_hash)

            self.output_processor.update_scheduler_stats(outputs.scheduler_stats)

        # 3) Abort any reqs that finished due to stop strings.
        with record_function_or_nullcontext("llm_engine step: abort_requests"):
            self.engine_core.abort_requests(processed_outputs.reqs_to_abort)

        # 4) Record stats
        with record_function_or_nullcontext("llm_engine step: record_stats"):
            if self.logger_manager is not None and outputs.scheduler_stats is not None:
                # Record even when this step produced no request outputs.
                self.logger_manager.record(
                    scheduler_stats=outputs.scheduler_stats,
                    iteration_stats=iteration_stats,
                    mm_cache_stats=self.renderer.stat_mm_cache(),
                )
                if outputs.outputs:
                    self.do_log_stats_with_interval()

        # 5) Raise core's refusal of a plain request at its ADD or in a step.
        if refusal is not None:
            raise refusal.to_exception()

        return processed_outputs.request_outputs

    def _held_request_refusal(
        self, outputs: list[EngineCoreOutput]
    ) -> RequestError | None:
        """Core's refusal, at its ADD or in a step, of a plain request of an
        input-driven model that the output processor holds, or None. A refusal
        of a request that an earlier call dropped is not this call's and is
        ignored."""
        if self.persistent_state_stream_mode != "input_driven":
            return None
        held = self.output_processor.request_states
        for output in outputs:
            error = output.error
            if (
                error is not None
                and error.code == "validation_error"
                and output.request_id in held
            ):
                return error
        return None

    def start_profile(
        self,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ):
        if self._profile_session_active:
            raise ProfilerAlreadyActiveError()
        validate_profile_prefix(profile_prefix)
        validate_profile_iteration_bounds(delay_iterations, max_iterations)

        self._profile_session_active = True
        try:
            self.engine_core.profile(
                True,
                profile_prefix,
                delay_iterations,
                max_iterations,
                profiler_kwargs=profiler_kwargs,
            )
        except BaseException:
            self._profile_session_active = False
            raise

    def stop_profile(self):
        self.engine_core.profile(False)
        self._profile_session_active = False

    def reset_mm_cache(self):
        # Join the background MM warmup first: the mm_processor_cache is not
        # safe for concurrent access with its apply/clear.
        self.renderer._join_mm_warmup()
        self.renderer.clear_mm_cache()
        self.engine_core.reset_mm_cache()

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        return self.engine_core.reset_prefix_cache(
            reset_running_requests, reset_connector
        )

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings computed with old weights are not reused.
        """
        self.engine_core.reset_encoder_cache()

    def sleep(
        self, level: int = 1, mode: PauseMode = "abort", reset_connector: bool = True
    ):
        if level >= 1:
            self.renderer.clear_mm_cache()
        self.engine_core.sleep(level, mode, reset_connector)

        if self.logger_manager is not None:
            self.logger_manager.record_sleep_state(1, level)

    def release_kv_cache_memory(self, reset_connector: bool = True) -> None:
        self.renderer.clear_mm_cache()
        self.engine_core.release_kv_cache_memory(reset_connector)

        if self.logger_manager is not None:
            self.logger_manager.record_sleep_state(1, 0)

    def wake_up(self, tags: list[str] | None = None) -> bool:
        fully_awake = self.engine_core.wake_up(tags)

        if self.logger_manager is not None and fully_awake:
            self.logger_manager.record_sleep_state(0, 0)

        return fully_awake

    def is_sleeping(self) -> bool:
        return self.engine_core.is_sleeping()

    def get_metrics(self) -> list[Metric]:
        assert self.log_stats, "Stat logging disabled"
        return get_metrics_snapshot()

    @property
    def tokenizer(self) -> TokenizerLike | None:
        return self.renderer.tokenizer

    def get_tokenizer(self) -> TokenizerLike:
        return self.renderer.get_tokenizer()

    def do_log_stats(self) -> None:
        """Log stats if logging is enabled."""
        if self.logger_manager:
            self.logger_manager.log()

    def do_log_stats_with_interval(self) -> None:
        """Log stats when the time interval has passed."""
        now = time.time()
        if not hasattr(self, "_last_log_time"):
            self._last_log_time = now
        if now - self._last_log_time >= envs.VLLM_LOG_STATS_INTERVAL:
            self.do_log_stats()
            self._last_log_time = now

    def add_lora(self, lora_request: LoRARequest) -> bool:
        """Load a new LoRA adapter into the engine for future requests."""
        self._register_lora(lora_request)
        return self.engine_core.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        """Remove an already loaded LoRA adapter."""
        removed = self.engine_core.remove_lora(lora_id)
        if removed:
            self._lora_adapters.pop(lora_id, None)
        return removed

    def _register_lora(self, lora_request: LoRARequest) -> None:
        """Rejects a `lora_int_id` already used by a different adapter, since
        the workers would serve it with the other adapter's weights.
        `load_inplace` replaces the adapter behind the id. The online server
        assigns ids itself, so only offline callers can collide."""
        adapter = (lora_request.lora_name, lora_request.lora_path)
        known = self._lora_adapters.get(lora_request.lora_int_id)
        if known is not None and known != adapter and not lora_request.load_inplace:
            raise VLLMValidationError(
                f"lora_int_id {lora_request.lora_int_id} is already used by "
                f"adapter '{known[0]}' from '{known[1]}', so it can't be used "
                f"for '{adapter[0]}' from '{adapter[1]}'. Give each adapter its "
                "own lora_int_id."
            )
        self._lora_adapters[lora_request.lora_int_id] = adapter

    def list_loras(self) -> set[int]:
        """List all registered adapters."""
        return self.engine_core.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        """Prevent an adapter from being evicted."""
        return self.engine_core.pin_lora(lora_id)

    def collective_rpc(
        self,
        method: str | Callable[[WorkerBase], _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> list[_R]:
        return self.engine_core.collective_rpc(method, timeout, args, kwargs)

    def set_weight_version(self, weight_version: str) -> None:
        self.engine_core.set_weight_version(weight_version)

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.engine_core.finish_weight_update(weight_version)

    def get_weight_version(self) -> str:
        """Return the latest committed weight version."""
        return self.engine_core.get_weight_version()

    def get_weight_update_state(self) -> WeightUpdateState:
        """Return the current weight update state."""
        return self.engine_core.get_weight_info()[1]

    def apply_model(self, func: Callable[[nn.Module], _R]) -> list[_R]:
        return self.collective_rpc("apply_model", args=(func,))

    def _get_driver_model_for_cleanup(self) -> nn.Module | None:
        driver_worker = getattr(self.model_executor, "driver_worker", None)
        model_runner = getattr(driver_worker, "model_runner", None)
        return getattr(model_runner, "model", None)

    @staticmethod
    def _cleanup_instance_caches(model_ref: "weakref.ref[nn.Module]") -> None:
        """Remove the bytecode hooks that pin the compiled model."""
        from vllm.compilation.wrapper import remove_bytecode_hooks

        model = model_ref()
        if model is not None:
            remove_bytecode_hooks(model)

    def __del__(self):
        dp_group = getattr(self, "dp_group", None)
        if dp_group is not None and not self.external_launcher_dp:
            stateless_destroy_torch_distributed_process_group(dp_group)
