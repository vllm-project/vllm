# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import itertools
import os
import socket
import time
from collections.abc import AsyncGenerator, Iterable, Mapping
from copy import copy
from functools import partial
from typing import Any

import msgspec

import vllm.envs as envs
from vllm import TokensPrompt
from vllm.config import VllmConfig
from vllm.config.kv_events import KVEventsConfig
from vllm.config.profiler import (
    validate_profile_iteration_bounds,
    validate_profile_prefix,
)
from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdateRequest,
    staging_finished,
)
from vllm.distributed.weight_transfer.state import WeightUpdateState
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import EngineClient, StreamingInput
from vllm.entrypoints.serve.elastic_ep.middleware import (
    get_elastic_ep_rank_retired,
    set_elastic_ep_rank_retired,
    set_scaling_elastic_ep,
)
from vllm.exceptions import (
    EngineFaultedError,
    GenerationError,
    GracefulHTTPError,
    MaxQueuedTokensError,
    ProfilerAlreadyActiveError,
    QueueOverflowError,
    VLLMClientError,
    VLLMValidationError,
)
from vllm.inputs import EngineInput, PromptType
from vllm.logger import configure_logging_if_needed, init_logger
from vllm.lora.dp_manager import create_dp_lora_manager
from vllm.lora.request import LoRARequest
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.outputs import STREAM_FINISHED, PoolingRequestOutput, RequestOutput
from vllm.pooling_params import PoolingParams
from vllm.profiler.wrapper import TorchProfilerWrapper, create_frontend_profiler
from vllm.renderers import renderer_from_config
from vllm.renderers.inputs.preprocess import extract_prompt_components
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tasks import SupportedTask
from vllm.tokenizers import TokenizerLike
from vllm.tracing import init_tracer, log_tracing_disabled_warning
from vllm.transformers_utils.config import maybe_register_config_serialize_by_value
from vllm.usage.usage_lib import UsageContext
from vllm.utils import random_uuid
from vllm.utils.async_utils import cancel_task_threadsafe, run_in_loop
from vllm.utils.collection_utils import as_list
from vllm.v1.engine import (
    CheckpointState,
    EngineCoreRequest,
    EngineHealthState,
    KVCacheGroupMetadata,
    PauseMode,
)
from vllm.v1.engine.admission_control import SharedAdmissionStats
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.engine.exceptions import (
    EngineDeadError,
    EngineGenerateError,
    EngineSleepingError,
    EngineUnhealthyError,
    StreamAdmissionError,
)
from vllm.v1.engine.input_driven import changed_fixed_parameter, refused_parameter
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    RequestOutputCollector,
    StreamingInputOutputCollector,
)
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.executor import Executor
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest, FaultToleranceResult
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.metrics.loggers import (
    StatLoggerFactory,
    StatLoggerManager,
    load_stat_logger_plugin_factories,
)
from vllm.v1.metrics.prometheus import shutdown_prometheus
from vllm.v1.metrics.stats import IterationStats
from vllm.v1.structured_output.request import same_structured_outputs

logger = init_logger(__name__)

_STAGING_POLL_INTERVAL_S = 0.5


def _is_empty_prompt(prompt: object) -> bool:
    """Whether a prompt carries no text, tokens, features or embeddings in any
    prompt or rendered-input form; an encoder-decoder prompt is empty only if
    both of its parts are."""
    if isinstance(prompt, str):
        return not prompt
    if not isinstance(prompt, Mapping):
        return False
    if "encoder_prompt" in prompt:
        return all(
            part is None or _is_empty_prompt(part)
            for part in (prompt["encoder_prompt"], prompt.get("decoder_prompt"))
        )
    return not (
        prompt.get("prompt")
        or prompt.get("prompt_token_ids")
        or prompt.get("encoder_prompt_token_ids")
        or prompt.get("multi_modal_data")
        or prompt.get("mm_kwargs")
        or prompt.get("prompt_embeds") is not None
    )


async def _with_credits(
    inputs: AsyncGenerator[StreamingInput, None], credits: asyncio.Semaphore
) -> AsyncGenerator[StreamingInput, None]:
    """Advance `inputs` only with a credit in hand; the end returns it."""
    while True:
        await credits.acquire()
        try:
            item = await anext(inputs)
        except StopAsyncIteration:
            credits.release()
            return
        yield item


class InputStreamError(Exception):
    """Wrapper for errors from the input stream generator.

    This is used to propagate errors from the user's input generator
    without wrapping them in EngineGenerateError.
    """

    def __init__(self, cause: Exception):
        self.cause = cause
        super().__init__(str(cause))


class AsyncLLM(EngineClient):
    """An asynchronous wrapper for the vLLM engine."""

    # The model declares `SupportsPersistentState`; set from the model config.
    persistent_state: bool = False
    # Its `persistent_state_stream_mode`; set from the model config.
    persistent_state_stream_mode: str = "turn"

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        log_requests: bool = True,
        start_engine_loop: bool = True,
        stat_loggers: list[StatLoggerFactory] | None = None,
        aggregate_engine_logging: bool = False,
        client_addresses: dict[str, Any] | None = None,
        client_count: int = 1,
        client_index: int = 0,
        profiler: TorchProfilerWrapper | None = None,
    ) -> None:
        """Create an AsyncLLM.

        Args:
            vllm_config: global configuration.
            executor_class: an Executor impl, e.g. MultiprocExecutor.
            log_stats: Whether to log stats.
            usage_context: Usage context of the LLM.
            mm_registry: Multi-modal registry.
            log_requests: Whether to log requests.
            start_engine_loop: Whether to start the engine loop.
            client_addresses: ZMQ addresses of an externally launched engine,
                when not launching one in-process.
            client_count: Number of API-server clients sharing the engine.
            client_index: Index of this client within `client_count`.
            aggregate_engine_logging: Whether to aggregate per-engine logs
                into a single stat logger.
            stat_loggers: customized stat loggers for the engine.
                If not provided, default stat loggers will be used.
                PLEASE BE AWARE THAT STAT LOGGER IS NOT STABLE
                IN V1, AND ITS BASE CLASS INTERFACE MIGHT CHANGE.
            profiler: Torch profiler wrapper used to trace the frontend.

        Returns:
            None

        """
        configure_logging_if_needed(vllm_config.logging_config)

        # Ensure we can serialize custom transformer configs
        maybe_register_config_serialize_by_value()

        self.vllm_config = vllm_config
        self._elastic_ep_lock = asyncio.Lock()
        self.model_config = vllm_config.model_config
        self.persistent_state = self.model_config.has_persistent_state
        self.persistent_state_stream_mode = (
            self.model_config.persistent_state_stream_mode
        )
        self.scheduler_config = vllm_config.scheduler_config
        self.observability_config = vllm_config.observability_config

        tracing_endpoint = self.observability_config.otlp_traces_endpoint
        if tracing_endpoint is not None:
            init_tracer("vllm.llm_engine", tracing_endpoint)

        self.log_requests = log_requests

        custom_stat_loggers = list(stat_loggers or [])
        custom_stat_loggers.extend(load_stat_logger_plugin_factories())

        has_custom_loggers = bool(custom_stat_loggers)
        self.log_stats = log_stats or has_custom_loggers
        # Tracing reads the collected stats without enabling stat logging.
        self.collect_stats = self.log_stats or tracing_endpoint is not None
        if not log_stats and has_custom_loggers:
            logger.info(
                "AsyncLLM created with log_stats=False, "
                "but custom stat loggers were found; "
                "enabling logging without default stat loggers."
            )

        self.renderer = renderer = renderer_from_config(self.vllm_config)

        # Convert EngineInput --> EngineCoreRequest.
        self.input_processor = InputProcessor(self.vllm_config, renderer)

        self.admission_stats = (
            SharedAdmissionStats(client_addresses, client_count, client_index)
            if client_addresses is not None
            and "mp_admission_counters" in client_addresses
            else None
        )

        # Converts EngineCoreOutputs --> RequestOutput.
        self.output_processor = OutputProcessor(
            renderer.tokenizer,
            collect_stats=self.collect_stats,
            stream_interval=self.vllm_config.scheduler_config.stream_interval,
            tracing_enabled=tracing_endpoint is not None,
            admission_stats=self.admission_stats,
            persistent_state=self.persistent_state,
            persistent_state_stream_mode=self.persistent_state_stream_mode,
        )

        # EngineCore (starts the engine in background process).
        # Hand the renderer to the client so it can start the frontend MM
        # warmup only after engine-core fork (the why is in
        # BaseRenderer.start_mm_warmup_in_background). The warmup is joined
        # by reset_mm_cache / warmup / shutdown.
        self.engine_core = EngineCoreClient.make_async_mp_client(
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=self.collect_stats,
            client_addresses=client_addresses,
            client_count=client_count,
            client_index=client_index,
            renderer=renderer,
        )
        self._dp_lora_manager = create_dp_lora_manager(vllm_config, self.engine_core)
        self._health_probe_tasks: dict[int, asyncio.Task[EngineHealthState]] = {}

        if self.persistent_state:
            # Internal ids of persistent-state streams.
            self._state_stream_id_prefix = (
                f"{self.engine_core.client_index}-{random_uuid()}"
            )
            self._state_stream_numbers = itertools.count()
            # Processors from either source act on any request they choose.
            from vllm.v1.worker.gpu.sample.logits_processor import loader

            self._has_custom_logits_processors = bool(
                self.model_config.logits_processors
                or loader.entry_points(group=loader.LOGITSPROCS_GROUP)
            )

        # Loggers.
        self.logger_manager: StatLoggerManager | None = None
        # Kept so elastic EP scale-up rebuilds loggers with the same settings.
        self._new_logger_manager = partial(
            StatLoggerManager,
            vllm_config=vllm_config,
            custom_stat_loggers=custom_stat_loggers,
            enable_default_loggers=log_stats,
            client_count=client_count,
            aggregate_engine_logging=aggregate_engine_logging,
        )
        if self.log_stats:
            self.logger_manager = self._new_logger_manager(
                engine_idxs=self.engine_core.engine_ranks_managed
            )
            self.logger_manager.log_engine_initialized()

        self._client_count = client_count

        self.output_handler: asyncio.Task | None = None
        try:
            # Start output handler eagerly if we are in the asyncio eventloop.
            asyncio.get_running_loop()
            self._run_output_handler()
        except RuntimeError:
            pass

        self.profiler = profiler
        self._frontend_profiler_injected = profiler is not None
        self._profile_lock = asyncio.Lock()
        self._profile_session_guard_enabled = client_count == 1
        self._profile_session_active = False
        if (
            not self._frontend_profiler_injected
            and vllm_config.profiler_config.should_profile_frontend
        ):
            if self._profile_session_guard_enabled:
                self._frontend_profiler_worker_name = (
                    f"{socket.gethostname()}_{os.getpid()}.async_llm"
                )
                self.profiler = create_frontend_profiler(
                    vllm_config.profiler_config,
                    worker_name=self._frontend_profiler_worker_name,
                )
            else:
                logger.warning(
                    "Frontend CPU profiling is disabled when multiple API server "
                    "processes share an engine."
                )

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        start_engine_loop: bool = True,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        enable_log_requests: bool = False,
        aggregate_engine_logging: bool = False,
        disable_log_stats: bool = False,
        client_addresses: dict[str, Any] | None = None,
        client_count: int = 1,
        client_index: int = 0,
    ) -> "AsyncLLM":
        # Create the LLMEngine.
        return cls(
            vllm_config=vllm_config,
            executor_class=Executor.get_class(vllm_config),
            start_engine_loop=start_engine_loop,
            stat_loggers=stat_loggers,
            log_requests=enable_log_requests,
            log_stats=not disable_log_stats,
            aggregate_engine_logging=aggregate_engine_logging,
            usage_context=usage_context,
            client_addresses=client_addresses,
            client_count=client_count,
            client_index=client_index,
        )

    @classmethod
    def from_engine_args(
        cls,
        engine_args: AsyncEngineArgs,
        start_engine_loop: bool = True,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
    ) -> "AsyncLLM":
        """Create an AsyncLLM from the EngineArgs."""
        # Create the engine configs.
        vllm_config = engine_args.create_engine_config(usage_context)
        executor_class = Executor.get_class(vllm_config)

        # Create the AsyncLLM.
        return cls(
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_requests=engine_args.enable_log_requests,
            log_stats=not engine_args.disable_log_stats,
            start_engine_loop=start_engine_loop,
            usage_context=usage_context,
            stat_loggers=stat_loggers,
        )

    def __del__(self):
        self.shutdown()

    def shutdown(self, timeout: float | None = None) -> None:
        """Shutdown, cleaning up the background proc and IPC."""
        shutdown_prometheus()

        if engine_core := getattr(self, "engine_core", None):
            engine_core.shutdown(timeout=timeout)

        # Requests use the renderer until the drain in engine_core.shutdown() ends.
        if renderer := getattr(self, "renderer", None):
            renderer.shutdown()

        handler = getattr(self, "output_handler", None)
        if handler is not None:
            # The cancel can land before the handler reads the client's
            # EngineDeadError, so fail in-flight requests here or they hang.
            run_in_loop(
                handler.get_loop(),
                self.output_processor.propagate_error,
                EngineDeadError(),
            )
            cancel_task_threadsafe(handler)

    def get_num_unfinished_requests(self) -> int:
        return self.output_processor.get_num_unfinished_requests()

    def get_num_queued_tokens(self) -> int:
        return self.output_processor.get_num_queued_tokens()

    def check_admission(self, n: int = 1, request_id: str | None = None) -> None:
        """Reject the request if it would exceed queue limits.

        Both limits return HTTP 503 (Service Unavailable) so that load
        balancers and client SDKs retry on a different instance.

        - `max_num_queued_reqs`: approximate global cap on the number of
          unfinished requests (waiting + running). A request with `n > 1`
          counts as `n` slots.
        - `max_num_queued_tokens`: TTFT QoS — cap on the total prompt
          tokens of requests still in prefill.

        Note: `get_num_queued_tokens` uses `prompt_len` for all prefilling requests.
        Chunked prefill progress and prefix-cache hits are not subtracted because the
        scheduler's `num_computed_tokens` and `num_cached_tokens` are only
        propagated to the API server after prefill completes. The overestimation is
        conservative — earlier rejection, preserving TTFT targets.

        Args:
            n: Number of sequences the request will occupy.
            request_id: Request id, used for logging only.

        Raises:
            EngineFaultedError: If the engine has faulted and is awaiting
                FT recovery.
            QueueOverflowError: If `max_num_queued_reqs` would be exceeded.
            MaxQueuedTokensError: If `max_num_queued_tokens` would be exceeded.

        """
        if (
            self.vllm_config.parallel_config.enable_fault_tolerance
            and self.engine_core.engine_status.get("status") != "healthy"
        ):
            logger.info(
                "Engine %s - rejecting request %s.",
                self.engine_core.engine_status.get("status"),
                request_id,
            )
            raise EngineFaultedError()

        max_num_reqs = self.scheduler_config.max_num_queued_reqs
        if max_num_reqs is not None:
            current_requests = (
                self.admission_stats.get_num_requests()
                if self.admission_stats is not None
                else self.get_num_unfinished_requests()
            )
            if current_requests + n > max_num_reqs:
                logger.debug(
                    "Request queue full - rejecting request %s "
                    "(current=%d, n=%d, max=%d).",
                    request_id,
                    current_requests,
                    n,
                    max_num_reqs,
                )
                self._record_admission_rejection("max_num_queued_reqs")
                raise QueueOverflowError()

        max_queued_tokens = self.scheduler_config.max_num_queued_tokens
        if max_queued_tokens is not None:
            current_tokens = self.get_num_queued_tokens()
            if current_tokens >= max_queued_tokens:
                logger.debug(
                    "Max queued tokens reached - rejecting request %s "
                    "(current_tokens=%d, max=%d).",
                    request_id,
                    current_tokens,
                    max_queued_tokens,
                )
                self._record_admission_rejection("max_num_queued_tokens")
                raise MaxQueuedTokensError()

    def _record_admission_rejection(self, reason: str) -> None:
        """Increment the frontend admission rejection counter if logging is on."""
        if self.logger_manager is not None:
            self.logger_manager.record_admission_rejection(reason)

    async def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        if not hasattr(self, "_supported_tasks"):
            # Cache the result
            self._supported_tasks = await self.engine_core.get_supported_tasks_async()

        return self._supported_tasks

    def get_kv_cache_group_metadata(self) -> list[KVCacheGroupMetadata]:
        return self.engine_core.get_kv_cache_group_metadata()

    async def add_request(
        self,
        request_id: str,
        prompt: EngineCoreRequest
        | PromptType
        | EngineInput
        | AsyncGenerator[StreamingInput, None],
        params: SamplingParams | PoolingParams,
        arrival_time: float | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        session_id: str | None = None,
        prompt_text: str | None = None,
        reasoning_ended: bool | None = None,
        reasoning_parser_kwargs: dict[str, Any] | None = None,
        kv_hints: KvHintsEnvelope | None = None,
    ) -> RequestOutputCollector:
        """Add new request to the AsyncLLM."""
        if self.errored:
            raise EngineDeadError()

        if trace_headers and self.observability_config.otlp_traces_endpoint is None:
            log_tracing_disabled_warning()
            trace_headers = None

        is_pooling = isinstance(params, PoolingParams)

        if (
            self.vllm_config.cache_config.kv_sharing_fast_prefill
            and not is_pooling
            and params.prompt_logprobs
        ):
            raise VLLMValidationError(
                "--kv-sharing-fast-prefill produces incorrect logprobs for "
                "prompt tokens, please disable it when the requests need "
                "prompt logprobs"
            )

        if isinstance(prompt, AsyncGenerator):
            if reasoning_ended is not None or reasoning_parser_kwargs is not None:
                raise NotImplementedError

            # Streaming input case.
            return await self._add_streaming_input_request(
                request_id,
                prompt,
                params,
                arrival_time,
                lora_request,
                tokenization_kwargs,
                trace_headers,
                priority,
                data_parallel_rank,
                session_id,
                kv_hints,
            )

        # Convert Input --> Request.
        if isinstance(prompt, EngineCoreRequest):
            logger.warning_once(
                "Passing EngineCoreRequest to AsyncLLM.generate() and .add_requests() "
                "is deprecated and will be removed in the future. You should "
                "instead pass the outputs of Renderer.render_cmpl() or "
                "Renderer.render_chat()."
            )

            request = prompt
            if request_id != request.request_id:
                logger.warning_once(
                    "AsyncLLM.add_request() was passed a request_id parameter that "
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
            if isinstance(prompt, dict) and "type" in prompt:
                # Rendered EngineInput; no blocking preprocessing needed.
                request = self.input_processor.process_inputs(
                    request_id,
                    prompt,
                    params,
                    supported_tasks=await self.get_supported_tasks(),
                    arrival_time=arrival_time,
                    lora_request=lora_request,
                    tokenization_kwargs=tokenization_kwargs,
                    trace_headers=trace_headers,
                    priority=priority,
                    data_parallel_rank=data_parallel_rank,
                    session_id=session_id,
                    kv_hints=kv_hints,
                )
            else:
                # Raw prompts require tokenization and possibly multimodal
                # processing, which must not block the event loop.
                request = await self.input_processor.process_inputs_async(
                    request_id,
                    prompt,
                    params,
                    supported_tasks=await self.get_supported_tasks(),
                    arrival_time=arrival_time,
                    lora_request=lora_request,
                    tokenization_kwargs=tokenization_kwargs,
                    trace_headers=trace_headers,
                    priority=priority,
                    data_parallel_rank=data_parallel_rank,
                    session_id=session_id,
                    kv_hints=kv_hints,
                )
            prompt_text, _, _ = extract_prompt_components(self.model_config, prompt)

        if reasoning_ended is not None:
            request.reasoning_ended = reasoning_ended
        if reasoning_parser_kwargs is not None:
            request.reasoning_parser_kwargs = reasoning_parser_kwargs

        await self._dp_lora_manager.ensure_loaded(request.lora_request)
        self.input_processor.assign_request_id(request)

        # We start the output_handler on the first call to add_request() so
        # we can call __init__ before the event loop, which enables us
        # to handle startup failure gracefully in the OpenAI server.
        self._run_output_handler()

        # Create a new output collector for the request.
        queue = RequestOutputCollector(params.output_kind, request.request_id)

        # Use cloned params that may have been updated in process_inputs()
        params = request.params

        if is_pooling or params.n == 1:
            await self._add_request(request, prompt_text, None, 0, queue)
            return queue

        parent_params = params
        assert isinstance(parent_params, SamplingParams)

        # Fan out child requests (for n>1).
        parent_request = ParentRequest(request)
        child_requests: list[EngineCoreRequest] = []
        for idx in range(parent_params.n):
            request_id, child_params = parent_request.get_child_info(idx)
            child_request = request if idx == parent_params.n - 1 else copy(request)
            child_request.request_id = request_id
            child_request.sampling_params = child_params
            child_requests.append(child_request)

        self.check_admission(parent_params.n, parent_request.request_id)
        try:
            for idx, child_request in enumerate(child_requests):
                self.output_processor.add_request(
                    child_request, prompt_text, parent_request, idx, queue
                )

            for child_request in child_requests:
                await self.engine_core.add_request_async(child_request)
                if self.log_requests:
                    logger.info("Added request %s.", child_request.request_id)
        except BaseException:
            await self.abort(parent_request.request_id, internal=True)
            raise
        return queue

    async def _add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None,
        index: int,
        queue: RequestOutputCollector,
    ):
        if parent_req is None and not self.output_processor.has_request(
            request.request_id
        ):
            self.check_admission(request_id=request.request_id)

        # Register locally before the first await so concurrent tasks see this request.
        self.output_processor.add_request(request, prompt, parent_req, index, queue)

        # Add the EngineCoreRequest to EngineCore (separate process).
        await self.engine_core.add_request_async(request)

        if self.log_requests:
            logger.info("Added request %s.", request.request_id)

    async def _add_streaming_input_request(
        self,
        request_id: str,
        input_stream: AsyncGenerator[StreamingInput, None],
        sampling_params: SamplingParams | PoolingParams,
        arrival_time: float | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        session_id: str | None = None,
        kv_hints: KvHintsEnvelope | None = None,
    ) -> RequestOutputCollector:
        self._validate_resumable_request()
        state_stream = self.persistent_state
        input_driven = (
            state_stream and self.persistent_state_stream_mode == "input_driven"
        )
        if state_stream:
            if self._has_custom_logits_processors:
                raise VLLMValidationError(
                    "logits_processors is not supported for this model",
                    parameter="logits_processors",
                )
            self._validate_state_stream_input(sampling_params)
        if (
            input_driven
            and (refusal := refused_parameter(sampling_params, lora_request))
            is not None
        ):
            raise refusal.to_exception()
        self._validate_streaming_input_sampling_params(sampling_params)

        inputs = dict(
            supported_tasks=await self.get_supported_tasks(),
            arrival_time=arrival_time,
            lora_request=lora_request,
            tokenization_kwargs=tokenization_kwargs,
            trace_headers=trace_headers,
            priority=priority,
            data_parallel_rank=data_parallel_rank,
            session_id=session_id,
            kv_hints=kv_hints,
        )

        # Validation rewrites structured outputs in place (xgrammar turns
        # choices into a grammar), so an input matches the stream when its
        # constraint equals the opener's as the caller set it, copied here,
        # or as validated, for parameters an earlier input already carried.
        opener_structured_outputs = (
            copy(sampling_params.structured_outputs)
            if state_stream and isinstance(sampling_params, SamplingParams)
            else None
        )
        if not sampling_params.skip_clone:
            sampling_params = sampling_params.clone()
            sampling_params.skip_clone = True

        # Create request for validation, also used as the finished signal
        # once the input stream is closed.
        final_req = self.input_processor.process_inputs(
            request_id=request_id,
            prompt=TokensPrompt(prompt_token_ids=[0]),
            params=sampling_params,
            **inputs,  # type: ignore[arg-type]
        )
        await self._dp_lora_manager.ensure_loaded(final_req.lora_request)
        opener_constraints = (
            opener_structured_outputs,
            sampling_params.structured_outputs
            if isinstance(sampling_params, SamplingParams)
            else None,
        )
        if state_stream:
            final_req.external_req_id = request_id
            final_req.request_id = (
                f"{request_id}-{self._state_stream_id_prefix}-"
                f"{next(self._state_stream_numbers)}"
            )
        else:
            self.input_processor.assign_request_id(final_req)
        internal_req_id = final_req.request_id

        queue = StreamingInputOutputCollector(
            sampling_params.output_kind,
            internal_req_id,
            persistent_state_stream_mode=self.persistent_state_stream_mode,
        )
        if state_stream:
            await self._admit_state_stream(final_req, queue)
            # Every later input continues the stream, the close included.
            final_req.continuation = True
            queue.credits = asyncio.Semaphore(
                self.scheduler_config.max_pending_stream_inputs
            )
            input_stream = _with_credits(input_stream, queue.credits)

        async def handle_inputs():
            cancelled = False
            errored = False
            # An admitted state stream is registered already.
            any_added = state_stream
            try:
                async for input_chunk in input_stream:
                    # Stop once the session has finished (aborted or errored).
                    # There is no await between this check and the ADD send,
                    # so any chunk already sent precedes the engine abort.
                    if any_added and not self.output_processor.has_request(
                        internal_req_id
                    ):
                        break
                    if state_stream and _is_empty_prompt(input_chunk.prompt):
                        raise VLLMValidationError(
                            "An input of this stream carries no content",
                            parameter="prompt",
                        )
                    sp = input_chunk.sampling_params
                    if sp:
                        if state_stream:
                            self._validate_state_stream_input(sp)
                            if input_driven and (
                                (refusal := refused_parameter(sp)) is not None
                            ):
                                raise refusal.to_exception()
                            if isinstance(sp, SamplingParams) and not any(
                                same_structured_outputs(sp.structured_outputs, so)
                                for so in opener_constraints
                            ):
                                raise VLLMValidationError(
                                    "structured_outputs cannot change within a stream",
                                    parameter="structured_outputs",
                                )
                        self._validate_streaming_input_sampling_params(sp)
                    else:
                        sp = sampling_params
                    # TODO(nick): Avoid re-validating reused sampling parameters
                    req = self.input_processor.process_inputs(
                        request_id=internal_req_id,
                        prompt=input_chunk.prompt,
                        params=sp,
                        resumable=True,
                        **inputs,  # type: ignore[arg-type]
                    )
                    req.external_req_id = request_id
                    req.continuation = state_stream
                    if input_driven and input_chunk.sampling_params:
                        assert req.sampling_params is not None
                        assert final_req.sampling_params is not None
                        if (
                            changed := changed_fixed_parameter(
                                req.sampling_params, final_req.sampling_params
                            )
                        ) is not None:
                            raise changed.to_exception()
                    if req.prompt_embeds is not None:
                        raise VLLMValidationError(
                            "prompt_embeds not supported for streaming inputs"
                        )
                    prompt_text, _, _ = extract_prompt_components(
                        self.model_config, input_chunk.prompt
                    )
                    await self._add_request(req, prompt_text, None, 0, queue)
                    any_added = True
            except (asyncio.CancelledError, GeneratorExit):
                cancelled = True
            except Exception as error:
                # Wrap in InputStreamError so generate() can propagate it
                # without wrapping in EngineGenerateError.
                if input_driven:
                    # The read that failed sends no ADD, so no report returns its
                    # credit; the close follows the inputs sent.
                    assert queue.credits is not None
                    queue.credits.release()
                    queue.fail_at_close(InputStreamError(error))
                else:
                    queue.put(InputStreamError(error))
                errored = True
            finally:
                queue._input_stream_task = None
                if state_stream and (cancelled or (errored and not input_driven)):
                    # The output processor drops the stream here, so it ignores the
                    # core's terminal output.
                    if self.output_processor.abort_requests(
                        [internal_req_id], internal=True
                    ):
                        await self.engine_core.abort_requests_async([internal_req_id])
                elif not cancelled:
                    if any_added:
                        # Send empty final request to indicate that inputs have
                        # finished. Don't send if cancelled or if the session
                        # already finished (aborted or errored).
                        if self.output_processor.has_request(internal_req_id):
                            await self._add_request(final_req, None, None, 0, queue)
                    elif not errored:
                        queue.put(STREAM_FINISHED)

        # Ensure output handler is running.
        self._run_output_handler()

        queue._input_stream_task = asyncio.create_task(handle_inputs())
        return queue

    async def _admit_state_stream(
        self, request: EngineCoreRequest, queue: RequestOutputCollector
    ) -> None:
        """Have the engine core admit a persistent-state stream before any of
        its input is read; the admission carries the stream's parameters and
        no prompt."""
        request_id = request.request_id
        admission = msgspec.structs.replace(
            request, prompt_token_ids=[], resumable=True
        )
        self.check_admission(request_id=request_id)
        self.output_processor.add_request(admission, None, None, 0, queue)
        try:
            reason = await self.engine_core.admit_stream_async(admission)
        except BaseException:
            # The engine core may hold the stream already.
            self.output_processor.abort_requests([request_id], internal=True)
            await self.engine_core.abort_requests_async([request_id])
            raise
        if reason is not None:
            self.output_processor.abort_requests([request_id], internal=True)
            if (
                reason == "validation_error"
                and self.persistent_state_stream_mode == "input_driven"
            ):
                # The checks before admission cover every cause core has; the refusal
                # names no parameter.
                raise VLLMValidationError(
                    "The stream's parameters are not supported for this model"
                )
            raise StreamAdmissionError(reason)
        if self.log_requests:
            logger.info("Admitted stream %s.", request_id)

    @staticmethod
    def _validate_state_stream_input(params: SamplingParams | PoolingParams) -> None:
        """Refuse what input streaming refuses for every model, an output kind
        other than DELTA, and parameters whose effect outlives a turn, which
        compaction would change."""
        if not isinstance(params, SamplingParams):
            return
        refused = (
            ("n", params.n > 1),
            ("output_kind", params.output_kind != RequestOutputKind.DELTA),
            ("stop", bool(params.stop)),
            ("presence_penalty", params.presence_penalty != 0),
            ("frequency_penalty", params.frequency_penalty != 0),
            ("repetition_penalty", params.repetition_penalty != 1),
            ("bad_words", bool(params.bad_words)),
            ("prompt_logprobs", params.prompt_logprobs is not None),
            ("thinking_token_budget", params.thinking_token_budget is not None),
        )
        for parameter, is_refused in refused:
            if is_refused:
                raise VLLMValidationError(
                    f"{parameter} is not supported for this model",
                    parameter=parameter,
                )

    def _validate_resumable_request(self) -> None:
        if self.vllm_config.is_mm_encoder_only or self.model_config.is_diffusion:
            raise VLLMValidationError(
                "Resumable requests are not supported for encoder-only or "
                "diffusion models."
            )

    @staticmethod
    def _validate_streaming_input_sampling_params(
        params: SamplingParams | PoolingParams,
    ):
        if (
            not isinstance(params, SamplingParams)
            or params.n > 1
            or params.output_kind == RequestOutputKind.FINAL_ONLY
            or params.stop
        ):
            raise VLLMValidationError(
                "Input streaming not currently supported "
                "for pooling models, n > 1, request_kind = FINAL_ONLY "
                "or with stop strings."
            )

    # TODO: we should support multiple prompts in one call, as you
    # can do with LLM.generate. So that for multi-prompt completion
    # requests we don't need to send multiple messages to core proc,
    # and so we don't need multiple streams which then get
    # re-multiplexed in the API server anyhow.
    async def generate(
        self,
        prompt: EngineCoreRequest
        | PromptType
        | EngineInput
        | AsyncGenerator[StreamingInput, None],
        sampling_params: SamplingParams,
        request_id: str,
        *,
        prompt_text: str | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        session_id: str | None = None,
        kv_hints: KvHintsEnvelope | None = None,
        reasoning_ended: bool | None = None,
        reasoning_parser_kwargs: dict[str, Any] | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        """Main function called by the API server to kick off a request
            * 1) Making an AsyncStream corresponding to the Request.
            * 2) Processing the Input.
            * 3) Adding the Request to the Detokenizer.
            * 4) Adding the Request to the EngineCore (separate process).

        A separate output_handler loop runs in a background AsyncIO task,
        pulling outputs from EngineCore and putting them into the
        per-request AsyncStream.

        The caller of generate() iterates the returned AsyncGenerator,
        returning the RequestOutput back to the caller.

        Note:
            Passing a raw prompt string directly to this method is deprecated.
            Advanced power-users can manually bypass the raw-prompt fallback
            path using the Engine's underlying Renderer pipeline:

            >>> from vllm.inputs import parse_model_prompt
            >>> parsed = parse_model_prompt(self.model_config, "Prompt text")
            >>> params = self.renderer.default_cmpl_tok_params
            >>> (engine_input,) = self.renderer.render_cmpl([parsed], params)
            >>> gen = self.generate(engine_input, sampling_params, request_id)

        """
        q: RequestOutputCollector | None = None
        try:
            q = await self.add_request(
                request_id,
                prompt,
                sampling_params,
                lora_request=lora_request,
                tokenization_kwargs=tokenization_kwargs,
                trace_headers=trace_headers,
                priority=priority,
                data_parallel_rank=data_parallel_rank,
                session_id=session_id,
                kv_hints=kv_hints,
                prompt_text=prompt_text,
                reasoning_ended=reasoning_ended,
                reasoning_parser_kwargs=reasoning_parser_kwargs,
            )

            # The output_handler task pushes items into the queue.
            # This task pulls from the queue and yields to caller.
            finished = False
            while not finished:
                # Note: drain queue without await if possible (avoids
                # task switching under load which helps performance).
                out = q.get_nowait() or await q.get()

                # Note: both OutputProcessor and EngineCore handle their
                # own request cleanup based on finished.
                assert isinstance(out, RequestOutput)
                finished = out.finished
                if out is not STREAM_FINISHED:
                    yield out

        # If the request is disconnected by the client, generate()
        # is cancelled or the generator is garbage collected. So,
        # we abort the request if we end up here.
        except (asyncio.CancelledError, GeneratorExit):
            if q is not None:
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                logger.info("Request %s aborted.", request_id)
            raise

        # Engine is dead. Do not abort since we shut down.
        except EngineDeadError:
            if self.log_requests:
                logger.info("Request %s failed (engine dead).", request_id)
            raise

        # Request validation error or admission control rejection.
        except (VLLMClientError, GracefulHTTPError, GenerationError) as e:
            if q is not None:
                # E.g. a paused engine rejected one child: reclaim its n>1 siblings.
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                logger.info("Request %s failed (bad request): %s.", request_id, e)
            raise

        # Error from input stream generator - propagate directly.
        except InputStreamError as e:
            if q is not None:
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                logger.info("Request %s failed (input error): %s.", request_id, e)
            raise e.cause from e

        # Unexpected error in the generate() task (possibly recoverable).
        except Exception as e:
            if q is not None:
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                try:
                    s = f"{e.__class__.__name__}: {e}"
                except Exception as e2:
                    s = (
                        f"{e.__class__.__name__}: "
                        "error during printing an exception of class"
                        + e2.__class__.__name__
                    )
                logger.info("Request %s failed due to %s.", request_id, s)
            raise EngineGenerateError() from e
        finally:
            if q is not None:
                q.close()

    def _run_output_handler(self):
        """Background loop: pulls from EngineCore and pushes to AsyncStreams."""
        if self.output_handler is not None:
            return

        # Ensure that the task doesn't have a circular ref back to the AsyncLLM
        # object, or else it won't be garbage collected and cleaned up properly.
        engine_core = self.engine_core
        output_processor = self.output_processor
        collect_stats = self.collect_stats
        # We use a mutable list for logger_manager so that it can be updated
        # during elastic EP scaling (see scale_elastic_ep) without creating
        # a circular reference via self.
        self._logger_ref = [self.logger_manager]
        logger_ref = self._logger_ref
        renderer = self.renderer
        # P0 multi-modal sender ("shadow") cache; None for text-only models.
        mm_processor_cache = renderer.mm_processor_cache
        chunk_size = envs.VLLM_V1_OUTPUT_PROC_CHUNK_SIZE

        async def output_handler():
            try:
                while True:
                    # 1) Pull EngineCoreOutputs from the EngineCore.
                    outputs = await engine_core.get_output_async()
                    num_outputs = len(outputs.outputs)

                    iteration_stats = (
                        IterationStats() if (collect_stats and num_outputs) else None
                    )

                    # Split outputs into chunks of at most
                    # VLLM_V1_OUTPUT_PROC_CHUNK_SIZE, so that we don't block the
                    # event loop for too long.
                    engine_core_outputs = outputs.outputs
                    for start in range(0, num_outputs, chunk_size):
                        end = start + chunk_size
                        outputs_slice = engine_core_outputs[start:end]
                        if mm_processor_cache is not None:
                            missing_hashes = [
                                mm_hash
                                for eco in outputs_slice
                                for mm_hash in eco.mm_cache_miss_hashes or ()
                            ]
                            # Mark before publishing errors so even queued
                            # renders invalidate before their next cache lookup.
                            renderer.queue_mm_cache_invalidations(missing_hashes)

                        # 2) Process EngineCoreOutputs.
                        processed_outputs = output_processor.process_outputs(
                            outputs_slice,
                            outputs.timestamp,
                            iteration_stats,
                            weight_version=outputs.weight_version,
                            packed_logprobs=outputs.packed_logprobs,
                            first_output_idx=start,
                        )
                        # NOTE: RequestOutputs are pushed to their queues.
                        assert not processed_outputs.request_outputs

                        # Allow other asyncio tasks to run between chunks
                        if end < num_outputs:
                            await asyncio.sleep(0)

                        # 3) Abort any reqs that finished due to stop strings.
                        if processed_outputs.reqs_to_abort:
                            await engine_core.abort_requests_async(
                                processed_outputs.reqs_to_abort
                            )

                    output_processor.update_scheduler_stats(outputs.scheduler_stats)

                    # 4) Logging.
                    # TODO(rob): make into a coroutine and launch it in
                    # background thread once Prometheus overhead is non-trivial.
                    if logger_ref[0]:
                        logger_ref[0].record(
                            engine_idx=outputs.engine_index,
                            scheduler_stats=outputs.scheduler_stats,
                            iteration_stats=iteration_stats,
                            mm_cache_stats=renderer.stat_mm_cache(),
                        )
            except Exception as e:
                if not isinstance(e, EngineDeadError):
                    logger.exception("AsyncLLM output_handler failed.")
                elif get_elastic_ep_rank_retired():
                    logger.info(
                        "[Elastic EP] Retired rank stopped receiving EngineCore outputs"
                    )
                elif engine_core.resources.stop_requested:
                    logger.info(
                        "Engine core gone during shutdown; output handler exiting"
                    )
                else:
                    logger.exception("AsyncLLM output_handler failed.")
                output_processor.propagate_error(e)

        self.output_handler = asyncio.create_task(output_handler())

    async def abort(
        self, request_id: str | Iterable[str], internal: bool = False
    ) -> None:
        """Abort RequestId in OutputProcessor and EngineCore."""
        request_ids = (
            (request_id,) if isinstance(request_id, str) else as_list(request_id)
        )
        all_request_ids = self.output_processor.abort_requests(request_ids, internal)
        if internal and self.persistent_state and not all_request_ids:
            # A state stream the output processor has dropped may still be held by the
            # engine core.
            all_request_ids = list(request_ids)
        await self.engine_core.abort_requests_async(all_request_ids)

        if self.log_requests:
            logger.info("Aborted request(s) %s.", ",".join(request_ids))

    async def notify_kv_transfer_request_rejected(
        self,
        request_id: str,
        kv_transfer_params: dict[str, Any],
        *,
        data_parallel_rank: int | None = None,
    ) -> None:
        """Submit a pre-aborted request so the connector's request_finished
        hook runs to free any pre-admission KV-transfer resources (e.g. NIXL
        prefill blocks pinned on the P node)."""
        request = EngineCoreRequest(
            request_id=request_id,
            prompt_token_ids=[0],
            mm_features=None,
            sampling_params=SamplingParams(
                max_tokens=1,
                extra_args={"kv_transfer_params": dict(kv_transfer_params)},
                watermarking=False,
            ),
            pooling_params=None,
            arrival_time=time.time(),
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=data_parallel_rank,
            abort_immediately=True,
        )
        await self.engine_core.add_request_async(request)

    async def pause_generation(
        self,
        *,
        mode: PauseMode = "abort",
        clear_cache: bool = True,
    ) -> None:
        """Pause generation to allow model weight updates.

        Mode handling (abort / wait / keep) and cache clearing are done in
        the engine, apart from the frontend multimodal processor cache. In
        `abort` and `wait` mode, new requests are rejected
        with `RetryableRequestError` from when the pause starts until
        `resume_generation`; `keep` accepts and queues them.

        Args:
            mode: How to handle in-flight requests:
                - `"abort"`: Abort all in-flight requests immediately
                  (default).
                - `"wait"`: Wait for in-flight requests to complete.
                - `"keep"`: Freeze requests in queue; they resume on
                  `resume_generation`.
            clear_cache: Whether to clear KV cache and prefix cache after
                draining. Set to `False` to preserve cache for faster resume.
                With `mode="keep"`, `clear_cache=True` preempts the running
                requests, which are recomputed on resume, and
                `clear_cache=False` leaves them in place. Either way the
                multimodal processor cache is kept for the requests still
                queued.

        """
        if clear_cache and mode != "keep":
            await self.renderer.clear_mm_cache_async()
        await self.engine_core.pause_generation_async(
            mode=mode, clear_cache=clear_cache
        )
        # Small sleep to help ensure that final outputs from any in-flight requests are
        # returned prior to this method returning. These outputs come out of the engine
        # prior to the wait-for-idle completion event, but involve additional async
        # tasks in output processing.
        # Note that this is not required for correctness, just more intuitive ordering
        # of events from caller's pov.
        await asyncio.sleep(0.02)

    async def resume_generation(self) -> None:
        """Resume generation after `pause_generation`."""
        await self.engine_core.resume_scheduler_async()

    async def is_paused(self) -> bool:
        """Return whether the engine is currently paused."""
        return await self.engine_core.is_scheduler_paused_async()

    async def encode(
        self,
        prompt: PromptType | EngineInput,
        pooling_params: PoolingParams,
        request_id: str,
        lora_request: LoRARequest | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        tokenization_kwargs: dict[str, Any] | None = None,
        reasoning_ended: bool | None = None,
    ) -> AsyncGenerator[PoolingRequestOutput, None]:
        """Main function called by the API server to kick off a request
            * 1) Making an AsyncStream corresponding to the Request.
            * 2) Processing the Input.
            * 3) Adding the Request to the EngineCore (separate process).

        A separate output_handler loop runs in a background AsyncIO task,
        pulling outputs from EngineCore and putting them into the
        per-request AsyncStream.

        The caller of generate() iterates the returned AsyncGenerator,
        returning the RequestOutput back to the caller.
        """
        q: RequestOutputCollector | None = None
        try:
            q = await self.add_request(
                request_id,
                prompt,
                pooling_params,
                lora_request=lora_request,
                tokenization_kwargs=tokenization_kwargs,
                trace_headers=trace_headers,
                priority=priority,
                reasoning_ended=reasoning_ended,
            )

            # The output_handler task pushes items into the queue.
            # This task pulls from the queue and yields to caller.
            finished = False
            while not finished:
                # Note: drain queue without await if possible (avoids
                # task switching under load which helps performance).
                out = q.get_nowait() or await q.get()
                assert isinstance(out, PoolingRequestOutput)
                # Note: both OutputProcessor and EngineCore handle their
                # own request cleanup based on finished.
                finished = out.finished
                yield out

        # If the request is disconnected by the client, generate()
        # is cancelled. So, we abort the request if we end up here.
        except asyncio.CancelledError:
            if q is not None:
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                logger.info("Request %s aborted.", request_id)
            raise

        # Engine is dead. Do not abort since we shut down.
        except EngineDeadError:
            if self.log_requests:
                logger.info("Request %s failed (engine dead).", request_id)
            raise

        # Request validation error or admission control rejection.
        except (VLLMClientError, GracefulHTTPError, GenerationError):
            if self.log_requests:
                logger.info("Request %s failed (bad request).", request_id)
            raise

        # Unexpected error in the generate() task (possibly recoverable).
        except Exception as e:
            if q is not None:
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                logger.info("Request %s failed.", request_id)
            raise EngineGenerateError() from e
        finally:
            if q is not None:
                q.close()

    @property
    def tokenizer(self) -> TokenizerLike | None:
        return self.renderer.tokenizer

    def get_tokenizer(self) -> TokenizerLike:
        return self.renderer.get_tokenizer()

    async def is_tracing_enabled(self) -> bool:
        return self.observability_config.otlp_traces_endpoint is not None

    async def do_log_stats(self) -> None:
        if self.logger_manager:
            self.logger_manager.log()

    async def check_health(self) -> None:
        logger.debug("Called check_health.")
        if get_elastic_ep_rank_retired():
            return
        if self.errored:
            raise self.dead_error

    async def check_health_generate(self, timeout_s: float) -> None:
        """Check that every EngineCore can run the model.

        Each EngineCore reports whether it is sleeping or busy; an idle one
        runs a forward probe.

        Args:
            timeout_s: How long to wait for each EngineCore before reporting
                `probe_timeout`.

        Raises:
            EngineDeadError: If the EngineCore is dead.
            EngineUnhealthyError: If the engine is not ready. `reason` and
                `details` describe why.

        """
        await self.check_health()
        engine_ranks = self.engine_core.get_engine_ranks()
        tasks = {rank: self._health_probe_task(rank) for rank in engine_ranks}
        # asyncio.wait never cancels the probes, so a caller timing out or
        # disconnecting leaves them running for the next caller.
        await asyncio.wait(tasks.values(), timeout=timeout_s)
        self._raise_if_unhealthy(tasks, timeout_s)

    def _health_probe_task(self, engine_rank: int) -> asyncio.Task[EngineHealthState]:
        """Concurrent `/health_generate` callers share one in-flight probe per
        engine."""
        task = self._health_probe_tasks.get(engine_rank)
        if task is None or task.done():
            task = asyncio.create_task(
                self.engine_core.check_health_generate_async(engine_rank)
            )
            task.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            self._health_probe_tasks[engine_rank] = task
        return task

    def _raise_if_unhealthy(
        self,
        tasks: dict[int, asyncio.Task[EngineHealthState]],
        timeout: float,
    ) -> None:
        states: dict[int, EngineHealthState] = {}
        timed_out: list[int] = []
        failed: dict[int, BaseException] = {}
        for rank, task in tasks.items():
            if not task.done():
                timed_out.append(rank)
                continue
            if self._health_probe_tasks.get(rank) is task:
                del self._health_probe_tasks[rank]
            exc = asyncio.CancelledError() if task.cancelled() else task.exception()
            if isinstance(exc, EngineDeadError):
                raise exc
            if exc is not None:
                failed[rank] = exc
            else:
                states[rank] = task.result()

        def ranks_in(state: EngineHealthState) -> list[int]:
            return [rank for rank, s in states.items() if s == state]

        if sleeping := ranks_in(EngineHealthState.SLEEPING):
            raise EngineSleepingError(
                f"Engine is sleeping or paused (engine ranks: {sleeping})",
                engine_ranks=sleeping,
            )
        if timed_out:
            raise EngineUnhealthyError(
                f"Health check timed out after {timeout:g}s "
                f"(engine ranks: {timed_out})",
                reason="probe_timeout",
                engine_ranks=timed_out,
                timeout_s=timeout,
            )
        if failed:
            raise EngineUnhealthyError(
                f"Health check failed (engine ranks: {list(failed)})",
                reason="probe_failed",
                engine_ranks=list(failed),
                error=repr(next(iter(failed.values()))),
            )

    async def start_profile(
        self,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict[str, Any] | None = None,
    ) -> None:
        async with self._profile_lock:
            if self._profile_session_guard_enabled and self._profile_session_active:
                raise ProfilerAlreadyActiveError()
            validate_profile_prefix(profile_prefix)
            validate_profile_iteration_bounds(delay_iterations, max_iterations)

            if self._profile_session_guard_enabled:
                self._profile_session_active = True
            # A cancelled start may still take effect, so only a reported
            # engine failure clears the session; otherwise /stop_profile is needed.
            try:
                await self.engine_core.profile_async(
                    True,
                    profile_prefix,
                    delay_iterations,
                    max_iterations,
                    profiler_kwargs=profiler_kwargs,
                )
            except Exception:
                self._profile_session_active = False
                raise
            if self.profiler is not None:
                if not self._frontend_profiler_injected:
                    worker_name = self._frontend_profiler_worker_name
                    if profile_prefix is not None:
                        worker_name = f"{profile_prefix}_{worker_name}"
                    self.profiler.set_output_name(worker_name)
                await asyncio.to_thread(self.profiler.start)

    async def stop_profile(self) -> None:
        async with self._profile_lock:
            coros = [self.engine_core.profile_async(False)]
            if self.profiler is not None:
                coros.append(asyncio.to_thread(self.profiler.stop))
            await asyncio.gather(*coros)
            self._profile_session_active = False

    async def reset_mm_cache(self) -> None:
        # Join the background MM warmup first: the mm_processor_cache is not
        # safe for concurrent access with its apply/clear.
        self.renderer._join_mm_warmup()
        await self.renderer.clear_mm_cache_async()
        await self.engine_core.reset_mm_cache_async()

    async def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        return await self.engine_core.reset_prefix_cache_async(
            reset_running_requests, reset_connector
        )

    async def reset_encoder_cache(self) -> None:
        await self.engine_core.reset_encoder_cache_async()

    async def sleep(
        self, level: int = 1, mode: PauseMode = "abort", reset_connector: bool = True
    ) -> None:
        if level >= 1:
            await self.renderer.clear_mm_cache_async()
        await self.engine_core.sleep_async(level, mode, reset_connector)

        if self.logger_manager is not None:
            self.logger_manager.record_sleep_state(1, level)

    async def release_kv_cache_memory(self, reset_connector: bool = True) -> None:
        await self.renderer.clear_mm_cache_async()
        await self.engine_core.release_kv_cache_memory_async(reset_connector)

        if self.logger_manager is not None:
            self.logger_manager.record_sleep_state(1, 0)

    async def wake_up(self, tags: list[str] | None = None) -> bool:
        fully_awake = await self.engine_core.wake_up_async(tags)

        if self.logger_manager is not None and fully_awake:
            self.logger_manager.record_sleep_state(0, 0)

        return fully_awake

    async def checkpoint_prepare(
        self, mode: PauseMode = "wait", release_weights: bool = False
    ) -> str | None:
        refusal = await self.engine_core.checkpoint_prepare_async(mode, release_weights)
        if refusal is None:
            # Preparing resets the engine's multimodal cache.
            await self.renderer.clear_mm_cache_async()
        return refusal

    async def checkpoint_restore(self) -> None:
        await self.engine_core.checkpoint_restore_async()

    async def checkpoint_state(self) -> tuple[CheckpointState, str | None]:
        return await self.engine_core.checkpoint_state_async()

    async def is_sleeping(self) -> bool:
        return await self.engine_core.is_sleeping_async()

    async def compute_weight_checksums(
        self, model: str = "target"
    ) -> list[dict[str, str]]:
        return await self.engine_core.compute_weight_checksums_async(model)

    async def add_lora(self, lora_request: LoRARequest) -> bool:
        """Load a new LoRA adapter into the engine for future requests."""
        return await self._dp_lora_manager.add_lora(lora_request)

    async def remove_lora(self, lora_id: int) -> bool:
        """Remove an already loaded LoRA adapter."""
        return await self._dp_lora_manager.remove_lora(lora_id)

    async def list_loras(self) -> set[int]:
        """List all registered adapters."""
        return await self.engine_core.list_loras_async()

    async def pin_lora(self, lora_id: int) -> bool:
        """Prevent an adapter from being evicted."""
        return await self.engine_core.pin_lora_async(lora_id)

    async def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ):
        """Perform a collective RPC call to the given path."""
        return await self.engine_core.collective_rpc_async(
            method, timeout, args, kwargs
        )

    async def wait_for_requests_to_drain(self, drain_timeout: int = 300):
        """Wait for all requests to be drained."""
        start_time = time.time()
        while time.time() - start_time < drain_timeout:
            if not self.engine_core.dp_engines_running():
                logger.info("Engines are idle, requests have been drained")
                return

            logger.info("Engines are still running, waiting for requests to drain...")
            await asyncio.sleep(1)  # Wait 1 second before checking again

        raise TimeoutError(
            f"Timeout reached after {drain_timeout} seconds "
            "waiting for requests to drain."
        )

    async def _drain_requests_for_elastic_ep(self, drain_timeout: int) -> None:
        try:
            logger.info(
                "VLLM_ELASTIC_EP_DRAIN_REQUESTS is set, "
                "waiting for requests to drain before scaling"
            )
            await self.wait_for_requests_to_drain(drain_timeout)
        except BaseException as e:
            if self.vllm_config.parallel_config.data_parallel_external_lb:
                await self.engine_core.abort_external_elastic_ep(
                    str(e) or type(e).__name__
                )
            else:
                set_scaling_elastic_ep(False)
            raise

    async def scale_elastic_ep(
        self, new_data_parallel_size: int, drain_timeout: int = 300
    ):
        """Scale the elastic EP data parallel size."""
        async with self._elastic_ep_lock:
            await self._scale_elastic_ep(new_data_parallel_size, drain_timeout)

    async def _scale_elastic_ep(
        self, new_data_parallel_size: int, drain_timeout: int
    ) -> None:
        parallel_config = self.vllm_config.parallel_config
        old_data_parallel_size = parallel_config.data_parallel_size
        if old_data_parallel_size == new_data_parallel_size:
            logger.info(
                "Data parallel size is already %s, skipping scale",
                new_data_parallel_size,
            )
            return

        # recreate stat loggers before the new engines start: they send
        # scheduler stats as soon as they come up.
        if new_data_parallel_size > old_data_parallel_size and self.log_stats:
            # TODO(rob): fix this after talking with Ray team.
            # This resets all the prometheus metrics since we
            # unregister during initialization. Need to understand
            # the intended behavior here better.
            self.logger_manager = self._new_logger_manager(
                engine_idxs=list(range(new_data_parallel_size))
            )
            # Update the mutable ref so output_handler picks up the
            # new logger without creating a circular reference via self.
            if hasattr(self, "_logger_ref"):
                self._logger_ref[0] = self.logger_manager
            self.logger_manager.log_engine_initialized()

        await self.engine_core.prepare_elastic_ep(new_data_parallel_size)

        set_scaling_elastic_ep(True)
        if envs.VLLM_ELASTIC_EP_DRAIN_REQUESTS:
            await self._drain_requests_for_elastic_ep(drain_timeout)

        rank_will_retire = (
            parallel_config.data_parallel_external_lb
            and new_data_parallel_size < old_data_parallel_size
            and parallel_config.data_parallel_rank >= new_data_parallel_size
        )
        if rank_will_retire:
            set_elastic_ep_rank_retired(True)

        commit_succeeded = False
        try:
            await self.engine_core.commit_elastic_ep()
            parallel_config.data_parallel_size = new_data_parallel_size
            commit_succeeded = True
            if rank_will_retire:
                logger.info(
                    "[Elastic EP] Data-parallel rank %s is retired and awaiting "
                    "external process shutdown",
                    parallel_config.data_parallel_rank,
                )
        finally:
            if rank_will_retire and not commit_succeeded:
                set_elastic_ep_rank_retired(False)
            # A failed commit may leave engines partially reconfigured or paused.
            if commit_succeeded:
                set_scaling_elastic_ep(False)

    async def get_external_elastic_ep_status(
        self,
    ) -> dict[str, str | int | None] | None:
        return await self.engine_core.get_external_elastic_ep_status()

    async def handle_fault(
        self, fault_tolerance_request: FaultToleranceRequest
    ) -> FaultToleranceResult:
        """Send fault tolerance instruction to the engine."""
        return await self.engine_core.handle_fault(fault_tolerance_request)

    async def get_status(self):
        return await self.engine_core.get_status()

    @property
    def is_running(self) -> bool:
        # Is None before the loop is started.
        return self.output_handler is None or not self.output_handler.done()

    @property
    def is_stopped(self) -> bool:
        return self.errored

    @property
    def errored(self) -> bool:
        return self.engine_core.resources.engine_dead or not self.is_running

    @property
    def should_keep_api_server_alive(self) -> bool:
        return get_elastic_ep_rank_retired()

    @property
    def dead_error(self) -> BaseException:
        return EngineDeadError()

    async def init_weight_transfer_engine(
        self, request: WeightTransferInitRequest
    ) -> None:
        """Initialize weight transfer for RL training.

        Args:
            request: Weight transfer initialization request with backend-specific info

        """
        await self.collective_rpc(
            "init_weight_transfer_engine", kwargs={"init_info": request.init_info}
        )

    async def shutdown_weight_transfer_engine(self) -> None:
        """Release the trainer connection without shutting down inference."""
        await self.collective_rpc("shutdown_weight_transfer_engine")

    async def stage_weights(self, request: WeightTransferUpdateRequest) -> None:
        """Stage the next version on every worker while the engine keeps serving.

        Returns once all workers have finished staging.
        """
        await self.engine_core.stage_weights_async(request.update_info)
        await self._wait_for_staging()

    async def _wait_for_staging(self) -> None:
        # Workers can't hold an RPC reply open without stalling execute_model,
        # so poll a status RPC. Each poll costs a step of async-scheduling
        # overlap, hence the long interval.
        while not staging_finished(await self.engine_core.staging_status_async()):
            await asyncio.sleep(_STAGING_POLL_INTERVAL_S)

    async def start_weight_update(self) -> None:
        """Start a new weight update."""
        # Check staging on all ranks first, so a failed stage raises before any
        # rank starts.
        await self._wait_for_staging()
        await self.collective_rpc("start_weight_update")

    async def start_draft_weight_update(self) -> None:
        """Start a new weight update targeting the speculative draft model."""
        await self._wait_for_staging()
        await self.collective_rpc("start_draft_weight_update")

    async def update_weights(self, request: WeightTransferUpdateRequest) -> None:
        """Batched weight update for RL training.

        Args:
            request: Weight update request with backend-specific update info

        """
        await self.collective_rpc(
            "update_weights", kwargs={"update_info": request.update_info}
        )

    async def finish_weight_update(self, weight_version: str | None = None) -> None:
        """Finish the weight update and optionally commit its version (idempotent)."""
        await self.engine_core.finish_weight_update_async(weight_version)

    async def update_weight_version(self, new_version: str) -> None:
        """Set the weight version without updating weights."""
        await self.engine_core.set_weight_version_async(new_version)

    async def get_weight_version(self) -> str:
        """Return the latest committed weight version."""
        return await self.engine_core.get_weight_version_async()

    async def get_weight_info(self) -> tuple[str, WeightUpdateState]:
        """Return the committed weight version and weight update state."""
        return await self.engine_core.get_weight_info_async()

    def get_kv_event_sources(self) -> dict[int, KVEventsConfig]:
        return self.engine_core.get_kv_event_sources()
