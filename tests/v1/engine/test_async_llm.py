# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from http import HTTPStatus
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, call

import pytest

import vllm.v1.engine.async_llm as async_llm_module
from vllm import PoolingParams, SamplingParams
from vllm.assets.image import ImageAsset, ImageAssetName
from vllm.config import LoggingConfig, ProfilerConfig, VllmConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.exceptions import (
    ProfilerAlreadyActiveError,
    RetryableRequestError,
    VLLMValidationError,
)
from vllm.inputs import PromptType
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.platforms import current_platform
from vllm.profiler.wrapper import (
    _DEFAULT_TORCH_PROFILER_ACTIVITIES,
    WorkerProfiler,
)
from vllm.sampling_params import RequestOutputKind
from vllm.utils.torch_utils import set_default_torch_num_threads
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import (
    OutputProcessorOutput,
    RequestOutputCollector,
)
from vllm.v1.metrics.loggers import (
    AggregatedLoggingStatLogger,
    LoggingStatLogger,
    PerEngineStatLoggerAdapter,
    PrometheusStatLogger,
)

if not (current_platform.is_cuda() or current_platform.is_xpu()):
    pytest.skip(
        reason="V1 currently only supported on CUDA/XPU.", allow_module_level=True
    )

DEVICE_ACTIVITY = _DEFAULT_TORCH_PROFILER_ACTIVITIES[current_platform.device_type][-1]

TEXT_ENGINE_ARGS = AsyncEngineArgs(
    model="meta-llama/Llama-3.2-1B-Instruct",
    enforce_eager=True,
)

VISION_ENGINE_ARGS = AsyncEngineArgs(
    model="Qwen/Qwen2-VL-2B-Instruct", enforce_eager=True
)

TEXT_PROMPT = "Hello my name is Robert and"

VISION_PROMPT_TEMPLATE = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>"
    "\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "What is in the image?<|im_end|>\n"
    "<|im_start|>assistant\n"
)
VISION_PROMPT = {
    "prompt": VISION_PROMPT_TEMPLATE,
    "multi_modal_data": {"image": ImageAsset("stop_sign").pil_image},
}


async def _generate(engine: AsyncLLM, request_id: str, n: int = 1) -> RequestOutput:
    async def run() -> RequestOutput:
        async for out in engine.generate(  # noqa: B007
            request_id=request_id,
            prompt=TEXT_PROMPT,
            sampling_params=SamplingParams(max_tokens=5, n=n),
        ):
            pass
        return out

    return await asyncio.wait_for(run(), timeout=60)


def _mock_async_llm_dependencies(monkeypatch: pytest.MonkeyPatch):
    renderer = MagicMock()
    engine_core = MagicMock()
    engine_core.profile_async = AsyncMock()
    monkeypatch.setattr(
        async_llm_module, "maybe_register_config_serialize_by_value", MagicMock()
    )
    monkeypatch.setattr(
        async_llm_module,
        "load_stat_logger_plugin_factories",
        MagicMock(return_value=[]),
    )
    monkeypatch.setattr(
        async_llm_module,
        "renderer_from_config",
        MagicMock(return_value=renderer),
    )
    monkeypatch.setattr(async_llm_module, "InputProcessor", MagicMock())
    monkeypatch.setattr(async_llm_module, "OutputProcessor", MagicMock())
    monkeypatch.setattr(
        async_llm_module.EngineCoreClient,
        "make_async_mp_client",
        MagicMock(return_value=engine_core),
    )
    return engine_core


def _mock_vllm_config() -> MagicMock:
    vllm_config = MagicMock()
    vllm_config.lora_config = None
    vllm_config.logging_config = LoggingConfig()
    vllm_config.observability_config.otlp_traces_endpoint = None
    vllm_config.scheduler_config.stream_interval = 1
    return vllm_config


def test_tracing_collects_stats_without_stat_loggers(
    monkeypatch: pytest.MonkeyPatch,
):
    """Tracing needs request stats, but disabled stat logging keeps the console
    and Prometheus stat loggers off."""
    vllm_config = _mock_vllm_config()
    vllm_config.observability_config.otlp_traces_endpoint = "localhost:4317"
    vllm_config.profiler_config.should_profile_frontend = False
    _mock_async_llm_dependencies(monkeypatch)
    monkeypatch.setattr(async_llm_module, "init_tracer", MagicMock())

    engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)

    assert engine.logger_manager is None
    output_processor = cast(MagicMock, async_llm_module.OutputProcessor)
    assert output_processor.call_args.kwargs["collect_stats"]
    make_client = async_llm_module.EngineCoreClient.make_async_mp_client
    assert make_client.call_args.kwargs["collect_stats"]


@pytest.mark.parametrize("method", ["generate", "encode"])
def test_retryable_request_error_reaches_caller(
    monkeypatch: pytest.MonkeyPatch, method: str
):
    """A retryable engine rejection (e.g. while paused) reaches the caller as
    is, not wrapped as an engine failure."""
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config.should_profile_frontend = False
    engine_core = _mock_async_llm_dependencies(monkeypatch)
    engine_core.abort_requests_async = AsyncMock()
    engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)
    collector = MagicMock(request_id="r")
    collector.get_nowait.return_value = None
    collector.get = AsyncMock(side_effect=RetryableRequestError("paused"))
    monkeypatch.setattr(engine, "add_request", AsyncMock(return_value=collector))
    params = SamplingParams() if method == "generate" else PoolingParams(task="embed")

    async def run():
        async for _ in getattr(engine, method)(TEXT_PROMPT, params, "r"):
            pass

    with pytest.raises(RetryableRequestError):
        asyncio.run(run())


def test_output_handler_yields_between_queued_engine_outputs(
    monkeypatch: pytest.MonkeyPatch,
):
    """A backlog of engine outputs must yield once the yield interval has
    elapsed so other tasks on the event loop are not starved, without yielding
    on earlier steps within the interval."""
    monkeypatch.setenv("VLLM_V1_OUTPUT_PROC_YIELD_INTERVAL_S", "10")
    if hasattr(async_llm_module.envs.__getattr__, "cache_clear"):
        async_llm_module.envs.__getattr__.cache_clear()
    real_monotonic = time.monotonic
    elapsed = 0.0
    monkeypatch.setattr(
        async_llm_module.time, "monotonic", lambda: real_monotonic() + elapsed
    )
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config.should_profile_frontend = False
    engine_core = _mock_async_llm_dependencies(monkeypatch)

    def process_outputs(*args, **kwargs):
        nonlocal elapsed
        elapsed += 6.0
        return OutputProcessorOutput(request_outputs=[], reqs_to_abort=[])

    async def run() -> int:
        backlog: asyncio.Queue[EngineCoreOutputs] = asyncio.Queue()
        for _ in range(3):
            backlog.put_nowait(
                EngineCoreOutputs(
                    outputs=[EngineCoreOutput(request_id="r", new_token_ids=[0])]
                )
            )
        engine_core.get_output_async = backlog.get
        engine_core.outputs_queue = backlog

        async def queued_when_another_task_runs() -> int:
            return backlog.qsize()

        # Created inside the event loop, so the output handler starts here.
        engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)
        output_processor = cast(MagicMock, engine.output_processor)
        output_processor.process_outputs.side_effect = process_outputs
        other_task = asyncio.create_task(queued_when_another_task_runs())
        try:
            return await asyncio.wait_for(other_task, timeout=60)
        finally:
            engine.shutdown()

    # Stays on the loop after step 1 (6 s < 10 s), yields after step 2 (12 s >= 10 s).
    assert asyncio.run(run()) == 1


def test_output_handler_backlog_merges_stream_deltas(
    monkeypatch: pytest.MonkeyPatch,
):
    """While engine outputs are queued, steps processed within one yield
    interval merge their streaming deltas before the handler yields."""
    monkeypatch.setenv("VLLM_V1_OUTPUT_PROC_YIELD_INTERVAL_S", "10")
    if hasattr(async_llm_module.envs.__getattr__, "cache_clear"):
        async_llm_module.envs.__getattr__.cache_clear()
    real_monotonic = time.monotonic
    elapsed = 0.0
    monkeypatch.setattr(
        async_llm_module.time, "monotonic", lambda: real_monotonic() + elapsed
    )
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config.should_profile_frontend = False
    engine_core = _mock_async_llm_dependencies(monkeypatch)
    collector = RequestOutputCollector(RequestOutputKind.DELTA, "r")

    def process_outputs(outputs: list[EngineCoreOutput], *args, **kwargs):
        nonlocal elapsed
        elapsed += 6.0
        for output in outputs:
            completion = CompletionOutput(
                index=0,
                text="",
                token_ids=output.new_token_ids,
                cumulative_logprob=None,
                logprobs=None,
            )
            collector.put(
                RequestOutput(
                    request_id="r",
                    prompt=None,
                    prompt_token_ids=None,
                    prompt_logprobs=None,
                    outputs=[completion],
                    finished=output.finish_reason is not None,
                )
            )
        return OutputProcessorOutput(request_outputs=[], reqs_to_abort=[])

    async def run() -> list[list[int]]:
        backlog: asyncio.Queue[EngineCoreOutputs] = asyncio.Queue()
        for token_id, finish_reason in enumerate([None, None, FinishReason.LENGTH]):
            output = EngineCoreOutput(
                request_id="r", new_token_ids=[token_id], finish_reason=finish_reason
            )
            backlog.put_nowait(EngineCoreOutputs(outputs=[output]))
        engine_core.get_output_async = backlog.get
        engine_core.outputs_queue = backlog

        engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)
        output_processor = cast(MagicMock, engine.output_processor)
        output_processor.process_outputs.side_effect = process_outputs
        monkeypatch.setattr(engine, "add_request", AsyncMock(return_value=collector))
        try:
            return [
                list(out.outputs[0].token_ids)
                async for out in engine.generate(TEXT_PROMPT, SamplingParams(), "r")
            ]
        finally:
            engine.shutdown()

    assert asyncio.run(run()) == [[0, 1], [2]]


def test_cuda_profiler_requests_reach_engine_core(monkeypatch: pytest.MonkeyPatch):
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config.profiler = "cuda"
    vllm_config.profiler_config.ignore_frontend = False
    vllm_config.profiler_config.should_profile_frontend = False
    engine_core = _mock_async_llm_dependencies(monkeypatch)

    engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)

    async def profile():
        await engine.start_profile()
        await engine.stop_profile()

    asyncio.run(profile())

    assert engine.profiler is None
    engine_core.profile_async.assert_has_awaits(
        [call(True, None, None, None, profiler_kwargs=None), call(False)]
    )


def test_cuda_only_torch_profiler_skips_frontend_cpu_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config.profiler = "torch"
    vllm_config.profiler_config.ignore_frontend = False
    vllm_config.profiler_config.torch_profiler_activities = [DEVICE_ACTIVITY]
    vllm_config.profiler_config.should_profile_frontend = False
    _mock_async_llm_dependencies(monkeypatch)
    profiler = MagicMock()
    monkeypatch.setattr(async_llm_module, "create_frontend_profiler", profiler)

    engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)

    assert engine.profiler is None
    profiler.assert_not_called()


def test_profile_forwards_overrides_rejects_duplicate_and_allows_restart(
    monkeypatch: pytest.MonkeyPatch,
):
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config.should_profile_frontend = False
    engine_core = _mock_async_llm_dependencies(monkeypatch)

    engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)

    async def profile():
        for kwargs in (
            {"profile_prefix": "../trace"},
            {"delay_iterations": -1},
            {"max_iterations": -1},
        ):
            with pytest.raises(ValueError):
                await engine.start_profile(**kwargs)
        await engine.start_profile(
            "session",
            delay_iterations=5,
            max_iterations=2,
            profiler_kwargs={"record_shapes": True},
        )
        with pytest.raises(ProfilerAlreadyActiveError) as exc_info:
            await engine.start_profile("duplicate")
        assert exc_info.value.http_status == HTTPStatus.CONFLICT
        await engine.stop_profile()
        await engine.start_profile("next-session")
        await engine.stop_profile()

    asyncio.run(profile())

    engine_core.profile_async.assert_has_awaits(
        [
            call(
                True,
                "session",
                5,
                2,
                profiler_kwargs={"record_shapes": True},
            ),
            call(False),
            call(True, "next-session", None, None, profiler_kwargs=None),
            call(False),
        ]
    )


def test_stop_profile_waits_for_inflight_start(monkeypatch: pytest.MonkeyPatch):
    vllm_config = _mock_vllm_config()
    engine_core = _mock_async_llm_dependencies(monkeypatch)
    events: list[str] = []
    frontend_profiler = MagicMock()
    frontend_profiler.start.side_effect = lambda: events.append("frontend_start")
    frontend_profiler.stop.side_effect = lambda: events.append("frontend_stop")

    engine = AsyncLLM(
        vllm_config,
        MagicMock(),
        log_stats=False,
        profiler=frontend_profiler,
    )

    async def profile():
        start_rpc_entered = asyncio.Event()
        release_start_rpc = asyncio.Event()

        async def profile_async(is_start, *args, **kwargs):
            if is_start:
                start_rpc_entered.set()
                await release_start_rpc.wait()
                events.append("engine_start_done")
            else:
                events.append("engine_stop")

        engine_core.profile_async.side_effect = profile_async

        start_task = asyncio.create_task(engine.start_profile())
        await start_rpc_entered.wait()

        stop_task = asyncio.create_task(engine.stop_profile())
        await asyncio.sleep(0)
        release_start_rpc.set()
        await asyncio.wait_for(asyncio.gather(start_task, stop_task), timeout=5)

    asyncio.run(profile())

    assert events[:2] == ["engine_start_done", "frontend_start"]
    assert sorted(events[2:]) == ["engine_stop", "frontend_stop"]
    assert engine._profile_session_active is False


@pytest.mark.parametrize("failure", ["error", "cancel"])
def test_interrupted_engine_profile_start_skips_frontend_profiler(
    monkeypatch: pytest.MonkeyPatch, failure: str
):
    """The frontend trace starts only after the engine start succeeds. A
    cancelled start may still reach the engine, so it keeps the session active
    until /stop_profile."""
    vllm_config = _mock_vllm_config()
    engine_core = _mock_async_llm_dependencies(monkeypatch)
    frontend_profiler = MagicMock()
    engine = AsyncLLM(
        vllm_config,
        MagicMock(),
        log_stats=False,
        profiler=frontend_profiler,
    )

    async def profile():
        start_rpc_entered = asyncio.Event()

        async def profile_async(is_start, *args, **kwargs):
            if not is_start:
                return
            start_rpc_entered.set()
            if failure == "error":
                raise RuntimeError("engine profiler failed to start")
            await asyncio.Event().wait()

        engine_core.profile_async.side_effect = profile_async

        start_task = asyncio.create_task(engine.start_profile())
        await start_rpc_entered.wait()
        if failure == "cancel":
            start_task.cancel()
        expected = RuntimeError if failure == "error" else asyncio.CancelledError
        with pytest.raises(expected):
            await start_task

        assert engine._profile_session_active is (failure == "cancel")
        await engine.stop_profile()
        assert engine._profile_session_active is False

    asyncio.run(profile())

    frontend_profiler.start.assert_not_called()


class _BlockingStartProfiler(WorkerProfiler):
    def __init__(self) -> None:
        self.in_start = threading.Event()
        self.release_start = threading.Event()
        self.stop_call_count = 0
        super().__init__(
            ProfilerConfig(profiler="torch", torch_profiler_dir="/tmp/mock")
        )

    def _start(self) -> None:
        self.in_start.set()
        if not self.release_start.wait(timeout=5):
            raise TimeoutError("start was never released")

    def _stop(self) -> None:
        self.stop_call_count += 1


def test_stop_after_cancelled_frontend_start_stops_frontend_profiler(
    monkeypatch: pytest.MonkeyPatch,
):
    """Cancelling start_profile while the frontend profiler is starting keeps
    the session active, and the next stop_profile still stops the backend."""
    vllm_config = _mock_vllm_config()
    engine_core = _mock_async_llm_dependencies(monkeypatch)
    frontend_profiler = _BlockingStartProfiler()
    engine = AsyncLLM(
        vllm_config,
        MagicMock(),
        log_stats=False,
        profiler=frontend_profiler,
    )

    async def profile():
        try:
            start_task = asyncio.create_task(engine.start_profile())
            assert await asyncio.to_thread(frontend_profiler.in_start.wait, 5)
            start_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await start_task
            assert engine._profile_session_active is True

            stop_task = asyncio.create_task(engine.stop_profile())
            done, _ = await asyncio.wait({stop_task}, timeout=0.1)
            assert not done, "stop_profile did not wait for the in-flight start"
            frontend_profiler.release_start.set()
            await asyncio.wait_for(stop_task, timeout=5)
        finally:
            frontend_profiler.release_start.set()

    asyncio.run(profile())

    assert frontend_profiler.stop_call_count == 1
    assert frontend_profiler._active is False
    assert frontend_profiler._running is False
    assert engine._profile_session_active is False
    assert engine_core.profile_async.await_args_list == [
        call(True, None, None, None, profiler_kwargs=None),
        call(False),
    ]


def test_multi_client_profile_uses_idempotent_engine_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config = ProfilerConfig(
        profiler="torch",
        torch_profiler_dir=str(tmp_path),
        torch_profiler_activities=["CPU"],
    )
    engine_core = _mock_async_llm_dependencies(monkeypatch)
    profiler = MagicMock()
    monkeypatch.setattr(async_llm_module, "create_frontend_profiler", profiler)
    engines = [
        AsyncLLM(
            vllm_config,
            MagicMock(),
            log_stats=False,
            client_count=2,
            client_index=client_index,
        )
        for client_index in range(2)
    ]

    assert all(engine.profiler is None for engine in engines)
    profiler.assert_not_called()

    async def profile():
        await engines[0].start_profile()
        await engines[1].start_profile()
        await engines[1].stop_profile()
        await engines[0].start_profile()

    asyncio.run(profile())

    engine_core.profile_async.assert_has_awaits(
        [
            call(True, None, None, None, profiler_kwargs=None),
            call(True, None, None, None, profiler_kwargs=None),
            call(False),
            call(True, None, None, None, profiler_kwargs=None),
        ]
    )


def test_frontend_profiler_ignores_worker_iteration_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    vllm_config = _mock_vllm_config()
    vllm_config.profiler_config = ProfilerConfig(
        profiler="torch",
        torch_profiler_dir=str(tmp_path),
        torch_profiler_activities=["CPU", DEVICE_ACTIVITY],
        delay_iterations=5,
        max_iterations=2,
        wait_iterations=3,
        warmup_iterations=1,
    )
    _mock_async_llm_dependencies(monkeypatch)
    profiler = MagicMock()
    monkeypatch.setattr("vllm.profiler.wrapper.TorchProfilerWrapper", profiler)

    engine = AsyncLLM(vllm_config, MagicMock(), log_stats=False)

    frontend_config = profiler.call_args.args[0]
    assert frontend_config.delay_iterations == 0
    assert frontend_config.max_iterations == 0
    assert frontend_config.wait_iterations == 0
    assert frontend_config.warmup_iterations == 0
    assert engine.profiler is profiler.return_value


async def generate(
    engine: AsyncLLM,
    request_id: str,
    prompt: PromptType,
    output_kind: RequestOutputKind,
    max_tokens: int,
    n: int = 1,
    prompt_logprobs: int | None = None,
    cancel_after: int | None = None,
) -> tuple[int, str]:
    # Ensure generate doesn't complete too fast for cancellation test.
    await asyncio.sleep(0.2)

    count = 0
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        ignore_eos=True,
        output_kind=output_kind,
        temperature=0.5,
        seed=33,
        n=n,
        prompt_logprobs=prompt_logprobs,
    )
    async for out in engine.generate(
        request_id=request_id, prompt=prompt, sampling_params=sampling_params
    ):
        num_tokens = sum(len(output.token_ids) for output in out.outputs)
        if output_kind == RequestOutputKind.DELTA:
            count += num_tokens
        else:
            count = num_tokens

        if cancel_after is not None and count >= cancel_after:
            return count, request_id

        await asyncio.sleep(0.0)

    return count, request_id


@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
@pytest.mark.parametrize(
    "engine_args,prompt",
    [(TEXT_ENGINE_ARGS, TEXT_PROMPT), (VISION_ENGINE_ARGS, VISION_PROMPT)],
)
@pytest.mark.asyncio
async def test_load(
    output_kind: RequestOutputKind,
    engine_args: AsyncEngineArgs,
    prompt: PromptType,
):
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(engine_args)
        after.callback(engine.shutdown)

        NUM_REQUESTS = 100
        NUM_EXPECTED_TOKENS = 10

        request_ids = [f"request-{i}" for i in range(NUM_REQUESTS)]

        # Create concurrent requests.
        tasks = []
        for request_id in request_ids:
            tasks.append(
                asyncio.create_task(
                    generate(
                        engine, request_id, prompt, output_kind, NUM_EXPECTED_TOKENS
                    )
                )
            )

        # Confirm that we got all the EXPECTED tokens from the requests.
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in pending:
            task.cancel()
        for task in done:
            num_generated_tokens, request_id = await task
            assert num_generated_tokens == NUM_EXPECTED_TOKENS, (
                f"{request_id} generated {num_generated_tokens} but "
                f"expected {NUM_EXPECTED_TOKENS}"
            )

        assert not engine.output_processor.has_unfinished_requests()


@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
@pytest.mark.parametrize(
    "engine_args,prompt",
    [(TEXT_ENGINE_ARGS, TEXT_PROMPT), (VISION_ENGINE_ARGS, VISION_PROMPT)],
)
@pytest.mark.asyncio
async def test_abort(
    output_kind: RequestOutputKind,
    engine_args: AsyncEngineArgs,
    prompt: PromptType,
):
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(engine_args)
        after.callback(engine.shutdown)

        NUM_REQUESTS = 100
        NUM_EXPECTED_TOKENS = 100
        NUM_EXPECTED_TOKENS_LONG = 50000
        REQUEST_IDS_TO_ABORT = range(1, 100, 10)
        PARALLEL_SAMPLE_REQ_IDS = range(1, 100, 15)

        request_ids = [f"request-{i}" for i in range(NUM_REQUESTS)]

        # Create concurrent requests.
        tasks: list[asyncio.Task] = []
        for idx, request_id in enumerate(request_ids):
            max_tokens = (
                NUM_EXPECTED_TOKENS_LONG
                if (idx in REQUEST_IDS_TO_ABORT)
                else NUM_EXPECTED_TOKENS
            )
            n = 3 if idx in PARALLEL_SAMPLE_REQ_IDS else 1
            tasks.append(
                asyncio.create_task(
                    generate(engine, request_id, prompt, output_kind, max_tokens, n)
                )
            )

        # API server cancels requests when they disconnect.
        for idx in REQUEST_IDS_TO_ABORT:
            tasks[idx].cancel()
            await asyncio.sleep(0.1)

        # Confirm the other requests are okay.
        for idx, task in enumerate(tasks):
            # Confirm that it was actually canceled.
            if idx in REQUEST_IDS_TO_ABORT:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                # Otherwise, make sure the request was not impacted.
                num_generated_tokens, request_id = await task
                n = 3 if idx in PARALLEL_SAMPLE_REQ_IDS else 1
                expected_tokens = NUM_EXPECTED_TOKENS * n
                assert num_generated_tokens == expected_tokens, (
                    f"{request_id} generated {num_generated_tokens} but "
                    f"expected {expected_tokens}"
                )

        # Make sure all aborted requests were really aborted.
        assert not engine.output_processor.has_unfinished_requests()

        # Confirm we can do another generation.
        request_id = f"request-{REQUEST_IDS_TO_ABORT[0]}"
        task = asyncio.create_task(
            generate(engine, request_id, prompt, output_kind, NUM_EXPECTED_TOKENS)
        )
        num_generated_tokens, request_id = await task
        assert num_generated_tokens == NUM_EXPECTED_TOKENS
        assert not engine.output_processor.has_unfinished_requests()


@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
@pytest.mark.asyncio
async def test_multi_abort(output_kind: RequestOutputKind):
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        NUM_REQUESTS = 50
        NUM_EXPECTED_TOKENS = 100
        NUM_EXPECTED_TOKENS_LONG = 50000
        REQUEST_IDS_TO_ABORT = [5, 10, 15, 20, 25]
        PARALLEL_SAMPLE_REQ_IDS = [5, 15, 30, 35]

        request_ids = [f"request-{i}" for i in range(NUM_REQUESTS)]

        # Create concurrent requests.
        tasks: list[asyncio.Task] = []
        for idx, request_id in enumerate(request_ids):
            max_tokens = (
                NUM_EXPECTED_TOKENS_LONG
                if (idx in REQUEST_IDS_TO_ABORT)
                else NUM_EXPECTED_TOKENS
            )
            n = 3 if idx in PARALLEL_SAMPLE_REQ_IDS else 1
            tasks.append(
                asyncio.create_task(
                    generate(
                        engine, request_id, TEXT_PROMPT, output_kind, max_tokens, n
                    )
                )
            )

        # Use multi-abort to abort multiple requests at once
        abort_request_ids = [request_ids[i] for i in REQUEST_IDS_TO_ABORT]

        # Wait until each request to abort is registered and has produced a token.
        processor = engine.output_processor

        def has_token(request_id: str) -> bool:
            return any(
                processor.request_states[i].detokenizer.num_output_tokens() > 0
                for i in processor.external_req_ids.get(request_id, ())
            )

        async with asyncio.timeout(60):
            while not all(has_token(r) for r in abort_request_ids):
                await asyncio.sleep(0.1)
        await engine.abort(abort_request_ids, internal=False)

        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Verify results
        for idx, result in enumerate(results):
            if idx in REQUEST_IDS_TO_ABORT:
                # Aborted requests should return partial results
                assert isinstance(result, tuple), (
                    f"Request {idx} should have completed with partial results"
                )
                num_generated_tokens, request_id = result
                # Should have generated some tokens before abort
                assert num_generated_tokens > 0, (
                    f"Aborted request {request_id} should have generated some tokens"
                )
            else:
                # Non-aborted requests should complete normally
                assert isinstance(result, tuple), (
                    f"Request {idx} should have completed successfully"
                )
                num_generated_tokens, request_id = result
                n = 3 if idx in PARALLEL_SAMPLE_REQ_IDS else 1
                expected_tokens = NUM_EXPECTED_TOKENS * n
                assert num_generated_tokens == expected_tokens, (
                    f"{request_id} generated {num_generated_tokens} but "
                    f"expected {expected_tokens}"
                )

        # Make sure all aborted requests were cleaned up
        assert not engine.output_processor.has_unfinished_requests()


@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize(
    "engine_args,prompt",
    [(TEXT_ENGINE_ARGS, TEXT_PROMPT), (VISION_ENGINE_ARGS, VISION_PROMPT)],
)
@pytest.mark.asyncio
async def test_finished_flag(
    n: int,
    engine_args: AsyncEngineArgs,
    prompt: PromptType,
):
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(engine_args)
        after.callback(engine.shutdown)

        sampling_params = SamplingParams(
            max_tokens=100,
            output_kind=RequestOutputKind.DELTA,
            temperature=1.0,
            seed=33,
            n=n,
        )
        outputs = [
            out
            async for out in engine.generate(
                request_id="request-33", prompt=prompt, sampling_params=sampling_params
            )
        ]

        # Assert only the last output has the finished flag set
        assert all(not out.finished for out in outputs[:-1])
        assert outputs[-1].finished


@pytest.mark.parametrize(
    "engine_args,prompt",
    [(TEXT_ENGINE_ARGS, TEXT_PROMPT), (VISION_ENGINE_ARGS, VISION_PROMPT)],
)
@pytest.mark.asyncio
async def test_mid_stream_cancellation(
    engine_args: AsyncEngineArgs, prompt: PromptType
):
    """Test that requests can be cancelled mid-stream."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(engine_args)
        after.callback(engine.shutdown)

        NUM_REQUESTS = 100
        NUM_TOKENS = 1000
        NUM_EXPECTED_TOKENS = 20

        request_ids = [f"request-{i}" for i in range(NUM_REQUESTS)]

        # Create concurrent requests that will be cancelled mid-stream
        tasks = []
        for request_id in request_ids:
            tasks.append(
                asyncio.create_task(
                    generate(
                        engine,
                        request_id,
                        prompt,
                        RequestOutputKind.DELTA,
                        NUM_TOKENS,
                        cancel_after=NUM_EXPECTED_TOKENS,
                    )
                )
            )

        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks)

        # Verify all tasks were cancelled at the expected point.
        # Uses >= because the cancel check is `count >= cancel_after`.
        for num_generated_tokens, request_id in results:
            assert num_generated_tokens >= NUM_EXPECTED_TOKENS, (
                f"{request_id} generated {num_generated_tokens} tokens but "
                f"expected to cancel after {NUM_EXPECTED_TOKENS}"
            )

        # Make sure no requests are left hanging
        assert not engine.output_processor.has_unfinished_requests()

        # Confirm we can reuse the request id after the cancellations.
        request_id = request_ids[0]
        task = asyncio.create_task(
            generate(
                engine, request_id, prompt, RequestOutputKind.DELTA, NUM_EXPECTED_TOKENS
            )
        )
        num_generated_tokens, request_id = await task
        assert num_generated_tokens == NUM_EXPECTED_TOKENS
        assert not engine.output_processor.has_unfinished_requests()


class MockLoggingStatLogger(LoggingStatLogger):
    def __init__(self, vllm_config: VllmConfig, engine_index: int = 0):
        super().__init__(vllm_config, engine_index)
        self.log: MagicMock = MagicMock()


class MockAggregatedStatLogger(AggregatedLoggingStatLogger):
    def __init__(self, vllm_config: VllmConfig, engine_indexes: list[int]):
        super().__init__(vllm_config, engine_indexes)
        self.log: MagicMock = MagicMock()


@pytest.mark.asyncio
async def test_customize_loggers(monkeypatch):
    """Test that we can customize the loggers.
    If a customized logger is provided at the init, it should
    be added to the default loggers.
    """
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(
                TEXT_ENGINE_ARGS,
                stat_loggers=[MockLoggingStatLogger],
            )
        after.callback(engine.shutdown)

        await engine.do_log_stats()

        logger_manager = engine.logger_manager
        assert logger_manager is not None
        stat_loggers: Any = logger_manager.stat_loggers
        assert (
            len(stat_loggers) == 3
        )  # MockLoggingStatLogger + LoggingStatLogger +  Promethus Logger
        print(f"{stat_loggers=}")
        stat_loggers[0].per_engine_stat_loggers[0].log.assert_called_once()
        assert isinstance(stat_loggers[1], PerEngineStatLoggerAdapter)
        assert isinstance(stat_loggers[1].per_engine_stat_loggers[0], LoggingStatLogger)
        assert isinstance(stat_loggers[2], PrometheusStatLogger)


@pytest.mark.asyncio
async def test_customize_aggregated_loggers():
    """Test that we can customize the aggregated loggers.
    If a customized logger is provided at the init, it should
    be added to the default loggers.
    """
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(
                TEXT_ENGINE_ARGS,
                stat_loggers=[MockLoggingStatLogger, MockAggregatedStatLogger],
            )
        after.callback(engine.shutdown)

        await engine.do_log_stats()

        logger_manager = engine.logger_manager
        assert logger_manager is not None
        stat_loggers: Any = logger_manager.stat_loggers
        assert len(stat_loggers) == 4
        #  MockLoggingStatLogger + MockAggregatedStatLogger
        # + LoggingStatLogger + PrometheusStatLogger
        stat_loggers[0].per_engine_stat_loggers[0].log.assert_called_once()
        stat_loggers[1].log.assert_called_once()
        assert isinstance(stat_loggers[2], PerEngineStatLoggerAdapter)
        assert isinstance(stat_loggers[2].per_engine_stat_loggers[0], LoggingStatLogger)
        assert isinstance(stat_loggers[3], PrometheusStatLogger)


@pytest.mark.asyncio(scope="module")
async def test_dp_rank_argument():
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        sampling_params = SamplingParams(
            max_tokens=100,
            output_kind=RequestOutputKind.DELTA,
            temperature=1.0,
            seed=33,
        )

        # Test with valid DP rank.
        async for _ in engine.generate(
            request_id="request-34",
            prompt=TEXT_PROMPT,
            sampling_params=sampling_params,
            data_parallel_rank=0,
        ):
            pass

        # Test with out-of-range DP rank.
        with pytest.raises(VLLMValidationError):
            async for _ in engine.generate(
                request_id="request-35",
                prompt=TEXT_PROMPT,
                sampling_params=sampling_params,
                data_parallel_rank=1,
            ):
                pass


@pytest.mark.asyncio(scope="module")
async def test_header_dp_rank_argument():
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        MODEL_NAME = "test-model"
        BASE_MODEL_PATHS = [BaseModelPath(name=MODEL_NAME, model_path=MODEL_NAME)]

        # Create models first
        models = OpenAIServingModels(
            engine_client=engine,
            base_model_paths=BASE_MODEL_PATHS,
        )

        # Create render serving instance (required by OpenAIServingChat)
        from vllm.renderers.online_renderer import OnlineRenderer

        online_renderer = OnlineRenderer(
            model_config=engine.model_config,
            renderer=engine.renderer,
            request_logger=None,
        )

        # Create serving chat instance
        serving_chat = OpenAIServingChat(
            engine_client=engine,
            models=models,
            response_role="assistant",
            online_renderer=online_renderer,
            request_logger=None,
        )
        # Create a chat completion request
        req = ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": TEXT_PROMPT}],
            max_tokens=100,
            temperature=1.0,
            seed=33,
        )
        # Test 1: Valid DP rank (0)
        mock_raw_request = MagicMock()
        mock_raw_request.headers = {"X-data-parallel-rank": "0"}
        mock_raw_request.state = MagicMock()

        # Should succeed with valid rank
        response = await serving_chat.create_chat_completion(req, mock_raw_request)
        assert isinstance(response, ChatCompletionResponse), (
            "Expected a ChatCompletionResponse for valid DP rank"
        )

        # Test 2: Out-of-range DP rank (1)
        mock_raw_request.headers = {"X-data-parallel-rank": "1"}

        # should raise VLLMValidationError for out-of-range rank
        with pytest.raises(VLLMValidationError):
            await serving_chat.create_chat_completion(req, mock_raw_request)


@pytest.mark.asyncio
async def test_check_health():
    """Test that check_health returns normally for healthy engine
    and raises EngineDeadError when the engine is dead.
    """
    from unittest.mock import patch

    from vllm.v1.engine.exceptions import EngineDeadError

    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        # Test 1: Healthy engine should not raise any exception
        await engine.check_health()

        # Test 2: Mock the errored property to simulate a dead engine
        with (
            patch.object(
                type(engine),
                "errored",
                new_callable=lambda: property(lambda self: True),
            ),
            pytest.raises(EngineDeadError),
        ):
            await engine.check_health()

        # Test 3: Verify healthy engine still works after mock
        await engine.check_health()


@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
@pytest.mark.asyncio
async def test_abort_final_output(output_kind: RequestOutputKind):
    """Test that abort() returns a final output with correct information."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        # Warm up so cold-start latency doesn't make the abort land before
        # any token is generated.
        await _generate(engine, "test-abort-final-output-warmup")

        request_id = "test-abort-final-output"

        # Start a long-running request
        sampling_params = SamplingParams(
            max_tokens=3000,  # Long enough to allow abort
            ignore_eos=True,
            output_kind=output_kind,
            temperature=0.5,
            seed=42,
        )

        outputs: list[RequestOutput] = []
        generated = asyncio.create_task(
            collect_outputs(engine, request_id, TEXT_PROMPT, sampling_params, outputs)
        )

        # Let it generate some tokens
        await asyncio.sleep(0.5)

        # Abort the request
        await engine.abort(request_id, internal=False)

        # Wait for generation to complete and return final output
        final_output = await generated

        # Verify we got a final output
        assert final_output is not None
        assert final_output.finished
        assert len(final_output.outputs) == 1

        assert final_output.outputs[0].finish_reason == "abort"
        assert final_output.outputs[0].stop_reason is None

        # Verify num_cached_tokens is set correctly
        assert hasattr(final_output, "num_cached_tokens")
        assert final_output.num_cached_tokens is not None
        assert final_output.num_cached_tokens >= 0

        # If we got intermediate outputs, verify they are consistent
        if output_kind == RequestOutputKind.DELTA:
            # For DELTA, sum all intermediate tokens should <= final tokens
            token_count = sum(len(output.outputs[0].token_ids) for output in outputs)
            assert token_count > 0
            # This would ordinarily be 0, but could end up > 0 if the
            # final abort is coalesced with another chunk in the output queue.
            assert len(final_output.outputs[0].token_ids) >= 0
        else:
            # For FINAL_ONLY, we should only get the final output
            assert len(outputs) == 0
            assert len(final_output.outputs[0].token_ids) > 0

        assert not engine.output_processor.has_unfinished_requests()


async def collect_outputs(
    engine: AsyncLLM,
    request_id: str,
    prompt: PromptType,
    sampling_params: SamplingParams,
    outputs_list: list[RequestOutput],
) -> RequestOutput | None:
    """Helper to collect outputs and return the final one."""
    final_output: RequestOutput | None = None
    async for output in engine.generate(
        request_id=request_id, prompt=prompt, sampling_params=sampling_params
    ):
        if not output.finished:
            outputs_list.append(output)
        final_output = output
    return final_output


# =============================================================================
# Pause/Resume Tests
# =============================================================================


@pytest.mark.asyncio
async def test_pause_resume_basic():
    """Test basic pause/resume flag behavior and idempotency.

    Tests:
    - pause_generation sets the paused flag
    - resume_generation clears the paused flag
    - calling pause when already paused is a no-op
    - calling resume when not paused is safe
    - all pause modes work with no requests in flight
    - rapid pause/resume cycles don't break the engine
    """
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        # Initially not paused
        assert not await engine.is_paused()

        # Resume when not paused should be safe
        await engine.resume_generation()
        assert not await engine.is_paused()

        # Pause sets flag
        await engine.pause_generation(mode="abort")
        assert await engine.is_paused()

        # Pause when already paused is a no-op
        await engine.pause_generation(mode="abort")
        assert await engine.is_paused()

        # Resume clears flag
        await engine.resume_generation()
        assert not await engine.is_paused()

        # Test all modes with no requests in flight
        for mode in ("abort", "wait", "keep"):
            await engine.pause_generation(mode=mode)
            assert await engine.is_paused()
            await engine.resume_generation()
            assert not await engine.is_paused()

        # Concurrent pause/resume race conditions - should not deadlock or raise
        await asyncio.gather(
            engine.pause_generation(mode="abort"),
            engine.resume_generation(),
            engine.pause_generation(mode="abort"),
            engine.resume_generation(),
        )

        # Ensure we end in a known state
        await engine.resume_generation()
        assert not await engine.is_paused()

        # Engine should still work after all cycles
        sampling_params = SamplingParams(max_tokens=5)
        async for out in engine.generate(  # noqa: B007
            request_id="post-cycles",
            prompt=TEXT_PROMPT,
            sampling_params=sampling_params,
        ):
            pass
        assert out.finished


@pytest.mark.asyncio
async def test_pause_abort():
    """Test that mode='abort' aborts in-flight requests immediately."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        # Start a long-running request
        sampling_params = SamplingParams(max_tokens=1000, ignore_eos=True)
        outputs: list[RequestOutput] = []

        async def gen():
            async for out in engine.generate(
                request_id="test-abort-pause",
                prompt=TEXT_PROMPT,
                sampling_params=sampling_params,
            ):
                outputs.append(out)
            return outputs[-1] if outputs else None

        # Start generation task
        gen_task = asyncio.create_task(gen())

        # Wait for some tokens to be generated
        while len(outputs) < 3:
            await asyncio.sleep(0.01)

        # Pause with abort mode
        await engine.pause_generation(mode="abort")

        # Wait for task to complete (should be aborted)
        final_output = await gen_task

        # Request should be finished (aborted)
        assert final_output is not None
        assert final_output.finished
        assert final_output.outputs[0].finish_reason == "abort"


@pytest.mark.asyncio
async def test_pause_then_abort_queued_request():
    """Test that aborting a request that was submitted while paused (in
    _paused_adds_queue) aborts it and notifies the client; the request does
    not run after resume.
    """
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        request_id = "abort-queued-request"
        sampling_params = SamplingParams(max_tokens=20, ignore_eos=True)
        outputs: list[RequestOutput] = []

        # Pause first so the next add goes to _paused_adds_queue
        await engine.pause_generation(mode="keep")
        assert await engine.is_paused()

        async def gen():
            async for out in engine.generate(
                request_id=request_id,
                prompt=TEXT_PROMPT,
                sampling_params=sampling_params,
            ):
                outputs.append(out)
            return outputs[-1] if outputs else None

        gen_task = asyncio.create_task(gen())

        # Give the request time to reach the engine and sit in _paused_adds_queue
        await asyncio.sleep(0.2)

        # Abort the queued request
        await engine.abort(request_id, internal=False)

        # Resume so the engine can process and deliver the abort output
        await engine.resume_generation()

        final_output = await asyncio.wait_for(gen_task, timeout=10.0)
        assert final_output is not None
        assert final_output.finished
        assert final_output.outputs[0].finish_reason == "abort"
        # Request was never run, so no tokens
        assert len(final_output.outputs[0].token_ids) == 0


@pytest.mark.asyncio
async def test_pause_wait():
    """Test that mode='wait' waits for in-flight requests to complete."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        # Start a request - use fewer tokens since wait mode waits for completion
        sampling_params = SamplingParams(max_tokens=10, ignore_eos=True)
        got_first_token = asyncio.Event()
        request_completed = False

        async def gen():
            nonlocal request_completed
            async for out in engine.generate(  # noqa: B007
                request_id="test-wait",
                prompt=TEXT_PROMPT,
                sampling_params=sampling_params,
            ):
                got_first_token.set()
            request_completed = True
            return out

        # Start generation
        gen_task = asyncio.create_task(gen())

        # Wait for generation to start (event-driven)
        await asyncio.wait_for(got_first_token.wait(), timeout=30.0)

        # Pause with wait mode - should wait for request to finish
        await engine.pause_generation(mode="wait")

        # By now the request should be done (wait mode waits for completion)
        assert request_completed, "Request should have completed during wait"

        final_output = gen_task.result()
        assert final_output.finished
        # Should complete normally, not aborted
        assert final_output.outputs[0].finish_reason != "eos"


@pytest.mark.asyncio
async def test_pause_keep_single_request():
    """Test that mode='keep' freezes a single request and resumes with timing gap."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        sampling_params = SamplingParams(max_tokens=30, ignore_eos=True)
        token_times: list[tuple[int, float]] = []
        pause_duration = 5.0
        pause_token_idx = 0

        async def generator_task():
            """Generate tokens and record timestamps."""
            async for output in engine.generate(
                request_id="test-keep-single",
                prompt=TEXT_PROMPT,
                sampling_params=sampling_params,
            ):
                token_count = len(output.outputs[0].token_ids)
                token_times.append((token_count, time.monotonic()))
            return output

        async def controller_task():
            """Pause and resume the engine."""
            nonlocal pause_token_idx
            # Wait for some tokens (event-driven, handles slow token generation)
            while len(token_times) < 5:
                await asyncio.sleep(0.01)

            # Pause with keep mode
            await engine.pause_generation(mode="keep")
            pause_token_idx = len(token_times)

            # Sleep while paused
            await asyncio.sleep(pause_duration)

            # Resume
            await engine.resume_generation()

        # Run both tasks with timeout for slow generation
        gen_task = asyncio.create_task(generator_task())
        ctrl_task = asyncio.create_task(controller_task())

        final_output, _ = await asyncio.wait_for(
            asyncio.gather(gen_task, ctrl_task), timeout=60.0
        )

        # Request should complete with all tokens
        assert final_output.finished
        assert len(final_output.outputs[0].token_ids) == 30

        # Check the gap at the recorded pause index matches the pause duration
        pause_gap = (
            token_times[pause_token_idx][1] - token_times[pause_token_idx - 1][1]
        )
        assert pause_gap >= pause_duration * 0.8, (
            f"Expected gap of ~{pause_duration}s after pause, got {pause_gap:.3f}s"
        )


@pytest.mark.asyncio
async def test_pause_keep_multi_request():
    """Test that mode='keep' freezes multiple concurrent requests and all resume."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        num_requests = 3
        sampling_params = SamplingParams(max_tokens=10, ignore_eos=True)
        completed_requests: list[str] = []
        any_token_generated = asyncio.Event()

        async def gen_multi(request_id: str):
            async for out in engine.generate(  # noqa: B007
                request_id=request_id,
                prompt=TEXT_PROMPT,
                sampling_params=sampling_params,
            ):
                any_token_generated.set()
            completed_requests.append(request_id)
            return out

        # Start multiple requests
        tasks = [
            asyncio.create_task(gen_multi(f"req-multi-{i}"))
            for i in range(num_requests)
        ]

        # Wait for at least one token across any request (event-driven)
        await asyncio.wait_for(any_token_generated.wait(), timeout=30.0)

        # Pause with keep mode
        await engine.pause_generation(mode="keep")

        # Wait while paused
        await asyncio.sleep(0.5)

        # Resume
        await engine.resume_generation()

        # All requests should complete
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=60.0)

        assert len(completed_requests) == num_requests
        for result in results:
            assert result.finished
            assert len(result.outputs[0].token_ids) == 10


@pytest.mark.asyncio
async def test_pause_keep_keeps_shm_mm_inputs_of_queued_requests():
    """A keep pause leaves queued requests holding handles into the SHM
    multimodal cache, so images added while paused must not overwrite their
    inputs (#62123)."""
    engine_args = replace(
        VISION_ENGINE_ARGS, max_num_seqs=1, mm_processor_cache_type="shm"
    )
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(engine_args)
        after.callback(engine.shutdown)

        def add(request_id: str, prompt: PromptType, max_tokens: int):
            params = SamplingParams(
                max_tokens=max_tokens,
                ignore_eos=True,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            return engine.add_request(request_id, prompt, params)

        def image_prompt(name: ImageAssetName) -> PromptType:
            image = ImageAsset(name).pil_image
            return {
                "prompt": VISION_PROMPT_TEMPLATE,
                "multi_modal_data": {"image": image},
            }

        # Holds the only slot, so the image request waits in the queue.
        await add("running", TEXT_PROMPT, max_tokens=1000)
        queued = await add("queued", image_prompt("stop_sign"), max_tokens=5)
        await engine.pause_generation(mode="keep")
        added = await add("added", image_prompt("cherry_blossom"), max_tokens=5)
        await engine.resume_generation()
        await engine.abort("running")

        for collector in (queued, added):
            output = await asyncio.wait_for(collector.get(), timeout=60)
            assert output.finished
            assert len(output.outputs[0].token_ids) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["abort", "wait", "keep"])
async def test_pause_admission_policy_per_mode(mode: str):
    """`abort` and `wait` make the pause a generation boundary: a request
    submitted while paused is rejected, leaving no residue even for a caller
    that reads the collector directly. `keep` carries it across the pause."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        await engine.pause_generation(mode=mode)
        collector = await engine.add_request(
            request_id="during-pause",
            prompt=TEXT_PROMPT,
            params=SamplingParams(
                max_tokens=5, n=2, output_kind=RequestOutputKind.FINAL_ONLY
            ),
        )
        # A utility call is handled after the add, so the paused engine saw it.
        assert await asyncio.wait_for(engine.is_paused(), timeout=60)
        if mode != "keep":
            with pytest.raises(RetryableRequestError):
                await asyncio.wait_for(collector.get(), timeout=60)

            # The other child's rejection may still be in flight.
            async def drained():
                while engine.output_processor.has_unfinished_requests():
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(drained(), timeout=10)
            assert not engine.output_processor.parent_requests

        await engine.resume_generation()
        if mode == "keep":
            assert (await asyncio.wait_for(collector.get(), timeout=60)).finished
        assert (await _generate(engine, "during-pause")).finished


@pytest.mark.asyncio
async def test_pause_mid_fanout_rejects_the_whole_request(
    monkeypatch: pytest.MonkeyPatch,
):
    """A pause landing between n>1 child submissions fails the whole request
    and reclaims a sibling the pause left queued, so the id is reusable."""
    with ExitStack() as after:
        with set_default_torch_num_threads(1):
            engine = AsyncLLM.from_engine_args(TEXT_ENGINE_ARGS)
        after.callback(engine.shutdown)

        original_add = engine.engine_core.add_request_async
        original_abort = engine.engine_core.abort_requests_async
        submitted: list[str] = []
        aborted: list[str] = []

        async def pause_after_first_child(request):
            if not submitted:
                # Keep the first child queued, where a wait pause leaves it.
                await engine.pause_generation(mode="keep")
            await original_add(request)
            submitted.append(request.request_id)
            if len(submitted) == 1:
                await engine.pause_generation(mode="wait")

        async def record_abort(request_ids):
            aborted.extend(request_ids)
            await original_abort(request_ids)

        monkeypatch.setattr(
            engine.engine_core, "add_request_async", pause_after_first_child
        )
        monkeypatch.setattr(engine.engine_core, "abort_requests_async", record_abort)
        with pytest.raises(RetryableRequestError):
            await _generate(engine, "fanout", n=3)
        monkeypatch.undo()

        # The queued child is reclaimed in the engine, not just the frontend.
        assert submitted[0] in aborted
        assert not engine.output_processor.has_unfinished_requests()
        assert not engine.output_processor.parent_requests
        await engine.resume_generation()
        assert (await _generate(engine, "fanout", n=3)).finished
