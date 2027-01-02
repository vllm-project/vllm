# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from contextlib import asynccontextmanager
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from transformers import BertConfig, BertTokenizerFast

from vllm.config import DeviceConfig, ModelConfig, PoolerConfig, VllmConfig
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.pooling.scoring import serving as scoring_serving
from vllm.entrypoints.pooling.scoring.protocol import (
    ScoreQueriesDocumentsRequest,
    ScoreResponse,
)
from vllm.entrypoints.pooling.scoring.serving import ServingScores
from vllm.entrypoints.pooling.types import PoolingEngineInput, PoolingServeContext
from vllm.exceptions import GenerationError
from vllm.inputs import tokens_input
from vllm.outputs import PoolingOutput, PoolingRequestOutput, RequestError
from vllm.pooling_params import LateInteractionParams, PoolingParams
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.renderers.hf import HfRenderer
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.utils.async_utils import merge_async_iterators
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.pool.late_interaction_runner import LateInteractionRunner


def _make_context() -> PoolingServeContext:
    return PoolingServeContext(
        request=Mock(),
        model_name="model",
        request_id="score-caller-controlled-id",
        pooling_params=PoolingParams(task="token_embed"),
        lora_request=None,
        priorities=None,
        prompt_extras=None,
        engine_inputs=[
            PoolingEngineInput(
                prompts=tokens_input(prompt_token_ids=[1]),
                params=PoolingParams(task="token_embed"),
                lora_requests=None,
                priorities=0,
            ),
            PoolingEngineInput(
                prompts=tokens_input(prompt_token_ids=[2]),
                params=PoolingParams(task="token_embed"),
                lora_requests=None,
                priorities=0,
            ),
        ],
        n_queries=1,
    )


def _query_key(context: PoolingServeContext) -> str:
    assert context.engine_inputs is not None
    pooling_params = context.engine_inputs[0]["params"]
    late_interaction_params = pooling_params.late_interaction_params
    assert late_interaction_params is not None
    query_key = late_interaction_params.query_key
    assert query_key is not None
    return query_key


class _ScoringEngine:
    def __init__(self, config: VllmConfig, renderer: HfRenderer):
        self.vllm_config = config
        self.model_config = config.model_config
        self.renderer = renderer
        self.input_processor = InputProcessor(config, renderer)
        self.inference_started = asyncio.Event()
        self.inference_complete = asyncio.Event()

    def encode(self, *, request_id: str, **_):
        self.inference_started.set()
        return self._result(request_id)

    async def encode_batch(self, inputs, trace_headers=None):
        return [self.encode(request_id=x.request_id) for x in inputs]

    async def _result(self, request_id: str):
        await self.inference_complete.wait()
        yield PoolingRequestOutput(
            request_id=request_id,
            outputs=PoolingOutput(torch.ones((1, 1))),
            prompt_token_ids=[0],
            num_cached_tokens=0,
            finished=True,
        )


@asynccontextmanager
async def _blocking_scoring_serving(tmp_path, *, flash: bool):
    loop = asyncio.get_running_loop()
    started, finished = asyncio.Event(), asyncio.Event()
    release = Event()

    class BlockingTokenizer(BertTokenizerFast):
        def __call__(self, text, *args, **kwargs):
            if text != "document":
                return super().__call__(text, *args, **kwargs)
            loop.call_soon_threadsafe(started.set)
            try:
                assert release.wait(timeout=15), "tokenization worker was not released"
                return super().__call__(text, *args, **kwargs)
            finally:
                loop.call_soon_threadsafe(finished.set)

    BertConfig(architectures=["BertModel"]).save_pretrained(tmp_path)
    model_path = str(tmp_path)
    model_config = ModelConfig(
        model=model_path,
        runner="pooling",
        dtype="float32",
        max_model_len=32,
        pooler_config=PoolerConfig(task="token_embed"),
        renderer_num_workers=1,
    )
    config = VllmConfig(
        model_config=model_config, device_config=DeviceConfig(device="cpu")
    )
    tokenizer = get_cached_tokenizer(BlockingTokenizer(vocab={"[UNK]": 0}))
    renderer = HfRenderer(config, tokenizer)
    try:
        engine = _ScoringEngine(config, renderer)
        serving = ServingScores(
            engine,
            OpenAIServingModels(engine, [BaseModelPath("model", model_path)]),
            supported_tasks=("token_embed",),
            enable_flash_late_interaction=flash,
            request_logger=None,
            chat_template_config=ChatTemplateConfig(),
        )
        yield serving, engine, started, finished
    finally:
        release.set()
        try:
            if started.is_set():
                await asyncio.wait_for(finished.wait(), timeout=5)
        finally:
            renderer.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("flash", [False, True], ids=["standard", "flash"])
@pytest.mark.parametrize("max_tokens_per_doc", [0, 1], ids=["render", "truncate"])
async def test_scoring_deadline_expires_during_preprocessing(
    flash: bool, max_tokens_per_doc: int, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("VLLM_POOLING_PREPROCESSING_TIMEOUT_S", "2")
    async with _blocking_scoring_serving(tmp_path, flash=flash) as (
        serving,
        engine,
        started,
        finished,
    ):
        assert serving.enable_flash_late_interaction is flash
        request = ScoreQueriesDocumentsRequest(
            model="model",
            queries="query",
            documents="document",
            max_tokens_per_doc=max_tokens_per_doc,
        )
        handler = asyncio.create_task(serving(request))
        try:
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
            except TimeoutError:
                if handler.done():
                    handler.result()
                raise
            assert not handler.done()
            with pytest.raises(
                GenerationError, match="Pooling preprocessing timed out"
            ):
                await asyncio.wait_for(handler, timeout=5)
            assert not finished.is_set()
            assert not engine.inference_started.is_set()
        finally:
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)


@pytest.mark.asyncio
async def test_scoring_postprocessing_completes_while_preprocessing_is_busy(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("VLLM_POOLING_PREPROCESSING_TIMEOUT_S", "2")
    async with _blocking_scoring_serving(tmp_path, flash=False) as (
        serving,
        engine,
        started,
        finished,
    ):
        regular = ScoreQueriesDocumentsRequest(
            model="model", queries="query", documents="regular"
        )
        blocked = ScoreQueriesDocumentsRequest(
            model="model", queries="query", documents="document"
        )
        regular_task = asyncio.create_task(serving(regular))
        tasks = [regular_task]
        try:
            await asyncio.wait_for(engine.inference_started.wait(), timeout=5)
            blocked_task = asyncio.create_task(serving(blocked))
            tasks.append(blocked_task)
            await asyncio.wait_for(started.wait(), timeout=5)
            with pytest.raises(
                GenerationError, match="Pooling preprocessing timed out"
            ):
                await asyncio.wait_for(blocked_task, timeout=5)
            engine.inference_complete.set()
            response = await asyncio.wait_for(regular_task, timeout=5)
            assert response.status_code == 200
            assert ScoreResponse.model_validate_json(response.body).data[0].score == 1
            assert not finished.is_set()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("failed_stage", ["query", "doc"])
async def test_flash_late_interaction_cleans_up_queries_on_failure(
    failed_stage: str,
    monkeypatch: pytest.MonkeyPatch,
):
    serving = object.__new__(ServingScores)
    serving.io_processor = Mock()
    serving.engine_client = Mock(abort=AsyncMock(), collective_rpc=AsyncMock())

    context = _make_context()
    monkeypatch.setattr(serving, "_init_ctx", AsyncMock(return_value=context))
    monkeypatch.setattr(serving, "_preprocessing", AsyncMock())

    async def encode_queries(ctx):
        ctx.late_interaction_query_keys = ["query-key"]
        if failed_stage == "query":
            raise RuntimeError("query failed")

    async def encode_docs(ctx):
        ctx.late_interaction_doc_keys = ["doc-key"]
        if failed_stage == "doc":
            raise RuntimeError("doc failed")

    monkeypatch.setattr(
        serving,
        "_flash_late_interaction_encode_queries",
        AsyncMock(side_effect=encode_queries),
    )
    monkeypatch.setattr(
        serving,
        "_flash_late_interaction_encode_docs",
        AsyncMock(side_effect=encode_docs),
    )

    with pytest.raises(RuntimeError, match=f"{failed_stage} failed"):
        await serving.flash_late_interaction()

    expected_doc_keys = [] if failed_stage == "query" else ["doc-key"]
    serving.engine_client.abort.assert_awaited_once_with(
        ["query-key", *expected_doc_keys]
    )
    serving.engine_client.collective_rpc.assert_awaited_once_with(
        "release_late_interaction_query_cache",
        args=(["query-key"],),
    )


@pytest.mark.asyncio
async def test_colliding_request_ids_use_distinct_late_interaction_keys(
    monkeypatch: pytest.MonkeyPatch,
):
    serving = object.__new__(ServingScores)
    serving.engine_client = Mock(abort=AsyncMock(), collective_rpc=AsyncMock())
    prepare_generators = AsyncMock(return_value=[])
    monkeypatch.setattr(serving, "_prepare_generators", prepare_generators)
    monkeypatch.setattr(serving, "_collect_batch", AsyncMock())

    first = _make_context()
    second = _make_context()
    for context in (first, second):
        await serving._flash_late_interaction_encode_queries(context)
        await serving._flash_late_interaction_encode_docs(context)

    prepared_contexts = [call.args[0] for call in prepare_generators.await_args_list]
    first_query_key = _query_key(prepared_contexts[0])
    first_doc_key = _query_key(prepared_contexts[1])
    second_query_key = _query_key(prepared_contexts[2])
    second_doc_key = _query_key(prepared_contexts[3])
    first_doc_request_ids = prepared_contexts[1].prompt_request_ids
    second_doc_request_ids = prepared_contexts[3].prompt_request_ids

    assert first_query_key == first_doc_key
    assert second_query_key == second_doc_key
    assert first_query_key != second_query_key
    assert "caller-controlled-id" not in first_query_key
    assert "caller-controlled-id" not in second_query_key
    assert first_doc_request_ids is not None
    assert second_doc_request_ids is not None
    assert first.late_interaction_doc_keys == first_doc_request_ids
    assert second.late_interaction_doc_keys == second_doc_request_ids
    assert first_doc_request_ids != second_doc_request_ids
    assert all("caller-controlled-id" not in key for key in first_doc_request_ids)
    assert all("caller-controlled-id" not in key for key in second_doc_request_ids)

    assert first.late_interaction_query_keys is not None
    await serving._cleanup_flash_late_interaction(first)
    serving.engine_client.abort.assert_awaited_once_with(
        [*first.late_interaction_query_keys, *first_doc_request_ids]
    )


@pytest.mark.asyncio
async def test_late_interaction_output_error_stops_pending_producers(monkeypatch):
    """An error output must stop the batch even while another request is pending."""
    started, stopped = asyncio.Event(), asyncio.Event()

    async def failing():
        await started.wait()
        output = PoolingOutput(torch.empty(0))
        error = RequestError("failed", "scoring failed")
        yield PoolingRequestOutput("failed", output, [1], 0, True, error=error)

    async def pending():
        try:
            started.set()
            await asyncio.Event().wait()
            yield  # pragma: no cover
        finally:
            stopped.set()

    async def prepare(ctx):
        generators = [failing(), pending()]
        ctx.result_generator = merge_async_iterators(*generators)
        return generators

    serving = object.__new__(ServingScores)
    monkeypatch.setattr(serving, "_prepare_generators", prepare)
    ctx = _make_context()
    ctx.n_queries = 2
    assert ctx.engine_inputs is not None
    ctx.engine_inputs = list(ctx.engine_inputs) * 2
    with pytest.raises(GenerationError, match="scoring failed"):
        await asyncio.wait_for(
            serving._flash_late_interaction_encode_queries(ctx), timeout=5
        )
    assert stopped.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_stage", ["abort", "rpc"])
async def test_repeated_cancellation_releases_requests_and_queries(
    cleanup_stage, monkeypatch
):
    runner = LateInteractionRunner(enable_flash=False)
    pending = set()
    started, cleanup_entered, release = (asyncio.Event() for _ in range(3))
    ctx = _make_context()

    async def encode_queries(ctx):
        ctx.late_interaction_query_keys = ["query"]
        params = PoolingParams(
            late_interaction_params=LateInteractionParams("cache_query", "query", 1)
        )
        runner.postprocess_pooler_output([torch.eye(2)], [params], ["query"], [True])

    async def encode_docs(ctx):
        # The document is queued but has not reached the worker yet.
        ctx.late_interaction_doc_keys = ["doc"]
        pending.add("doc")
        started.set()
        await asyncio.Event().wait()

    async def cleanup(request_ids, *, args=None):
        is_abort = args is None
        if is_abort == (cleanup_stage == "abort"):
            cleanup_entered.set()
            await release.wait()
        if is_abort:
            pending.difference_update(request_ids)
        else:
            runner.release_queries(args[0])

    serving = object.__new__(ServingScores)
    serving.io_processor = Mock()
    serving.engine_client = Mock(abort=cleanup, collective_rpc=cleanup)
    monkeypatch.setattr(serving, "_init_ctx", AsyncMock(return_value=ctx))
    monkeypatch.setattr(serving, "_preprocessing", AsyncMock())
    monkeypatch.setattr(
        serving, "_flash_late_interaction_encode_queries", encode_queries
    )
    monkeypatch.setattr(serving, "_flash_late_interaction_encode_docs", encode_docs)
    handler = asyncio.create_task(serving.flash_late_interaction())

    try:
        async with asyncio.timeout(5):
            await started.wait()
            handler.cancel()
            await cleanup_entered.wait()
            handler.cancel()
            asyncio.get_running_loop().call_soon(release.set)
            await asyncio.wait([handler])
            with pytest.raises(asyncio.CancelledError):
                handler.result()
            assert not pending
            assert not runner._query_cache
            assert not runner._query_uses
    finally:
        # Always unblock cleanup, including when an assertion or timeout fails.
        release.set()
        handler.cancel()
        await asyncio.gather(handler, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_cancellation", [False, True])
async def test_late_interaction_cleanup_wait_is_bounded(
    repeat_cancellation: bool, monkeypatch: pytest.MonkeyPatch
):
    """A stalled cleanup has one deadline, even if cancellation keeps arriving."""
    monkeypatch.setattr(
        scoring_serving,
        "_LATE_INTERACTION_CLEANUP_TIMEOUT_SECONDS",
        0.01,
        raising=False,
    )
    loop = asyncio.get_running_loop()
    cleanup = loop.create_future()
    handler = asyncio.create_task(
        ServingScores._await_late_interaction_cleanup(cleanup)
    )
    stop_cancelling = False

    def cancel_again():
        if not stop_cancelling and not handler.done():
            handler.cancel()
            loop.call_soon(cancel_again)

    if repeat_cancellation:
        loop.call_soon(cancel_again)

    try:
        done, _ = await asyncio.wait({handler}, timeout=1)
        assert handler in done, "Cleanup wait exceeded its deadline"
        expected_error = asyncio.CancelledError if repeat_cancellation else TimeoutError
        with pytest.raises(expected_error):
            handler.result()
        assert cleanup.cancelled()
    finally:
        # The old helper swallows cancellation, so release it before joining.
        stop_cancelling = True
        if not cleanup.done():
            cleanup.set_result(None)
        await asyncio.gather(handler, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cleanup_error",
    [None, RuntimeError("query cache release failed")],
    ids=["success", "failure"],
)
async def test_late_interaction_cleanup_preserves_cancellation_after_request_error(
    cleanup_error: RuntimeError | None, caplog_vllm: pytest.LogCaptureFixture
):
    """The handler stays cancelled and any cleanup error is logged."""
    loop = asyncio.get_running_loop()
    cleanup = loop.create_future()
    cleanup_entered = asyncio.Event()

    async def fail_then_clean_up():
        try:
            raise ValueError("request failed")
        except ValueError:
            cleanup_entered.set()
            await ServingScores._await_late_interaction_cleanup(cleanup)
            raise

    handler = asyncio.create_task(fail_then_clean_up())
    try:
        await cleanup_entered.wait()
        handler.cancel()
        if cleanup_error is None:
            loop.call_soon(cleanup.set_result, None)
        else:
            loop.call_soon(cleanup.set_exception, cleanup_error)
        done, _ = await asyncio.wait({handler}, timeout=1)
        assert handler in done, "Handler did not finish after cleanup"
        with pytest.raises(asyncio.CancelledError):
            handler.result()
        logged_errors = [
            record.exc_info[1] for record in caplog_vllm.records if record.exc_info
        ]
        assert logged_errors == ([cleanup_error] if cleanup_error is not None else [])
    finally:
        if not cleanup.done():
            cleanup.set_result(None)
        await asyncio.gather(handler, return_exceptions=True)
