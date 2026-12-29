# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from threading import Event
from types import SimpleNamespace

import anyio
import numpy as np
import pybase64
import pytest
import pytest_asyncio
import torch
from transformers import BertConfig, BertTokenizerFast

from tests.entrypoints.unit_tests.pooling.scoring.test_late_interaction_serving import (
    _ScoringEngine,
)
from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.pooling.embed.protocol import (
    CohereEmbedRequest,
    EmbeddingCompletionRequest,
)
from vllm.entrypoints.pooling.embed.serving import ServingEmbedding
from vllm.entrypoints.pooling.pooling.protocol import IOProcessorResponse
from vllm.entrypoints.pooling.pooling.serving import ServingPooling
from vllm.entrypoints.pooling.utils import (
    build_pooling_bytes_streaming_response,
    encode_pooling_output_float_or_ndarray,
)
from vllm.entrypoints.serve.utils.api_utils import create_json_response
from vllm.exceptions import GenerationError
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams
from vllm.tokenizers.hf import get_cached_tokenizer

pytestmark = pytest.mark.skip_global_cleanup


def _pooling_output(data):
    return SimpleNamespace(outputs=SimpleNamespace(data=data))


def test_encode_pooling_output_float_or_ndarray_returns_numpy_array():
    output = _pooling_output(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))

    encoded = encode_pooling_output_float_or_ndarray(output)

    assert isinstance(encoded, np.ndarray)
    np.testing.assert_allclose(encoded, [1.0, 2.0, 3.0])


def test_json_response_serializes_numpy_array():
    output = _pooling_output(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
    encoded = encode_pooling_output_float_or_ndarray(output)
    response = create_json_response({"embedding": encoded})
    assert json.loads(response.body)["embedding"] == pytest.approx([1.0, 2.0, 3.0])


def test_encode_pooling_output_float_or_ndarray_falls_back_to_list():
    class DataWithUnsupportedNumpy:
        def is_contiguous(self):
            return True

        def numpy(self):
            raise TypeError("unsupported dtype")

        def tolist(self):
            return [1.0, 2.0, 3.0]

    output = _pooling_output(DataWithUnsupportedNumpy())

    assert encode_pooling_output_float_or_ndarray(output) == [1.0, 2.0, 3.0]


@pytest.fixture
def pooling_outputs():
    return [
        PoolingRequestOutput(
            request_id="req",
            outputs=PoolingOutput(data=torch.tensor([1.25, -2.5, 0.0, 3.0])),
            prompt_token_ids=[1, 2],
            num_cached_tokens=0,
            finished=True,
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding_format", ["bytes", "bytes_only"])
async def test_pooling_bytes_stream_without_worker_thread(
    pooling_outputs, encoding_format
):
    response = build_pooling_bytes_streaming_response(
        pooling_outputs * 2, "req", 123, "model", encoding_format, "float32", "little"
    )
    # AnyIO disallows borrowing a second worker token in the same task.
    async with anyio.to_thread.current_default_thread_limiter():
        body = aiter(response.body_iterator)
        chunks = [await anext(body)]
        yielded = asyncio.Event()
        asyncio.get_running_loop().call_soon(yielded.set)
        async for chunk in body:
            assert yielded.is_set()
            chunks.append(chunk)
    expected = np.array([1.25, -2.5, 0.0, 3.0], dtype="<f4").tobytes()
    assert chunks == [expected, expected]
    if encoding_format == "bytes":
        metadata = json.loads(response.headers["metadata"])
        assert [row["start"] for row in metadata["data"]] == [0, len(expected)]
        assert metadata["usage"]["total_tokens"] == 4
    else:
        assert "metadata" not in response.headers


@pytest_asyncio.fixture
async def blocking_byte_server(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT", "0.5")
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), Event()
    rendered = []

    def block():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=15)

    class BlockingTokenizer(BertTokenizerFast):
        def apply_chat_template(self, *args, **kwargs):
            block()
            return [0]

        def __call__(self, text, *args, **kwargs):
            rendered.append(text)
            if text == "blocked":
                block()
            return super().__call__(text, *args, **kwargs)

    BertConfig(architectures=["BertModel"]).save_pretrained(tmp_path)
    model = ModelConfig(model=str(tmp_path), runner="pooling", max_model_len=32)
    config = VllmConfig(model_config=model, device_config=DeviceConfig(device="cpu"))
    tokenizer = get_cached_tokenizer(BlockingTokenizer(vocab={"[UNK]": 0}))
    renderer = HfRenderer(config, tokenizer)
    engine = _ScoringEngine(config, renderer)
    engine.inference_complete.set()
    serving = ServingEmbedding(
        engine,
        OpenAIServingModels(engine, [BaseModelPath("model", str(tmp_path))]),
        request_logger=None,
    )

    tasks = []

    def start(coro):
        task = asyncio.create_task(coro)
        tasks.append(task)
        return task

    def batch(*texts):
        request = EmbeddingCompletionRequest(
            model="model", input=list(texts), encoding_format="bytes"
        )
        return start(serving(request))

    def chat():
        return start(
            renderer.render_messages_async(
                [{"role": "user", "content": "hello"}],
                ChatParams(chat_template="{{ messages[0].content }}"),
            )
        )

    try:
        yield SimpleNamespace(
            renderer=renderer,
            batch=batch,
            chat=chat,
            started=started,
            release=release,
            rendered=rendered,
        )
    finally:
        release.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        renderer.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel", "replace", "replace_and_cancel"])
async def test_interrupted_byte_batch_releases_next_batch(blocking_byte_server, action):
    server = blocking_byte_server
    old_pool = server.renderer._executor._inner
    batch = server.batch("blocked", "skipped")
    await asyncio.wait_for(server.started.wait(), timeout=5)
    if action != "cancel":
        server.renderer._replace_executor()
    if action != "replace":
        batch.cancel()
    error = GenerationError if action == "replace" else asyncio.CancelledError
    with pytest.raises(error):
        await asyncio.wait_for(batch, timeout=5)
    if action == "cancel":
        server.release.set()
    response = await asyncio.wait_for(server.batch("one", "two"), timeout=5)
    assert response.status_code == 200
    if action != "cancel":
        # Let the abandoned worker reach the cancellation check before asserting.
        server.release.set()
        await asyncio.wait_for(asyncio.to_thread(old_pool.shutdown), timeout=5)
    assert server.rendered == ["blocked", "one", "two"]


@pytest.mark.asyncio
async def test_queued_chat_timeout_preserves_running_byte_batch(blocking_byte_server):
    server = blocking_byte_server
    batch = server.batch("blocked", "last")
    await asyncio.wait_for(server.started.wait(), 5)
    with pytest.raises(TimeoutError) as exc:
        await server.chat()

    # The worker could be stuck. Subsequent batches must not wait for it.
    assert (await asyncio.wait_for(server.batch("one", "two"), 5)).status_code == 200
    server.release.set()
    assert (await asyncio.wait_for(batch, 5)).status_code == 200
    assert server.rendered == ["blocked", "one", "two", "last"]
    assert "queue" in str(exc.value)


@pytest.mark.asyncio
async def test_running_chat_timeout_releases_queued_byte_batch(blocking_byte_server):
    server = blocking_byte_server
    chat = server.chat()
    await asyncio.wait_for(server.started.wait(), 5)
    batch = server.batch("queued", "skipped")
    with pytest.raises(TimeoutError, match="rendering timed out"):
        await chat
    with pytest.raises(GenerationError, match="pool replaced"):
        await asyncio.wait_for(batch, 5)
    assert (await asyncio.wait_for(server.batch("one", "two"), 5)).status_code == 200
    assert server.rendered == ["one", "two"]


@pytest.mark.parametrize("encoding_format", ["float", "base64"])
@pytest.mark.parametrize("api", ["embedding", "pooling"])
def test_pooling_json_response_preserves_encoding(
    pooling_outputs, api, encoding_format
):
    if api == "embedding":
        build_response = object.__new__(ServingEmbedding)._openai_json_response
        data_key = "embedding"
    else:
        build_response = object.__new__(
            ServingPooling
        ).request_output_to_pooling_json_response
        data_key = "data"
    response = build_response(
        pooling_outputs, "req", 123, "model", encoding_format, "float32", "little"
    )
    body = json.loads(response.body)
    assert response.status_code == 200
    assert response.media_type == "application/json"
    assert body["id"] == "req"
    assert body["created"] == 123
    assert body["model"] == "model"
    assert body["usage"]["prompt_tokens"] == body["usage"]["total_tokens"] == 2
    encoded = body["data"][0][data_key]
    if encoding_format == "base64":
        encoded = np.frombuffer(pybase64.b64decode(encoded), dtype="<f4")
    np.testing.assert_array_equal(encoded, [1.25, -2.5, 0.0, 3.0])


def test_cohere_json_response_preserves_omitted_fields(pooling_outputs):
    serving = object.__new__(ServingEmbedding)
    ctx = SimpleNamespace(
        request=CohereEmbedRequest(texts=["hello"]),
        final_res_batch=pooling_outputs,
        request_id="req",
    )
    body = json.loads(serving._build_cohere_response_from_ctx(ctx).body)
    assert body["embeddings"] == {"float": [[1.25, -2.5, 0.0, 3.0]]}
    assert body["texts"] == ["hello"]
    assert body["meta"]["billed_units"]["input_tokens"] == 2


def test_pooling_plugin_json_response_preserves_payload():
    serving = object.__new__(ServingPooling)
    ctx = SimpleNamespace(
        response=IOProcessorResponse(
            request_id="req", created_at=123, data={"text": "中文", "scores": [1, 2]}
        )
    )
    body = json.loads(serving._build_response(ctx).body)
    assert body == ctx.response.model_dump()
