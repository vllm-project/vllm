# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import signal
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import websockets
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.config_utils import create_test_model_config
from vllm.entrypoints.launchers.launcher import create_server_socket, serve_http
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.speech_to_text.realtime.api_router import (
    router as realtime_router,
)
from vllm.entrypoints.speech_to_text.realtime.connection import RealtimeConnection
from vllm.entrypoints.speech_to_text.realtime.serving import OpenAIServingRealtime
from vllm.exceptions import EngineFaultedError, MaxQueuedTokensError, QueueOverflowError
from vllm.outputs import CompletionOutput, RequestOutput

MODEL_NAME = "mistralai/Voxtral-Mini-4B-Realtime-2602"


def test_realtime_generation_preserves_watermarking(monkeypatch):
    transcription_outputs = []

    class EngineClient:
        def generate(self, **kwargs):
            async def outputs():
                output = SimpleNamespace(
                    outputs=[],
                    prompt_token_ids=[],
                    is_watermarked=kwargs["sampling_params"].watermarking,
                )
                transcription_outputs.append(output)
                yield output

            return outputs()

    async def streaming_input():
        chunk: np.ndarray
        for chunk in ():
            yield chunk

    async def send(_event):
        return None

    connection = object.__new__(RealtimeConnection)
    connection.connection_id = "test"
    connection.serving = SimpleNamespace(
        model_cls=SimpleNamespace(realtime_max_tokens=1),
        engine_client=EngineClient(),
    )
    connection.audio_queue = asyncio.Queue()
    connection._is_connected = True
    monkeypatch.setattr(connection, "send", send)

    asyncio.run(connection._run_generation(streaming_input(), asyncio.Queue()))

    assert len(transcription_outputs) == 1
    assert transcription_outputs[0].is_watermarked is None


async def receive_event(ws, timeout: float = 60.0) -> dict:
    """Receive and parse JSON event from WebSocket."""
    message = await asyncio.wait_for(ws.recv(), timeout=timeout)
    return json.loads(message)


async def send_event(ws, event: dict) -> None:
    """Send JSON event to WebSocket."""
    await ws.send(json.dumps(event))


class _DrainingEngineClient:
    """Engine stand-in whose drain lasts until the test releases it."""

    def __init__(self):
        self.vllm_config = SimpleNamespace(shutdown_timeout=30)
        self.errored = False
        self.is_running = True
        self.should_keep_api_server_alive = False
        self.drain_started = threading.Event()
        self.drain_released = threading.Event()

    def shutdown(self, timeout=None):
        self.drain_started.set()
        self.drain_released.wait(timeout=30)

    def generate(self, prompt, sampling_params, request_id):
        async def outputs():
            async for _ in prompt:
                completion = CompletionOutput(
                    index=0,
                    text=" lamb",
                    token_ids=[7],
                    cumulative_logprob=None,
                    logprobs=None,
                )
                yield RequestOutput(
                    request_id=request_id,
                    prompt=None,
                    prompt_token_ids=[1],
                    prompt_logprobs=None,
                    outputs=[completion],
                    finished=False,
                )

        return outputs()

    async def abort(self, request_id):
        pass


class _RealtimeServing:
    def __init__(self, engine_client):
        self.engine_client = engine_client
        self.model_cls = SimpleNamespace(
            realtime_max_tokens=1, validate_language=lambda language: language
        )

    def _is_model_supported(self, model):
        return model == MODEL_NAME

    async def transcribe_realtime(
        self, audio_stream, input_stream, language=None, request_prompt=""
    ):
        async for chunk in audio_stream:
            yield chunk


@pytest.mark.parametrize(
    "error, expected_code",
    [
        (QueueOverflowError, "server_overloaded"),
        (MaxQueuedTokensError, "server_overloaded"),
        (EngineFaultedError, "processing_error"),
    ],
)
def test_realtime_distinguishes_capacity_rejections(error, expected_code):
    """Reject at the engine boundary before consuming the streaming prompt."""

    class RejectingEngine:
        model_config = create_test_model_config(
            {
                "model_type": "qwen3_asr",
                "architectures": ["Qwen3ASRRealtimeGeneration"],
            }
        )
        renderer = None
        input_processor = None

        def generate(self, prompt, sampling_params, request_id):
            raise error()

        async def abort(self, request_id):
            pass

    engine = RejectingEngine()
    models = OpenAIServingModels(
        engine, [BaseModelPath("asr", engine.model_config.model)]
    )
    app = FastAPI()
    app.include_router(realtime_router)
    app.state.openai_serving_realtime = OpenAIServingRealtime(
        engine, models, request_logger=None
    )
    with TestClient(app).websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "model": "asr"})
        ws.send_json({"type": "input_audio_buffer.commit"})
        event = ws.receive_json()
        assert event["type"] == "error"
        assert event["code"] == expected_code
        if error is EngineFaultedError:
            ws.send_json({"type": "not.an.event"})
            assert ws.receive_json()["code"] == "unknown_event"


async def _wait_for(condition, timeout: float = 10.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_realtime_refuses_new_sessions_while_draining():
    """After SIGTERM, a new session is closed with 1001 (Going Away), and the
    refusal does not close a session opened before the signal.

    The engine stand-in does not reject requests during shutdown, so this
    test does not show whether the open session can still transcribe; a real
    engine aborts requests that reach it after its shutdown begins."""
    engine_client = _DrainingEngineClient()
    app = FastAPI()
    app.include_router(realtime_router)
    app.state.engine_client = engine_client
    app.state.openai_serving_realtime = _RealtimeServing(engine_client)

    sock = create_server_socket(("127.0.0.1", 0), reuse_port=False)
    port = sock.getsockname()[1]
    url = f"ws://127.0.0.1:{port}/v1/realtime"

    loop = asyncio.get_running_loop()
    serve_task = asyncio.create_task(
        serve_http(app, sock, host="127.0.0.1", port=port, log_level="warning")
    )
    try:
        await _wait_for(lambda: getattr(app.state, "server", None) is not None)
        await _wait_for(lambda: app.state.server.started)

        async with websockets.connect(url) as open_ws:
            assert (await receive_event(open_ws))["type"] == "session.created"
            await send_event(open_ws, {"type": "session.update", "model": MODEL_NAME})
            await send_event(open_ws, {"type": "input_audio_buffer.commit"})

            signal.raise_signal(signal.SIGTERM)
            await _wait_for(engine_client.drain_started.is_set)

            async with websockets.connect(url) as new_ws:
                with pytest.raises(websockets.ConnectionClosed):
                    await receive_event(new_ws)
                assert new_ws.close_code == 1001
                assert new_ws.close_reason == "Server shutting down"

            # The connection handles unknown events without the engine.
            await send_event(open_ws, {"type": "not.an.event"})
            assert await receive_event(open_ws) == {
                "type": "error",
                "error": "Unknown event type: not.an.event",
                "code": "unknown_event",
            }

        engine_client.drain_released.set()
        await (await asyncio.wait_for(serve_task, timeout=10))
    finally:
        engine_client.drain_released.set()
        serve_task.cancel()
        loop.remove_signal_handler(signal.SIGTERM)
        loop.remove_signal_handler(signal.SIGINT)
