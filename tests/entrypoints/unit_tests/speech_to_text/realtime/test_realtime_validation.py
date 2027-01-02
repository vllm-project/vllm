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

from vllm.engine.protocol import StreamingInput
from vllm.entrypoints.launchers.launcher import create_server_socket, serve_http
from vllm.entrypoints.speech_to_text.realtime.api_router import (
    router as realtime_router,
)
from vllm.entrypoints.speech_to_text.realtime.connection import RealtimeConnection
from vllm.entrypoints.speech_to_text.realtime.protocol import TranscriptionDone
from vllm.inputs import TokensPrompt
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


def test_realtime_usage_counts_every_input_chunk(monkeypatch):
    """`prompt_tokens` sums the prompts of all input chunks of an utterance,
    not just the first one, and leaves out earlier output tokens that the
    session prompt reports again."""
    chunks = [[1, 2, 3], [7, 8], [11]]
    outputs = [[4, 5], [9, 10], [12]]

    class EngineClient:
        def generate(self, prompt, **kwargs):
            async def results():
                session_prompt: list[int] = []
                turns = iter(outputs)
                async for streaming_input in prompt:
                    token_ids = next(turns)
                    # As in the engine: the session prompt holds every chunk
                    # and all but the last output token of earlier chunks.
                    session_prompt += streaming_input.prompt["prompt_token_ids"]
                    yield RequestOutput(
                        request_id="rt",
                        prompt=None,
                        prompt_token_ids=list(session_prompt),
                        prompt_logprobs=None,
                        outputs=[
                            CompletionOutput(
                                index=0,
                                text="a",
                                token_ids=token_ids,
                                cumulative_logprob=None,
                                logprobs=None,
                            )
                        ],
                        finished=False,
                    )
                    session_prompt += token_ids[:-1]

            return results()

    async def streaming_input():
        for token_ids in chunks:
            yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=token_ids))

    sent = []

    async def send(event):
        sent.append(event)

    connection = object.__new__(RealtimeConnection)
    connection.connection_id = "test"
    connection.serving = SimpleNamespace(
        model_cls=SimpleNamespace(realtime_max_tokens=8),
        model_config=SimpleNamespace(is_encoder_decoder=False),
        engine_client=EngineClient(),
    )
    connection.audio_queue = asyncio.Queue()
    connection._is_connected = True
    monkeypatch.setattr(connection, "send", send)

    asyncio.run(connection._run_generation(streaming_input(), asyncio.Queue()))

    done = sent[-1]
    assert isinstance(done, TranscriptionDone)
    assert done.usage is not None
    assert done.usage.prompt_tokens == 6
    assert done.usage.completion_tokens == 5
    assert done.usage.total_tokens == 11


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
        self.model_config = SimpleNamespace(is_encoder_decoder=False)

    def _is_model_supported(self, model):
        return model == MODEL_NAME

    async def transcribe_realtime(
        self, audio_stream, input_stream, language=None, request_prompt=""
    ):
        async for _ in audio_stream:
            yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=[1]))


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
