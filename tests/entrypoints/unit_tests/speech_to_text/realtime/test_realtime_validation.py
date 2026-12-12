# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import signal
import threading
from functools import partial
from types import SimpleNamespace

import numpy as np
import pybase64 as base64
import pytest
import websockets
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.launchers.launcher import create_server_socket, serve_http
from vllm.entrypoints.openai.models.serving import BaseModelPath, OpenAIServingModels
from vllm.entrypoints.speech_to_text.realtime import connection as realtime_connection
from vllm.entrypoints.speech_to_text.realtime.api_router import (
    router as realtime_router,
)
from vllm.entrypoints.speech_to_text.realtime.connection import RealtimeConnection
from vllm.entrypoints.speech_to_text.realtime.serving import OpenAIServingRealtime
from vllm.entrypoints.speech_to_text.realtime.turn_detection import (
    FRAME_SAMPLES,
    TurnDetector,
)
from vllm.model_executor import model_loader
from vllm.model_executor.models.qwen3_asr_realtime import Qwen3ASRRealtimeGeneration
from vllm.outputs import CompletionOutput, RequestOutput

MODEL_NAME = "mistralai/Voxtral-Mini-4B-Realtime-2602"

VAD_TEST_MODEL = "Qwen/Qwen3-ASR-0.6B"


@pytest.fixture
def realtime_websocket(monkeypatch):
    """Run the WebSocket route without a transcription engine."""

    class EngineClient:
        model_config = None
        renderer = None
        input_processor = None

    engine = EngineClient()
    models = OpenAIServingModels(
        engine, [BaseModelPath(VAD_TEST_MODEL, VAD_TEST_MODEL)]
    )
    monkeypatch.setattr(
        model_loader, "get_model_cls", lambda _: Qwen3ASRRealtimeGeneration
    )
    serving = OpenAIServingRealtime(engine, models, request_logger=None)
    app = FastAPI()
    app.include_router(realtime_router)
    app.state.openai_serving_realtime = serving
    try:
        with TestClient(app) as client, client.websocket_connect("/v1/realtime") as ws:
            assert ws.receive_json()["type"] == "session.created"
            yield ws
    finally:
        serving.turn_detection_executor.shutdown(wait=True)


def _use_frame_scores(monkeypatch, scores):
    scores = iter(scores)

    def score(_frame):
        probability = next(scores, None)
        if probability is None:
            raise RuntimeError("Silero failed")
        return probability

    monkeypatch.setattr(
        realtime_connection,
        "TurnDetector",
        partial(
            TurnDetector, new_frame_scorer=lambda: score, turn_scorer=lambda _: 0.9
        ),
    )


def _session_update(turn_detection):
    return {
        "type": "session.update",
        "model": VAD_TEST_MODEL,
        "turn_detection": turn_detection,
    }


def _append_frames(ws, count):
    audio = base64.b64encode(bytes(2 * count * FRAME_SAMPLES)).decode()
    ws.send_json({"type": "input_audio_buffer.append", "audio": audio})


@pytest.mark.parametrize("vad_type", ["server_vad", "semantic_vad"])
@pytest.mark.timeout(15)
def test_ignored_turn_detection_flags_preserve_active_turn(
    realtime_websocket, monkeypatch, vad_type
):
    _use_frame_scores(monkeypatch, [0.9] * 4)
    ws = realtime_websocket
    ws.send_json(_session_update({"type": vad_type, "create_response": False}))
    _append_frames(ws, 3)
    assert ws.receive_json()["type"] == "input_audio_buffer.speech_started"

    ws.send_json(_session_update({"type": vad_type, "create_response": True}))
    # The extra frame distinguishes a stop on the flag change from the
    # expected stop when the client disables detection.
    _append_frames(ws, 1)
    ws.send_json(_session_update(None))
    assert ws.receive_json() == {
        "type": "input_audio_buffer.speech_stopped",
        "audio_end_ms": 128,
    }


@pytest.mark.parametrize("client_saw_start", [False, True])
@pytest.mark.timeout(15)
def test_turn_detection_failure_closes_only_a_reported_start(
    realtime_websocket, monkeypatch, client_saw_start
):
    ws = realtime_websocket
    scores = [0.9] * 3 + ([0.0] if client_saw_start else [])
    _use_frame_scores(monkeypatch, scores)
    ws.send_json(_session_update({"type": "server_vad", "silence_duration_ms": 0}))

    if client_saw_start:
        _append_frames(ws, 3)
        assert ws.receive_json()["type"] == "input_audio_buffer.speech_started"
        _append_frames(ws, 2)
        assert ws.receive_json() == {
            "type": "input_audio_buffer.speech_stopped",
            "audio_end_ms": 160,
        }
    else:
        _append_frames(ws, 4)
    event = ws.receive_json()
    assert event.get("code") == "turn_detection_failed", event


@pytest.mark.parametrize(
    ("threshold", "error"),
    [(7, "invalid_turn_detection"), (0.5, "turn_detection_unavailable")],
)
@pytest.mark.timeout(15)
def test_rejected_initial_turn_detection_update_does_not_enable_commit(
    realtime_websocket, monkeypatch, threshold, error
):
    def unavailable(*args, **kwargs):
        raise RuntimeError("model could not load")

    monkeypatch.setattr(realtime_connection, "TurnDetector", unavailable)
    ws = realtime_websocket
    ws.send_json(_session_update({"type": "server_vad", "threshold": threshold}))
    assert ws.receive_json()["code"] == error

    ws.send_json({"type": "input_audio_buffer.commit", "final": True})
    # The following error shows the commit was processed even if it was
    # incorrectly accepted without a response.
    ws.send_json({"type": "unused"})
    assert ws.receive_json()["code"] == "model_not_validated"


@pytest.mark.timeout(15)
def test_invalid_language_update_preserves_active_turn(realtime_websocket, monkeypatch):
    _use_frame_scores(monkeypatch, [0.9] * 4)
    ws = realtime_websocket
    ws.send_json(
        {
            **_session_update({"type": "server_vad"}),
            "language": "en",
            "prompt": "Edison's phonograph.",
        }
    )
    _append_frames(ws, 3)
    assert ws.receive_json()["type"] == "input_audio_buffer.speech_started"

    ws.send_json({**_session_update(None), "language": "invalid"})
    assert ws.receive_json()["code"] == "invalid_language"
    _append_frames(ws, 1)
    ws.send_json(_session_update(None))
    assert ws.receive_json() == {
        "type": "input_audio_buffer.speech_stopped",
        "audio_end_ms": 128,
    }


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
