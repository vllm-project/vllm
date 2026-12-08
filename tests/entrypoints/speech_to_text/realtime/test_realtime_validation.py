# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import signal
import threading
import warnings
from functools import partial
from types import SimpleNamespace
from typing import cast

import numpy as np
import pybase64 as base64
import pytest
import websockets
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.utils import ROCM_EXTRA_ARGS, RemoteOpenAIServer
from vllm.assets.audio import AudioAsset
from vllm.config import ModelConfig
from vllm.config.speech_to_text import SpeechToTextParams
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
from vllm.inputs import TokensPrompt
from vllm.model_executor import model_loader
from vllm.model_executor.models.qwen3_asr import Qwen3ASRForConditionalGeneration
from vllm.model_executor.models.qwen3_asr_realtime import Qwen3ASRRealtimeGeneration
from vllm.multimodal.media.audio import load_audio
from vllm.outputs import CompletionOutput, RequestOutput

MISTRAL_FORMAT_ARGS = [
    "--tokenizer_mode",
    "mistral",
    "--config_format",
    "mistral",
    "--load_format",
    "mistral",
] + ROCM_EXTRA_ARGS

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


def _get_websocket_url(server: RemoteOpenAIServer) -> str:
    """Convert HTTP URL to WebSocket URL for realtime endpoint."""
    http_url = server.url_root
    ws_url = http_url.replace("http://", "ws://")
    return f"{ws_url}/v1/realtime"


async def receive_event(ws, timeout: float = 60.0) -> dict:
    """Receive and parse JSON event from WebSocket."""
    message = await asyncio.wait_for(ws.recv(), timeout=timeout)
    return json.loads(message)


async def send_event(ws, event: dict) -> None:
    """Send JSON event to WebSocket."""
    await ws.send(json.dumps(event))


@pytest.fixture
def mary_had_lamb_audio_chunks() -> list[str]:
    """Audio split into ~1 second chunks for streaming."""
    path = AudioAsset("mary_had_lamb").get_local_path()
    audio, _ = load_audio(str(path), sr=16000, mono=True)

    # Split into ~0.1 second chunks (1600 samples at 16kHz)
    chunk_size = 1600
    chunks = []
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i : i + chunk_size]
        chunk_int16 = (chunk * 32767).astype(np.int16)
        chunk_bytes = chunk_int16.tobytes()
        chunks.append(base64.b64encode(chunk_bytes).decode("utf-8"))

    return chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_multi_chunk_streaming(model_name, mary_had_lamb_audio_chunks):
    """Test streaming multiple audio chunks before committing."""
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)
        async with websockets.connect(ws_url) as ws:
            # Receive session.created
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            await send_event(ws, {"type": "session.update", "model": model_name})

            # Wait for the server to acknowledge the session update.
            try:
                while True:
                    event = await receive_event(ws, timeout=5.0)
                    if event["type"] == "session.updated":
                        break
            except TimeoutError:
                warnings.warn(
                    f"session.updated not received within {5.0}s after "
                    "session.update. The server may not implement this event.",
                    stacklevel=2,
                )

            # (ROCm) Warm-up: send a non-final commit (required to start
            # transcription) with a small audio chunk to trigger aiter
            # compilation on first use.
            await send_event(ws, {"type": "input_audio_buffer.commit"})
            await send_event(
                ws,
                {
                    "type": "input_audio_buffer.append",
                    "audio": mary_had_lamb_audio_chunks[0],
                },
            )
            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            # (ROCm) Drain all warm-up responses with generous timeout for
            # JIT compilation
            warmup_done = False
            while not warmup_done:
                event = await receive_event(ws, timeout=600.0)
                if event["type"] in ("transcription.done", "error"):
                    warmup_done = True

            # Now send the real test audio
            await send_event(ws, {"type": "input_audio_buffer.commit"})

            # Send multiple audio chunks
            for chunk in mary_had_lamb_audio_chunks:
                await send_event(
                    ws, {"type": "input_audio_buffer.append", "audio": chunk}
                )

            # Send commit to end
            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            # Collect transcription deltas
            full_text = ""
            done_received = False

            while not done_received:
                event = await receive_event(ws, timeout=60.0)

                if event["type"] == "transcription.delta":
                    full_text += event["delta"]
                elif event["type"] == "transcription.done":
                    done_received = True
                    assert "text" in event
                elif event["type"] == "error":
                    pytest.fail(f"Received error: {event}")

            # Verify transcription contains expected content
            assert event["type"] == "transcription.done"
            assert event["text"] == full_text
            assert full_text == (
                " First words I spoke in the original phonograph."
                " A little piece of practical poetry. Mary had a little lamb,"
                " it sleeps with quite a flow, and everywhere that Mary went,"
                " the lamb was sure to go."
            ) or full_text == (
                " First words I spoke in the original phonograph."
                " A little piece of practical poetry. Mary had a little lamb,"
                " it squeaked with quite a flow, and everywhere that Mary went,"
                " the lamb was sure to go."
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_empty_commit_does_not_crash_engine(
    model_name, mary_had_lamb_audio_chunks
):
    """Test that committing without audio does not crash the engine.

    Regression test for https://github.com/vllm-project/vllm/issues/34532.
    An empty commit (no prior input_audio_buffer.append) used to trigger
    `AssertionError: For realtime you must provide a multimodal_embedding
    at every step` which killed the entire engine process, disconnecting
    every connected client.
    """
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)

        # --- First connection: empty commit (no audio appended) ----------
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            await send_event(ws, {"type": "session.update", "model": model_name})

            try:
                while True:
                    event = await receive_event(ws, timeout=5.0)
                    if event["type"] == "session.updated":
                        break
            except TimeoutError:
                warnings.warn(
                    f"session.updated not received within {5.0}s after "
                    "session.update. The server may not implement this event.",
                    stacklevel=2,
                )

            # Start generation without sending any audio
            await send_event(ws, {"type": "input_audio_buffer.commit"})

            # Immediately signal end-of-audio
            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            # We should get *some* response (error or empty transcription),
            # but the engine must NOT crash.
            # (ROCm) Use generous timeout for first request (aiter JIT compilation)
            event = await receive_event(ws, timeout=360.0)
            assert event["type"] in (
                "error",
                "transcription.done",
                "transcription.delta",
            )

        # --- Second connection: normal transcription ---------------------
        # Verifies the engine is still alive after the empty commit above.
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            await send_event(ws, {"type": "session.update", "model": model_name})

            try:
                while True:
                    event = await receive_event(ws, timeout=5.0)
                    if event["type"] == "session.updated":
                        break
            except TimeoutError:
                warnings.warn(
                    f"session.updated not received within {5.0}s after "
                    "session.update. The server may not implement this event.",
                    stacklevel=2,
                )

            # Start transcription
            await send_event(ws, {"type": "input_audio_buffer.commit"})

            for chunk in mary_had_lamb_audio_chunks:
                await send_event(
                    ws, {"type": "input_audio_buffer.append", "audio": chunk}
                )

            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            done_received = False
            while not done_received:
                event = await receive_event(ws, timeout=60.0)
                if event["type"] == "transcription.done":
                    done_received = True
                elif event["type"] == "error":
                    pytest.fail(f"Engine error after empty commit: {event}")
            assert done_received


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_session_update_invalid_model_returns_error(model_name):
    """Test that session.update with an invalid model returns an error."""
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            # Send session.update with a model that doesn't exist
            await send_event(
                ws,
                {"type": "session.update", "model": "nonexistent-model"},
            )

            event = await receive_event(ws, timeout=10.0)
            assert event["type"] == "error"
            assert "nonexistent-model" in event["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_commit_without_session_update_returns_error(model_name):
    """Test that committing before validating the model returns an error
    and does not fall through to processing."""
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            # Send commit without sending session.update first
            await send_event(
                ws,
                {"type": "input_audio_buffer.commit", "final": True},
            )

            event = await receive_event(ws, timeout=10.0)
            assert event["type"] == "error"
            assert "model_not_validated" in event.get("code", "")


async def _stream_with_turn_detection(
    ws_url: str,
    model_name: str,
    turn_detection: dict,
    chunks: list[str],
) -> tuple[list[tuple[str, int]], str]:
    """One session: turn events and transcription for `chunks`."""
    async with websockets.connect(ws_url) as ws:
        event = await receive_event(ws, timeout=30.0)
        assert event["type"] == "session.created"
        await send_event(
            ws,
            {
                "type": "session.update",
                "model": model_name,
                "turn_detection": turn_detection,
            },
        )
        await send_event(ws, {"type": "input_audio_buffer.commit"})
        for chunk in chunks:
            await send_event(ws, {"type": "input_audio_buffer.append", "audio": chunk})
        await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

        turns: list[tuple[str, int]] = []
        full_text = ""
        while True:
            event = await receive_event(ws, timeout=60.0)
            if event["type"] == "input_audio_buffer.speech_started":
                turns.append(("start", event["audio_start_ms"]))
            elif event["type"] == "input_audio_buffer.speech_stopped":
                turns.append(("stop", event["audio_end_ms"]))
            elif event["type"] == "transcription.delta":
                full_text += event["delta"]
            elif event["type"] == "transcription.done":
                return turns, full_text
            elif event["type"] == "error":
                pytest.fail(f"Received error: {event}")


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_turn_detection_events_alongside_transcription(
    model_name, mary_had_lamb_audio_chunks
):
    """With turn detection on, the client gets the turn boundaries and the
    transcription still arrives; an invalid setting is rejected."""
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    silence = base64.b64encode(np.zeros(1600, dtype=np.int16).tobytes()).decode()
    # The clip, then 3 s of silence so the last turn ends under either type.
    chunks = mary_had_lamb_audio_chunks + [silence] * 30
    clip_ms = len(chunks) * 100
    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)

        async with websockets.connect(ws_url) as ws:
            await receive_event(ws, timeout=30.0)
            await send_event(
                ws,
                {
                    "type": "session.update",
                    "model": model_name,
                    "turn_detection": {"type": "server_vad", "threshold": 7},
                },
            )
            event = await receive_event(ws, timeout=10.0)
            assert event["type"] == "error"
            assert event["code"] == "invalid_turn_detection"
            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})
            event = await receive_event(ws, timeout=10.0)
            assert event["code"] == "model_not_validated"

        for turn_detection in (
            {"type": "server_vad"},
            {"type": "semantic_vad", "eagerness": "high"},
        ):
            turns, full_text = await _stream_with_turn_detection(
                ws_url, model_name, turn_detection, chunks
            )
            # Turns alternate start/stop, in order, the last one closed by the
            # silence.
            assert turns, f"no turn events for {turn_detection}"
            assert [kind for kind, _ in turns] == ["start", "stop"] * (len(turns) // 2)
            times = [ms for _, ms in turns]
            assert times == sorted(times)
            assert times[-1] <= clip_ms
            assert "Mary had a little lamb" in full_text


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


@pytest.mark.asyncio
async def test_qwen3_asr_session_language_and_prompt(mary_had_lamb_audio_chunks):
    """`language` and `prompt` from session.update must reach the Qwen3-ASR
    realtime prompt as `get_generation_prompt()` builds it for
    /v1/audio/transcriptions."""
    model_name = "Qwen/Qwen3-ASR-0.6B"
    server_args = [
        "--enforce-eager",
        "--max-model-len",
        "2048",
        "--hf-overrides",
        json.dumps({"architectures": ["Qwen3ASRRealtimeGeneration"]}),
    ] + ROCM_EXTRA_ARGS
    sessions = {
        "language": {"language": "en"},
        "prompt": {"prompt": "Edison's phonograph."},
        "language+prompt": {"language": "en", "prompt": "Edison's phonograph."},
    }

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)

        async def prompt_tokens(**session) -> int:
            async with websockets.connect(ws_url) as ws:
                event = await receive_event(ws, timeout=30.0)
                assert event["type"] == "session.created"
                await send_event(
                    ws, {"type": "session.update", "model": model_name, **session}
                )
                await send_event(ws, {"type": "input_audio_buffer.commit"})
                # ~4 s of audio, i.e. a single realtime segment
                for chunk in mary_had_lamb_audio_chunks[:40]:
                    await send_event(
                        ws, {"type": "input_audio_buffer.append", "audio": chunk}
                    )
                await send_event(
                    ws, {"type": "input_audio_buffer.commit", "final": True}
                )
                while True:
                    event = await receive_event(ws, timeout=360.0)
                    if event["type"] == "transcription.done":
                        return event["usage"]["prompt_tokens"]
                    assert event["type"] != "error", event

        default = await prompt_tokens()
        realtime = {name: await prompt_tokens(**s) for name, s in sessions.items()}

    # Every session streams the same audio, so the audio tokens cancel out and
    # each session must add exactly the text tokens of the REST prompt.
    model_config = ModelConfig(model=model_name)
    stt_config = Qwen3ASRForConditionalGeneration.get_speech_to_text_config(
        model_config, "transcribe"
    )

    def rest_prompt_len(language: str | None = None, prompt: str = "") -> int:
        rest_prompt = Qwen3ASRForConditionalGeneration.get_generation_prompt(
            SpeechToTextParams(
                audio=np.zeros(1, dtype=np.float32),
                stt_config=stt_config,
                model_config=model_config,
                language=language,
                request_prompt=prompt,
            )
        )
        return len(cast(TokensPrompt, rest_prompt)["prompt_token_ids"])

    for name, session in sessions.items():
        expected = rest_prompt_len(**session) - rest_prompt_len()
        assert expected > 0, name
        assert realtime[name] - default == expected, name
