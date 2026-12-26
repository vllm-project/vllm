# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import signal
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import websockets
from fastapi import FastAPI

from vllm.entrypoints.launchers.launcher import create_server_socket, serve_http
from vllm.entrypoints.speech_to_text.realtime.api_router import (
    router as realtime_router,
)
from vllm.entrypoints.speech_to_text.realtime.connection import RealtimeConnection
from vllm.model_executor.models.interfaces import (
    SupportsPersistentState,
    SupportsRealtime,
)
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams

MODEL_NAME = "mistralai/Voxtral-Mini-4B-Realtime-2602"


class _RealtimeModel(SupportsRealtime):
    """An ordinary realtime model that keeps the `SupportsRealtime` defaults."""


class _NoFeedbackRealtimeModel(SupportsRealtime):
    """A realtime model whose outputs do not feed its next input."""

    realtime_max_tokens = 4
    realtime_feeds_output_tokens = False


class _InputDrivenRealtimeModel(SupportsPersistentState, SupportsRealtime):
    """An input-driven realtime model that leaves output feedback on."""

    persistent_state_stream_mode = "input_driven"
    persistent_state_max_row_output_tokens = 3


class _InputDrivenNoFeedbackRealtimeModel(_InputDrivenRealtimeModel):
    """An input-driven realtime model that turns output feedback off."""

    realtime_feeds_output_tokens = False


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
        model_cls=_RealtimeModel,
        engine_client=EngineClient(),
    )
    connection.audio_queue = asyncio.Queue()
    connection._is_connected = True
    monkeypatch.setattr(connection, "send", send)

    asyncio.run(connection._run_generation(streaming_input(), asyncio.Queue()))

    assert len(transcription_outputs) == 1
    assert transcription_outputs[0].is_watermarked is None


class _RecordingWebSocket:
    """A client socket that keeps each event the server sends."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send_text(self, data: str) -> None:
        self.events.append(json.loads(data))


@dataclass
class _Session:
    sampling_params: SamplingParams
    fed_token_ids: list[list[int]]
    events: list[dict]


def _output(
    token_ids: list[int], *, text: str = "a", finished: bool = False
) -> RequestOutput:
    return RequestOutput(
        request_id="rt",
        prompt=None,
        prompt_token_ids=[0],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=token_ids,
                cumulative_logprob=None,
                logprobs=None,
            )
        ],
        finished=finished,
    )


def _run_session(
    model_cls: type,
    outputs_to_return: list[list[int] | RequestOutput],
    failure: Exception | None = None,
) -> _Session:
    """Run one realtime generation whose engine returns one output per entry of
    `outputs_to_return`, given as the output or its token ids, and then raises
    `failure`, if set.

    The serving object holds only `model_cls` and the engine client, so a
    route that read a `ModelConfig` would end the session with an error.
    """
    generate_kwargs: list[dict] = []

    class EngineClient:
        def generate(self, **kwargs):
            generate_kwargs.append(kwargs)

            async def outputs():
                for entry in outputs_to_return:
                    yield entry if isinstance(entry, RequestOutput) else _output(entry)
                if failure is not None:
                    raise failure

            return outputs()

    async def streaming_input():
        chunk: np.ndarray
        for chunk in ():
            yield chunk

    websocket = _RecordingWebSocket()
    connection = RealtimeConnection(
        websocket,
        SimpleNamespace(model_cls=model_cls, engine_client=EngineClient()),
    )
    connection._is_connected = True
    input_stream: asyncio.Queue[list[int]] = asyncio.Queue()

    asyncio.run(connection._run_generation(streaming_input(), input_stream))

    fed = [input_stream.get_nowait() for _ in range(input_stream.qsize())]
    return _Session(generate_kwargs[0]["sampling_params"], fed, websocket.events)


def test_supports_realtime_feeds_output_tokens_by_default():
    assert SupportsRealtime.realtime_feeds_output_tokens is True


def test_realtime_route_feeds_no_token_ids_when_the_model_turns_feedback_off():
    """The route reads `realtime_feeds_output_tokens` through `model_cls` and,
    when it is false, puts no token ids on `input_stream`."""
    session = _run_session(_NoFeedbackRealtimeModel, [[5, 6], [7]])

    assert session.fed_token_ids == []
    assert session.events[-1]["type"] == "transcription.done"


def test_realtime_route_feeds_each_output_token_ids_by_default():
    session = _run_session(_RealtimeModel, [[5, 6], [7]])

    assert session.fed_token_ids == [[5, 6], [7]]


def _deltas(session: _Session) -> list[str]:
    return [
        event["delta"]
        for event in session.events
        if event["type"] == "transcription.delta"
    ]


@pytest.mark.parametrize(
    "model_cls", [_RealtimeModel, _InputDrivenNoFeedbackRealtimeModel]
)
def test_realtime_route_sends_no_delta_for_an_unfinished_output_without_tokens(
    model_cls,
):
    """For every realtime model, an output with no token ids that does not
    finish the request, such as an input-driven row's empty completion report,
    sends no `transcription.delta`; outputs with token ids still do."""
    session = _run_session(model_cls, [[5], _output([], text=""), [7]])

    assert _deltas(session) == ["a", "a"]
    assert session.events[-1]["type"] == "transcription.done"


def test_realtime_route_sends_the_delta_of_a_finishing_output_without_tokens():
    """An output that finishes the request sends its delta even with no token
    ids."""
    session = _run_session(
        _InputDrivenNoFeedbackRealtimeModel,
        [[5], _output([], text="", finished=True)],
    )

    assert _deltas(session) == ["a", ""]
    assert session.events[-1]["type"] == "transcription.done"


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
