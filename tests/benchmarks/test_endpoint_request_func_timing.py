# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Timing-accounting invariants for the streaming benchmark request functions.

serve.py derives TPOT as (latency - ttft) / (output_len - 1), which only means
"average inter-token latency" if latency - ttft == sum(itl). These tests pin
that identity, pin that the trailing choice-less usage chunk does not extend
the measured end of the request, and pin that chat chunks carrying no token
(the opening role chunk, an empty delta) are skipped for TTFT and ITL while a
token that renders as an empty string is still counted.

Driven against a fake session and a scripted clock: no GPU, model, or socket.
"""

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pytest

import vllm.benchmarks.lib.endpoint_request_func as request_func_module
from vllm.benchmarks.lib.endpoint_request_func import (
    RequestFuncInput,
    RequestFuncOutput,
    StreamedResponseHandler,
    _update_server_metrics,
    async_request_openai_audio,
    async_request_openai_chat_completions,
    async_request_openai_completions,
)
from vllm.benchmarks.serve import _get_server_metrics_results, calculate_metrics

pytestmark = pytest.mark.skip_global_cleanup

AUDIO_SAMPLE_RATE = 16_000


class _ScriptedClock:
    """A deterministic stand-in for time.perf_counter.

    Each read advances the clock by exactly one tick, so what a code path
    observes depends only on how many times it reads the clock. A stray or
    misattributed read then shows up as a whole tick of drift rather than as
    sub-microsecond jitter, which keeps these assertions free of flakiness.
    """

    def __init__(self, tick: float = 1.0, start: float = 1000.0) -> None:
        self.tick = tick
        self._now = start

    def __call__(self) -> float:
        value = self._now
        self._now += self.tick
        return value


class _FakeTime:
    """Namespace substituted for the module-level time import."""

    def __init__(self, perf_counter) -> None:
        self.perf_counter = perf_counter


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _token_chunk(index: int, *, chat: bool) -> bytes:
    if chat:
        choice = {"index": 0, "delta": {"content": f"tok{index} "}}
    else:
        choice = {"index": 0, "text": f"tok{index} "}
    return _sse({"id": "cmpl-test", "object": "x", "choices": [choice]})


def _usage_chunk(
    n_tokens: int,
    *,
    prompt_tokens: int = 7,
    metrics: dict[str, Any] | None = None,
) -> bytes:
    payload = {
        "id": "cmpl-test",
        "object": "x",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n_tokens,
            "total_tokens": prompt_tokens + n_tokens,
        },
    }
    if metrics is not None:
        payload["metrics"] = metrics
    return _sse(payload)


def _role_chunk(role: str = "assistant") -> bytes:
    choice = {"index": 0, "delta": {"role": role, "content": ""}}
    return _sse(
        {"id": "cmpl-test", "object": "chat.completion.chunk", "choices": [choice]}
    )


def _empty_chunk() -> bytes:
    choice = {"index": 0, "delta": {}}
    return _sse(
        {"id": "cmpl-test", "object": "chat.completion.chunk", "choices": [choice]}
    )


def _build_stream(
    n_tokens: int,
    *,
    chat: bool,
    ttft_delay: float = 0.0,
    itl_delay: float = 0.0,
    usage_delay: float = 0.0,
    metrics: dict[str, Any] | None = None,
) -> list[tuple[float, bytes]]:
    """Build `(delay_before_chunk, payload)` pairs for one streamed response.

    `vllm bench serve` always requests `stream_options.include_usage`, so a
    choice-less usage chunk always trails the final token.
    """
    chunks = [
        (ttft_delay if i == 0 else itl_delay, _token_chunk(i, chat=chat))
        for i in range(n_tokens)
    ]
    chunks.append((usage_delay, _usage_chunk(n_tokens, metrics=metrics)))
    chunks.append((0.0, b"data: [DONE]\n\n"))
    return chunks


class _FakeContent:
    def __init__(self, chunks: list[tuple[float, bytes]]) -> None:
        self._chunks = chunks

    async def iter_any(self):
        for delay, payload in self._chunks:
            if delay:
                await asyncio.sleep(delay)
            yield payload

    # The legacy script iterates ``response.content`` directly.
    def __aiter__(self):
        return self.iter_any()


class _FakeResponse:
    def __init__(self, chunks: list[tuple[float, bytes]]) -> None:
        self.status = 200
        self.reason = "OK"
        self.content = _FakeContent(chunks)

    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeSession:
    """Returns a scripted SSE stream for any request, without touching a socket."""

    def __init__(self, chunks: list[tuple[float, bytes]]) -> None:
        self._chunks = chunks

    def post(self, **kwargs: Any) -> _FakeResponse:
        del kwargs
        return _FakeResponse(self._chunks)

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


# (id, request function, api url, is_chat_payload)
_STREAM_ERROR_MESSAGE = "internal server error during generation"


def _error_chunk(message: str = _STREAM_ERROR_MESSAGE) -> bytes:
    """The error envelope the server sends inside an HTTP 200 stream.

    The stream generators dump an `ErrorResponse` through
    `create_streaming_error_response`, so the event carries an `error`
    object and no `choices`. A dead engine, a failed tool parser and a
    generation error all arrive this way, so the message itself is arbitrary.
    """
    return _sse(
        {
            "error": {
                "message": message,
                "type": "InternalServerError",
                "param": None,
                "code": 500,
            }
        }
    )


STREAMING_ENDPOINTS = [
    (
        "completions",
        async_request_openai_completions,
        "http://test/v1/completions",
        False,
    ),
    (
        "chat",
        async_request_openai_chat_completions,
        "http://test/v1/chat/completions",
        True,
    ),
    (
        "audio",
        async_request_openai_audio,
        "http://test/v1/audio/transcriptions",
        True,
    ),
]


def _make_input(api_url: str, n_tokens: int, endpoint_id: str) -> RequestFuncInput:
    multi_modal_content = None
    if endpoint_id == "audio":
        # A short silent clip; only its duration is read by the request func.
        multi_modal_content = {
            "audio": (
                np.zeros(AUDIO_SAMPLE_RATE // 10, dtype=np.float32),
                AUDIO_SAMPLE_RATE,
            )
        }
    return RequestFuncInput(
        prompt="hello",
        api_url=api_url,
        prompt_len=7,
        output_len=n_tokens,
        model="test-model",
        multi_modal_content=multi_modal_content,
    )


@pytest.mark.parametrize("complete", [True, False])
def test_diarized_audio_stream(monkeypatch: pytest.MonkeyPatch, complete: bool) -> None:
    monkeypatch.setattr(request_func_module, "time", _FakeTime(_ScriptedClock()))
    events: list[dict[str, Any]] = [
        {"type": "transcript.text.delta", "delta": ""},
        {"type": "transcript.text.delta", "delta": "Hello"},
        {"type": "transcript.text.segment", "text": "Hello", "speaker": "A"},
        {"type": "transcript.text.delta", "delta": " 你好"},
        {"type": "transcript.text.segment", "text": "你好", "speaker": "B"},
    ]
    if complete:
        events.append(
            {
                "type": "transcript.text.done",
                "text": "Hello 你好",
                "usage": {"type": "tokens", "input_tokens": 120, "output_tokens": 30},
            }
        )
    chunks = [(0.0, _sse(event)) for event in events]
    chunks.append((0.0, b"data: [DONE]\n\n"))
    request = _make_input("http://test/v1/audio/transcriptions", 32, "audio")
    request.extra_body = {"response_format": "diarized_json"}
    output = asyncio.run(async_request_openai_audio(request, _FakeSession(chunks)))

    if not complete:
        assert not output.success
        assert "transcript.text.done" in output.error
        return
    assert output.success, output.error
    assert output.generated_text == "Hello 你好"
    assert (output.prompt_len, output.output_tokens) == (120, 30)
    assert (output.ttft, output.latency) == (2.0, 6.0)
    assert output.itl == []  # Segment boundaries do not expose token times.
    metrics, lengths = calculate_metrics(
        input_requests=[],
        outputs=[output],
        dur_s=6.0,
        tokenizer=None,
        selected_percentiles=[99],
        goodput_config_dict={"e2el": 7000},
        token_timestamps_available=False,
    )
    assert lengths == [30] and metrics.output_throughput == 5.0
    assert metrics.max_output_tokens_per_s is None
    assert metrics.max_concurrent_requests == 1
    assert metrics.request_goodput == pytest.approx(1 / 6)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_fragmented_diarized_transcript(monkeypatch, newline):
    text = "测试ab" * 512
    events: list[dict[str, Any]] = [
        {"type": "transcript.text.delta", "delta": text},
        {"type": "transcript.text.segment", "text": text, "speaker": "A"},
        {
            "type": "transcript.text.done",
            "text": text,
            "usage": {"type": "tokens", "input_tokens": 7, "output_tokens": 9},
        },
    ]
    separator = newline * 2
    wire = (
        b": keep-alive"
        + separator
        + separator.join(
            b"event: "
            + event["type"].encode()
            + newline
            + b"data:"
            + json.dumps(event, ensure_ascii=False).encode()
            for event in events
        )
        + separator
        + b"data: [DONE]"
        + separator
    )
    # Split UTF-8 characters, frame delimiters, and the repeated full transcript.
    chunks = [(0.0, wire[i : i + 7]) for i in range(0, len(wire), 7)]
    request = _make_input("http://test/v1/audio/transcriptions", 16, "audio")
    request.extra_body = {"response_format": "diarized_json"}

    # Bound the amount of JSON parsed independently of machine speed.
    loads = json.loads
    parsed_chars = 0

    def count_input(payload):
        nonlocal parsed_chars
        parsed_chars += len(payload)
        return loads(payload)

    monkeypatch.setattr(request_func_module.json, "loads", count_input)
    output = asyncio.run(async_request_openai_audio(request, _FakeSession(chunks)))
    assert output.success, output.error
    assert (output.generated_text, output.prompt_len, output.output_tokens) == (
        text,
        7,
        9,
    )
    assert parsed_chars <= len(wire)


@pytest.mark.parametrize("token_timestamps_available", [False, True])
def test_peak_concurrency_counts_overlapping_requests(token_timestamps_available):
    # Three requests touch the same second. One ends exactly as another begins.
    outputs = [
        RequestFuncOutput(success=True, start_time=start, latency=0.5, output_tokens=1)
        for start in (10.0, 10.25, 10.5)
    ]
    metrics, _ = calculate_metrics(
        [], outputs, 1.0, None, [99], {}, token_timestamps_available
    )
    assert metrics.max_concurrent_requests == 2


def test_peak_throughput_weights_streamed_chunks():
    outputs = [
        RequestFuncOutput(success=False),
        RequestFuncOutput(
            success=True, start_time=10.0, latency=1.5, itl=[1.25], output_tokens=7
        ),
        RequestFuncOutput(success=True, start_time=10.5, latency=0.2, output_tokens=2),
    ]
    metrics, _ = calculate_metrics([], outputs, 2.0, None, [99], {})
    # First second: half the seven-token request plus the two-token request.
    assert metrics.max_output_tokens_per_s == 5.5


def _run(
    request_func,
    api_url: str,
    endpoint_id: str,
    chunks,
    n_tokens: int,
    *,
    expect_success: bool = True,
):
    output = asyncio.run(
        request_func(
            _make_input(api_url, n_tokens, endpoint_id),
            _FakeSession(chunks),
        )
    )
    if expect_success:
        assert output.success, output.error
    return output


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS[:2],
    ids=[e[0] for e in STREAMING_ENDPOINTS[:2]],
)
def test_openai_request_preserves_server_queue_time_and_ttft(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """Capture final-chunk server metrics while retaining client timing."""
    monkeypatch.setattr(request_func_module, "time", _FakeTime(_ScriptedClock()))
    chunks = _build_stream(
        1,
        chat=chat,
        metrics={"queue_time_ms": 0, "time_to_first_token_ms": 1250.0},
    )
    output = _run(request_func, api_url, endpoint_id, chunks, 1)

    assert output.server_queue_time == 0.0
    assert output.server_ttft == pytest.approx(1.25)
    assert output.ttft == pytest.approx(1.0)
    assert output.latency == pytest.approx(1.0)


@pytest.mark.parametrize(
    "data",
    [
        {"metrics": None},
        {"metrics": {"queue_time_ms": None}},
        {"metrics": "invalid"},
        {},
        {"metrics": {"queue_time_ms": True, "time_to_first_token_ms": False}},
        {"metrics": {"speculative_decoding": {}}},
    ],
)
def test_server_metrics_tolerate_unavailable_values(data: dict[str, Any]) -> None:
    output = RequestFuncOutput()

    _update_server_metrics(output, data)

    assert output.server_queue_time is None
    assert output.server_ttft is None


def test_server_metrics_results_preserve_alignment() -> None:
    outputs = [
        RequestFuncOutput(server_queue_time=0.1, server_ttft=0.2),
        RequestFuncOutput(),
        RequestFuncOutput(server_ttft=0.3),
    ]

    assert _get_server_metrics_results(outputs) == {
        "server_queue_times": [0.1, None, None],
        "server_ttfts": [0.2, None, 0.3],
    }
    assert _get_server_metrics_results([RequestFuncOutput(server_queue_time=0.0)]) == {
        "server_queue_times": [0.0],
        "server_ttfts": [None],
    }
    assert _get_server_metrics_results([RequestFuncOutput(server_ttft=0.0)]) == {
        "server_queue_times": [None],
        "server_ttfts": [0.0],
    }
    assert _get_server_metrics_results([RequestFuncOutput()]) == {}


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_decode_span_identity_is_exact(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """Latency - ttft must equal sum(itl) exactly.

    On a scripted clock this can only drift if a code path reads the clock an
    extra time or attributes a read to the wrong event.
    """
    tick = 1.0
    monkeypatch.setattr(
        request_func_module, "time", _FakeTime(_ScriptedClock(tick=tick))
    )

    n_tokens = 5
    chunks = _build_stream(n_tokens, chat=chat)
    output = _run(request_func, api_url, endpoint_id, chunks, n_tokens)

    assert len(output.itl) == n_tokens - 1
    assert output.output_tokens == n_tokens

    residual = (output.latency - output.ttft) - sum(output.itl)
    assert residual == pytest.approx(0.0, abs=tick / 1000), (
        f"{endpoint_id}: (latency - ttft) - sum(itl) = {residual!r}; "
        f"TPOT is derived from latency - ttft, so it must match the measured "
        f"inter-token latencies"
    )


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_trailing_usage_chunk_does_not_extend_latency(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """E2E latency must end at the last token, not at the usage trailer.

    The usage chunk carries no token, so counting it stretches E2EL (and
    therefore TPOT) by the delivery time of one extra SSE frame. The [DONE]
    sentinel is already excluded on the same grounds.
    """
    tick = 1.0
    clock = _ScriptedClock(tick=tick)
    monkeypatch.setattr(request_func_module, "time", _FakeTime(clock))

    n_tokens = 5
    chunks = _build_stream(n_tokens, chat=chat)
    output = _run(request_func, api_url, endpoint_id, chunks, n_tokens)

    # Clock reads: 1 for the start time, then 1 per non-[DONE] chunk. The last
    # token is therefore read at start + n_tokens ticks; the usage chunk one
    # tick later.
    expected_latency = n_tokens * tick
    assert output.latency == pytest.approx(expected_latency, abs=tick / 1000), (
        f"{endpoint_id}: latency {output.latency} should stop at the final "
        f"token ({expected_latency}), not run on to the usage chunk "
        f"({expected_latency + tick})"
    )


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_prompt_len_comes_from_server_usage(
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """Input tokens are what the server reports, not the dataset's estimate.

    For audio the dataset counts a text prompt the request never sends, while
    the server counts the encoded audio: 1504 tokens for a 15 s Whisper clip.
    """
    n_tokens = 3
    chunks = _build_stream(n_tokens, chat=chat)
    chunks[-2] = (0.0, _usage_chunk(n_tokens, prompt_tokens=1504))
    output = _run(request_func, api_url, endpoint_id, chunks, n_tokens)

    assert output.prompt_len == 1504


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_zero_prompt_tokens_keeps_client_estimate(
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """Some OpenAI-compatible servers send `prompt_tokens: 0` as a placeholder.

    vllm-bench keeps the client estimate in that case, and so does this client.
    """
    n_tokens = 3
    chunks = _build_stream(n_tokens, chat=chat)
    chunks[-2] = (0.0, _usage_chunk(n_tokens, prompt_tokens=0))
    output = _run(request_func, api_url, endpoint_id, chunks, n_tokens)

    assert output.prompt_len == 7


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_decode_span_identity_holds_with_real_clock(
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """The identity also holds against the real clock, with real gaps.

    The residual differences out the same recorded timestamps, so wall clock
    jitter cancels and only float rounding remains; a microsecond bound is
    ample rather than tight.
    """
    n_tokens = 4
    chunks = _build_stream(
        n_tokens, chat=chat, ttft_delay=0.02, itl_delay=0.01, usage_delay=0.02
    )
    output = _run(request_func, api_url, endpoint_id, chunks, n_tokens)

    residual = (output.latency - output.ttft) - sum(output.itl)
    assert abs(residual) < 1e-6, (
        f"{endpoint_id}: (latency - ttft) - sum(itl) drifted by {residual:.9f}s"
    )


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_usage_only_stream_is_not_reported_as_success(
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """A stream with no token chunk must fail rather than report 0 ms.

    Only token chunks move the end of the request, so a degenerate stream
    carrying nothing but a usage trailer leaves latency at zero. Reporting that
    as a success would feed a zero-duration request into the benchmark
    aggregates.
    """
    chunks = [(0.0, _usage_chunk(0)), (0.0, b"data: [DONE]\n\n")]
    output = _run(request_func, api_url, endpoint_id, chunks, 0, expect_success=False)

    assert not output.success
    assert output.itl == []
    assert "TTFT" in output.error


# Significant whitespace at every edge, plus a multibyte character so that a
# split can land inside a UTF-8 sequence.
_BOUNDARY_TEXT = " leading 中 trailing "


@pytest.mark.parametrize(
    "separator", ["\n\n", "\r\n\r\n", "\r\r"], ids=["lf", "crlf", "cr"]
)
@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_streamed_output_is_invariant_to_transport_chunk_boundaries(
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
    separator: str,
) -> None:
    """iter_any() yields arbitrary transport fragments, so parsing must give
    the same result no matter where the byte stream is split, for every SSE
    event separator the spec allows."""
    if chat:
        choice: dict[str, Any] = {"index": 0, "delta": {"content": _BOUNDARY_TEXT}}
    else:
        choice = {"index": 0, "text": _BOUNDARY_TEXT}
    # Not _sse(): its ensure_ascii default would escape the multibyte char.
    event = json.dumps(
        {"id": "cmpl-test", "object": "x", "choices": [choice]}, ensure_ascii=False
    )
    stream = f"data: {event}{separator}data: [DONE]{separator}".encode()

    async def run_all_splits() -> list[tuple[int, bool, str, str]]:
        failures = []
        for split_at in range(1, len(stream)):
            chunks = [(0.0, stream[:split_at]), (0.0, stream[split_at:])]
            output = await request_func(
                _make_input(api_url, 1, endpoint_id),
                _FakeSession(chunks),
            )
            if not output.success or output.generated_text != _BOUNDARY_TEXT:
                error = output.error.splitlines()[-1] if output.error else ""
                failures.append(
                    (split_at, output.success, output.generated_text, error)
                )
        return failures

    assert asyncio.run(run_all_splits()) == []


@pytest.mark.parametrize(
    "endpoint_id,request_func,api_url,chat",
    STREAMING_ENDPOINTS,
    ids=[e[0] for e in STREAMING_ENDPOINTS],
)
def test_error_event_stream_is_not_reported_as_success(
    endpoint_id: str,
    request_func,
    api_url: str,
    chat: bool,
) -> None:
    """A stream ending in a server error event must fail, tokens or not.

    Generation that fails after the response has started cannot change the
    HTTP 200 already sent, so the server reports the failure as an error event
    before `[DONE]`. Counting that request as complete hides the failure and
    feeds its truncated token count and short latency into the aggregates.
    """
    n_tokens = 2
    chunks = [(0.0, _token_chunk(i, chat=chat)) for i in range(n_tokens)]
    chunks.append((0.0, _error_chunk()))
    chunks.append((0.0, b"data: [DONE]\n\n"))

    output = _run(
        request_func, api_url, endpoint_id, chunks, n_tokens, expect_success=False
    )

    assert not output.success
    assert _STREAM_ERROR_MESSAGE in output.error


def test_early_emit_fires_after_separator_split_across_reads() -> None:
    """A separator split across reads leaves a leading newline in the buffer;
    the next complete event must still be emitted early (its timestamp is the
    token's arrival) rather than waiting for its own separator."""
    handler = StreamedResponseHandler()
    assert handler.add_chunk(b'data: {"a": 1}\n') == ['data: {"a": 1}']
    assert handler.add_chunk(b'\ndata: {"a": 2}') == ['data: {"a": 2}']


# ``benchmarks/backend_request_func.py`` is a standalone script rather than a
# package module, so it is loaded by path. It also builds its own ClientSession,
# so the scripted stream is injected by swapping the module's aiohttp reference.
_LEGACY_PATH = Path(__file__).parents[2] / "benchmarks" / "backend_request_func.py"


class _FakeAiohttp:
    """Stands in for the legacy module's aiohttp import."""

    def __init__(self, chunks: list[tuple[float, bytes]]) -> None:
        self._chunks = chunks

    def __getattr__(self, name: str) -> Any:
        return getattr(aiohttp, name)

    def ClientSession(self, **kwargs: Any) -> _FakeSession:  # noqa: N802
        del kwargs
        return _FakeSession(self._chunks)


def _load_legacy():
    spec = importlib.util.spec_from_file_location(
        "legacy_backend_request_func", _LEGACY_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LEGACY_ENDPOINTS = [
    (
        "completions",
        "async_request_openai_completions",
        "http://test/v1/completions",
        False,
    ),
    (
        "chat",
        "async_request_openai_chat_completions",
        "http://test/v1/chat/completions",
        True,
    ),
    (
        "audio",
        "async_request_openai_audio",
        "http://test/v1/audio/transcriptions",
        True,
    ),
]


def _run_legacy(
    monkeypatch, func_name, api_url, endpoint_id, chunks, n_tokens, clock=None
):
    module = _load_legacy()
    monkeypatch.setattr(module, "aiohttp", _FakeAiohttp(chunks))
    if clock is not None:
        monkeypatch.setattr(module, "time", _FakeTime(clock))
    request_func = getattr(module, func_name)
    return asyncio.run(request_func(_make_input(api_url, n_tokens, endpoint_id)))


@pytest.mark.parametrize(
    "endpoint_id,func_name,api_url,chat",
    LEGACY_ENDPOINTS,
    ids=[e[0] for e in LEGACY_ENDPOINTS],
)
def test_legacy_decode_span_identity_is_exact(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_id: str,
    func_name: str,
    api_url: str,
    chat: bool,
) -> None:
    """benchmarks/backend_request_func.py must honour the same identity."""
    tick = 1.0
    n_tokens = 5
    chunks = _build_stream(n_tokens, chat=chat)
    output = _run_legacy(
        monkeypatch,
        func_name,
        api_url,
        endpoint_id,
        chunks,
        n_tokens,
        clock=_ScriptedClock(tick=tick),
    )

    assert output.success, output.error
    assert len(output.itl) == n_tokens - 1

    residual = (output.latency - output.ttft) - sum(output.itl)
    assert residual == pytest.approx(0.0, abs=tick / 1000), (
        f"legacy {endpoint_id}: (latency - ttft) - sum(itl) = {residual!r}"
    )
    assert output.latency == pytest.approx(n_tokens * tick, abs=tick / 1000)


@pytest.mark.parametrize(
    "endpoint_id,func_name,api_url,chat",
    LEGACY_ENDPOINTS,
    ids=[e[0] for e in LEGACY_ENDPOINTS],
)
def test_legacy_usage_only_stream_is_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_id: str,
    func_name: str,
    api_url: str,
    chat: bool,
) -> None:
    """A usage-only stream must fail rather than report a zero-duration success."""
    chunks = [(0.0, _usage_chunk(0)), (0.0, b"data: [DONE]\n\n")]
    output = _run_legacy(monkeypatch, func_name, api_url, endpoint_id, chunks, 0)

    assert not output.success
    assert output.itl == []


@pytest.mark.parametrize(
    "endpoint_id,func_name,api_url,chat",
    LEGACY_ENDPOINTS,
    ids=[e[0] for e in LEGACY_ENDPOINTS],
)
def test_legacy_error_event_stream_is_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_id: str,
    func_name: str,
    api_url: str,
    chat: bool,
) -> None:
    """The standalone script must fail an error-terminated stream too."""
    n_tokens = 2
    chunks = [(0.0, _token_chunk(i, chat=chat)) for i in range(n_tokens)]
    chunks.append((0.0, _error_chunk()))
    chunks.append((0.0, b"data: [DONE]\n\n"))

    output = _run_legacy(monkeypatch, func_name, api_url, endpoint_id, chunks, n_tokens)

    assert not output.success
    assert _STREAM_ERROR_MESSAGE in output.error


def _run_chat(
    monkeypatch: pytest.MonkeyPatch,
    client: str,
    chunks: list[tuple[float, bytes]],
    n_tokens: int,
    *,
    clock: _ScriptedClock | None = None,
    expect_success: bool = True,
):
    if client == "packaged":
        if clock is not None:
            monkeypatch.setattr(request_func_module, "time", _FakeTime(clock))
        return _run(
            async_request_openai_chat_completions,
            "http://test/v1/chat/completions",
            "chat",
            chunks,
            n_tokens,
            expect_success=expect_success,
        )
    elif client == "legacy":
        output = _run_legacy(
            monkeypatch,
            "async_request_openai_chat_completions",
            "http://test/v1/chat/completions",
            "chat",
            chunks,
            n_tokens,
            clock=clock,
        )
        if expect_success:
            assert output.success, output.error
        return output
    raise ValueError(f"Unknown client: {client}")


@pytest.mark.parametrize("client", ["packaged", "legacy"])
def test_chat_role_chunk_is_not_streamed_output(
    monkeypatch: pytest.MonkeyPatch, client: str
) -> None:
    """Opening role chunk is not a streamed output: TTFT is measured to tok0."""
    tick = 1.0
    clock = _ScriptedClock(tick=tick)
    n_tokens = 5
    chunks = [
        (0.0, _role_chunk()),
        *[(0.0, _token_chunk(i, chat=True)) for i in range(n_tokens)],
        (0.0, _usage_chunk(n_tokens)),
        (0.0, b"data: [DONE]\n\n"),
    ]
    output = _run_chat(monkeypatch, client, chunks, n_tokens, clock=clock)

    assert output.success, output.error
    assert len(output.itl) == n_tokens - 1
    assert output.output_tokens == n_tokens

    # Clock read 0 is start_time (1000.0).
    # Clock read 1 is role chunk (1001.0); skipped because delta has no content.
    # Clock read 2 is tok0 chunk (1002.0); sets TTFT = 1002.0 - 1000.0 = 2 * tick.
    expected_ttft = 2.0 * tick
    assert output.ttft == pytest.approx(expected_ttft, abs=tick / 1000), (
        f"{client}: TTFT {output.ttft} should be measured to the first content chunk "
        f"({expected_ttft}), not the opening role chunk ({1.0 * tick})"
    )

    residual = (output.latency - output.ttft) - sum(output.itl)
    assert residual == pytest.approx(0.0, abs=tick / 1000), (
        f"{client}: (latency - ttft) - sum(itl) = {residual!r}"
    )


@pytest.mark.parametrize("client", ["packaged", "legacy"])
def test_chat_midstream_content_free_chunk_adds_no_interval(
    monkeypatch: pytest.MonkeyPatch, client: str
) -> None:
    """Mid-stream content-free chunk adds no ITL and does not advance timestamp."""
    tick = 1.0
    clock = _ScriptedClock(tick=tick)
    n_tokens = 3
    chunks = [
        (0.0, _role_chunk()),
        (0.0, _token_chunk(0, chat=True)),
        (0.0, _token_chunk(1, chat=True)),
        (0.0, _empty_chunk()),
        (0.0, _token_chunk(2, chat=True)),
        (0.0, _usage_chunk(n_tokens)),
        (0.0, b"data: [DONE]\n\n"),
    ]
    output = _run_chat(monkeypatch, client, chunks, n_tokens, clock=clock)

    assert output.success, output.error
    assert len(output.itl) == n_tokens - 1
    # tok0 to tok1 is 1 tick. empty_chunk is at tick 4 but does not advance
    # most_recent_timestamp (remains tick 3 from tok1). tok2 is at tick 5, so
    # interval is 5 - 3 = 2 ticks.
    assert output.itl == pytest.approx([1.0 * tick, 2.0 * tick], abs=tick / 1000), (
        f"{client}: empty chunk should not add interval or advance "
        f"most_recent_timestamp: {output.itl}"
    )

    residual = (output.latency - output.ttft) - sum(output.itl)
    assert residual == pytest.approx(0.0, abs=tick / 1000), (
        f"{client}: (latency - ttft) - sum(itl) = {residual!r}"
    )


@pytest.mark.parametrize("client", ["packaged", "legacy"])
def test_chat_tokenless_stream_is_rejected(
    monkeypatch: pytest.MonkeyPatch, client: str
) -> None:
    """A stream with no streamed output is rejected (#54708)."""
    chunks = [
        (0.0, _role_chunk()),
        (0.0, _empty_chunk()),
        (0.0, _usage_chunk(0)),
        (0.0, b"data: [DONE]\n\n"),
    ]
    output = _run_chat(monkeypatch, client, chunks, 0, expect_success=False)

    assert not output.success, f"{client}: tokenless stream should have failed"
    assert output.itl == []
    assert "TTFT" in output.error


@pytest.mark.parametrize("client", ["packaged", "legacy"])
def test_chat_empty_string_token_is_counted(
    monkeypatch: pytest.MonkeyPatch, client: str
) -> None:
    """A token that renders as an empty string is counted as streamed output."""
    tick = 1.0
    clock = _ScriptedClock(tick=tick)
    n_tokens = 3

    def _chunk(content: str) -> bytes:
        choice = {"index": 0, "delta": {"content": content}}
        return _sse(
            {"id": "cmpl-test", "object": "chat.completion.chunk", "choices": [choice]}
        )

    chunks = [
        (0.0, _role_chunk()),
        (0.0, _chunk("")),
        (0.0, _chunk("a")),
        (0.0, _chunk("b")),
        (0.0, _usage_chunk(n_tokens)),
        (0.0, b"data: [DONE]\n\n"),
    ]
    output = _run_chat(monkeypatch, client, chunks, n_tokens, clock=clock)

    assert output.success, output.error
    assert len(output.itl) == 2
    assert output.output_tokens == n_tokens

    # Clock read 0 is start_time (1000.0).
    # Clock read 1 is role chunk (1001.0); skipped because delta carries role.
    # Clock read 2 is empty token chunk (1002.0); sets TTFT = 2 * tick.
    expected_ttft = 2.0 * tick
    assert output.ttft == pytest.approx(expected_ttft, abs=tick / 1000), (
        f"{client}: TTFT {output.ttft} should be measured to the empty token chunk "
        f"({expected_ttft}), not the next chunk ({3.0 * tick})"
    )

    assert output.itl == pytest.approx([1.0 * tick, 1.0 * tick], abs=tick / 1000)

    residual = (output.latency - output.ttft) - sum(output.itl)
    assert residual == pytest.approx(0.0, abs=tick / 1000), (
        f"{client}: (latency - ttft) - sum(itl) = {residual!r}"
    )


def _reasoning_chunk(field: str, text: str) -> bytes:
    choice = {"index": 0, "delta": {field: text}}
    return _sse(
        {"id": "cmpl-test", "object": "chat.completion.chunk", "choices": [choice]}
    )


@pytest.mark.parametrize("client", ["packaged", "legacy"])
@pytest.mark.parametrize("reasoning_field", ["reasoning", "reasoning_content"])
def test_chat_reasoning_chunk_is_streamed_output(
    monkeypatch: pytest.MonkeyPatch, client: str, reasoning_field: str
) -> None:
    """Reasoning deltas count toward TTFT under either field name.

    vLLM streams `reasoning`; SGLang streams `reasoning_content` and omits
    `content` from reasoning deltas.
    """
    tick = 1.0
    clock = _ScriptedClock(tick=tick)
    n_tokens = 4

    chunks = [
        (0.0, _role_chunk()),
        (0.0, _reasoning_chunk(reasoning_field, "think")),
        (0.0, _reasoning_chunk(reasoning_field, "ing")),
        (0.0, _token_chunk(0, chat=True)),
        (0.0, _token_chunk(1, chat=True)),
        (0.0, _usage_chunk(n_tokens)),
        (0.0, b"data: [DONE]\n\n"),
    ]
    output = _run_chat(monkeypatch, client, chunks, n_tokens, clock=clock)

    assert output.success, output.error
    assert len(output.itl) == n_tokens - 1

    # Clock read 0 is start_time (1000.0).
    # Clock read 1 is role chunk (1001.0); skipped because delta carries role.
    # Clock read 2 is the first reasoning chunk (1002.0); sets TTFT = 2 * tick.
    expected_ttft = 2.0 * tick
    assert output.ttft == pytest.approx(expected_ttft, abs=tick / 1000), (
        f"{client}/{reasoning_field}: TTFT {output.ttft} should be measured to the "
        f"first reasoning chunk ({expected_ttft}), not the first content chunk "
        f"({4.0 * tick})"
    )

    residual = (output.latency - output.ttft) - sum(output.itl)
    assert residual == pytest.approx(0.0, abs=tick / 1000), (
        f"{client}/{reasoning_field}: (latency - ttft) - sum(itl) = {residual!r}"
    )


@pytest.mark.parametrize("client", ["packaged", "legacy"])
@pytest.mark.parametrize("reasoning_field", ["reasoning", "reasoning_content"])
def test_chat_reasoning_only_stream_succeeds(
    monkeypatch: pytest.MonkeyPatch, client: str, reasoning_field: str
) -> None:
    """A request that stops while still reasoning, e.g. at max_tokens, succeeds."""
    n_tokens = 2
    chunks = [
        (0.0, _role_chunk()),
        (0.0, _reasoning_chunk(reasoning_field, "think")),
        (0.0, _reasoning_chunk(reasoning_field, "ing")),
        (0.0, _usage_chunk(n_tokens)),
        (0.0, b"data: [DONE]\n\n"),
    ]
    output = _run_chat(monkeypatch, client, chunks, n_tokens)

    assert output.success, f"{client}/{reasoning_field}: {output.error}"
    assert len(output.itl) == n_tokens - 1
