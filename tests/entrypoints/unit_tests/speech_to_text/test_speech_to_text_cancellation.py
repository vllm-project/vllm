# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.entrypoints.speech_to_text.transcription.protocol import (
    TranscriptionResponse,
    TranscriptionResponseStreamChoice,
    TranscriptionStreamResponse,
)
from vllm.model_executor.models.interfaces import StreamingTranscriptionPostProcessor
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams


async def _never_finishes():
    await asyncio.Event().wait()
    yield


async def _records_start_then_never_finishes(started_request_ids, request_id):
    started_request_ids.append(request_id)
    await asyncio.Event().wait()
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("engine_inputs", "expected_request_ids"),
    [
        ([{"prompt": "chunk"}], ["transcribe-outer-request"]),
        (
            [{"prompt": "chunk-0"}, {"prompt": "chunk-1"}],
            ["transcribe-outer-request-0", "transcribe-outer-request-1"],
        ),
    ],
)
async def test_non_streaming_cancel_aborts_engine_requests(
    engine_inputs, expected_request_ids, monkeypatch
):
    engine_client = SimpleNamespace(
        errored=False,
        check_admission=Mock(),
        generate=Mock(side_effect=lambda *_args, **_kwargs: _never_finishes()),
        abort=AsyncMock(),
        is_tracing_enabled=AsyncMock(return_value=False),
    )

    server = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    server.engine_client = engine_client
    server.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    server.models = SimpleNamespace(model_name=lambda: "audio")
    server.model_config = SimpleNamespace(max_model_len=1024)
    server.model_cls = SimpleNamespace(
        no_space_languages=set(), supports_temperature_fallback=False
    )
    server.default_sampling_params = {}
    server.asr_config = SimpleNamespace(max_audio_clip_s=30)
    monkeypatch.setattr(server, "_check_model", AsyncMock(return_value=None))
    monkeypatch.setattr(server, "_maybe_get_adapters", Mock(return_value=None))
    monkeypatch.setattr(
        server,
        "_preprocess_speech_to_text",
        AsyncMock(
            return_value=(
                engine_inputs,
                40.0,
                [30.0 * i for i in range(len(engine_inputs))],
            )
        ),
    )
    monkeypatch.setattr(server, "_log_inputs", Mock())

    request = SimpleNamespace(
        model="audio",
        response_format="json",
        stream=False,
        use_beam_search=False,
        max_completion_tokens=None,
        language="en",
        prompt="",
        priority=0,
        to_sampling_params=Mock(return_value=object()),
    )
    raw_request = SimpleNamespace(
        headers={"X-Request-Id": "outer-request"},
        state=SimpleNamespace(),
    )

    task = asyncio.create_task(
        server._create_speech_to_text(
            audio_data=b"audio",
            request=request,
            raw_request=raw_request,
            response_class=TranscriptionResponse,
            stream_generator_method=Mock(),
        )
    )
    await asyncio.sleep(0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    generated_request_ids = [
        call.args[2] for call in engine_client.generate.call_args_list
    ]
    assert generated_request_ids == expected_request_ids
    engine_client.abort.assert_awaited_once_with(expected_request_ids)


@pytest.mark.asyncio
async def test_non_streaming_cancel_advances_all_chunk_generators(monkeypatch):
    started_request_ids: list[str] = []
    engine_client = SimpleNamespace(
        errored=False,
        check_admission=Mock(),
        generate=Mock(
            side_effect=lambda *_args, **_kwargs: _records_start_then_never_finishes(
                started_request_ids, _args[2]
            )
        ),
        abort=AsyncMock(),
        is_tracing_enabled=AsyncMock(return_value=False),
    )

    engine_inputs = [
        {"prompt": "chunk-0"},
        {"prompt": "chunk-1"},
        {"prompt": "chunk-2"},
    ]
    server = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    server.engine_client = engine_client
    server.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    server.models = SimpleNamespace(model_name=lambda: "audio")
    server.model_config = SimpleNamespace(max_model_len=1024)
    server.model_cls = SimpleNamespace(
        no_space_languages=set(), supports_temperature_fallback=False
    )
    server.default_sampling_params = {}
    server.asr_config = SimpleNamespace(max_audio_clip_s=30)
    monkeypatch.setattr(server, "_check_model", AsyncMock(return_value=None))
    monkeypatch.setattr(server, "_maybe_get_adapters", Mock(return_value=None))
    monkeypatch.setattr(
        server,
        "_preprocess_speech_to_text",
        AsyncMock(return_value=(engine_inputs, 90.0, [0.0, 29.5, 29.5 + 29.7])),
    )
    monkeypatch.setattr(server, "_log_inputs", Mock())

    request = SimpleNamespace(
        model="audio",
        response_format="json",
        stream=False,
        use_beam_search=False,
        max_completion_tokens=None,
        language="en",
        prompt="",
        priority=0,
        to_sampling_params=Mock(return_value=object()),
    )
    raw_request = SimpleNamespace(
        headers={"X-Request-Id": "outer-request"},
        state=SimpleNamespace(),
    )

    task = asyncio.create_task(
        server._create_speech_to_text(
            audio_data=b"audio",
            request=request,
            raw_request=raw_request,
            response_class=TranscriptionResponse,
            stream_generator_method=Mock(),
        )
    )
    await asyncio.sleep(0.01)

    expected_request_ids = [
        "transcribe-outer-request-0",
        "transcribe-outer-request-1",
        "transcribe-outer-request-2",
    ]
    assert set(started_request_ids) == set(expected_request_ids)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_language_detection_cancel_aborts_engine_request():
    engine_client = SimpleNamespace(
        generate=Mock(return_value=_never_finishes()),
        abort=AsyncMock(),
    )

    server = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    server.engine_client = engine_client
    server.asr_config = SimpleNamespace()
    server.tokenizer = Mock()
    server.model_cls = SimpleNamespace(
        get_language_detection_prompt=Mock(return_value={"prompt": "detect"}),
        get_language_token_ids=Mock(return_value=[1]),
        parse_language_detection_output=Mock(),
    )

    request_id = "transcribe-outer-request-lang_detect"
    task = asyncio.create_task(server._detect_language(Mock(), request_id))
    await asyncio.sleep(0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    sampling_params = engine_client.generate.call_args.args[1]
    assert sampling_params.watermarking is False
    engine_client.abort.assert_awaited_once_with(request_id)


@pytest.mark.asyncio
async def test_language_detection_preserves_data_parallel_rank():
    engine_client = SimpleNamespace(
        generate=Mock(return_value=_never_finishes()), abort=AsyncMock()
    )
    server = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    server.engine_client = engine_client
    server.asr_config = SimpleNamespace()
    server.tokenizer = Mock()
    server.model_cls = SimpleNamespace(
        get_language_detection_prompt=Mock(return_value={"prompt": "detect"}),
        get_language_token_ids=Mock(return_value=[1]),
    )

    task = asyncio.create_task(
        server._detect_language(Mock(), "lang_detect", data_parallel_rank=3)
    )
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert engine_client.generate.call_args.kwargs["data_parallel_rank"] == 3


@pytest.mark.asyncio
async def test_temperature_fallback_preserves_data_parallel_rank(monkeypatch):
    engine_client = SimpleNamespace(
        errored=False,
        check_admission=Mock(),
        generate=Mock(side_effect=lambda *_args, **_kwargs: _never_finishes()),
        abort=AsyncMock(),
        is_tracing_enabled=AsyncMock(return_value=False),
    )

    server = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    server.engine_client = engine_client
    server.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    server.models = SimpleNamespace(model_name=lambda: "audio")
    server.model_config = SimpleNamespace(
        max_model_len=1024, get_vocab_size=Mock(return_value=51866)
    )
    server.model_cls = SimpleNamespace(
        no_space_languages=set(), supports_temperature_fallback=True
    )
    server.default_sampling_params = {}
    server.asr_config = SimpleNamespace(max_audio_clip_s=30)
    monkeypatch.setattr(server, "_check_model", AsyncMock(return_value=None))
    monkeypatch.setattr(server, "_maybe_get_adapters", Mock(return_value=None))
    monkeypatch.setattr(
        server,
        "_preprocess_speech_to_text",
        AsyncMock(return_value=([{"prompt": "chunk"}], 10.0, [0.0])),
    )
    monkeypatch.setattr(server, "_log_inputs", Mock())

    request = SimpleNamespace(
        model="audio",
        response_format="json",
        stream=False,
        use_beam_search=False,
        max_completion_tokens=None,
        language="en",
        prompt="",
        priority=0,
        to_sampling_params=Mock(return_value=SamplingParams(temperature=0.0)),
    )
    raw_request = SimpleNamespace(
        headers={"X-Request-Id": "outer-request", "X-data-parallel-rank": "2"},
        state=SimpleNamespace(),
    )

    task = asyncio.create_task(
        server._create_speech_to_text(
            audio_data=b"audio",
            request=request,
            raw_request=raw_request,
            response_class=TranscriptionResponse,
            stream_generator_method=Mock(),
        )
    )
    await asyncio.sleep(0.01)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The greedy request went through the temperature fallback path.
    engine_client.generate.assert_called_once()
    assert engine_client.generate.call_args.args[2] == "transcribe-outer-request"
    assert engine_client.generate.call_args.kwargs["data_parallel_rank"] == 2


@pytest.mark.asyncio
async def test_streaming_starts_all_chunks_concurrently_and_closes_on_disconnect():
    chunk1_started = asyncio.Event()
    closed_chunks: list[int] = []

    def _make_output(text: str, finish_reason: str | None = None) -> RequestOutput:
        return RequestOutput(
            request_id="req",
            prompt=None,
            prompt_token_ids=[1],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=text,
                    token_ids=[1],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=finish_reason,
                )
            ],
            finished=finish_reason is not None,
        )

    async def chunk0():
        try:
            # Fails if chunks are iterated sequentially instead of concurrently.
            await asyncio.wait_for(chunk1_started.wait(), timeout=0.5)
            yield _make_output("first")
            await asyncio.Event().wait()
        finally:
            closed_chunks.append(0)

    async def chunk1():
        chunk1_started.set()
        try:
            yield _make_output("second", finish_reason="stop")
            await asyncio.Event().wait()
        finally:
            closed_chunks.append(1)

    server = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    server.task_type = "transcribe"  # type: ignore[misc]
    server.enable_force_include_usage = False
    server.streaming_post_processor_cls = StreamingTranscriptionPostProcessor
    server.asr_config = SimpleNamespace()
    server.model_config = SimpleNamespace()
    server.model_cls = SimpleNamespace(get_num_audio_tokens=lambda *_args: 0)

    request = SimpleNamespace(
        model="audio",
        stream_include_usage=False,
        stream_continuous_usage_stats=False,
    )
    stream = server._speech_to_text_stream_generator(
        request=request,
        list_result_generator=[chunk0(), chunk1()],
        request_id="transcribe-req",
        request_metadata=RequestResponseMetadata(request_id="transcribe-req"),
        audio_duration_s=60.0,
        chunk_object_type="transcription.chunk",
        response_stream_choice_class=TranscriptionResponseStreamChoice,
        stream_response_class=TranscriptionStreamResponse,
        separator=" ",
    )

    first_sse = await anext(stream)
    assert '"content":"first"' in first_sse
    # Simulate client disconnect while suspended at `yield`.
    await stream.aclose()
    assert set(closed_chunks) == {0, 1}
