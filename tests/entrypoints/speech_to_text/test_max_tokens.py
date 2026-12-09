# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionResponse

SERVER_CAP = 16


async def _no_outputs():
    return
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize("max_audio_clip_s", [30, None], ids=["chunked", "unchunked"])
@pytest.mark.parametrize("max_completion_tokens", [None, 50])
async def test_server_max_new_tokens_caps_request(
    max_audio_clip_s, max_completion_tokens, monkeypatch
):
    """`--override-generation-config '{"max_new_tokens": N}'` is a server-wide
    ceiling for speech-to-text, as it is for chat and completions."""
    server = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    server.engine_client = SimpleNamespace(
        errored=False,
        check_admission=Mock(),
        generate=Mock(side_effect=lambda *_args, **_kwargs: _no_outputs()),
        abort=AsyncMock(),
        is_tracing_enabled=AsyncMock(return_value=False),
    )
    server.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    server.models = SimpleNamespace(model_name=lambda: "audio")
    server.model_config = SimpleNamespace(max_model_len=1024)
    server.model_cls = SimpleNamespace(
        no_space_languages=set(), supports_temperature_fallback=False
    )
    server.default_sampling_params = {"max_tokens": SERVER_CAP}
    server.override_max_tokens = SERVER_CAP
    server.asr_config = SimpleNamespace(max_audio_clip_s=max_audio_clip_s)
    monkeypatch.setattr(server, "_check_model", AsyncMock(return_value=None))
    monkeypatch.setattr(server, "_maybe_get_adapters", Mock(return_value=None))
    monkeypatch.setattr(
        server,
        "_preprocess_speech_to_text",
        AsyncMock(return_value=([{"prompt": "chunk"}], 5.0, [0.0])),
    )
    monkeypatch.setattr(server, "_log_inputs", Mock())

    to_sampling_params = Mock(return_value=SimpleNamespace())
    request = SimpleNamespace(
        model="audio",
        response_format="json",
        stream=False,
        use_beam_search=False,
        max_completion_tokens=max_completion_tokens,
        language="en",
        prompt="",
        to_sampling_params=to_sampling_params,
    )
    raw_request = SimpleNamespace(headers={}, state=SimpleNamespace())

    await server._create_speech_to_text(
        audio_data=b"audio",
        request=request,
        raw_request=raw_request,
        response_class=TranscriptionResponse,
        stream_generator_method=Mock(),
    )

    assert to_sampling_params.call_args.args[0] == SERVER_CAP
