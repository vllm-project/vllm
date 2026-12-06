# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A request without `language` uses the model's default language, if any,
instead of running language detection (see #72142)."""

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from vllm.config.speech_to_text import SpeechToTextConfig
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_language", "expected_language", "detects"),
    [("en", "en", False), (None, "de", True)],
)
async def test_missing_language_uses_default_language(
    default_language, expected_language, detects, monkeypatch
):
    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving._decode_and_chunk_speech_async = AsyncMock(
        return_value=([np.zeros(16_000, dtype=np.float32)], 1.0)
    )
    detect_language = AsyncMock(return_value="de")
    monkeypatch.setattr(serving, "_detect_language", detect_language)
    serving.asr_config = SpeechToTextConfig(default_language=default_language)
    model_cls = MagicMock()
    model_cls.validate_language.side_effect = lambda lang: lang
    model_cls.supports_explicit_language_detection = True
    serving.model_cls = model_cls
    serving.model_config = MagicMock()
    serving.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    serving.renderer = MagicMock()
    serving.renderer.render_cmpl_async = AsyncMock(return_value=[MagicMock()])

    request = MagicMock()
    request.language = None
    request.to_language = None
    request.response_format = "json"

    with patch(
        "vllm.entrypoints.speech_to_text.base.serving.parse_model_prompt",
        return_value=MagicMock(),
    ):
        await serving._preprocess_speech_to_text(
            request=request, audio_data=b"\x00", request_id="test"
        )

    assert request.language == expected_language
    assert detect_language.await_count == int(detects)
