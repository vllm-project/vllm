# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from io import BytesIO

import numpy as np
import pytest
from fastapi import UploadFile
from transformers import WhisperConfig

from vllm.config import ModelConfig, SpeechToTextConfig
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionRequest
from vllm.entrypoints.speech_to_text.translation.protocol import TranslationRequest


@pytest.mark.parametrize("encoding", ["absent", "dict", "json"])
def test_request_extensions_reach_prompt_and_sampling_params(tmp_path, encoding):
    """Both request consumers must receive extensions, including form JSON."""
    WhisperConfig().save_pretrained(tmp_path)
    config = ModelConfig(model=str(tmp_path))
    extensions = {"frontend_window": 128, "custom_tags": ["speech", 1]}
    options = {}
    if encoding != "absent":
        options["vllm_xargs"] = (
            json.dumps(extensions) if encoding == "json" else extensions
        )
    request = TranscriptionRequest(file=UploadFile(BytesIO()), **options)
    params = request.build_stt_params(
        audio=np.zeros(160, dtype=np.float32),
        stt_config=SpeechToTextConfig(),
        model_config=config,
        task_type="transcribe",
    )

    expected = None if encoding == "absent" else extensions
    assert params.extra_args == expected
    assert (request.to_sampling_params(16).extra_args or {}) == (expected or {})


@pytest.mark.parametrize(
    ("request_cls", "task_type"),
    [(TranscriptionRequest, "transcribe"), (TranslationRequest, "translate")],
)
@pytest.mark.parametrize(
    "options",
    [{}, {"use_beam_search": True, "max_completion_tokens": 7}],
)
def test_decoding_options_reach_prompt_params(
    tmp_path, request_cls, task_type, options
):
    """Models see the decoding options so they can reject unsupported ones."""
    WhisperConfig().save_pretrained(tmp_path)
    request = request_cls(file=UploadFile(BytesIO()), **options)
    params = request.build_stt_params(
        audio=np.zeros(160, dtype=np.float32),
        stt_config=SpeechToTextConfig(),
        model_config=ModelConfig(model=str(tmp_path)),
        task_type=task_type,
    )

    assert params.use_beam_search is options.get("use_beam_search", False)
    assert params.max_completion_tokens == options.get("max_completion_tokens")
