# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from io import BytesIO

import numpy as np
import pytest
from fastapi import UploadFile
from tokenizers import Tokenizer, models
from transformers import TokenizersBackend, WhisperConfig

from vllm.config import ModelConfig, SpeechToTextConfig
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.entrypoints.speech_to_text.transcription.protocol import (
    TranscriptionRequest,
    TranscriptionSegment,
)
from vllm.logprobs import Logprob, create_sample_logprobs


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


@pytest.mark.parametrize("flat", [False, True])
def test_verbose_segment_avg_logprob(flat):
    """Only text and the closing timestamp contribute to each segment's mean."""
    vocab = {"a": 0, "b": 1, "<|0.00|>": 2, "<|0.02|>": 3, "<|0.04|>": 4}
    tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(models.WordLevel(vocab)))

    # Three adjacent timestamps leave an empty segment between "a" and "b b".
    tokens = (0, 3, 3, 3, 1, 1, 4)
    log_probs = create_sample_logprobs(flat)
    for i, token in enumerate(tokens, 1):
        log_probs.append({token: Logprob(-float(i))})

    request = TranscriptionRequest(
        file=UploadFile(BytesIO()), response_format="verbose_json"
    )
    segments = SpeechToTextBaseServing._get_verbose_segments(
        tokenizer, tokens, log_probs, request, TranscriptionSegment
    )
    assert [seg.avg_logprob for seg in segments] == [-1.5, 0.0, -6.0]
