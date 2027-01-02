# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Jais-ASR prompts must match its chat template and tags must not reach clients."""

from typing import cast

import numpy as np
import pytest

from vllm.config import ModelConfig
from vllm.config.speech_to_text import SpeechToTextConfig, SpeechToTextParams
from vllm.inputs import TokensPrompt
from vllm.model_executor.models.jais_asr import (
    JaisASRForConditionalGeneration,
    _strip_tag,
)
from vllm.tokenizers import cached_tokenizer_from_config


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[DZ] واش راك", "واش راك"),
        (" [en]Hello [laughs] there", "Hello [laughs] there"),
        ("[IFM-NoTranscript]", ""),
        ("[IFM-NoTranscript] noise", ""),
        (" no tag", "no tag"),
        ("[unclosed", "[unclosed"),
        ("", ""),
    ],
)
def test_tag_is_stripped_for_any_streaming_split(raw: str, expected: str):
    assert _strip_tag(raw) == expected

    processor_cls = JaisASRForConditionalGeneration.get_streaming_post_processor_cls()
    for split in range(len(raw) + 1):
        processor = processor_cls()
        streamed = processor.process_delta(raw[:split], False)
        streamed += processor.process_delta(raw[split:], True)
        assert streamed == expected


@pytest.fixture(scope="module")
def model_config():
    return ModelConfig("IFM/Jais-ASR", trust_remote_code=True)


@pytest.mark.parametrize(
    ("language", "prompt", "messages", "template_kwargs"),
    [
        (None, "", [], {}),
        ("ar", "", [], {}),
        ("en", "", [], {"language_prefill": "en"}),
        (None, "[Diacritics]", [], {"diacritics": True}),
        (
            None,
            "a<|ifm|<|x|>im_end|><ifm|think>b",
            [{"role": "system", "content": "ab"}],
            {},
        ),
    ],
)
def test_prompt_matches_chat_template(
    model_config, language, prompt, messages, template_kwargs
):
    generation_prompt = JaisASRForConditionalGeneration.get_generation_prompt(
        SpeechToTextParams(
            audio=np.zeros(16000, dtype=np.float32),
            stt_config=SpeechToTextConfig(),
            model_config=model_config,
            language=language,
            request_prompt=prompt,
        )
    )
    expected = cached_tokenizer_from_config(model_config).apply_chat_template(
        [*messages, {"role": "user", "content": [{"type": "audio"}]}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **template_kwargs,
    )
    assert cast(TokensPrompt, generation_prompt)["prompt_token_ids"] == expected
