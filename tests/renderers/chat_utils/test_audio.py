# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.config import ModelConfig
from vllm.utils.serial_utils import tensor2base64

from .utils import media_part

QWEN2AUDIO_MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"


@pytest.fixture(scope="function")
def qwen2_audio_model_config():
    return ModelConfig(
        QWEN2AUDIO_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={
            "audio": 1,
        },
    )


@pytest.fixture(scope="function")
def audio_embeds_model_config():
    return ModelConfig(
        QWEN2AUDIO_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={
            "audio": 2,
        },
        enable_mm_embeds=True,
    )


@pytest.mark.parametrize("input_audio", [None, {}, {"data": "", "format": "wav"}])
def test_parse_chat_messages_single_empty_audio_with_uuid(
    qwen2_audio_model_config, parse_messages, input_audio
):
    content = [
        media_part("input_audio", input_audio, "audio_123"),
        {"type": "text", "text": "What does the audio say?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], qwen2_audio_model_config
    )

    assert conversation == [
        {
            "role": "user",
            "content": "Audio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\nWhat does the "
            "audio say?",
        }
    ]
    assert mm_data == {"audio": [None]}
    assert mm_uuids == {"audio": ["audio_123"]}


def test_parse_chat_messages_empty_audio_embeds_with_uuid(
    audio_embeds_model_config, parse_messages
):
    """Test audio_embeds with UUID (no actual embeds data)."""
    content = [
        {"type": "text", "text": "Describe this audio"},
        media_part("audio_embeds", None, "audio_123"),
    ]

    _, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], audio_embeds_model_config
    )

    assert mm_data == {"audio": [None]}
    assert mm_uuids == {"audio": ["audio_123"]}


def test_parse_chat_messages_audio_embeds_with_string(
    audio_embeds_model_config, parse_messages
):
    """Test audio_embeds with base64 string embedding data."""
    hidden_size = audio_embeds_model_config.get_inputs_embeds_size()
    audio_embeds = torch.randn(1, 128, hidden_size)
    content = [
        {"type": "text", "text": "Describe this audio"},
        media_part("audio_embeds", tensor2base64(audio_embeds)),
    ]

    _, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], audio_embeds_model_config
    )

    assert torch.equal(mm_data["audio"], audio_embeds)
    assert mm_uuids == {"audio": [None]}
