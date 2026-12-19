# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import io
import time
from dataclasses import dataclass
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from PIL import Image

from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.entrypoints.generate.base.protocol import (
    JsonSchemaResponseFormat as OpenAIJsonSchemaResponseFormat,
)
from vllm.entrypoints.generate.base.protocol import (
    ResponseFormat as OpenAIResponseFormat,
)
from vllm.multimodal.image import normalize_image
from vllm.multimodal.utils import encode_audio_url, encode_image_url
from vllm.renderers import ChatParams, TokenizeParams
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.renderers.mistral import MistralRenderer, safe_apply_chat_template
from vllm.tokenizers.mistral import MistralTokenizer

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "any"


@dataclass(slots=True)
class MockModelConfig:
    runner_type = "generate"
    model: str = MODEL_NAME
    tokenizer: str = MODEL_NAME
    trust_remote_code: bool = False
    max_model_len: int = 100
    tokenizer_revision = None
    tokenizer_mode = "mistral"
    hf_config = MockHFConfig()
    encoder_config: dict[str, Any] | None = None
    enable_prompt_embeds: bool = True
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 1


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


@pytest.mark.asyncio
async def test_async_mistral_tokenizer_does_not_block_event_loop():
    expected_tokens = [1, 2, 3]

    # Mock the blocking version to sleep
    def mocked_apply_chat_template(*_args, **_kwargs):
        time.sleep(2)
        return expected_tokens

    mock_model_config = MockModelConfig(skip_tokenizer_init=True)
    mock_tokenizer = Mock(spec=MistralTokenizer)
    mock_tokenizer.apply_chat_template = mocked_apply_chat_template
    mock_renderer = MistralRenderer(
        MockVllmConfig(mock_model_config, parallel_config=MockParallelConfig()),
        tokenizer=mock_tokenizer,
    )

    task = mock_renderer.render_messages_async([], ChatParams())

    # Ensure the event loop is not blocked
    blocked_count = 0
    for _i in range(20):  # Check over ~2 seconds
        start = time.perf_counter()
        await asyncio.sleep(0)
        elapsed = time.perf_counter() - start

        # an overly generous elapsed time for slow machines
        if elapsed >= 0.5:
            blocked_count += 1

        await asyncio.sleep(0.1)

    # Ensure task completes
    _, prompt = await task
    # ``.get`` because ``prompt`` is typed as any ``DictPrompt``, and only the
    # token-prompt members of that union declare ``prompt_token_ids``.
    assert prompt.get("prompt_token_ids") == expected_tokens, (
        "Mocked blocking tokenizer was not called"
    )
    assert blocked_count == 0, "Event loop blocked during tokenization"


@pytest.mark.parametrize(
    ("response_format", "expected"),
    [
        (
            OpenAIResponseFormat(
                type="json_schema",
                json_schema=OpenAIJsonSchemaResponseFormat(
                    name="answer", schema={"type": "object"}, strict=True
                ),
            ),
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"},
                    "strict": True,
                },
            },
        ),
        (OpenAIResponseFormat(type="text"), None),
    ],
    ids=["json_schema", "text"],
)
def test_renderer_passes_response_format_to_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
    response_format: OpenAIResponseFormat,
    expected: dict[str, Any] | None,
) -> None:
    mock_tokenizer = Mock(spec=MistralTokenizer)
    mock_tokenizer.apply_chat_template = Mock(return_value=[1])
    renderer = MistralRenderer(
        MockVllmConfig(
            MockModelConfig(skip_tokenizer_init=True),
            parallel_config=MockParallelConfig(),
        ),
        tokenizer=mock_tokenizer,
    )
    monkeypatch.setattr(
        "vllm.renderers.mistral.parse_chat_messages",
        lambda *_args, **_kwargs: ([], None, None),
    )

    renderer.render_messages([], ChatParams(response_format=response_format))

    kwargs = mock_tokenizer.apply_chat_template.call_args.kwargs
    assert kwargs.get("response_format") == expected


def test_apply_mistral_chat_template_thinking_chunk():
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are a helpful assistant."},
                {
                    "type": "thinking",
                    "closed": True,
                    "thinking": "Only return the answer when you are confident.",
                },
            ],
        },
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me think about it."},
                {"type": "thinking", "closed": True, "thinking": "2+2 = 4"},
                {
                    "type": "text",
                    "text": "The answer is 4.",
                },
            ],
        },
        {"role": "user", "content": "Thanks, what is 3+3?"},
    ]
    mistral_tokenizer = MistralTokenizer.from_pretrained(
        "mistralai/Magistral-Small-2509"
    )

    tokens_ids = safe_apply_chat_template(
        mistral_tokenizer, messages, chat_template=None, tools=None
    )

    string_tokens = mistral_tokenizer.mistral.decode(
        tokens_ids, special_token_policy=SpecialTokenPolicy.KEEP
    )

    expected_tokens = (
        r"<s>[SYSTEM_PROMPT]You are a helpful assistant.[THINK]Only return the"
        r" answer when you are confident.[/THINK][/SYSTEM_PROMPT]"
        r"[INST]What is 2+2?[/INST]"
        r"Let me think about it.[THINK]2+2 = 4[/THINK]The answer is 4.</s>"
        r"[INST]Thanks, what is 3+3?[/INST]"
    )

    assert string_tokens == expected_tokens


@pytest.mark.parametrize(
    ("exif_orientation", "part_type", "content_type"),
    [
        (None, "image_pil", list),
        (6, None, list),
        (None, "image_pil", tuple),
        (None, None, tuple),
    ],
    ids=[
        "image_pil_list",
        "exif_rotated_untyped",
        "image_pil_tuple",
        "untyped_tuple",
    ],
)
def test_render_chat_image_pil_matches_image_url(
    exif_orientation: int | None,
    part_type: str | None,
    content_type: type[list] | type[tuple],
) -> None:
    """`image_pil` parts render like the same image as `image_url`."""
    model_id = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
    model_config = ModelConfig(model=model_id, max_model_len=4096)
    renderer = MistralRenderer(
        VllmConfig(model_config=model_config, device_config=DeviceConfig("cpu")),
        tokenizer=MistralTokenizer.from_pretrained(model_id),
    )

    image = Image.new("RGB", (64, 32), "red")
    if exif_orientation is not None:
        # Orientation 6 shows the stored 64x32 image as 32x64.
        exif = image.getexif()
        exif[274] = exif_orientation
        buf = io.BytesIO()
        image.save(buf, format="JPEG", exif=exif)
        image = Image.open(buf)

    def render(image_part: dict[str, Any]) -> dict[str, Any]:
        message = {
            "role": "user",
            "content": content_type([{"type": "text", "text": "Describe"}, image_part]),
        }
        _, prompts = renderer.render_chat([[message]], ChatParams())
        return prompts[0]

    pil_part: dict[str, Any] = {"image_pil": image}
    if part_type is not None:
        pil_part["type"] = part_type
    url = encode_image_url(normalize_image(image))
    pil_prompt = render(pil_part)
    url_prompt = render({"type": "image_url", "image_url": {"url": url}})

    assert pil_prompt["prompt_token_ids"] == url_prompt["prompt_token_ids"]
    assert pil_prompt["mm_placeholders"] == url_prompt["mm_placeholders"]


def test_render_chat_stereo_audio_matches_mono_mix() -> None:
    """Stereo audio parts render as mistral-common renders their mono mixes,
    which is what vLLM decodes them to."""
    model_id = "mistralai/Voxtral-Mini-3B-2507"
    model_config = ModelConfig(
        model=model_id,
        tokenizer_mode="mistral",
        config_format="mistral",
        max_model_len=4096,
    )
    renderer = MistralRenderer(
        VllmConfig(model_config=model_config, device_config=DeviceConfig("cpu")),
        tokenizer=MistralTokenizer.from_pretrained(model_id),
    )

    sample_rate = 16000

    def stereo(duration_s: int) -> np.ndarray:
        t = np.arange(duration_s * sample_rate) / sample_rate
        channels = [np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t) / 2]
        return np.stack(channels, axis=1).astype(np.float32)

    # Voxtral encodes audio in 30 s chunks, so these take different numbers of
    # audio tokens and a part given another part's audio changes the prompt.
    audios = [stereo(1), stereo(31)]

    def message(mix: bool) -> dict[str, Any]:
        urls = [
            encode_audio_url(audio.mean(axis=1) if mix else audio, sample_rate)
            for audio in audios
        ]
        return {
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": urls[0]}},
                {"type": "text", "text": "Describe"},
                {"type": "audio_url", "audio_url": {"url": urls[1]}},
            ],
        }

    _, prompts = renderer.render_chat([[message(mix=False)]], ChatParams())

    expected = renderer.get_tokenizer().apply_chat_template([message(mix=True)])
    assert prompts[0]["prompt_token_ids"] == expected


@pytest.mark.parametrize("truncation_side", ["left", "right"])
def test_explicit_truncation_side_keeps_bos(truncation_side):
    """Truncating from an explicit side must keep BOS, as the tokenizer's own
    truncation does."""
    renderer = MistralRenderer(
        MockVllmConfig(MockModelConfig(), parallel_config=MockParallelConfig()),
        tokenizer=MistralTokenizer.from_pretrained(MODEL_NAME),
    )
    text = "The quick brown fox jumps over the lazy dog."

    prompts = renderer.render_prompts([parse_model_prompt(renderer.model_config, text)])
    (result,) = renderer.tokenize_prompts(
        prompts,
        TokenizeParams(
            max_total_tokens=100,
            truncate_prompt_tokens=4,
            truncation_side=truncation_side,
        ),
    )

    expected = MistralTokenizer.from_pretrained(
        MODEL_NAME, truncation_side=truncation_side
    )(text, truncation=True, max_length=4)
    # `.get`, as the result is typed as any `TokPrompt` and not every member of
    # that union has this key.
    assert result.get("prompt_token_ids") == expected["input_ids"]
