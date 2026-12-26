# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import io
import time
from dataclasses import dataclass
from typing import Any
from unittest.mock import Mock

import pytest
import torch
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
from vllm.multimodal.utils import encode_image_url
from vllm.renderers import ChatParams, TokenizeParams
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.renderers.mistral import MistralRenderer, safe_apply_chat_template
from vllm.renderers.registry import renderer_from_config
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.utils.serial_utils import tensor2base64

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
    multimodal_config: Any = None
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


@pytest.mark.parametrize(
    ("raw_args", "expected_conv_args"),
    [
        ('{"city": "Paris"}', {"city": "Paris"}),
        ('{"broken":', {}),
        ("[1, 2]", {}),
    ],
)
def test_mistral_renderer_preserves_caller_tool_call_arguments(
    raw_args: str,
    expected_conv_args: dict[str, Any],
) -> None:
    mock_tokenizer = Mock(spec=MistralTokenizer)
    mock_tokenizer.apply_chat_template = Mock(return_value=[1, 2, 3])
    renderer = MistralRenderer(
        MockVllmConfig(
            MockModelConfig(skip_tokenizer_init=True),
            parallel_config=MockParallelConfig(),
        ),
        tokenizer=mock_tokenizer,
    )
    messages: list[Any] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "wd7bVISaP",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": raw_args},
                }
            ],
        }
    ]

    conversation, _ = renderer.render_messages(messages, ChatParams())

    caller_arg = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert caller_arg == raw_args
    assert isinstance(caller_arg, str)

    forwarded_messages = mock_tokenizer.apply_chat_template.call_args.args[0]
    forwarded_arg = forwarded_messages[0]["tool_calls"][0]["function"]["arguments"]
    assert forwarded_arg == raw_args
    assert isinstance(forwarded_arg, str)

    conv_tool_calls = conversation[0]["tool_calls"]
    assert conv_tool_calls is not None
    assert conv_tool_calls[0]["function"]["arguments"] == expected_conv_args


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


@pytest.mark.asyncio
async def test_renderer_treats_developer_role_as_system():
    """The OpenAI `developer` role must render like `system` for mistral-common."""
    model_config = ModelConfig(MODEL_NAME, tokenizer_mode="mistral")
    renderer = renderer_from_config(VllmConfig(model_config=model_config))
    assert isinstance(renderer, MistralRenderer)

    def make_messages(role: str) -> list[dict[str, Any]]:
        return [
            {"role": role, "content": "Answer in one word."},
            {"role": "user", "content": "What colour is the sky?"},
        ]

    developer_messages = make_messages("developer")
    _, developer_prompt = await renderer.render_messages_async(
        developer_messages, ChatParams()
    )
    _, system_prompt = await renderer.render_messages_async(
        make_messages("system"), ChatParams()
    )

    assert developer_prompt.get("prompt_token_ids")
    assert developer_prompt == system_prompt
    assert developer_messages == make_messages("developer")


def test_mid_chat_developer_preserves_native_system_message_grouping():
    """Role normalization must preserve Mistral's native mid-chat grouping."""
    tokenizer = MistralTokenizer.from_pretrained(MODEL_NAME)
    messages = [
        {"role": "user", "content": "First question."},
        {"role": "developer", "content": "Answer briefly."},
        {"role": "user", "content": "Second question."},
    ]
    system_messages = [
        messages[0].copy(),
        {"role": "system", "content": "Answer briefly."},
        messages[2].copy(),
    ]
    expected = tokenizer.apply_chat_template(system_messages)
    actual = safe_apply_chat_template(tokenizer, messages)

    assert actual == expected
    rendered = tokenizer.mistral.decode(
        actual, special_token_policy=SpecialTokenPolicy.KEEP
    )
    assert rendered.count("[INST]") == 2
    assert messages == [
        {"role": "user", "content": "First question."},
        {"role": "developer", "content": "Answer briefly."},
        {"role": "user", "content": "Second question."},
    ]


def _prompt_embeds_renderer(model_id: str) -> MistralRenderer:
    model_config = ModelConfig(
        model=model_id, max_model_len=4096, enable_prompt_embeds=True
    )
    return MistralRenderer(
        VllmConfig(model_config=model_config, device_config=DeviceConfig("cpu")),
        tokenizer=MistralTokenizer.from_pretrained(model_id),
    )


def _render_one(
    renderer: MistralRenderer, messages: list[dict[str, Any]], use_async: bool
) -> dict[str, Any]:
    if use_async:
        _, prompts = asyncio.run(renderer.render_chat_async([messages], ChatParams()))
    else:
        _, prompts = renderer.render_chat([messages], ChatParams())
    return prompts[0]


@pytest.mark.parametrize("use_async", [False, True])
def test_render_chat_prompt_embeds_tekken(use_async: bool) -> None:
    """`prompt_embeds` parts are spliced in where the part was."""
    renderer = _prompt_embeds_renderer("mistralai/Mistral-Small-3.1-24B-Instruct-2503")
    hidden_size = renderer.model_config.get_hidden_size()
    first = torch.randn(3, hidden_size)
    second = torch.randn(5, hidden_size)

    def messages(middle: dict[str, Any], last: dict[str, Any]) -> list[dict]:
        return [
            {"role": "user", "content": [{"type": "text", "text": "Hi"}, middle]},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": [last, {"type": "text", "text": "And?"}]},
        ]

    prompt = _render_one(
        renderer,
        messages(
            {"type": "prompt_embeds", "data": tensor2base64(first)},
            {"type": "prompt_embeds", "data": tensor2base64(second)},
        ),
        use_async,
    )
    # The same conversation with a one-token text part in place of each
    # `prompt_embeds` part ("7" is a single Tekken token).
    baseline = _render_one(
        renderer,
        messages({"type": "text", "text": "7"}, {"type": "text", "text": "7"}),
        use_async,
    )

    token_ids = prompt["prompt_token_ids"]
    is_token_ids = prompt["is_token_ids"]
    embeds = prompt["prompt_embeds"]
    assert len(token_ids) == len(is_token_ids) == embeds.shape[0]

    spans = []
    for i, keep in enumerate(is_token_ids):
        if not keep and (i == 0 or is_token_ids[i - 1]):
            spans.append([i, 0])
        if not keep:
            spans[-1][1] += 1
    assert [length for _, length in spans] == [3, 5]
    (start1, _), (start2, _) = spans
    torch.testing.assert_close(embeds[start1 : start1 + 3], first.to(embeds.dtype))
    torch.testing.assert_close(embeds[start2 : start2 + 5], second.to(embeds.dtype))
    assert not embeds[torch.tensor(is_token_ids)].any()

    seven = renderer.get_tokenizer().instruct.tokenizer.encode(
        "7", bos=False, eos=False
    )
    assert len(seven) == 1
    expected = list(baseline["prompt_token_ids"])
    seven_positions = [i for i, t in enumerate(expected) if t == seven[0]]
    assert len(seven_positions) == 2
    expected = (
        expected[: seven_positions[0]]
        + [None] * 3
        + expected[seven_positions[0] + 1 : seven_positions[1]]
        + [None] * 5
        + expected[seven_positions[1] + 1 :]
    )
    actual = [t if keep else None for t, keep in zip(token_ids, is_token_ids)]
    assert actual == expected


def test_render_chat_prompt_embeds_rejects_other_multimodal_data() -> None:
    renderer = _prompt_embeds_renderer("mistralai/Mistral-Small-3.1-24B-Instruct-2503")
    embeds = torch.randn(2, renderer.model_config.get_hidden_size())
    image = Image.new("RGB", (64, 32), "red")
    message = {
        "role": "user",
        "content": [
            {"type": "prompt_embeds", "data": tensor2base64(embeds)},
            {"type": "image_url", "image_url": {"url": encode_image_url(image)}},
        ],
    }
    with pytest.raises(ValueError, match="other multimodal inputs"):
        renderer.render_chat([[message]], ChatParams())


def test_render_chat_prompt_embeds_rejects_sentencepiece() -> None:
    renderer = _prompt_embeds_renderer(MODEL_NAME)
    embeds = torch.randn(2, renderer.model_config.get_hidden_size())
    message = {
        "role": "user",
        "content": [{"type": "prompt_embeds", "data": tensor2base64(embeds)}],
    }
    with pytest.raises(ValueError, match="Tekken"):
        renderer.render_chat([[message]], ChatParams())


@pytest.mark.parametrize(
    ("model_id", "messages"),
    [
        (
            "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
            lambda part: [
                {"role": "system", "content": [part]},
                {"role": "user", "content": "Hi"},
            ],
        ),
        (
            "mistralai/Magistral-Small-2509",
            lambda part: [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!", "reasoning": part},
                {"role": "user", "content": "And?"},
            ],
        ),
    ],
    ids=["system", "reasoning"],
)
def test_render_chat_prompt_embeds_other_roles(model_id: str, messages) -> None:
    renderer = _prompt_embeds_renderer(model_id)
    embeds = torch.randn(4, renderer.model_config.get_hidden_size())
    part = {"type": "prompt_embeds", "data": tensor2base64(embeds)}

    prompt = _render_one(renderer, messages(part), use_async=False)

    assert prompt["is_token_ids"].count(False) == 4


def test_render_chat_prompt_embeds_rejects_sentinel_in_text(monkeypatch) -> None:
    """A sentinel that also appears in user text is an error, not a guess."""
    renderer = _prompt_embeds_renderer("mistralai/Mistral-Small-3.1-24B-Instruct-2503")
    embeds = torch.randn(2, renderer.model_config.get_hidden_size())
    monkeypatch.setattr("vllm.renderers.mistral.secrets.randbelow", lambda _: 42)
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "0" * 30 + "42"},
            {"type": "prompt_embeds", "data": tensor2base64(embeds)},
        ],
    }
    with pytest.raises(ValueError, match="found 2"):
        renderer.render_chat([[message]], ChatParams())
