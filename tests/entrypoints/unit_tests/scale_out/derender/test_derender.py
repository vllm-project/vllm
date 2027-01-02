# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for the /derender endpoints (postprocessing counterpart to /render)."""

from unittest.mock import MagicMock

import pytest

from tests.config_utils import create_test_vllm_config
from vllm.entrypoints.generate.base.protocol import FunctionCall
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateTokensResponse,
    GenerateTokensStreamResponse,
    ParseContext,
)
from vllm.outputs import CompletionOutput, WeightVersionSpan
from vllm.renderers import BaseRenderer
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_derenderer import OnlineDerenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.types import ChatTemplateConfig
from vllm.tokenizers import get_tokenizer
from vllm.utils.mistral import is_mistral_tokenizer

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(MODEL_NAME)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_generate_response(
    token_ids: list[int] | None,
    request_id: str = "chatcmpl-test-id",
    finish_reason: str | None = "stop",
    logprobs: dict | None = None,
    prompt_logprobs: list | None = None,
    kv_transfer_params: dict | None = None,
    metrics: dict | None = None,
    usage: dict | None = None,
) -> dict:
    choice: dict = {
        "index": 0,
        "token_ids": token_ids,
        "finish_reason": finish_reason,
        "logprobs": logprobs,
    }
    return {
        "request_id": request_id,
        "choices": [choice],
        "prompt_logprobs": prompt_logprobs,
        "kv_transfer_params": kv_transfer_params,
        "metrics": metrics,
        "usage": usage,
    }


# ---------------------------------------------------------------------------
# E2E: render -> derender roundtrip with parser (reasoning + tool calls)
# ---------------------------------------------------------------------------


_E2E_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]


# ---------------------------------------------------------------------------
# E2E: HarmonyParser + GPT-OSS
# ---------------------------------------------------------------------------


def _ensure_harmony_vocab():
    """Pre-cache the o200k_base BPE file needed by openai-harmony.

    The Rust tiktoken-rs backend downloads from Azure Blob Storage, which
    may be unreachable in some environments.  When the cache is cold we
    fetch the file ourselves and place it in `/tmp/tiktoken-rs-cache/`
    using the SHA-1(URL) filename that tiktoken-rs expects.
    """
    import hashlib
    import urllib.request
    from pathlib import Path

    url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
    cache_dir = Path("/tmp/tiktoken-rs-cache")
    cache_key = hashlib.sha1(url.encode()).hexdigest()
    cache_file = cache_dir / cache_key
    if not cache_file.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, cache_file)


_HERMES_TOOL_CALL_TEXT = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
)


def _derender_hermes_chat(
    text: str,
    tool_choice: str | None = "auto",
    engine_finish_reason: str = "stop",
    parser_cls: type | None = None,
):
    tokenizer = get_tokenizer(MODEL_NAME)
    renderer = MagicMock(
        chat_template_config=ChatTemplateConfig(),
        is_mistral_tokenizer=is_mistral_tokenizer(tokenizer),
    )
    renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(renderer)
    renderer.get_tokenizer.return_value = tokenizer
    model_config = MagicMock()
    model_config.model = MODEL_NAME
    model_config.hf_config.model_type = "llama"
    online_renderer = OnlineRenderer(
        model_config,
        renderer,
        request_logger=None,
        enable_auto_tools=True,
        tool_parser="hermes",
    )
    if parser_cls is not None:
        online_renderer.parser = parser_cls
    derenderer = OnlineDerenderer(online_renderer)
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=_E2E_TOOLS,
        tool_choice=tool_choice,
    )
    response = GenerateTokensResponse.model_validate(
        _make_generate_response(
            tokenizer.encode(text, add_special_tokens=False),
            finish_reason=engine_finish_reason,
        )
    )

    (choice,), _, _ = derenderer._derender_chat(response, request)
    return choice


@pytest.mark.parametrize(
    ("tool_choice", "text", "engine_finish_reason", "expected_finish_reason"),
    [
        ("auto", _HERMES_TOOL_CALL_TEXT, "stop", "tool_calls"),
        ("auto", _HERMES_TOOL_CALL_TEXT, "length", "length"),
        ("required", "Hello there", "stop", "stop"),
    ],
)
def test_derender_chat_finish_reason_matches_chat_completion(
    tool_choice, text, engine_finish_reason, expected_finish_reason
):
    """/derender applies the same finish_reason rule as the coupled chat
    path: `tool_calls` only for a real call at a natural stop."""
    choice = _derender_hermes_chat(text, tool_choice, engine_finish_reason)

    assert choice.finish_reason == expected_finish_reason
    assert bool(choice.message.tool_calls) == (text == _HERMES_TOOL_CALL_TEXT)


def test_derender_chat_tool_call_id_matches_chat_completion():
    """Batch /derender uses the coupled chat's default tool call ID format."""
    choice = _derender_hermes_chat(_HERMES_TOOL_CALL_TEXT)

    (tool_call,) = choice.message.tool_calls
    assert tool_call.id.startswith("chatcmpl-tool-")


def test_derender_chat_keeps_parser_tool_call_id():
    """Batch /derender keeps the parser's tool call ID (Kimi K2 style
    `functions.<name>:<idx>`), since chat templates reference it in
    multi-turn history."""

    class _KimiIdParser:
        tool_parser_cls = object

        def __init__(self, *args, **kwargs):
            pass

        def parse(self, model_output, request, **kwargs):
            call = FunctionCall(
                id="functions.get_weather:1",
                name="get_weather",
                arguments='{"city": "Paris"}',
            )
            return None, None, [call]

    choice = _derender_hermes_chat(_HERMES_TOOL_CALL_TEXT, parser_cls=_KimiIdParser)

    (tool_call,) = choice.message.tool_calls
    assert tool_call.id == "functions.get_weather:1"


@pytest.mark.parametrize("use_stub_parser", [False, True])
def test_derender_chat_drops_tool_calls_with_none_tool_choice(use_stub_parser):
    """/derender drops parsed tool calls for `tool_choice="none"` and for a
    parser that ignores `tool_choice="none"` (Harmony), like coupled chat."""

    class _IgnoresToolChoiceParser:
        tool_parser_cls = object

        def __init__(self, *args, **kwargs):
            pass

        def parse(self, model_output, request, **kwargs):
            call = FunctionCall(name="get_weather", arguments='{"city": "Paris"}')
            return None, None, [call]

    choice = _derender_hermes_chat(
        _HERMES_TOOL_CALL_TEXT,
        tool_choice="none",
        parser_cls=_IgnoresToolChoiceParser if use_stub_parser else None,
    )

    assert not choice.message.tool_calls
    assert choice.finish_reason == "stop"


def _make_derenderer(
    tokenizer,
    generation_config: dict | None = None,
    *,
    response_role: str = "assistant",
    **kwargs,
):
    renderer = MagicMock(
        chat_template_config=ChatTemplateConfig(),
        is_mistral_tokenizer=is_mistral_tokenizer(tokenizer),
    )
    renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(renderer)
    renderer.get_tokenizer.return_value = tokenizer
    renderer.get_eos_token_id.return_value = tokenizer.eos_token_id
    renderer._executor = None
    model_config = MagicMock()
    model_config.model = MODEL_NAME
    model_config.hf_config.model_type = "llama"
    model_config.try_get_generation_config.return_value = generation_config or {}
    online_renderer = OnlineRenderer(
        model_config, renderer, request_logger=None, **kwargs
    )
    return OnlineDerenderer(online_renderer, response_role=response_role)


_STOP_TEXT = "one two three four"


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize(
    ("last", "finish_reason", "stop_reason", "request_kwargs", "text", "reason"),
    [
        # Current generate hosts report the matched stop string.
        (None, "stop", "three", {}, "one two ", "three"),
        (None, "stop", "three", {"include_stop_str_in_output": True},
         "one two three", "three"),
        # Older hosts report nothing, so the request's stop list is scanned.
        (None, "stop", None, {"stop": ["three", "two"]}, "one ", "two"),
        (None, "stop", None, {"stop": "two", "min_tokens": 2}, _STOP_TEXT, None),
        (None, "length", None, {"stop": "two"}, _STOP_TEXT, None),
        # A reported stop token means no stop string matched.
        ("stop_id", "stop", "stop_id", {"stop": "two"}, _STOP_TEXT, "stop_id"),
        # Unreported stop tokens. Only the primary EOS keeps stop_reason None.
        ("eos", "stop", None, {}, _STOP_TEXT, None),
        ("stop_id", "stop", None, {"stop_token_ids": True}, _STOP_TEXT, "stop_id"),
        ("config_eos", "stop", None, {}, _STOP_TEXT, "config_eos"),
        ("config_eos", "stop", None, {"ignore_eos": True}, _STOP_TEXT + " ?", None),
        # The stop token is dropped first, then a stop string still wins.
        ("eos", "stop", None, {"stop": "four"}, "one two three ", "four"),
    ],
)  # fmt: skip
def test_derender_batch_trims_stop_like_engine(
    tokenizer, endpoint, last, finish_reason, stop_reason, request_kwargs, text, reason
):
    """Generate returns every token, so batch derender must cut the stop
    token and stop string from the text and report stop_reason the way the
    engine's detokenizer and check_stop do. "stop_id" is a client stop token
    ("!") and "config_eos" a generation_config EOS id ("?")."""
    ids = {
        "eos": tokenizer.eos_token_id,
        "stop_id": tokenizer.encode("!", add_special_tokens=False)[-1],
        "config_eos": tokenizer.encode("?", add_special_tokens=False)[-1],
    }
    stop_reason = ids.get(stop_reason, stop_reason)
    reason = ids.get(reason, reason)
    if request_kwargs.get("stop_token_ids"):
        request_kwargs = {**request_kwargs, "stop_token_ids": [ids["stop_id"]]}
    derenderer = _make_derenderer(
        tokenizer, {"eos_token_id": [tokenizer.eos_token_id, ids["config_eos"]]}
    )
    token_ids = tokenizer.encode(_STOP_TEXT, add_special_tokens=False)
    if last is not None:
        token_ids.append(ids[last])
    payload = _make_generate_response(token_ids, finish_reason=finish_reason)
    payload["choices"][0]["stop_reason"] = stop_reason
    response = GenerateTokensResponse.model_validate(payload)
    # Keep special tokens so a leaked EOS would show up in the text.
    request_kwargs = {"skip_special_tokens": False, **request_kwargs}

    if endpoint == "chat":
        request = ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Count"}],
            **request_kwargs,
        )
        (choice,), _, _ = derenderer._derender_chat(response, request)
        output_text = choice.message.content
    else:
        request = CompletionRequest(model=MODEL_NAME, prompt="Count", **request_kwargs)
        (choice,), _, _ = derenderer._derender_completion([response], None, request)
        output_text = choice.text

    assert output_text == text
    assert choice.stop_reason == reason


@pytest.fixture(scope="module", params=[None, "hermes"])
def role_derenderer(request, tokenizer):
    config = create_test_vllm_config()
    renderer = HfRenderer(config, tokenizer)
    request.addfinalizer(renderer.shutdown)
    online = OnlineRenderer(
        config.model_config,
        renderer,
        request_logger=None,
        tool_parser=request.param,
        enable_auto_tools=request.param is not None,
    )
    return OnlineDerenderer(online, response_role="bot")


@pytest.mark.parametrize(
    ("add_generation_prompt", "echo", "role", "echoed"),
    [
        (True, True, "bot", ""),
        (False, False, "assistant", ""),
        (False, True, "assistant", "1, 2,"),
    ],
)
def test_derender_chat_role_and_echo_match_chat_completion(
    tokenizer, role_derenderer, add_generation_prompt, echo, role, echoed
):
    """Batch /derender follows the renderer's continuation policy for role and echo."""
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": "Count to five."},
            {"role": "assistant", "content": "1, 2,"},
        ],
        add_generation_prompt=add_generation_prompt,
        continue_final_message=not add_generation_prompt,
        echo=echo,
    )
    response = GenerateTokensResponse.model_validate(
        _make_generate_response(
            tokenizer.encode(" 3, 4, 5", add_special_tokens=False),
            finish_reason="length",
        )
    )

    (choice,), _, _ = role_derenderer._derender_chat(response, request)
    (plain,), _, _ = role_derenderer._derender_chat(
        response, request.model_copy(update={"echo": False})
    )

    assert choice.message.role == role
    assert choice.message.content == echoed + plain.message.content


def test_derender_chat_empty_messages_uses_response_role(tokenizer):
    """With no message to continue, the role falls back to `--response-role`
    instead of failing on `messages[-1]`."""
    derenderer = _make_derenderer(tokenizer, response_role="bot")
    request = ChatCompletionRequest(
        model=MODEL_NAME, messages=[], add_generation_prompt=False, echo=True
    )
    response = GenerateTokensResponse.model_validate(
        _make_generate_response(tokenizer.encode("Hi", add_special_tokens=False))
    )

    (choice,), _, _ = derenderer._derender_chat(response, request)

    assert choice.message.role == "bot"


def test_derender_chat_echo_includes_refusal_parts(tokenizer):
    """`echo` takes text from every text-like part, as chat parsing does, not
    only parts with a `text` key."""
    derenderer = _make_derenderer(tokenizer)
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": "Count to five."},
            {
                "role": "assistant",
                "content": [
                    {"type": "refusal", "refusal": "No."},
                    {"type": "text", "text": "1, 2,"},
                ],
            },
        ],
        add_generation_prompt=False,
        continue_final_message=True,
        echo=True,
    )
    response = GenerateTokensResponse.model_validate(
        _make_generate_response(
            tokenizer.encode(" 3", add_special_tokens=False),
            finish_reason="length",
        )
    )

    (choice,), _, _ = derenderer._derender_chat(response, request)

    assert choice.message.content.startswith("No.\n1, 2,")


def test_generate_derender_role_is_response_role(tokenizer):
    """Generate `output_mode: "derender"` returns `--response-role`."""
    derenderer = _make_derenderer(tokenizer, response_role="bot")
    output = CompletionOutput(
        index=0,
        text="Hello",
        token_ids=[1],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
    )

    ((message, _),), _ = derenderer._derender_text_choices(
        [output], ParseContext().to_chat_request(), 0, None
    )

    assert message.role == "bot"


@pytest.mark.asyncio
async def test_derender_completion_stream_leaves_out_stop_token(tokenizer):
    """Streaming completions drops the final stop token like chat does and
    reports the stop_reason an older generate host leaves out."""
    derenderer = _make_derenderer(tokenizer)
    bang = tokenizer.encode("!", add_special_tokens=False)[-1]
    payload = _make_generate_response(
        tokenizer.encode(_STOP_TEXT, add_special_tokens=False) + [bang]
    )
    response, _ = await derenderer.derender_completion_stream(
        MODEL_NAME,
        GenerateTokensStreamResponse.model_validate(payload),
        completion_request=CompletionRequest(
            model=MODEL_NAME, prompt="Count", stop_token_ids=[bang]
        ),
    )
    assert response.choices[0].text == _STOP_TEXT
    assert response.choices[0].stop_reason == bang


@pytest.mark.asyncio
@pytest.mark.parametrize("return_weight_versions", [None, False, True])
@pytest.mark.parametrize("mode", ["non-streaming", "streaming", "finish-only"])
async def test_derender_completion_preserves_requested_weight_versions(
    tokenizer, return_weight_versions, mode
):
    derenderer = _make_derenderer(tokenizer)
    request = (
        None
        if return_weight_versions is None
        else CompletionRequest(
            model=MODEL_NAME, prompt="Hi", return_weight_versions=return_weight_versions
        )
    )
    token_ids = tokenizer.encode("Hello world", add_special_tokens=False)
    span = WeightVersionSpan(version="step-10", start=0, end=len(token_ids))
    payload = _make_generate_response([] if mode == "finish-only" else token_ids)
    payload["choices"][0]["weight_versions"] = [
        {"version": span.version, "start": span.start, "end": span.end}
    ]
    state = None
    if mode == "finish-only":
        token_chunk = _make_generate_response(token_ids, finish_reason=None)
        response, state = await derenderer.derender_completion_stream(
            MODEL_NAME,
            GenerateTokensStreamResponse.model_validate(token_chunk),
            completion_request=request,
        )
        assert response.choices[0].weight_versions is None

    if mode != "non-streaming":
        response, _ = await derenderer.derender_completion_stream(
            MODEL_NAME,
            GenerateTokensStreamResponse.model_validate(payload),
            state=state,
            completion_request=request,
        )
        choices = response.choices
    else:
        choices, _, _ = await derenderer.derender_completion(
            [GenerateTokensResponse.model_validate(payload)],
            completion_request=request,
        )
    assert choices[0].weight_versions == ([span] if return_weight_versions else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("return_token_ids", [None, False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_derender_completion_preserves_requested_token_ids(
    tokenizer, return_token_ids, stream
):
    derenderer = _make_derenderer(tokenizer)
    token_ids = tokenizer.encode("Hello world", add_special_tokens=False)
    request = CompletionRequest(
        model=MODEL_NAME, prompt="Hi", return_token_ids=return_token_ids
    )
    prompt_ids = tokenizer.encode("Hi")
    payload = _make_generate_response(token_ids, finish_reason="length")
    payload["prompt_token_ids"] = prompt_ids
    if stream:
        response, _ = await derenderer.derender_completion_stream(
            MODEL_NAME,
            GenerateTokensStreamResponse.model_validate(payload),
            completion_request=request,
        )
        choices = response.choices
    else:
        choices, _, _ = await derenderer.derender_completion(
            [GenerateTokensResponse.model_validate(payload)],
            completion_request=request,
        )
    assert choices[0].token_ids == (token_ids if return_token_ids else None)
    assert choices[0].prompt_token_ids == (prompt_ids if return_token_ids else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("routed_experts", [None, "k05VTVBZAQAA"])
async def test_derender_preserves_routed_experts(tokenizer, endpoint, routed_experts):
    """Non-streaming chat and completion derender preserve choice.routed_experts."""
    derenderer = _make_derenderer(tokenizer)
    token_ids = tokenizer.encode("Hello world", add_special_tokens=False)
    payload = _make_generate_response(token_ids, finish_reason="stop")
    payload["choices"][0]["routed_experts"] = routed_experts
    gen_response = GenerateTokensResponse.model_validate(payload)

    if endpoint == "chat":
        request = ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Hi"}],
        )
        choices, _, _ = await derenderer.derender_chat(gen_response, request)
    else:
        request = CompletionRequest(model=MODEL_NAME, prompt="Hi")
        choices, _, _ = await derenderer.derender_completion(
            [gen_response], completion_request=request
        )

    assert choices[0].routed_experts == routed_experts
