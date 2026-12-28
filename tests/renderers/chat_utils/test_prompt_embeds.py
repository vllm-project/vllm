# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline unit tests for `prompt_embeds` chat-completion content parts."""

from __future__ import annotations

import inspect
import io
from types import SimpleNamespace
from typing import Final
from unittest import mock

import pybase64 as base64
import pytest
import regex as re
import torch
from transformers import AutoTokenizer

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs import EmbedsPrompt
from vllm.renderers import ChatParams, TokenizeParams
from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async
from vllm.renderers.chat_utils.chat_message import (
    _PROMPT_EMBEDS_MISSING_DATA_ERROR,
    _RESERVED_PLACEHOLDER_IN_TEXT_ERROR,
    MM_PARSER_MAP,
)
from vllm.renderers.chat_utils.content_parser import (
    _ENABLE_PROMPT_EMBEDS_ERROR,
    MODALITY_PLACEHOLDERS_MAP,
    PROMPT_EMBEDS_PLACEHOLDER_ID_PREFIX,
    PROMPT_EMBEDS_PLACEHOLDER_TOKEN,
)
from vllm.renderers.embed_utils import safe_load_prompt_embeds
from vllm.renderers.hf import (
    _PROMPT_EMBEDS_PLACEHOLDER_SPAN_MISMATCH_ERROR,
    HfRenderer,
    _build_mixed_prompt_embeds,
    _build_prompt_embeds_positions,
    _build_prompt_embeds_updates,
    _ensure_prompt_embeds_placeholder_token,
    _expand_prompt_embeds_placeholders,
    _filter_prompt_embeds_by_template,
)
from vllm.utils.sparse_utils import TensorDecodeBudget

# Cover distinct tokenizer families:
#   GPT2TokenizerFast  (BPE, OpenAI-style)
#   Qwen2TokenizerFast (SentencePiece BPE variant)
#   BertTokenizerFast  (WordPiece)
TOKENIZER_IDS: Final[list[str]] = [
    "openai-community/gpt2",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "bert-base-uncased",
]


@pytest.fixture(params=TOKENIZER_IDS, ids=TOKENIZER_IDS)
def tokenizer(request):
    """A fresh tokenizer instance per tokenizer family."""
    return AutoTokenizer.from_pretrained(request.param)


# Minimal chat template that works with any tokenizer.  Iterates
# `message.content` as either a string or a list of dicts (openai format).
_SIMPLE_CHAT_TEMPLATE: Final[str] = (
    "{% for m in messages %}"
    "{% if m['content'] is string %}{{m['content']}}"
    "{% else %}{% for p in m['content'] %}{{p['text']}}{% endfor %}"
    "{% endif %}\n{% endfor %}"
)


async def _maybe_await(fn, *args, **kwargs):
    """Call *fn* and `await` the result if it's a coroutine."""
    result = fn(*args, **kwargs)
    if inspect.iscoroutine(result):
        result = await result
    return result


# Parametrize over sync / async parse paths so every end-to-end test
# exercises both.
_PARSE_FUNCTIONS = [parse_chat_messages, parse_chat_messages_async]


@pytest.fixture(params=_PARSE_FUNCTIONS, ids=["sync", "async"])
def parse_fn(request):
    """Either the sync or async `parse_chat_messages` callable."""
    return request.param


def _encode_tensor(t: torch.Tensor) -> str:
    buf = io.BytesIO()
    torch.save(t, buf)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


_MOCK_HIDDEN_SIZE: Final[int] = 8
_MOCK_DTYPE: Final[torch.dtype] = torch.float32


def _make_mock_model_config(*, enable_prompt_embeds: bool = True) -> mock.MagicMock:
    mc = mock.MagicMock()
    mc.enable_prompt_embeds = enable_prompt_embeds
    mc.multimodal_config = None
    mc.allowed_local_media_path = None
    mc.allowed_media_domains = None
    # Test text-only code path in `MultiModalItemTracker.resolve_items`.
    mc.is_multimodal_model = False
    # `safe_load_prompt_embeds` pins each tensor to the model's hidden_size
    # and dtype, so the mock must return concrete values.
    mc.get_hidden_size.return_value = _MOCK_HIDDEN_SIZE
    mc.hf_text_config = object()
    mc.dtype = _MOCK_DTYPE
    return mc


def test_prompt_embeds_keys_registered():
    assert "prompt_embeds" in MODALITY_PLACEHOLDERS_MAP
    assert MODALITY_PLACEHOLDERS_MAP["prompt_embeds"] == "<##PROMPT_EMBEDS##>"
    assert "prompt_embeds" in MM_PARSER_MAP


def test_prompt_embeds_decode_budget_is_shared(monkeypatch):
    tensor = torch.randn(64, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    payload = _encode_tensor(tensor)
    tensor_bytes = tensor.numel() * tensor.element_size()
    monkeypatch.setenv("VLLM_MAX_EMBED_DECODE_BYTES", str(2 * tensor_bytes - 1))
    budget = TensorDecodeBudget()

    safe_load_prompt_embeds(_make_mock_model_config(), payload, budget)
    with pytest.raises(VLLMValidationError, match="request limit"):
        safe_load_prompt_embeds(_make_mock_model_config(), payload, budget)

    # The budget belongs to one request and must not leak into the next one.
    safe_load_prompt_embeds(_make_mock_model_config(), payload, TensorDecodeBudget())


def test_prompt_embeds_decode_budget_includes_combined_buffer(monkeypatch):
    tensor = torch.ones(2, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    token_ids = list(range(12))
    positions = [(2, tensor.shape[0]), (6, tensor.shape[0])]
    total_bytes = 2 * tensor.numel() * tensor.element_size() + (
        len(token_ids) * tensor.shape[1] * tensor.element_size()
    )
    monkeypatch.setenv("VLLM_MAX_EMBED_DECODE_BYTES", str(total_bytes - 1))

    with pytest.raises(VLLMValidationError, match="combined prompt"):
        _build_mixed_prompt_embeds(token_ids, [tensor, tensor], positions)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_chat_prompt_embeds_decode_budget_is_request_scoped(
    monkeypatch, is_async
):
    tensor = torch.randn(64, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    payload = _encode_tensor(tensor)
    tensor_bytes = tensor.numel() * tensor.element_size()
    monkeypatch.setenv("VLLM_MAX_EMBED_DECODE_BYTES", str(2 * tensor_bytes - 1))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "prompt_embeds", "data": payload},
                {"type": "prompt_embeds", "data": payload},
            ],
        }
    ]

    with pytest.raises(VLLMValidationError, match="request limit"):
        await _maybe_await(
            parse_chat_messages_async if is_async else parse_chat_messages,
            messages,
            _make_mock_model_config(),
            content_format="openai",
        )

    single_message = [
        {
            "role": "user",
            "content": [{"type": "prompt_embeds", "data": payload}],
        }
    ]
    await _maybe_await(
        parse_chat_messages_async if is_async else parse_chat_messages,
        single_message,
        _make_mock_model_config(),
        content_format="openai",
    )


def test_ensure_placeholder_token_is_single_token_and_idempotent(tokenizer):
    """Ensure the placeholder token is a single token and that multiple calls to
    "ensure" are idempotent, across all tokenizer families."""
    tid1 = _ensure_prompt_embeds_placeholder_token(tokenizer)
    tid2 = _ensure_prompt_embeds_placeholder_token(tokenizer)
    assert tid1 == tid2

    ids = tokenizer.encode(PROMPT_EMBEDS_PLACEHOLDER_TOKEN, add_special_tokens=False)
    assert ids == [tid1]

    # Repeating it in a string N times must produce exactly that many tokens.
    N = 5
    ids_rep = tokenizer.encode(
        PROMPT_EMBEDS_PLACEHOLDER_TOKEN * N, add_special_tokens=False
    )
    assert ids_rep == [tid1] * N


def test_parse_chat_messages_openai_format():
    NUM_TOKENS = 3
    t = torch.randn(NUM_TOKENS, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    b64 = _encode_tensor(t)
    mc = _make_mock_model_config()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "prompt_embeds", "data": b64},
                {"type": "text", "text": " world"},
            ],
        }
    ]
    conv, mm_data, _ = parse_chat_messages(
        messages,
        mc,
        content_format="openai",
    )
    # The middle content part is rewritten to a single placeholder-token
    # sentinel.
    parts = conv[0]["content"]
    assert isinstance(parts, list)
    texts = [p["text"] for p in parts]
    assert texts == [
        "Hello ",
        f"{PROMPT_EMBEDS_PLACEHOLDER_TOKEN}__vllm_prompt_embed_0__",
        " world",
    ]
    assert mm_data is not None and "prompt_embeds" in mm_data
    embeds = mm_data["prompt_embeds"]
    assert isinstance(embeds, list)
    assert torch.equal(embeds[0], t)


@pytest.mark.asyncio
@pytest.mark.parametrize("content_format", ["string", "openai"])
@pytest.mark.parametrize("reasoning_field", ["reasoning", "reasoning_content"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_reasoning_embeds_render_before_content(
    tokenizer, content_format, reasoning_field, is_async
):
    """The real renderer preserves both embedding tensors in prompt order."""
    reasoning = torch.full((2, _MOCK_HIDDEN_SIZE), 1.0)
    content = torch.full((3, _MOCK_HIDDEN_SIZE), 2.0)
    request = ChatCompletionRequest(
        messages=[
            {
                "role": "assistant",
                "content": [{"type": "prompt_embeds", "data": _encode_tensor(content)}],
                reasoning_field: {
                    "type": "prompt_embeds",
                    "data": _encode_tensor(reasoning),
                },
            }
        ],
        kv_transfer_params={"prompt_token_ids": [1, 2, 3]},
    )
    assert request.kv_transfer_params is not None
    assert "prompt_token_ids" not in request.kv_transfer_params
    mc = _make_mock_model_config()
    mc.renderer_num_workers = 1
    mc.supports_multimodal_inputs = False
    mc.hf_config = SimpleNamespace(model_type="gpt2", use_unified_vision_chunk=False)
    renderer = HfRenderer(
        SimpleNamespace(
            model_config=mc,
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        tokenizer,
    )
    template = (
        "{% for m in messages %}<think>{{ m['" + reasoning_field + "'] }}</think>"
        "{% if m['content'] is string %}{{ m['content'] }}"
        "{% else %}{% for p in m['content'] %}{{ p['text'] }}{% endfor %}"
        "{% endif %}{% endfor %}"
    )
    params = ChatParams(
        chat_template=template,
        chat_template_content_format=content_format,
        chat_template_kwargs={"tokenize": True},
    )
    try:
        render = (
            renderer.render_messages_async if is_async else renderer.render_messages
        )
        _, prompt = await _maybe_await(render, request.messages, params)
        mask = torch.tensor(prompt["prompt_is_token_ids"])
        assert len(mask) == len(prompt["prompt_token_ids"])
        assert torch.equal(
            prompt["prompt_embeds"][~mask], torch.cat([reasoning, content])
        )
        text_ids = [
            t for t, is_token in zip(prompt["prompt_token_ids"], mask) if is_token
        ]
        assert text_ids == tokenizer.encode(
            "<think>", add_special_tokens=False
        ) + tokenizer.encode("</think>", add_special_tokens=False)
    finally:
        renderer.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_content_embeds_render_before_reasoning(tokenizer, is_async):
    """Embeddings are paired with placeholders in rendered order."""
    reasoning = torch.full((2, _MOCK_HIDDEN_SIZE), 1.0)
    content = torch.full((3, _MOCK_HIDDEN_SIZE), 2.0)
    request = ChatCompletionRequest(
        messages=[
            {
                "role": "assistant",
                "content": [{"type": "prompt_embeds", "data": _encode_tensor(content)}],
                "reasoning": {
                    "type": "prompt_embeds",
                    "data": _encode_tensor(reasoning),
                },
            }
        ],
    )
    mc = _make_mock_model_config()
    mc.renderer_num_workers = 1
    mc.supports_multimodal_inputs = False
    mc.hf_config = SimpleNamespace(model_type="gpt2", use_unified_vision_chunk=False)
    renderer = HfRenderer(
        SimpleNamespace(
            model_config=mc,
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        tokenizer,
    )
    template = (
        "{% for m in messages %}"
        "{% for p in m['content'] %}{{ p['text'] }}{% endfor %}"
        "<think>{{ m['reasoning'] }}</think>{% endfor %}"
    )
    params = ChatParams(
        chat_template=template,
        chat_template_content_format="openai",
        chat_template_kwargs={"tokenize": True},
    )
    try:
        render = (
            renderer.render_messages_async if is_async else renderer.render_messages
        )
        _, prompt = await _maybe_await(render, request.messages, params)
        mask = torch.tensor(prompt["prompt_is_token_ids"])
        assert torch.equal(
            prompt["prompt_embeds"][~mask], torch.cat([content, reasoning])
        )
    finally:
        renderer.shutdown()


def test_filter_prompt_embeds_rejects_repeated_placeholder():
    marker = f"{PROMPT_EMBEDS_PLACEHOLDER_ID_PREFIX}0__"
    tensor = torch.ones((1, _MOCK_HIDDEN_SIZE))

    with pytest.raises(ValueError, match="each placeholder must appear at most once"):
        _filter_prompt_embeds_by_template(
            [{"role": "assistant", "content": marker}],
            [tensor],
            marker + marker,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_omitted_reasoning_embed_does_not_shift_content_embed(
    tokenizer, is_async
):
    """A template may omit history reasoning while rendering later embeddings."""
    reasoning = torch.full((2, _MOCK_HIDDEN_SIZE), 1.0)
    content = torch.full((3, _MOCK_HIDDEN_SIZE), 2.0)
    request = ChatCompletionRequest(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "reasoning": {
                    "type": "prompt_embeds",
                    "data": _encode_tensor(reasoning),
                },
            },
            {
                "role": "user",
                "content": [{"type": "prompt_embeds", "data": _encode_tensor(content)}],
            },
        ]
    )
    mc = _make_mock_model_config()
    mc.renderer_num_workers = 1
    mc.supports_multimodal_inputs = False
    mc.hf_config = SimpleNamespace(model_type="gpt2", use_unified_vision_chunk=False)
    renderer = HfRenderer(
        SimpleNamespace(
            model_config=mc,
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        tokenizer,
    )
    template = (
        "{% for m in messages %}"
        "{% if m['role'] == 'assistant' and loop.last %}{{ m['reasoning'] }}{% endif %}"
        "{% if m['role'] == 'user' %}{{ m['content'][0]['text'] }}{% endif %}"
        "{% endfor %}"
    )
    params = ChatParams(
        chat_template=template,
        chat_template_content_format="openai",
        chat_template_kwargs={"tokenize": True},
    )
    try:
        render = (
            renderer.render_messages_async if is_async else renderer.render_messages
        )
        _, prompt = await _maybe_await(render, request.messages, params)
        mask = torch.tensor(prompt["prompt_is_token_ids"])
        assert torch.equal(prompt["prompt_embeds"][~mask], content)
    finally:
        renderer.shutdown()


# Each layout entry is one content part:
#   ("text", "A")  -> {"type": "text", "text": "A"}
#   ("embed", N)   -> {"type": "prompt_embeds", "data": <base64 of (N, H) tensor>}
@pytest.mark.parametrize(
    "layout",
    [
        # Case: Single embed only.
        [("embed", 2)],
        # Case: Embed at the start of the message.
        [("embed", 3), ("text", "B")],
        # Case: Embed at the end of the message.
        [("text", "A"), ("embed", 1)],
        # Case: Embed sandwiched between text spans.
        [("text", "A"), ("embed", 2), ("text", "B")],
        # Case: Multiple embeds with text in between.
        [("text", "A"), ("embed", 2), ("text", "B"), ("embed", 3)],
        # Case: Adjacent embeds with no separating text.
        [("embed", 1), ("embed", 2)],
        # Case: Multiple text spans before a trailing embed.
        [("text", "A"), ("text", "B"), ("embed", 1)],
        # Case: Long-ish run mixing both kinds.
        [
            ("text", "head"),
            ("embed", 4),
            ("text", "mid"),
            ("embed", 1),
            ("embed", 2),
            ("text", "tail"),
        ],
    ],
    ids=[
        "single-embed",
        "embed-then-text",
        "text-then-embed",
        "text-embed-text",
        "text-embed-text-embed",
        "adjacent-embeds",
        "text-text-embed",
        "long-mixed-run",
    ],
)
@pytest.mark.parametrize(
    "interleave_mm_strings",
    # `None`: text-only path where `multimodal_config` is absent.
    # `False`: non-interleave multimodal path (the common default).
    # `True`: sentinel-substitution interleave path.
    # All three must preserve the request ordering of prompt_embeds
    # relative to surrounding text because prompt_embeds are spliced at the
    # token offset during rendering.
    [None, False, True],
    ids=["text-only", "interleave-off", "interleave-on"],
)
def test_parse_chat_messages_string_format_preserves_position(
    layout, interleave_mm_strings
):
    mc = _make_mock_model_config()
    if interleave_mm_strings is not None:
        mm_cfg = mock.MagicMock()
        mm_cfg.interleave_mm_strings = interleave_mm_strings
        mc.multimodal_config = mm_cfg

    content: list[dict] = []
    expected_parts: list[str] = []
    expected_embeds: list[torch.Tensor] = []
    for kind, value in layout:
        if kind == "text":
            content.append({"type": "text", "text": value})
            expected_parts.append(value)
        else:  # prompt embeds
            num_tokens = value
            t = torch.randn(num_tokens, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
            expected_embeds.append(t)
            content.append({"type": "prompt_embeds", "data": _encode_tensor(t)})
            # Parser emits one identity-preserving sentinel per part.
            expected_parts.append(
                f"{PROMPT_EMBEDS_PLACEHOLDER_TOKEN}__vllm_prompt_embed_"
                f"{len(expected_embeds) - 1}__"
            )

    messages = [{"role": "user", "content": content}]
    conv, mm_data, _ = parse_chat_messages(
        messages,
        mc,
        content_format="string",
    )

    assert conv[0]["content"] == "\n".join(expected_parts)
    assert mm_data is not None and "prompt_embeds" in mm_data
    assert len(mm_data["prompt_embeds"]) == len(expected_embeds)
    for got, want in zip(mm_data["prompt_embeds"], expected_embeds, strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize("field", ["content", "reasoning"])
def test_parse_chat_messages_requires_flag(field):
    t = torch.randn(2, 4)
    b64 = _encode_tensor(t)
    mc = _make_mock_model_config(enable_prompt_embeds=False)

    part = {"type": "prompt_embeds", "data": b64}
    messages = [{"role": "assistant", field: [part] if field == "content" else part}]
    with pytest.raises(VLLMValidationError, match=_ENABLE_PROMPT_EMBEDS_ERROR):
        parse_chat_messages(
            messages,
            mc,
            content_format="openai",
        )


@pytest.mark.parametrize("field", ["content", "reasoning"])
def test_parse_chat_messages_rejects_missing_data(field):
    # `data` is marked `Required` on `ChatCompletionContentPartPromptEmbedsParam`;
    # malformed requests without `data` must surface a clear validation error
    # rather than being silently dropped.
    mc = _make_mock_model_config()
    part = {"type": "prompt_embeds"}
    messages = [{"role": "assistant", field: [part] if field == "content" else part}]
    with pytest.raises(VLLMValidationError, match=_PROMPT_EMBEDS_MISSING_DATA_ERROR):
        parse_chat_messages(
            messages,
            mc,
            content_format="openai",
        )


# Reserved placeholder guard: when `enable_prompt_embeds=True` the tokenizer is
# mutated to make `<prompt_embeds>` a single unsplittable token. Any user text
# containing that literal sequence would tokenize to the same sentinel ID and
# be mistaken for a splice point, so we reject it at parse time.
_PLACEHOLDER_ERROR_PATTERN: Final[str] = re.sub(
    r"\\{[^}]*\\}", ".*", re.escape(_RESERVED_PLACEHOLDER_IN_TEXT_ERROR)
)


@pytest.mark.parametrize(
    "content",
    [
        # Case: Top-level string content (wrapped as a single text part).
        f"hello {PROMPT_EMBEDS_PLACEHOLDER_TOKEN} world",
        # Case: List with a typed text part containing the placeholder.
        [{"type": "text", "text": f"leading {PROMPT_EMBEDS_PLACEHOLDER_TOKEN}"}],
        # Case: List with a plain-string part (no wrapping dict).
        [f"raw string {PROMPT_EMBEDS_PLACEHOLDER_TOKEN}"],
    ],
    ids=["top-level-string", "typed-text-part", "plain-string-part"],
)
def test_parse_chat_messages_rejects_placeholder_in_user_text(content):
    mc = _make_mock_model_config()  # enable_prompt_embeds=True by default
    messages = [{"role": "user", "content": content}]
    with pytest.raises(VLLMValidationError, match=_PLACEHOLDER_ERROR_PATTERN):
        parse_chat_messages(messages, mc, content_format="openai")


def test_parse_chat_messages_allows_placeholder_in_text_when_feature_disabled():
    # When `enable_prompt_embeds=False` the tokenizer is never mutated, so the
    # literal `<prompt_embeds>` is just ordinary text and must pass through.
    mc = _make_mock_model_config(enable_prompt_embeds=False)
    messages = [
        {
            "role": "user",
            "content": f"benign mention of {PROMPT_EMBEDS_PLACEHOLDER_TOKEN} here",
        }
    ]
    conv, mm_data, _ = parse_chat_messages(messages, mc, content_format="openai")
    assert mm_data is None or "prompt_embeds" not in mm_data
    # Text reaches the rendered conversation unchanged.
    parts = conv[0]["content"]
    assert isinstance(parts, list)
    texts = [p["text"] for p in parts]
    assert PROMPT_EMBEDS_PLACEHOLDER_TOKEN in "".join(texts)


# Token-stream spec: ints are regular token IDs, tuples `(N,)` expand to
# a placeholder span of length N (creates corresponding `(N, H)` tensor).
# `expected` lists the `(start_idx, length)` pairs that
# `_build_prompt_embeds_positions` should return.
@pytest.mark.parametrize(
    "stream, expected",
    [
        # Case: Single run in the middle.
        ([10, 20, (3,), 30], [(2, 3)]),
        # Case: Single run at the start.
        ([(2,), 10, 20], [(0, 2)]),
        # Case: Single run at the end.
        ([10, 20, (4,)], [(2, 4)]),
        # Case: Two runs with tokens between.
        ([1, (2,), 2, 3, (3,), 4], [(1, 2), (5, 3)]),
        # Case: Adjacent runs (no separating tokens).
        ([(1,), (2,)], [(0, 1), (1, 2)]),
        # Case: Three runs.
        ([5, (2,), 6, (1,), 7, (3,), 8], [(1, 2), (4, 1), (6, 3)]),
    ],
    ids=[
        "single-middle",
        "single-start",
        "single-end",
        "two-runs-separated",
        "two-runs-adjacent",
        "three-runs",
    ],
)
def test_build_positions(tokenizer, stream, expected):
    H = 4
    tid = _ensure_prompt_embeds_placeholder_token(tokenizer)
    tensors: list[torch.Tensor] = []
    token_ids: list[int] = []
    for item in stream:
        if isinstance(item, tuple):
            length = item[0]
            tensors.append(torch.randn(length, H))
            token_ids.extend([tid] * length)
        else:
            token_ids.append(item)
    mm_updates = _build_prompt_embeds_updates(tensors, tid)
    positions = _build_prompt_embeds_positions(token_ids, len(tensors), mm_updates)
    assert positions == expected


def test_build_positions_length_mismatch(tokenizer):
    N1, H1 = 2, 4
    N2, H2 = 3, 4
    tid = _ensure_prompt_embeds_placeholder_token(tokenizer)
    # 2 tensors expected but only a single placeholder run in the token
    # stream (simulating dropping the second one).
    tensors = [torch.randn(N1, H1), torch.randn(N2, H2)]
    token_ids = [1, tid, tid, 2, 3]
    mm_updates = _build_prompt_embeds_updates(tensors, tid)
    # The error constant is a `str.format` template, escape it and turn
    # the `{field}` placeholders into `.*` so it matches any substitution.
    pattern = re.sub(
        r"\\{[^}]*\\}", ".*", re.escape(_PROMPT_EMBEDS_PLACEHOLDER_SPAN_MISMATCH_ERROR)
    )
    with pytest.raises(ValueError, match=pattern):
        _build_prompt_embeds_positions(token_ids, len(tensors), mm_updates)


# ints  = regular token IDs (any value)
# (N,)  = embed span of length N
@pytest.mark.parametrize(
    "stream",
    [
        [10, 20, (3,), 30],
        [(2,), 10, 20],
        [10, 20, (4,)],
        [1, (2,), 2, 3, (3,), 4],
        [(1,), (2,)],
        [5, (2,), 6, (1,), 7, (3,), 8],
    ],
    ids=[
        "single-middle",
        "single-start",
        "single-end",
        "two-spans-separated",
        "two-spans-adjacent",
        "three-spans",
    ],
)
def test_build_mixed_prompt_embeds(stream):
    H = 8
    _PLACEHOLDER = 0  # sentinel for embed positions in token_ids

    tensors: list[torch.Tensor] = []
    token_ids: list[int] = []
    positions: list[tuple[int, int]] = []
    cursor = 0
    for item in stream:
        if isinstance(item, tuple):
            length = item[0]
            tensors.append(torch.randn(length, H))
            positions.append((cursor, length))
            token_ids.extend([_PLACEHOLDER] * length)
            cursor += length
        else:
            token_ids.append(item)
            cursor += 1

    embeds, mask = _build_mixed_prompt_embeds(token_ids, tensors, positions)

    assert embeds.shape == (len(token_ids), H)
    assert len(mask) == len(token_ids)

    # Mask: False exactly at embed positions, True everywhere else.
    expected_mask = torch.ones(len(token_ids), dtype=torch.bool)
    for start, length in positions:
        expected_mask[start : start + length] = False
    assert mask == expected_mask.tolist()

    # Embed rows match input tensors at the right positions.
    for tensor, (start, length) in zip(tensors, positions):
        assert torch.equal(embeds[start : start + length], tensor)

    # Non-embed positions remain zero-filled.
    assert torch.all(embeds[expected_mask] == 0)


# End-to-end tests: each runs both sync and async parse paths via the
# `parse_fn` fixture.


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "system"])
async def test_end_to_end_expand_and_build(tokenizer, parse_fn, role):
    """Full renderer pipeline: parse -> chat template -> expand -> locate
    -> build mixed prompt, across tokenizers, roles, and sync/async."""
    tokenizer.chat_template = _SIMPLE_CHAT_TEMPLATE
    tid = _ensure_prompt_embeds_placeholder_token(tokenizer)

    LEN_A, LEN_B = 3, 2
    t_a = torch.randn(LEN_A, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    t_b = torch.randn(LEN_B, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    NUM_TENSORS = 2

    mc = _make_mock_model_config()

    messages = [
        {
            "role": role,
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "prompt_embeds", "data": _encode_tensor(t_a)},
                {"type": "text", "text": " world "},
                {"type": "prompt_embeds", "data": _encode_tensor(t_b)},
                {"type": "text", "text": "!"},
            ],
        }
    ]

    conv, mm_data, _ = await _maybe_await(
        parse_fn, messages, mc, content_format="openai"
    )
    tensors = list(mm_data["prompt_embeds"])
    assert len(tensors) == NUM_TENSORS

    # Tokenize: each prompt_embeds part becomes 1 placeholder token.
    # `return_dict=False` to get a flat `list[int]` on transformers v5
    # (where the default flipped to True and yields a `BatchEncoding` dict).
    token_ids = tokenizer.apply_chat_template(conv, tokenize=True, return_dict=False)
    assert sum(t == tid for t in token_ids) == NUM_TENSORS

    # Expand, locate, and build.
    mm_updates = _build_prompt_embeds_updates(tensors, tid)
    expanded = _expand_prompt_embeds_placeholders(token_ids, mm_updates)
    assert len(expanded) == len(token_ids) + LEN_A + LEN_B - NUM_TENSORS

    positions = _build_prompt_embeds_positions(expanded, len(tensors), mm_updates)
    assert positions[0][1] == LEN_A
    assert positions[1][1] == LEN_B

    embeds, mask = _build_mixed_prompt_embeds(expanded, tensors, positions)
    assert embeds.shape == (len(expanded), _MOCK_HIDDEN_SIZE)
    assert mask.count(False) == LEN_A + LEN_B
    assert torch.equal(embeds[positions[0][0] : positions[0][0] + LEN_A], t_a)
    assert torch.equal(embeds[positions[1][0] : positions[1][0] + LEN_B], t_b)


@pytest.mark.asyncio
async def test_end_to_end_multi_message_conversation(tokenizer, parse_fn):
    """Full pipeline with prompt_embeds spread across system + user messages,
    verifying ordering and positioning in the final token stream."""
    tokenizer.chat_template = _SIMPLE_CHAT_TEMPLATE
    tid = _ensure_prompt_embeds_placeholder_token(tokenizer)

    LEN_SYS, LEN_USR = 4, 3
    t_sys = torch.randn(LEN_SYS, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    t_usr = torch.randn(LEN_USR, _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE)
    NUM_TENSORS = 2  # t_sys and t_usr.

    mc = _make_mock_model_config()

    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are helpful."},
                {"type": "prompt_embeds", "data": _encode_tensor(t_sys)},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "prompt_embeds", "data": _encode_tensor(t_usr)},
                {"type": "text", "text": "Summarize."},
            ],
        },
    ]

    conv, mm_data, _ = await _maybe_await(
        parse_fn, messages, mc, content_format="openai"
    )
    tensors = list(mm_data["prompt_embeds"])
    assert len(tensors) == NUM_TENSORS

    # Tokenize, expand, locate, and build.
    # `return_dict=False` to get a flat `list[int]` on transformers v5
    # (where the default flipped to True and yields a `BatchEncoding` dict).
    token_ids = tokenizer.apply_chat_template(conv, tokenize=True, return_dict=False)
    mm_updates = _build_prompt_embeds_updates(tensors, tid)
    expanded = _expand_prompt_embeds_placeholders(token_ids, mm_updates)
    positions = _build_prompt_embeds_positions(expanded, len(tensors), mm_updates)

    assert positions[0][1] == LEN_SYS
    assert positions[1][1] == LEN_USR
    # System embed must appear before user embed in the token stream.
    assert positions[0][0] < positions[1][0]

    embeds, mask = _build_mixed_prompt_embeds(expanded, tensors, positions)
    assert embeds.shape == (len(expanded), _MOCK_HIDDEN_SIZE)
    assert mask.count(False) == LEN_SYS + LEN_USR
    assert torch.equal(embeds[positions[0][0] : positions[0][0] + LEN_SYS], t_sys)
    assert torch.equal(embeds[positions[1][0] : positions[1][0] + LEN_USR], t_usr)


def test_truncation_keeps_the_mixed_mask_aligned_with_the_prompt():
    """`prompt_is_token_ids` must be truncated with `prompt_token_ids`.

    The mask is positional: the engine pairs it element-wise with the prompt
    tokens to decide which positions read a real token id and which read a row
    of `prompt_embeds`. Truncating the prompt without truncating the mask
    leaves the two describing different positions, so embed placeholders stop
    being recognised as such.
    """
    hidden_size = 8
    placeholder_token_id = 0
    num_head, embed_len, num_tail = 10, 5, 5

    token_ids = (
        list(range(1, num_head + 1))
        + [placeholder_token_id] * embed_len
        + list(range(1, num_tail + 1))
    )
    tensors = [torch.randn(embed_len, hidden_size)]
    positions = [(num_head, embed_len)]
    embeds, mask = _build_mixed_prompt_embeds(token_ids, tensors, positions)

    prompt: EmbedsPrompt = {
        "prompt_token_ids": token_ids,
        "prompt_embeds": embeds,
        "prompt_is_token_ids": mask,
    }
    keep = 8
    tok_params = TokenizeParams(
        max_total_tokens=100,
        truncate_prompt_tokens=keep,
        truncation_side="left",
    )

    result = tok_params.apply_post_tokenization(None, prompt)

    # Keeping the last 8 of 20 positions starts inside the embed span, so the
    # first 3 surviving positions are embed rows and the rest are real tokens.
    # Comparing contents rather than lengths is what pins the alignment: a
    # mask reduced from the wrong side has the right length and still
    # describes the wrong positions.
    assert result["prompt_is_token_ids"] == [False] * 3 + [True] * num_tail
    assert result["prompt_token_ids"] == token_ids[-keep:]
    assert torch.equal(result["prompt_embeds"], embeds[-keep:])


@pytest.mark.parametrize("side", ["left", "right"])
def test_chat_prompt_embeds_are_trimmed_before_expansion(tokenizer, side):
    mc = _make_mock_model_config()
    mc.renderer_num_workers = 1
    mc.supports_multimodal_inputs = False
    mc.hf_config = SimpleNamespace(model_type="gpt2", use_unified_vision_chunk=False)
    renderer = HfRenderer(
        SimpleNamespace(
            model_config=mc,
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        tokenizer,
    )
    tensor = torch.arange(500 * _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE).reshape(
        500, _MOCK_HIDDEN_SIZE
    )
    prompt = {
        "prompt_token_ids": [1, 0, 2],
        "_deferred_prompt_embeds": ([tensor], 0, None),
    }
    try:
        renderer._expand_deferred_prompt_embeds(
            prompt,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=100,
                truncation_side=side,
            ),
        )
    finally:
        renderer.shutdown()

    assert len(prompt["prompt_token_ids"]) == 100
    assert prompt["prompt_embeds"].shape == (100, _MOCK_HIDDEN_SIZE)
    assert sum(not is_token for is_token in prompt["prompt_is_token_ids"]) == 99
    expected = tensor[:99] if side == "right" else tensor[-99:]
    mask = torch.tensor(prompt["prompt_is_token_ids"])
    assert torch.equal(prompt["prompt_embeds"][~mask], expected)


def test_chat_prompt_embeds_padding_is_applied_after_expansion(tokenizer):
    tokenizer.pad_token = tokenizer.eos_token
    mc = _make_mock_model_config()
    mc.renderer_num_workers = 1
    mc.supports_multimodal_inputs = False
    mc.hf_config = SimpleNamespace(model_type="gpt2", use_unified_vision_chunk=False)
    renderer = HfRenderer(
        SimpleNamespace(
            model_config=mc,
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        tokenizer,
    )
    tensor = torch.arange(120 * _MOCK_HIDDEN_SIZE, dtype=_MOCK_DTYPE).reshape(
        120, _MOCK_HIDDEN_SIZE
    )
    params = TokenizeParams(max_total_tokens=128, pad_prompt_tokens=128)
    prompt = {
        "prompt_token_ids": [1, 0, 2],
        "_deferred_prompt_embeds": ([tensor], 0, None),
    }
    try:
        prompt = renderer._tokenize_singleton_prompt(prompt, params)
        renderer._expand_deferred_prompt_embeds(prompt, params)
    finally:
        renderer.shutdown()

    assert len(prompt["prompt_token_ids"]) == 128
    assert prompt["prompt_is_token_ids"] == [True] + [False] * 120 + [True] * 7
    assert torch.equal(prompt["prompt_embeds"][1:121], tensor)
