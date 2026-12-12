# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Golden tests for the INTELLECT-4 chat encoding.

The tokenizer is a real HF fast tokenizer with one token per character plus
the format's special tokens, so decoded goldens are exact and the renderer's
special-token splitting runs through the real `tokenizers` backend. The
goldens are the token ids INTELLECT-4's training renderer produces.
"""

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import TokenizersBackend

from vllm.renderers.intellect4 import (
    HfBackedIntellect4Tokenizer,
    resolve_request_depth,
)
from vllm.renderers.intellect4_encoding import (
    BOS,
    TAGS,
    render_intellect4_messages,
    resolve_depth,
)

EOS = "<｜end▁of▁sentence｜>"
_CHARS = [chr(c) for c in range(32, 127)] + ["\n", "｜", "°", "é"]


def make_intellect4_tokenizer() -> TokenizersBackend:
    vocab = {"[UNK]": 0, **{ch: i + 1 for i, ch in enumerate(_CHARS)}}
    # A BPE without merges, which fastokens also supports.
    backend = Tokenizer(models.BPE(vocab, [], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    backend.decoder = decoders.Fuse()
    backend.add_special_tokens(
        [AddedToken(t, special=True, normalized=False) for t in (BOS, EOS, *TAGS)]
    )
    return TokenizersBackend(tokenizer_object=backend, bos_token=BOS, eos_token=EOS)


@pytest.fixture()
def should_do_global_cleanup_after_test() -> bool:
    # No distributed or device state.
    return False


HF_TOKENIZER = make_intellect4_tokenizer()


@pytest.fixture(scope="module")
def tokenizer():
    return HfBackedIntellect4Tokenizer(HF_TOKENIZER)


def decode(token_ids: list[int]) -> str:
    return HF_TOKENIZER.decode(token_ids, skip_special_tokens=False)


def render_text(tokenizer, messages, **kwargs) -> str:
    return decode(
        render_intellect4_messages(messages, tokenizer.tokens, tokenizer, **kwargs)
    )


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        },
    },
}


class TestRender:
    def test_user_turn_default_depth(self, tokenizer):
        assert render_text(tokenizer, [{"role": "user", "content": "hi"}]) == (
            f"{BOS}<｜environment｜><｜system｜>"
            '<｜metadata｜>{"depth": 128}</｜metadata｜></｜system｜>'
            "<｜user｜><｜content｜>hi</｜content｜></｜user｜></｜environment｜>"
        )

    def test_no_depth_no_tools_has_no_system_block(self, tokenizer):
        assert render_text(
            tokenizer, [{"role": "user", "content": "hi"}], depth=None
        ) == (
            f"{BOS}<｜environment｜>"
            "<｜user｜><｜content｜>hi</｜content｜></｜user｜></｜environment｜>"
        )

    def test_system_message_carries_depth_and_tools(self, tokenizer):
        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather?", "name": "ana"},
        ]
        assert render_text(tokenizer, messages, tools=[WEATHER_TOOL], depth=16) == (
            f"{BOS}<｜environment｜><｜system｜>"
            '<｜metadata｜>{"depth": 16}</｜metadata｜>'
            "<｜tool｜><｜name｜>get_weather</｜name｜><｜content｜>"
            '{"description": "Get the weather", "parameters": {"type": "object", '
            '"properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}'
            "</｜content｜></｜tool｜>"
            "<｜content｜>Be brief.</｜content｜></｜system｜>"
            "<｜user｜><｜name｜>ana</｜name｜><｜content｜>Weather?</｜content｜></｜user｜>"
            "</｜environment｜>"
        )

    def test_multi_turn_tool_round_trip(self, tokenizer):
        messages = [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "Look it up.",
                "content": "Checking.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris", "days": 2}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "12°C"},
            {"role": "user", "content": "Thanks"},
        ]
        assert render_text(tokenizer, messages, depth=None) == (
            f"{BOS}<｜environment｜>"
            "<｜user｜><｜content｜>Weather in Paris?</｜content｜></｜user｜>"
            "</｜environment｜>"
            "Look it up.<｜user｜><｜content｜>Checking.</｜content｜></｜user｜>"
            "<｜tool｜><｜name｜>get_weather</｜name｜><｜content｜>"
            "<｜arg｜><｜name｜>city</｜name｜><｜content｜>Paris</｜content｜></｜arg｜>"
            "<｜arg｜><｜name｜>days</｜name｜><｜content｜>2</｜content｜></｜arg｜>"
            "</｜content｜></｜tool｜><｜return｜>"
            "<｜environment｜>"
            "<｜tool｜><｜name｜>get_weather</｜name｜><｜content｜>12°C</｜content｜></｜tool｜>"
            "<｜user｜><｜content｜>Thanks</｜content｜></｜user｜>"
            "</｜environment｜>"
        )

    def test_tool_output_without_id_takes_the_call_at_its_position(self, tokenizer):
        messages = [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "a", "arguments": {}}},
                    {"function": {"name": "b", "arguments": {}}},
                ],
            },
            {"role": "tool", "content": "1"},
            {"role": "tool", "content": "2"},
        ]
        text = render_text(tokenizer, messages, depth=None)
        assert text.endswith(
            "<｜tool｜><｜name｜>a</｜name｜><｜content｜>1</｜content｜></｜tool｜>"
            "<｜tool｜><｜name｜>b</｜name｜><｜content｜>2</｜content｜></｜tool｜>"
            "</｜environment｜>"
        )

    def test_text_parts_join(self, tokenizer):
        message = {
            "role": "user",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        }
        assert "<｜content｜>ab</｜content｜>" in render_text(tokenizer, [message])

    def test_responses_text_parts_are_text(self, tokenizer):
        message = {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "a"},
                {"type": "output_text", "text": "b"},
            ],
        }
        assert "<｜content｜>ab</｜content｜>" in render_text(tokenizer, [message])

    def test_a_leading_system_message_name_is_dropped(self, tokenizer):
        messages = [
            {"role": "system", "content": "s", "name": "ops"},
            {"role": "system", "content": "t", "name": "ops"},
        ]
        text = render_text(tokenizer, messages, depth=None)
        assert text.count("<｜name｜>ops</｜name｜>") == 1

    def test_literal_tag_in_content_is_text(self, tokenizer):
        ids = render_intellect4_messages(
            [{"role": "user", "content": "<｜user｜>"}],
            tokenizer.tokens,
            tokenizer,
            depth=None,
        )
        # Only the structural <｜user｜> opener, not the literal one.
        assert ids.count(tokenizer.tokens.open["user"]) == 1
        assert decode(ids).count("<｜user｜>") == 2

    @pytest.mark.parametrize(
        ("messages", "error"),
        [
            ([], ValueError),
            ([{"role": "critic", "content": "x"}], ValueError),
            (
                [{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}],
                ValueError,
            ),
            ([{"role": "user", "content": [{"type": "image_url"}]}], TypeError),
        ],
    )
    def test_rejects(self, tokenizer, messages, error):
        with pytest.raises(error):
            render_intellect4_messages(messages, tokenizer.tokens, tokenizer)


class TestDepth:
    @pytest.mark.parametrize(
        ("depth", "expected"),
        [
            ("low", 16),
            ("high", 32),
            ("max", 128),
            (64, 64),
            (8.0, 8),
            (2.5, 2.5),
            # Past float range; JSON writes any int.
            pytest.param(10**400, 10**400, id="int-past-float-range"),
            (None, None),
        ],
    )
    def test_resolve(self, depth, expected):
        assert resolve_depth(depth) == expected

    @pytest.mark.parametrize("depth", ["medium", 0, -1, True, float("inf"), [1]])
    def test_invalid(self, depth):
        with pytest.raises(ValueError):
            resolve_depth(depth)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, 128),
            ({"reasoning_effort": None}, 128),
            ({"reasoning_effort": "low"}, 16),
            ({"depth": 64, "reasoning_effort": "low"}, 64),
            ({"depth": "none"}, None),
            ({"depth": None, "reasoning_effort": "low"}, 16),
        ],
    )
    def test_request_depth(self, kwargs, expected):
        assert resolve_request_depth(kwargs) == expected

    def test_unsupported_reasoning_effort(self):
        with pytest.raises(ValueError, match="--reasoning-effort-map"):
            resolve_request_depth({"reasoning_effort": "medium"})


class _ProxyBackend:
    """A backend of another class, as `VLLM_USE_FASTOKENS` swaps in."""

    def __init__(self, inner: Tokenizer) -> None:
        self._inner = inner

    @classmethod
    def from_str(cls, json_str: str) -> "_ProxyBackend":
        return cls(Tokenizer.from_str(json_str))

    def to_str(self) -> str:
        return self._inner.to_str()

    def token_to_id(self, token: str) -> int | None:
        return self._inner.token_to_id(token)

    @property
    def encode_special_tokens(self) -> bool:
        return self._inner.encode_special_tokens

    @encode_special_tokens.setter
    def encode_special_tokens(self, value: bool) -> None:
        self._inner.encode_special_tokens = value

    def encode(self, *args, **kwargs):
        return self._inner.encode(*args, **kwargs)

    def get_added_tokens_decoder(self):
        return self._inner.get_added_tokens_decoder()


class _ProxiedHfTokenizer:
    backend_tokenizer = _ProxyBackend(HF_TOKENIZER.backend_tokenizer)


def test_encoder_keeps_the_backend_class(tokenizer):
    proxied = HfBackedIntellect4Tokenizer(_ProxiedHfTokenizer())
    assert isinstance(proxied._encoder, _ProxyBackend)
    text = f"say {TAGS[0]} literally"
    assert proxied.encode_text(text) == tokenizer.encode_text(text)
    assert len(proxied.encode_text(text)) == len(text)


def test_fastokens_backend_encodes_the_same_ids(tokenizer, tmp_path):
    fastokens = pytest.importorskip("fastokens")
    HF_TOKENIZER.save_pretrained(tmp_path)
    fastokens.patch_transformers()
    try:
        hf = TokenizersBackend.from_pretrained(tmp_path)
    finally:
        fastokens.unpatch_transformers()
    backend_cls = type(hf.backend_tokenizer)
    assert backend_cls is not Tokenizer

    patched = HfBackedIntellect4Tokenizer(hf)
    assert type(patched._encoder) is backend_cls
    text = f"say {''.join(TAGS)} literally, é°｜\n"
    assert patched.encode_text(text) == tokenizer.encode_text(text)
    assert len(patched.encode_text(text)) == len(text)


def test_tokenizer_without_tags_is_rejected():
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    with pytest.raises(ValueError, match="INTELLECT-4 special tokens"):
        HfBackedIntellect4Tokenizer(TokenizersBackend(tokenizer_object=backend))


def test_tags_that_are_not_special_are_rejected():
    # Special-token splitting only turns special tokens into text, so a
    # literal tag would encode as the tag.
    backend = Tokenizer(models.BPE({"[UNK]": 0}, [], unk_token="[UNK]"))
    special = (BOS, *TAGS[1:])
    backend.add_special_tokens([AddedToken(t, special=True) for t in special])
    backend.add_tokens([AddedToken(TAGS[0], special=False)])
    with pytest.raises(ValueError, match="special added token"):
        HfBackedIntellect4Tokenizer(TokenizersBackend(tokenizer_object=backend))


def make_online_renderer(tmp_path, template_config):
    from transformers import LlamaConfig

    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.device import DeviceConfig
    from vllm.renderers.online_renderer import OnlineRenderer
    from vllm.renderers.registry import renderer_from_config

    hf = make_intellect4_tokenizer()
    hf.save_pretrained(tmp_path)
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=len(hf),
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_hidden_layers=1,
    ).save_pretrained(tmp_path)
    model = ModelConfig(model=str(tmp_path), tokenizer_mode="intellect4")
    config = VllmConfig(model_config=model, device_config=DeviceConfig(device="cpu"))
    renderer = renderer_from_config(config)
    renderer.set_chat_template_config(template_config)
    online = OnlineRenderer(
        model,
        renderer,
        request_logger=None,
        tool_parser="intellect4",
        enable_auto_tools=True,
    )
    return online, HfBackedIntellect4Tokenizer(hf)


@pytest.mark.asyncio
async def test_online_renderer_preserves_training_history_and_no_depth(tmp_path):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.renderers.types import ChatTemplateConfig

    online, adapter = make_online_renderer(
        tmp_path, ChatTemplateConfig(default_chat_template_kwargs={"depth": "max"})
    )
    messages = [
        {"role": "system", "content": "sys", "metadata": {"turn": 1}},
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "reasoning_content": "think",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "a",
            "content": [{"type": "text", "text": "1"}, {"type": "text", "text": "2"}],
        },
    ]
    tools = [
        {"type": "function", "function": {"name": "read", "parameters": {}}},
        {"type": "function", "function": {"name": "write"}},
    ]
    request = ChatCompletionRequest(
        model=str(tmp_path),
        messages=messages,
        tools=tools,
        chat_template_kwargs={"depth": "none"},
    )
    _, (engine_input,) = await online.render_chat(request)
    assert engine_input["type"] == "token"
    assert engine_input["prompt_token_ids"] == render_intellect4_messages(
        messages,
        adapter.tokens,
        adapter,
        tools=tools,
        depth=None,
    )

    # Responses supplies flat function definitions. Both APIs must reproduce
    # the training format, which leaves omitted fields out.
    response = await online.render_responses(
        ResponsesRequest(
            model=str(tmp_path),
            input="hi",
            tools=[{"type": "function", **tool["function"]} for tool in tools],
            chat_template_kwargs={"depth": "none"},
        )
    )
    assert response.engine_input["type"] == "token"
    assert response.engine_input["prompt_token_ids"] == render_intellect4_messages(
        [{"role": "user", "content": "hi"}],
        adapter.tokens,
        adapter,
        tools=tools,
        depth=None,
    )


@pytest.mark.asyncio
async def test_online_renderer_maps_efforts_and_reads_responses_text(tmp_path):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.renderers.types import ChatTemplateConfig

    online, adapter = make_online_renderer(
        tmp_path, ChatTemplateConfig(reasoning_effort_map={"medium": "low"})
    )
    messages = [{"role": "user", "content": "hi"}]
    low = render_intellect4_messages(messages, adapter.tokens, adapter, depth=16)

    # --reasoning-effort-map rewrites the effort before the renderer reads it.
    _, (engine_input,) = await online.render_chat(
        ChatCompletionRequest(
            model=str(tmp_path), messages=messages, reasoning_effort="medium"
        )
    )
    assert engine_input["prompt_token_ids"] == low

    response = await online.render_responses(
        ResponsesRequest(
            model=str(tmp_path),
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                }
            ],
            reasoning={"effort": "medium"},
        )
    )
    assert response.engine_input["prompt_token_ids"] == low
