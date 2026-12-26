# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for streaming derender (no server).

Covers `_detokenize_delta` correctness (chunked == one-shot) and
`derender_completion_stream` / `derender_chat_stream` logic via a real
tokenizer on a tiny model. The parser path is covered both with a
deterministic stub parser and with the real `HarmonyParser` (skipped
without `openai_harmony`). The HTTP round-trip through the streaming
endpoint is tested in `tests/entrypoints/e2e/scale_out/derender/`.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError
from tokenizers.decoders import DecodeStream

import vllm.renderers.online_derenderer as online_derenderer_module
from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    FunctionCall,
    PerRequestMetrics,
    SpeculativeDecodingMetrics,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionStreamResponse,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.scale_out.derender.serving import ServingDerender
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    DerenderChatRequest,
    DerenderChatStreamRequest,
    DerenderCompletionRequest,
    DerenderCompletionStreamRequest,
    DerenderStreamState,
    GenerateStreamResponse,
    GenerateTokensChoice,
    GenerateTokensResponse,
    GenerateTokensStreamChoice,
    GenerateTokensStreamResponse,
    ParseContext,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.parser import Parser
from vllm.renderers import BaseRenderer
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_derenderer import (
    OnlineDerenderer,
    _decode_params,
    _seed_stream_state,
)
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.types import ChatTemplateConfig
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.detokenizer_utils import convert_ids_list_to_tokens
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.transformers_utils.repo_utils import with_retry
from vllm.utils import random_uuid

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


def _merge_fake_deltas(
    accumulated: DeltaMessage | None, new: DeltaMessage | None
) -> DeltaMessage | None:
    """Fold one token's worth of `_FakeParser` output into a per call
    accumulator, the same way a real parser merges multiple tokens'
    effects into the single `DeltaMessage` it returns per `parse_delta`
    call.
    """
    if new is None:
        return accumulated
    if accumulated is None:
        accumulated = DeltaMessage()

    if new.content:
        accumulated.content = (accumulated.content or "") + new.content
    if new.reasoning:
        accumulated.reasoning = (accumulated.reasoning or "") + new.reasoning

    for tc in new.tool_calls:
        starts_new_call = tc.id is not None or (
            tc.function is not None and tc.function.name is not None
        )
        existing = (
            None
            if starts_new_call
            else next((t for t in accumulated.tool_calls if t.index == tc.index), None)
        )
        if existing is None:
            accumulated.tool_calls.append(tc)
            continue
        if existing.function is None:
            existing.function = DeltaFunctionCall()
        if tc.function is not None and tc.function.arguments:
            existing.function.arguments = (
                existing.function.arguments or ""
            ) + tc.function.arguments

    return accumulated


class _FakeToolParser:
    """Tool parser slot filler so `tool_choice="auto"` keeps tool calls."""

    engine_based_streaming = True

    def __init__(self, tokenizer, tools):
        pass


class _FakeParser(Parser):
    """Deterministic `Parser` stub for unit testing the replay/merge/pin
    mechanics of `OnlineDerenderer._derender_chat_stream_parsed` in
    isolation from any real reasoning/tool parser's markup grammar.

    Processes every id in `delta_token_ids` in order and folds their
    effects into one `DeltaMessage`, like a real parser handling a
    multi-token delta in a single call. Ignores `delta_text`:

    - `TOOL_START` opens a new tool call at index 0 (id + name).
    - `TOOL_ARG` appends one `"a"` to that tool call's arguments.
    - `REASON` emits one `"r"` of reasoning (suppressed when the request
      has `include_reasoning=False`, mirroring the real parsers).
    - `CONTENT` emits one `"c"` of content.
    - An empty `delta_token_ids` with `finished=True` (the finish only
      flush call) emits a `"FLUSH"` content sentinel so tests can confirm
      it happened.
    - Anything else emits nothing.
    """

    tool_parser_cls = _FakeToolParser

    TOOL_START = 9
    TOOL_ARG = 10
    REASON = 11
    CONTENT = 12

    def parse_delta(
        self,
        delta_text,
        delta_token_ids,
        request,
        prompt_token_ids=None,
        *,
        finished,
    ):
        if not delta_token_ids:
            return DeltaMessage(content="FLUSH") if finished else None

        accumulated: DeltaMessage | None = None
        for tok in delta_token_ids:
            accumulated = _merge_fake_deltas(
                accumulated, self._parse_one_token(tok, request)
            )
        return accumulated

    def _parse_one_token(self, tok: int, request) -> DeltaMessage | None:
        if tok == self.TOOL_START:
            return DeltaMessage(
                tool_calls=[
                    DeltaToolCall(
                        id=f"call-{random_uuid()}",
                        type="function",
                        function=DeltaFunctionCall(name="get_weather", arguments=""),
                        index=0,
                    )
                ]
            )
        if tok == self.TOOL_ARG:
            return DeltaMessage(
                tool_calls=[
                    DeltaToolCall(index=0, function=DeltaFunctionCall(arguments="a"))
                ]
            )
        if tok == self.REASON:
            if not request.include_reasoning:
                return None
            return DeltaMessage(reasoning="r")
        if tok == self.CONTENT:
            return DeltaMessage(content="c")
        return None


# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------


def _make_stream_chunk(
    token_ids: list[int],
    index: int = 0,
    finish_reason: str | None = None,
    request_id: str = "test-req",
    usage: dict | None = None,
    metrics: PerRequestMetrics | None = None,
    logprobs: dict | None = None,
    prompt_token_ids: list[int] | None = None,
    stop_reason: int | str | None = None,
) -> GenerateStreamResponse:
    """Build a GenerateStreamResponse SSE chunk."""
    return GenerateTokensStreamResponse(
        request_id=request_id,
        choices=[
            GenerateTokensStreamChoice(
                index=index,
                token_ids=token_ids,
                finish_reason=finish_reason,
                stop_reason=stop_reason,
                logprobs=logprobs,
            )
        ],
        usage=UsageInfo(**usage) if usage else None,
        metrics=metrics,
        prompt_token_ids=prompt_token_ids,
    )


def _generate_logprobs(token_ids: list[int]) -> dict:
    """Per-token `GenerateLogProbs` entries (integer token ids, no token or
    bytes), as sent by the generate worker."""
    return {
        "content": [
            {"token_id": tid, "logprob": -0.5, "rank": 1, "top_logprobs": []}
            for tid in token_ids
        ]
    }


def _make_usage_chunk(
    completion_tokens: int,
    prompt_tokens: int = 0,
    request_id: str = "test-req",
) -> GenerateStreamResponse:
    """Build a usage only final SSE chunk (empty choices)."""
    return GenerateTokensStreamResponse(
        request_id=request_id,
        choices=[],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


# ---------------------------------------------------------------------------
# Unit tests — no running server
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tokenizer():
    """Load the tiny tokenizer used across unit tests."""
    return get_tokenizer(MODEL_NAME)


@pytest.fixture(scope="module")
def derenderer(tokenizer, request):
    """Construct a minimal OnlineDerenderer backed by a stub renderer."""
    renderer = MagicMock(
        chat_template_config=ChatTemplateConfig(), is_mistral_tokenizer=False
    )
    renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(renderer)
    renderer.get_tokenizer.return_value = tokenizer

    executor = ThreadPoolExecutor(max_workers=1)
    request.addfinalizer(executor.shutdown)
    renderer._executor = executor

    model_config = MagicMock()
    model_config.hf_config.model_type = "llama"
    model_config.model = MODEL_NAME

    return OnlineDerenderer(OnlineRenderer(model_config, renderer, request_logger=None))


@pytest.fixture(scope="module")
def parsed_derenderer(tokenizer):
    """OnlineDerenderer with `_FakeParser` wired in as `self.parser`.

    The parser-configured path runs `_derender_chat_stream_parsed` via
    `make_async(..., executor=renderer._executor)`, so
    `renderer._executor` must be a real `ThreadPoolExecutor`.
    `loop.run_in_executor` cannot submit work to a `MagicMock`.
    """
    renderer = MagicMock(
        chat_template_config=ChatTemplateConfig(), is_mistral_tokenizer=False
    )
    renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(renderer)
    renderer.get_tokenizer.return_value = tokenizer
    renderer._executor = ThreadPoolExecutor(max_workers=2)

    model_config = MagicMock()
    model_config.hf_config.model_type = "llama"
    model_config.model = MODEL_NAME

    online_renderer = OnlineRenderer(
        model_config, renderer, request_logger=None, enable_auto_tools=True
    )
    online_renderer.parser = _FakeParser
    return OnlineDerenderer(online_renderer)


def test_non_streaming_derender_initializes_parser_prefix(
    parsed_derenderer, tokenizer, monkeypatch
):
    from unittest.mock import MagicMock

    from vllm.entrypoints.generate.base.protocol import FunctionCall
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    parser = MagicMock()
    parser.parse.return_value = (
        None,
        None,
        [FunctionCall(name="tool", arguments="{}")],
    )
    monkeypatch.setattr(
        parsed_derenderer.online_renderer, "parser", MagicMock(return_value=parser)
    )
    generated_ids = tokenizer.encode("answer", add_special_tokens=False)
    response = GenerateTokensResponse(
        request_id="test",
        prompt_token_ids=[11, 12],
        choices=[
            GenerateTokensChoice(
                index=0,
                token_ids=generated_ids,
                finish_reason="length",
            )
        ],
    )
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "question"}],
        tools=_WEATHER_TOOLS,
    )

    choices, _, _ = parsed_derenderer._derender_chat(response, request)

    parser.set_prompt_token_ids.assert_called_once_with([11, 12])
    assert choices[0].message.tool_calls[0].function.name == "tool"
    assert choices[0].finish_reason == "length"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop", "include_stop_str_in_output", "dropped"),
    [
        ("eos", False, True),
        ("stop_token_id", False, True),
        ("eos", True, False),
    ],
)
async def test_parsed_derender_leaves_out_stop_token_like_engine(
    tokenizer, stop, include_stop_str_in_output, dropped
):
    """A parser keeps special tokens in the decoded text, so the token that
    stopped generation must be dropped the way the engine drops it."""
    eos = tokenizer.eos_token_id
    answer_ids = tokenizer.encode("answer", add_special_tokens=False)
    bang = tokenizer.encode("!", add_special_tokens=False)[-1]
    last_id, stop_reason = {
        "eos": (eos, None),
        "stop_token_id": (bang, bang),
    }[stop]

    parser = MagicMock()
    parser.parse.side_effect = lambda text, *args, **kwargs: (None, text, [])
    parser.parse_delta.side_effect = lambda delta_text, *args, **kwargs: DeltaMessage(
        content=delta_text
    )
    request = _chat_request(include_stop_str_in_output=include_stop_str_in_output)

    with ThreadPoolExecutor(max_workers=1) as executor:
        renderer = MagicMock(
            chat_template_config=ChatTemplateConfig(), is_mistral_tokenizer=False
        )
        renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(
            renderer
        )
        renderer.get_tokenizer.return_value = tokenizer
        renderer.get_eos_token_id.return_value = eos
        renderer._executor = executor
        model_config = MagicMock()
        model_config.hf_config.model_type = "llama"
        model_config.model = MODEL_NAME
        model_config.try_get_generation_config.return_value = {}
        derenderer = OnlineDerenderer(
            OnlineRenderer(model_config, renderer, request_logger=None)
        )
        derenderer.online_renderer.parser = MagicMock(return_value=parser)

        def batch_content(token_ids: list[int], finish_reason: str) -> str:
            choice = GenerateTokensChoice(
                index=0,
                token_ids=token_ids,
                finish_reason=finish_reason,
                stop_reason=stop_reason if finish_reason == "stop" else None,
            )
            response = GenerateTokensResponse(
                request_id="test", prompt_token_ids=[11, 12], choices=[choice]
            )
            content = derenderer._derender_chat(response, request)[0][0].message.content
            assert content is not None
            return content

        # Same decode window and seeding; "length" never drops a token.
        expected = batch_content(
            answer_ids if dropped else answer_ids + [last_id], "length"
        )
        batch = batch_content(answer_ids + [last_id], "stop")
        stream, _ = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                answer_ids + [last_id], finish_reason="stop", stop_reason=stop_reason
            ),
            chat_request=request,
            prompt_token_ids=[11, 12],
        )

    assert batch == expected
    assert stream.choices[0].delta.content == expected


_WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object"}},
    }
]


@pytest.mark.parametrize(
    "tool_choice",
    ["auto", "required", {"type": "function", "function": {"name": "get_weather"}}],
)
def test_derender_text_choices_builds_request_from_parse_context(
    parsed_derenderer, monkeypatch, tool_choice
):
    """Every tool_choice survives the synthetic request validators, the
    history count is seeded and parallel_tool_calls=false keeps one call."""
    parser = MagicMock()
    parser.parse.return_value = (
        None,
        None,
        [
            FunctionCall(name="get_weather", arguments="{}"),
            FunctionCall(name="get_weather", arguments="{}"),
        ],
    )
    monkeypatch.setattr(
        parsed_derenderer.online_renderer, "parser", MagicMock(return_value=parser)
    )
    parse_context = ParseContext.model_validate(
        {
            "tools": _WEATHER_TOOLS,
            "tool_choice": tool_choice,
            "parallel_tool_calls": False,
            "history_tool_call_cnt": 3,
        }
    )
    output = MagicMock(text="raw", token_ids=[1, 2], finish_reason="stop")

    ((message, finish_reason),), _ = parsed_derenderer._derender_text_choices(
        [output], parse_context.to_chat_request(), 3, [11]
    )

    chat_request = parser.parse.call_args.args[1]
    assert chat_request.tool_choice == parse_context.tool_choice
    parser.set_prompt_token_ids.assert_called_once_with([11])
    parser.set_history_tool_call_count.assert_called_once_with(3)
    assert len(message.tool_calls) == 1
    # A forced named tool reports "stop", like coupled chat.
    assert finish_reason == ("stop" if isinstance(tool_choice, dict) else "tool_calls")


@pytest.mark.parametrize("tool_choice", ["none", None])
def test_derender_text_choices_drops_tool_calls_without_tool_choice(
    parsed_derenderer, monkeypatch, tool_choice
):
    """Generate output_mode="derender" drops tool calls a parser returned
    for tool_choice "none" (Harmony ignores it) or null, like coupled chat."""
    parser = MagicMock()
    parser.parse.return_value = (
        None,
        None,
        [FunctionCall(name="get_weather", arguments="{}")],
    )
    monkeypatch.setattr(
        parsed_derenderer.online_renderer, "parser", MagicMock(return_value=parser)
    )
    parse_context = ParseContext.model_validate(
        {"tools": _WEATHER_TOOLS, "tool_choice": tool_choice}
    )
    output = MagicMock(text="raw", token_ids=[1, 2], finish_reason="stop")

    ((message, finish_reason),), _ = parsed_derenderer._derender_text_choices(
        [output], parse_context.to_chat_request(), 0, None
    )

    assert not message.tool_calls
    assert finish_reason == "stop"


class TestDetokenizeDelta:
    """_detokenize_delta: chunked decode must equal one shot decode."""

    def _one_shot(self, tokenizer, token_ids: list[int]) -> str:
        return tokenizer.decode(token_ids, skip_special_tokens=True)

    def _chunked(self, derenderer, tokenizer, chunks: list[list[int]]) -> str:
        state = DerenderStreamState()
        parts: list[str] = []
        for delta in chunks:
            text, state = derenderer._detokenize_delta(
                tokenizer, delta, state, skip_special_tokens=True
            )
            parts.append(text)
        return "".join(parts)

    def test_single_chunk(self, derenderer, tokenizer):
        """All tokens in one chunk == one shot decode."""
        token_ids = tokenizer.encode("Hello world")[:8]
        assert self._chunked(derenderer, tokenizer, [token_ids]) == self._one_shot(
            tokenizer, token_ids
        )

    def test_two_equal_chunks(self, derenderer, tokenizer):
        """Split in half and reassemble == one shot."""
        token_ids = tokenizer.encode("Hello world from streaming derender")[:12]
        mid = len(token_ids) // 2
        chunks = [token_ids[:mid], token_ids[mid:]]
        assert self._chunked(derenderer, tokenizer, chunks) == self._one_shot(
            tokenizer, token_ids
        )

    def test_single_token_per_chunk(self, derenderer, tokenizer):
        """One token per chunk (most granular streaming) == one shot."""
        token_ids = tokenizer.encode("incremental detokenization test")[:10]
        chunks = [[t] for t in token_ids]
        assert self._chunked(derenderer, tokenizer, chunks) == self._one_shot(
            tokenizer, token_ids
        )

    def test_empty_delta_passthrough(self, derenderer, tokenizer):
        """An empty delta (usage only chunk) emits empty string and preserves state."""
        token_ids = tokenizer.encode("Hello")[:4]
        _, state = derenderer._detokenize_delta(
            tokenizer, token_ids, DerenderStreamState(), skip_special_tokens=True
        )
        text, new_state = derenderer._detokenize_delta(
            tokenizer, [], state, skip_special_tokens=True
        )
        assert text == ""
        assert new_state.prev_token_ids == state.prev_token_ids
        assert new_state.prefix_offset == state.prefix_offset
        assert new_state.read_offset == state.read_offset

    def test_multibyte_char_split_across_chunks(self, derenderer, tokenizer):
        """A CJK/emoji char straddling chunk boundaries == one shot.

        Regression test for held back trailing incomplete UTF-8 byte
        sequences being dropped when the rebuild window marks them as
        already read (see #46159).
        """
        token_ids = tokenizer.encode("Hello ✅ world 日本語")[:16]
        chunks = [[t] for t in token_ids]
        assert self._chunked(derenderer, tokenizer, chunks) == self._one_shot(
            tokenizer, token_ids
        )

    def test_state_carries_across_calls(self, derenderer, tokenizer):
        """Decode state threads across calls. Text still matches one shot."""
        t1 = tokenizer.encode("Hello")[:2]
        t2 = tokenizer.encode(" world")[:2]
        state = DerenderStreamState()
        text1, state = derenderer._detokenize_delta(tokenizer, t1, state)
        text2, state = derenderer._detokenize_delta(tokenizer, t2, state)
        assert text1 + text2 == self._one_shot(tokenizer, t1 + t2)
        # Offsets are rebased to the carried tail each chunk
        assert state.prefix_offset == 0

    def test_state_window_stays_bounded(self, derenderer, tokenizer):
        """prev_token_ids must not grow with the number of chunks (bounded transport).

        Guards that the carried decode window is a small constant
        tail, so cumulative `stream_state` transport is O(n) and not O(n^2).
        """
        token_ids = tokenizer.encode(
            "a reasonably long ascii stream of tokens used to exercise the "
            "window bound across many single token chunks so the carried "
            "state cannot grow linearly with the generation length"
        )
        assert len(token_ids) > 32
        state = DerenderStreamState()
        max_window = 0
        for tok in token_ids:
            _, state = derenderer._detokenize_delta(tokenizer, [tok], state)
            max_window = max(max_window, len(state.prev_token_ids))
        # Bounded by a small constant independent of len(token_ids)
        assert max_window <= 32

    def test_truncated_multibyte_char_is_held_back(self, derenderer, tokenizer):
        """Output ending mid-character emits no U+FFFD: batch == stream == engine."""
        emoji_ids = tokenizer.encode("🌈", add_special_tokens=False)
        byte_ids = emoji_ids[-4:]
        assert len(byte_ids) == 4
        output_ids = byte_ids[:-1]

        batch, _ = derenderer._detokenize_delta(
            tokenizer, output_ids, DerenderStreamState()
        )
        streamed = self._chunked(derenderer, tokenizer, [[t] for t in output_ids])
        engine = _decode_stream_expected(tokenizer, [], output_ids)

        assert "�" not in batch
        assert batch == streamed == engine

        full, _ = derenderer._detokenize_delta(
            tokenizer, byte_ids, DerenderStreamState()
        )
        assert full.endswith("🌈")

    @pytest.mark.parametrize(
        ("skip", "spaces", "preserve", "fast", "expected"),
        [
            (True, True, False, True, (True, True)),
            (True, False, False, True, (True, True)),
            (True, False, False, False, (True, False)),
            (False, False, False, True, (False, False)),
            (False, False, True, True, (False, False)),
            (True, False, True, True, (False, False)),
            (True, True, True, True, (False, True)),
            (None, False, False, True, (True, True)),
            (None, False, False, False, (True, False)),
            (None, False, True, True, (False, False)),
        ],
    )
    def test_decode_params_mirror_engine(
        self, monkeypatch, skip, spaces, preserve, fast, expected
    ):
        """Flags match the engine's fast or slow detokenizer for the tokenizer."""
        monkeypatch.setattr(
            online_derenderer_module, "uses_fast_detokenizer", lambda _: fast
        )
        request = CompletionRequest(
            model=MODEL_NAME,
            prompt="x",
            skip_special_tokens=skip,
            spaces_between_special_tokens=spaces,
        )
        assert _decode_params(None, request, preserve_special=preserve) == expected

    def test_decode_params_default_without_request(self, tokenizer):
        assert _decode_params(tokenizer, None) == (True, True)

    @pytest.mark.parametrize(("skip", "expected"), [(None, True), (False, False)])
    def test_decode_params_mistral_parser_follows_request(
        self, tekken_tokenizer, skip, expected
    ):
        """MistralTokenizer keeps parser markers when skipping, so like serving,
        the parser path keeps the request's skip_special_tokens."""
        request = CompletionRequest(
            model=MODEL_NAME, prompt="x", skip_special_tokens=skip
        )
        skip_special, _ = _decode_params(
            tekken_tokenizer, request, preserve_special=True, is_mistral=True
        )
        assert skip_special is expected

    def test_n_independent_streams_same_result(self, derenderer, tokenizer):
        """N parallel streams with the same token sequence give the same text."""
        token_ids = tokenizer.encode("parallel streams")[:8]
        mid = len(token_ids) // 2

        results = []
        for _ in range(3):
            state = DerenderStreamState()
            text, state = derenderer._detokenize_delta(
                tokenizer, token_ids[:mid], state
            )
            text2, _ = derenderer._detokenize_delta(tokenizer, token_ids[mid:], state)
            results.append(text + text2)

        assert len(set(results)) == 1, "All independent streams must produce same text"
        assert results[0] == self._one_shot(tokenizer, token_ids)


# ---------------------------------------------------------------------------
# Prompt seeded detokenization (matches the engine's primed detokenizer)
# ---------------------------------------------------------------------------


def _decode_stream_expected(
    tokenizer, prompt_ids: list[int], output_ids: list[int]
) -> str:
    """Engine-equivalent decode via `DecodeStream`, primed by stepping the
    prompt (`DecodeStream(ids=...)` needs tokenizers >= 0.22)."""
    stream = DecodeStream(skip_special_tokens=True)
    for tid in prompt_ids:
        stream.step(tokenizer.backend_tokenizer, tid)
    return "".join(
        s
        for tid in output_ids
        if (s := stream.step(tokenizer.backend_tokenizer, tid)) is not None
    )


@pytest.fixture(scope="module")
def tekken_tokenizer():
    return with_retry(
        lambda: MistralTokenizer.from_pretrained("mistralai/Pixtral-12B-2409"),
        log_msg="Error loading Tekken tokenizer",
    )


@pytest.fixture(scope="module")
def leading_space_ids(tokenizer):
    """(prompt_ids, output_ids, expected) where seeded and unseeded decode
    differ by the leading space."""
    prompt_ids = tokenizer.encode("[INST] Hi [/INST]", add_special_tokens=False)
    output_ids = tokenizer.encode("Hello there, output", add_special_tokens=False)
    expected = _decode_stream_expected(tokenizer, prompt_ids, output_ids)
    unseeded = tokenizer.decode(output_ids, skip_special_tokens=True)
    assert expected.startswith(" ") and not unseeded.startswith(" "), (
        "fixture no longer reproduces the leading-space divergence; "
        "pick a different prompt/output pair"
    )
    return prompt_ids, output_ids, expected


class TestSeedStreamState:
    """`_seed_stream_state`: pure helper building the initial decode state."""

    def test_seeds_prev_token_ids_from_prompt_tail(self, tokenizer, leading_space_ids):
        prompt_ids, _, _ = leading_space_ids
        state = _seed_stream_state(tokenizer, prompt_ids, skip_special_tokens=True)
        assert state.prev_token_ids
        assert state.read_offset == len(state.prev_token_ids)

    def test_byte_fallback_survives_state_round_trip(
        self, derenderer, tekken_tokenizer
    ):
        """Byte-fallback pieces in the window must survive the JSON transport,
        whether they come from the prompt tail or from a previous chunk."""
        token_ids = tekken_tokenizer.encode("서울은 맑습니다", add_special_tokens=False)
        fallback_ends = [
            i + 1
            for i, token_id in enumerate(token_ids)
            if "�" in tekken_tokenizer.tokenizer.id_to_piece(token_id)
        ]
        assert fallback_ends

        bos_id = tekken_tokenizer.bos_token_id
        for split in [0, fallback_ends[-1]]:
            state = _seed_stream_state(
                tekken_tokenizer,
                [bos_id, *token_ids[:split]],
                skip_special_tokens=True,
            )
            text = ""
            for token_id in token_ids[split:]:
                state = DerenderStreamState.model_validate_json(state.model_dump_json())
                delta, state = derenderer._detokenize_delta(
                    tekken_tokenizer, [token_id], state
                )
                text += delta
            assert text == tekken_tokenizer.decode(token_ids[split:])

    def test_none_prompt_token_ids_returns_empty_state(self, tokenizer):
        assert (
            _seed_stream_state(tokenizer, None, skip_special_tokens=True)
            == DerenderStreamState()
        )

    def test_empty_prompt_token_ids_returns_empty_state(self, tokenizer):
        assert (
            _seed_stream_state(tokenizer, [], skip_special_tokens=True)
            == DerenderStreamState()
        )


class TestPromptSeededLeadingSpace:
    """Every decode entry point keeps the first token's leading space when
    given prompt_token_ids."""

    @pytest.mark.asyncio
    async def test_chat_batch_seeded_via_explicit_prompt_token_ids(
        self, derenderer, leading_space_ids
    ):
        prompt_ids, output_ids, expected = leading_space_ids
        choices, _, _ = await derenderer.derender_chat(
            GenerateTokensResponse(
                request_id="t",
                choices=[
                    GenerateTokensChoice(
                        index=0, token_ids=output_ids, finish_reason="stop"
                    )
                ],
            ),
            prompt_token_ids=prompt_ids,
        )
        assert choices[0].message.content == expected

    @pytest.mark.asyncio
    async def test_chat_batch_seeded_via_generate_response_fallback(
        self, derenderer, leading_space_ids
    ):
        prompt_ids, output_ids, expected = leading_space_ids
        choices, _, _ = await derenderer.derender_chat(
            GenerateTokensResponse(
                request_id="t",
                choices=[
                    GenerateTokensChoice(
                        index=0, token_ids=output_ids, finish_reason="stop"
                    )
                ],
                prompt_token_ids=prompt_ids,
            ),
        )
        assert choices[0].message.content == expected

    @pytest.mark.asyncio
    async def test_chat_batch_explicit_takes_precedence_over_fallback(
        self, derenderer, tokenizer, leading_space_ids
    ):
        prompt_ids, output_ids, expected = leading_space_ids
        wrong_ids = tokenizer.encode("a different prompt", add_special_tokens=False)
        choices, _, _ = await derenderer.derender_chat(
            GenerateTokensResponse(
                request_id="t",
                choices=[
                    GenerateTokensChoice(
                        index=0, token_ids=output_ids, finish_reason="stop"
                    )
                ],
                prompt_token_ids=wrong_ids,
            ),
            prompt_token_ids=prompt_ids,
        )
        assert choices[0].message.content == expected

    @pytest.mark.asyncio
    async def test_chat_batch_without_prompt_context_stays_unseeded(
        self, derenderer, leading_space_ids
    ):
        _, output_ids, _ = leading_space_ids
        choices, _, _ = await derenderer.derender_chat(
            GenerateTokensResponse(
                request_id="t",
                choices=[
                    GenerateTokensChoice(
                        index=0, token_ids=output_ids, finish_reason="stop"
                    )
                ],
            ),
        )
        assert not choices[0].message.content.startswith(" ")

    @pytest.mark.asyncio
    async def test_completion_batch_seeded(self, derenderer, leading_space_ids):
        prompt_ids, output_ids, expected = leading_space_ids
        choices, _, _ = await derenderer.derender_completion(
            [
                GenerateTokensResponse(
                    request_id="t",
                    choices=[
                        GenerateTokensChoice(
                            index=0, token_ids=output_ids, finish_reason="stop"
                        )
                    ],
                )
            ],
            prompt_token_ids=[prompt_ids],
        )
        assert choices[0].text == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("from_generate_chunk", [False, True])
    async def test_chat_stream_first_chunk_seeded(
        self, derenderer, leading_space_ids, from_generate_chunk
    ):
        prompt_ids, output_ids, expected = leading_space_ids
        mid = len(output_ids) // 2

        chunk1, state = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                output_ids[:mid],
                prompt_token_ids=prompt_ids if from_generate_chunk else None,
            ),
            prompt_token_ids=None if from_generate_chunk else prompt_ids,
        )
        # Only needed on the first chunk; the carried state already holds
        # the seeded window from here on.
        chunk2, _ = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(output_ids[mid:], finish_reason="stop"),
            state=state,
        )

        streamed = (chunk1.choices[0].delta.content or "") + (
            chunk2.choices[0].delta.content or ""
        )
        assert streamed == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("from_generate_chunk", [False, True])
    async def test_completion_stream_first_chunk_seeded(
        self, derenderer, leading_space_ids, from_generate_chunk
    ):
        prompt_ids, output_ids, expected = leading_space_ids
        mid = len(output_ids) // 2

        chunk1, state = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                output_ids[:mid],
                prompt_token_ids=prompt_ids if from_generate_chunk else None,
            ),
            prompt_token_ids=None if from_generate_chunk else prompt_ids,
        )
        chunk2, _ = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(output_ids[mid:], finish_reason="stop"),
            state=state,
        )

        assert chunk1.choices[0].text + chunk2.choices[0].text == expected

    @pytest.mark.asyncio
    async def test_parser_path_ephemeral_state_seeded(
        self, parsed_derenderer, monkeypatch, leading_space_ids
    ):
        """The parser path's per-call detok window is seeded too, so
        `parse_delta` sees the same text as coupled serving."""

        class _EchoParser(Parser):
            def parse_delta(
                self,
                delta_text,
                delta_token_ids,
                request,
                prompt_token_ids=None,
                *,
                finished,
            ):
                return DeltaMessage(content=delta_text) if delta_text else None

        monkeypatch.setattr(parsed_derenderer.online_renderer, "parser", _EchoParser)
        prompt_ids, output_ids, expected = leading_space_ids

        chunk, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(output_ids, finish_reason="stop"),
            chat_request=_chat_request(),
            prompt_token_ids=prompt_ids,
        )
        assert chunk.choices[0].delta.content == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream_method",
    ["derender_chat_stream", "derender_completion_stream"],
)
async def test_streaming_detokenization_runs_off_event_loop(
    derenderer, monkeypatch, stream_method
):
    """Streaming detokenization runs on the renderer executor."""
    event_loop_thread_id = threading.get_ident()
    executor_thread_id = derenderer.renderer._executor.submit(
        threading.get_ident
    ).result()

    detokenize_thread_id = None
    original_detokenize = online_derenderer_module.detokenize_incrementally

    def record_detokenize_thread(*args, **kwargs):
        nonlocal detokenize_thread_id
        detokenize_thread_id = threading.get_ident()
        return original_detokenize(*args, **kwargs)

    monkeypatch.setattr(
        online_derenderer_module,
        "detokenize_incrementally",
        record_detokenize_thread,
    )

    await getattr(derenderer, stream_method)(
        model=MODEL_NAME,
        generate_chunk=_make_stream_chunk([10]),
    )

    assert detokenize_thread_id is not None
    assert detokenize_thread_id == executor_thread_id
    assert detokenize_thread_id != event_loop_thread_id


class TestDerenderCompletionStream:
    """derender_completion_stream: streaming output parity with one shot."""

    @pytest.mark.asyncio
    async def test_chunked_equals_oneshot(self, derenderer, tokenizer):
        """Sum of streaming text chunks == one shot tokenizer.decode."""
        token_ids = tokenizer.encode("streaming completion test")[:10]
        mid = len(token_ids) // 2

        state = DerenderStreamState()
        chunk1, state = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids[:mid]),
            state=state,
        )
        chunk2, _ = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids[mid:], finish_reason="stop"),
            state=state,
        )

        streamed_text = chunk1.choices[0].text + chunk2.choices[0].text
        one_shot = tokenizer.decode(token_ids, skip_special_tokens=True)
        assert streamed_text == one_shot

    @pytest.mark.asyncio
    async def test_usage_chunk_passthrough(self, derenderer, tokenizer):
        """Usage only final chunk (empty choices) is passed through correctly."""
        usage_chunk = _make_usage_chunk(completion_tokens=10, prompt_tokens=5)
        chunk, state = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=usage_chunk,
        )
        assert chunk.choices == []
        assert chunk.usage is not None
        assert chunk.usage.completion_tokens == 10
        assert chunk.usage.prompt_tokens == 5

    @pytest.mark.asyncio
    async def test_prompt_tokens_in_usage(self, derenderer, tokenizer):
        """prompt_tokens is correctly forwarded into usage on a usage chunk."""
        token_ids = tokenizer.encode("hello")[:3]
        usage_chunk = _make_usage_chunk(
            completion_tokens=len(token_ids), prompt_tokens=7
        )
        chunk, _ = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=usage_chunk,
            prompt_tokens=7,
        )
        assert chunk.usage is not None
        assert chunk.usage.prompt_tokens == 7

    @pytest.mark.asyncio
    async def test_none_state_initialises_correctly(self, derenderer, tokenizer):
        """Passing state=None (first call) initialises an empty DerenderStreamState."""
        token_ids = tokenizer.encode("hello")[:4]
        chunk, state = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids),
            state=None,
        )
        assert isinstance(state, DerenderStreamState)
        assert chunk.choices[0].text == tokenizer.decode(
            token_ids, skip_special_tokens=True
        )

    @pytest.mark.asyncio
    async def test_skip_special_tokens_threaded(self, derenderer, tokenizer):
        """completion_request.skip_special_tokens is honored (not hardcoded True)."""
        eos = tokenizer.eos_token_id
        if eos is None:
            pytest.skip("tokenizer has no eos token to exercise special stripping")
        token_ids = tokenizer.encode("hi")[:2] + [eos]

        async def _text(skip: bool) -> str:
            req = CompletionRequest(
                model=MODEL_NAME, prompt="x", skip_special_tokens=skip
            )
            chunk, _ = await derenderer.derender_completion_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(token_ids),
                completion_request=req,
            )
            return chunk.choices[0].text

        # skip=False must retain the special token; skip=True must strip it.
        assert await _text(False) != await _text(True)

    @pytest.mark.asyncio
    async def test_finish_reason_forwarded(self, derenderer, tokenizer):
        """finish_reason from the generate chunk reaches the derendered choice."""
        token_ids = tokenizer.encode("done")[:2]
        chunk, _ = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids, finish_reason="length"),
        )
        assert chunk.choices[0].finish_reason == "length"

    @pytest.mark.asyncio
    async def test_stop_reason_forwarded(self, derenderer, tokenizer):
        """stop_reason from the final generate chunk reaches the derendered
        choice, matching what the coupled server reports."""
        token_ids = tokenizer.encode("done")[:2]
        chunk, _ = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                token_ids, finish_reason="stop", stop_reason="\n\n"
            ),
        )
        assert chunk.choices[0].stop_reason == "\n\n"


class TestStreamLogprobs:
    """Streaming derender must carry per-chunk logprobs with token ids
    decoded, matching what the generate streaming path emits."""

    @pytest.mark.asyncio
    async def test_chat_stream_logprobs_resolved_per_chunk(self, derenderer, tokenizer):
        """Each streamed chunk carries logprobs with its token ids decoded."""
        token_ids = tokenizer.encode("hello world")[:6]
        mid = len(token_ids) // 2

        state = None
        for part in (token_ids[:mid], token_ids[mid:]):
            chunk, state = await derenderer.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(
                    part, logprobs=_generate_logprobs(part)
                ),
                state=state,
            )
            logprobs = chunk.choices[0].logprobs
            assert logprobs is not None and logprobs.content is not None
            assert [entry.token for entry in logprobs.content] == (
                convert_ids_list_to_tokens(tokenizer, part)
            )

    @pytest.mark.asyncio
    async def test_chat_stream_logprobs_multibyte_across_chunks(
        self, derenderer, tokenizer
    ):
        """Byte-fallback correction works when a multi-byte character's
        tokens are split across chunks (context carried in stream_state)."""
        token_ids = tokenizer.encode("👍", add_special_tokens=False)
        if len(token_ids) < 2 or "�" not in tokenizer.decode([token_ids[-1]]):
            pytest.skip("Tokenizer does not byte-split this character")

        state = None
        last_chunk = None
        # One token per chunk: every entry after the first needs cross-chunk
        # context to resolve without U+FFFD.
        for tid in token_ids:
            last_chunk, state = await derenderer.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(
                    [tid], logprobs=_generate_logprobs([tid])
                ),
                state=state,
            )

        assert last_chunk is not None
        final_entry = last_chunk.choices[0].logprobs.content[0]
        assert not final_entry.token.endswith("�"), (
            "byte-fallback correction failed across chunk boundary: "
            f"{final_entry.token!r}"
        )

    @pytest.mark.asyncio
    async def test_completion_stream_logprobs_text_offset_absolute(
        self, derenderer, tokenizer
    ):
        """text_offset continues across chunks instead of restarting at 0."""
        token_ids = tokenizer.encode("hello world", add_special_tokens=False)[:6]
        mid = len(token_ids) // 2

        chunk1, state = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                token_ids[:mid], logprobs=_generate_logprobs(token_ids[:mid])
            ),
        )
        chunk2, _ = await derenderer.derender_completion_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                token_ids[mid:], logprobs=_generate_logprobs(token_ids[mid:])
            ),
            state=state,
        )

        logprobs1 = chunk1.choices[0].logprobs
        logprobs2 = chunk2.choices[0].logprobs
        assert logprobs1 is not None and logprobs2 is not None
        assert logprobs1.text_offset[0] == 0
        # Logprob tokens may retain a leading space absent from response text.
        assert logprobs2.text_offset[0] == sum(len(token) for token in logprobs1.tokens)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("skip_special_tokens", [False, True])
    @pytest.mark.parametrize("chunk_size", [1, 2])
    async def test_completion_offsets_include_skipped_special_tokens(
        self, derenderer, tokenizer, skip_special_tokens, chunk_size
    ):
        """Offsets track reported logprob tokens, not filtered response text."""
        token_ids = [
            *tokenizer.encode("hello", add_special_tokens=False),
            tokenizer.eos_token_id,
            *tokenizer.encode(" world", add_special_tokens=False),
        ]
        request = CompletionRequest(
            model=MODEL_NAME,
            prompt="Hi",
            logprobs=1,
            ignore_eos=True,
            skip_special_tokens=skip_special_tokens,
        )
        batch_choices, _, _ = await derenderer.derender_completion(
            [
                GenerateTokensResponse(
                    request_id="test-offset-parity",
                    choices=[
                        GenerateTokensChoice(
                            index=0,
                            token_ids=token_ids,
                            logprobs=_generate_logprobs(token_ids),
                            finish_reason="stop",
                        )
                    ],
                )
            ],
            completion_request=request,
        )
        batch_logprobs = batch_choices[0].logprobs
        assert batch_logprobs is not None
        stream_offsets = []
        state = None
        for start in range(0, len(token_ids), chunk_size):
            ids = token_ids[start : start + chunk_size]
            chunk, state = await derenderer.derender_completion_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(
                    ids, logprobs=_generate_logprobs(ids)
                ),
                state=state,
                completion_request=request,
            )
            logprobs = chunk.choices[0].logprobs
            assert logprobs is not None
            assert len(logprobs.tokens) == len(ids)
            stream_offsets.extend(logprobs.text_offset)
        assert stream_offsets == batch_logprobs.text_offset

    @pytest.mark.asyncio
    async def test_stream_logprob_state_stays_bounded(self, derenderer, tokenizer):
        """Carried logprob context never exceeds the 4-token window."""
        token_ids = tokenizer.encode("the quick brown fox jumps over the lazy dog")
        state = None
        for tid in token_ids:
            _, state = await derenderer.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(
                    [tid], logprobs=_generate_logprobs([tid])
                ),
                state=state,
            )
        assert state is not None
        assert len(state.logprob_context_token_ids) <= 4

    @pytest.mark.asyncio
    async def test_stream_without_logprobs_unchanged(self, derenderer, tokenizer):
        """Chunks without logprobs keep logprobs=None on the output choice."""
        token_ids = tokenizer.encode("hello")[:3]
        chunk, _ = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids),
        )
        assert chunk.choices[0].logprobs is None


class TestDerenderChatStream:
    """derender_chat_stream: plain detok branch (no parser)."""

    @pytest.mark.asyncio
    async def test_role_on_first_chunk_only(self, derenderer, tokenizer):
        """role='assistant' appears in the first chunk, not subsequent ones."""
        token_ids = tokenizer.encode("hello world")[:6]
        mid = len(token_ids) // 2

        state = DerenderStreamState()
        chunk1, state = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids[:mid]),
            state=state,
        )
        chunk2, _ = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids[mid:], finish_reason="stop"),
            state=state,
        )

        assert chunk1.choices[0].delta.role == "assistant"
        assert chunk2.choices[0].delta.role is None

    @pytest.mark.asyncio
    async def test_metrics_passthrough(self, derenderer):
        metrics = PerRequestMetrics(
            speculative_decoding=SpeculativeDecodingMetrics(
                mean_acceptance_length=2.0,
                draft_acceptance_rate=0.5,
                acceptance_histogram=[0, 1],
                num_spec_steps=1,
                num_accepted_draft_tokens=1,
                num_draft_tokens=2,
                num_spec_tokens=1,
                num_verified_draft_tokens=2,
            )
        )
        chunk, _ = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([], metrics=metrics),
            state=DerenderStreamState(),
        )
        assert chunk.metrics == metrics

    @pytest.mark.asyncio
    async def test_chunked_equals_oneshot(self, derenderer, tokenizer):
        """Sum of streaming content deltas == one shot decode."""
        token_ids = tokenizer.encode("streaming chat derender text")[:10]
        mid = len(token_ids) // 2

        state = DerenderStreamState()
        chunk1, state = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids[:mid]),
            state=state,
        )
        chunk2, _ = await derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(token_ids[mid:]),
            state=state,
        )

        streamed = (chunk1.choices[0].delta.content or "") + (
            chunk2.choices[0].delta.content or ""
        )
        one_shot = tokenizer.decode(token_ids, skip_special_tokens=True)
        assert streamed == one_shot

    @pytest.mark.asyncio
    async def test_parser_configured_missing_chat_request_raises(
        self, parsed_derenderer
    ):
        """A parser configured model must never fall through to plain detok
        even when `chat_request` is omitted. If allowed this would leak raw
        reasoning/tool markup into `delta.content`. `ServingDerender`
        pre-checks this too (400 before touching the tokenizer). This pins
        the `OnlineDerenderer` level backstop."""
        with pytest.raises(ValueError, match="chat_request"):
            await parsed_derenderer.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk([_FakeParser.CONTENT]),
                state=None,
                chat_request=None,
            )


def _chat_request(**kwargs):
    kwargs.setdefault("messages", [{"role": "user", "content": "hi"}])
    kwargs.setdefault("model", MODEL_NAME)
    return ChatCompletionRequest(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("derenderer_fixture", ["derenderer", "parsed_derenderer"])
@pytest.mark.parametrize(
    ("add_generation_prompt", "role", "echoed"),
    [(True, "bot", ""), (False, "assistant", "1, 2,")],
)
async def test_stream_role_and_echo_match_chat_completion(
    request, monkeypatch, derenderer_fixture, add_generation_prompt, role, echoed
):
    """Streaming derender sends the role `/v1/chat/completions` would and
    the `echo` text once, at the start of the first chunk's content."""
    dr = request.getfixturevalue(derenderer_fixture)
    monkeypatch.setattr(dr, "response_role", "bot")
    chat_request = _chat_request(
        messages=[
            {"role": "user", "content": "Count to five."},
            {"role": "assistant", "content": "1, 2,"},
        ],
        add_generation_prompt=add_generation_prompt,
        continue_final_message=not add_generation_prompt,
        echo=True,
    )

    async def stream(chat_request: ChatCompletionRequest) -> list[DeltaMessage]:
        deltas = []
        state = None
        for _ in range(2):
            chunk, state = await dr.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk([_FakeParser.CONTENT]),
                state=state,
                chat_request=chat_request,
                prompt_token_ids=[1],
            )
            deltas.append(chunk.choices[0].delta)
        return deltas

    first, second = await stream(chat_request)
    plain_first, plain_second = await stream(
        chat_request.model_copy(update={"echo": False})
    )

    assert (first.role, second.role) == (role, None)
    assert first.content == echoed + (plain_first.content or "") or None
    assert second.content == plain_second.content


@pytest.mark.asyncio
async def test_pooled_replay_completes_split_utf8(tokenizer, request):
    config = ModelConfig(model=MODEL_NAME)
    renderer = HfRenderer(VllmConfig(model_config=config), tokenizer)
    request.addfinalizer(renderer.shutdown)
    dr = OnlineDerenderer(
        config,
        renderer,
        request_logger=None,
        enable_auto_tools=True,
        tool_parser="hermes",
    )
    ids = tokenizer.encode("Hello 🪶", add_special_tokens=False)
    assert tokenizer.decode(ids[:-1]).endswith("\ufffd")
    state = DerenderStreamState(
        output_token_ids=ids[:-1], output_chunk_lens=[1] * (len(ids) - 1)
    )
    chunk, _ = await dr.derender_chat_stream(
        model=MODEL_NAME,
        generate_chunk=_make_stream_chunk(ids[-1:], finish_reason="stop"),
        state=state,
        chat_request=_chat_request(),
    )
    assert chunk.choices[0].delta.content == "🪶"


class TestDerenderChatStreamParsed:
    """derender_chat_stream: parser branch (replay + parse_delta) exercised
    against the deterministic `_FakeParser` so these pin OnlineDerenderer's
    own replay/merge/pin/finish_reason logic independent of any real
    parser's markup grammar (covered separately by the parser_server backed
    integration tests below)."""

    @pytest.mark.asyncio
    async def test_dispatches_and_emits_content(self, parsed_derenderer):
        chunk, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                [_FakeParser.CONTENT], finish_reason="stop"
            ),
            chat_request=_chat_request(),
        )
        assert chunk.choices[0].delta.content == "c"
        assert chunk.choices[0].delta.role == "assistant"
        assert chunk.choices[0].finish_reason == "stop"
        assert state.output_token_ids == [_FakeParser.CONTENT]

    @pytest.mark.asyncio
    async def test_role_sent_once(self, parsed_derenderer):
        chat_request = _chat_request()
        chunk1, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([_FakeParser.CONTENT]),
            chat_request=chat_request,
        )
        chunk2, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                [_FakeParser.CONTENT], finish_reason="stop"
            ),
            state=state,
            chat_request=chat_request,
        )
        assert chunk1.choices[0].delta.role == "assistant"
        assert chunk2.choices[0].delta.role is None

    @pytest.mark.asyncio
    async def test_finish_only_chunk_flushes(self, parsed_derenderer):
        """A finish only chunk (no new tokens) still calls `parse_delta`
        once with `finished=True` to flush buffered state."""
        chat_request = _chat_request()
        _, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([_FakeParser.CONTENT]),
            chat_request=chat_request,
        )
        chunk2, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([], finish_reason="stop"),
            state=state,
            chat_request=chat_request,
        )
        assert chunk2.choices[0].delta.content == "FLUSH"
        assert chunk2.choices[0].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_chunking_invariance(self, parsed_derenderer):
        """1 token per chunk vs a single whole chunk assemble identically.

        Every chunk (live or replayed) is fed to `parse_delta` at its own
        producer granularity (see `_derender_chat_stream_parsed`'s
        docstring). This proves that choice doesn't change the assembled
        output for a well behaved incremental parser. Each call's effects
        fold together the same way regardless of how many tokens land in
        one call vs. many."""
        token_ids = [
            _FakeParser.REASON,
            _FakeParser.REASON,
            _FakeParser.TOOL_START,
            _FakeParser.TOOL_ARG,
            _FakeParser.TOOL_ARG,
            _FakeParser.CONTENT,
        ]
        chat_request = _chat_request(
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice="auto",
            include_reasoning=True,
        )

        async def _assemble(chunks: list[list[int]]) -> dict:
            state = None
            content = ""
            reasoning = ""
            tool_args = ""
            for i, tids in enumerate(chunks):
                finish = "stop" if i == len(chunks) - 1 else None
                chunk, state = await parsed_derenderer.derender_chat_stream(
                    model=MODEL_NAME,
                    generate_chunk=_make_stream_chunk(tids, finish_reason=finish),
                    state=state,
                    chat_request=chat_request,
                )
                delta = chunk.choices[0].delta
                content += delta.content or ""
                reasoning += delta.reasoning or ""
                for tc in delta.tool_calls:
                    if tc.function and tc.function.arguments:
                        tool_args += tc.function.arguments
            return {"content": content, "reasoning": reasoning, "tool_args": tool_args}

        whole = await _assemble([token_ids])
        one_at_a_time = await _assemble([[t] for t in token_ids])

        assert whole == one_at_a_time
        assert whole == {"content": "c", "reasoning": "rr", "tool_args": "aa"}

    @pytest.mark.asyncio
    async def test_replay_preserves_chunk_boundaries(
        self, parsed_derenderer, monkeypatch
    ):
        """A multi-token chunk (e.g. a speculative decoding step) must be
        replayed as one `parse_delta` call, not one per token. Parsers
        with per-call state such as `history_tool_call_cnt` would
        otherwise diverge from standard serving."""

        class _CallCountingParser(_FakeParser):
            """Emits how many `parse_delta` calls it has seen."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.num_calls = 0

            def parse_delta(
                self,
                delta_text,
                delta_token_ids,
                request,
                prompt_token_ids=None,
                *,
                finished,
            ):
                self.num_calls += 1
                return DeltaMessage(content=str(self.num_calls))

        monkeypatch.setattr(
            parsed_derenderer.online_renderer, "parser", _CallCountingParser
        )
        chat_request = _chat_request()

        _, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([_FakeParser.CONTENT] * 3),
            chat_request=chat_request,
        )
        assert state.output_chunk_lens == [3]

        chunk, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                [_FakeParser.CONTENT], finish_reason="stop"
            ),
            state=state,
            chat_request=chat_request,
        )
        assert chunk.choices[0].delta.content == "2"

    @pytest.mark.asyncio
    async def test_tool_call_id_pinned_across_chunks(self, parsed_derenderer):
        """Once an index's ID is recorded in `last_tool_call_ids`, a later
        id bearing delta for that same index is pinned to the recorded
        value rather than a freshly (re-)generated one."""
        chat_request = _chat_request(
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice="auto",
        )
        chunk1, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([_FakeParser.TOOL_START]),
            chat_request=chat_request,
        )
        first_id = chunk1.choices[0].delta.tool_calls[0].id
        assert first_id is not None
        assert state.last_tool_call_ids == [first_id]

        chunk2, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                [_FakeParser.TOOL_START], finish_reason="stop"
            ),
            state=state,
            chat_request=chat_request,
        )
        assert chunk2.choices[0].delta.tool_calls[0].id == first_id
        assert state.last_tool_call_ids == [first_id]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("engine_finish_reason", "expected_finish_reason"),
        [("stop", "tool_calls"), ("length", "length")],
    )
    async def test_finish_reason_rewritten_to_tool_calls(
        self, parsed_derenderer, engine_finish_reason, expected_finish_reason
    ):
        """A streamed tool call is reported as `tool_calls` only at a
        natural stop; a `length` cut must stay visible."""
        chat_request = _chat_request(
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice="auto",
        )
        chunk, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                [_FakeParser.TOOL_START, _FakeParser.TOOL_ARG],
                finish_reason=engine_finish_reason,
            ),
            chat_request=chat_request,
        )
        assert chunk.choices[0].finish_reason == expected_finish_reason

    @pytest.mark.asyncio
    async def test_finish_reason_stop_for_named_tool_choice(self, parsed_derenderer):
        # ChatCompletionRequest's `check_tool_usage` is a mode="before"
        # validator, so it sees the raw value and only accepts "auto",
        # "required" or a dict, never an already built
        # ChatCompletionNamedToolChoiceParam.
        chat_request = _chat_request(
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )
        chunk, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                [_FakeParser.TOOL_START, _FakeParser.TOOL_ARG], finish_reason="stop"
            ),
            chat_request=chat_request,
        )
        assert chunk.choices[0].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_include_reasoning_false_suppresses_reasoning(
        self, parsed_derenderer
    ):
        chat_request = _chat_request(include_reasoning=False, return_token_ids=True)
        chunk, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                [_FakeParser.REASON, _FakeParser.CONTENT], finish_reason="stop"
            ),
            chat_request=chat_request,
        )
        delta = chunk.choices[0].delta
        assert chunk.choices[0].token_ids is None
        assert delta.reasoning is None
        assert delta.content == "c"

    @pytest.mark.asyncio
    async def test_logprobs_attached_to_each_parsed_delta(
        self, parsed_derenderer, tokenizer
    ):
        """A chunk's logprobs ride on whatever delta the parser emits for it
        (reasoning, content or tool call), with token ids decoded, as on
        `/v1/chat/completions`."""
        chunks = [
            [_FakeParser.REASON],
            [_FakeParser.CONTENT],
            [_FakeParser.TOOL_START, _FakeParser.TOOL_ARG],
        ]
        state = None
        seen = []
        for ids in chunks:
            chunk, state = await parsed_derenderer.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(
                    ids, logprobs=_generate_logprobs(ids)
                ),
                state=state,
                chat_request=_chat_request(
                    tools=[{"type": "function", "function": {"name": "get_weather"}}],
                    tool_choice="auto",
                ),
                prompt_token_ids=[1, 2],
            )
            choice = chunk.choices[0]
            assert choice.logprobs is not None and choice.logprobs.content is not None
            assert [e.token for e in choice.logprobs.content] == (
                convert_ids_list_to_tokens(tokenizer, ids)
            )
            seen.append(choice.delta)
        assert seen[0].reasoning == "r"
        assert seen[1].content == "c"
        assert (
            seen[2].tool_calls and seen[2].tool_calls[0].function.name == "get_weather"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("request_kwargs", "expected_candidates"),
        [({"logprobs": True, "top_logprobs": 2}, 2), ({}, 4)],
    )
    async def test_top_logprobs_follow_the_chat_cut(
        self, parsed_derenderer, request_kwargs, expected_candidates
    ):
        """The parsed path trims generate's candidate list to the request's
        `top_logprobs` like the plain path does, and keeps every candidate
        when the request does not ask for logprobs."""
        ids = [_FakeParser.CONTENT]
        logprobs = _generate_logprobs(ids)
        logprobs["content"][0]["top_logprobs"] = [
            {"token_id": tid, "logprob": -float(rank)}
            for rank, tid in enumerate([ids[0], 11, 12, 13])
        ]
        chunk, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(ids, logprobs=logprobs),
            chat_request=_chat_request(**request_kwargs),
            prompt_token_ids=[1, 2],
        )
        content = chunk.choices[0].logprobs.content
        assert len(content) == 1
        assert len(content[0].top_logprobs) == expected_candidates

    @pytest.mark.asyncio
    async def test_logprobs_kept_when_parser_swallows_chunk(
        self, parsed_derenderer, tokenizer
    ):
        """A chunk the parser emits nothing for (buffered markup) still
        carries its logprobs on an empty delta, so no token's logprobs are
        lost. Mirrors the coupled endpoint, which emits a chunk whenever
        logprobs are present even if the delta is empty."""
        swallowed = [_FakeParser.CONTENT + 1]  # unknown to _FakeParser -> None
        chunk, _ = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(
                swallowed, logprobs=_generate_logprobs(swallowed)
            ),
            chat_request=_chat_request(),
            prompt_token_ids=[1, 2],
        )
        choice = chunk.choices[0]
        assert choice.delta.content is None and not choice.delta.tool_calls
        assert [e.token for e in choice.logprobs.content] == (
            convert_ids_list_to_tokens(tokenizer, swallowed)
        )

    @pytest.mark.asyncio
    async def test_include_reasoning_false_drops_logprobs_on_every_chunk(
        self, parsed_derenderer
    ):
        """Hidden reasoning suppresses logprobs on reasoning *and* content
        chunks (decoded logprob tokens would leak the reasoning), the same
        rule `/v1/chat/completions` applies with a parser configured."""
        state = None
        for ids in ([_FakeParser.REASON], [_FakeParser.CONTENT]):
            chunk, state = await parsed_derenderer.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(
                    ids, logprobs=_generate_logprobs(ids)
                ),
                state=state,
                chat_request=_chat_request(include_reasoning=False),
                prompt_token_ids=[1, 2],
            )
            assert chunk.choices[0].logprobs is None
        assert chunk.choices[0].delta.content == "c"

    @pytest.mark.asyncio
    async def test_logprobs_multibyte_across_chunks(self, parsed_derenderer, tokenizer):
        """Byte-fallback correction crosses chunk boundaries on the parser
        path too, via the carried `logprob_context_token_ids`, which starts
        empty like the engine's and never includes the prompt."""
        token_ids = tokenizer.encode("👍", add_special_tokens=False)
        if len(token_ids) < 2 or "�" not in tokenizer.decode([token_ids[-1]]):
            pytest.skip("Tokenizer does not byte-split this character")
        state = None
        last_chunk = None
        for tid in token_ids:
            last_chunk, state = await parsed_derenderer.derender_chat_stream(
                model=MODEL_NAME,
                generate_chunk=_make_stream_chunk(
                    [tid], logprobs=_generate_logprobs([tid])
                ),
                state=state,
                chat_request=_chat_request(),
                prompt_token_ids=[1, 2, 3, 4, 5],
            )
        assert last_chunk is not None and state is not None
        final_entry = last_chunk.choices[0].logprobs.content[0]
        assert not final_entry.token.endswith("�"), final_entry.token
        assert state.logprob_context_token_ids == token_ids[-4:]

    @pytest.mark.asyncio
    async def test_logprob_context_advances_without_logprobs(self, parsed_derenderer):
        """The context tail tracks sampled ids whether or not the chunk
        carries logprobs, so a later chunk that does can still be corrected."""
        ids = [_FakeParser.REASON, _FakeParser.CONTENT, _FakeParser.CONTENT]
        _, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk(ids),
            chat_request=_chat_request(),
            prompt_token_ids=[1, 2],
        )
        assert state.logprob_context_token_ids == ids
        _, state = await parsed_derenderer.derender_chat_stream(
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([], finish_reason="stop"),
            state=state,
            chat_request=_chat_request(),
            prompt_token_ids=[1, 2],
        )
        assert state.logprob_context_token_ids == ids


# ---------------------------------------------------------------------------
# Harmony / GPT-OSS replay — unit, no server
# ---------------------------------------------------------------------------

HARMONY_MODEL = "openai/gpt-oss-20b"
HARMONY_REASONING = "The user wants 2 plus 3."
HARMONY_ANSWER = "The answer is 5."
HARMONY_PROMPT = "<|start|>user<|message|>Add 2 and 3.<|end|><|start|>assistant"
HARMONY_OUTPUT = (
    f"<|channel|>analysis<|message|>{HARMONY_REASONING}<|end|>"
    f"<|start|>assistant<|channel|>final<|message|>{HARMONY_ANSWER}<|return|>"
)


@pytest.fixture(scope="module")
def harmony_encode():
    """Encoder for canned GPT-OSS harmony token sequences."""
    pytest.importorskip("openai_harmony")

    # Pre-caches the o200k_base BPE file that openai-harmony's Rust backend
    # downloads on first use, same as the sibling suite's E2E harmony tests.
    from tests.entrypoints.unit_tests.scale_out.derender.test_derender import (
        _ensure_harmony_vocab,
    )
    from vllm.entrypoints.openai.parser.harmony_utils import get_encoding

    _ensure_harmony_vocab()
    encoding = get_encoding()

    def _encode(harmony_str: str) -> list[int]:
        return encoding.encode(harmony_str, allowed_special="all")

    return _encode


@pytest.fixture(scope="module")
def harmony_tokenizer():
    pytest.importorskip("openai_harmony")
    return get_tokenizer(HARMONY_MODEL)


@pytest.fixture(scope="module")
def harmony_derenderer(harmony_tokenizer):
    """OnlineDerenderer whose parser resolves to the real `HarmonyParser`.

    Same shape as `parsed_derenderer` (mocked renderer, real executor) but
    with a real tokenizer and parser, so the replay path is exercised
    against Harmony's actual channel grammar rather than a stub.
    """
    from vllm.parser.harmony import HarmonyParser

    renderer = MagicMock(
        chat_template_config=ChatTemplateConfig(), is_mistral_tokenizer=False
    )
    renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(renderer)
    renderer.get_tokenizer.return_value = harmony_tokenizer
    renderer._executor = ThreadPoolExecutor(max_workers=2)

    model_config = MagicMock()
    model_config.model = HARMONY_MODEL
    model_config.hf_config.model_type = "gpt_oss"
    model_config.hf_text_config.model_type = "gpt_oss"
    model_config.hf_overrides = None

    online_renderer = OnlineRenderer(
        model_config,
        renderer,
        request_logger=None,
        enable_auto_tools=True,
        tool_parser="openai",
        reasoning_parser="openai_gptoss",
    )
    dr = OnlineDerenderer(online_renderer)
    assert dr.online_renderer.use_harmony
    assert dr.parser is HarmonyParser
    return dr


async def _stream_harmony_deltas(
    derenderer,
    chat_request,
    output_ids: list[int],
    prompt_ids: list[int],
    chunk_size: int,
) -> list[DeltaMessage]:
    """Drive `output_ids` through the parser path in fixed size chunks.

    Returns the per chunk `DeltaMessage`s in order so callers can assert on
    intermediate emissions, not just the assembled result.
    """
    deltas: list[DeltaMessage] = []
    state = None
    for start in range(0, len(output_ids), chunk_size):
        tids = output_ids[start : start + chunk_size]
        is_last = start + chunk_size >= len(output_ids)
        chunk, state = await derenderer.derender_chat_stream(
            model=HARMONY_MODEL,
            generate_chunk=_make_stream_chunk(
                tids, finish_reason="stop" if is_last else None
            ),
            state=state,
            chat_request=chat_request,
            prompt_token_ids=prompt_ids,
        )
        deltas.append(chunk.choices[0].delta)
    return deltas


class TestDerenderChatStreamHarmony:
    """derender_chat_stream: replay + `parse_delta` against real HarmonyParser.

    Skipped where `openai_harmony` is not installed. `prompt_token_ids` is
    threaded through for call shape fidelity only, since HarmonyParser
    derives its state from the output tokens alone.
    """

    @pytest.mark.asyncio
    async def test_reasoning_never_leaks_as_content_midstream(
        self, harmony_derenderer, harmony_encode
    ):
        """Regression guard for the RFC's original replay + diff design.

        `HarmonyParser.parse()` always flushes to EOS. Mid-stream that
        raises `HarmonyError` and the recovery branch re-emits the in
        flight message on the `final` channel, so partial analysis surfaces
        as content. Replay + `parse_delta` must never do that. Driven one
        token per chunk, the finest granularity a client can produce.
        """
        output_ids = harmony_encode(HARMONY_OUTPUT)
        prompt_ids = harmony_encode(HARMONY_PROMPT)
        chat_request = _chat_request(model=HARMONY_MODEL, include_reasoning=True)

        deltas = await _stream_harmony_deltas(
            harmony_derenderer, chat_request, output_ids, prompt_ids, chunk_size=1
        )

        reasoning = ""
        content = ""
        for i, delta in enumerate(deltas):
            reasoning += delta.reasoning or ""
            content += delta.content or ""
            # Any analysis text emitted as content breaks the prefix
            # property, since the two channels share no prefix here.
            assert HARMONY_ANSWER.startswith(content), (
                f"content after chunk {i} is not a prefix of the final "
                f"channel text: {content!r}"
            )
            assert HARMONY_REASONING.startswith(reasoning)
            assert not delta.tool_calls

        assert reasoning == HARMONY_REASONING
        assert content == HARMONY_ANSWER

    @pytest.mark.asyncio
    async def test_stream_matches_batch(self, harmony_derenderer, harmony_encode):
        """Streamed assembly equals one shot `/derender` over the same IDs."""
        output_ids = harmony_encode(HARMONY_OUTPUT)
        prompt_ids = harmony_encode(HARMONY_PROMPT)
        chat_request = _chat_request(model=HARMONY_MODEL, include_reasoning=True)

        deltas = await _stream_harmony_deltas(
            harmony_derenderer, chat_request, output_ids, prompt_ids, chunk_size=3
        )
        reasoning = "".join(d.reasoning or "" for d in deltas)
        content = "".join(d.content or "" for d in deltas)

        batch_choices, _, _ = await harmony_derenderer.derender_chat(
            GenerateTokensResponse(
                request_id="test-harmony-batch",
                choices=[
                    GenerateTokensChoice(
                        index=0, token_ids=output_ids, finish_reason="stop"
                    )
                ],
            ),
            chat_request,
        )
        message = batch_choices[0].message

        assert reasoning == message.reasoning
        assert content == message.content


class TestDerenderStreamStateValidation:
    """DerenderStreamState rejects malformed caller supplied offsets/lengths."""

    def test_negative_prefix_offset_rejected(self):
        with pytest.raises(ValidationError):
            DerenderStreamState(prefix_offset=-1)

    def test_negative_read_offset_rejected(self):
        with pytest.raises(ValidationError):
            DerenderStreamState(read_offset=-1)

    def test_prev_token_ids_over_cap_rejected(self):
        with pytest.raises(ValidationError):
            DerenderStreamState(prev_token_ids=[1] * 1025)

    def test_prev_token_ids_at_cap_accepted(self):
        state = DerenderStreamState(prev_token_ids=[1] * 1024)
        assert len(state.prev_token_ids) == 1024

    def test_output_chunk_lens_mismatch_rejected(self):
        with pytest.raises(ValidationError):
            DerenderStreamState(output_token_ids=[1, 2, 3], output_chunk_lens=[1, 1])

    def test_output_chunk_lens_zero_entry_rejected(self):
        with pytest.raises(ValidationError):
            DerenderStreamState(output_token_ids=[1, 2], output_chunk_lens=[0, 2])

    def test_output_chunk_lens_matching_accepted(self):
        state = DerenderStreamState(
            output_token_ids=[1, 2, 3], output_chunk_lens=[1, 2]
        )
        assert state.output_chunk_lens == [1, 2]


_GEN = {"request_id": "t", "choices": []}
_GEN_BAD = {**_GEN, "prompt_token_ids": [-1]}


@pytest.mark.parametrize(
    "model_cls,payload",
    [
        (DerenderChatRequest, {"generate_response": _GEN, "prompt_token_ids": [-1]}),
        (DerenderChatRequest, {"generate_response": _GEN_BAD}),
        (
            DerenderCompletionRequest,
            {"generate_responses": [_GEN], "prompt_token_ids": [[-1]]},
        ),
        (
            DerenderChatStreamRequest,
            {"stream": True, "generate_chunk": _GEN, "prompt_token_ids": [-1]},
        ),
        (
            DerenderCompletionStreamRequest,
            {"stream": True, "generate_chunk": _GEN_BAD},
        ),
    ],
)
def test_negative_prompt_token_ids_rejected(model_cls, payload):
    """Negative prompt ids would reach convert_ids_to_tokens, so they get a
    400 at parse time like `GenerateRequest.token_ids` does."""
    with pytest.raises(ValidationError, match="prompt_token_ids"):
        model_cls.model_validate(payload)


class TestServingDerenderStreamErrorHandling:
    """Malformed stream_state must surface as 400 and not an unhandled 500."""

    def _make_serving(self, side_effect: Exception):
        models = MagicMock()
        models.is_base_model.return_value = True
        models.model_config = MagicMock()
        models.model_config.max_model_len = 100_000

        online_derenderer = MagicMock()
        online_derenderer.parser = None
        online_derenderer.derender_completion_stream = AsyncMock(
            side_effect=side_effect
        )
        online_derenderer.derender_chat_stream = AsyncMock(side_effect=side_effect)

        return ServingDerender(models=models, online_derenderer=online_derenderer)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc", [KeyError("bad byte"), IndexError("oob")])
    async def test_completion_stream_bad_state_returns_400(self, exc):
        serving = self._make_serving(exc)
        request = DerenderCompletionStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
            stream_state=DerenderStreamState(),
        )
        result = await serving.derender_completion_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc", [KeyError("bad byte"), IndexError("oob")])
    async def test_chat_stream_bad_state_returns_400(self, exc):
        serving = self._make_serving(exc)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
            stream_state=DerenderStreamState(),
        )
        result = await serving.derender_chat_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400


class TestServingDerenderStreamValidation:
    """If checks cannot run in `derender_chat_stream_response`: all must
    reject with 400 before ever calling into `online_derenderer` (i.e.
    before touching the tokenizer)."""

    def _make_serving(self, *, parser_configured: bool, max_model_len: int = 100_000):
        models = MagicMock()
        models.is_base_model.return_value = True
        models.model_config = MagicMock()
        models.model_config.max_model_len = max_model_len

        online_derenderer = MagicMock()
        online_derenderer.parser = MagicMock() if parser_configured else None
        online_derenderer.derender_chat_stream = AsyncMock(
            return_value=(
                ChatCompletionStreamResponse(id="t", model=MODEL_NAME, choices=[]),
                DerenderStreamState(),
            )
        )
        return ServingDerender(models=models, online_derenderer=online_derenderer)

    @pytest.mark.asyncio
    async def test_missing_chat_request_with_parser_rejected(self):
        serving = self._make_serving(parser_configured=True)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
        )
        result = await serving.derender_chat_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
        assert "chat_request" in result.error.message
        serving.online_derenderer.derender_chat_stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_chat_request_without_parser_ok(self):
        serving = self._make_serving(parser_configured=False)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
        )
        result = await serving.derender_chat_stream_response(request)
        assert not isinstance(result, ErrorResponse)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parser_configured", [False, True])
    async def test_chat_stop_strings_rejected(self, parser_configured):
        """A stop string can complete after its start was already streamed,
        so streaming derender rejects stop strings instead of leaking them."""
        serving = self._make_serving(parser_configured=parser_configured)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
            chat_request=_chat_request(stop=["three"]),
            prompt_token_ids=[1],
        )
        result = await serving.derender_chat_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
        assert "output_mode=text" in result.error.message
        serving.online_derenderer.derender_chat_stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_completion_stop_strings_rejected(self):
        serving = self._make_serving(parser_configured=False)
        request = DerenderCompletionStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
            completion_request=CompletionRequest(
                model=MODEL_NAME, prompt="hi", stop="three"
            ),
        )
        result = await serving.derender_completion_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
        assert "output_mode=text" in result.error.message
        serving.online_derenderer.derender_completion_stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_prompt_token_ids_with_parser_rejected(self):
        """A parser configured model must reject a missing prompt_token_ids
        the same way it rejects a missing chat_request. Without it,
        parse_delta cannot tell whether the prompt left reasoning open and
        would misclassify reasoning content as plain content."""
        serving = self._make_serving(parser_configured=True)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
            chat_request=_chat_request(),
        )
        result = await serving.derender_chat_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
        assert "prompt_token_ids" in result.error.message
        serving.online_derenderer.derender_chat_stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_prompt_token_ids_present_with_parser_ok(self):
        serving = self._make_serving(parser_configured=True)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2]),
            chat_request=_chat_request(),
            prompt_token_ids=[1, 2, 3],
        )
        result = await serving.derender_chat_stream_response(request)
        assert not isinstance(result, ErrorResponse)

    @pytest.mark.asyncio
    async def test_oversized_output_token_ids_rejected(self):
        serving = self._make_serving(parser_configured=False, max_model_len=4)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1, 2, 3]),
            stream_state=DerenderStreamState(
                output_token_ids=[1, 2], output_chunk_lens=[2]
            ),
        )
        result = await serving.derender_chat_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
        assert "max_model_len" in result.error.message
        serving.online_derenderer.derender_chat_stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_oversized_prompt_token_ids_rejected(self):
        """prompt_token_ids is caller supplied and otherwise unbounded. A
        parser configured deployment rescans it in full on every chunk
        (is_reasoning_end / adjust_initial_state_from_prompt), so it must be
        bounded the same way output_token_ids is."""
        serving = self._make_serving(parser_configured=True, max_model_len=4)
        request = DerenderChatStreamRequest(
            stream=True,
            model=MODEL_NAME,
            generate_chunk=_make_stream_chunk([1]),
            chat_request=_chat_request(),
            prompt_token_ids=[1, 2, 3, 4, 5],
        )
        result = await serving.derender_chat_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
        assert "max_model_len" in result.error.message
        serving.online_derenderer.derender_chat_stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_too_many_choices_rejected(self):
        """Each streamed chunk contains at most one choice (a single
        DerenderStreamState is threaded through every choice). The check
        could never fire since derender_chat_stream itself rejects anything
        above 1 first."""
        serving = self._make_serving(parser_configured=False)
        two_choices = GenerateTokensStreamResponse(
            request_id="t",
            choices=[
                GenerateTokensStreamChoice(index=i, token_ids=[1]) for i in range(2)
            ],
        )
        request = DerenderChatStreamRequest(
            stream=True, model=MODEL_NAME, generate_chunk=two_choices
        )
        result = await serving.derender_chat_stream_response(request)
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
        assert "at most one choice" in result.error.message
        serving.online_derenderer.derender_chat_stream.assert_not_called()
