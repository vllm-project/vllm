# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import importlib.util
import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pybase64
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import GPT2Config, TokenizersBackend

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs import SingletonPrompt, TokensPrompt
from vllm.multimodal.processing import BaseProcessingInfo, InputProcessingContext
from vllm.renderers import TokenizeParams
from vllm.renderers.cohere import CohereRenderer
from vllm.renderers.deepseek_v4 import DeepseekV4Renderer, DeepseekV41Renderer
from vllm.renderers.deepseek_v32 import DeepseekV32Renderer
from vllm.renderers.hf import HfRenderer, tokenize_prompt
from vllm.renderers.inkling import InklingRenderer
from vllm.renderers.inkling_encoding import (
    OPTIONAL_SPECIAL_TOKENS,
    SPECIAL_TOKEN_SPELLINGS,
)
from vllm.renderers.inputs.preprocess import parse_model_prompt, prompt_to_seq
from vllm.renderers.kimi_k3 import KimiK3Renderer
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.hf import get_cached_tokenizer

MODEL_NAME = "openai-community/gpt2"


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "any"


@dataclass(slots=True)
class MockModelConfig:
    runner_type: str = "generate"
    model: str = MODEL_NAME
    tokenizer: str = MODEL_NAME
    trust_remote_code: bool = False
    tokenizer_revision = None
    tokenizer_mode = "auto"
    hf_config = MockHFConfig()
    hf_text_config = hf_config
    encoder_config: dict[str, Any] | None = None
    enable_prompt_embeds: bool = True
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 1
    renderer_prefix_token_cache_tokens: int = 0
    hidden_size: int = 768
    dtype: torch.dtype = torch.float32
    max_model_len: int = 100

    def get_hidden_size(self) -> int:
        return self.hidden_size

    def get_vocab_size(self) -> int:
        return 100000


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


@dataclass
class DummyTokenizer:
    truncation_side: str = "left"
    max_chars_per_token: int = 1
    # Deliberately outside the range of ids `encode` returns, so a test can
    # tell a pad token apart from a real one.
    pad_token_id: int = 99999

    def __post_init__(self) -> None:
        self._captured_encode_kwargs: dict = {}
        self._captured_text_len: int = 0

    def decode(self, tokens: list[int]):
        return str(tokens)

    def encode(self, text: str, **kwargs):
        self._captured_encode_kwargs = kwargs
        self._captured_text_len = len(text)

        in_length = len(text)
        truncation = kwargs.get("truncation")
        max_length = kwargs.get("max_length")
        if truncation and max_length is not None:
            return list(range(min(in_length, max_length)))

        return list(range(in_length))

    def __call__(self, text: str, **kwargs):
        # BaseRenderer._tokenize_prompt calls the tokenizer via __call__ (to
        # unify the output type), so mirror a real tokenizer's BatchEncoding.
        return {"input_ids": self.encode(text, **kwargs)}


def _cls_sep_tokenizer(*words: str, **kwargs: Any) -> TokenizersBackend:
    """A real HF tokenizer that wraps every prompt in `[CLS] ... [SEP]`.

    `words` are added to the vocab after `a` to `j`.
    """
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}
    vocab |= {
        word: i for i, word in enumerate([*"abcdefghij", *words], start=len(vocab))
    }
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        **kwargs,
    )
    return get_cached_tokenizer(tokenizer)


def _build_renderer(
    model_config: MockModelConfig,
    *,
    truncation_side: str = "left",
    max_chars_per_token: int = 1,
):
    renderer = HfRenderer(
        MockVllmConfig(model_config, parallel_config=MockParallelConfig()),
        tokenizer=(
            None
            if model_config.skip_tokenizer_init
            else DummyTokenizer(
                truncation_side=truncation_side,
                max_chars_per_token=max_chars_per_token,
            )
        ),
    )

    return renderer


def _preprocess_prompt(
    model_config: ModelConfig,
    prompt_or_prompts: SingletonPrompt | bytes | Sequence[SingletonPrompt | bytes],
):
    return [
        (
            prompt
            if isinstance(prompt, bytes)
            else parse_model_prompt(model_config, prompt)
        )
        for prompt in prompt_to_seq(prompt_or_prompts)
    ]


@pytest.fixture
def hf_renderer_config(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import OPTConfig, TokenizersBackend

    from vllm.renderers.inkling_encoding import SPECIAL_TOKEN_SPELLINGS
    from vllm.tokenizers.hf import get_cached_tokenizer

    tokens = ["<unk>", "<bos>", "Hello", "world", "<pad>"]
    tokens.extend(s[0] for s in SPECIAL_TOKEN_SPELLINGS.values())
    vocab = {token: i for i, token in enumerate(tokens)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = get_cached_tokenizer(
        TokenizersBackend(
            tokenizer_object=backend,
            unk_token="<unk>",
            bos_token="<bos>",
            pad_token="<pad>",
            add_bos_token=True,
        )
    )
    OPTConfig(vocab_size=len(vocab)).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="float32", max_model_len=32)
    )
    return config, tokenizer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "renderer_mode",
    ["hf", "deepseek_v32", "deepseek_v4", "deepseek_v41", "kimi_k3", "inkling"],
)
@pytest.mark.parametrize(
    ("truncation_side", "limit", "expected"),
    [
        # Truncation keeps the BOS token that the tokenizer adds, which is not
        # echoed. The `<bos>` spelled in the prompt is text and can be cut.
        ("left", 3, "Hello world"),
        ("right", 3, "<bos> Hello"),
        (None, 3, "<bos> Hello"),
        # Fits exactly: not truncated, so the double space is not decoded away.
        (None, 4, "<bos>  Hello world"),
    ],
)
async def test_native_hf_renderer_truncated_echo(
    hf_renderer_config, renderer_mode, truncation_side, limit, expected
):
    config, tokenizer = hf_renderer_config
    renderer = RENDERER_REGISTRY.load_renderer(renderer_mode, config, tokenizer)
    prompt = "<bos>  Hello world"
    params = TokenizeParams(
        max_total_tokens=32,
        truncate_prompt_tokens=limit,
        truncation_side=truncation_side,
        needs_detokenization=True,
    )
    try:
        (sync,) = renderer.render_cmpl([{"prompt": prompt}], params)
        (asynchronous,) = await renderer.render_cmpl_async([{"prompt": prompt}], params)
        section = slice(-limit, None) if truncation_side == "left" else slice(0, limit)
        for result in (sync, asynchronous):
            assert result["prompt"] == expected
            assert result["prompt_token_ids"] == tokenizer.encode(prompt)[section]
    finally:
        renderer.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("truncate_limit", [None, 8])
async def test_hf_renderer_padding_keeps_cached_text(
    hf_renderer_config, truncate_limit
):
    config, tokenizer = hf_renderer_config
    renderer = HfRenderer(config, tokenizer)
    prompt = "<bos>  Hello world"
    params = TokenizeParams(
        max_total_tokens=32,
        pad_prompt_tokens=8,
        truncate_prompt_tokens=truncate_limit,
        truncation_side="right",
        needs_detokenization=True,
    )
    token_ids = tokenizer.encode(prompt)
    expected_ids = token_ids + [tokenizer.pad_token_id] * (8 - len(token_ids))
    try:
        (sync,) = renderer.render_cmpl([{"prompt": prompt}], params)
        (asynchronous,) = await renderer.render_cmpl_async([{"prompt": prompt}], params)
        for result in (sync, asynchronous):
            assert result["prompt_token_ids"] == expected_ids
            assert result["prompt"] == prompt
    finally:
        renderer.shutdown()


class TestValidatePrompt:
    def test_empty_input(self):
        renderer = _build_renderer(MockModelConfig())

        with pytest.raises(VLLMValidationError, match="at least one prompt"):
            renderer.render_prompts(_preprocess_prompt(renderer.model_config, []))

    def test_invalid_type(self):
        renderer = _build_renderer(MockModelConfig())

        with pytest.raises(TypeError, match="should be a list of integers"):
            renderer.render_prompts(
                _preprocess_prompt(renderer.model_config, [[1, 2], ["foo", "bar"]])
            )


class TestRenderPrompt:
    def test_tokens_input(self):
        renderer = _build_renderer(MockModelConfig())

        tokens = [101, 7592, 2088]
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, tokens)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100),
        )

        assert len(results) == 1
        assert results[0]["prompt_token_ids"] == tokens

    def test_token_list_input(self):
        renderer = _build_renderer(MockModelConfig())

        token_lists = [[101, 7592, 2088], [102, 1234, 5678, 9012], [103, 4567]]
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, token_lists)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100),
        )

        assert len(results) == 3
        assert results[0]["prompt_token_ids"] == [101, 7592, 2088]
        assert results[1]["prompt_token_ids"] == [102, 1234, 5678, 9012]
        assert results[2]["prompt_token_ids"] == [103, 4567]

    @pytest.mark.parametrize("needs_detokenization", [False, True])
    def test_text_input(self, needs_detokenization):
        renderer = _build_renderer(MockModelConfig())

        text_input = "x" * 10
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, text_input)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100, needs_detokenization=needs_detokenization
            ),
        )

        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 10
        assert results[0]["prompt"] == text_input

    def test_text_list_input(self):
        renderer = _build_renderer(MockModelConfig())

        text_list_input = ["x" * 10, "x" * 12, "x" * 14]
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, text_list_input)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100),
        )

        assert len(results) == 3
        for text_input, result in zip(text_list_input, results):
            assert len(result["prompt_token_ids"]) == len(text_input)

    def test_zero_truncation(self):
        renderer = _build_renderer(MockModelConfig())

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 200)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, truncate_prompt_tokens=0),
        )

        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 0

    def test_pos_truncation(self):
        renderer = _build_renderer(MockModelConfig())

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 200)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, truncate_prompt_tokens=50),
        )

        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 50

    def test_neg_truncation(self):
        renderer = _build_renderer(MockModelConfig())

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 200)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, truncate_prompt_tokens=-1),
        )

        assert len(results) == 1
        # max_output_tokens defaults to 0, so there is no output budget to
        # reserve and -1 truncates to the full max_total_tokens.
        assert len(results[0]["prompt_token_ids"]) == 100  # max_total_tokens

    def test_truncation_left(self):
        renderer = _build_renderer(MockModelConfig(), truncation_side="left")

        long_tokens = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]  # 10 tokens
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, long_tokens)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, truncate_prompt_tokens=5),
        )

        assert len(results) == 1
        # Should keep the last 5 tokens: [105, 106, 107, 108, 109]
        assert results[0]["prompt_token_ids"] == [105, 106, 107, 108, 109]

    def test_truncation_right(self):
        renderer = _build_renderer(MockModelConfig(), truncation_side="right")

        long_tokens = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]  # 10 tokens
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, long_tokens)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, truncate_prompt_tokens=5),
        )

        assert len(results) == 1
        # Should keep the first 5 tokens: [100, 101, 102, 103, 104]
        assert results[0]["prompt_token_ids"] == [100, 101, 102, 103, 104]

    def test_text_max_length_exceeded_obvious(self):
        renderer = _build_renderer(MockModelConfig(), max_chars_per_token=1)

        # Exceeds max_total_tokens and max_total_tokens * VLLM_MAX_CHARS_PER_TOKEN
        long_tokens = "x" * 150
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, long_tokens)
        )

        with pytest.raises(
            VLLMValidationError,
            match="maximum context length is",
        ):
            renderer.tokenize_prompts(
                prompts,
                TokenizeParams(max_total_tokens=100),
            )

        # Should not even attempt tokenization
        assert renderer.tokenizer._captured_encode_kwargs == {}

    def test_text_max_length_exceeded_nonobvious(self):
        renderer = _build_renderer(MockModelConfig(), max_chars_per_token=2)

        # Exceeds max_total_tokens but not max_total_tokens * VLLM_MAX_CHARS_PER_TOKEN
        long_tokens = "x" * 150
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, long_tokens)
        )

        with pytest.raises(
            VLLMValidationError,
            match="maximum context length is",
        ):
            renderer.tokenize_prompts(
                prompts,
                TokenizeParams(max_total_tokens=100),
            )

        # Should only tokenize the first max_total_tokens + 1 tokens
        assert renderer.tokenizer._captured_encode_kwargs["truncation"] is True
        assert renderer.tokenizer._captured_encode_kwargs["max_length"] == 101

    def test_token_max_length_exceeded(self):
        renderer = _build_renderer(MockModelConfig())

        long_tokens = list(range(150))  # Exceeds max_total_tokens=100
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, long_tokens)
        )

        with pytest.raises(
            VLLMValidationError,
            match="maximum context length is",
        ):
            renderer.tokenize_prompts(
                prompts,
                TokenizeParams(max_total_tokens=100, truncate_prompt_tokens=None),
            )

    def test_no_tokenizer_for_text(self):
        renderer = _build_renderer(MockModelConfig(skip_tokenizer_init=True))

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "Hello world")
        )

        with pytest.raises(ValueError, match="`skip_tokenizer_init=True`"):
            renderer.tokenize_prompts(
                prompts,
                TokenizeParams(max_total_tokens=100),
            )

    def test_tokens_input_with_needs_detokenization(self):
        renderer = _build_renderer(MockModelConfig())

        tokens = [1, 2, 3, 4]
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, tokens)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                needs_detokenization=True,
            ),
        )

        assert len(results) == 1
        assert results[0]["prompt_token_ids"] == tokens
        assert results[0]["prompt"] == "[1, 2, 3, 4]"

    @pytest.mark.parametrize(
        ("truncation_side", "expected"),
        [("left", [6, 7, 8, 9]), ("right", [0, 1, 2, 3])],
    )
    @pytest.mark.parametrize("prompt", ["abcdefghij", list(range(10))])
    def test_detokenization_matches_truncated_tokens(
        self, prompt, truncation_side, expected
    ):
        """Echoed prompt text must match the truncated tokens sent to the engine."""
        renderer = _build_renderer(MockModelConfig())
        params = TokenizeParams(
            max_total_tokens=100,
            truncate_prompt_tokens=4,
            truncation_side=truncation_side,
            needs_detokenization=True,
        )

        def render():
            return renderer.render_prompts(
                _preprocess_prompt(renderer.model_config, prompt)
            )

        results = renderer.tokenize_prompts(render(), params)
        async_results = asyncio.run(renderer.tokenize_prompts_async(render(), params))

        for result in (*results, *async_results):
            assert result["prompt_token_ids"] == expected
            assert result["prompt"] == str(expected)

    def test_explicit_side_tokenizer_unbounded(self):
        renderer = _build_renderer(MockModelConfig())

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 500)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=4,
                truncation_side="left",
            ),
        )

        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 4

        kwargs = renderer.tokenizer._captured_encode_kwargs
        assert kwargs["truncation"] is False

    def test_explicit_side_left_text(self):
        renderer = _build_renderer(MockModelConfig())

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 50)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=5,
                truncation_side="left",
            ),
        )

        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 5
        assert results[0]["prompt_token_ids"] == list(range(45, 50))

    def test_explicit_side_right_text(self):
        renderer = _build_renderer(MockModelConfig())

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 50)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=5,
                truncation_side="right",
            ),
        )

        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 5
        assert results[0]["prompt_token_ids"] == list(range(5))

    @pytest.mark.parametrize("truncation_side", ["left", "right"])
    @pytest.mark.parametrize(
        "renderer_cls",
        [
            HfRenderer,
            pytest.param(
                CohereRenderer,
                marks=pytest.mark.skipif(
                    importlib.util.find_spec("cohere_melody") is None,
                    reason="cohere_melody is not installed",
                ),
            ),
            DeepseekV32Renderer,
            DeepseekV4Renderer,
            DeepseekV41Renderer,
            InklingRenderer,
            KimiK3Renderer,
        ],
        ids=lambda cls: cls.__name__,
    )
    def test_explicit_side_keeps_special_tokens(self, renderer_cls, truncation_side):
        """Truncating from an explicit side must keep the tokens that the
        tokenizer adds, as the tokenizer's own truncation does."""
        # Inkling looks up its framing tokens in the vocab when it is built.
        inkling_tokens = [
            spellings[0]
            for token, spellings in SPECIAL_TOKEN_SPELLINGS.items()
            if token not in OPTIONAL_SPECIAL_TOKENS
        ]
        renderer = renderer_cls(
            MockVllmConfig(MockModelConfig(), parallel_config=MockParallelConfig()),
            tokenizer=_cls_sep_tokenizer(*inkling_tokens),
        )
        text = "a b c d e f g h i j"

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, text)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=5,
                truncation_side=truncation_side,
                return_token_offsets=True,
            ),
        )

        expected = _cls_sep_tokenizer(truncation_side=truncation_side)(
            text, truncation=True, max_length=5, return_offsets_mapping=True
        )
        # `.get`, as the result is typed as any `TokPrompt` and not every
        # member of that union has these keys.
        assert results[0].get("prompt_token_ids") == expected["input_ids"]
        if renderer._can_produce_offsets():
            assert results[0].get("prompt_token_offsets") == expected["offset_mapping"]

    @pytest.mark.parametrize(
        ("truncate_prompt_tokens", "truncation_side", "expected"),
        [
            # Room for `[CLS]` (1) and `[SEP]` (2) only: no text is left.
            (2, "left", [1, 2]),
            (2, "right", [1, 2]),
            # Less room than the special tokens need: the plain slice applies.
            (1, "left", [2]),
            (1, "right", [1]),
        ],
    )
    def test_explicit_side_special_tokens_at_the_limit(
        self, truncate_prompt_tokens, truncation_side, expected
    ):
        """When the limit only fits the tokens that the tokenizer added, they
        stay and no text does; when it can't fit them, the prompt is sliced."""
        renderer = HfRenderer(
            MockVllmConfig(MockModelConfig(), parallel_config=MockParallelConfig()),
            tokenizer=_cls_sep_tokenizer(),
        )

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "a b c d e f g h i j")
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=truncate_prompt_tokens,
                truncation_side=truncation_side,
            ),
        )

        assert results[0].get("prompt_token_ids") == expected

    @pytest.mark.parametrize(
        ("add_special_tokens", "needs_detokenization", "wants_mask"),
        [(True, False, True), (False, True, True), (False, False, False)],
    )
    def test_explicit_side_requests_mask_only_when_used(
        self, add_special_tokens, needs_detokenization, wants_mask
    ):
        """The mask serves the tokens that the tokenizer adds and the echo.
        With neither, as on the default chat path, it isn't requested."""
        params = TokenizeParams(
            max_total_tokens=100,
            truncate_prompt_tokens=3,
            truncation_side="left",
            add_special_tokens=add_special_tokens,
            needs_detokenization=needs_detokenization,
        )

        tokenized = tokenize_prompt(_cls_sep_tokenizer(), {"prompt": "a b c d"}, params)

        assert ("prompt_special_tokens_mask" in tokenized) is wants_mask

    def test_padding_with_left_truncation_keeps_the_prompt(self):
        """Padding must not be truncated away.

        `padding` and `truncate_prompt_tokens`/`truncation_side` are all
        settable on one pooling request. Padding to the full input length
        before truncating from the left leaves a prompt made entirely of pad
        tokens, and the request still succeeds -- so the model embeds nothing
        but padding.
        """
        renderer = _build_renderer(MockModelConfig())
        pad_id = renderer.tokenizer.pad_token_id

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 50)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                pad_prompt_tokens=-1,
                truncate_prompt_tokens=5,
                truncation_side="left",
            ),
        )

        assert len(results) == 1
        token_ids = results[0]["prompt_token_ids"]

        # The sentinel: on a padding-first pipeline every surviving id is a
        # pad token, so the prompt reaches the model with no content at all.
        assert set(token_ids) != {pad_id}

        # Transformers semantics: truncate to 5, then pad out to the full
        # input length.
        assert token_ids[:5] == list(range(45, 50))
        assert token_ids[5:] == [pad_id] * 95

    def test_padding_without_truncation_is_unchanged(self):
        renderer = _build_renderer(MockModelConfig())
        pad_id = renderer.tokenizer.pad_token_id

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 50)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, pad_prompt_tokens=-1),
        )

        assert len(results) == 1
        assert results[0]["prompt_token_ids"] == list(range(50)) + [pad_id] * 50

    def test_explicit_side_text_pretokenization_guard(self):
        renderer = _build_renderer(MockModelConfig(), max_chars_per_token=1)

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 500)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=4,
                truncation_side="left",
            ),
        )

        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 4

        assert renderer.tokenizer._captured_text_len <= 100


class TestMaxTokensNotReservation:
    """Regression tests for GitHub issue #42474.

    `max_tokens` must be treated as an upper bound on generation length, not
    as a hard reservation that is subtracted from the available input space.
    """

    def test_large_max_tokens_does_not_eat_prompt_budget(self):
        """Prompt fits in context even when max_tokens is large."""
        renderer = _build_renderer(MockModelConfig())

        # 50-token prompt with a 100-token context window and max_tokens=60.
        # Before the fix: max_input_tokens = 100 - 60 = 40 → 50 > 40 → error.
        # After the fix:  max_input_tokens = 100            → 50 ≤ 100 → OK.
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 50)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, max_output_tokens=60),
        )
        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 50

    def test_max_tokens_zero_still_rejects_oversized_prompt(self):
        """Genuine prompt overflow is still caught regardless of max_tokens."""
        renderer = _build_renderer(MockModelConfig())

        # 150-token prompt with 100-token context → should still fail.
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 150)
        )
        with pytest.raises(VLLMValidationError, match="maximum context length"):
            renderer.tokenize_prompts(
                prompts,
                TokenizeParams(max_total_tokens=100, max_output_tokens=0),
            )

    @pytest.mark.parametrize(
        "max_output_tokens,expected_length", [(None, 99), (0, 100), (40, 99)]
    )
    def test_auto_truncation_reserves_space_only_for_generation(
        self, max_output_tokens, expected_length
    ):
        """Generation needs one output token; pooling can use the full context."""
        renderer = _build_renderer(MockModelConfig())

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 200)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                max_output_tokens=max_output_tokens,
                truncate_prompt_tokens=-1,
            ),
        )
        assert len(results[0]["prompt_token_ids"]) == expected_length

    @pytest.mark.parametrize("request_cls", [ChatCompletionRequest, ResponsesRequest])
    @pytest.mark.parametrize("token_prompt", [False, True])
    def test_auto_truncation_leaves_room_without_output_limit(
        self, request_cls, token_prompt
    ):
        """Omitting an output limit must not make automatic truncation fail."""
        model_config = MockModelConfig(max_model_len=100)
        renderer = _build_renderer(model_config)
        if request_cls is ChatCompletionRequest:
            request = request_cls(
                messages=[{"role": "user", "content": "hi"}],
                truncate_prompt_tokens=-1,
            )
        else:
            request = request_cls(input="hi", truncation="auto")
        prompt = list(range(200)) if token_prompt else "x" * 200
        prompts = renderer.render_prompts(_preprocess_prompt(model_config, prompt))
        results = renderer.tokenize_prompts(
            prompts, request.build_tok_params(model_config)
        )
        assert len(results[0]["prompt_token_ids"]) == 99

    @pytest.mark.parametrize(
        "get_default_tok_params",
        [
            lambda renderer: renderer.default_cmpl_tok_params,
            lambda renderer: renderer.default_chat_tok_params,
            lambda renderer: (
                BaseProcessingInfo(
                    InputProcessingContext(renderer.model_config, renderer.tokenizer)
                ).default_tok_params
            ),
        ],
        ids=["cmpl", "chat", "multimodal"],
    )
    @pytest.mark.parametrize(
        "runner_type,tokenization_kwargs,expected_length",
        [
            ("generate", {"truncate_prompt_tokens": -1}, 99),
            ("generate", {"truncation": True}, 99),
            ("generate", {"truncation": True, "max_length": None}, 99),
            ("generate", {"truncation": True, "max_length": 50}, 50),
            ("pooling", {"truncate_prompt_tokens": -1}, 100),
            ("pooling", {"truncation": True}, 100),
        ],
    )
    def test_default_auto_truncation_reserves_space_only_for_generation(
        self, get_default_tok_params, runner_type, tokenization_kwargs, expected_length
    ):
        """Offline `tokenization_kwargs` leave a generate runner one output token."""
        model_config = MockModelConfig(runner_type=runner_type)
        renderer = _build_renderer(model_config)
        tok_params = get_default_tok_params(renderer).with_kwargs(**tokenization_kwargs)

        prompts = renderer.render_prompts(_preprocess_prompt(model_config, "x" * 200))
        results = renderer.tokenize_prompts(prompts, tok_params)
        assert len(results[0]["prompt_token_ids"]) == expected_length

    def test_negative_pad_uses_max_total(self):
        """pad_prompt_tokens=-1 pads to max_total_tokens, not max_input."""
        renderer = _build_renderer(MockModelConfig())
        pad_id = renderer.tokenizer.pad_token_id

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 30)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                max_output_tokens=40,
                pad_prompt_tokens=-1,
            ),
        )
        # -1 should map to max_total_tokens (100), not max_total - max_output (60).
        assert results[0]["prompt_token_ids"] == list(range(30)) + [pad_id] * 70

    def test_max_tokens_exceeds_context_is_still_clamped_by_api(self):
        """Renderer allows the prompt; API layer clamps max_tokens later."""
        renderer = _build_renderer(MockModelConfig())

        # Simulates the reported scenario: max_tokens > context - prompt_length.
        # Renderer should accept the 40-token prompt; get_max_tokens() clamps
        # sampling max_tokens to 60 at the entrypoint layer.
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * 40)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100, max_output_tokens=80),
        )
        assert len(results) == 1
        assert len(results[0]["prompt_token_ids"]) == 40

    def test_with_kwargs_preserves_output_budget(self):
        """with_kwargs without an explicit max_length keeps the output budget.

        Under the old semantics `with_kwargs()` recomputed
        `max_output_tokens = max_total - max_input`, which (after this fix)
        would have silently reset a real output budget to zero.
        """
        tok_params = TokenizeParams(max_total_tokens=100, max_output_tokens=60)
        chained = tok_params.with_kwargs(truncation_side="left")

        assert chained.max_output_tokens == 60
        assert chained.max_input_tokens == 100

    def test_with_kwargs_explicit_max_length_sets_budget(self):
        """An explicit max_length still re-derives the output budget."""
        tok_params = TokenizeParams(max_total_tokens=100, max_output_tokens=60)
        chained = tok_params.with_kwargs(max_length=80)

        assert chained.max_output_tokens == 20
        assert chained.max_input_tokens == 100

    @pytest.mark.parametrize(
        (
            "base_kwargs",
            "override_kwarg",
            "expected_attr",
            "prompt_len",
            "expected_len",
        ),
        [
            (
                {"pad_prompt_tokens": 50},
                {"padding": False},
                "pad_prompt_tokens",
                30,
                30,
            ),
            (
                {"pad_prompt_tokens": 50},
                {"padding": "do_not_pad"},
                "pad_prompt_tokens",
                30,
                30,
            ),
            (
                {"truncate_prompt_tokens": 50},
                {"truncation": False},
                "truncate_prompt_tokens",
                55,
                55,
            ),
            (
                {"truncate_prompt_tokens": 50},
                {"truncation": "do_not_truncate"},
                "truncate_prompt_tokens",
                55,
                55,
            ),
        ],
        ids=["padding-false", "padding-do-not-pad", "trunc-false", "trunc-do-not"],
    )
    def test_with_kwargs_disables_padding_and_truncation(
        self,
        base_kwargs,
        override_kwarg,
        expected_attr,
        prompt_len,
        expected_len,
        caplog_vllm,
    ):
        """Passing False disables inherited padding and truncation."""
        tok_params = TokenizeParams(
            max_total_tokens=100, max_output_tokens=40, **base_kwargs
        )
        with caplog_vllm.at_level("WARNING", logger="vllm.renderers.params"):
            chained = tok_params.with_kwargs(**override_kwarg)

        assert getattr(chained, expected_attr) is None
        assert not caplog_vllm.records

        renderer = _build_renderer(MockModelConfig())
        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, "x" * prompt_len)
        )
        baseline_results = renderer.tokenize_prompts(prompts, tok_params)
        assert len(baseline_results[0]["prompt_token_ids"]) == 50

        results = renderer.tokenize_prompts(prompts, chained)
        assert len(results[0]["prompt_token_ids"]) == expected_len

    @pytest.mark.parametrize(
        ("base_kwargs", "override_kwarg", "preserved_attr", "expected_val"),
        [
            ({"pad_prompt_tokens": 50}, {"padding": 0}, "pad_prompt_tokens", 50),
            ({"pad_prompt_tokens": 50}, {"padding": 1}, "pad_prompt_tokens", 50),
            (
                {"truncate_prompt_tokens": 50},
                {"truncation": 0},
                "truncate_prompt_tokens",
                50,
            ),
            (
                {"truncate_prompt_tokens": 50},
                {"truncation": 1},
                "truncate_prompt_tokens",
                50,
            ),
        ],
        ids=["padding-0", "padding-1", "truncation-0", "truncation-1"],
    )
    def test_with_kwargs_does_not_treat_int_as_bool(
        self, base_kwargs, override_kwarg, preserved_attr, expected_val, caplog_vllm
    ):
        """Integer values do not match bool padding/truncation branches."""
        tok_params = TokenizeParams(
            max_total_tokens=100, max_output_tokens=40, **base_kwargs
        )
        with caplog_vllm.at_level("WARNING", logger="vllm.renderers.params"):
            chained = tok_params.with_kwargs(**override_kwarg)

        assert getattr(chained, preserved_attr) == expected_val
        assert len(caplog_vllm.records) == 1
        assert "not supported" in caplog_vllm.records[0].message


class TestRenderEmbedPrompt:
    def _create_test_embed_bytes(self, tensor: torch.Tensor) -> bytes:
        """Helper to create base64-encoded tensor bytes."""
        buffer = io.BytesIO()
        torch.save(tensor, buffer)
        buffer.seek(0)
        return pybase64.b64encode(buffer.read())

    def test_single_prompt_embed(self):
        renderer = _build_renderer(MockModelConfig())

        # Create a test tensor
        tensor_input = torch.randn(10, 768, dtype=torch.float32)
        embed_bytes = self._create_test_embed_bytes(tensor_input)

        prompts = renderer.render_prompts(
            _preprocess_prompt(renderer.model_config, embed_bytes)
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100),
        )

        assert len(results) == 1
        assert torch.equal(results[0]["prompt_embeds"], tensor_input)

    def test_multiple_prompt_embeds(self):
        hidden_size = 512
        renderer = _build_renderer(MockModelConfig(hidden_size=hidden_size))

        # Create multiple test tensors
        tensor_inputs = [
            torch.randn(8, hidden_size, dtype=torch.float32),
            torch.randn(12, hidden_size, dtype=torch.float32),
        ]

        prompts = renderer.render_prompts(
            _preprocess_prompt(
                renderer.model_config,
                [self._create_test_embed_bytes(t) for t in tensor_inputs],
            )
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100),
        )

        assert len(results) == 2
        for i, result in enumerate(results):
            assert torch.allclose(result["prompt_embeds"], tensor_inputs[i])

    def test_prompt_embed_truncation(self):
        renderer = _build_renderer(MockModelConfig())

        # Create tensor with more tokens than truncation limit
        tensor_input = torch.randn(20, 768, dtype=torch.float32)

        prompts = renderer.render_prompts(
            _preprocess_prompt(
                renderer.model_config, self._create_test_embed_bytes(tensor_input)
            )
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(
                max_total_tokens=100,
                truncate_prompt_tokens=10,
            ),
        )

        assert len(results) == 1
        # Should keep last 10 tokens
        expected = tensor_input[-10:]
        assert torch.equal(results[0]["prompt_embeds"], expected)

    def test_prompt_embed_different_dtypes(self):
        hidden_size = 256
        # Test different supported dtypes
        dtypes = [torch.float32, torch.float16, torch.bfloat16]

        for dtype in dtypes:
            renderer = _build_renderer(
                MockModelConfig(hidden_size=hidden_size, dtype=dtype)
            )
            tensor_input = torch.randn(5, hidden_size, dtype=dtype)

            prompts = renderer.render_prompts(
                _preprocess_prompt(
                    renderer.model_config, self._create_test_embed_bytes(tensor_input)
                )
            )
            results = renderer.tokenize_prompts(
                prompts,
                TokenizeParams(max_total_tokens=100),
            )

            assert len(results) == 1
            assert results[0]["prompt_embeds"].dtype == dtype

    def test_prompt_embed_squeeze_batch_dim(self):
        renderer = _build_renderer(MockModelConfig())

        # Test tensor with batch dimension gets squeezed
        tensor_input = torch.randn(1, 10, 768, dtype=torch.float32)

        prompts = renderer.render_prompts(
            _preprocess_prompt(
                renderer.model_config, self._create_test_embed_bytes(tensor_input)
            )
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100),
        )

        assert len(results) == 1
        # Should be squeezed to 2D
        assert results[0]["prompt_embeds"].shape == (10, 768)

    def test_both_prompts_and_embeds(self):
        hidden_size = 256
        renderer = _build_renderer(MockModelConfig(hidden_size=hidden_size))

        text_input = "Hello world"
        tensor_input = torch.randn(5, hidden_size, dtype=torch.float32)

        prompts = renderer.render_prompts(
            _preprocess_prompt(
                renderer.model_config,
                [text_input, self._create_test_embed_bytes(tensor_input)],
            )
        )
        results = renderer.tokenize_prompts(
            prompts,
            TokenizeParams(max_total_tokens=100),
        )

        assert len(results) == 2
        # First should be tokens prompt
        assert "prompt_token_ids" in results[0]
        assert len(results[0]["prompt_token_ids"]) == len(text_input)
        # Second should be embed prompt
        assert torch.equal(results[1]["prompt_embeds"], tensor_input)


@pytest.mark.asyncio
async def test_async_truncation_preserves_caller_prompt(tmp_path):
    GPT2Config(n_embd=4, n_head=1, n_layer=1, n_positions=16).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            max_model_len=16,
            dtype="float32",
        )
    )
    renderer = HfRenderer(config, tokenizer=None)
    prompt: TokensPrompt = {"prompt_token_ids": [1, 2, 3, 4]}
    try:
        result = await renderer.tokenize_prompt_async(
            prompt,
            TokenizeParams(
                max_total_tokens=16,
                truncate_prompt_tokens=2,
                truncation_side="left",
            ),
        )
        assert result == {"prompt_token_ids": [3, 4]}
        assert prompt == {"prompt_token_ids": [1, 2, 3, 4]}
    finally:
        renderer.shutdown()
