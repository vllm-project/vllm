# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline unit and integration tests for exact segment tokenization caching."""

import random
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

import vllm.envs as envs
from vllm.inputs import TextPrompt
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import TokenizeParams
from vllm.renderers.segments import (
    _MIN_CACHED_CHARS,
    SegmentTokenizer,
    create_segment_tokenizer,
)


@dataclass(slots=True)
class _MockHFConfig:
    model_type: str = "any"


@dataclass(slots=True)
class _MockModelConfig:
    runner_type: str = "generate"
    model: str = "offline/test-model"
    tokenizer: str = "offline/test-model"
    trust_remote_code: bool = False
    tokenizer_revision: str | None = None
    tokenizer_mode: str = "auto"
    hf_config: _MockHFConfig = None  # type: ignore[assignment]
    encoder_config: dict[str, Any] | None = None
    enable_prompt_embeds: bool = False
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 1
    hidden_size: int = 768
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.hf_config is None:
            self.hf_config = _MockHFConfig()

    def get_hidden_size(self) -> int:
        return self.hidden_size


@dataclass(slots=True)
class _MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class _MockVllmConfig:
    model_config: _MockModelConfig
    parallel_config: _MockParallelConfig


def _build_bpe_tokenizer(
    *,
    with_bos_eos: bool = True,
    with_added_tokens: bool = True,
    added_token_kwargs: dict[str, Any] | None = None,
    split_special_tokens: bool = False,
) -> PreTrainedTokenizerFast:
    """Build a realistic offline ByteLevel BPE tokenizer without network."""
    backend = Tokenizer(models.BPE(unk_token="<|unk|>"))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()

    corpus = [
        "You are a helpful coding assistant answering detailed system questions.",
        "user: Please inspect the segment cache implementation and verify exactness.",
        "assistant: I will check every boundary, whitespace, newline, and special tag.",
        "def solve(x, y): return {'sum': x + y, 'ok': True, 'notes': 'abc 123'}",
        "The quick brown fox jumps over the lazy dog 0123456789 !@#$%^&*()",
        "Café naïve résumé — unicode punctuation and spaces.",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=1,
        special_tokens=["<|unk|>", "<|bos|>", "<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(corpus, trainer=trainer)

    if with_bos_eos:
        bos_id = backend.token_to_id("<|bos|>")
        eos_id = backend.token_to_id("<|eos|>")
        assert bos_id is not None and eos_id is not None
        backend.post_processor = processors.TemplateProcessing(
            single="<|bos|> $A <|eos|>",
            special_tokens=[("<|bos|>", bos_id), ("<|eos|>", eos_id)],
        )

    if with_added_tokens:
        kwargs = {"special": True}
        if added_token_kwargs:
            kwargs.update(added_token_kwargs)
        backend.add_tokens(
            [
                AddedToken("<|im_start|>", **kwargs),
                AddedToken("<|im_start|>system", **kwargs),
                AddedToken("<|im_end|>", **kwargs),
                AddedToken("<|im|>", **kwargs),
                AddedToken("<|tool_call|>", **kwargs),
            ]
        )

    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        unk_token="<|unk|>",
        model_max_length=100_000,
        split_special_tokens=split_special_tokens,
    )


def _build_metaspace_tokenizer(
    *,
    prepend_scheme: str,
    inside_sequence: bool = False,
) -> PreTrainedTokenizerFast:
    """Build an offline Metaspace tokenizer to test pre-tokenizer checks."""
    vocab = {
        "<unk>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "▁": 3,
        "▁hello": 4,
        "▁world": 5,
        "hello": 6,
        "world": 7,
        "▁assistant": 8,
        "assistant": 9,
        "a": 10,
        "b": 11,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    metaspace = pre_tokenizers.Metaspace(prepend_scheme=prepend_scheme)  # type: ignore[arg-type]
    if inside_sequence:
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), metaspace]
        )
    else:
        backend.pre_tokenizer = metaspace
    backend.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        model_max_length=100_000,
    )


def _build_renderer(tokenizer: Any) -> HfRenderer:
    cfg = _MockVllmConfig(_MockModelConfig(), _MockParallelConfig())
    return HfRenderer(cfg, tokenizer=tokenizer)


def test_segment_tokenizer_exactness_fuzz_1000_prompts() -> None:
    tok = _build_bpe_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=16384)
    rng = random.Random(42)

    long_segments = [
        (
            "system\nYou are a meticulous systems engineer working on vLLM "
            "multi-turn chat prompt tokenization caching and strict invariants. "
            f"turn_seed={i}"
        )
        for i in range(12)
    ]
    short_segments = [
        "",
        " ",
        "\n",
        "\nuser\n",
        "assistant\n",
        "ok",
        "x" * (_MIN_CACHED_CHARS - 1),
        "x" * _MIN_CACHED_CHARS,
        "hello world café 123",
    ]
    delimiters = [
        "<|im_start|>",
        "<|im_start|>system",
        "<|im_end|>",
        "<|im|>",
        "<|tool_call|>",
        "<|bos|>",
        "<|eos|>",
    ]

    for idx in range(1000):
        pieces: list[str] = []
        for _ in range(rng.randint(0, 8)):
            if rng.random() < 0.7:
                pieces.append(rng.choice(delimiters))
            r = rng.random()
            if r < 0.45:
                pieces.append(rng.choice(long_segments))
            elif r < 0.8:
                pieces.append(rng.choice(short_segments))
            else:
                pieces.append(
                    rng.choice(long_segments)[: rng.randint(10, 95)]
                    + f" idx={idx % 17}"
                )
            if rng.random() < 0.5:
                pieces.append(rng.choice(delimiters))
        prompt = "".join(pieces)

        expected = tok(prompt, add_special_tokens=False)["input_ids"]
        assert seg.encode(prompt) == expected, f"Mismatch at prompt {idx}"

    assert seg.hits > 0
    assert seg.misses > 0


def test_metaspace_prepend_always_is_exact_and_allowed() -> None:
    tok = _build_metaspace_tokenizer(prepend_scheme="always")
    seg = create_segment_tokenizer(tok, max_cached_tokens=1024)
    assert seg is not None

    for prompt in (
        "<|im_start|>hello world<|im_end|><|im_start|>assistant",
        "<|im_start|>world hello<|im_end|>",
        "hello world",
    ):
        assert seg.encode(prompt) == tok(prompt, add_special_tokens=False)["input_ids"]


def test_eligibility_rejections() -> None:
    for bad_kwarg in (
        {"lstrip": True},
        {"rstrip": True},
        {"single_word": True},
        {"normalized": True},
    ):
        tok = _build_bpe_tokenizer(added_token_kwargs=bad_kwarg)
        assert not SegmentTokenizer.eligible(tok), bad_kwarg
        assert create_segment_tokenizer(tok, max_cached_tokens=1024) is None

    bare_backend = Tokenizer(
        models.WordLevel(vocab={"<unk>": 0, "hello": 1}, unk_token="<unk>")
    )
    no_added = PreTrainedTokenizerFast(
        tokenizer_object=bare_backend, model_max_length=100_000
    )
    assert not SegmentTokenizer.eligible(no_added)

    split_tok = _build_bpe_tokenizer(split_special_tokens=True)
    assert not SegmentTokenizer.eligible(split_tok)

    enc_special_tok = _build_bpe_tokenizer()
    enc_special_tok.backend_tokenizer.encode_special_tokens = True
    assert not SegmentTokenizer.eligible(enc_special_tok)

    assert not SegmentTokenizer.eligible(
        _build_metaspace_tokenizer(prepend_scheme="first")
    )
    assert not SegmentTokenizer.eligible(
        _build_metaspace_tokenizer(prepend_scheme="first", inside_sequence=True)
    )

    dropout_backend = Tokenizer(models.BPE(unk_token="<|unk|>", dropout=0.5))
    dropout_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    dropout_backend.train_from_iterator(
        ["hello world"],
        trainer=trainers.BpeTrainer(
            vocab_size=256,
            min_frequency=1,
            special_tokens=["<|unk|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    dropout_backend.add_special_tokens(["<|im_start|>"])
    dropout_tok = PreTrainedTokenizerFast(
        tokenizer_object=dropout_backend,
        unk_token="<|unk|>",
        model_max_length=100_000,
    )
    assert not SegmentTokenizer.eligible(dropout_tok)

    good = _build_bpe_tokenizer()
    assert create_segment_tokenizer(good, max_cached_tokens=0) is None
    assert create_segment_tokenizer(None, max_cached_tokens=1024) is None


def test_lru_eviction_and_min_char_threshold() -> None:
    tok = _build_bpe_tokenizer()
    short = "short turn " + "a" * (_MIN_CACHED_CHARS - 20)
    assert len(short) < _MIN_CACHED_CHARS

    seg_a = "A" * 70 + " unique alpha segment for cache test"
    seg_b = "B" * 70 + " unique beta segment for cache test"
    seg_c = "C" * 70 + " unique alpha segment for cache test"
    tokens_a = len(tok(seg_a, add_special_tokens=False)["input_ids"])
    tokens_b = len(tok(seg_b, add_special_tokens=False)["input_ids"])
    tokens_c = len(tok(seg_c, add_special_tokens=False)["input_ids"])
    cap = max(tokens_a + tokens_b, tokens_a + tokens_c)
    seg = SegmentTokenizer(tok, max_cached_tokens=cap)

    assert seg.encode(short) == tok(short, add_special_tokens=False)["input_ids"]
    assert seg.hits == 0 and seg.misses == 0
    assert seg._cached_tokens == 0

    seg.encode(seg_a)
    seg.encode(seg_b)
    seg.encode(seg_a)
    assert seg.hits == 1
    assert 0 < seg._cached_tokens <= cap

    seg.encode(seg_c)
    assert 0 < seg._cached_tokens <= cap
    assert seg_a in seg._cache
    assert seg_b not in seg._cache
    assert seg_c in seg._cache


def test_hf_renderer_integration_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = _build_bpe_tokenizer(with_bos_eos=True)
    assert envs.VLLM_SEGMENT_TOKENIZE_CACHE_TOKENS == 0
    disabled_renderer = _build_renderer(tok)
    assert disabled_renderer._segment_tokenizer is None

    monkeypatch.setenv("VLLM_SEGMENT_TOKENIZE_CACHE_TOKENS", "4096")
    assert envs.VLLM_SEGMENT_TOKENIZE_CACHE_TOKENS == 4096

    renderer = _build_renderer(tok)
    seg = renderer._segment_tokenizer
    assert seg is not None

    turn1 = (
        "system\nYou are an assistant helping debug multi-turn caching cleanly "
        "across repeated conversation prefixes."
    )
    turn2 = (
        "user\nPlease summarize the diff and explain why boundary invariants hold "
        "across special delimiter tokens."
    )
    prompt = f"<|im_start|>{turn1}<|im_end|><|im_start|>{turn2}<|im_end|><|im_start|>"
    text_prompt = TextPrompt(prompt=prompt)

    params_no_special = TokenizeParams(max_total_tokens=4096, add_special_tokens=False)
    out1 = renderer._tokenize_prompt(text_prompt, params_no_special)
    out2 = renderer._tokenize_prompt(text_prompt, params_no_special)
    assert out1["prompt_token_ids"] == out2["prompt_token_ids"]
    assert (
        out1["prompt_token_ids"]
        == disabled_renderer._tokenize_prompt(text_prompt, params_no_special)[
            "prompt_token_ids"
        ]
    )
    hits_before = seg.hits
    misses_before = seg.misses
    assert hits_before >= 2

    params_special = TokenizeParams(max_total_tokens=4096, add_special_tokens=True)
    out_special = renderer._tokenize_prompt(text_prompt, params_special)
    assert (
        out_special["prompt_token_ids"]
        == disabled_renderer._tokenize_prompt(text_prompt, params_special)[
            "prompt_token_ids"
        ]
    )
    assert seg.hits == hits_before and seg.misses == misses_before

    params_offsets = TokenizeParams(
        max_total_tokens=4096, add_special_tokens=False, return_token_offsets=True
    )
    out_offsets = renderer._tokenize_prompt(text_prompt, params_offsets)
    assert (
        out_offsets["prompt_token_offsets"]
        == disabled_renderer._tokenize_prompt(text_prompt, params_offsets)[
            "prompt_token_offsets"
        ]
    )
    assert seg.hits == hits_before and seg.misses == misses_before

    params_mask = TokenizeParams(
        max_total_tokens=4096,
        add_special_tokens=False,
        needs_detokenization=True,
        truncate_prompt_tokens=16,
    )
    out_mask = renderer._tokenize_prompt(text_prompt, params_mask)
    baseline_mask = disabled_renderer._tokenize_prompt(text_prompt, params_mask)
    assert out_mask["prompt_token_ids"] == baseline_mask["prompt_token_ids"]
    assert out_mask.get("prompt_special_tokens_mask") == baseline_mask.get(
        "prompt_special_tokens_mask"
    )

    params_trunc_small = TokenizeParams(
        max_total_tokens=10, add_special_tokens=False, truncate_prompt_tokens=10
    )
    out_trunc_small = renderer._tokenize_prompt(text_prompt, params_trunc_small)
    assert len(out_trunc_small["prompt_token_ids"]) == 10
    assert (
        out_trunc_small["prompt_token_ids"]
        == disabled_renderer._tokenize_prompt(text_prompt, params_trunc_small)[
            "prompt_token_ids"
        ]
    )


def test_env_var_not_in_compile_factors() -> None:
    assert "VLLM_SEGMENT_TOKENIZE_CACHE_TOKENS" not in envs.compile_factors()
