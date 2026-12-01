# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PythonBackend, TokenizersBackend

from vllm.entrypoints.pooling.scoring.types import ScoreInput
from vllm.entrypoints.pooling.scoring.utils import (
    _FALLBACK_SCAN_LIMIT,
    _truncate_text_to_tokens,
    truncate_text_to_tokens,
    validate_score_input,
)
from vllm.exceptions import VLLMValidationError
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.mistral import MistralTokenizer


@pytest.mark.parametrize(
    ("data_1", "data_2", "is_multimodal_model", "architecture", "message"),
    [
        pytest.param(
            {"content": []},
            "document",
            False,
            "TestModel",
            "MultiModalParam is not supported for TestModel",
            id="unsupported-multimodal-input",
        ),
        pytest.param(
            ["query 1", "query 2"],
            ["document"],
            False,
            "TestModel",
            "Input lengths must be either 1:1, 1:N or N:N",
            id="incompatible-input-lengths",
        ),
        pytest.param(
            [],
            ["document"],
            False,
            "TestModel",
            "At least one text element must be given",
            id="empty-first-input",
        ),
        pytest.param(
            ["query"],
            [],
            False,
            "TestModel",
            "At least one text_pair element must be given",
            id="empty-second-input",
        ),
    ],
)
def test_validate_score_input_rejects_invalid_inputs(
    data_1: ScoreInput | list[ScoreInput],
    data_2: ScoreInput | list[ScoreInput],
    is_multimodal_model: bool,
    architecture: str,
    message: str,
):
    with pytest.raises(VLLMValidationError) as exc_info:
        validate_score_input(
            data_1,
            data_2,
            is_multimodal_model=is_multimodal_model,
            architecture=architecture,
        )

    assert str(exc_info.value) == message
    assert exc_info.value.parameter is None
    assert exc_info.value.value is None


def test_truncate_text_to_tokens_handles_shared_character_offsets():
    vocab = {
        token: i for i, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = TokenizersBackend(tokenizer_object=backend)

    truncated = truncate_text_to_tokens("aéx", tokenizer, max_tokens=2)

    assert truncated == "a"
    assert len(tokenizer(truncated, add_special_tokens=False)["input_ids"]) == 1


@pytest.mark.parametrize(
    ("model_name", "expected_merged_newline"),
    [
        ("mistralai/Mistral-7B-Instruct-v0.3", "(good)"),
        ("mistralai/Magistral-Small-2509", "(good)\n"),
    ],
)
def test_truncate_text_to_tokens_with_mistral_tokenizer(
    model_name: str,
    expected_merged_newline: str,
):
    """MistralTokenizer cannot return offset_mapping, but limits still apply."""
    tokenizer = MistralTokenizer.from_pretrained(model_name)
    text = "The quick brown fox jumps over the lazy dog"

    assert truncate_text_to_tokens(text, tokenizer, max_tokens=3) == "The quick brown"
    assert truncate_text_to_tokens(text, tokenizer, max_tokens=100) == text

    # Trailing whitespace that is part of a merged token (e.g. `")\n"` in
    # Magistral-Small-2509) must not be stripped if doing so changes token IDs.
    sample = "(good)\ntoday"
    expected_ids = tokenizer.encode(sample, add_special_tokens=False)[:3]
    truncated = truncate_text_to_tokens(sample, tokenizer, max_tokens=3)
    assert truncated == expected_merged_newline
    assert tokenizer.encode(truncated, add_special_tokens=False) == expected_ids


def test_truncate_text_to_tokens_with_siglip_slow_tokenizer():
    """Slow HF tokenizers (`is_fast=False`) omit `offset_mapping`, so scoring
    limits must truncate without requesting offsets."""
    tokenizer = get_tokenizer("google/siglip-base-patch16-224", runner_type="pooling")
    assert not tokenizer.is_fast

    text = "The quick brown fox jumps over the lazy dog"
    assert truncate_text_to_tokens(text, tokenizer, max_tokens=3) == "The quick brown"
    assert truncate_text_to_tokens(text, tokenizer, max_tokens=100) == text
    assert truncate_text_to_tokens(text, tokenizer, max_tokens=0) == ""
    assert truncate_text_to_tokens("   \t\n  ", tokenizer, max_tokens=1) == "   \t\n  "

    # Leading/repeated spaces, newlines, case folding, and Unicode/UTF-8
    # sequences must still align to an exact prefix within the token limit,
    # even when mid-word prefixes tokenize into more tokens than the full word
    # (e.g. `"   breakf"` = 2 tokens vs `"   breakfast"` = 1 token).
    cases = [
        ("   breakfast today", 1, "   breakfast"),
        ("Breakfast today", 1, "Breakfast"),
        ("   breakfast today now", 2, "   breakfast today"),
        ("\n\n   breakfast   today is great", 1, "\n\n   breakfast"),
        ("\n\n   breakfast   today is great", 2, "\n\n   breakfast   today"),
        ("\n\n   breakfast   today is great", 3, "\n\n   breakfast   today is"),
        ("   a    photo    of    a    cat   ", 4, "   a    photo    of"),
        ("   日本語テスト", 5, "   日"),
        ("   😀🎉   breakfast", 5, "   😀"),
        ('"breakfast🍕', 1, '"breakfast'),
        ("(breakfast)🍕", 1, "(breakfast"),
        ('"Breakfast"🍕', 1, '"Breakfast'),
        ('hello"breakfast🍕', 2, 'hello"break'),
        ('"🍕', 1, '"'),
    ]
    for sample, limit, expected in cases:
        truncated = truncate_text_to_tokens(sample, tokenizer, max_tokens=limit)
        assert truncated == expected
        assert sample.startswith(truncated)
        assert len(tokenizer.encode(truncated, add_special_tokens=False)) <= limit

    assert _truncate_text_to_tokens('"breakfast🍕', tokenizer, 1) == ('"breakfast', 1)

    # Prefer a verified match to `token_ids[:max_tokens]` over a longer
    # character slice that retokenizes into fewer, different tokens (e.g.
    # `"<unk> offic"` -> `[2, 1687, 935]` over `"<unk> office."` -> `[2, 17597]`).
    for sample in ("<unk> office.\u0301.", "<unk> office.\u0301. trailing words"):
        expected_ids = tokenizer.encode(sample, add_special_tokens=False)[:3]
        assert expected_ids == [2, 1687, 935]
        truncated, num_tokens = _truncate_text_to_tokens(sample, tokenizer, 3)
        assert (truncated, num_tokens) == ("<unk> offic", 3)
        assert tokenizer.encode(truncated, add_special_tokens=False) == expected_ids


def test_truncate_text_to_tokens_slow_tokenizer_handles_expanded_decode():
    """When a slow tokenizer's `decode` expands length (e.g. inserting spaces
    like `EsmTokenizer`), truncation must still find the exact cut in O(log N)
    encodes rather than shrinking one character per iteration."""

    class _CharSpaceTokenizer(PythonBackend):
        def __init__(self) -> None:
            self._vocab = {chr(ord("A") + i): i for i in range(26)}
            self._ids = {v: k for k, v in self._vocab.items()}
            self.encode_calls = 0
            super().__init__()

        @property
        def vocab_size(self) -> int:
            return len(self._vocab)

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def _tokenize(self, text: str, **kwargs) -> list[str]:
            return list(text)

        def _convert_token_to_id(self, token: str) -> int:
            return self._vocab.get(token, 0)

        def _convert_id_to_token(self, index: int) -> str:
            return self._ids.get(index, "A")

        def convert_tokens_to_string(self, tokens: list[str]) -> str:
            return " ".join(tokens)

        def encode(self, text, *args, **kwargs):
            self.encode_calls += 1
            return super().encode(text, *args, **kwargs)

    tokenizer = _CharSpaceTokenizer()
    assert not tokenizer.is_fast

    text = "ABCDEFGHIJ" * 25 + "ABCDEF"  # 256 chars / tokens
    truncated = truncate_text_to_tokens(text, tokenizer, max_tokens=128)
    assert truncated == text[:128]
    assert tokenizer.encode_calls <= 16
    assert truncate_text_to_tokens("ABC", tokenizer, max_tokens=10) == "ABC"


def test_truncate_text_to_tokens_slow_tokenizer_non_monotonic_fallback():
    """When decoded-prefix alignment misses, binary search must still find a
    valid whole-word cut despite non-monotonic mid-word token spikes and stay
    O(log N) in `encode` calls on long inputs."""

    class _NonMonotonicSlowTokenizer(PythonBackend):
        def __init__(self) -> None:
            self._vocab = {
                "breakfast": 0,
                "today": 1,
                "sub": 2,
                "x": 3,
            }
            self._ids = {v: k for k, v in self._vocab.items()}
            self.encode_calls = 0
            super().__init__()

        @property
        def vocab_size(self) -> int:
            return len(self._vocab)

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def _tokenize(self, text: str, **kwargs) -> list[str]:
            tokens: list[str] = []
            for raw_word in text.split():
                word = raw_word.lstrip('"')
                if not word:
                    continue
                if word == "breakfast!":
                    # Re-segmenting suffix that shares the partial prefix token
                    # ID with mid-word spikes, exercising the bounded fallback
                    # rescue when `target_ids` alone would narrow `high`.
                    tokens.extend(["sub", "sub", "x"])
                elif word.startswith("breakfast"):
                    tokens.append("breakfast")
                    rest = word[len("breakfast") :]
                    if rest == "today":
                        tokens.append("today")
                    elif rest:
                        tokens.extend(["x"] * len(rest))
                elif word == "today":
                    tokens.append("today")
                elif "breakfast".startswith(word):
                    # Mid-word prefix takes 2 tokens while "breakfast" takes 1.
                    tokens.extend(["sub", "sub"])
                else:
                    tokens.extend(["x"] * len(word))
            return tokens

        def _convert_token_to_id(self, token: str) -> int:
            return self._vocab.get(token, 3)

        def _convert_id_to_token(self, index: int) -> str:
            return self._ids.get(index, "x")

        def convert_tokens_to_string(self, tokens: list[str]) -> str:
            # Force decoded-prefix alignment to miss so fallback search runs.
            return "<unaligned>"

        def encode(self, text, *args, **kwargs):
            self.encode_calls += 1
            return super().encode(text, *args, **kwargs)

    tokenizer = _NonMonotonicSlowTokenizer()
    assert not tokenizer.is_fast
    assert len(tokenizer.encode("   breakf", add_special_tokens=False)) == 2
    assert len(tokenizer.encode("   breakfast", add_special_tokens=False)) == 1

    # Mid-word cut `"   breakf"` spikes to 2 tokens, but word-boundary search
    # must still land on `"   breakfast"` (1 token) instead of returning `""`.
    truncated = truncate_text_to_tokens("   breakfast today", tokenizer, max_tokens=1)
    assert truncated == "   breakfast"
    assert len(tokenizer.encode(truncated, add_special_tokens=False)) == 1

    # Unspaced spans where token counts drop once a word completes must not
    # discard the word even when decoded-prefix alignment misses.
    assert _truncate_text_to_tokens('"breakfast🍕', tokenizer, 1) == ('"breakfast', 1)
    assert _truncate_text_to_tokens("breakfasttoday", tokenizer, 1) == ("breakfast", 1)
    assert _truncate_text_to_tokens("breakfast!", tokenizer, 1) == ("breakfast", 1)

    # Single long unspaced word stays O(log N) in encode calls.
    long_unspaced = "a" * 50_000
    tokenizer.encode_calls = 0
    truncated_unspaced = truncate_text_to_tokens(
        long_unspaced, tokenizer, max_tokens=12_345
    )
    assert truncated_unspaced == long_unspaced[:12_345]
    assert tokenizer.encode_calls <= 24

    # Large multi-word input with unaligned decode stays O(log N) in encodes.
    long_spaced = ("   breakfast   today" * 2_500).strip()
    tokenizer.encode_calls = 0
    truncated_spaced = truncate_text_to_tokens(long_spaced, tokenizer, max_tokens=1_000)
    assert tokenizer.encode_calls <= 30
    assert long_spaced.startswith(truncated_spaced)
    assert len(tokenizer.encode(truncated_spaced, add_special_tokens=False)) == 1_000


def test_truncate_text_to_tokens_preserves_merged_trailing_whitespace_ids():
    """Trailing whitespace is only trimmed when doing so keeps exact token IDs,
    not merely the same token count."""

    class _MergedWhitespaceSlowTokenizer(PythonBackend):
        def __init__(self, *, align_decode: bool) -> None:
            self._vocab = {
                "(": 1040,
                "good": 26578,
                ")": 1041,
                ")\n": 1456,
                "today": 82934,
                "foo": 10,
                "bar": 11,
                "x": 12,
            }
            self._ids = {v: k for k, v in self._vocab.items()}
            self._align_decode = align_decode
            super().__init__()

        @property
        def vocab_size(self) -> int:
            return len(self._vocab)

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def _tokenize(self, text: str, **kwargs) -> list[str]:
            tokens: list[str] = []
            i = 0
            while i < len(text):
                if text.startswith(")\n", i):
                    tokens.append(")\n")
                    i += 2
                elif text.startswith("good", i):
                    tokens.append("good")
                    i += 4
                elif text.startswith("today", i):
                    tokens.append("today")
                    i += 5
                elif text.startswith("foo", i):
                    tokens.append("foo")
                    i += 3
                elif text.startswith("bar", i):
                    tokens.append("bar")
                    i += 3
                elif text[i] in ("(", ")"):
                    tokens.append(text[i])
                    i += 1
                else:
                    if not text[i].isspace():
                        tokens.append("x")
                    i += 1
            return tokens

        def _convert_token_to_id(self, token: str) -> int:
            return self._vocab[token]

        def _convert_id_to_token(self, index: int) -> str:
            return self._ids[index]

        def convert_tokens_to_string(self, tokens: list[str]) -> str:
            if not self._align_decode:
                return "<unaligned>"
            return "".join(tokens)

    for align_decode in (True, False):
        tokenizer = _MergedWhitespaceSlowTokenizer(align_decode=align_decode)
        assert not tokenizer.is_fast

        # Merged `")\n"` (id 1456) vs `")"` (id 1041) have the same token count
        # (3), so trimming `"\n"` would silently alter token IDs and must be
        # skipped.
        truncated, num_tokens = _truncate_text_to_tokens(
            "(good)\ntoday", tokenizer, max_tokens=3
        )
        assert (truncated, num_tokens) == ("(good)\n", 3)
        assert tokenizer.encode(truncated, add_special_tokens=False) == [
            1040,
            26578,
            1456,
        ]

        # Genuine zero-token trailing space keeps identical token IDs (`[10]`)
        # and is still trimmed.
        assert _truncate_text_to_tokens("foo   bar", tokenizer, max_tokens=1) == (
            "foo",
            1,
        )


def test_truncate_text_to_tokens_slow_tokenizer_bounded_fallback_contract():
    """Verify the bounded fallback contract for pathological non-monotonic slow
    tokenizers.

    When decoded-prefix alignment misses and shorter over-budget probes already
    start with `target_ids`, character binary search narrows `search_high` left.
    If the only fitting merged prefix lies beyond `_FALLBACK_SCAN_LIMIT`, the
    helper intentionally trades pathological underfill (down to `("", 0)`) for
    strict `O(log N)` `encode` complexity instead of scanning linearly. Any
    fitting candidate that is probed is still preserved.
    """

    class _LongMergeSlowTokenizer(PythonBackend):
        def __init__(self) -> None:
            self._vocab = {"merged": 1, "extra": 2, "tail": 3}
            self._ids = {v: k for k, v in self._vocab.items()}
            self.encode_calls = 0
            super().__init__()

        @property
        def vocab_size(self) -> int:
            return len(self._vocab)

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def _tokenize(self, text: str, **kwargs) -> list[str]:
            if not text:
                return []
            if len(text) == 40:
                return ["merged"]
            if len(text) > 40:
                return ["merged", "tail"]
            # Shorter prefixes exceed the budget while starting with target ID.
            return ["merged", "extra"]

        def _convert_token_to_id(self, token: str) -> int:
            return self._vocab[token]

        def _convert_id_to_token(self, index: int) -> str:
            return self._ids[index]

        def convert_tokens_to_string(self, tokens: list[str]) -> str:
            return "<unaligned>"

        def encode(self, text, *args, **kwargs):
            self.encode_calls += 1
            return super().encode(text, *args, **kwargs)

    tokenizer = _LongMergeSlowTokenizer()
    assert not tokenizer.is_fast
    assert _FALLBACK_SCAN_LIMIT < 40

    sample = "a" * 40 + "b"
    assert tokenizer.encode(sample, add_special_tokens=False) == [1, 3]
    assert tokenizer.encode(sample[:40], add_special_tokens=False) == [1]
    assert tokenizer.encode(sample[:20], add_special_tokens=False) == [1, 2]

    tokenizer.encode_calls = 0
    truncated, num_tokens = _truncate_text_to_tokens(sample, tokenizer, max_tokens=1)
    encode_calls = tokenizer.encode_calls

    assert sample.startswith(truncated)
    assert num_tokens == len(tokenizer.encode(truncated, add_special_tokens=False)) <= 1
    assert (truncated, num_tokens) == ("", 0)
    assert encode_calls <= _FALLBACK_SCAN_LIMIT + 16

    # On very long unspaced inputs, the same bounded fallback stays O(log N)
    # rather than falling back to an O(N) linear scan.
    long_sample = "a" * 50_000 + "b"
    tokenizer.encode_calls = 0
    long_truncated, long_num_tokens = _truncate_text_to_tokens(
        long_sample, tokenizer, max_tokens=1
    )
    long_encode_calls = tokenizer.encode_calls

    assert long_sample.startswith(long_truncated)
    assert (
        long_num_tokens
        == len(tokenizer.encode(long_truncated, add_special_tokens=False))
        <= 1
    )
    assert (long_truncated, long_num_tokens) == ("", 0)
    assert long_encode_calls <= _FALLBACK_SCAN_LIMIT + 24

    # When binary search does probe the 40-char prefix, that valid candidate is
    # preserved and never overwritten by later probes.
    probed_sample = "a" * 40 + "b" * 40
    assert _truncate_text_to_tokens(probed_sample, tokenizer, max_tokens=1) == (
        probed_sample[:40],
        1,
    )


def test_truncate_text_to_tokens_prefers_exact_target_prefix_over_divergent_fit():
    """Verified matches to `token_ids[:max_tokens]` must beat longer prefixes
    that fit the token budget only by retokenizing differently across alignment,
    word-boundary search, and unspaced character refinement."""

    class _DivergentPrefixSlowTokenizer(PythonBackend):
        def __init__(self, *, decoded_guess: str = "<unaligned>") -> None:
            self._vocab = {
                "a": 1,
                "b": 2,
                "c": 3,
                "d": 4,
                "div": 99,
            }
            self._ids = {v: k for k, v in self._vocab.items()}
            self._decoded_guess = decoded_guess
            super().__init__()

        @property
        def vocab_size(self) -> int:
            return len(self._vocab)

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def _tokenize(self, text: str, **kwargs) -> list[str]:
            # Unspaced case: `"offic"` -> `[a, b, c]` (exact target),
            # `"office"` / `"office."` -> `[a, div]` (longer divergent fit),
            # `"office.!"` -> `[a, b, c, d]` (full text).
            if text.startswith("offic"):
                if text == "offic":
                    return ["a", "b", "c"]
                if text in ("office", "office."):
                    return ["a", "div"]
                if text.startswith("office.!"):
                    return ["a", "b", "c", "d"]
                return ["a", "div"]

            # Word-boundary case: `"foo"` -> `[a, b]` (exact target),
            # `"foo bar"` -> `[div]` (longer divergent fit at a word end),
            # `"foo bar baz..."` -> `[a, b, c, ...]`.
            words = text.split()
            if not words:
                return []
            if words == ["foo"]:
                return ["a", "b"]
            if words == ["foo", "bar"]:
                return ["div"]
            if words == ["foo", "bar2"]:
                return ["a", "div"]
            if len(words) >= 3 and words[0] == "foo":
                return ["a", "b"] + ["c"] * (len(words) - 2)

            # No-exact-match fallback case: every strict prefix retokenizes as
            # `["div"]`, while full `"nox!"` encodes to `["a", "b"]`.
            if text == "nox!":
                return ["a", "b"]
            return ["div"]

        def _convert_token_to_id(self, token: str) -> int:
            return self._vocab[token]

        def _convert_id_to_token(self, index: int) -> str:
            return self._ids[index]

        def convert_tokens_to_string(self, tokens: list[str]) -> str:
            return self._decoded_guess

    tokenizer = _DivergentPrefixSlowTokenizer()
    assert not tokenizer.is_fast

    # Unspaced character-refinement path: prefer `"offic"` (`[1, 2, 3]`) over
    # longer divergent `"office."` (`[1, 99]`).
    unspaced = "office.!"
    assert tokenizer.encode(unspaced, add_special_tokens=False) == [1, 2, 3, 4]
    assert tokenizer.encode("office.", add_special_tokens=False) == [1, 99]
    truncated, num_tokens = _truncate_text_to_tokens(unspaced, tokenizer, max_tokens=3)
    assert (truncated, num_tokens) == ("offic", 3)
    assert tokenizer.encode(truncated, add_special_tokens=False) == [1, 2, 3]

    # Word-boundary path: prefer `"foo"` (`[1, 2]`) even when word-boundary
    # search probes `"foo bar"` (`[99]`, fits `<= 2`) first.
    spaced = "foo bar baz qux quux"
    assert tokenizer.encode(spaced, add_special_tokens=False)[:2] == [1, 2]
    assert tokenizer.encode("foo bar", add_special_tokens=False) == [99]
    truncated, num_tokens = _truncate_text_to_tokens(spaced, tokenizer, max_tokens=2)
    assert (truncated, num_tokens) == ("foo", 2)
    assert tokenizer.encode(truncated, add_special_tokens=False) == [1, 2]

    # Alignment fast path: a divergent aligned guess — whether fewer tokens
    # (`[99]`) or equal token count (`[1, 99]`) — must not early-return or
    # advance `low` past the earlier exact `"foo"` match.
    for sample_text, guess_str in (
        (spaced, "foo bar"),
        ("foo bar2 baz qux quux", "foo bar2"),
    ):
        aligned_div_tokenizer = _DivergentPrefixSlowTokenizer(decoded_guess=guess_str)
        truncated, num_tokens = _truncate_text_to_tokens(
            sample_text, aligned_div_tokenizer, max_tokens=2
        )
        assert (truncated, num_tokens) == ("foo", 2)
        assert aligned_div_tokenizer.encode(truncated, add_special_tokens=False) == [
            1,
            2,
        ]

    # When no prefix matches `target_ids`, still fall back to the longest
    # fitting prefix rather than returning empty.
    truncated, num_tokens = _truncate_text_to_tokens("nox!", tokenizer, max_tokens=1)
    assert (truncated, num_tokens) == ("nox", 1)
    assert tokenizer.encode(truncated, add_special_tokens=False) == [99]
