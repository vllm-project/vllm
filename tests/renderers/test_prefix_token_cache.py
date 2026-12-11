# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefix token cache: ids equal to a whole encode, reuse across turns."""

import pytest
from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers
from transformers import TokenizersBackend

from vllm.renderers import prefix_token_cache as ptc

SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def _tokenizer(rstrip: bool = False) -> TokenizersBackend:
    vocab = {chr(c): i for i, c in enumerate(range(32, 127))}
    merges = [("t", "h"), ("th", "e"), ("a", "n"), ("an", "d")]
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=" "))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    bpe.add_special_tokens(
        [AddedToken(s, rstrip=rstrip, normalized=False) for s in SPECIALS]
    )
    return TokenizersBackend(tokenizer_object=bpe)


def _turns(n: int) -> list[str]:
    text, out = "", []
    for i in range(n):
        text += f"<|im_start|>user the and the turn {i} " * 40 + "<|im_end|>"
        out.append(text + "<|im_start|>assistant\n<think>")
        text += f"<|im_start|>assistant\n<think>and then</think>answer {i}<|im_end|>"
    return out


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(ptc, "MIN_CHARS", 1)


def test_ids_equal_whole_encode_and_reuse():
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    encoded = []
    real = cache._backend.encode_batch

    def counting(pieces, **kw):
        encoded.append(sum(len(p) for p in pieces))
        return real(pieces, **kw)

    cache._backend.encode_batch = counting
    texts = _turns(6)
    for text in texts:
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache.enabled
    # a later turn encodes only the characters the previous turn did not have
    for n, prev, text in zip(encoded[1:], texts, texts[1:]):
        assert n <= len(text) - len(prev) + len("and then</think>answer 0<|im_end|>")


def test_not_created_for_stripping_added_tokens():
    assert ptc.PrefixTokenCache.maybe_create(_tokenizer(rstrip=True)) is None


def test_eviction_keeps_ids_exact(monkeypatch):
    monkeypatch.setattr(ptc, "MAX_TOKENS", 2000)
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    for text in _turns(8) + _turns(3):
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache._tokens <= 2000 or len(cache._entries) == 1


def test_superseded_turn_is_dropped():
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    a, b = _turns(5), [t.replace("user the", "user an") for t in _turns(5)]
    for x, y in zip(a, b):  # two interleaved conversations
        assert cache.encode(x) == tok.encode(x, add_special_tokens=False)
        assert cache.encode(y) == tok.encode(y, add_special_tokens=False)
    # one entry per conversation, and the bookkeeping matches what is kept
    assert len(cache._entries) == 2
    assert cache._tokens == sum(len(ids) for ids, _ in cache._entries.values())
    assert {e for e, _ in cache._by_digest.values()} == set(cache._entries)
    # a prompt sharing a dropped turn's tail is still encoded exactly
    for text in a[:3] + b[:3]:
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)


def _normalized_tokenizer(normalizer=None, specials=SPECIALS) -> TokenizersBackend:
    """Added tokens marked normalized, as DeepSeek-V4.1's chat tokens are."""
    vocab = {chr(c): i for i, c in enumerate(range(32, 127))}
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=" "))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    if normalizer is not None:
        bpe.normalizer = normalizer
    bpe.add_special_tokens(
        [AddedToken(s, normalized=i % 2 == 0) for i, s in enumerate(specials)]
    )
    return TokenizersBackend(tokenizer_object=bpe)


@pytest.mark.parametrize(
    "normalizer", [None, normalizers.Sequence([])], ids=["none", "empty"]
)
def test_normalized_added_tokens_under_identity_normalizer(normalizer):
    tok = _normalized_tokenizer(normalizer)
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    for text in _turns(6):
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache.enabled


def test_not_created_for_normalized_tokens_under_a_real_normalizer():
    tok = _normalized_tokenizer(normalizers.Lowercase())
    assert ptc.PrefixTokenCache.maybe_create(tok) is None


@pytest.mark.parametrize(
    "specials",
    [["<x>", "x>y"], ["<x>", "a<x>b"]],
    ids=["suffix-is-prefix", "inside"],
)
def test_not_created_for_overlapping_normalized_tokens(specials):
    tok = _normalized_tokenizer(specials=specials)
    assert ptc.PrefixTokenCache.maybe_create(tok) is None


def test_overlap_check():
    assert not ptc._may_overlap(["｜DSML｜", "<think>", "</think>"])
    assert ptc._may_overlap(["<x>", "x>y"])
    assert ptc._may_overlap(["<x>", "a<x>b"])
