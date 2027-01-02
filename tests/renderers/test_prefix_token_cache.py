# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefix token cache: ids equal to a whole encode, reuse across turns."""

import asyncio
import json
import random

import pytest
from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers
from transformers import TokenizersBackend

from tests.config_utils import create_test_vllm_config
from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.renderers import ChatParams
from vllm.renderers import prefix_token_cache as ptc
from vllm.renderers.chat_utils import ConversationMessage
from vllm.renderers.hf import HfRenderer, safe_apply_chat_template
from vllm.tokenizers import get_tokenizer

SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
CAP = 32 << 20  # the --renderer-prefix-token-cache-tokens default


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
    cache = ptc.PrefixTokenCache.maybe_create(tok, CAP)
    assert cache is not None
    encoded = []
    real = cache._backend.encode_batch_fast

    def counting(pieces, **kw):
        encoded.append(sum(len(p) for p in pieces))
        return real(pieces, **kw)

    cache._backend.encode_batch_fast = counting
    texts = _turns(6)
    for text in texts:
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache.enabled
    # a later turn encodes only the characters the previous turn did not have
    for n, prev, text in zip(encoded[1:], texts, texts[1:]):
        assert n <= len(text) - len(prev) + len("and then</think>answer 0<|im_end|>")


def test_cap_zero_turns_the_cache_off():
    config = create_test_vllm_config(
        model_config_kwargs={"renderer_prefix_token_cache_tokens": 0},
        device_config=DeviceConfig(device="cpu"),
    )
    renderer = HfRenderer(config, _tokenizer())
    try:
        assert renderer._prefix_token_cache is None
    finally:
        renderer.shutdown()


def test_not_created_for_stripping_added_tokens():
    assert ptc.PrefixTokenCache.maybe_create(_tokenizer(rstrip=True), CAP) is None


def test_eviction_keeps_ids_exact():
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok, 2000)
    assert cache is not None
    for text in _turns(8) + _turns(3):
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache._tokens <= 2000 or len(cache._entries) == 1


def test_superseded_turn_is_dropped():
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok, CAP)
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
    cache = ptc.PrefixTokenCache.maybe_create(tok, CAP)
    assert cache is not None
    for text in _turns(6):
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache.enabled


def test_not_created_for_normalized_tokens_under_a_real_normalizer():
    tok = _normalized_tokenizer(normalizers.Lowercase())
    assert ptc.PrefixTokenCache.maybe_create(tok, CAP) is None


@pytest.mark.parametrize(
    "specials",
    [["<x>", "x>y"], ["<x>", "a<x>b"]],
    ids=["suffix-is-prefix", "inside"],
)
def test_not_created_for_overlapping_normalized_tokens(specials):
    tok = _normalized_tokenizer(specials=specials)
    assert ptc.PrefixTokenCache.maybe_create(tok, CAP) is None


def test_overlap_check():
    assert not ptc._may_overlap(["｜DSML｜", "<think>", "</think>"])
    assert ptc._may_overlap(["<x>", "x>y"])
    assert ptc._may_overlap(["<x>", "a<x>b"])


def _metaspace_tokenizer(pre_tokenizer) -> TokenizersBackend:
    vocab = {chr(c): i for i, c in enumerate(range(32, 127))}
    vocab["▁"] = len(vocab)
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=" "))
    bpe.pre_tokenizer = pre_tokenizer
    bpe.add_special_tokens([AddedToken(s, normalized=False) for s in SPECIALS])
    return TokenizersBackend(tokenizer_object=bpe)


FIRST_SPLIT = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first")


@pytest.mark.parametrize(
    "pre_tokenizer, cached",
    [
        (FIRST_SPLIT, False),
        (pre_tokenizers.Sequence([pre_tokenizers.Punctuation(), FIRST_SPLIT]), False),
        (pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always"), True),
    ],
    ids=["first", "first-in-sequence", "always"],
)
def test_metaspace_prepend_scheme(pre_tokenizer, cached):
    """prepend_scheme "first" adds "▁" to the first split of the whole input
    only; a piece encoded on its own would get it too ("</s>foo" would become
    "</s>▁foo"), so such a tokenizer gets no cache. "always" treats every
    piece alike."""
    tok = _metaspace_tokenizer(pre_tokenizer)
    cache = ptc.PrefixTokenCache.maybe_create(tok, CAP)
    assert (cache is not None) == cached
    if cache is not None:
        for text in _turns(6):
            assert cache.encode(text) == tok.encode(text, add_special_tokens=False)


CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
    "<|im_end|>{% endfor %}{% if add_generation_prompt %}"
    "<|im_start|>assistant\n<think>{% endif %}"
)


def _cuttable_tokenizer(patterns=ptc._CUTTABLE_PATTERNS[0], **overrides):
    """A byte-level BPE whose ids of a letter run depend on where it is cut."""
    merges = [("a", "b"), ("ab", "a"), ("b", "b"), ("(", "a"), ("Ġ", "a"), (".", "Ċ")]
    chars = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate([*chars, *("".join(m) for m in merges)])}
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    bpe.add_special_tokens([AddedToken(s, normalized=False) for s in SPECIALS])
    split = {"type": "Split", "behavior": "Isolated", "invert": False}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False}
    byte_level |= {"trim_offsets": True, "use_regex": False}
    steps = [*({**split, "pattern": {"Regex": p}} for p in patterns), byte_level]
    spec = json.loads(bpe.to_str()) | {"normalizer": {"type": "NFC"}}
    spec["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": steps}
    backend = Tokenizer.from_str(json.dumps(spec | overrides))
    return TokenizersBackend(tokenizer_object=backend)


@pytest.mark.parametrize("patterns", ptc._CUTTABLE_PATTERNS)
@pytest.mark.parametrize("max_chars", [1, 7])
def test_cut_pieces_keep_ids(monkeypatch, patterns, max_chars):
    monkeypatch.setattr(ptc, "MAX_PIECE_CHARS", max_chars)
    monkeypatch.setattr(ptc, "VERIFY_FIRST", 0)  # it would hide a mismatch
    tok = _cuttable_tokenizer(patterns)
    cache = ptc.PrefixTokenCache.maybe_create(tok, CAP)
    assert cache is not None and cache._cut_pieces
    rng = random.Random(0)
    alphabet = [*"aabb(. \n1_-'é你あ🙂\u0301", *SPECIALS]
    for _ in range(300):
        text = "".join(rng.choices(alphabet, k=60))
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)


def test_only_long_pieces_are_cut(monkeypatch):
    monkeypatch.setattr(ptc, "MAX_PIECE_CHARS", 100)
    cache = ptc.PrefixTokenCache.maybe_create(_cuttable_tokenizer(), CAP)
    assert cache is not None
    sizes = []
    real = cache._backend.encode_batch_fast

    def recording(pieces, **kw):
        sizes.append([len(p) for p in pieces])
        return real(pieces, **kw)

    cache._backend.encode_batch_fast = recording
    for text in ("ab " * 33, "ab " * 100, "a" * 300):
        cache.encode(text)
    # text with nowhere safe to cut stays whole
    assert sizes == [[99], [101, 102, 97], [300]]


@pytest.mark.parametrize(
    "overrides",
    [
        {"pre_tokenizer": None},
        {"pre_tokenizer": {"type": "Whitespace"}},
        {"normalizer": {"type": "NFKC"}},
    ],
)
def test_pieces_are_not_cut_with_other_tokenizers(overrides):
    cache = ptc.PrefixTokenCache.maybe_create(_cuttable_tokenizer(**overrides), CAP)
    assert cache is not None and not cache._cut_pieces


def _conversations(n: int) -> list[list[ConversationMessage]]:
    """A growing multi-turn chat; user text also contains added tokens."""
    messages: list[ConversationMessage] = []
    out = []
    for i in range(n):
        messages.append({"role": "user", "content": f"the and </think> {i} " * 40})
        out.append(list(messages))
        messages.append({"role": "assistant", "content": f"<think>x</think>and {i}"})
    return out


@pytest.fixture(scope="module")
def model_config() -> ModelConfig:
    return ModelConfig("facebook/opt-125m")


@pytest.mark.parametrize(
    ("min_chars", "entries"), [(1, 1), (1 << 30, 0)], ids=["cached", "too_short"]
)
def test_hf_chat_template_ids_equal_hf(model_config, monkeypatch, min_chars, entries):
    """`HfRenderer` gets HF's chat ids through the cache, or through a plain
    encode for prompts the cache skips."""
    monkeypatch.setattr(ptc, "MIN_CHARS", min_chars)
    tok = _tokenizer()
    config = VllmConfig(
        model_config=model_config, device_config=DeviceConfig(device="cpu")
    )
    renderer = HfRenderer(config, tok)
    params = ChatParams(
        chat_template=CHAT_TEMPLATE,
        chat_template_kwargs={"add_generation_prompt": True},
    )
    try:
        cache = renderer._prefix_token_cache
        assert cache is not None
        for conversation in _conversations(6):
            expected = tok.apply_chat_template(
                conversation,
                chat_template=CHAT_TEMPLATE,
                add_generation_prompt=True,
                return_dict=False,
            )
            _, prompt = renderer.render_messages(conversation, params)
            assert prompt.get("prompt_token_ids") == expected
            _, prompt = asyncio.run(
                renderer.render_messages_async(conversation, params)
            )
            assert prompt.get("prompt_token_ids") == expected
        assert cache.enabled and len(cache._entries) == entries
    finally:
        renderer.shutdown()


@pytest.mark.parametrize(
    ("kwargs", "sanitize_default"),
    [
        ({"truncation": True, "max_length": 64}, False),
        ({"max_length": 0}, False),  # HF truncates to max_length when it is set
        ({"return_dict": True}, False),
        ({"sanitize_control_tokens": True}, False),
        ({}, True),
    ],
    ids=[
        "truncation",
        "max_length_zero",
        "return_dict",
        "sanitize_control_tokens",
        "sanitize_default",
    ],
)
def test_hf_chat_template_encode_kwargs_bypass_cache(
    model_config, kwargs, sanitize_default
):
    """Arguments, or a tokenizer default, that change how HF tokenizes the
    chat skip the cache."""
    tok = _tokenizer()
    tok.sanitize_control_tokens = sanitize_default
    cache = ptc.PrefixTokenCache.maybe_create(tok, CAP)
    assert cache is not None
    for conversation in _conversations(3):
        got = safe_apply_chat_template(
            model_config,
            tok,
            conversation,
            chat_template=CHAT_TEMPLATE,
            prefix_token_cache=cache,
            **kwargs,
        )
        expected = tok.apply_chat_template(
            conversation,
            chat_template=CHAT_TEMPLATE,
            **{"return_dict": False, **kwargs},
        )
        assert got == expected
    assert not cache._entries


QWEN = "Qwen/Qwen3-0.6B"


def _qwen_user(i: int) -> str:
    # Leading and trailing whitespace, a tab, newlines, digits, CJK and emoji:
    # pieces a byte-level BPE merges differently when they meet other text.
    return (
        f"\n\n  turn {i}:\tdef f(x):\n    return x + {i}   \n\n\n"
        f"你好，世界 🙂 café {'the and ' * 60}{i}{i}{i}\n"
    )


def test_real_hf_renderer_ids_equal_without_cache(monkeypatch):
    """A generic `hf`-mode model (Qwen3, its tokenizer and chat template):
    every turn of a growing conversation renders to the same ids with the cache
    (reusing the previous turn's) as with it off. Each turn's prompt extends the
    previous one past its generation prompt ("<|im_start|>assistant\n"), so the
    cache reuses ids only up to an added token and encodes the rest."""
    monkeypatch.setattr(ptc, "MIN_CHARS", 1)
    monkeypatch.setattr(ptc, "VERIFY_FIRST", 0)  # compare the cache path itself
    tok = get_tokenizer(QWEN)
    renderers = [
        HfRenderer(
            VllmConfig(
                model_config=ModelConfig(QWEN, renderer_prefix_token_cache_tokens=cap),
                device_config=DeviceConfig(device="cpu"),
            ),
            tok,
        )
        for cap in (CAP, 0)
    ]
    cache = renderers[0]._prefix_token_cache
    assert cache is not None and renderers[1]._prefix_token_cache is None
    encoded: list[int] = []
    real = cache._backend.encode_batch_fast

    def counting(pieces, **kw):
        encoded.append(sum(len(p) for p in pieces))
        return real(pieces, **kw)

    cache._backend.encode_batch_fast = counting
    params = ChatParams(chat_template_kwargs={"add_generation_prompt": True})
    try:
        messages: list[ConversationMessage] = []
        for i in range(6):
            messages.append({"role": "user", "content": _qwen_user(i)})
            cached, plain = (
                r.render_messages(list(messages), params)[1].get("prompt_token_ids")
                for r in renderers
            )
            assert cached == plain, f"turn {i}"
            messages.append(
                {"role": "assistant", "content": f"<think>\nx {i}\n</think>\n\nok {i}"}
            )
        assert cache.enabled and len(encoded) == 6
        # Without reuse the sixth turn would encode about six turns of text.
        assert encoded[-1] < 2 * encoded[0]
        # a cached text whose last piece the next text extends mid-word
        base = "hello wor<|im_end|>\n\n  x"
        for text in [base, base + "yz world\n\n\n", base + "<|im_end|>abc"]:
            assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    finally:
        for r in renderers:
            r.shutdown()
