# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import pickle
import threading
from copy import deepcopy
from unittest.mock import patch

import pytest
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from transformers import AutoTokenizer, TokenizersBackend

from vllm.renderers.hf import tokenize_prompt
from vllm.renderers.params import TokenizeParams
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.hf import (
    CachedHfTokenizer,
    ThreadSafeHFTokenizerMixin,
    _has_standard_hf_encode,
    _try_parallel_encode_ids,
    encode_with_special_tokens_mask,
    get_cached_tokenizer,
    maybe_make_thread_pool,
)


@pytest.fixture
def local_tokenizer_dir(tmp_path):
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path)
    return tmp_path


def test_cached_tokenizer_ignores_unrelated_jinja(local_tokenizer_dir):
    template = "{{ messages[0].content }}"
    (local_tokenizer_dir / "custom_chat.jinja").write_text(template)

    tokenizer = CachedHfTokenizer.from_pretrained(local_tokenizer_dir)
    assert tokenizer.chat_template is None


def test_cached_tokenizer_preserves_standard_chat_template(local_tokenizer_dir):
    (local_tokenizer_dir / "chat_template.jinja").write_text("standard")
    (local_tokenizer_dir / "custom_chat.jinja").write_text("fallback")

    tokenizer = CachedHfTokenizer.from_pretrained(local_tokenizer_dir)
    assert tokenizer.chat_template == "standard"


@pytest.mark.parametrize("wrapper", ["cached", "pooled", "recached"])
def test_special_tokens_mask_survives_wrapping_and_pickle(local_tokenizer_dir, wrapper):
    tokenizer = CachedHfTokenizer.from_pretrained(
        local_tokenizer_dir, bos_token="[BOS]", add_bos_token=True
    )
    if wrapper == "pooled":
        tokenizer = maybe_make_thread_pool(tokenizer, copies=2)
    elif wrapper == "recached":
        tokenizer = get_cached_tokenizer(tokenizer)

    expected_ids = tokenizer.encode("prompt")
    for candidate in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        encoding = encode_with_special_tokens_mask(candidate, "prompt")
        assert encoding["input_ids"] == expected_ids
        assert encoding["special_tokens_mask"] == [1, 0]


@pytest.mark.parametrize(
    ("model_id", "trust_remote_code"),
    [("openai-community/gpt2", False), ("zai-org/chatglm3-6b", True)],
)
def test_cached_tokenizer(model_id: str, trust_remote_code: bool):
    reference_tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=trust_remote_code
    )
    reference_tokenizer.add_special_tokens({"cls_token": "<CLS>"})
    reference_tokenizer.add_special_tokens({"additional_special_tokens": ["<SEP>"]})

    cached_tokenizer = get_cached_tokenizer(deepcopy(reference_tokenizer))
    _check_consistency(cached_tokenizer, reference_tokenizer)

    pickled_tokenizer = pickle.dumps(cached_tokenizer)
    unpickled_tokenizer = pickle.loads(pickled_tokenizer)
    _check_consistency(unpickled_tokenizer, reference_tokenizer)


def test_mask_request_preserves_legacy_proxy_encoding(local_tokenizer_dir):
    class LegacyTokenizer:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def __getattr__(self, name):
            return getattr(self.tokenizer, name)

        def __call__(self, text):
            return self.tokenizer(text)

    tokenizer = CachedHfTokenizer.from_pretrained(local_tokenizer_dir)
    encoding = encode_with_special_tokens_mask(LegacyTokenizer(tokenizer), "prompt")
    assert encoding == tokenizer("prompt")
    assert "special_tokens_mask" not in encoding


def _check_consistency(target: TokenizerLike, expected: TokenizerLike):
    assert isinstance(target, type(expected))

    # Cached attributes
    assert target.all_special_ids == expected.all_special_ids
    assert target.all_special_tokens == expected.all_special_tokens
    assert target.get_vocab() == expected.get_vocab()
    assert len(target) == len(expected)

    # Other attributes
    assert getattr(target, "padding_side", None) == getattr(
        expected, "padding_side", None
    )

    assert target.encode("prompt") == expected.encode("prompt")


@pytest.mark.parametrize("model_id", ["openai-community/gpt2"])
def test_thread_pool_tokenizer_pickle(model_id: str):
    """Regression test for issue #45433: the thread-pool tokenizer wrapper
    reconstructs through maybe_make_thread_pool on unpickling, which used to
    fall off the end and return None."""
    reference_tokenizer = AutoTokenizer.from_pretrained(model_id)

    pooled_tokenizer = maybe_make_thread_pool(deepcopy(reference_tokenizer))
    assert pooled_tokenizer is not None
    assert isinstance(pooled_tokenizer, ThreadSafeHFTokenizerMixin)

    unpickled_tokenizer = pickle.loads(pickle.dumps(pooled_tokenizer))
    assert unpickled_tokenizer is not None
    assert isinstance(unpickled_tokenizer, ThreadSafeHFTokenizerMixin)
    assert unpickled_tokenizer.encode("prompt") == reference_tokenizer.encode("prompt")  # type: ignore[attr-defined]

    # Idempotence: wrapping an already-pooled tokenizer returns it unchanged.
    assert maybe_make_thread_pool(pooled_tokenizer) is pooled_tokenizer  # type: ignore[type-var]


@pytest.mark.parametrize("model_id", ["openai-community/gpt2"])
def test_cached_tokenizer_max_token_id_is_a_valid_id(model_id: str):
    """max_token_id is the largest valid id, one less than vocab_size."""
    reference_tokenizer = AutoTokenizer.from_pretrained(model_id)
    cached_tokenizer = get_cached_tokenizer(deepcopy(reference_tokenizer))

    expected = max(
        max(reference_tokenizer.get_vocab().values()),
        reference_tokenizer.vocab_size - 1,
    )
    assert cached_tokenizer.max_token_id == expected
    assert cached_tokenizer.max_token_id == max(
        reference_tokenizer.get_vocab().values()
    )


def _make_bpe_tokenizer(
    *,
    added_tokens: list[str | AddedToken] | None = None,
    pre_tokenizer=None,
    normalizer=None,
    add_bos_template: bool = False,
    **backend_kwargs,
) -> TokenizersBackend:
    """Build an offline byte-level BPE tokenizer that handles arbitrary UTF-8."""
    alphabet = list(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    merges = [("h", "e"), ("he", "l"), ("l", "o"), ("Ġ", "w")]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = (
        pre_tokenizers.ByteLevel(add_prefix_space=False)
        if pre_tokenizer is None
        else pre_tokenizer
    )
    if normalizer is not None:
        backend.normalizer = normalizer
    backend.decoder = decoders.ByteLevel()
    if added_tokens is None:
        added_tokens = [
            AddedToken("<|im_start|>", special=True, normalized=False),
            AddedToken("<|im_end|>", special=True, normalized=False),
        ]
    if add_bos_template:
        added_tokens = [
            AddedToken("<|bos|>", special=True, normalized=False),
            *added_tokens,
        ]
    backend.add_tokens(added_tokens)
    if add_bos_template:
        bos_id = backend.token_to_id("<|bos|>")
        assert bos_id is not None
        backend.post_processor = processors.TemplateProcessing(
            single="<|bos|> $A",
            special_tokens=[("<|bos|>", bos_id)],
        )
    return TokenizersBackend(tokenizer_object=backend, **backend_kwargs)


def _long_multiturn_prompt(turns: int = 80) -> str:
    body = (
        "hello world! 中文测试 🚀 line1\r\nline2\n"
        '{"key": "value", "nums": [1, 2, 3]} ' * 8
    )
    return "".join(
        f"<|im_start|>user\nTurn {i}: {body}<|im_end|>\n" for i in range(turns)
    )


@pytest.mark.parametrize("truncation_side", ["right", "left"])
@pytest.mark.parametrize("return_attention_mask", [None, True, False])
def test_parallel_fast_encode_and_native_call_contract(
    truncation_side, return_attention_mask
):
    raw = _make_bpe_tokenizer(truncation_side=truncation_side)
    cached = get_cached_tokenizer(deepcopy(raw))
    text = _long_multiturn_prompt()

    assert _try_parallel_encode_ids(cached, text, {}) is not None

    assert cached.encode(text) == raw.encode(text)
    assert cached.encode(text, add_special_tokens=False) == raw.encode(
        text, add_special_tokens=False
    )
    assert cached.encode(text, truncation=True, max_length=256) == raw.encode(
        text, truncation=True, max_length=256
    )

    # Public __call__ must preserve native HF fast BatchEncoding contract.
    call_kwargs: dict[str, object] = {"truncation": True, "max_length": 256}
    if return_attention_mask is not None:
        call_kwargs["return_attention_mask"] = return_attention_mask
    got = cached(text, **call_kwargs)
    expected = raw(text, **call_kwargs)
    assert dict(got) == dict(expected)
    assert got.is_fast is True
    assert got.encodings is not None and expected.encodings is not None
    assert got.encodings[0].offsets == expected.encodings[0].offsets
    assert got.tokens() == expected.tokens()
    for return_type_ids in (False, True):
        assert dict(cached(text, return_token_type_ids=return_type_ids)) == dict(
            raw(text, return_token_type_ids=return_type_ids)
        )


def test_parallel_fast_overlapping_added_tokens():
    tokens = [
        AddedToken(t, special=True, normalized=False)
        for t in ("ab", "bc", "abc", "<|im_start|>", "<|im_start|>user")
    ]
    raw = _make_bpe_tokenizer(added_tokens=tokens)
    cached = get_cached_tokenizer(deepcopy(raw))
    unit = "<|im_start|>user hello abc abbc <|im_start|>bcde " * 80
    text = unit * 10

    assert _try_parallel_encode_ids(cached, text, {}) is not None
    assert cached.encode(text) == raw.encode(text)
    assert cached(text)["input_ids"] == raw(text)["input_ids"]


def test_parallel_fast_added_token_mutation_invalidates_cache():
    raw = _make_bpe_tokenizer()
    cached = get_cached_tokenizer(deepcopy(raw))
    text = _long_multiturn_prompt()

    assert cached.encode(text) == raw.encode(text)

    # Adding a safe token refreshes the cached pattern and stays exact.
    new_tok = AddedToken("<|tool|>", special=True, normalized=False)
    raw._tokenizer.add_tokens([new_tok])
    cached._tokenizer.add_tokens([new_tok])
    text_with_tool = text.replace("Turn ", "<|tool|>Turn ")
    assert _try_parallel_encode_ids(cached, text_with_tool, {}) is not None
    assert cached.encode(text_with_tool) == raw.encode(text_with_tool)

    # Updating an existing token in-place with lstrip=True must immediately
    # invalidate the cached pattern and fall back to super().
    unsafe_tok = AddedToken("<|im_start|>", special=True, lstrip=True, normalized=False)
    raw._tokenizer.add_tokens([unsafe_tok])
    cached._tokenizer.add_tokens([unsafe_tok])
    spaced = text.replace("<|im_start|>", "   <|im_start|>")
    assert _try_parallel_encode_ids(cached, spaced, {}) is None
    assert cached.encode(spaced) == raw.encode(spaced)


@pytest.mark.parametrize("mode", ["cached", "pooled_single"])
def test_parallel_fast_split_special_tokens_state_recovery(mode):
    """A short call with split_special_tokens=True sets Rust encode_special_tokens;
    the next long default call must fall back to resync, then fast-path resumes."""
    raw = _make_bpe_tokenizer()
    tok = get_cached_tokenizer(deepcopy(raw))
    if mode == "pooled_single":
        tok = maybe_make_thread_pool(tok, copies=1)
    long_text = "x" * 4096 + "<|im_start|>" + "y" * 12288
    expected = raw.encode(long_text, add_special_tokens=False)
    im_start_id = raw._tokenizer.token_to_id("<|im_start|>")
    assert expected[4096] == im_start_id
    assert len(expected) == 16385

    # Pollute Rust encode_special_tokens via a short fallback call.
    raw("<|im_start|>", split_special_tokens=True)
    tok("<|im_start|>", split_special_tokens=True)

    fast_outputs: list[list[int] | None] = []

    def _spy(*args, **kwargs):
        res = _try_parallel_encode_ids(*args, **kwargs)
        fast_outputs.append(res)
        return res

    with patch("vllm.tokenizers.hf._try_parallel_encode_ids", _spy):
        # First long call after pollution must fall back (None) to resync Rust state.
        first = tok.encode(long_text, add_special_tokens=False)
        # Second long call on the now-clean backend must hit the fast path.
        second = tok.encode(long_text, add_special_tokens=False)

    assert fast_outputs[0] is None
    assert fast_outputs[1] == expected
    assert first == expected
    assert second == expected
    assert tok(long_text, add_special_tokens=False)["input_ids"] == expected


def test_parallel_fast_post_processor_in_place_mutation():
    """Mutating backend_tokenizer.post_processor in place must immediately
    invalidate cached structural admission without replacing _tokenizer."""
    raw = _make_bpe_tokenizer()
    cached = get_cached_tokenizer(deepcopy(raw))
    text = _long_multiturn_prompt()
    im_start_id = raw._tokenizer.token_to_id("<|im_start|>")
    assert im_start_id is not None

    # 1. Start on default identity template: add_special_tokens=True hits fast path.
    assert _try_parallel_encode_ids(cached, text, {"add_special_tokens": True}) == (
        raw.encode(text, add_special_tokens=True)
    )

    # 2. Switch same backend in place to a BOS-injecting TemplateProcessing.
    bos_proc = processors.TemplateProcessing(
        single="<|im_start|> $A",
        special_tokens=[("<|im_start|>", im_start_id)],
    )
    raw._tokenizer.post_processor = deepcopy(bos_proc)
    cached._tokenizer.post_processor = bos_proc
    assert _try_parallel_encode_ids(cached, text, {"add_special_tokens": True}) is None
    assert cached.encode(text, add_special_tokens=True) == raw.encode(
        text, add_special_tokens=True
    )
    assert cached.encode(text, add_special_tokens=True)[:2] == [
        im_start_id,
        im_start_id,
    ]
    assert _try_parallel_encode_ids(cached, text, {"add_special_tokens": False}) == (
        raw.encode(text, add_special_tokens=False)
    )

    # 3. Switch back in place to identity template: fast path re-enables.
    id_proc = processors.TemplateProcessing(single="$A", special_tokens=[])
    raw._tokenizer.post_processor = deepcopy(id_proc)
    cached._tokenizer.post_processor = id_proc
    assert _try_parallel_encode_ids(cached, text, {"add_special_tokens": True}) == (
        raw.encode(text, add_special_tokens=True)
    )


def test_parallel_fast_template_duplicate_sequence_fallback():
    """TemplateProcessing(single='$A $A') executes per chunk even when
    add_special_tokens=False and must fall back so output stays X Y X Y."""
    raw = _make_bpe_tokenizer()
    dup_proc = processors.TemplateProcessing(single="$A $A", special_tokens=[])
    raw._tokenizer.post_processor = dup_proc
    cached = get_cached_tokenizer(deepcopy(raw))
    text = "x" * 4096 + "<|im_start|>" + "y" * 12288

    for ast in (False, True):
        assert (
            _try_parallel_encode_ids(cached, text, {"add_special_tokens": ast}) is None
        )
        assert cached.encode(text, add_special_tokens=ast) == raw.encode(
            text, add_special_tokens=ast
        )


@pytest.mark.parametrize(
    ("builder_kwargs", "encode_kwargs", "expect_fast"),
    [
        ({"pre_tokenizer": pre_tokenizers.ByteLevel(add_prefix_space=True)}, {}, False),
        ({"pre_tokenizer": pre_tokenizers.Metaspace()}, {}, False),
        ({"normalizer": normalizers.Prepend("▁")}, {}, False),
        ({"normalizer": normalizers.NFC()}, {}, True),
        ({"add_bos_template": True}, {"add_special_tokens": True}, False),
        ({"add_bos_template": True}, {"add_special_tokens": False}, True),
    ],
)
def test_parallel_fast_structural_guards(builder_kwargs, encode_kwargs, expect_fast):
    raw = _make_bpe_tokenizer(**builder_kwargs)
    cached = get_cached_tokenizer(deepcopy(raw))
    text = _long_multiturn_prompt()

    fast_ids = _try_parallel_encode_ids(cached, text, encode_kwargs)
    assert (fast_ids is not None) is expect_fast
    assert cached.encode(text, **encode_kwargs) == raw.encode(text, **encode_kwargs)


@pytest.mark.parametrize(
    ("text_override", "kwargs"),
    [
        ("<|im_start|>short<|im_end|>", {}),
        (None, {"padding": True}),
        (None, {"return_tensors": "pt"}),
        (None, {"split_special_tokens": True}),
        (None, {"truncation": True}),  # missing max_length
        (None, {"unknown_kwarg": 1}),
    ],
)
def test_parallel_fast_kwarg_and_length_fallbacks(text_override, kwargs):
    raw = _make_bpe_tokenizer(pad_token="<|im_end|>")
    cached = get_cached_tokenizer(deepcopy(raw))
    text = text_override if text_override is not None else _long_multiturn_prompt()

    assert _try_parallel_encode_ids(cached, text, kwargs) is None
    if "unknown_kwarg" not in kwargs and kwargs.get("return_tensors") != "pt":
        assert cached.encode(text, **kwargs) == raw.encode(text, **kwargs)
    elif kwargs.get("return_tensors") == "pt":
        assert (
            cached.encode(text, **kwargs).tolist()
            == raw.encode(text, **kwargs).tolist()
        )


def test_parallel_fast_attr_and_instance_override_fallbacks():
    raw = _make_bpe_tokenizer()
    text = _long_multiturn_prompt()

    # split_special_tokens=True attribute disables fast path.
    raw_split = deepcopy(raw)
    raw_split.split_special_tokens = True
    cached_split = get_cached_tokenizer(deepcopy(raw_split))
    assert _try_parallel_encode_ids(cached_split, text, {}) is None
    assert cached_split.encode(text) == raw_split.encode(text)

    # Instance-level method override in __dict__ disables fast path.
    cached_override = get_cached_tokenizer(deepcopy(raw))
    cached_override._encode_plus = cached_override._encode_plus  # type: ignore[method-assign]
    assert _try_parallel_encode_ids(cached_override, text, {}) is None
    assert cached_override.encode(text) == raw.encode(text)


def test_parallel_fast_pre_tokenizer_and_normalizer_in_place_mutation():
    """In-place pre_tokenizer / normalizer swaps on the same Rust backend must
    immediately toggle fast-path admission and preserve exact HF outputs."""
    raw = _make_bpe_tokenizer()
    cached = get_cached_tokenizer(deepcopy(raw))
    text = _long_multiturn_prompt()

    assert _try_parallel_encode_ids(cached, text, {}) == raw.encode(text)

    # Swap pre_tokenizer to ByteLevel(add_prefix_space=True) -> must fall back.
    prefix_pre = pre_tokenizers.ByteLevel(add_prefix_space=True)
    raw._tokenizer.pre_tokenizer = deepcopy(prefix_pre)
    cached._tokenizer.pre_tokenizer = prefix_pre
    assert _try_parallel_encode_ids(cached, text, {}) is None
    assert cached.encode(text) == raw.encode(text)

    # Restore safe pre_tokenizer -> fast path re-enables.
    safe_pre = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw._tokenizer.pre_tokenizer = deepcopy(safe_pre)
    cached._tokenizer.pre_tokenizer = safe_pre
    assert _try_parallel_encode_ids(cached, text, {}) == raw.encode(text)

    # Swap normalizer to Prepend("▁") -> must fall back, then NFC -> re-enables.
    prepend_norm = normalizers.Prepend("▁")
    raw._tokenizer.normalizer = deepcopy(prepend_norm)
    cached._tokenizer.normalizer = prepend_norm
    assert _try_parallel_encode_ids(cached, text, {}) is None
    assert cached.encode(text) == raw.encode(text)

    nfc_norm = normalizers.NFC()
    raw._tokenizer.normalizer = deepcopy(nfc_norm)
    cached._tokenizer.normalizer = nfc_norm
    assert _try_parallel_encode_ids(cached, text, {}) == raw.encode(text)


@pytest.mark.parametrize("override_scope", ["class", "instance"])
@pytest.mark.parametrize("truncation_side", ["right", "left"])
def test_parallel_fast_custom_truncation_strategy_fallback(
    override_scope, truncation_side
):
    """Overriding _get_padding_truncation_strategies (class or instance) must
    disable the parallel fast path so effective max_length overrides apply."""
    text = "x" * 4096 + "<|im_start|>" + "y" * 12288

    # Standard backend still hits fast path and returns 16 tokens.
    std_raw = _make_bpe_tokenizer(truncation_side=truncation_side)
    std_cached = get_cached_tokenizer(deepcopy(std_raw))
    std_fast = _try_parallel_encode_ids(
        std_cached,
        text,
        {"add_special_tokens": False, "truncation": True, "max_length": 16},
    )
    assert std_fast is not None and len(std_fast) == 16
    assert std_cached.encode(
        text, add_special_tokens=False, truncation=True, max_length=16
    ) == std_raw.encode(text, add_special_tokens=False, truncation=True, max_length=16)

    if override_scope == "class":

        class ClampingTokenizer(TokenizersBackend):
            def _get_padding_truncation_strategies(self, *args, **kwargs):
                pad_s, trunc_s, max_len, kw = (
                    super()._get_padding_truncation_strategies(*args, **kwargs)
                )
                if max_len is not None:
                    max_len = 8
                return pad_s, trunc_s, max_len, kw

        base = _make_bpe_tokenizer(truncation_side=truncation_side)
        raw = ClampingTokenizer(
            tokenizer_object=deepcopy(base._tokenizer),
            truncation_side=truncation_side,
        )
        cached = get_cached_tokenizer(deepcopy(raw))
        assert not _has_standard_hf_encode(cached)
    else:
        raw = _make_bpe_tokenizer(truncation_side=truncation_side)
        cached = get_cached_tokenizer(deepcopy(raw))

        def _make_clamp(orig_fn):
            def _clamped(*args, **kwargs):
                pad_s, trunc_s, max_len, kw = orig_fn(*args, **kwargs)
                if max_len is not None:
                    max_len = 8
                return pad_s, trunc_s, max_len, kw

            return _clamped

        raw._get_padding_truncation_strategies = _make_clamp(  # type: ignore[method-assign]
            raw._get_padding_truncation_strategies
        )
        cached._get_padding_truncation_strategies = _make_clamp(  # type: ignore[method-assign]
            cached._get_padding_truncation_strategies
        )
        assert (
            _try_parallel_encode_ids(
                cached,
                text,
                {"add_special_tokens": False, "truncation": True, "max_length": 16},
            )
            is None
        )

    expected = raw.encode(
        text, add_special_tokens=False, truncation=True, max_length=16
    )
    got = cached.encode(text, add_special_tokens=False, truncation=True, max_length=16)
    assert len(expected) == 8
    assert got == expected


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"padding": None},
        {"truncation": True, "max_length": 16, "stride": None},
        {"truncation": True, "max_length": 16, "stride": False},
    ],
)
def test_parallel_fast_explicit_none_padding_and_stride_match_native_errors(bad_kwargs):
    """Explicit padding=None or non-int stride must fall back to HF so long
    inputs raise the exact same exception type as short native calls."""
    raw = _make_bpe_tokenizer(pad_token="<|im_end|>")
    cached = get_cached_tokenizer(deepcopy(raw))
    short_text = "<|im_start|>hi<|im_end|>"
    long_text = "x" * 4096 + "<|im_start|>" + "y" * 12288

    assert _try_parallel_encode_ids(cached, long_text, bad_kwargs) is None

    if bad_kwargs.get("stride") is False:
        assert cached.encode(long_text, **bad_kwargs) == raw.encode(
            long_text, **bad_kwargs
        )
        return

    with pytest.raises(Exception) as short_exc:
        raw.encode(short_text, **bad_kwargs)
    with pytest.raises(type(short_exc.value)):
        raw.encode(long_text, **bad_kwargs)
    with pytest.raises(type(short_exc.value)):
        cached.encode(long_text, **bad_kwargs)


def test_parallel_fast_tokenize_prompt_preserves_custom_call_and_input_mode():
    """tokenize_prompt must only use the parallel ID helper when the backend
    admits it; custom __call__ and _switch_to_input_mode overrides must keep
    going through native tokenizer(text, **kwargs)."""
    base = _make_bpe_tokenizer()
    im_start_id = base._tokenizer.token_to_id("<|im_start|>")
    im_end_id = base._tokenizer.token_to_id("<|im_end|>")
    assert im_start_id is not None and im_end_id is not None

    # (a) Subclass overriding __call__ to prepend a fixed prefix token ID.
    class PrefixCallTokenizer(TokenizersBackend):
        def __call__(self, *args, **kwargs):
            enc = super().__call__(*args, **kwargs)
            enc["input_ids"] = [im_end_id, *enc["input_ids"]]
            return enc

    prefix_raw = PrefixCallTokenizer(tokenizer_object=deepcopy(base._tokenizer))
    prefix_cached = get_cached_tokenizer(deepcopy(prefix_raw))
    for sample in ("short text", _long_multiturn_prompt()):
        p_no_off = TokenizeParams(max_total_tokens=None, add_special_tokens=False)
        p_with_off = TokenizeParams(
            max_total_tokens=None, add_special_tokens=False, retain_token_offsets=True
        )
        got_no_off = tokenize_prompt(
            prefix_cached, {"prompt": sample}, p_no_off, want_offsets=False
        )
        got_with_off = tokenize_prompt(
            prefix_cached, {"prompt": sample}, p_with_off, want_offsets=True
        )
        ref_ids = prefix_raw(sample, **p_no_off.get_encode_kwargs())["input_ids"]
        assert got_no_off["prompt_token_ids"] == ref_ids
        assert got_with_off["prompt_token_ids"] == ref_ids

    # (b) Subclass overriding _switch_to_input_mode (simulating MBartTokenizer
    # switching from target-language post-processor back to source language).
    src_proc = processors.TemplateProcessing(
        single="$A <|im_start|>", special_tokens=[("<|im_start|>", im_start_id)]
    )
    tgt_proc = processors.TemplateProcessing(
        single="$A <|im_end|>", special_tokens=[("<|im_end|>", im_end_id)]
    )

    class LangModeTokenizer(TokenizersBackend):
        def _switch_to_input_mode(self):
            self._tokenizer.post_processor = deepcopy(src_proc)

    lang_raw = LangModeTokenizer(tokenizer_object=deepcopy(base._tokenizer))
    lang_raw._tokenizer.post_processor = deepcopy(tgt_proc)
    lang_cached = get_cached_tokenizer(deepcopy(lang_raw))
    params = TokenizeParams(max_total_tokens=None, add_special_tokens=True)
    ref_lang_ids = lang_raw("hello world", **params.get_encode_kwargs())["input_ids"]
    got_lang = tokenize_prompt(
        lang_cached, {"prompt": "hello world"}, params, want_offsets=False
    )
    assert got_lang["prompt_token_ids"] == ref_lang_ids
    assert got_lang["prompt_token_ids"][-1] == im_start_id


def test_parallel_fast_hf_renderer_and_offsets():
    raw = _make_bpe_tokenizer()
    cached = get_cached_tokenizer(deepcopy(raw))
    pooled = maybe_make_thread_pool(deepcopy(cached), copies=2)
    text = _long_multiturn_prompt()

    # 1. Pure-ID tokenize_prompt hits fast path on cached and pooled tokenizers
    # and matches parent-commit native raw(text, **kwargs)["input_ids"].
    params = TokenizeParams(max_total_tokens=16384, add_special_tokens=False)
    expected_ids = raw(text, **params.get_encode_kwargs())["input_ids"]

    fast_outputs: list[list[int] | None] = []

    def _recording_parallel(*args, **kwargs):
        res = _try_parallel_encode_ids(*args, **kwargs)
        fast_outputs.append(res)
        return res

    with patch("vllm.tokenizers.hf._try_parallel_encode_ids", _recording_parallel):
        rendered_cached = tokenize_prompt(cached, {"prompt": text}, params)
        rendered_pooled = tokenize_prompt(pooled, {"prompt": text}, params)
    assert fast_outputs == [expected_ids, expected_ids]
    assert rendered_cached["prompt_token_ids"] == expected_ids
    assert rendered_pooled["prompt_token_ids"] == expected_ids

    # 2. Long-text retain_token_offsets=True must preserve native offsets via __call__.
    offset_params = TokenizeParams(max_total_tokens=None, retain_token_offsets=True)
    got_offsets = tokenize_prompt(
        cached, {"prompt": text}, offset_params, want_offsets=True
    )
    ref_offsets = tokenize_prompt(
        raw, {"prompt": text}, offset_params, want_offsets=True
    )
    assert got_offsets["prompt_token_ids"] == ref_offsets["prompt_token_ids"]
    assert got_offsets["prompt_token_offsets"] == ref_offsets["prompt_token_offsets"]
    assert len(got_offsets["prompt_token_offsets"]) == len(
        got_offsets["prompt_token_ids"]
    )


def test_parallel_fast_wrapping_copy_and_pickle():
    raw = _make_bpe_tokenizer()
    cached = get_cached_tokenizer(deepcopy(raw))
    reverse_wrapped = get_cached_tokenizer(maybe_make_thread_pool(deepcopy(raw), 2))
    text = _long_multiturn_prompt()
    params = TokenizeParams(max_total_tokens=16384, add_special_tokens=False)
    expected_ids = raw(text, **params.get_encode_kwargs())["input_ids"]

    # Reverse wrapping (cache around pool) disables outer fast path safely.
    assert not _has_standard_hf_encode(reverse_wrapped)
    assert reverse_wrapped.encode(text, **params.get_encode_kwargs()) == expected_ids
    assert (
        tokenize_prompt(reverse_wrapped, {"prompt": text}, params)["prompt_token_ids"]
        == expected_ids
    )

    # Shallow copy, deep copy, and pickle all preserve exact long encoding
    # and hit the parallel fast path.
    for variant in (
        copy.copy(cached),
        copy.deepcopy(cached),
        pickle.loads(pickle.dumps(cached)),
    ):
        assert (
            _try_parallel_encode_ids(variant, text, params.get_encode_kwargs())
            == expected_ids
        )
        assert variant.encode(text, **params.get_encode_kwargs()) == expected_ids


def test_parallel_fast_concurrent_pool_interleaving():
    """Concurrent threads interleaving short fallback mutations and long encodes
    through TokenizerPool must complete cleanly and remain bit-exact."""
    raw = _make_bpe_tokenizer(pad_token="<|im_end|>")
    pooled = maybe_make_thread_pool(get_cached_tokenizer(deepcopy(raw)), copies=2)
    long_text = "x" * 4096 + "<|im_start|>" + "y" * 12288
    expected = raw.encode(long_text, add_special_tokens=False)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []
    counts = {"short": 0, "long": 0, "fast_hits": 0}
    lock = threading.Lock()

    def _counting_parallel(*args, **kwargs):
        res = _try_parallel_encode_ids(*args, **kwargs)
        if res is not None:
            with lock:
                counts["fast_hits"] += 1
        return res

    def short_worker():
        try:
            barrier.wait(timeout=5)
            for _ in range(15):
                pooled("<|im_start|>", split_special_tokens=True)
                pooled(
                    ["<|im_start|>hi", "<|im_start|>hello world"],
                    truncation=True,
                    padding="max_length",
                    max_length=16,
                )
                counts["short"] += 1
        except BaseException as exc:
            errors.append(exc)

    def long_worker():
        try:
            barrier.wait(timeout=5)
            for _ in range(15):
                assert pooled.encode(long_text, add_special_tokens=False) == expected
                counts["long"] += 1
        except BaseException as exc:
            errors.append(exc)

    with patch("vllm.tokenizers.hf._try_parallel_encode_ids", _counting_parallel):
        t1 = threading.Thread(target=short_worker)
        t2 = threading.Thread(target=long_worker)
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)
    assert not t1.is_alive()
    assert not t2.is_alive()
    assert not errors
    assert counts["short"] == 15
    assert counts["long"] == 15
    assert counts["fast_hits"] >= 1


def test_parallel_fast_survives_prior_truncation_and_padding():
    """HF leaves backend truncation/padding enabled after fallback calls;
    subsequent long prompts must still hit the parallel fast path cleanly."""
    raw = _make_bpe_tokenizer(pad_token="<|im_end|>")
    cached = get_cached_tokenizer(deepcopy(raw))
    short_a = "<|im_start|>hi<|im_end|>"
    short_b = "<|im_start|>hello world<|im_end|>"
    long_text = _long_multiturn_prompt()

    # A short fallback call leaves Rust backend truncation and padding active.
    raw([short_a, short_b], truncation=True, padding="max_length", max_length=16)
    cached([short_a, short_b], truncation=True, padding="max_length", max_length=16)
    assert cached._tokenizer.truncation is not None
    assert cached._tokenizer.padding is not None

    # Subsequent long prompt must still take the fast path and match HF exactly.
    fast_ids = _try_parallel_encode_ids(
        cached,
        long_text,
        {"truncation": True, "max_length": 512},
    )
    expected = raw.encode(long_text, truncation=True, max_length=512)
    assert fast_ids == expected
    assert cached.encode(long_text) == raw.encode(long_text)


def test_parallel_fast_compositional_proxy_not_bypassed():
    """A compositional __getattr__ proxy wrapping a cached tokenizer (and a
    proxy-like TokenizersBackend subclass inside a pool) must not leak the
    inner fast helper into tokenize_prompt."""
    raw = _make_bpe_tokenizer()
    cached = get_cached_tokenizer(deepcopy(raw))
    im_end_id = raw._tokenizer.token_to_id("<|im_end|>")
    assert im_end_id is not None

    class PrefixProxy:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __call__(self, text, **kwargs):
            enc = self._inner(text, **kwargs)
            enc["input_ids"] = [im_end_id, *enc["input_ids"]]
            return enc

    proxy = PrefixProxy(cached)
    params = TokenizeParams(max_total_tokens=None, add_special_tokens=False)
    for sample in ("short text", _long_multiturn_prompt()):
        expected = proxy(sample, **params.get_encode_kwargs())["input_ids"]
        got = tokenize_prompt(proxy, {"prompt": sample}, params, want_offsets=False)
        assert got["prompt_token_ids"] == expected
        assert got["prompt_token_ids"][0] == im_end_id

    # Compositional __getattr__ proxy subclass inside TokenizerPool must also
    # keep its own __call__ without leaking _inner_cached._encode_input_ids_only.
    class PooledPrefixProxy(TokenizersBackend):
        def __init__(self, tokenizer_object, inner_cached):
            self._inner_cached = inner_cached
            super().__init__(tokenizer_object=tokenizer_object)

        def __getattr__(self, name):
            inner = self.__dict__.get("_inner_cached")
            if inner is None:
                raise AttributeError(name)
            return getattr(inner, name)

        def __call__(self, text, **kwargs):
            enc = super().__call__(text, **kwargs)
            enc["input_ids"] = [im_end_id, *enc["input_ids"]]
            return enc

    pooled_proxy = maybe_make_thread_pool(
        PooledPrefixProxy(deepcopy(raw._tokenizer), deepcopy(cached)), copies=2
    )
    long_text = _long_multiturn_prompt()
    expected_sub = pooled_proxy(long_text, **params.get_encode_kwargs())["input_ids"]
    got_sub = tokenize_prompt(
        pooled_proxy, {"prompt": long_text}, params, want_offsets=False
    )
    assert got_sub["prompt_token_ids"] == expected_sub
    assert got_sub["prompt_token_ids"][0] == im_end_id


def test_parallel_fast_pool_copies2_single_borrow_self_heals():
    """With copies=2, polluting copy A via split_special_tokens=True must heal
    copy A inside the same borrow cycle on its fallback, so subsequent long
    tokenize_prompt calls stay on the fast path instead of thrashing."""
    raw = _make_bpe_tokenizer()
    pooled = maybe_make_thread_pool(get_cached_tokenizer(deepcopy(raw)), copies=2)
    long_text = "x" * 4096 + "<|im_start|>" + "y" * 12288
    params = TokenizeParams(max_total_tokens=None, add_special_tokens=False)
    expected = raw(long_text, **params.get_encode_kwargs())["input_ids"]

    # Pollute copy A (first in FIFO queue).
    pooled("<|im_start|>", split_special_tokens=True)

    outcomes: list[bool] = []

    def _spy(*args, **kwargs):
        res = _try_parallel_encode_ids(*args, **kwargs)
        outcomes.append(res is not None)
        return res

    with patch("vllm.tokenizers.hf._try_parallel_encode_ids", _spy):
        for _ in range(4):
            got = tokenize_prompt(
                pooled, {"prompt": long_text}, params, want_offsets=False
            )
            assert got["prompt_token_ids"] == expected

    # Call 1 hits clean B (True), call 2 probes polluted A (False) and heals A
    # in the same borrow cycle, calls 3 & 4 hit B and now-clean A (True, True).
    assert outcomes == [True, False, True, True]
