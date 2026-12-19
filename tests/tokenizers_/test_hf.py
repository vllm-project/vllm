# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace

import pytest
import tokenizers as tk
from tokenizers import AddedToken, Tokenizer, normalizers, pre_tokenizers, processors
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, TokenizersBackend

import vllm.tokenizers.hf as hf_tok
from vllm.renderers.hf import tokenize_prompt
from vllm.renderers.params import TokenizeParams
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.hf import (
    CachedHfTokenizer,
    ThreadSafeHFTokenizerMixin,
    encode_with_special_tokens_mask,
    get_cached_tokenizer,
    maybe_make_thread_pool,
)


@pytest.fixture
def local_tokenizer_dir(tmp_path):
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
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


_SEG = "<|im_start|>user\nhello 中文 🚀 café\r\n\tabcd <|res|><|im_start|><|im_end|>\n"
_LONG = "x" * 4094 + "abcd" + _SEG * 240
_AT, _BL, _TP = AddedToken, pre_tokenizers.ByteLevel, processors.TemplateProcessing
_LSTRIP_TOK = _AT("<|im_start|>", special=True, lstrip=True, normalized=False)
_P_F = TokenizeParams(None, add_special_tokens=False)
_FID = hf_tok._try_parallel_encode_ids


def _bpe_tok(*, bos=False, pre=None, norm=None, post=None, toks=None, m=None, **kw):
    v = {c: i for i, c in enumerate(sorted(_BL.alphabet()))}
    ms = [("h", "e"), ("he", "l"), ("l", "o"), ("Ġ", "w")]
    v.update({a + b: len(v) + i for i, (a, b) in enumerate(ms)})
    b = Tokenizer(tk.models.BPE(vocab=v, merges=ms))
    b.pre_tokenizer = pre or pre_tokenizers.ByteLevel(False)
    if norm is not None:
        b.normalizer = norm
    b.decoder = tk.decoders.ByteLevel()
    ns = (*(["<|bos|>"] * bos), "<|im_start|>", "<|im_start|>user", "<|im_end|>")
    sp = [_AT(t, special=True, normalized=False) for t in (*ns, "ab", "cd", "abcd")]
    b.add_tokens(toks or [*sp, _AT("<|res|>", special=False, normalized=False)])
    if bos or post is not None:
        bid = b.token_to_id("<|bos|>")
        b.post_processor = post or _TP("<|bos|> $A", special_tokens=[("<|bos|>", bid)])
    cls = type("S", (TokenizersBackend,), m) if m else TokenizersBackend
    return cls(tokenizer_object=b, pad_token="<|im_end|>", **kw)


@pytest.mark.parametrize(
    "bos,ast,side,max_len",
    [
        (False, True, "right", None),
        (False, False, "left", 256),
        (True, False, "right", 256),
        (True, True, "left", None),
    ],
)
def test_parallel_fast_parity_and_renderer(bos, ast, side, max_len):
    raw = _bpe_tok(bos=bos, truncation_side=side)
    pooled = maybe_make_thread_pool(
        deepcopy(c := get_cached_tokenizer(deepcopy(raw))), 2
    )
    rev = get_cached_tokenizer(maybe_make_thread_pool(deepcopy(raw), copies=2))
    assert not hf_tok._has_standard_hf_encode(rev)
    kw = {"add_special_tokens": ast, "truncation": bool(max_len), "max_length": max_len}
    assert (_FID(c, _LONG, kw) is not None) is not (bos and ast)
    ref_ids, unp = raw.encode(_LONG, **kw), pickle.loads(pickle.dumps(c))
    for tok in (c, copy(c), deepcopy(c), unp, pooled, rev):
        assert tok.encode(_LONG, **kw) == ref_ids  # type: ignore[attr-defined]
    ckw = {**kw, "return_offsets_mapping": True, "return_attention_mask": ast}
    ckw["return_token_type_ids"] = not ast
    got, ref = c(_LONG, **ckw), raw(_LONG, **ckw)
    assert dict(got) == dict(ref) and got.is_fast and got.tokens() == ref.tokens()
    assert got.encodings[0].offsets == ref.encodings[0].offsets
    b_s = [_LONG, "<|im_start|>user\nshort 中文 🚀 <|res|><|im_end|>"]
    assert dict(c(b_s, padding=True, **ckw)) == dict(raw(b_s, padding=True, **ckw))
    p = TokenizeParams(None, truncate_prompt_tokens=max_len, add_special_tokens=ast)
    pr, ref_p = {"prompt": _LONG}, tokenize_prompt(raw, {"prompt": _LONG}, p)
    assert all(tokenize_prompt(t, pr, p) == ref_p for t in (c, pooled, rev))
    p2 = replace(p, retain_token_offsets=True)
    ref2 = tokenize_prompt(raw, pr, p2, want_offsets=True)
    assert tokenize_prompt(c, pr, p2, want_offsets=True) == ref2


@pytest.mark.parametrize(
    "tok_kw,n_chars,enc_kw,ok",
    [
        ({}, 9500, {}, False),
        ({"pre": pre_tokenizers.ByteLevel(True)}, 0, {}, False),
        ({"pre": pre_tokenizers.Metaspace()}, 0, {}, False),
        ({"norm": normalizers.Prepend("▁")}, 0, {}, False),
        ({"norm": normalizers.NFC()}, 0, {}, True),
        ({"post": _TP("$A $A")}, 0, {"add_special_tokens": False}, False),
        ({"post": _TP("$A $A")}, 0, {"add_special_tokens": True}, False),
        ({"toks": [_LSTRIP_TOK]}, 0, {}, False),
        ({}, 0, {"padding": None}, False),
        ({}, 0, {"truncation": True, "max_length": 16, "stride": None}, False),
        ({}, 0, {"truncation": True}, False),
        ({}, 0, {"truncation": True, "max_length": 2**100}, False),
        ({}, 0, {"split_special_tokens": True}, False),
        ({}, 0, {"return_tensors": "pt"}, False),
        ({}, 0, {"unknown_kwarg": 1}, False),
    ],
)
def test_parallel_fast_short_bypass_and_fallbacks(tok_kw, n_chars, enc_kw, ok):
    c = get_cached_tokenizer(deepcopy(raw := _bpe_tok(**tok_kw)))
    text = ("<|im_start|>hello world<|im_end|>" * 320)[:n_chars] if n_chars else _LONG
    assert (_FID(c, text, enc_kw) is not None) is ok
    try:
        ref = raw.encode(text, **enc_kw)
    except Exception as exc:
        with pytest.raises(type(exc)):
            c.encode(text, **enc_kw)
    else:
        got = c.encode(text, **enc_kw)
        assert got.tolist() == ref.tolist() if hasattr(ref, "tolist") else got == ref


def test_parallel_fast_live_mutations_and_pool_recovery(monkeypatch):
    r = _bpe_tok()
    pooled = maybe_make_thread_pool(deepcopy(c := get_cached_tokenizer(deepcopy(r))), 2)
    kw_f, st_kw = {"add_special_tokens": False}, {"split_special_tokens": True}
    exp, exp_st = r.encode(_LONG, **kw_f), r("<|im_start|>", **st_kw)["input_ids"]
    c(["<|im_start|>a", "<|im_start|>hello"], truncation=True, padding=True)
    assert _FID(c, _LONG, {}) == r.encode(_LONG)
    bp = _TP("<|im_end|> $A", special_tokens=[("<|im_end|>", c.pad_token_id)])
    tool = _AT("<|tool|>", special=True, normalized=False)
    for attr, val, s, ok in (
        ("pre_tokenizer", _BL(True), _LONG, False),
        ("pre_tokenizer", _BL(False), _LONG, True),
        ("normalizer", normalizers.Prepend("▁"), _LONG, False),
        ("normalizer", normalizers.NFC(), _LONG, True),
        ("post_processor", bp, _LONG, False),
        ("post_processor", _TP("$A"), _LONG, True),
        ("", tool, _LONG.replace("user", "<|tool|>"), True),
        ("", _LSTRIP_TOK, _LONG, False),
    ):
        for tk_o in (c._tokenizer, r._tokenizer):
            setattr(tk_o, attr, deepcopy(val)) if attr else tk_o.add_tokens([val])
        assert (_FID(c, s, {}) is not None) is ok and c.encode(s) == r.encode(s)
    pr, hits, bar = {"prompt": _LONG}, [], threading.Barrier(2)
    pooled("<|im_start|>", **st_kw)

    def _spy(*a, **k):
        res = _FID(*a, **k)
        hits.append(res is not None)
        return res

    def _con(fn):
        bar.wait(5)
        return [fn() for _ in range(6)]

    with monkeypatch.context() as mp:
        mp.setattr(hf_tok, "_try_parallel_encode_ids", _spy)
        for _ in range(4):
            assert tokenize_prompt(pooled, pr, _P_F)["prompt_token_ids"] == exp
        assert hits == [True, False, True, True]
        with ThreadPoolExecutor(max_workers=2) as ex:
            fs = ex.submit(_con, lambda: pooled("<|im_start|>", **st_kw)["input_ids"])
            fl = ex.submit(_con, lambda: pooled.encode(_LONG, **kw_f))
            assert fs.result(20) == [exp_st] * 6 and fl.result(20) == [exp] * 6
        assert any(hits[4:])


def test_parallel_fast_hooks_proxies_and_collisions(monkeypatch):
    base = _bpe_tok()
    clean = get_cached_tokenizer(deepcopy(base))
    im_end, pt_k = clean.pad_token_id, "prompt_token_ids"
    fn_n = "_vllm_parallel_encode_input_ids"
    pr, exp = {"prompt": _LONG}, base.encode(_LONG, add_special_tokens=False)
    cc = get_cached_tokenizer(_bpe_tok(m={fn_n: lambda s, *a, **k: [99]}))
    cp = maybe_make_thread_pool(deepcopy(cc), 1)
    ic, wc = deepcopy(base), get_cached_tokenizer(deepcopy(base))
    ic.__dict__[fn_n] = lambda *a, **k: [88]
    oh = vars(type(wc))[fn_n]
    setattr(type(wc), fn_n, functools.wraps(oh)(lambda s, *a, **k: [66]))
    iw, pw = get_cached_tokenizer(ic), maybe_make_thread_pool(wc, 1)
    assert not any(map(hf_tok.get_vllm_parallel_encode_ids_fn, (cc, cp, iw, wc, pw)))
    assert getattr(cc, fn_n)("x") == [99] and tokenize_prompt(cp, pr, _P_F)[pt_k] == exp
    ct, eb = clean._tokenizer, clean._tokenizer.encode_batch
    f_m = {"__getattr__": lambda s, n: getattr(ct, n)}
    f_m["encode_batch_fast"] = lambda s, x, **k: eb(["!" + t for t in x], **k)
    fwd, sp = deepcopy(clean), deepcopy(clean)
    fwd._tokenizer, sp.split_special_tokens = type("F", (), f_m)(), True
    assert _FID(fwd, _LONG, {}) is None and _FID(sp, _LONG, {}) is None
    pts = getattr(TokenizersBackend, k_n := "_get_padding_truncation_strategies")
    c_m = {k_n: lambda s, *a, **k: (*pts(s, *a, **k)[:2], 8, {})}
    inst_cl = deepcopy(clean)
    inst_cl.__dict__[k_n] = c_m[k_n].__get__(inst_cl)
    for tok in (get_cached_tokenizer(_bpe_tok(m=c_m)), inst_cl):
        assert len(tok.encode(_LONG, truncation=True, max_length=16)) == 8
    ep = _TP("$A <|im_end|>", special_tokens=[("<|im_end|>", im_end)])
    m_m = {
        "_switch_to_input_mode": lambda s: setattr(s._tokenizer, "post_processor", ep)
    }
    mode_c = get_cached_tokenizer(_bpe_tok(m=m_m))
    assert tokenize_prompt(mode_c, pr, TokenizeParams(None))[pt_k][-1] == im_end
    ids = "input_ids"
    px_m = {"__getattr__": lambda s, n: getattr(clean, n)}
    px_m["__call__"] = lambda s, t, **k: {ids: [im_end, *clean(t, **k)[ids]]}
    for px in (type("Px", (), px_m)(), maybe_make_thread_pool(_bpe_tok(m=px_m), 1)):
        assert tokenize_prompt(px, pr, _P_F)[pt_k][0] == im_end
    with monkeypatch.context() as mp:
        mp.setattr(TokenizersBackend, "encode", lambda s, *a, **k: [77])
        assert clean.encode(_LONG) == [77]
