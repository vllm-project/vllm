# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import threading
from cProfile import Profile
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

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
from transformers import (
    BatchEncoding,
    CodeGenTokenizer,
    CodeLlamaTokenizer,
    OPTConfig,
    TokenizersBackend,
)

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.generate.base.protocol import (
    RequestResponseMetadata,
    StreamOptions,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import (
    OpenAIServingCompletion,
    _get_prompt_text_offsets,
    _get_prompt_text_offsets_async,
)
from vllm.inputs import tokens_input
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.params import TokenizeParams
from vllm.tokenizers.hf import (
    get_cached_tokenizer,
    get_encoding_offsets,
    maybe_make_thread_pool,
)

TOKENS = [(1, "abc"), (2, " de"), (3, "!")]
# Text deltas as the detokenizer streams them with stop=["\n\n"]: one char is
# held back until the request finishes, so the text lags the tokens.
TEXT_DELTAS = ["ab", "c d", "e!"]


@pytest.mark.parametrize("reuse_source_offsets", [False, True])
@pytest.mark.parametrize("add_special_tokens", [False, True])
@pytest.mark.parametrize("special_count", [1, 2])
@pytest.mark.parametrize(
    "text,source_starts",
    [
        (" X x", [1, 3]),
        (" É x", [1, 3]),
        (" É x ", [1, 3]),
        ("</s> É x", [0, 5, 7]),
        (" É x </s>", [1, 3, 5]),
    ],
)
def test_normalized_echo_offsets_preserve_special_token_boundaries(
    text, source_starts, add_special_tokens, special_count, reuse_source_offsets
):
    tokenizer = _normalized_tokenizer(special_count)
    ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    expected = (
        [*[0] * special_count, *source_starts, *[len(text)] * special_count]
        if add_special_tokens
        else source_starts
    )
    prompt_input = tokens_input(ids, prompt=text)
    if reuse_source_offsets:
        prompt_input["prompt_token_offsets"] = tokenizer(
            text, add_special_tokens=add_special_tokens, return_offsets_mapping=True
        )["offset_mapping"]
    offsets = _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt_input, source_text=text
    )
    assert offsets == [*expected, len(text)]


@pytest.mark.parametrize(
    "wordpiece_cleanup,pooled,normalize",
    [
        (None, False, True),
        (False, True, True),
        (False, False, False),
        (True, False, True),
    ],
)
def test_echo_offsets_reuse_source_before_singleton_decodes(
    wordpiece_cleanup, pooled, normalize
):
    num_tokens = 8192
    backend = Tokenizer(
        models.WordLevel({"x": 0, "é": 1, "[UNK]": 2}, unk_token="[UNK]")
    )
    if normalize:
        backend.normalizer = normalizers.Lowercase()
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = (
        decoders.Fuse()
        if wordpiece_cleanup is None
        else decoders.WordPiece(cleanup=wordpiece_cleanup)
    )
    tokenizer = TokenizersBackend(tokenizer_object=backend)
    tokenizer = get_cached_tokenizer(tokenizer)
    if pooled:
        tokenizer = maybe_make_thread_pool(tokenizer)
    text = "x" * (num_tokens - 1) + ("É" if normalize else "𐍈")
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    assert len(ids) == num_tokens
    prompt_input = tokens_input(ids, prompt=text)
    prompt_input["prompt_token_offsets"] = encoding["offset_mapping"]
    with Profile() as profile:
        offsets = _get_prompt_text_offsets(
            tokenizer, ids, text, prompt_input=prompt_input, source_text=text
        )
    assert offsets == list(range(num_tokens + 1))
    assert not any(
        entry.code
        in (tokenizer.decode.__func__.__code__, tokenizer._decode.__func__.__code__)
        for entry in profile.getstats()
    )
    assert not any(
        isinstance(entry.code, str) and "'id_to_token'" in entry.code
        for entry in profile.getstats()
    )
    reuse_source = wordpiece_cleanup is not True
    assert sum(
        entry.callcount
        for entry in profile.getstats()
        if isinstance(entry.code, str) and "'decode_batch'" in entry.code
    ) == int(not reuse_source)


@pytest.mark.parametrize(
    "text,options,server_default,retain",
    [
        ("É x", {"echo": True, "logprobs": 0}, False, True),
        ("É", {"echo": True}, False, False),
        ("É", {"logprobs": 0}, False, False),
        ("É", {"echo": True, "logprobs": 0, "return_token_ids": True}, False, False),
        (
            "É",
            {"echo": True, "logprobs": 0, "return_tokens_as_token_ids": True},
            False,
            False,
        ),
        ("x x", {"echo": True, "logprobs": 0}, False, True),
        ("É", {"echo": True, "logprobs": 0}, True, False),
        (
            "É x",
            {"echo": True, "logprobs": 0, "return_tokens_as_token_ids": False},
            True,
            True,
        ),
    ],
    ids=[
        "normalized",
        "no-logprobs",
        "no-echo",
        "token-ids",
        "placeholders",
        "ascii",
        "inherit-ids",
        "override-text",
    ],
)
@pytest.mark.asyncio
async def test_echo_tokenization_retains_source_offsets(
    tmp_path, monkeypatch, text, options, server_default, retain
):
    OPTConfig(vocab_size=5).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="float32", max_model_len=32)
    )
    tokenizer = get_cached_tokenizer(_normalized_tokenizer())
    renderer = HfRenderer(config, tokenizer)
    request = CompletionRequest(
        model="m", prompt=text, add_special_tokens=False, **options
    )
    try:
        serving = _serving()
        serving.model_config = config.model_config
        serving.return_tokens_as_token_ids = server_default
        monkeypatch.setattr(serving, "_check_model", AsyncMock(return_value=None))
        monkeypatch.setattr(serving, "_preflight", Mock())
        serving.online_renderer = OnlineRenderer(
            config.model_config,
            renderer,
            request_logger=None,
        )
        generation = await serving.render_completion_request(request)
        rendered = await serving.online_renderer.render_completion(request)
        assert isinstance(generation, list) and isinstance(rendered, list)
        prompt, reference = generation[0], rendered[0]
        assert prompt["type"] == "token"
        assert reference["type"] == "token"
        assert "prompt_token_offsets" not in reference
        assert prompt["prompt_token_ids"] == reference["prompt_token_ids"]
        assert prompt.get("prompt") == reference.get("prompt")
        assert ("prompt_token_offsets" in prompt) == retain
        if retain:
            assert prompt["prompt_token_offsets"] == [(0, 1), (2, 3)]
    finally:
        renderer.shutdown()


def test_echo_offsets_with_nonserializable_python_decoder():
    class LiteralDecoder:
        def decode_chain(self, tokens):
            return tokens

    tokenizer = _normalized_tokenizer()
    tokenizer.backend_tokenizer.decoder = decoders.Decoder.custom(LiteralDecoder())
    text = "éx"
    ids = [3, 4]
    assert tokenizer.decode(ids) == text
    prompt = tokens_input(ids, prompt=text)
    prompt["prompt_token_offsets"] = [(0, 1), (1, 2)]
    assert _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt, source_text=text
    ) == [0, 1, 2]


@pytest.mark.parametrize("reject", [TypeError, ValueError, NotImplementedError, None])
def test_echo_with_custom_fast_tokenizer_without_offsets(monkeypatch, reject):
    tokenizer = _normalized_tokenizer()
    original_call = type(tokenizer).__call__

    def custom_call(self, *args, **kwargs):
        if kwargs.pop("return_offsets_mapping", False) and reject:
            raise reject("unsupported return_offsets_mapping")
        return BatchEncoding(dict(original_call(self, *args, **kwargs)))

    monkeypatch.setattr(type(tokenizer), "__call__", custom_call)
    renderer = HfRenderer.__new__(HfRenderer)
    renderer.tokenizer = tokenizer
    params = TokenizeParams(
        max_total_tokens=None, retain_token_offsets=True, add_special_tokens=True
    )
    text = "X x"
    prompt = renderer._tokenize_prompt({"prompt": text}, params)
    ids = prompt["prompt_token_ids"]
    assert ids == tokenizer.encode(text) and "prompt_token_offsets" not in prompt
    with pytest.raises(reject or KeyError, match="offset.*mapping"):
        renderer._tokenize_prompt(
            {"prompt": text}, replace(params, return_token_offsets=True)
        )

    # Mask-only re-encoding still identifies added BOS/EOS after normalization.
    offsets = _get_prompt_text_offsets(tokenizer, ids, text)
    rows = [{tid: Logprob(-1, decoded_token=tokenizer.decode(tid))} for tid in ids]
    assert _serving()._create_completion_logprobs(
        ids,
        rows,
        0,
        tokenizer,
        prompt_text_offsets=offsets,
        prompt_text_boundary=(len(ids), len(text)),
    ).text_offset == [0, 0, 1, 3]


@pytest.mark.parametrize(
    "first, second_valid, specials, expected",
    [
        ("error", True, 1, [0, 0, 3, 4]),
        ("invalid", True, 1, [0, 0, 3, 4]),
        ("invalid", False, 1, [0, 0, 1, 4]),
        ("invalid", True, 0, [0, 3]),
        ("invalid", False, 0, [0, 1]),
    ],
)
def test_echo_offset_retry(monkeypatch, first, second_valid, specials, expected):
    tokenizer = _normalized_tokenizer(special_count=specials)
    text = "É  x"
    ids = tokenizer.encode(text)
    original_call = type(tokenizer).__call__

    def custom_call(self, text, *, add_special_tokens, **kwargs):
        if not add_special_tokens and first == "error":
            raise ValueError("special tokens are required")
        encoding = original_call(self, text, add_special_tokens=True, **kwargs)
        if not (add_special_tokens and second_valid):
            encoding["offset_mapping"] = [(0, len(text) + 1)] * len(ids)
        return encoding

    monkeypatch.setattr(type(tokenizer), "__call__", custom_call)
    assert (
        _serving()
        ._create_completion_logprobs(
            ids,
            [None] * len(ids),
            0,
            tokenizer,
            prompt_text_offsets=_get_prompt_text_offsets(tokenizer, ids, text),
            prompt_text_boundary=(len(ids), len(text)),
        )
        .text_offset
        == expected
    )


@pytest.mark.parametrize("truncate", [None, 3, 30])
@pytest.mark.parametrize("native_offsets", [False, True])
def test_internal_offsets_preserve_original_encoding(
    monkeypatch, truncate, native_offsets
):
    tokenizer = get_cached_tokenizer(_normalized_tokenizer())
    original_call = type(tokenizer).__call__
    calls = []

    def encode(self, *args, **kwargs):
        calls.append(kwargs.get("return_offsets_mapping", False))
        encoding = original_call(self, *args, **kwargs)
        if calls[-1]:
            encoding["input_ids"][1] = 0
        if native_offsets:
            return encoding
        native = encoding.encodings[0]
        mask_only = Mock(ids=native.ids, special_tokens_mask=native.special_tokens_mask)
        return BatchEncoding(dict(encoding), encoding=[mask_only], n_sequences=1)

    monkeypatch.setattr(type(tokenizer), "__call__", encode)
    renderer = HfRenderer.__new__(HfRenderer)
    renderer.tokenizer = tokenizer
    params = TokenizeParams(
        max_total_tokens=100,
        truncate_prompt_tokens=truncate,
        truncation_side="right",
        needs_detokenization=True,
        retain_token_offsets=True,
    )
    prompt = renderer._tokenize_singleton_prompt({"prompt": " É x"}, params)
    assert calls == [False]
    kept = [0, 1, 3] if truncate == 3 else [0, 1, 2, 3]
    assert prompt["prompt_token_ids"] == [[1, 3, 4, 2][i] for i in kept]
    assert prompt["prompt"] == ("é" if truncate == 3 else " É x")
    expected = [(0, 0), (1, 2), (3, 4), (0, 0)]
    expected = [expected[i] for i in kept]
    assert prompt.get("prompt_token_offsets") == (expected if native_offsets else None)
    assert prompt["prompt_added_token_mask"] == [[1, 0, 0, 1][i] for i in kept]


@pytest.mark.parametrize(
    "field,values", [("input_ids", [1, 0, 4, 2]), ("offset_mapping", [None] * 4)]
)
def test_internal_offsets_discard_unusable_spans(field, values):
    tokenizer = _normalized_tokenizer()
    encoding = tokenizer(" É x")
    encoding[field] = values
    assert get_encoding_offsets(encoding, tokenizer, " É x") is None


@pytest.mark.parametrize("prefix,suffix", [("abc", "xyz"), ("", "xyz"), (" é", " xyz")])
def test_infill_echo_uses_original_prompt_coordinates(prefix, suffix):
    vocab = [
        "<unk>",
        "<s>",
        "</s>",
        "▁",
        *"abcxyzé",
        "▁<PRE>",
        "▁<MID>",
        "▁<SUF>",
        "▁<EOT>",
        "<FILL_ME>",
    ]
    tokenizer = CodeLlamaTokenizer(vocab={s: i for i, s in enumerate(vocab)}, merges=[])
    text = prefix + "<FILL_ME>" + suffix
    encoding = tokenizer(text, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    prompt = tokens_input(ids, prompt=text)
    raw = get_encoding_offsets(encoding, tokenizer, text, required=True)
    assert raw == encoding.encodings[0].offsets
    results = []
    for cached in (False, True):
        if cached:
            spans = get_encoding_offsets(encoding, tokenizer, text)
            assert spans is not None
            prompt["prompt_token_offsets"] = spans
        offsets = _get_prompt_text_offsets(
            tokenizer, ids, text, prompt_input=prompt, source_text=text
        )
        assert isinstance(offsets, list)
        assert offsets == sorted(offsets)
        for char in "abcéxyz":
            if char in text:
                assert offsets[
                    ids.index(tokenizer.convert_tokens_to_ids(char))
                ] == text.index(char)
        assert offsets[-1] == len(text)
        results.append(offsets)
    assert results[0] == results[1]


@pytest.mark.parametrize("cached", [False, True])
def test_echo_offsets_reject_repeated_source_spans(cached):
    tokenizer = _normalized_tokenizer(special_count=0)
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="$A $A"
    )
    text = "É x"
    encoding = tokenizer(text, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    prompt = tokens_input(ids, prompt=text)
    if cached:
        prompt["prompt_token_offsets"] = encoding["offset_mapping"]
    offsets = _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt, source_text=text
    )
    assert _serving()._create_completion_logprobs(
        ids,
        [None] * len(ids),
        0,
        tokenizer,
        prompt_text_offsets=offsets,
        prompt_text_boundary=(len(ids), len(text)),
    ).text_offset == [0, 1, 2, 3]


def test_unknown_sequence_pair_does_not_supply_echo_offsets():
    tokenizer = _normalized_tokenizer()
    encoding = tokenizer("É", "x", return_offsets_mapping=True)
    assert get_encoding_offsets(encoding, tokenizer, "É x") is None


@pytest.mark.parametrize("reject", [TypeError, ValueError])
def test_normalized_echo_without_mask_reuses_original_encoding(monkeypatch, reject):
    tokenizer = get_cached_tokenizer(_normalized_tokenizer())
    original_call = type(tokenizer).__call__

    def custom_call(self, *args, **kwargs):
        if kwargs.get("return_special_tokens_mask"):
            raise reject("unsupported mask")
        assert not kwargs.get("return_offsets_mapping")
        return original_call(self, *args, **kwargs)

    monkeypatch.setattr(type(tokenizer), "__call__", custom_call)
    assert _get_prompt_text_offsets(tokenizer, [1, 3, 4, 2], " É x") == [0, 1, 3, 4, 4]


def test_ascii_echo_matches_reported_strings_before_contextual_decoding(monkeypatch):
    tokenizer = _normalized_tokenizer()
    ids = [4, 4]
    rows = [None, {4: Logprob(-1, decoded_token=" x")}]
    with monkeypatch.context() as patch:
        patch.setattr(
            "vllm.entrypoints.openai.completion.serving.decode_token_ids_with_offsets",
            lambda *a, **kw: pytest.fail("ASCII echo was already aligned"),
        )
        assert _get_prompt_text_offsets(
            tokenizer, ids, "x x", prompt_logprobs=rows
        ) == [0, 1, 3]
        # The first and last slots are added; the middle <s> is literal.
        patch.setattr(tokenizer.backend_tokenizer, "decoder", decoders.ByteLevel())
        # Some backends expose the original added-token mask but no source spans.
        text = "<s>x"
        special_ids = [1, 1, 4, 2]
        prompt = tokens_input(special_ids, prompt=text)
        prompt["prompt_added_token_mask"] = [1, 0, 0, 1]
        special_rows = [
            {tid: Logprob(-1, decoded_token=tokenizer.decode(tid))}
            for tid in special_ids[1:]
        ]
        assert _get_prompt_text_offsets(
            tokenizer,
            special_ids,
            text,
            prompt_logprobs=[None, *special_rows],
            prompt_input=prompt,
            source_text=text,
        ) == [0, 0, 3, 4, 4]
    # Incomplete rows cannot establish reported token boundaries.
    assert _get_prompt_text_offsets(
        tokenizer, ids, "x x", prompt_logprobs=[{}, rows[1]]
    ) == [0, 2, 3]
    # The reported strings have the right length but the wrong case.
    assert _get_prompt_text_offsets(tokenizer, ids, "X x", prompt_logprobs=rows) == [
        0,
        2,
        3,
    ]


@pytest.mark.parametrize("cls", [TokenizersBackend, CodeGenTokenizer])
@pytest.mark.parametrize("metadata", ["native", "end_with_mask", "spans_only"])
@pytest.mark.parametrize("cached", [False, True])
def test_echo_offsets_keep_literal_boundaries_with_untrimmed_source(
    cls, metadata, cached, monkeypatch
):
    if metadata != "native":
        original_call = cls.__call__

        def encode(self, text, **kwargs):
            kwargs.pop("return_special_tokens_mask", None)
            result = original_call(self, text, **kwargs)
            spans = result.encodings[0].offsets
            spans[-1] = (len(text), len(text))
            result["offset_mapping"] = spans
            return BatchEncoding(dict(result)) if metadata == "spans_only" else result

        monkeypatch.setattr(cls, "__call__", encode)
    backend = Tokenizer(models.WordLevel({"é": 0, "x": 1, "</s>": 2}))
    backend.normalizer = normalizers.Replace("éx", "éx")  # Collapses both spans.
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.WordPiece(cleanup=False)
    backend.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 2)]
    )
    tokenizer = cls(tokenizer_object=backend, eos_token="</s>")
    encoding = tokenizer(
        "éx", return_offsets_mapping=True, return_special_tokens_mask=True
    )
    ids = encoding["input_ids"]
    prompt = tokens_input(ids, prompt="éx")
    assert encoding["offset_mapping"][:2] == [(1, 2), (1, 2)]
    if cached:
        prompt["prompt_token_offsets"] = encoding["offset_mapping"]
        if native := encoding.encodings:
            prompt["prompt_added_token_mask"] = native[0].special_tokens_mask
    assert _get_prompt_text_offsets(
        tokenizer, ids, "éx", prompt_input=prompt, source_text="éx"
    ) == [0, 1, 2, 2]


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("mask_result", ["matching", "missing", "different_ids"])
def test_normalized_echo_verifies_ambiguous_special_spans(
    monkeypatch, mask_result, registered
):
    tokenizer = _normalized_tokenizer()
    if not registered:
        tokenizer.bos_token = tokenizer.eos_token = None
        assert {1, 2}.isdisjoint(tokenizer.all_special_ids)
    original_call = type(tokenizer).__call__

    def encode(self, text, **kwargs):
        if mask_result == "missing":
            kwargs.pop("return_special_tokens_mask", None)
        result = original_call(self, text, **kwargs)
        native = result.encodings[0]
        spans = native.offsets
        if native.special_tokens_mask[0]:
            spans[0], spans[-1] = (1, 1), (8, 8)  # Inside the surrounding spaces.
        if mask_result == "different_ids" and kwargs.get("return_special_tokens_mask"):
            result["input_ids"][0] = tokenizer.unk_token_id
        return BatchEncoding(dict(result, offset_mapping=spans))

    monkeypatch.setattr(type(tokenizer), "__call__", encode)
    text = " É x</s> "
    encoding = tokenizer(text)
    ids = encoding["input_ids"]
    prompt = tokens_input(ids, prompt=text)
    prompt["prompt_token_offsets"] = encoding["offset_mapping"]
    expected = [0, 1, 3, 4, 9, 9] if mask_result == "matching" else [1, 1, 3, 4, 8, 9]
    assert (
        _get_prompt_text_offsets(
            tokenizer, ids, text, prompt_input=prompt, source_text=text
        )
        == expected
    )


def test_echo_offsets_keep_literal_boundaries_with_wordpiece_cleanup():
    backend = Tokenizer(models.WordLevel({"do not": 0, "É": 1}))
    backend.normalizer = normalizers.Sequence(
        [normalizers.Replace("do not", "do not"), normalizers.Lowercase()]
    )
    backend.decoder = decoders.WordPiece()
    tokenizer = TokenizersBackend(tokenizer_object=backend)
    tokenizer.add_tokens([AddedToken("É", normalized=False)])
    text = "Édo not"
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    assert encoding["offset_mapping"] == [(0, 1), (6, 7)]
    assert tokenizer.decode(ids) == "É don't"
    assert "".join(tokenizer.decode([token_id]) for token_id in ids) == text
    prompt_input = tokens_input(ids, prompt=text)
    prompt_input["prompt_token_offsets"] = encoding["offset_mapping"]
    assert _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt_input, source_text=text
    ) == [0, 1, len(text)]


@pytest.mark.parametrize("split_unicode", [False, True])
@pytest.mark.parametrize("reuse_source_offsets", [False, True])
@pytest.mark.parametrize("text", ["é x", "É x"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("trim", [False, True])
def test_literal_echo_offsets_precede_trimmed_source_offsets(
    split_unicode, reuse_source_offsets, text, nested, trim
):
    backend = Tokenizer(
        models.BPE(
            {"Ã": 0, "©": 1, "Ã©": 2, "Ġ": 3, "x": 4, "Ġx": 5},
            ([] if split_unicode else [("Ã", "©")]) + [("Ġ", "x")],
        )
    )
    backend.normalizer = normalizers.Lowercase()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    processor = processors.ByteLevel(trim_offsets=trim)
    backend.post_processor = processors.Sequence([processor]) if nested else processor
    backend.decoder = decoders.Sequence(
        [decoders.ByteLevel(), decoders.Replace("y", "Y")]
    )
    tokenizer = TokenizersBackend(tokenizer_object=backend)
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    assert ids == ([0, 1, 5] if split_unicode else [2, 5])
    assert encoding["offset_mapping"][-1] == (2 if trim else 1, 3)
    prompt_input = tokens_input(ids, prompt=text)
    if reuse_source_offsets:
        prompt_input["prompt_token_offsets"] = encoding["offset_mapping"]
    offsets = _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt_input, source_text=text
    )
    # Unsupported contextual decoding must not replace legacy offsets with
    # source spans that trimmed a token's leading space.
    expected = (
        None
        if trim and (split_unicode or text == "É x")
        else [0, *([0] if split_unicode else []), 1, len(text)]
    )
    assert offsets == expected


def _normalized_tokenizer(special_count=1):
    backend = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "<s>": 1, "</s>": 2, "é": 3, "x": 4}, unk_token="[UNK]"
        )
    )
    backend.normalizer = normalizers.Sequence(
        [normalizers.Strip(), normalizers.Lowercase()]
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.WordPiece(cleanup=False)
    backend.post_processor = processors.TemplateProcessing(
        single=" ".join([*["<s>"] * special_count, "$A", *["</s>"] * special_count]),
        special_tokens=[("<s>", 1), ("</s>", 2)],
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", unk_token="[UNK]"
    )
    return tokenizer


@pytest.mark.parametrize("stale_cache", ["text", "ids", "length", "bounds"])
def test_echo_offsets_ignore_stale_source_offsets(stale_cache):
    tokenizer = _normalized_tokenizer()
    text = " É x"
    ids = tokenizer.encode(text, add_special_tokens=False)
    prompt_input = tokens_input(ids, prompt=text)
    prompt_input["prompt_token_offsets"] = [(1, 2), (3, 4)]
    source_text = text
    if stale_cache == "text":
        source_text = "É x"
        prompt_input["prompt_token_offsets"] = [(0, 1), (2, 3)]
    elif stale_cache == "ids":
        prompt_input["prompt_token_ids"] = list(reversed(ids))
        prompt_input["prompt_token_offsets"] = [(0, 1), (1, 2)]
    elif stale_cache == "length":
        prompt_input["prompt_token_offsets"] = [(1, 2)]
    else:
        prompt_input["prompt_token_offsets"] = [(1, 2), (99, 100)]
    assert _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt_input, source_text=source_text
    ) == [1, 3, len(text)]


@pytest.mark.parametrize(
    "echo_mask", [[False], [True, True, True, False], [False, True, True, False]]
)
def test_echo_offsets_reuse_source_offsets_after_masking(echo_mask):
    tokenizer = _normalized_tokenizer()
    text = " É x"
    encoding = tokenizer(text, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    prompt_input = tokens_input(ids, prompt=text)
    prompt_input["prompt_token_offsets"] = encoding["offset_mapping"]
    prompt_input["prompt_echo_mask"] = echo_mask
    expected = [
        offset
        for i, offset in enumerate([0, 1, 3, len(text)])
        if i >= len(echo_mask) or echo_mask[i]
    ]
    assert _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt_input, source_text=text
    ) == [*expected, len(text)]


@pytest.mark.asyncio
async def test_echo_offsets_use_renderer_tokenizer_executor(tmp_path):
    OPTConfig(vocab_size=5).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="float32",
            max_model_len=32,
            renderer_num_workers=1,
        )
    )
    renderer = HfRenderer(config, _normalized_tokenizer())
    text = " É x"
    ids = renderer.get_tokenizer().encode(text, add_special_tokens=False)
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()

    def occupy_worker():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=10)

    worker = renderer._executor.submit(occupy_worker)
    task = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        task = asyncio.create_task(
            _get_prompt_text_offsets_async(
                renderer,
                ids,
                text,
                prompt_input=tokens_input(ids, prompt=text),
                source_text=text,
            )
        )
        checkpoint = asyncio.Event()
        loop.call_soon(checkpoint.set)
        await checkpoint.wait()
        # The event loop progressed, but alignment waits for the renderer pool.
        assert not task.done()
        release.set()
        assert await asyncio.wait_for(task, timeout=5) == [1, 3, len(text)]
        await asyncio.wrap_future(worker)
    finally:
        release.set()
        if task is not None:
            await task
        renderer.shutdown()

    # The closed renderer pool must reject work, even if the default pool is open.
    with pytest.raises(
        RuntimeError, match="cannot schedule new futures after shutdown"
    ):
        await _get_prompt_text_offsets_async(
            renderer,
            ids,
            text,
            prompt_input=tokens_input(ids, prompt=text),
            source_text=text,
        )


def _logprobs(i: int) -> dict[int, Logprob]:
    token_id, token = TOKENS[i]
    return {token_id: Logprob(logprob=-1.0, rank=1, decoded_token=token)}


def _output(text: str, idxs: list[int], finished: bool) -> RequestOutput:
    return RequestOutput(
        request_id="r",
        prompt="Hi",
        prompt_token_ids=[9],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=[TOKENS[i][0] for i in idxs],
                cumulative_logprob=None,
                logprobs=[_logprobs(i) for i in idxs],
                finish_reason="stop" if finished else None,
            )
        ],
        finished=finished,
    )


def _serving() -> OpenAIServingCompletion:
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.enable_prompt_tokens_details = False
    serving.enable_force_include_usage = False
    serving.enable_log_outputs = False
    serving.enable_per_request_metrics = False
    serving.system_fingerprint = None
    serving.return_tokens_as_token_ids = False
    return serving


def test_echo_falls_back_without_backend_decoder():
    tokenizer = Mock(spec=["backend_tokenizer", "decode", "all_special_ids", "is_fast"])
    tokenizer.backend_tokenizer = object()
    tokenizer.all_special_ids = []
    tokenizer.is_fast = False
    tokenizer.decode.side_effect = lambda ids: {3: "é", 4: "x"}[ids[0]]
    # The tokenizer normalizes the input; the logprob already carries its text.
    ids = [3, 4]
    rows = [{i: Logprob(-1, decoded_token=t)} for i, t in zip(ids, ["é", "x"])]
    offsets = _get_prompt_text_offsets(tokenizer, ids, "Éx", prompt_logprobs=rows)
    assert offsets is None
    result = _serving()._create_completion_logprobs(
        ids,
        rows,
        0,
        tokenizer,
        prompt_text_offsets=offsets,
        prompt_text_boundary=(2, 2),
    )
    assert result.tokens == ["é", "x"]
    assert result.text_offset == [0, 1]


@pytest.mark.parametrize("missing", ["decoder", "decode_batch", "id_to_token"])
def test_hf_echo_reuses_source_spans_with_partial_backend(missing):
    tokenizer = get_cached_tokenizer(_normalized_tokenizer())
    backend = tokenizer.backend_tokenizer
    if missing == "id_to_token":
        backend.decoder = decoders.ByteLevel()
    text = " é x"
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    prompt = tokens_input(ids, prompt=text)
    prompt["prompt_token_offsets"] = encoding["offset_mapping"]
    partial = Mock(
        wraps=backend, decoder=backend.decoder, post_processor=backend.post_processor
    )
    delattr(partial, missing)
    tokenizer._tokenizer = partial
    assert _get_prompt_text_offsets(
        tokenizer, ids, text, prompt_input=prompt, source_text=text
    ) == [1, 3, 4]


@pytest.mark.parametrize("metadata", ["registered", "mask", "spans", "none"])
def test_custom_decode_fallback_reuses_reported_tokens(metadata):
    backend = Tokenizer(models.BPE({"x": 0, "</s>": 1}, []))
    backend.normalizer = normalizers.Lowercase()
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.Sequence(
        [
            processors.ByteLevel(trim_offsets=True),
            processors.TemplateProcessing(
                single="</s> $A </s>", special_tokens=[("</s>", 1)]
            ),
        ]
    )
    tokenizer = CodeGenTokenizer(
        tokenizer_object=backend, bos_token="</s>", eos_token="</s>"
    )
    text = "x" * 127 + "X</s> "
    if metadata != "registered":
        tokenizer.bos_token = tokenizer.eos_token = None
        assert 1 not in tokenizer.all_special_ids
    encoding = tokenizer(text, return_special_tokens_mask=metadata == "mask")
    ids = encoding["input_ids"]
    prompt = tokens_input(ids, prompt=text)
    if metadata == "spans":
        prompt["prompt_token_offsets"] = encoding.encodings[0].offsets
    elif metadata == "mask":
        prompt["prompt_added_token_mask"] = encoding["special_tokens_mask"]
    reported_ids = [*ids, 0]
    probs = [
        {i: Logprob(logprob=0.0, decoded_token=backend.id_to_token(i))}
        for i in reported_ids
    ]
    with Profile() as profile:
        offsets = _get_prompt_text_offsets(
            tokenizer, ids, text, prompt_input=prompt, source_text=text
        )
        result = _serving()._create_completion_logprobs(
            reported_ids,
            probs,
            0,
            tokenizer,
            prompt_text_offsets=offsets,
            prompt_text_boundary=(len(ids), len(text)),
        )
    assert result.text_offset == [0, *range(128), 128, len(text), len(text)]
    # The literal match may probe BOS; the fallback must not decode the prompt again.
    assert (
        sum(
            e.callcount
            for e in profile.getstats()
            if e.code == tokenizer.decode.__func__.__code__
        )
        <= 1
    )


def test_unaligned_echo_offsets_stay_within_boundary():
    result = _serving()._create_completion_logprobs(
        token_ids=[token_id for token_id, _ in TOKENS],
        top_logprobs=[_logprobs(i) for i in range(len(TOKENS))],
        num_output_top_logprobs=0,
        tokenizer=None,
        initial_text_offset=5,
        prompt_text_boundary=(2, 1),
    )
    assert result.text_offset == [5, 6, 6]


def _request(stream: bool) -> CompletionRequest:
    return CompletionRequest(
        model="m", prompt="Hi", max_tokens=8, logprobs=0, stop=["\n\n"], stream=stream
    )


@pytest.mark.asyncio
async def test_stream_text_offset_matches_non_stream_with_stop_holdback():
    async def results():
        for i, text in enumerate(TEXT_DELTAS):
            yield 0, _output(text, [i], finished=i == len(TEXT_DELTAS) - 1)

    serving = _serving()
    stream_offsets = []
    async for line in serving.completion_stream_generator(
        _request(stream=True),
        [tokens_input([9], prompt="Hi")],
        results(),
        "r",
        0,
        "m",
        num_prompts=1,
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="r"),
    ):
        data = line.removeprefix("data: ").strip()
        if data == "[DONE]":
            continue
        for choice in json.loads(data)["choices"]:
            stream_offsets += choice["logprobs"]["text_offset"]

    response = serving.request_output_to_completion_response(
        [_output("".join(TEXT_DELTAS), [0, 1, 2], finished=True)],
        _request(stream=False),
        "r",
        0,
        "m",
        None,
        RequestResponseMetadata(request_id="r"),
    )
    assert response.choices[0].logprobs is not None
    assert response.choices[0].logprobs.text_offset == [0, 3, 6]
    assert stream_offsets == [0, 3, 6]


def test_non_stream_response_omits_null_prompt_tokens_details():
    """The OpenAI spec types `usage.prompt_tokens_details` as an object, not
    nullable, so it is omitted when `--enable-prompt-tokens-details` is off."""
    response = _serving().request_output_to_completion_response(
        [_output("abc", [0], finished=True)],
        _request(stream=False),
        "r",
        0,
        "m",
        None,
        RequestResponseMetadata(request_id="r"),
    )

    assert "prompt_tokens_details" not in response.model_dump()["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize(
    "sources,expected",
    [
        ({"device": 4, "disk": 8}, {"device": 5, "host": 2, "disk": 8}),
        # A hit without a source keeps the total and drops the split.
        (None, None),
    ],
)
async def test_usage_adds_up_cached_tokens_of_all_prompts(
    stream, order, sources, expected
):
    """Each prompt counts once, for n=2 too, in any order of prompts or results."""

    def result(prompt_idx, choices):
        res = _output("abc", [0], finished=True)
        res.outputs = [replace(res.outputs[0], index=i) for i in choices]
        res.num_cached_tokens = (3, 12)[prompt_idx]
        res.cached_tokens_by_source = ({"device": 1, "host": 2}, sources)[prompt_idx]
        return res

    async def results():
        for choice in range(2):
            for prompt_idx in order:
                yield prompt_idx, result(prompt_idx, [choice])

    serving = _serving()
    serving.enable_prompt_tokens_details = True
    request = CompletionRequest(
        model="m",
        prompt=["Hi", "Hi"],
        n=2,
        stream=stream,
        stream_options=StreamOptions(include_usage=True) if stream else None,
    )
    metadata = RequestResponseMetadata(request_id="r")
    if stream:
        inputs = [tokens_input([9])] * 2
        lines = [
            line
            async for line in serving.completion_stream_generator(
                request, inputs, results(), "r", 0, "m", 2, None, metadata
            )
        ]
        usage = json.loads(lines[-2].removeprefix("data: "))["usage"]
    else:
        response = serving.request_output_to_completion_response(
            [result(i, [0, 1]) for i in order], request, "r", 0, "m", None, metadata
        )
        usage = response.model_dump()["usage"]

    details = usage["prompt_tokens_details"]
    assert details["cached_tokens"] == 15
    assert details.get("cached_tokens_details") == expected


PROMPT_IDS = [9, 1, 2, 3]


def _aborted_output(prompt_logprobs) -> RequestOutput:
    """A request aborted mid-prefill: prompt logprobs cover only the processed
    prompt tokens, or none of them, and nothing was generated."""
    return RequestOutput(
        request_id="r",
        prompt="Hi",
        prompt_token_ids=PROMPT_IDS,
        prompt_logprobs=prompt_logprobs,
        outputs=[
            CompletionOutput(
                index=0,
                text="",
                token_ids=[],
                cumulative_logprob=None,
                logprobs=[],
                finish_reason="abort",
            )
        ],
        finished=True,
    )


def _echo_request(stream: bool) -> CompletionRequest:
    return CompletionRequest(
        model="m",
        prompt=PROMPT_IDS,
        max_tokens=8,
        logprobs=0,
        echo=True,
        stream=stream,
        return_tokens_as_token_ids=True,
    )


@pytest.mark.parametrize("prompt_logprobs", [[None], [None, _logprobs(0)], None])
def test_echo_logprobs_of_request_aborted_mid_prefill(prompt_logprobs):
    response = _serving().request_output_to_completion_response(
        [_aborted_output(prompt_logprobs)],
        _echo_request(stream=False),
        "r",
        0,
        "m",
        None,
        RequestResponseMetadata(request_id="r"),
    )

    choice = response.choices[0]
    assert choice.finish_reason == "abort"
    assert choice.logprobs is not None
    assert len(choice.logprobs.tokens) == len(PROMPT_IDS)
    # Prompt positions the engine never reached have no logprob
    assert choice.logprobs.token_logprobs[2:] == [None, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_logprobs", [[None], [None, _logprobs(0)], None])
async def test_stream_echo_logprobs_of_request_aborted_mid_prefill(prompt_logprobs):
    async def results():
        yield 0, _aborted_output(prompt_logprobs)

    tokens = []
    async for line in _serving().completion_stream_generator(
        _echo_request(stream=True),
        [tokens_input(PROMPT_IDS, prompt="Hi")],
        results(),
        "r",
        0,
        "m",
        num_prompts=1,
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="r"),
    ):
        data = line.removeprefix("data: ").strip()
        assert '"error"' not in data
        if data == "[DONE]":
            continue
        for choice in json.loads(data)["choices"]:
            if choice["logprobs"] is not None:
                tokens += choice["logprobs"]["tokens"]

    assert len(tokens) == len(PROMPT_IDS)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_tokens", [0, 8])
async def test_stream_echo_without_logprobs_skips_prompt_padding(
    monkeypatch, max_tokens
):
    def pad(*args):
        raise AssertionError("prompt logprobs padded without logprobs requested")

    monkeypatch.setattr(
        "vllm.entrypoints.openai.completion.serving._padded_prompt_logprobs", pad
    )
    request = _echo_request(stream=True)
    request.logprobs = None
    request.max_tokens = max_tokens

    async def results():
        yield 0, _aborted_output(None)

    async for line in _serving().completion_stream_generator(
        request,
        [tokens_input(PROMPT_IDS, prompt="Hi")],
        results(),
        "r",
        0,
        "m",
        num_prompts=1,
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="r"),
    ):
        data = line.removeprefix("data: ").strip()
        assert '"error"' not in data
        if data != "[DONE]":
            assert all(c["logprobs"] is None for c in json.loads(data)["choices"])


def _echo_only_output() -> RequestOutput:
    """Echo-only: the engine still samples one token, which the response drops."""
    return RequestOutput(
        request_id="r",
        prompt="Hi",
        prompt_token_ids=PROMPT_IDS,
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text="",
                token_ids=[7],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="length",
            )
        ],
        finished=True,
    )


def _echo_only_request(stream: bool) -> CompletionRequest:
    return CompletionRequest(
        model="m",
        prompt="Hi",
        max_tokens=0,
        echo=True,
        return_token_ids=True,
        stream=stream,
    )


def test_echo_only_usage_omits_the_internal_sample():
    response = _serving().request_output_to_completion_response(
        [_echo_only_output()],
        _echo_only_request(stream=False),
        "r",
        0,
        "m",
        None,
        RequestResponseMetadata(request_id="r"),
    )

    assert response.usage.prompt_tokens == len(PROMPT_IDS)
    assert response.usage.completion_tokens == 0
    assert response.usage.total_tokens == len(PROMPT_IDS)
    assert response.choices[0].token_ids == []


@pytest.mark.asyncio
async def test_stream_echo_only_usage_omits_the_internal_sample():
    async def results():
        yield 0, _echo_only_output()

    request = _echo_only_request(stream=True)
    request.stream_options = StreamOptions(include_usage=True)

    usage = None
    chunk_token_ids = None
    async for line in _serving().completion_stream_generator(
        request,
        [tokens_input(PROMPT_IDS, prompt="Hi")],
        results(),
        "r",
        0,
        "m",
        num_prompts=1,
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="r"),
    ):
        data = line.removeprefix("data: ").strip()
        if data == "[DONE]":
            continue
        chunk = json.loads(data)
        if chunk.get("usage") is not None:
            usage = chunk["usage"]
        for choice in chunk["choices"]:
            if choice.get("token_ids") is not None:
                chunk_token_ids = choice["token_ids"]

    assert usage is not None
    assert usage["completion_tokens"] == 0
    assert usage["total_tokens"] == len(PROMPT_IDS)
    assert chunk_token_ids == []


def _echo_with_ids_output() -> RequestOutput:
    """Echo with `return_token_ids`: the prompt is reported as ids only."""
    return RequestOutput(
        request_id="r",
        prompt="Hi",
        prompt_token_ids=[1],
        prompt_logprobs=[_logprobs(0)],
        outputs=[
            CompletionOutput(
                index=0,
                text=" de!",
                token_ids=[2, 3],
                cumulative_logprob=None,
                logprobs=[_logprobs(1), _logprobs(2)],
                finish_reason="stop",
            )
        ],
        finished=True,
    )


def _echo_with_ids_request(stream: bool) -> CompletionRequest:
    return CompletionRequest(
        model="m",
        prompt="Hi",
        max_tokens=8,
        logprobs=0,
        echo=True,
        return_token_ids=True,
        stream=stream,
    )


def test_echo_with_return_token_ids_keeps_logprobs_aligned_with_text():
    response = _serving().request_output_to_completion_response(
        [_echo_with_ids_output()],
        _echo_with_ids_request(stream=False),
        "r",
        0,
        "m",
        None,
        RequestResponseMetadata(request_id="r"),
    )

    choice = response.choices[0]
    # The prompt is not part of `text`; neither is it part of `logprobs`.
    assert choice.text == " de!"
    assert choice.token_ids == [2, 3]
    assert choice.logprobs is not None
    assert choice.logprobs.tokens == [" de", "!"]
    assert choice.logprobs.text_offset == [0, 3]
    # Prompt scores remain available in their own field.
    assert choice.prompt_logprobs is not None


@pytest.mark.asyncio
async def test_stream_echo_with_return_token_ids_keeps_logprobs_aligned_with_text():
    async def results():
        yield 0, _echo_with_ids_output()

    chunks = []
    async for line in _serving().completion_stream_generator(
        _echo_with_ids_request(stream=True),
        [tokens_input([1], prompt="Hi")],
        results(),
        "r",
        0,
        "m",
        num_prompts=1,
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="r"),
    ):
        data = line.removeprefix("data: ").strip()
        if data != "[DONE]":
            chunks.append(json.loads(data))

    choices = [c["choices"][0] for c in chunks]
    text = "".join(c["text"] for c in choices)
    token_ids = [t for c in choices for t in (c.get("token_ids") or [])]
    logprobs = [c["logprobs"] for c in choices if c["logprobs"] is not None]
    tokens = [t for lp in logprobs for t in lp["tokens"]]
    offsets = [o for lp in logprobs for o in lp["text_offset"]]

    assert text == " de!"
    assert token_ids == [2, 3]
    assert tokens == [" de", "!"]
    assert offsets == [0, 3]
