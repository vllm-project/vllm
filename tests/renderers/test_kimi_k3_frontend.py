# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 frontend options (`--renderer-kwargs`): the renderer's own exact
chat encoder (fast split, token-id cache), server-tokenized marking and the
byte-level detokenizer.

A small fake of the checkpoint's TikTokenTokenizer stands in for the real one
(its vocabulary is a git-LFS file): same method names and call structure, a
character-level "BPE", and the source pins pointed at the fake's methods."""

import random
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import vllm.renderers.kimi_k3_frontend as frontend
from vllm.renderers.base import BaseRenderer
from vllm.renderers.kimi_k3_frontend import (
    K3ByteIncrementalDetokenizer,
    K3TokenCache,
    KimiK3RendererOptions,
    build_chat_encoder,
    make_fast_split,
    make_k3_byte_detokenizer,
    parse_bytes,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
from vllm.v1.engine.detokenizer import IncrementalDetokenizer
from vllm.v1.engine.output_processor import OutputProcessor

pytestmark = pytest.mark.cpu_test

SPECIALS = {
    "<|open|>": 1000,
    "<|close|>": 1001,
    "<|sep|>": 1002,
    "<|end_of_msg|>": 1003,
    "<|im_end|>": 1004,
}


@dataclass
class EncodeSegment:
    text: str
    allow_special: bool = False


def build_chat_segments(messages, add_generation_prompt=True, **kwargs):
    segments = []
    for message in messages:
        content = message.get("content") or ""
        parts = (
            [part["text"] for part in content]
            if isinstance(content, list)
            else [content]
        )
        segments += [
            EncodeSegment("<|open|>", allow_special=True),
            EncodeSegment(f'message role="{message["role"]}"'),
            EncodeSegment("<|sep|>", allow_special=True),
            *(EncodeSegment(text) for text in parts),
            EncodeSegment("<|end_of_msg|>", allow_special=True),
        ]
    if add_generation_prompt:
        segments += [
            EncodeSegment("<|open|>", allow_special=True),
            EncodeSegment("assistant"),
            EncodeSegment("<|sep|>", allow_special=True),
        ]
    return segments


class FakeTiktoken:
    """Character-level stand-in for a tiktoken `Encoding`."""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, text, allowed_special=(), disallowed_special="all"):
        self.calls += 1
        ids = []
        i = 0
        while i < len(text):
            if allowed_special == "all":
                for tok, tid in SPECIALS.items():
                    if text.startswith(tok, i):
                        ids.append(tid)
                        i += len(tok)
                        break
                else:
                    ids.append(ord(text[i]))
                    i += 1
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode_single_token_bytes(self, token_id):
        for tok, tid in SPECIALS.items():
            if tid == token_id:
                return tok.encode()
        if token_id >= 0x110000:
            raise KeyError(token_id)
        return chr(token_id).encode("utf-8", "surrogatepass")


class FakeK3Tokenizer:
    """Mirrors the checkpoint's tokenization_kimi structure."""

    def __init__(self) -> None:
        self.model = FakeTiktoken()
        self.special_tokens = dict(SPECIALS)

    def _encode_text_piece(self, text, allow_special_tokens=True):
        t = []
        for i in range(0, len(text), 400_000):
            for substr in self._split_whitespaces_or_nonwhitespaces(
                text[i : i + 400_000], 25_000
            ):
                if allow_special_tokens:
                    t.extend(self.model.encode(substr, allowed_special="all"))
                else:
                    t.extend(self.model.encode(substr, disallowed_special=()))
        return t

    @staticmethod
    def _split_whitespaces_or_nonwhitespaces(s, max_consecutive_slice_len):
        current_slice_len = 0
        current_slice_is_space = s[0].isspace() if len(s) > 0 else False
        slice_start = 0
        for i in range(len(s)):
            is_now_space = s[i].isspace()
            if current_slice_is_space ^ is_now_space:
                current_slice_len = 1
                current_slice_is_space = is_now_space
            else:
                current_slice_len += 1
                if current_slice_len > max_consecutive_slice_len:
                    yield s[slice_start:i]
                    slice_start = i
                    current_slice_len = 1
        yield s[slice_start:]

    def _encode_chat_segments(self, segments):
        token_ids = []
        for segment in segments:
            token_ids.extend(
                self._encode_text_piece(
                    segment.text, allow_special_tokens=segment.allow_special
                )
            )
        return token_ids

    def _format_chat_token_output(self, encoded_inputs):
        return encoded_inputs[0]

    def apply_chat_template(
        self, conversation, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        segments = build_chat_segments(
            conversation, add_generation_prompt=add_generation_prompt, **kwargs
        )
        if not tokenize:
            return "".join(segment.text for segment in segments)
        return self._format_chat_token_output([self._encode_chat_segments(segments)])


@pytest.fixture
def pin_fake_sources(monkeypatch):
    pins = {
        name: (frontend._source_digest(getattr(FakeK3Tokenizer, name)),)
        for name in frontend._ENCODER_METHODS
    }
    monkeypatch.setattr(frontend, "_PINNED_SOURCES", pins)


def _conversation(n_turns: int) -> list[dict[str, str]]:
    messages = []
    for i in range(n_turns):
        messages.append({"role": "user", "content": f"question {i} <|sep|> as text"})
        messages.append({"role": "assistant", "content": f"answer {i}\n\t done"})
    return messages


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def test_options_default_to_stock():
    options = KimiK3RendererOptions.from_kwargs(None)
    assert options == KimiK3RendererOptions()
    assert not options.fast_split
    assert options.token_cache_bytes == 0
    assert not options.skip_id_validation
    assert not options.byte_detokenizer
    assert not options.wants_chat_encoder


def test_options_parse_and_validate():
    options = KimiK3RendererOptions.from_kwargs(
        {
            "fast_split": True,
            "token_cache_bytes": "512M",
            "skip_id_validation": True,
            "byte_detokenizer": True,
        }
    )
    assert options.token_cache_bytes == 512 << 20
    assert options.wants_chat_encoder
    with pytest.raises(ValueError, match="Unknown Kimi K3 renderer_kwargs"):
        KimiK3RendererOptions.from_kwargs({"fast_splits": True})
    with pytest.raises(ValueError, match="must be a bool"):
        KimiK3RendererOptions.from_kwargs({"fast_split": "1"})


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 0), ("", 0), ("0", 0), (4096, 4096), ("4K", 4096), ("1.5GiB", 3 << 29)],
)
def test_parse_bytes(value, expected):
    assert parse_bytes(value) == expected


@pytest.mark.parametrize("value", [5.0e8, -1, "-1K", [1]])
def test_parse_bytes_rejects_bad_sizes(value):
    with pytest.raises(ValueError):
        parse_bytes(value)


def test_base_renderer_rejects_renderer_kwargs_it_does_not_take():
    BaseRenderer._check_renderer_kwargs(None)
    BaseRenderer._check_renderer_kwargs({})
    with pytest.raises(ValueError, match="does not accept renderer_kwargs"):
        BaseRenderer._check_renderer_kwargs({"fast_split": True})


# ---------------------------------------------------------------------------
# Fast split and token cache
# ---------------------------------------------------------------------------


def test_fast_split_matches_original():
    orig = FakeK3Tokenizer._split_whitespaces_or_nonwhitespaces
    fast = make_fast_split(orig)
    rng = random.Random(0)
    alphabet = ["a", "b", " ", "\t", "\n", "\x1c", "中", "　"]
    texts = [
        "",
        "x" * 30_000 + " " * 26_000 + "y" * 12_600 + " z",
        "short text",
    ]
    for _ in range(200):
        texts.append("".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60))))
    for text in texts:
        for n in (25_000, 7, 3, 1):
            assert list(fast(text, n)) == list(orig(text, n)), (text[:40], n)


def test_token_cache_is_byte_bounded_lru():
    from array import array

    cache = K3TokenCache(cap_bytes=4096, max_entry_frac=1.0)
    keys = [cache.key([f"text {i}"], b"\0") for i in range(64)]
    assert len(set(keys)) == 64
    for i, key in enumerate(keys):
        cache.put(key, array("i", [i] * 8))
        assert cache.nbytes <= cache.cap_bytes
    assert 0 < len(cache) < 64
    assert cache.get(keys[0]) is None  # evicted first
    assert list(cache.get(keys[-1])) == [63] * 8
    # Keys are prefix-free over texts and flags.
    assert cache.key(["ab", "c"], b"\0\0") != cache.key(["a", "bc"], b"\0\0")
    assert cache.key(["ab"], b"\0") != cache.key(["ab"], b"\1")


@pytest.mark.parametrize(
    "options",
    [
        KimiK3RendererOptions(fast_split=True),
        KimiK3RendererOptions(token_cache_bytes=1 << 20),
        KimiK3RendererOptions(fast_split=True, token_cache_bytes=1 << 20),
    ],
)
def test_chat_encoder_is_exact_and_leaves_tokenizer_unchanged(
    pin_fake_sources, options
):
    tok = FakeK3Tokenizer()
    before = dict(vars(tok))
    encoder = build_chat_encoder(tok, FakeK3Tokenizer, options)
    assert encoder is not None
    assert vars(tok).keys() == before.keys()  # nothing installed on the tokenizer

    for n_turns in (1, 2, 5):
        conversation = _conversation(n_turns)
        expected = tok.apply_chat_template(conversation, tokenize=True)
        assert encoder.apply_chat_template(conversation, tokenize=True) == expected
        assert encoder.apply_chat_template(conversation, tokenize=True) == expected
        # The rendered text path is untouched.
        assert encoder.apply_chat_template(conversation) == tok.apply_chat_template(
            conversation
        )


def test_token_cache_hits_previous_messages(pin_fake_sources):
    tok = FakeK3Tokenizer()
    encoder = build_chat_encoder(
        tok, FakeK3Tokenizer, KimiK3RendererOptions(token_cache_bytes=1 << 20)
    )
    assert encoder is not None and encoder.cache is not None
    assert len(encoder.cache) == 0  # the self-test leaves the cache empty

    encoder.apply_chat_template(_conversation(4), tokenize=True)
    calls = tok.model.calls
    # One more turn: only the two new messages miss (five segments each); the
    # earlier messages and the generation prompt are cache hits.
    encoder.apply_chat_template(_conversation(5), tokenize=True)
    assert tok.model.calls - calls == 2 * 5


def test_chat_encoder_refuses_unpinned_sources():
    # No pins patched: the fake's sources differ from the checkpoint's.
    tok = FakeK3Tokenizer()
    assert (
        build_chat_encoder(tok, FakeK3Tokenizer, KimiK3RendererOptions(fast_split=True))
        is None
    )


def test_chat_encoder_refuses_other_tokenizers(pin_fake_sources):
    class Other:
        model = None

    options = KimiK3RendererOptions(fast_split=True)
    assert build_chat_encoder(Other(), Other, options) is None
    off = KimiK3RendererOptions()
    assert build_chat_encoder(FakeK3Tokenizer(), FakeK3Tokenizer, off) is None


def test_chat_encoder_disabled_when_self_test_fails(pin_fake_sources, monkeypatch):
    def wrong_split(s, n):
        yield s[:1]

    monkeypatch.setattr(frontend, "make_fast_split", lambda orig: wrong_split)
    tok = FakeK3Tokenizer()
    assert (
        build_chat_encoder(tok, FakeK3Tokenizer, KimiK3RendererOptions(fast_split=True))
        is None
    )


# ---------------------------------------------------------------------------
# Byte-level detokenizer
# ---------------------------------------------------------------------------


def _request(skip_special_tokens: bool = True, **kwargs) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="req-int",
        external_req_id="req",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(
            skip_special_tokens=skip_special_tokens, **kwargs
        ),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


class ByteTokenizer(FakeK3Tokenizer):
    """Token ids >= 2000 are single raw bytes (id - 2000)."""

    def __init__(self) -> None:
        super().__init__()
        model = self.model
        orig = model.decode_single_token_bytes

        def decode_single_token_bytes(token_id):
            if 2000 <= token_id < 2256:
                return bytes([token_id - 2000])
            return orig(token_id)

        self.model = SimpleNamespace(
            encode=model.encode, decode_single_token_bytes=decode_single_token_bytes
        )


def _decode(detokenizer, token_ids):
    return "".join(detokenizer.decode_next(t) for t in token_ids)


def test_byte_detokenizer_holds_partial_characters_and_drops_specials():
    tok = ByteTokenizer()
    detok = make_k3_byte_detokenizer(tok, _request())
    assert isinstance(detok, K3ByteIncrementalDetokenizer)
    euro = [2000 + b for b in "€".encode()]  # three bytes
    assert detok.decode_next(euro[0]) == ""
    assert detok.decode_next(euro[1]) == ""
    assert detok.decode_next(euro[2]) == "€"
    assert _decode(detok, [ord("h"), SPECIALS["<|sep|>"], ord("i")]) == "hi"
    # Invalid bytes become U+FFFD.
    assert detok.decode_next(2000 + 0xFF) == "�"
    # Ids outside the vocabulary decode to nothing.
    assert detok.decode_next(0x110000 + 5) == ""


def test_byte_detokenizer_keeps_specials_without_skip():
    tok = ByteTokenizer()
    detok = make_k3_byte_detokenizer(tok, _request(skip_special_tokens=False))
    assert _decode(detok, [ord("a"), SPECIALS["<|sep|>"], ord("b")]) == "a<|sep|>b"


def test_byte_detokenizer_only_for_k3_tiktoken():
    assert make_k3_byte_detokenizer(SimpleNamespace(), _request()) is None


def test_incremental_detokenizer_uses_the_factory():
    tok = ByteTokenizer()
    detok = IncrementalDetokenizer.from_new_request(
        tok, _request(), factory=make_k3_byte_detokenizer
    )
    assert isinstance(detok, K3ByteIncrementalDetokenizer)
    # No tokenizer: no detokenization, whatever the factory.
    detok = IncrementalDetokenizer.from_new_request(
        None, _request(), factory=make_k3_byte_detokenizer
    )
    assert type(detok) is IncrementalDetokenizer


def test_output_processor_streams_through_the_factory():
    tok = ByteTokenizer()
    processor = OutputProcessor(
        tok, collect_stats=False, detokenizer_factory=make_k3_byte_detokenizer
    )
    processor.add_request(_request(), prompt=None)
    state = processor.request_states["req-int"]
    assert isinstance(state.detokenizer, K3ByteIncrementalDetokenizer)
    euro = [2000 + b for b in "€".encode()]
    processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-int",
                new_token_ids=[ord("a"), SPECIALS["<|sep|>"], *euro],
            )
        ]
    )
    assert state.detokenizer.output_text == "a€"


# ---------------------------------------------------------------------------
# Through the renderer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "renderer_kwargs",
    [{"fast_split": True}, {"fast_split": True, "token_cache_bytes": "1M"}],
)
def test_renderer_uses_its_encoder_with_identical_ids(
    pin_fake_sources, renderer_kwargs
):
    from tests.renderers.test_kimi_k3 import _make_renderer
    from vllm.renderers import ChatParams

    plain = _make_renderer(FakeK3Tokenizer())
    fast = _make_renderer(FakeK3Tokenizer(), renderer_kwargs=renderer_kwargs)
    assert plain._chat_encoder is None
    assert fast._chat_encoder is not None

    messages = _conversation(3)
    _, expected = plain.render_messages(messages, ChatParams())
    for _ in range(2):  # second pass: cache hits
        _, prompt = fast.render_messages(messages, ChatParams())
        assert prompt["prompt_token_ids"] == expected["prompt_token_ids"]
