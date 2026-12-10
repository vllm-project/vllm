# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 frontend options, selected with ``--renderer-kwargs``.

Every option is off by default, which keeps the stock K3 renderer path.

``fast_split`` (bool) and ``token_cache_bytes`` (int, or a string with a
``K``/``M``/``G`` binary suffix)
    Exact speedups for chat tokenization. K3's tokenizer (the checkpoint's
    ``tokenization_kimi.TikTokenTokenizer``) renders a chat into XTML
    ``EncodeSegment`` objects and encodes every segment on its own:
    ``_encode_chat_segments`` concatenates
    ``_encode_text_piece(segment.text, segment.allow_special)``. The ids of a
    segment depend only on its text and its ``allow_special`` flag, so:

    - ``fast_split``: ``_encode_text_piece`` runs a pure-Python
      per-character loop (``_split_whitespaces_or_nonwhitespaces``) that cuts
      runs of whitespace or non-whitespace longer than 25k characters
      (tiktoken issue 195). When no such run exists that loop yields the text
      whole. The fast path proves this with a few C-level regex searches and
      falls back to the original loop otherwise.
    - ``token_cache_bytes``: a byte-bounded LRU of token ids over runs of
      segments. A run is one rendered message (the segments up to and
      including the ``<|end_of_msg|>`` control segment; the generation prompt
      is the last run). Agentic clients re-send the whole conversation every
      turn, so every message but the new ones hits.

    The renderer owns the encoding: it calls the checkpoint's
    ``apply_chat_template`` on a read-only view of the tokenizer whose
    ``_encode_chat_segments`` is this module's encoder. The tokenizer itself
    is never modified. The encoder is used only when the checkpoint's three
    methods match the sources it was written against and a self-test
    reproduces the checkpoint's own ids.

``skip_id_validation`` (bool)
    Mark chat prompts whose ids this renderer produced with the server's own
    tokenizer as ``server_tokenized``, so the input processor skips its
    O(prompt) out-of-vocabulary scan. User-supplied token ids are still
    checked.

``byte_detokenizer`` (bool)
    Detokenize outputs byte-level, the way the Rust (Dynamo) detokenizer
    does, so a frontend on vLLM's chat processor streams the same text as one
    on Dynamo's Rust processor: K3's XTML markers (``<|open|>``,
    ``<|close|>``, ...) are added tokens outside ``all_special_ids``, so the
    slow detokenizer prints them under ``skip_special_tokens`` and pads
    added-token boundaries with spaces. Here every tiktoken special id is
    dropped under ``skip_special_tokens`` and nothing is inserted. Served by
    the renderer's detokenizer factory
    (``BaseRenderer.get_incremental_detokenizer_factory``).
"""

import hashlib
import inspect
import os
import sys
import textwrap
import threading
import types
from array import array
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import regex as re

from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import (
    BaseIncrementalDetokenizer,
    IncrementalDetokenizer,
)

logger = init_logger(__name__)

END_OF_MSG = "<|end_of_msg|>"

_ENCODER_METHODS = (
    "_encode_chat_segments",
    "_encode_text_piece",
    "_split_whitespaces_or_nonwhitespaces",
)

# sha256 of textwrap.dedent(inspect.getsource(method)) for the checkpoints'
# tokenization_kimi.py: Kimi K3 (file sha256 f28ea66e2d86...) and Kimi K3.1
# (file sha256 204ee39fbf13...; only its _encode_text_piece differs, and it is
# still a function of the text and allow_special_tokens alone).
_PINNED_SOURCES: dict[str, tuple[str, ...]] = {
    "_encode_chat_segments": (
        "46ab075f05531cffc00555ac428179378f71a5c9de03aafc06f55e1cfaddb2b2",
    ),
    "_encode_text_piece": (
        "0d77618e639452f3c9c1a810f3d3d072e2a6f47e6ab293f0dd39e6bcfe50e115",
        "9e77ff746d2babda36f13643cb1956a1572da92795ca932895f66decf402828c",
    ),
    "_split_whitespaces_or_nonwhitespaces": (
        "b8f5acb3521037a488896765515d2569bc658ae7129ba1f202d5104565a9ad08",
    ),
}


def parse_bytes(value: int | str | None) -> int:
    """``"512M"`` -> 536870912; ``None``, empty or ``"0"`` -> 0."""
    if value is None or isinstance(value, bool):
        if value:
            raise ValueError("token_cache_bytes must be a size, not a bool")
        return 0
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"token_cache_bytes must be >= 0, got {value}")
        return value
    if not isinstance(value, str):
        raise ValueError(
            f"token_cache_bytes must be an int or a size string such as '512M', "
            f"got {value!r}"
        )
    v = value.strip().upper().removesuffix("IB").removesuffix("B")
    if not v:
        return 0
    mult = 1
    if v[-1] in "KMGT":
        mult = 1 << (10 * ("KMGT".index(v[-1]) + 1))
        v = v[:-1]
    size = int(float(v) * mult)
    if size < 0:
        raise ValueError(f"token_cache_bytes must be >= 0, got {value!r}")
    return size


@dataclass(frozen=True)
class KimiK3RendererOptions:
    """The K3 renderer's ``--renderer-kwargs``. Defaults equal stock."""

    fast_split: bool = False
    token_cache_bytes: int = 0
    skip_id_validation: bool = False
    byte_detokenizer: bool = False

    @classmethod
    def names(cls) -> frozenset[str]:
        return frozenset(f.name for f in fields(cls))

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any] | None) -> "KimiK3RendererOptions":
        kwargs = dict(kwargs) if isinstance(kwargs, Mapping) else {}
        if unknown := kwargs.keys() - cls.names():
            raise ValueError(
                f"Unknown Kimi K3 renderer_kwargs: {sorted(unknown)}; "
                f"supported: {sorted(cls.names())}"
            )
        for name in ("fast_split", "skip_id_validation", "byte_detokenizer"):
            if name in kwargs and not isinstance(kwargs[name], bool):
                raise ValueError(
                    f"renderer_kwargs.{name} must be a bool, got {kwargs[name]!r}"
                )
        if "token_cache_bytes" in kwargs:
            kwargs["token_cache_bytes"] = parse_bytes(kwargs["token_cache_bytes"])
        return cls(**kwargs)

    @property
    def wants_chat_encoder(self) -> bool:
        return self.fast_split or self.token_cache_bytes > 0


# ---------------------------------------------------------------------------
# Chat encoding: fast split and token-id cache
# ---------------------------------------------------------------------------


def _source_digest(fn: Any) -> str | None:
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return None
    return hashlib.sha256(src.encode()).hexdigest()


def _whitespace_classes() -> tuple[Any, Any]:
    """Regexes for one ``str.isspace`` / one non-``str.isspace`` character,
    built from ``str.isspace`` itself (``regex``'s ``\\s`` omits U+001C-1F)."""
    ws = "".join(f"\\u{c:04x}" for c in range(0x110000) if chr(c).isspace())
    return re.compile(f"[{ws}]"), re.compile(f"[^{ws}]")


def make_fast_split(orig_split: Callable[[str, int], Any]):
    """Exact replacement for ``_split_whitespaces_or_nonwhitespaces``.

    The original cuts ``s`` only inside a run (of whitespace, or of
    non-whitespace, as ``str.isspace`` decides) longer than ``max_len``;
    otherwise it yields ``s`` whole. With ``h = (max_len + 2) // 2``, any run
    of ``max_len + 1`` or more characters fully contains a window
    ``[k * h, k * h + h)``. So when every such window holds both a
    whitespace and a non-whitespace character, no cut happens and ``s`` is
    the only slice. Anything else falls back to the original loop, so the
    slices are identical in every case.
    """
    ws_search, nws_search = (p.search for p in _whitespace_classes())

    def fast_split(s: str, max_len: int):
        n = len(s)
        if n > max_len:
            h = (max_len + 2) // 2
            for p in range(0, n - h + 1, h):
                if ws_search(s, p, p + h) is None or nws_search(s, p, p + h) is None:
                    yield from orig_split(s, max_len)
                    return
        yield s

    return fast_split


class K3TokenCache:
    """Byte-bounded LRU of run digest -> int32 token ids.

    The key is a 128-bit SHA-256 digest, salted per process, of the run's
    exact segment texts and flags. O(1) per lookup, insert and eviction;
    guarded by a lock because the renderer's thread pool may have several
    workers. One cache per renderer (API-server process).
    """

    # OrderedDict slot and node per entry beyond sys.getsizeof(key) +
    # sys.getsizeof(value): 127 B measured with tracemalloc (CPython 3.12).
    ENTRY_OVERHEAD = 128

    def __init__(self, cap_bytes: int, max_entry_frac: float = 0.25):
        self.cap_bytes = cap_bytes
        self.max_entry_bytes = int(cap_bytes * max_entry_frac)
        self._d: OrderedDict[bytes, array] = OrderedDict()
        self._lock = threading.Lock()
        self.nbytes = 0
        self._salted = hashlib.sha256(os.urandom(16))
        self._key_overhead = sys.getsizeof(b"\0" * 16) + self.ENTRY_OVERHEAD

    def __len__(self) -> int:
        return len(self._d)

    def key(self, texts: list[str], flags: bytes) -> bytes:
        """Prefix-free digest of the run: segment count, flags, the length of
        every text (code points), then the concatenated texts."""
        h = self._salted.copy()
        h.update(len(flags).to_bytes(8, "little"))
        h.update(flags)
        h.update(array("q", map(len, texts)).tobytes())
        h.update("".join(texts).encode("utf-8", "surrogatepass"))
        return h.digest()[:16]

    def get(self, key: bytes) -> array | None:
        with self._lock:
            ids = self._d.get(key)
            if ids is not None:
                self._d.move_to_end(key)
            return ids

    def put(self, key: bytes, ids: array) -> None:
        size = sys.getsizeof(ids) + self._key_overhead
        if size > self.max_entry_bytes:
            return
        with self._lock:
            d = self._d
            if key in d:
                d.move_to_end(key)
                return
            d[key] = ids
            self.nbytes += size
            while self.nbytes > self.cap_bytes:
                _, old = d.popitem(last=False)
                self.nbytes -= sys.getsizeof(old) + self._key_overhead

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self.nbytes = 0


class _K3TokenizerView:
    """Read-only view of a K3 tokenizer for its own ``apply_chat_template``.

    Every attribute resolves on the tokenizer except ``_encode_chat_segments``,
    which goes to the renderer's encoder. The tokenizer is never modified.
    """

    __slots__ = ("_tok", "_encode_chat_segments")

    def __init__(self, tok: Any, encode_chat_segments: Callable[[Any], list[int]]):
        object.__setattr__(self, "_tok", tok)
        object.__setattr__(self, "_encode_chat_segments", encode_chat_segments)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("the K3 tokenizer view is read-only")


class K3ChatEncoder:
    """The renderer's own K3 chat encoder (fast split and/or token cache)."""

    def __init__(
        self,
        tokenizer: Any,
        tokenizer_cls: type,
        *,
        fast_split: bool,
        cache: K3TokenCache | None,
    ) -> None:
        self.tokenizer_cls = tokenizer_cls
        self.fast_split = fast_split
        self.cache = cache
        orig_split = tokenizer_cls._split_whitespaces_or_nonwhitespaces
        split = make_fast_split(orig_split) if fast_split else orig_split
        # The pinned `_encode_text_piece` reads only `self.model` and
        # `self._split_whitespaces_or_nonwhitespaces`.
        piece_self = types.SimpleNamespace(
            model=tokenizer.model, _split_whitespaces_or_nonwhitespaces=split
        )
        self._encode_piece = types.MethodType(
            tokenizer_cls._encode_text_piece, piece_self
        )
        self._split = split
        self.view = _K3TokenizerView(tokenizer, self.encode_chat_segments)

    def encode_chat_segments(self, segments: Any) -> list[int]:
        encode_piece = self._encode_piece
        cache = self.cache
        if cache is None:
            out: list[int] = []
            for seg in segments:
                out.extend(
                    encode_piece(seg.text, allow_special_tokens=seg.allow_special)
                )
            return out

        ids_out = array("i")
        texts: list[str] = []
        flags = bytearray()
        n = len(segments)
        for i, seg in enumerate(segments):
            text = seg.text
            special = seg.allow_special
            texts.append(text)
            flags.append(1 if special else 0)
            if (special and text == END_OF_MSG) or i == n - 1:
                key = cache.key(texts, bytes(flags))
                ids = cache.get(key)
                if ids is None:
                    piece_ids: list[int] = []
                    for t, f in zip(texts, flags):
                        piece_ids.extend(encode_piece(t, allow_special_tokens=bool(f)))
                    ids = array("i", piece_ids)
                    cache.put(key, ids)
                ids_out.extend(ids)
                texts = []
                flags = bytearray()
        return ids_out.tolist()

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any:
        """The checkpoint's ``apply_chat_template``, encoded by this encoder."""
        return self.tokenizer_cls.apply_chat_template(self.view, conversation, **kwargs)


def _reference_ids(cls: type, tok: Any, segments: Any) -> list[int]:
    """The checkpoint's own encoder and splitter, on a proxy that shares only
    the tiktoken model (the pinned sources use nothing else)."""
    ref = types.SimpleNamespace(
        model=tok.model,
        _split_whitespaces_or_nonwhitespaces=cls._split_whitespaces_or_nonwhitespaces,
    )
    ref._encode_text_piece = types.MethodType(cls._encode_text_piece, ref)
    return cls._encode_chat_segments(ref, segments)


_SELF_TEST_PROBES: tuple[tuple[str, bool], ...] = (
    ("<|open|>", True),
    ("message", False),
    (" role", False),
    ('="', False),
    ("user", False),
    ('"', False),
    ("<|sep|>", True),
    ("def f(x):\n    return x  # <|im_end|> stays text\n" * 50, False),
    ("x" * 30_000 + " " * 26_000 + "y" * 12_600 + " z", False),
    ("中文 テキスト    tabs\t\tand\r\nnewlines", False),
    ("<|close|>", True),
    ("message", False),
    ("<|sep|>", True),
    (END_OF_MSG, True),
    ("<|open|>", True),
    ("think", False),
    ("<|sep|>", True),
)


def _self_test(encoder: K3ChatEncoder, tok: Any, segment_cls: type) -> str | None:
    """Encode probe segments both ways; return a reason on any difference."""
    cls = encoder.tokenizer_cls
    segments = [segment_cls(t, allow_special=s) for t, s in _SELF_TEST_PROBES if t]
    ref = _reference_ids(cls, tok, segments)
    if encoder.encode_chat_segments(segments) != ref:
        return "self-test ids differ"
    if encoder.encode_chat_segments(segments) != ref:  # all cache hits
        return "self-test cached ids differ"
    if encoder.fast_split:
        orig = cls._split_whitespaces_or_nonwhitespaces
        for text, _ in _SELF_TEST_PROBES:
            for n in (25_000, 7, 1):
                if list(encoder._split(text, n)) != list(orig(text, n)):
                    return f"self-test split differs (n={n})"
    try:
        conversation = [{"role": "user", "content": "hi <|sep|> there"}]
        if encoder.apply_chat_template(
            conversation, tokenize=True
        ) != tok.apply_chat_template(conversation, tokenize=True):
            return "self-test chat ids differ"
    except Exception as e:  # noqa: BLE001 - any failure disables the encoder
        return f"self-test chat render failed: {e!r}"
    return None


def _find_segment_cls(tokenizer_cls: type) -> type | None:
    module = sys.modules.get(tokenizer_cls._encode_chat_segments.__module__)
    segment_cls = getattr(module, "EncodeSegment", None)
    if segment_cls is None:
        try:
            build = module.build_chat_segments  # type: ignore[union-attr]
            segment_cls = build.__globals__["EncodeSegment"]
        except (AttributeError, KeyError):
            segment_cls = None
    return segment_cls


def build_chat_encoder(
    tokenizer: Any,
    tokenizer_cls: type,
    options: KimiK3RendererOptions,
) -> K3ChatEncoder | None:
    """The renderer's K3 chat encoder, or None to keep the tokenizer's own
    (options off, an unrecognized tokenizer, or a failed self-test)."""
    if not options.wants_chat_encoder:
        return None
    if not all(hasattr(tokenizer_cls, m) for m in _ENCODER_METHODS) or not hasattr(
        tokenizer, "model"
    ):
        logger.warning(
            "Kimi K3 fast_split/token_cache_bytes requested but %s lacks %s; "
            "using the tokenizer's own encoding",
            tokenizer_cls.__name__,
            _ENCODER_METHODS,
        )
        return None
    for m in _ENCODER_METHODS:
        got = _source_digest(getattr(tokenizer_cls, m))
        if got not in _PINNED_SOURCES[m]:
            logger.warning(
                "Kimi K3 fast_split/token_cache_bytes requested but %s.%s differs "
                "from the pinned source (sha256 %s); using the tokenizer's own "
                "encoding",
                tokenizer_cls.__name__,
                m,
                got,
            )
            return None
    segment_cls = _find_segment_cls(tokenizer_cls)
    if segment_cls is None:
        logger.warning(
            "Kimi K3 fast_split/token_cache_bytes: no EncodeSegment class found; "
            "using the tokenizer's own encoding"
        )
        return None

    cache = (
        K3TokenCache(options.token_cache_bytes)
        if options.token_cache_bytes > 0
        else None
    )
    encoder = K3ChatEncoder(
        tokenizer, tokenizer_cls, fast_split=options.fast_split, cache=cache
    )
    why = _self_test(encoder, tokenizer, segment_cls)
    if cache is not None:
        cache.clear()
    if why is not None:
        logger.warning("Kimi K3 tokenizer speedups disabled: %s", why)
        return None
    logger.info(
        "Kimi K3 tokenizer speedups on: fast split %s, token cache %s",
        "on" if options.fast_split else "off",
        f"{options.token_cache_bytes} bytes" if cache is not None else "off",
    )
    return encoder


# ---------------------------------------------------------------------------
# Byte-level detokenizer
# ---------------------------------------------------------------------------


def k3_tiktoken_specials(tokenizer: Any) -> frozenset[int] | None:
    """Special ids of a Kimi K3 TikTokenTokenizer (a tiktoken model and a
    ``special_tokens`` map), else None."""
    model = getattr(tokenizer, "model", None)
    special = getattr(tokenizer, "special_tokens", None)
    if not isinstance(special, dict) or not hasattr(model, "decode_single_token_bytes"):
        return None
    return frozenset(special.values())


class K3ByteIncrementalDetokenizer(BaseIncrementalDetokenizer):
    """Output token bytes decoded as UTF-8 a token at a time, the way the Rust
    detokenizer does: while the pending bytes end inside a character, the
    whole pending run is held (none of it is emitted, and a run still
    incomplete when the stream ends is dropped); invalid bytes become U+FFFD.
    Special ids are dropped under skip_special_tokens; no prompt context."""

    def __init__(
        self,
        tokenizer: TokenizerLike,
        request: EngineCoreRequest,
        specials: frozenset[int],
    ) -> None:
        super().__init__(request)
        params = request.sampling_params
        assert params is not None
        self._specials = specials
        model = tokenizer.model  # type: ignore[attr-defined]
        self._token_bytes = model.decode_single_token_bytes
        self._skip_special = params.skip_special_tokens
        self._pending = b""

    def decode_next(self, next_token_id: int) -> str:
        if self._skip_special and next_token_id in self._specials:
            return ""
        try:
            data = self._token_bytes(next_token_id)
        except KeyError:
            # Outside the tiktoken vocabulary (e.g. padded embedding rows).
            return ""
        self._pending += data
        try:
            text = self._pending.decode("utf-8")
        except UnicodeDecodeError as e:
            if e.reason == "unexpected end of data" and e.end == len(self._pending):
                return ""  # ends inside a character: hold the whole run
            text = self._pending.decode("utf-8", errors="replace")
        self._pending = b""
        return text


def make_k3_byte_detokenizer(
    tokenizer: TokenizerLike, request: EngineCoreRequest
) -> IncrementalDetokenizer | None:
    """Detokenizer factory for ``byte_detokenizer``: the byte-level
    detokenizer for K3 tiktoken tokenizers, None (the stock choice) for
    anything else."""
    specials = k3_tiktoken_specials(tokenizer)
    if specials is None:
        return None
    return K3ByteIncrementalDetokenizer(tokenizer, request, specials)
