# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact segment-cached tokenization for multi-turn chat prompts."""

import copy
import json
import logging
import re
import threading
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)

_MIN_CACHED_CHARS = 64


def _has_position_sensitive_pretokenizer(pretokenizer: Any) -> bool:
    """Reject pre-tokenizers whose output depends on whole-string position."""
    if pretokenizer is None:
        return False
    if not isinstance(pretokenizer, dict):
        return True
    if (
        pretokenizer.get("type") == "Metaspace"
        and pretokenizer.get("prepend_scheme") == "first"
    ):
        return True
    if pretokenizer.get("type") == "Sequence":
        children = pretokenizer.get("pretokenizers")
        if not isinstance(children, list):
            return True
        return any(_has_position_sensitive_pretokenizer(sub) for sub in children)
    return False


class SegmentTokenizer:
    """Thread-safe LRU-cached segment tokenizer for eligible HF tokenizers."""

    def __init__(self, tokenizer: Any, max_cached_tokens: int) -> None:
        if max_cached_tokens <= 0:
            raise ValueError(
                f"max_cached_tokens must be positive, got {max_cached_tokens}"
            )
        if not self.eligible(tokenizer):
            raise ValueError("Tokenizer is not eligible for exact segment caching")

        # Deep-copy the fast Rust backend and disable truncation/padding so
        # mutations on the outer tokenizer never affect cached segment encoding.
        backend = copy.deepcopy(tokenizer.backend_tokenizer)
        backend.no_truncation()
        backend.no_padding()
        self._backend = backend
        self.max_cached_tokens = max_cached_tokens

        added: dict[int, Any] = tokenizer.added_tokens_decoder
        vocab_size = max(
            int(backend.get_vocab_size(with_added_tokens=True)),
            max(added.keys(), default=0) + 1,
        )
        self._ints = list(range(vocab_size))
        self._special_ids: dict[str, int] = {
            tok.content: self._ints[tid] for tid, tok in added.items()
        }

        # Sort longest-first so regex alternation matches HF's leftmost-longest
        # added-vocabulary matcher identically.
        delimiters = sorted(self._special_ids.keys(), key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(tok) for tok in delimiters))

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, list[int]] = OrderedDict()
        self._cached_tokens = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def eligible(tokenizer: Any) -> bool:
        """Return True if this tokenizer is safe for exact segment caching."""
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            return False
        for attr in ("encode_batch", "get_vocab_size", "no_truncation", "no_padding"):
            if not callable(getattr(backend, attr, None)):
                return False

        if getattr(tokenizer, "split_special_tokens", False):
            return False
        if getattr(backend, "encode_special_tokens", False):
            return False

        added = getattr(tokenizer, "added_tokens_decoder", None)
        if not isinstance(added, dict) or not added:
            return False

        for token in added.values():
            if not getattr(token, "content", None):
                return False
            if (
                getattr(token, "lstrip", False)
                or getattr(token, "rstrip", False)
                or getattr(token, "single_word", False)
                or getattr(token, "normalized", False)
            ):
                return False

        to_str = getattr(backend, "to_str", None)
        if not callable(to_str):
            return False
        try:
            backend_json = json.loads(to_str())
        except Exception:
            return False
        if not isinstance(backend_json, dict):
            return False
        model = backend_json.get("model")
        if isinstance(model, dict) and model.get("dropout") not in (None, 0, 0.0):
            return False
        return not _has_position_sensitive_pretokenizer(
            backend_json.get("pre_tokenizer")
        )

    def encode(self, text: str) -> list[int]:
        """Encode `text` with `add_special_tokens=False` using segment caching."""
        if not text:
            return []

        parts: list[tuple[bool, str]] = []
        pos = 0
        for match in self._pattern.finditer(text):
            start = match.start()
            if start > pos:
                parts.append((False, text[pos:start]))
            parts.append((True, match.group(0)))
            pos = match.end()
        if pos < len(text):
            parts.append((False, text[pos:]))

        resolved: dict[str, list[int]] = {}
        todo: list[str] = []
        seen_misses: set[str] = set()

        with self._lock:
            for is_delim, val in parts:
                if is_delim:
                    continue
                if len(val) < _MIN_CACHED_CHARS:
                    if val not in seen_misses:
                        seen_misses.add(val)
                        todo.append(val)
                    continue
                cached = self._cache.get(val)
                if cached is not None:
                    self._cache.move_to_end(val)
                    self.hits += 1
                    resolved[val] = cached
                else:
                    self.misses += 1
                    if val not in seen_misses:
                        seen_misses.add(val)
                        todo.append(val)

        if todo:
            encodings = self._backend.encode_batch(todo, add_special_tokens=False)
            ints = self._ints
            n_ints = len(ints)
            new_entries: dict[str, list[int]] = {}
            for seg, encoding in zip(todo, encodings, strict=True):
                ids = [ints[i] if 0 <= i < n_ints else i for i in encoding.ids]
                resolved[seg] = ids
                if len(seg) >= _MIN_CACHED_CHARS:
                    new_entries[seg] = ids

            if new_entries:
                with self._lock:
                    for seg, ids in new_entries.items():
                        self._insert_locked(seg, ids)

        out: list[int] = []
        special_ids = self._special_ids
        for is_delim, val in parts:
            if is_delim:
                out.append(special_ids[val])
            else:
                out.extend(resolved[val])
        return out

    def _insert_locked(self, piece: str, ids: list[int]) -> None:
        num_tokens = len(ids)
        if num_tokens == 0 or num_tokens > self.max_cached_tokens:
            return
        if piece in self._cache:
            self._cache.move_to_end(piece)
            return
        while self._cache and self._cached_tokens + num_tokens > self.max_cached_tokens:
            _, evicted_ids = self._cache.popitem(last=False)
            self._cached_tokens -= len(evicted_ids)

        self._cache[piece] = ids
        self._cached_tokens += num_tokens


def create_segment_tokenizer(
    tokenizer: Any, max_cached_tokens: int
) -> SegmentTokenizer | None:
    """Create a `SegmentTokenizer` when enabled and supported, else `None`."""
    if max_cached_tokens <= 0 or not tokenizer:
        return None
    if not SegmentTokenizer.eligible(tokenizer):
        logger.warning("Tokenizer is not eligible for segment caching. Disabling.")
        return None
    return SegmentTokenizer(tokenizer, max_cached_tokens)
