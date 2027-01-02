# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token ids of recent long prompts, reused by the next turn of a conversation.

A multi-turn (agentic) chat request carries the whole conversation, and the next
turn's rendered prompt starts with the previous turn's text. An HF fast tokenizer
splits its added tokens (the chat template's special tokens) out of the text
before it normalizes and pre-tokenizes the pieces between them, so the ids of a
text equal the ids of its pieces cut right after any added token, concatenated.
This cache keeps, for each recent long prompt, its ids and a rolling digest of the
text at every such cut; a new prompt reuses the ids up to its deepest cut that a
cached prompt shares and encodes only the rest, piece by piece. With a pre-tokenizer
that allows it, a long piece (one long message) is cut further, so that it is also
encoded in parallel.

Measured on 600 InferenceX AgentX requests (MiniMax-M3.1, prompts p50 479K
characters / 157K tokens): encode p50 152 -> 9 ms, p90 525 -> 103 ms, ids equal on
every request; 98% of the characters are reused at the median.

Used only when every added token matches the raw text (no `lstrip` / `rstrip`
/ `single_word`; `normalized` only under an identity normalizer and when no two
added tokens can overlap in a text) and the pre-tokenizer treats every piece the
same (no Metaspace with `prepend_scheme="first"`), for prompts of at least
`MIN_CHARS` encoded without special tokens and without offsets. The first
`VERIFY_FIRST` prompts it serves are also encoded whole and compared; a mismatch
turns it off for the process. It keeps at most `--renderer-prefix-token-cache-tokens`
ids, evicting the least recently used prompts; 0 turns it off.
"""

import array
import hashlib
import json
import threading
from collections import OrderedDict

import regex as re

from vllm.logger import init_logger

logger = init_logger(__name__)

MIN_CHARS = 16384  # shorter prompts encode in a few ms
VERIFY_FIRST = 8
SUPERSEDE_FRACTION = 0.9  # see `encode`: a hit entry reused this much is dropped
MAX_PIECE_CHARS = 16384  # longer pieces are cut where `_CUT_RE` allows

# With the `Split` patterns below, a run of letters always ends its pre-token before
# an ASCII character that is not a letter, and nothing looks behind, so cutting there
# keeps the ids.
_CUT_RE = re.compile(r"[A-Za-z](?=[\x00-@\[-`{-\x7f])")
_CONTRACTIONS = "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
_SPACES = r"\s*[\r\n]+|\s+(?!\S)|\s+"
_CUTTABLE_PATTERNS = (
    # Qwen2, Qwen3
    [
        (
            rf"{_CONTRACTIONS}|[^\r\n\p{{L}}\p{{N}}]?\p{{L}}+|\p{{N}}"
            rf"| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*|{_SPACES}"
        )
    ],
    # Qwen3.5 and later
    [
        (
            rf"{_CONTRACTIONS}|[^\r\n\p{{L}}\p{{N}}]?[\p{{L}}\p{{M}}]+|\p{{N}}"
            rf"| ?[^\s\p{{L}}\p{{M}}\p{{N}}]+[\r\n]*|{_SPACES}"
        )
    ],
    # GLM, Llama 3
    [
        (
            rf"{_CONTRACTIONS}|[^\r\n\p{{L}}\p{{N}}]?\p{{L}}+|\p{{N}}{{1,3}}"
            rf"| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*|{_SPACES}"
        )
    ],
    # DeepSeek-V3 and later
    [
        r"\p{N}{1,3}",
        "[一-龥\u3040-ゟ゠-ヿ]+",
        (
            r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"""
            "|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*"
            "|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
        ),
    ],
)


def _is_identity(normalizer: dict | None) -> bool:
    """Whether a tokenizer.json normalizer leaves every text unchanged."""
    if normalizer is None:
        return True
    return normalizer.get("type") == "Sequence" and all(
        _is_identity(n) for n in normalizer.get("normalizers", [])
    )


def _prepends_to_first_split(pre_tokenizer: dict | None) -> bool:
    """Whether a tokenizer.json pre-tokenizer prefixes only the input's first
    split (Metaspace "first"), which a piece encoded on its own would be."""
    if pre_tokenizer is None:
        return False
    if pre_tokenizer.get("type") == "Metaspace":
        return pre_tokenizer.get("prepend_scheme") == "first"
    return pre_tokenizer.get("type") == "Sequence" and any(
        _prepends_to_first_split(p) for p in pre_tokenizer.get("pretokenizers", [])
    )


def _can_cut_pieces(spec: dict) -> bool:
    """Whether cutting a text at `_CUT_RE` keeps its ids under this tokenizer.json."""
    steps = (spec.get("pre_tokenizer") or {}).get("pretokenizers") or [{}]
    *splits, last = steps
    return (
        # NFC never composes across two ASCII characters.
        (_is_identity(spec["normalizer"]) or spec["normalizer"] == {"type": "NFC"})
        and spec["model"]["type"] == "BPE"
        and not spec["model"].get("dropout")
        and [s.get("pattern") for s in splits]
        in [[{"Regex": p} for p in patterns] for patterns in _CUTTABLE_PATTERNS]
        and all(s["behavior"] == "Isolated" and not s["invert"] for s in splits)
        and last["type"] == "ByteLevel"
        and not last["add_prefix_space"]
        and not last["use_regex"]
    )


def _piece_ends(text: str, start: int, end: int) -> list[int]:
    """Where to cut `text[start:end]` so that no piece is much longer than
    `MAX_PIECE_CHARS`; a stretch with no safe place to cut stays whole."""
    ends = []
    while end - start > MAX_PIECE_CHARS:
        m = _CUT_RE.search(text, start + MAX_PIECE_CHARS - 1, end)
        if m is None:
            break
        start = m.end()
        ends.append(start)
    return ends


def _may_overlap(contents: list[str]) -> bool:
    """Whether two different added tokens can overlap in a text: one inside
    the other, or a proper suffix of one a proper prefix of the other."""
    tokens = set(contents)
    starts: dict[str, set[str]] = {}
    for c in contents:
        for i in range(1, len(c)):
            starts.setdefault(c[:i], set()).add(c)
    for c in contents:
        for i in range(1, len(c)):
            if starts.get(c[i:], set()) - {c}:
                return True
        for i in range(len(c)):
            for j in range(i + 1, len(c) + 1):
                if j - i < len(c) and c[i:j] in tokens:
                    return True
    return False


class PrefixTokenCache:
    def __init__(
        self,
        backend,
        pattern: re.Pattern,
        max_tokens: int,
        cut_pieces: bool = False,
    ) -> None:
        self._backend = backend  # a private tokenizers.Tokenizer, no truncation
        self._cut_pieces = cut_pieces
        self._pattern = pattern
        self._max_tokens = max_tokens  # cached ids, 4 bytes each
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, tuple[array.array, list[bytes]]] = OrderedDict()
        self._by_digest: dict[bytes, tuple[int, int]] = {}
        self._tokens = 0
        self._next_id = 0
        self._verify_left = VERIFY_FIRST
        self.enabled = True

    @classmethod
    def maybe_create(cls, tokenizer, max_tokens: int) -> "PrefixTokenCache | None":
        """A cache of up to `max_tokens` ids for an HF fast tokenizer whose
        added tokens match the raw text, else None (also for `max_tokens` 0)."""
        if max_tokens <= 0:
            return None
        try:
            from tokenizers import Tokenizer
        except ImportError:
            return None
        backend = getattr(tokenizer, "_tokenizer", None)
        if not isinstance(backend, Tokenizer) or getattr(
            tokenizer, "split_special_tokens", False
        ):
            return None
        added = list(backend.get_added_tokens_decoder().values())
        if not added or any(a.lstrip or a.rstrip or a.single_word for a in added):
            return None
        spec = backend.to_str()
        spec_dict = json.loads(spec)
        if _prepends_to_first_split(spec_dict.get("pre_tokenizer")):
            return None
        contents = sorted({a.content for a in added}, key=len, reverse=True)
        # The backend splits the raw text on the non-normalized added tokens,
        # normalizes the pieces, then splits them on the normalized ones. With
        # an identity normalizer that equals one split on all of them unless two
        # added tokens can overlap in a text (DeepSeek-V4.1 marks its chat
        # tokens normalized under an empty normalizer).
        if any(a.normalized for a in added) and (
            not _is_identity(spec_dict.get("normalizer")) or _may_overlap(contents)
        ):
            return None
        own = Tokenizer.from_str(spec)
        own.no_truncation()
        own.no_padding()
        pattern = re.compile("|".join(re.escape(c) for c in contents))
        logger.info(
            "Prefix token cache on for prompts of %d+ characters (%d added tokens, "
            "up to %d cached ids)",
            MIN_CHARS,
            len(contents),
            max_tokens,
        )
        return cls(own, pattern, max_tokens, _can_cut_pieces(spec_dict))

    def applies(self, text: str) -> bool:
        return self.enabled and len(text) >= MIN_CHARS

    def encode(self, text: str) -> list[int]:
        """The ids of `text` encoded without special tokens."""
        spans = [m.span() for m in self._pattern.finditer(text)]
        cuts = [end for _, end in spans]
        h = hashlib.blake2b(digest_size=16)
        digests, prev = [], 0
        for c in cuts:
            h.update(text[prev:c].encode())
            digests.append(h.copy().digest())
            prev = c
        best, head = -1, None
        hit_id: int | None = None  # the entry this prompt extends
        hit_n = 0
        with self._lock:
            for i in range(len(digests) - 1, -1, -1):
                hit = self._by_digest.get(digests[i])
                if hit is not None:
                    best, (hit_id, hit_n) = i, hit
                    self._entries.move_to_end(hit[0])
                    head = self._entries[hit[0]][0][: hit[1]]
                    break
        ids = head if head is not None else array.array("i")
        start = cuts[best] if best >= 0 else 0
        pieces, ends, p = [], [], start
        for token, c in spans[best + 1 :] + [(len(text), len(text))]:
            # Never cut inside the added token that ends the piece.
            for end in _piece_ends(text, p, token) if self._cut_pieces else ():
                pieces.append(text[p:end])
                ends.append(end)
                p = end
            if c > p:
                pieces.append(text[p:c])
                ends.append(c)
            p = c
        counts: dict[int, int] = {}
        k = best + 1
        if pieces:
            for enc, end in zip(
                self._backend.encode_batch_fast(pieces, add_special_tokens=False), ends
            ):
                ids.extend(enc.ids)
                while k < len(cuts) and cuts[k] <= end:
                    counts[k] = len(ids)
                    k += 1
        if self._verify_left > 0:
            whole = self._backend.encode(text, add_special_tokens=False).ids
            with self._lock:
                self._verify_left -= 1
            if whole != ids.tolist():
                self.enabled = False
                logger.warning(
                    "Prefix token cache off: ids of a %d-character prompt differ "
                    "from a whole encode",
                    len(text),
                )
                return whole
        with self._lock:
            for i in range(best + 1):  # the reused cuts now point at this prompt
                old = self._by_digest.get(digests[i])
                if old is not None:
                    counts[i] = old[1]
            eid = self._next_id
            self._next_id += 1
            self._entries[eid] = (ids, [digests[i] for i in counts])
            self._tokens += len(ids)
            for i, n in counts.items():
                self._by_digest[digests[i]] = (eid, n)
            # The entry this prompt extended (usually the conversation's previous
            # turn) is superseded when this prompt reuses nearly all of it: the
            # previous turn differs only in its tail (the generation prompt). Drop
            # it, so a conversation holds one entry instead of two until LRU
            # eviction; a later prompt sharing that tail re-encodes at most it.
            old_entry = self._entries.get(hit_id) if hit_id is not None else None
            if (
                hit_id is not None
                and old_entry is not None
                and hit_n >= SUPERSEDE_FRACTION * len(old_entry[0])
            ):
                for d in old_entry[1]:
                    if self._by_digest.get(d, (None,))[0] == hit_id:
                        del self._by_digest[d]
                del self._entries[hit_id]
                self._tokens -= len(old_entry[0])
            while self._tokens > self._max_tokens and len(self._entries) > 1:
                old_id, (old_ids, old_digests) = self._entries.popitem(last=False)
                self._tokens -= len(old_ids)
                for d in old_digests:
                    if self._by_digest.get(d, (None,))[0] == old_id:
                        del self._by_digest[d]
        return ids.tolist()
