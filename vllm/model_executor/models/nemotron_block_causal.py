# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout of a NemotronForDecision block-causal read.

A block-causal read serves a NemotronForDecision checkpoint with a
content-defined split of its prompt into blocks, set through
`decision_block_causal` (for example with `--hf-overrides`). A *closed block*
ends after a delimiter token once it holds `min_block_len` tokens, or at
`max_block_len` tokens, for at most `max_blocks` blocks; closed blocks only
form before the last occurrence of `final_block_marker` in the prompt (no
closed block without one). A closed block attends to itself and to every
earlier block; the final block, the rest of the prompt, attends to the whole
prompt.

A block end depends only on the tokens before it, so the KV of a closed block
is the same in every prompt that starts with the same blocks: the KV cache and
the prefix cache keep it. The scheduler, the block hasher and the model state
compute the same layout from the prompt.
"""

import bisect
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: HF config key of the block-causal read: an object with the keys of
#: `BlockCausalSpec`. Absent: the checkpoint reads bidirectionally.
BLOCK_CAUSAL = "decision_block_causal"
#: The text that starts the question of a NemotronForDecision prompt: closed
#: blocks end before its last occurrence.
FINAL_BLOCK_MARKER_TEXT = ' "question":'
#: A token whose text holds a newline, or ends with one of these once trailing
#: spaces are removed, can close a block.
DELIMITER_CHARS = (",", "}", "]", ".", ";", "\n")


def is_delimiter(text: str) -> bool:
    return "\n" in text or text.rstrip(" ").endswith(DELIMITER_CHARS)


def delimiter_token_ids(tokenizer: Any) -> list[int]:
    """The ids of the tokenizer's vocabulary that can close a block."""
    ids = []
    for token_id in range(len(tokenizer)):
        try:
            text = tokenizer.decode([token_id])
        except Exception:
            continue
        if is_delimiter(text):
            ids.append(token_id)
    return ids


@dataclass(frozen=True)
class BlockCausalSpec:
    """The `decision_block_causal` object of the HF config."""

    min_block_len: int
    max_block_len: int
    max_blocks: int
    final_block_marker: tuple[int, ...] = ()
    """Closed blocks end before the last occurrence of these tokens; empty: at
    most at the end of the prompt. The config hook encodes
    `FINAL_BLOCK_MARKER_TEXT` when the config does not name them."""
    delimiter_token_ids: frozenset[int] = field(default_factory=frozenset)
    """The ids that can close a block. The config hook takes those of the
    tokenizer when the config does not name them."""

    def __post_init__(self) -> None:
        if not 0 < self.min_block_len <= self.max_block_len:
            raise ValueError(
                f"{BLOCK_CAUSAL} needs 0 < min_block_len <= max_block_len, got "
                f"{self.min_block_len} and {self.max_block_len}."
            )
        if self.max_blocks < 1:
            raise ValueError(f"{BLOCK_CAUSAL}.max_blocks must be at least 1.")

    @classmethod
    def from_config(cls, hf_config: object) -> "BlockCausalSpec | None":
        """The block-causal read of `hf_config`, or None when it reads
        bidirectionally."""
        spec = getattr(hf_config, BLOCK_CAUSAL, None)
        if spec is None:
            return None
        if not isinstance(spec, Mapping):
            raise ValueError(
                f"{BLOCK_CAUSAL} takes an object with min_block_len, max_block_len "
                f"and max_blocks, not {spec!r}."
            )
        required = ("min_block_len", "max_block_len", "max_blocks")
        optional = ("final_block_marker", "delimiter_token_ids")
        if unknown := sorted(set(spec) - {*required, *optional}):
            raise ValueError(f"{BLOCK_CAUSAL} has unknown keys {unknown}.")
        if missing := [key for key in required if key not in spec]:
            raise ValueError(f"{BLOCK_CAUSAL} needs {', '.join(missing)}.")
        values = {key: spec[key] for key in required}
        lists = {key: spec.get(key, ()) for key in optional}
        if not all(type(v) is int for v in values.values()) or not all(
            isinstance(v, (list, tuple)) and all(type(t) is int for t in v)
            for v in lists.values()
        ):
            raise ValueError(
                f"{BLOCK_CAUSAL} takes integers, and lists of token ids, got {spec!r}."
            )
        return cls(
            **values,
            final_block_marker=tuple(lists["final_block_marker"]),
            delimiter_token_ids=frozenset(lists["delimiter_token_ids"]),
        )

    def to_config(self) -> dict[str, Any]:
        return {
            "min_block_len": self.min_block_len,
            "max_block_len": self.max_block_len,
            "max_blocks": self.max_blocks,
            "final_block_marker": list(self.final_block_marker),
            "delimiter_token_ids": sorted(self.delimiter_token_ids),
        }


def final_block_start(ids: Sequence[int], marker: Sequence[int]) -> int:
    """Where the last occurrence of `marker` in `ids` starts; 0 without one.
    An empty marker: `len(ids)`."""
    m = len(marker)
    if m == 0:
        return len(ids)
    first, want = marker[0], tuple(marker)
    for i in range(len(ids) - m, -1, -1):
        if ids[i] == first and tuple(ids[i : i + m]) == want:
            return i
    return 0


def block_ends(ids: Sequence[int], limit: int, spec: BlockCausalSpec) -> list[int]:
    """The (exclusive) ends of the closed blocks of `ids`, all at most `limit`."""
    ends: list[int] = []
    start = 0
    for i in range(min(limit, len(ids))):
        n = i + 1 - start
        if n >= spec.max_block_len or (
            n >= spec.min_block_len and ids[i] in spec.delimiter_token_ids
        ):
            ends.append(i + 1)
            start = i + 1
            if len(ends) >= spec.max_blocks:
                break
    return ends


@dataclass
class BlockLayout:
    """The blocks of one prompt."""

    prompt_len: int
    ends: list[int]
    """The ends of the closed blocks, ascending; the final block ends the prompt."""
    _digests: dict[int, bytes] = field(default_factory=dict, repr=False)

    def chunk_end(self, start: int, end: int) -> int:
        """The end of a prefill chunk that may compute `[start, end)`: the last
        block end in `(start, end]`, or `start` when no block fits. A block is
        computed in one step, as its tokens attend to each other."""
        if end >= self.prompt_len:
            return end
        i = bisect.bisect_right(self.ends, end)
        if i and self.ends[i - 1] > start:
            return self.ends[i - 1]
        return start

    def largest_block(self) -> int:
        """The most tokens one step has to compute: the largest block."""
        starts = [0, *self.ends]
        return max(e - s for s, e in zip(starts, [*self.ends, self.prompt_len]))

    def block_end(self, position: int) -> int:
        """The end of the block that holds prompt `position`."""
        i = bisect.bisect_right(self.ends, position)
        return self.ends[i] if i < len(self.ends) else self.prompt_len

    def page_key(self, prompt: Sequence[int], end: int) -> tuple[Any, ...]:
        """Prefix-cache key of the KV page that ends at `end`, besides the
        tokens through `end`: the end and a digest of the block that holds the
        page's last token, whose KV depends on all of that block. A page past
        the prompt depends on the tokens through its end, and on where the
        prompt ends."""
        if end > self.prompt_len:
            return ("output", self.prompt_len)
        block_end = self.block_end(end - 1)
        digest = self._digests.get(block_end)
        if digest is None:
            i = bisect.bisect_left(self.ends, block_end)
            start = self.ends[i - 1] if i else 0
            digest = hashlib.sha256(
                np.asarray(prompt[start:block_end], dtype="<i8").tobytes()
            ).digest()
            self._digests[block_end] = digest
        return (block_end, digest)


def request_layout(spec: BlockCausalSpec, prompt: Sequence[int]) -> BlockLayout:
    """The layout of a prompt whose last token is the read (mask) token: the
    blocks of the prompt without it."""
    ids = prompt[:-1]
    ends = block_ends(ids, final_block_start(ids, spec.final_block_marker), spec)
    return BlockLayout(prompt_len=len(prompt), ends=ends)


@dataclass
class AttentionSegments:
    """One step's attention sequences: consecutive query rows of one request
    that attend to its keys `[0, seq_len)`, without a causal mask."""

    query_start_loc: list[int]
    seq_lens: list[int]
    rows: list[int]
    """The request (batch row) of each sequence."""


def split_segments(
    query_start_loc: Sequence[int],
    num_computed_tokens: Sequence[int],
    layouts: Sequence[BlockLayout | None],
) -> AttentionSegments:
    """Split each request's scheduled tokens at its block ends, and each token
    after its prompt on its own.

    Request `i` computes tokens `[c, c + n)`. The scheduler ends every prefill
    chunk on a block end, so a sequence holds all of its block's keys: the
    blocks of a chunk read as they would one after the other, and a chunk that
    starts inside a block (after a prefix-cache hit) reads that block's cached
    keys. A request without a layout is one sequence.
    """
    segments = AttentionSegments([0], [], [])

    def add(row: int, q_end: int, seq_len: int) -> None:
        if q_end > segments.query_start_loc[-1]:
            segments.query_start_loc.append(q_end)
            segments.seq_lens.append(seq_len)
            segments.rows.append(row)

    for i, layout in enumerate(layouts):
        base = int(query_start_loc[i])
        c = int(num_computed_tokens[i])
        end = c + int(query_start_loc[i + 1]) - base
        if layout is not None:
            for e in (*layout.ends, *range(max(layout.prompt_len, c + 1), end)):
                if c < e < end:
                    add(i, base + e - c, e)
        add(i, base + end - c, end)
    return segments
