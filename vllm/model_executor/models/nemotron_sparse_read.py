# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan of a NemotronForDecision sparse read.

A sparse read is a faster, approximate read of a long prompt with the same
checkpoint, set through `decision_sparse_read` (for example with
`--hf-overrides`). Layers `0..layer` read every token. The later layers read
only these rows, at their original positions:

* the prompt up to and including the token after the state key, and the
  first `window` state tokens;
* the last `window` state tokens and everything after the state (the
  question, its options and the mask);
* the `keep - 2 * window` remaining state tokens that the question puts the
  most attention on in layer `layer`.

The state of a plain read runs from the token after the first `state_marker`
to the token before the last `question_marker`. In a packed read, it runs to
the end of the shared tokens, and the attention of every question's tokens
ranks it. A read whose state has at most `keep` tokens is dense.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.sampling_params import SamplingParams

#: HF config key of the sparse read: an object with `enabled` and the keys of
#: `SparseReadSpec`. Absent, or `enabled` false: every read is dense.
SPARSE_READ = "decision_sparse_read"
#: The text that opens the state of a NemotronForDecision prompt.
STATE_MARKER_TEXT = '{"state":'
#: The text that starts the question of a NemotronForDecision prompt.
QUESTION_MARKER_TEXT = ' "question":'
#: HF config key of the block-causal read, which reads with another mask.
BLOCK_CAUSAL = "decision_block_causal"


@dataclass(frozen=True)
class SparseReadSpec:
    """The `decision_sparse_read` object of the HF config."""

    layer: int = 15
    """The last layer that reads every token; its attention ranks the state."""
    keep: int = 2048
    """State tokens the later layers read, the two windows included."""
    window: int = 256
    """State tokens always read at each end of the state."""
    state_marker: tuple[int, ...] = ()
    """The token ids of `STATE_MARKER_TEXT`. The config hook encodes it when
    the config does not name them."""
    question_marker: tuple[int, ...] = ()
    """The token ids of `QUESTION_MARKER_TEXT`, filled the same way."""

    @classmethod
    def from_config(cls, hf_config: object) -> "SparseReadSpec | None":
        """The sparse read of `hf_config`, or None when every read is dense."""
        spec = getattr(hf_config, SPARSE_READ, None)
        if spec is None:
            return None
        if not isinstance(spec, Mapping):
            raise ValueError(
                f"{SPARSE_READ} takes an object such as "
                f'{{"enabled": true}}, not {spec!r}.'
            )
        ints = ("layer", "keep", "window")
        lists = ("state_marker", "question_marker")
        if unknown := sorted(set(spec) - {"enabled", *ints, *lists}):
            raise ValueError(f"{SPARSE_READ} has unknown keys {unknown}.")
        enabled = spec.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError(
                f"{SPARSE_READ}.enabled is true or false, not {enabled!r}."
            )
        if not enabled:
            return None
        if not all(type(spec.get(key, 0)) is int for key in ints) or not all(
            isinstance(spec.get(key, ()), (list, tuple))
            and all(type(t) is int for t in spec.get(key, ()))
            for key in lists
        ):
            raise ValueError(
                f"{SPARSE_READ} takes integers, and lists of token ids, got {spec!r}."
            )
        read = cls(
            **{key: spec[key] for key in ints if key in spec},
            **{key: tuple(spec[key]) for key in lists if key in spec},
        )
        last = getattr(hf_config, "num_hidden_layers", 0) - 2
        if not 1 <= read.layer <= last:
            raise ValueError(
                f"{SPARSE_READ}.layer is the last layer that reads every token, "
                f"from 1 to {last}, not {read.layer}."
            )
        if not 0 < 2 * read.window <= read.keep:
            raise ValueError(
                f"{SPARSE_READ} needs 0 < 2 * window <= keep, got window "
                f"{read.window} and keep {read.keep}."
            )
        return read

    def to_config(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "layer": self.layer,
            "keep": self.keep,
            "window": self.window,
            "state_marker": list(self.state_marker),
            "question_marker": list(self.question_marker),
        }


@dataclass(frozen=True, slots=True)
class SparsePlan:
    """The rows of one sparse read: `[0, lo)` and `[hi, num_tokens)`, and the
    `top` rows of `[lo, hi)` that the queries `[queries, num_tokens)` put the
    most attention on, over the keys `[0, keys)`."""

    num_tokens: int
    lo: int
    hi: int
    top: int
    queries: int
    keys: int
    lengths: list[int] | None
    """The segment lengths of a packed read; None for a plain read."""

    @property
    def num_rows(self) -> int:
        return self.lo + self.top + self.num_tokens - self.hi

    def kept_lengths(self) -> list[int] | None:
        """The segment lengths of the rows the read keeps."""
        if self.lengths is None:
            return None
        return [self.lengths[0] - (self.hi - self.lo - self.top), *self.lengths[1:]]


@dataclass(slots=True)
class SparseReadBatch:
    """The requests of a step that holds sparse reads."""

    query_start_loc: list[int]
    plans: list[SparsePlan | None]
    """The plan of each request; None: a dense read."""
    lengths: list[list[int] | None]
    """The segment lengths of each packed read; None: a plain read."""


def find(ids: np.ndarray, marker: Sequence[int], last: bool = False) -> int:
    """Where the first (or last) occurrence of `marker` in `ids` starts; -1
    without one."""
    n, m = len(ids), len(marker)
    if m == 0 or n < m:
        return -1
    hit = np.ones(n - m + 1, dtype=bool)
    for j, token in enumerate(marker):
        hit &= ids[j : n - m + 1 + j] == token
    found = np.flatnonzero(hit)
    if not found.size:
        return -1
    return int(found[-1] if last else found[0])


def sparse_plan(
    spec: SparseReadSpec,
    prompt_token_ids: Sequence[int],
    lengths: list[int] | None = None,
    params: SamplingParams | None = None,
) -> SparsePlan | None:
    """The plan of a prompt (a packed read with its segment `lengths`), or
    None when it is read dense: its state fits `keep`, it has no state or
    question marker, or it asks for prompt logprobs on a row it drops."""
    ids = np.asarray(prompt_token_ids)
    n = len(ids)
    if n <= spec.keep:
        return None
    if lengths is None:
        question = find(ids, spec.question_marker, last=True)
        if question < 1:
            return None
        queries, keys = question - 1, n
    else:
        queries = keys = lengths[0]
    state = find(ids[:queries], spec.state_marker)
    if state < 0:
        return None
    start = state + len(spec.state_marker) + 1
    if queries - start <= spec.keep:
        return None
    lo, hi = start + spec.window, queries - spec.window
    if (
        params is not None
        and (
            params.prompt_logprobs is not None
            or params.prompt_logprob_token_ids is not None
        )
        and (params.prompt_logprob_start or 0) < hi
    ):
        return None
    return SparsePlan(n, lo, hi, spec.keep - 2 * spec.window, queries, keys, lengths)


def attention_mass(
    query: torch.Tensor,
    key: torch.Tensor,
    lo: int,
    hi: int,
    num_kv_heads: int,
    scale: float,
) -> torch.Tensor:
    """The float32 attention that the rows of `query` ([queries, heads,
    head_size]) put on `key[lo:hi]` (keys of `num_kv_heads` heads, one row per
    token): the softmax over all rows of `key` per head and query, summed over
    heads and queries. Queries go in chunks of at most 2**28 scores."""
    num_queries, num_heads, head_size = query.shape
    num_keys = key.shape[0]
    key = key.reshape(num_keys, num_kv_heads, head_size)
    mass = torch.zeros(num_keys, dtype=torch.float32, device=query.device)
    step = max(1, (1 << 28) // (num_heads * num_keys))
    for first in range(0, num_queries, step):
        rows = query[first : first + step].reshape(
            -1, num_kv_heads, num_heads // num_kv_heads, head_size
        )
        scores = torch.einsum("rkgd,nkd->kgrn", rows, key).float().mul_(scale)
        mass += scores.softmax(-1).sum((0, 1, 2))
    return mass[lo:hi]
