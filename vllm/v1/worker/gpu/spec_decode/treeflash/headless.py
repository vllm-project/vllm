# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The headless tree head (S0): a draft tree from the drafter's own rows,
without a trained network, for drafters that have no tree head.

A draft step is the lattice and the sampler noise of `TreeHead`, then:

- The hedge picks `NUM_KEPT` candidates per drafter row. On a row that the
  target samples at temperature 1.0, q is the drafter's distribution on the
  nucleus of its candidates and c the share of each of them among the draws
  under the target sampler's own noise; candidates rank by
  `z = log(w * c + (1 - w) * q)`, renormalised on the nucleus. The others
  outside the nucleus follow at a score of `PAD`. On any other row the
  candidates are the drafter's best tokens at their log-probabilities.
- A child's score is its candidate score, renormalised over the row's
  `NUM_KEPT` candidates, plus a Markov delta from the request's bigram and
  transition tables (`TreeHead.markov`): the parent token's successors and
  the target's next tokens after it are mixed into the child's distribution
  with weight `LAM_SPINE` under a parent on the spine (the chain of first
  candidates) and `LAM_OFF` under any other parent, and a child at depth 2 or
  more that repeats its parent's token loses `REPEAT_PENALTY`. The root's
  children get no delta.
- The best-first builder of `TreeHead` with spine slots builds the tree.

The constants are those of the reference SoloSpec configuration (S0) on
Nemotron-3.5-Super: hedge preset "b10w3" and Markov variant "m0s_r1". Under
sample-and-match the committed tokens are those of the target's sampler
whatever the tree, so the head only changes how many drafts are accepted.
"""

from typing import NamedTuple

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.treeflash.head import TreeHead, build_tree

# Candidates per drafter row in the lattice: the drafter's top 20.
TOP_K = 20
# Nucleus of the hedge's keep set and of the Markov transition rows.
TOP_P = 0.95
# Candidates per drafter row that the builder offers.
NUM_KEPT = 6
# Weight of the target-noise share c in the hedge.
HEDGE_WEIGHT = 0.3
# Score of a candidate outside the nucleus, before the row's renormalisation.
PAD = -1.0e4
# Entries per token in the Markov tables.
MARKOV_SLOTS = 8
# Weight of the Markov distribution under a parent on and off the spine.
LAM_SPINE = 0.15
LAM_OFF = 0.30
# Added to the Markov probability of every candidate before its log.
MARKOV_EPS = 1e-3
# Subtracted from a child at depth >= 2 that repeats its parent's token.
REPEAT_PENALTY = 1.0


@triton.jit
def _log_sum_exp(x, mask, axis: tl.constexpr):
    """log(sum(exp(x))) over the entries of `mask` along `axis`, fp64, with
    `axis` kept as a dimension of size 1."""
    x_max = tl.max(tl.where(mask, x, float("-inf")), axis=axis, keep_dims=True)
    x_max = tl.where(x_max > float("-inf"), x_max, 0.0)
    terms = tl.where(mask, tl.exp(x - x_max), 0.0)
    return x_max + tl.log(tl.sum(terms, axis=axis, keep_dims=True))


@triton.jit
def _candidates_kernel(
    ids_ptr,
    lp_ptr,
    kept_ptr,
    noise_ptr,
    temperature_ptr,
    req_state_ptr,
    cand_ids_ptr,
    cand_lq_ptr,
    TOP_K: tl.constexpr,
    NUM_KEPT: tl.constexpr,
    LANES: tl.constexpr,
    HEDGE_WEIGHT: tl.constexpr,
    PAD: tl.constexpr,
):
    """The `NUM_KEPT` candidates of one drafter row in rank order, and their
    log-probabilities on those candidates, from the lattice row."""
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, LANES)
    is_candidate = lane < TOP_K
    entry = row * TOP_K + lane
    ids = tl.load(ids_ptr + entry, mask=is_candidate, other=0)
    lp = tl.load(lp_ptr + entry, mask=is_candidate, other=float("-inf"))
    lp = lp.to(tl.float64)
    valid = lp > float("-inf")
    kept = (tl.load(kept_ptr + entry, mask=is_candidate, other=0) != 0) & valid
    noise = tl.load(noise_ptr + entry, mask=is_candidate, other=0.0)
    # -1 marks an inert sampling row (graph capture, dummy batches).
    req_state = tl.load(req_state_ptr + row).to(tl.int64)
    temperature = tl.load(temperature_ptr + tl.maximum(req_state, 0))
    hedged = (req_state >= 0) & (temperature == 1.0)

    # A Python float in arithmetic, or assigned to a name, is rounded to fp32.
    weight = tl.full((), HEDGE_WEIGHT, tl.float64)
    weight_q = tl.full((), 1.0 - HEDGE_WEIGHT, tl.float64)
    # log q: the drafter's distribution on the nucleus.
    log_q = lp - _log_sum_exp(lp, kept, 0)
    coupled = tl.where(kept, log_q + noise, float("-inf"))
    share = tl.exp(coupled - _log_sum_exp(coupled, kept, 0))
    z = tl.log(weight * share + weight_q * tl.exp(log_q))
    z = tl.where(kept, z, float("-inf"))
    hedge = tl.where(kept, z - _log_sum_exp(z, kept, 0), tl.full((), PAD, tl.float64))
    hedge = tl.where(valid, hedge, float("-inf"))

    # Rank: the kept candidates by z descending (the valid ones by
    # log-probability on a row without the hedge), then the other valid ones,
    # then the entries without a candidate; the lattice order among equals.
    score = tl.where(hedged, hedge, lp)
    group = tl.where(
        hedged,
        tl.where(kept, 0, tl.where(valid, 1, 2)),
        tl.where(valid, 0, 2),
    )
    group = tl.where(is_candidate, group, 3)
    key = tl.where(group == 0, -tl.where(hedged, z, lp), 0.0)
    ahead = (group[None, :] < group[:, None]) | (
        (group[None, :] == group[:, None])
        & (
            (key[None, :] < key[:, None])
            | ((key[None, :] == key[:, None]) & (lane[None, :] < lane[:, None]))
        )
    )
    rank = tl.sum(ahead.to(tl.int32), axis=1)

    chosen = rank < NUM_KEPT
    log_partition = _log_sum_exp(score, chosen & (score > float("-inf")), 0)
    lq = tl.where(score > float("-inf"), score - log_partition, float("-inf"))
    out = row * NUM_KEPT + rank
    tl.store(cand_ids_ptr + out, ids, mask=chosen)
    tl.store(cand_lq_ptr + out, lq, mask=chosen)


@triton.jit
def _scores_kernel(
    cand_ids_ptr,
    cand_lq_ptr,
    bigram_ids_ptr,
    bigram_counts_ptr,
    transition_ids_ptr,
    transition_probs_ptr,
    scores_ptr,
    NUM_KEPT: tl.constexpr,
    KEPT_LANES: tl.constexpr,
    SLOTS: tl.constexpr,
    LAM_SPINE: tl.constexpr,
    LAM_OFF: tl.constexpr,
    MARKOV_EPS: tl.constexpr,
    REPEAT_PENALTY: tl.constexpr,
):
    """Scores [2 * NUM_KEPT + 1, NUM_KEPT] of one drafter row's candidates
    under each parent slot: a candidate of the previous row on the spine
    (slots `0..`), off it (slots `NUM_KEPT..`), or the root (the last)."""
    row = tl.program_id(0)
    num_slots = 2 * NUM_KEPT + 1
    child = tl.arange(0, KEPT_LANES)
    is_child = child < NUM_KEPT
    lq = tl.load(cand_lq_ptr + row * NUM_KEPT + child, mask=is_child, other=0.0)
    row_scores = scores_ptr + row * num_slots * NUM_KEPT
    if row == 0:
        # The root's children: the first row's own scores.
        tl.store(row_scores + (num_slots - 1) * NUM_KEPT + child, lq, mask=is_child)
        return

    parent = tl.arange(0, KEPT_LANES)
    is_parent = parent < NUM_KEPT
    tokens = tl.load(cand_ids_ptr + row * NUM_KEPT + child, mask=is_child, other=0)
    parent_tokens = tl.load(
        cand_ids_ptr + (row - 1) * NUM_KEPT + parent, mask=is_parent, other=0
    )
    # The Markov rows of each parent token, [parent, slot].
    entry = parent_tokens[:, None] * SLOTS + tl.arange(0, SLOTS)[None, :]
    bigram_ids = tl.load(bigram_ids_ptr + entry).to(tl.int64)
    bigram_counts = tl.load(bigram_counts_ptr + entry).to(tl.float64)
    transition_ids = tl.load(transition_ids_ptr + entry).to(tl.int64)
    transition_probs = tl.load(transition_probs_ptr + entry).to(tl.float64)
    # Counts and probabilities of each child after each parent, [parent,
    # child]. A candidate's id is in no table entry twice; empty entries are
    # -1, and candidates at -inf take no share.
    has_child = is_child & (lq > float("-inf"))
    match = has_child[None, :, None] & (tokens[None, :, None] == bigram_ids[:, None, :])
    counts = tl.sum(tl.where(match, bigram_counts[:, None, :], 0.0), axis=2)
    match = has_child[None, :, None] & (
        tokens[None, :, None] == transition_ids[:, None, :]
    )
    probs = tl.sum(tl.where(match, transition_probs[:, None, :], 0.0), axis=2)
    count_sum = tl.sum(counts, axis=1)[:, None]
    prob_sum = tl.sum(probs, axis=1)[:, None]
    has_counts = count_sum > 0.0
    has_probs = prob_sum > 0.0
    counts = counts / tl.where(has_counts, count_sum, 1.0)
    probs = probs / tl.where(has_probs, prob_sum, 1.0)
    markov = tl.where(has_counts & has_probs, 0.5 * (counts + probs), counts + probs)
    log_markov = tl.log(markov + tl.full((), MARKOV_EPS, tl.float64))
    known = has_counts | has_probs

    # A Python float in arithmetic, or assigned to a name, is rounded to fp32.
    lam_spine = tl.full((), LAM_SPINE, tl.float64)
    lam_off = tl.full((), LAM_OFF, tl.float64)
    lq = lq[None, :]
    finite = lq > float("-inf")
    penalty = tl.where(
        tokens[None, :] == parent_tokens[:, None],
        tl.full((), REPEAT_PENALTY, tl.float64),
        0.0,
    )
    store_mask = is_parent[:, None] & is_child[None, :]
    for off_spine in tl.static_range(2):
        lam = lam_spine
        if off_spine:
            lam = lam_off
        mixed = (1.0 - lam) * lq + lam * log_markov
        log_partition = _log_sum_exp(mixed, is_child[None, :], 1)
        finite_partition = tl.abs(log_partition) < float("inf")
        use_mix = known & finite_partition
        value = tl.where(use_mix, mixed - log_partition, lq) - penalty
        # The delta that the Markov tables add to a child's score.
        delta = tl.where(finite, value - lq, 0.0)
        slot = parent[:, None] + off_spine * NUM_KEPT
        tl.store(
            row_scores + slot * NUM_KEPT + child[None, :],
            lq + delta,
            mask=store_mask,
        )


class _Sizes(NamedTuple):
    """The sizes that `TreeHead` reads from its network; S0 has none."""

    vocab_size: int
    num_drafts: int
    num_candidates: int = TOP_K
    num_parent_slots: int = 2 * NUM_KEPT + 1
    markov_slots: int = MARKOV_SLOTS
    nucleus_top_p: float = TOP_P


class HeadlessTreeHead(TreeHead):
    """Tree head S0: the lattice, the sampler noise and the Markov tables of
    `TreeHead`, the hedge and the Markov deltas in place of its network, and
    its builder with spine slots. See the module docstring."""

    def __init__(self, vocab_size: int, num_drafts: int, device: torch.device) -> None:
        super().__init__(_Sizes(vocab_size, num_drafts), device)

        def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=device)

        # Per drafter row [K, 6]: the builder's candidates in rank order and
        # their log-probabilities on them; [K, 13, 6]: their scores under each
        # parent slot.
        self.cand_ids = zeros(num_drafts, NUM_KEPT, dtype=torch.int64)
        self.cand_lq = zeros(num_drafts, NUM_KEPT, dtype=torch.float64)
        self.tree_scores = zeros(
            num_drafts, 2 * NUM_KEPT + 1, NUM_KEPT, dtype=torch.float64
        )

    def draft(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        root: torch.Tensor,
        seeds: torch.Tensor,
        temperature: torch.Tensor,
        sample_pos: torch.Tensor,
        sample_idx_mapping: torch.Tensor,
        use_fp64_gumbel: bool,
        parent: torch.Tensor,
        drafts: torch.Tensor,
    ) -> None:
        """`TreeHead.draft`; the hidden states and the root are not read."""
        self._candidates(
            logits, seeds, temperature, sample_pos, sample_idx_mapping, use_fp64_gumbel
        )
        num_drafts = self.num_drafts
        _candidates_kernel[(num_drafts,)](
            self.ids,
            self.lp,
            self.kept,
            self.noise,
            temperature,
            sample_idx_mapping,
            self.cand_ids,
            self.cand_lq,
            TOP_K=TOP_K,
            NUM_KEPT=NUM_KEPT,
            LANES=triton.next_power_of_2(TOP_K),
            HEDGE_WEIGHT=HEDGE_WEIGHT,
            PAD=PAD,
            num_warps=1,
        )
        bigram_ids, bigram_counts, _, transition_ids, transition_probs = self.markov
        _scores_kernel[(num_drafts,)](
            self.cand_ids,
            self.cand_lq,
            bigram_ids,
            bigram_counts,
            transition_ids,
            transition_probs,
            self.tree_scores,
            NUM_KEPT=NUM_KEPT,
            KEPT_LANES=triton.next_power_of_2(NUM_KEPT),
            SLOTS=MARKOV_SLOTS,
            LAM_SPINE=LAM_SPINE,
            LAM_OFF=LAM_OFF,
            MARKOV_EPS=MARKOV_EPS,
            REPEAT_PENALTY=REPEAT_PENALTY,
            num_warps=1,
        )
        build_tree(self.tree_scores, self.cand_ids, parent, drafts, spine_slots=True)
