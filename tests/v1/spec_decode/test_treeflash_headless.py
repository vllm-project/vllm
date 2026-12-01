# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The headless tree head (S0) against readable fp64 definitions of its hedge,
its Markov deltas and its builder, through `HeadlessTreeHead.draft` recorded
in a CUDA graph. The lattice, the sampler noise and the Markov tables are those
of `TreeHead`, tested in `test_treeflash_head.py`."""

import heapq
import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from tests.models.nemotron_h.utils import requires_cuda
from vllm.v1.worker.gpu.spec_decode.treeflash.headless import (
    HEDGE_WEIGHT,
    LAM_OFF,
    LAM_SPINE,
    MARKOV_EPS,
    NUM_KEPT,
    PAD,
    REPEAT_PENALTY,
    TOP_K,
    HeadlessTreeHead,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.speculator import load_tree_head

pytestmark = requires_cuda

VOCAB = 131072 - 5
# Tokens that the random rows favour, so that candidates meet the Markov rows
# of their parents, and one that most rows rank first, so that children
# repeat their parents.
COMMON = 64
FAVOURITE = 5


def _log_sum_exp(values) -> float:
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


def _reference_candidates(ids, lp, kept, noise, hedged: bool):
    """One lattice row: the builder's candidates in rank order and their
    log-probabilities on those candidates."""
    valid = [t for t in range(TOP_K) if lp[t] > -math.inf]
    if hedged:
        keep = [t for t in valid if kept[t]]
        log_z = _log_sum_exp([lp[t] for t in keep])
        log_q = {t: lp[t] - log_z for t in keep}
        log_z = _log_sum_exp([log_q[t] + noise[t] for t in keep])
        share = {t: math.exp(log_q[t] + noise[t] - log_z) for t in keep}
        z = {
            t: math.log(HEDGE_WEIGHT * share[t] + (1.0 - HEDGE_WEIGHT) * math.exp(q))
            for t, q in log_q.items()
        }
        log_z = _log_sum_exp(list(z.values()))
        score = {t: z[t] - log_z if t in z else PAD for t in valid}
        order = sorted(keep, key=lambda t: (-z[t], t))
        order += [t for t in valid if t not in z]
    else:
        score = {t: lp[t] for t in valid}
        order = valid
    chosen = order[:NUM_KEPT]
    log_z = _log_sum_exp([score[t] for t in chosen])
    return [ids[t] for t in chosen], [score[t] - log_z for t in chosen]


def _table_row(ids, values, token: int) -> dict:
    """A token's Markov row: entry id -> value."""
    return dict(zip(ids[token].tolist(), values[token].tolist()))


def _reference_scores(cand_ids, cand_lq, tables):
    """Scores `[row][parent slot][child]` of the rows 1..: the parent slot is
    the parent's rank, plus NUM_KEPT for a parent off the spine."""
    bigram_ids, bigram_counts, _, transition_ids, transition_probs = tables
    rows = []
    for row in range(1, len(cand_ids)):
        lq, tokens = cand_lq[row], cand_ids[row]
        slots: list = [None] * (2 * NUM_KEPT)
        for rank, parent in enumerate(cand_ids[row - 1]):
            seen = _table_row(bigram_ids, bigram_counts, parent)
            ahead = _table_row(transition_ids, transition_probs, parent)
            counts = [float(seen.get(x, 0)) for x in tokens]
            probs = [ahead.get(x, 0.0) for x in tokens]
            count_sum, prob_sum = sum(counts), sum(probs)
            shares = [
                (a / count_sum if count_sum else 0.0, b / prob_sum if prob_sum else 0.0)
                for a, b in zip(counts, probs)
            ]
            both = count_sum and prob_sum
            markov = [0.5 * (a + b) if both else a + b for a, b in shares]
            for off_spine, lam in enumerate((LAM_SPINE, LAM_OFF)):
                values = lq
                if count_sum or prob_sum:
                    mixed = [
                        (1.0 - lam) * q + lam * math.log(m + MARKOV_EPS)
                        for q, m in zip(lq, markov)
                    ]
                    log_z = _log_sum_exp(mixed)
                    values = [v - log_z for v in mixed]
                slots[rank + off_spine * NUM_KEPT] = [
                    v - REPEAT_PENALTY * (x == parent) for v, x in zip(values, tokens)
                ]
        rows.append(slots)
    return rows


def _reference_tree(cand_ids, scores):
    """Best-first tree over nested lists `scores[row][slot][c]`. A node's
    children are scored under its slot: its rank, plus NUM_KEPT off the spine
    (the chain of first candidates); the root's slot is the last. K times the
    best offer, the earliest among equals, becomes the next node."""
    num_nodes = len(cand_ids) + 1
    tokens, parent, depth, score = [], [-1], [0], [0.0]
    slot, spine = [2 * NUM_KEPT], [True]
    heap: list = []
    offers = itertools.count()

    def offer(node):
        row = scores[depth[node]][slot[node]]
        for c in range(NUM_KEPT):
            heapq.heappush(heap, (-(score[node] + row[c]), next(offers), node, c))

    offer(0)
    while len(parent) < num_nodes:
        neg_score, _, node, c = heapq.heappop(heap)
        tokens.append(cand_ids[depth[node]][c])
        parent.append(node)
        depth.append(depth[node] + 1)
        score.append(-neg_score)
        spine.append(spine[node] and c == 0)
        slot.append(c if spine[-1] else c + NUM_KEPT)
        if len(parent) < num_nodes:
            offer(len(parent) - 1)
    return tokens, parent


def _random_rows(num_rows: int, generator: torch.Generator) -> torch.Tensor:
    logits = 2 * torch.randn(num_rows, VOCAB, generator=generator)
    logits[:, :COMMON] += 6
    logits[:, FAVOURITE] += 3
    return logits.cuda()


def _verify(head, node_tokens, generator: torch.Generator) -> None:
    """Fold a verified tree into the Markov tables: random target rows, and
    the nodes 0..count accepted."""
    num_nodes = len(node_tokens)
    count = int(torch.randint(num_nodes, (1,), generator=generator))
    bonus = int(torch.randint(COMMON, (1,), generator=generator))
    sampled = node_tokens[1 : count + 1] + [bonus] + [-1] * (num_nodes - count - 1)
    head.update(
        _random_rows(num_nodes, generator),
        torch.tensor([node_tokens], device="cuda"),
        torch.arange(num_nodes, dtype=torch.int32, device="cuda"),
        torch.tensor([count], dtype=torch.int32, device="cuda"),
        torch.tensor([sampled], device="cuda"),
    )


def _assert_matches_reference(head, hedged, parent, drafts) -> None:
    lp = head.lp.double().tolist()
    rows = zip(head.ids.tolist(), lp, head.kept.tolist(), head.noise.tolist())
    candidates = [_reference_candidates(*row, hedged) for row in rows]
    cand_ids = [ids for ids, _ in candidates]
    cand_lq = [lq for _, lq in candidates]
    assert head.cand_ids.tolist() == cand_ids
    # fp64 throughout; scores reach |PAD| = 1e4.
    tolerance = dict(rtol=1e-12, atol=1e-12)
    expected = torch.tensor(cand_lq, dtype=torch.float64)
    torch.testing.assert_close(head.cand_lq.cpu(), expected, **tolerance)
    scores = head.tree_scores.cpu()
    assert torch.equal(scores[0, -1], head.cand_lq[0].cpu())
    tables = [table.cpu() for table in head.markov]
    expected = _reference_scores(cand_ids, cand_lq, tables)
    expected = torch.tensor(expected, dtype=torch.float64)
    torch.testing.assert_close(scores[1:, :-1], expected, **tolerance)
    # The builder only adds and compares the scores: exact.
    tokens, parents = _reference_tree(cand_ids, scores.tolist())
    assert parent.tolist() == parents
    assert drafts.tolist() == tokens


@pytest.mark.parametrize(("num_drafts", "use_fp64"), [(11, False), (7, True)])
def test_headless_draft_matches_reference(num_drafts: int, use_fp64: bool):
    """Steps of one request, recorded once and replayed on new drafter rows,
    sampling state and Markov tables: the hedge on rows sampled at
    temperature 1.0 only, the deltas of the tables of each replay, and the
    tree."""
    speculative_config = SimpleNamespace(
        tree_head="headless", num_speculative_tokens=num_drafts
    )
    embedding = SimpleNamespace(num_embeddings=VOCAB)
    head = load_tree_head(speculative_config, embedding, 16, torch.device("cuda"))
    assert isinstance(head, HeadlessTreeHead)
    generator = torch.Generator().manual_seed(num_drafts)
    head.start_request(torch.randint(COMMON, (300,), generator=generator).cuda())

    seeds = torch.tensor([1234], device="cuda")
    temperature = torch.ones(1, device="cuda")
    sample_pos = 100 + torch.arange(1, num_drafts + 1, device="cuda")
    mapping = torch.zeros(num_drafts, dtype=torch.int32, device="cuda")
    parent = torch.zeros(num_drafts + 1, dtype=torch.int32, device="cuda")
    drafts = torch.zeros(num_drafts, dtype=torch.int64, device="cuda")
    logits = _random_rows(num_drafts, generator)
    hidden = torch.zeros(num_drafts, 16, device="cuda")
    root = torch.zeros(1, dtype=torch.int64, device="cuda")

    def draft():
        head.draft(
            hidden,
            logits,
            root,
            seeds,
            temperature,
            sample_pos,
            mapping,
            use_fp64,
            parent,
            drafts,
        )

    # The first call compiles the kernels.
    draft()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        draft()
    for step, temp in enumerate([1.0, 0.0, 1.0, 0.7, 1.0, 1.0]):
        logits.copy_(_random_rows(num_drafts, generator))
        # A peaked row: its nucleus is shorter than NUM_KEPT.
        logits[1, FAVOURITE] += 12
        temperature.fill_(temp)
        seeds.fill_(step)
        sample_pos.add_(num_drafts + 1)
        graph.replay()
        _assert_matches_reference(head, temp == 1.0, parent, drafts)
        _verify(head, [int(root)] + drafts.tolist(), generator)
