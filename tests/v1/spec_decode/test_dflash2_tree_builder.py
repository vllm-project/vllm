# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools

import numpy as np
import pytest

from vllm.v1.worker.gpu.spec_decode.dflash2.tree_builder import (
    DraftTree,
    build_tree,
    build_tree_from_logits,
    edge_logits_to_logprobs,
)


def random_lattice(rng, steps, top_k):
    ids = rng.integers(0, 50_000, size=(steps, top_k))
    logits = rng.normal(size=(steps, top_k, top_k)) * 2.0
    return ids, edge_logits_to_logprobs(logits)


def chain_tree(candidate_ids, edge_logprobs, num_nodes=16) -> DraftTree:
    """Chain baseline: follow the top-1 candidate at every position."""
    steps = candidate_ids.shape[0]
    n = min(num_nodes, steps + 1)
    token_ids, parents, depths, cand, lp = [-1], [-1], [0], [-1], [0.0]
    pred = 0
    for s in range(n - 1):
        j = int(np.argmax(edge_logprobs[s, pred]))
        token_ids.append(int(candidate_ids[s, j]))
        parents.append(s)
        depths.append(s + 1)
        cand.append(j)
        lp.append(lp[-1] + float(edge_logprobs[s, pred, j]))
        pred = j
    return DraftTree(
        np.asarray(token_ids, dtype=np.int64),
        np.asarray(parents, dtype=np.int64),
        np.asarray(depths, dtype=np.int64),
        np.asarray(cand, dtype=np.int64),
        np.asarray(lp, dtype=np.float64),
    )


def brute_force_paths(logp, num_nodes):
    """Independent reference: enumerate every path, keep the best num_nodes-1.

    Log-probs are <= 0, so path scores never increase with depth and the top
    paths by score are ancestor-closed without extra bookkeeping.
    """
    steps, top_k, _ = logp.shape
    scored = []
    for depth in range(1, steps + 1):
        for cands in itertools.product(range(top_k), repeat=depth):
            score, pred = 0.0, 0
            for s, j in enumerate(cands):
                score += logp[s, pred, j]
                pred = j
            scored.append((score, cands))
    scored.sort(key=lambda x: -x[0])
    return {c for _, c in scored[: num_nodes - 1]}


def tree_paths(tree):
    paths = set()
    for row in range(1, len(tree)):
        chain, r = [], row
        while r != 0:
            chain.append(int(tree.cand_index[r]))
            r = int(tree.parents[r])
        paths.add(tuple(reversed(chain)))
    return paths


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("num_nodes", [4, 16])
def test_matches_brute_force(seed, num_nodes):
    rng = np.random.default_rng(seed)
    ids, logp = random_lattice(rng, steps=5, top_k=3)
    tree = build_tree(ids, logp, num_nodes=num_nodes)
    assert len(tree) == num_nodes
    assert tree_paths(tree) == brute_force_paths(logp, num_nodes)


@pytest.mark.parametrize("seed", range(20))
def test_row_convention(seed):
    rng = np.random.default_rng(100 + seed)
    ids, logp = random_lattice(rng, steps=15, top_k=4)
    tree = build_tree(ids, logp, num_nodes=16, anchor_token_id=7)
    assert len(tree) == 16
    assert tree.parents[0] == -1 and tree.depths[0] == 0
    assert tree.token_ids[0] == 7
    for row in range(1, len(tree)):
        p = tree.parents[row]
        assert 0 <= p < row  # topological and ancestor-closed
        assert tree.depths[row] == tree.depths[p] + 1
        assert tree.token_ids[row] == ids[tree.depths[row] - 1, tree.cand_index[row]]
        assert tree.path_logprob[p] >= tree.path_logprob[row]


def test_deterministic_with_ties():
    ids = np.arange(12).reshape(4, 3)
    logp = np.full((4, 3, 3), np.log(1 / 3))
    a = build_tree(ids, logp, num_nodes=10)
    b = build_tree(ids, logp, num_nodes=10)
    assert np.array_equal(a.parents, b.parents)
    assert np.array_equal(a.token_ids, b.token_ids)
    # ties prefer shallower nodes: all three depth-1 candidates come first
    assert list(a.depths[1:4]) == [1, 1, 1]


def test_exact_tie_contract_depth_slot_parent():
    # Two uniform two-candidate steps, five rows including the anchor.
    # Exact ties break on ascending (depth, child_slot, parent_row), so the
    # last selected path is (1, 0).
    ids = np.arange(4).reshape(2, 2)
    tree = build_tree_from_logits(ids, np.zeros((2, 2, 2)), num_nodes=5)
    assert len(tree) == 5
    assert list(tree.depths) == [0, 1, 1, 2, 2]
    assert tree.cand_index[3] == 0 and tree.cand_index[tree.parents[3]] == 0
    assert tree.cand_index[4] == 0 and tree.cand_index[tree.parents[4]] == 1


def test_top1_equals_chain():
    rng = np.random.default_rng(0)
    ids, logp = random_lattice(rng, steps=15, top_k=1)
    tree = build_tree(ids, logp, num_nodes=16)
    chain = chain_tree(ids, logp, num_nodes=16)
    assert np.array_equal(tree.token_ids[1:], chain.token_ids[1:])
    assert np.array_equal(tree.parents, chain.parents)


def test_peaked_scores_reduce_to_chain():
    rng = np.random.default_rng(1)
    steps, top_k = 15, 4
    ids = rng.integers(0, 1000, size=(steps, top_k))
    logp = np.full((steps, top_k, top_k), np.log(1e-6))
    logp[..., 0] = np.log(1 - 3e-6)
    tree = build_tree(ids, logp, num_nodes=16)
    chain = chain_tree(ids, logp, num_nodes=16)
    assert list(tree.depths[1:]) == list(range(1, 16))
    assert np.array_equal(tree.token_ids[1:], chain.token_ids[1:])


def test_tree_contains_second_choice_when_chain_misses():
    # Position 1 is a near-tie between candidates 0 and 1; a chain keeps one.
    ids = np.array([[10, 11], [20, 21], [30, 31]])
    logp = np.full((3, 2, 2), np.log(0.5))
    logp[0, 0] = np.log([0.55, 0.45])
    tree = build_tree(ids, logp, num_nodes=6)
    depth1 = {
        int(t) for t, d in zip(tree.token_ids, tree.depths, strict=True) if d == 1
    }
    assert depth1 == {10, 11}


def test_fewer_rows_when_lattice_is_small():
    ids = np.arange(4).reshape(2, 2)
    logp = np.full((2, 2, 2), np.log(0.5))
    tree = build_tree(ids, logp, num_nodes=16)
    assert len(tree) == 1 + 2 + 4  # no padding rows are emitted


def test_anchor_only():
    ids = np.zeros((3, 2), dtype=int)
    logp = np.full((3, 2, 2), np.log(0.5))
    tree = build_tree(ids, logp, num_nodes=1)
    assert len(tree) == 1 and tree.parents[0] == -1


def test_bad_shape_rejected():
    with pytest.raises(ValueError):
        build_tree(np.zeros((3, 2)), np.zeros((3, 3, 2)))


def test_logits_to_logprobs_normalizes_each_predecessor_row():
    rng = np.random.default_rng(5)
    lp = edge_logits_to_logprobs(rng.normal(size=(15, 16, 16)) * 3)
    np.testing.assert_allclose(np.exp(lp).sum(-1), 1.0, atol=1e-12)


def test_logits_shift_invariance_per_predecessor_row():
    rng = np.random.default_rng(6)
    ids = rng.integers(0, 50_000, size=(15, 16))
    logits = rng.normal(size=(15, 16, 16)) * 2
    shifted = logits + rng.normal(size=(15, 16, 1)) * 5
    a = build_tree_from_logits(ids, logits, num_nodes=16)
    b = build_tree_from_logits(ids, shifted, num_nodes=16)
    assert np.array_equal(a.parents, b.parents)
    assert np.array_equal(a.token_ids, b.token_ids)


def test_real_selector_shape_gives_16_rows():
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 50_000, size=(15, 16))
    tree = build_tree_from_logits(ids, rng.normal(size=(15, 16, 16)), 16)
    assert len(tree) == 16 and tree.depths.max() <= 15
