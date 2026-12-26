# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Planner of the DSA indexer row sharing across DP ranks (VLLM_K31_IDX_RS)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.attention.ops import k31_idx_rs as rs

pytestmark = pytest.mark.cpu_test

LONG = (2048, 500_000)
SHORT = (2048, 20_000)


def _descriptors(ranks: list[list[tuple[int, int]]]) -> torch.Tensor:
    """The all-reduced table of ranks holding [(scheduled rows, computed tokens)]
    prefills; an empty rank runs a DP dummy batch."""
    columns = []
    for reqs in ranks:
        state = SimpleNamespace(
            num_scheduled_tokens=np.array([n for n, _ in reqs], dtype=np.int32),
            num_computed_prefill_tokens_np=np.array([c for _, c in reqs], np.int32),
            is_prefilling_np=np.ones(len(reqs), dtype=bool),
        )
        columns.append(rs.descriptor(state, dummy=not reqs))
    return torch.from_numpy(np.stack(columns, axis=1))


def _cost(n: int, c: int) -> float:
    return n * c + n * (n + 1) / 2 + rs.ROW_EQ * n


@pytest.fixture(autouse=True)
def _enable(monkeypatch):
    monkeypatch.setenv("VLLM_K31_IDX_RS", "2")


@pytest.mark.parametrize(
    "ranks",
    [
        [[LONG]] + [[SHORT]] * 7,
        [[LONG]] + [[]] * 7,
        [[LONG], [SHORT], [], [(2048, 300_000), SHORT], [SHORT] * 4, [], [LONG], []],
        [[(8192, 900_000)], [(8, 70_000)], [(512, 0)], []],
    ],
)
def test_plan_covers_donated_rows_and_lowers_the_peak(ranks):
    desc = _descriptors(ranks)
    plans = [rs.make_plan(desc, r) for r in range(len(ranks))]
    donations = plans[0].donations
    assert all(p.donations == donations for p in plans)

    load = np.array([sum(_cost(n, c) for n, c in reqs) for reqs in ranks])
    before = load.max()
    helpers = {h for d in donations for h, _, _ in d.parts}
    assert not helpers & {d.donor for d in donations}
    for d in donations:
        assert (d.n, d.c) == ranks[d.donor][d.batch_idx]
        # Contiguous ranges ending at the request's last row; a head stays.
        end = d.n
        for h, t0, t1 in d.parts:
            assert t1 == end and 0 < t0 < t1
            moved = _cost(t1, d.c) - _cost(t0, d.c)
            load[d.donor] -= moved
            load[h] += moved
            end = t0
    assert load.max() < before - rs.MIN_GAIN / 2


def test_dummy_ranks_help_only_in_mode_2(monkeypatch):
    def helpers() -> set[int]:
        plan = rs.make_plan(_descriptors([[LONG], [SHORT], [], []]), 0)
        return {h for d in plan.donations for h, _, _ in d.parts}

    assert helpers() >= {2, 3}
    monkeypatch.setenv("VLLM_K31_IDX_RS", "1")
    assert helpers() == {1}


@pytest.mark.parametrize(
    "ranks",
    [
        [[SHORT]] * 8,
        [[LONG]] * 8,
        [[]] * 8,
        [[(64, 500_000)]] + [[SHORT]] * 7,
    ],
    ids=["below_min_keys", "balanced", "all_dummy", "too_few_rows"],
)
def test_no_plan(ranks):
    assert rs.make_plan(_descriptors(ranks), 0) is None


def test_every_rank_must_vote():
    desc = _descriptors([[LONG], [SHORT], [], []])
    assert rs.make_plan(desc, 0) is not None
    desc[0, 2] = 0
    assert rs.make_plan(desc, 0) is None
