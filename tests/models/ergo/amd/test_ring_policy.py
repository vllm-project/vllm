# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ring placement's policy (`vllm/models/ergo/amd/ring_policy.py`): the
per-step min-max plan against a brute-force search, the holders it gives, and
the hot-set re-plans."""

import itertools

import numpy as np
import pytest

from vllm.models.ergo.amd import ring_policy as RP

BLOCKS = 8  # Ergo at TP8
BLOCK = RP.EXPERTS // BLOCKS
HOTS = (1, 4, 8, BLOCK)


def _brute(loads, copied):
    """The smallest busiest count over every choice of how many of each
    block's copied picks run on the next rank."""
    best = max(loads)
    for moved in itertools.product(*(range(c + 1) for c in copied)):
        best = min(best, max(
            loads[r] - moved[r] + moved[r - 1] for r in range(len(loads))
        ))  # fmt: skip
    return best


def _routing(rng, rows, skew):
    """Top-8 of 256 experts for `rows` tokens, from block weights of the given
    skew (0: uniform)."""
    w = np.repeat(rng.dirichlet(np.full(BLOCKS, 1.0 / max(skew, 1e-3))), BLOCK)
    w = (w + 1e-9) / (w + 1e-9).sum()
    picked = np.zeros(BLOCKS * BLOCK, bool)
    for _ in range(rows):
        picked[rng.choice(BLOCKS * BLOCK, 8, replace=False, p=w)] = True
    return picked


@pytest.mark.parametrize("hot", HOTS)
@pytest.mark.parametrize("rows", (7, 14))
def test_plan_reaches_the_brute_force_min_max(hot, rows):
    rng = np.random.default_rng(hot * 100 + rows)
    copies = np.arange(BLOCKS * BLOCK) % BLOCK < hot
    for trial in range(60):
        picked = _routing(rng, rows, skew=trial % 4)
        loads = picked.reshape(BLOCKS, BLOCK).sum(1).tolist()
        copied = (picked & copies).reshape(BLOCKS, BLOCK).sum(1)
        # the search space grows as prod(copied + 1); keep it small
        copied = np.minimum(copied, 4).tolist()
        busiest, moved = RP.plan(loads, copied)
        best = _brute(loads, copied)
        if busiest != best:
            # the plan searches 8 counts from the uncapped bound; past them,
            # nothing moves
            assert busiest == max(loads) and not any(moved)
            assert best > RP.plan(loads, loads)[0] + 7
        assert all(0 <= m <= c for m, c in zip(moved, copied))
        assert max(loads[r] - moved[r] + moved[r - 1] for r in range(BLOCKS)) <= busiest


@pytest.mark.parametrize("hot", HOTS)
def test_every_pick_has_one_holder_within_the_busiest_count(hot):
    rng = np.random.default_rng(hot)
    copies = np.arange(BLOCKS * BLOCK) % BLOCK < hot
    for trial in range(200):
        picked = _routing(rng, 7 * (1 + trial % 2), skew=trial % 4)
        holder = RP.owners(picked, copies, BLOCK)
        idx = np.flatnonzero(picked)
        own = idx // BLOCK
        # an expert runs on its own rank, or on the next one if it has a copy
        assert np.all((holder[idx] == own) | ((holder[idx] == (own + 1) % BLOCKS)
                                              & copies[idx]))  # fmt: skip
        assert np.all(holder[~picked] == -1)
        loads = picked.reshape(BLOCKS, BLOCK).sum(1).tolist()
        copied = (picked & copies).reshape(BLOCKS, BLOCK).sum(1).tolist()
        assert (
            np.bincount(holder[idx], minlength=BLOCKS).max()
            == RP.plan(loads, copied)[0]
        )


@pytest.mark.parametrize("hot", HOTS)
def test_replans_keep_the_set_in_force_and_move_at_most_the_spare(hot):
    sched = RP.RingSchedule(range(2), BLOCKS, BLOCK, hot)
    sched.commit(sched.first())
    rng = np.random.default_rng(hot)
    cumulative = {i: np.zeros(BLOCKS * BLOCK, np.int64) for i in range(2)}
    for k in range(6):
        for c in cumulative.values():
            c += rng.poisson(rng.gamma(0.3, 20.0, BLOCKS * BLOCK))
        before = {i: [dict(s) for s in sched.slots[i]] for i in range(2)}
        plan = sched.replan(cumulative, (k + 1) * RP.EVERY, RP.WINDOW)
        for i in range(2):
            for b, (slots, copies) in enumerate(plan[i]):
                assert len(slots) == min(hot, BLOCK)
                assert len(set(slots.values())) == len(slots)
                kept = {e: s for e, s in before[i][b].items() if e in slots}
                # a copy in force keeps its slot; new ones go to free slots
                assert all(slots[e] == s for e, s in kept.items())
                new_slots = {s for e, s in slots.items() if e not in kept}
                assert not new_slots & set(before[i][b].values())
                assert len(copies) <= sched.pool - len(before[i][b])
            # a fused-EP launch over the ring's rows finds block b's copies on
            # rank b + 1, each at its slot past the rank's own experts
            rows = BLOCK + sched.pool
            ids = RP.copy_ids([slots for slots, _ in plan[i]], BLOCK, rows)
            for b, (slots, _) in enumerate(plan[i]):
                want = np.full(BLOCK, -1)
                want[list(slots)] = (
                    (b + 1) % BLOCKS * rows
                    + BLOCK
                    + np.array(list(slots.values()), int)
                )
                assert (ids[b * BLOCK : (b + 1) * BLOCK] == want).all()
        sched.commit(plan)


@pytest.mark.parametrize("hot", range(BLOCK - RP.SPARE, BLOCK + 1))
def test_a_pool_of_the_whole_block_holds_every_expert_at_its_index(hot):
    # the launch's full-ring path reads no tables: copy slot = expert index
    sched = RP.RingSchedule([0], BLOCKS, BLOCK, hot)
    assert sched.pool == BLOCK and sched.full
    for slots, _ in sched.first()[0]:
        assert slots == {e: e for e in range(BLOCK)}
