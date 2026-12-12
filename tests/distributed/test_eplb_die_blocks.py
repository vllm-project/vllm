# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, E741, B017
"""EPLB ``load_metric="blocks"`` (die- and rank-aware online placement for the
Kimi K3.1 MegaMoE decode):

* the policy weight is the per-step ``ceil(c / 128)`` of the EP-SUMMED route count
  (not the sum of per-rank ceils, not routes);
* the placement is a fresh LPT into EP x packs equal die bins (no replicas, every
  bin exactly ``slots / packs`` experts), node / group hierarchy ignored;
* dummy steps keep their window slot (all EP ranks stay slot-aligned);
* the in-server die-pass score matches a numpy reference.

CPU only (gloo, 2 processes for the all-reduce), a few seconds."""

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.eplb import die_blocks
from vllm.distributed.eplb.policy import EplbStats
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy


def _rebalance(weight, replicas, ranks, packs=1, old=None):
    """The default policy as the blocks path calls it: one group, one node."""
    stats = EplbStats(
        global_expert_load_window=weight,
        num_replicas=replicas,
        num_groups=1,
        num_nodes=1,
        num_gpus=ranks,
        packs_per_gpu=packs,
    )
    return DefaultEplbPolicy().rebalance_experts(stats, old)


def _np_score(steps, p2l, ranks, packs, bt):
    w, layers, e = steps.shape
    bins = ranks * packs
    spb = p2l.shape[1] // bins
    die_of = np.empty((layers, e), dtype=np.int64)
    for l in range(layers):
        die_of[l, p2l[l]] = np.arange(p2l.shape[1]) // spb
    dm, rm, mn, n = 0.0, 0.0, 0.0, 0
    for s in range(w):
        for l in range(layers):
            blk = -(-steps[s, l] // bt)
            d = np.bincount(die_of[l], weights=blk, minlength=bins)
            if d.sum() == 0:
                continue
            dm += d.max()
            rm += d.reshape(ranks, packs).sum(1).max()
            mn += d.mean()
            n += 1
    return dm / n, rm / n, mn / n


def _skewed_steps(w=40, layers=3, ranks=4, slots=8, seed=0, tokens=600):
    rng = np.random.default_rng(seed)
    e = ranks * slots
    out = np.zeros((w, layers, e), dtype=np.int32)
    for l in range(layers):
        pop = rng.dirichlet(np.full(e, 0.3))
        for s in range(w):
            out[s, l] = rng.multinomial(tokens, pop)
    return out


def test_window_blocks_is_ceil_per_step():
    steps = torch.tensor([[[0, 1, 128, 129, 300]], [[127, 0, 256, 1, 0]]])
    got = die_blocks.window_blocks(steps, 128)
    assert got.tolist() == [[1, 1, 3, 3, 3]]
    # Not ceil of the window sum (which would be [1, 1, 3, 2, 3]).
    assert got.dtype == torch.int64


@pytest.mark.parametrize("packs", [1, 2])
def test_die_pass_score_matches_numpy(packs):
    ranks, slots = 4, 8
    steps = _skewed_steps(ranks=ranks, slots=slots)
    steps[3] = 0  # an empty step is skipped
    layers, e = steps.shape[1], steps.shape[2]
    rng = np.random.default_rng(1)
    p2l = np.stack([rng.permutation(e) for _ in range(layers)])
    got = die_blocks.die_pass_score(
        torch.from_numpy(steps), torch.from_numpy(p2l), ranks, packs, 128, chunk=7
    )
    dm, rm, mn = _np_score(steps, p2l, ranks, packs, 128)
    assert got["die_max"] == pytest.approx(dm)
    assert got["rank_max"] == pytest.approx(rm)
    assert got["die_mean"] == pytest.approx(mn)


def test_die_pass_score_refuses_replicas():
    p2l = torch.tensor([[0, 1, 1, 2]])
    assert (
        die_blocks.die_pass_score(
            torch.zeros(2, 1, 3, dtype=torch.int32), p2l, 2, 1, 128
        )
        is None
    )


def test_blocks_lpt_fills_die_bins_and_beats_linear():
    ranks, packs, slots = 4, 2, 8
    e = ranks * slots
    steps = _skewed_steps(ranks=ranks, slots=slots, tokens=900)
    blocks = die_blocks.window_blocks(torch.from_numpy(steps), 128)
    lin = torch.arange(e).expand(steps.shape[1], e).contiguous()
    # The blocks path calls the policy with one group, one node, EP x packs bins.
    new = _rebalance(blocks, e, ranks, packs, lin)
    assert new.shape == (steps.shape[1], e)
    for row in new:
        assert sorted(row.tolist()) == list(range(e))  # R0: a permutation
    s_lin = die_blocks.die_pass_score(torch.from_numpy(steps), lin, ranks, packs, 128)
    s_new = die_blocks.die_pass_score(torch.from_numpy(steps), new, ranks, packs, 128)
    assert s_new["die_max"] < s_lin["die_max"]
    assert s_new["die_mean"] == pytest.approx(s_lin["die_mean"])
    # In-sample LPT: every die bin's window passes within one expert of the mean.
    die = die_blocks.bin_of_logical(new, ranks * packs)
    for l in range(steps.shape[1]):
        per = torch.zeros(ranks * packs, dtype=torch.int64).scatter_add_(
            0, die[l], blocks[l]
        )
        assert int(per.max() - per.min()) <= int(blocks[l].max())


def test_blocks_config_fields():
    from vllm.config.parallel import EPLBConfig

    c = EPLBConfig()
    assert (c.load_metric, c.block_tokens, c.load_dump_dir) == ("routes", 128, None)
    c = EPLBConfig(load_metric="blocks", block_tokens=64)
    assert (c.load_metric, c.block_tokens) == ("blocks", 64)
    with pytest.raises(Exception):
        EPLBConfig(load_metric="bytes")
    with pytest.raises(Exception):
        EPLBConfig(block_tokens=0)


def _bare_state(metric, window=4, interval=10**6):
    from vllm.config.parallel import EPLBConfig
    from vllm.distributed.eplb.eplb_state import EplbState

    st = EplbState.__new__(EplbState)
    st.parallel_config = SimpleNamespace(
        eplb_config=EPLBConfig(
            load_metric=metric, window_size=window, step_interval=interval
        )
    )
    st.expert_load_window_step = 0
    st.expert_load_window_size = window
    st.expert_rearrangement_step = interval - window  # inside the record window
    st.expert_rearrangement_step_interval = interval
    st.should_record_tensor = None
    st.is_async = False
    ms = SimpleNamespace(
        expert_load_pass=torch.ones(1, 4, dtype=torch.int32),
        expert_load_window=torch.full((window, 1, 4), 7, dtype=torch.int32),
    )
    st.model_states = {"m": ms}
    return st, ms


@pytest.mark.parametrize("metric,advances", [("routes", False), ("blocks", True)])
def test_dummy_step_keeps_window_slot(monkeypatch, metric, advances):
    from vllm.distributed.eplb import eplb_state

    monkeypatch.setattr(
        eplb_state, "get_ep_group", lambda: SimpleNamespace(device_group=None)
    )
    st, ms = _bare_state(metric)
    st.step(is_dummy=True)
    assert st.expert_load_window_step == (1 if advances else 0)
    if advances:
        assert int(ms.expert_load_window[0].abs().sum()) == 0  # zeros recorded
    st.step(is_dummy=False)
    assert st.expert_load_window_step == (2 if advances else 1)


def _ar_worker(rank, world, init_file, out):
    from vllm.distributed.eplb import eplb_state

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        # all_reduce / _agree_packs_per_gpu see the real gloo world group.
        group = SimpleNamespace(
            cpu_group=dist.group.WORLD, device_group=dist.group.WORLD
        )
        eplb_state.get_ep_group = lambda: group
        st, _ = _bare_state("blocks", window=2)
        # 2 ranks x 2 slots = 4 physical experts, linear map, 1 layer.
        # Step 0: rank 0 routes 100 to expert 0, rank 1 routes 100 to expert 0:
        # EP sum 200 -> 2 blocks (the sum of per-rank ceils would be 2 as well);
        # step 1: 64 + 64 to expert 1 -> 1 block (per-rank ceils: 2).
        win = torch.zeros(2, 1, 4, dtype=torch.int32)
        win[0, 0, 0] = 100
        win[1, 0, 1] = 64
        ms = SimpleNamespace(
            expert_load_window=win,
            physical_to_logical_map=torch.arange(4).view(1, 4),
            model=SimpleNamespace(
                num_logical_experts=4, num_moe_layers=1, eplb_packs_per_rank=2
            ),
            agreed_packs_per_gpu=None,
            blocks_steps=None,
            blocks_scores=None,
            blocks_routes=None,
        )
        blocks = st._blocks_window(ms, is_profile=False)
        out[rank] = (
            blocks.tolist(),
            ms.agreed_packs_per_gpu,
            ms.blocks_scores["lin"]["die_max"],
        )
    finally:
        dist.destroy_process_group()


def test_blocks_window_all_reduces_before_ceil():
    world = 2
    with tempfile.TemporaryDirectory() as d:
        out = mp.Manager().dict()
        mp.spawn(_ar_worker, args=(world, os.path.join(d, "init"), out), nprocs=world)
        for r in range(world):
            blocks, packs, die_max = out[r]
            assert blocks == [[2, 1, 0, 0]]
            assert packs == 2
            # 4 die bins of 1 slot: step 0 max 2, step 1 max 1 -> mean 1.5
            assert die_max == pytest.approx(1.5)


def test_ab_schedule_config():
    from vllm.config.parallel import EPLBConfig

    c = EPLBConfig(ab_schedule="B,B,A", use_async=False)
    assert c.ab_schedule == "B,B,A"
    for bad in (
        dict(ab_schedule="B,C", use_async=False),
        dict(ab_schedule="B", use_async=True),
        dict(ab_schedule="B", use_async=False, num_redundant_experts=32),
    ):
        with pytest.raises(Exception):
            EPLBConfig(**bad)


# --- die_split="rank_then_die" -------------------------------------------------------


def _rank_then_die(routes, blocks, ranks, packs):
    p2l = _rebalance(torch.from_numpy(routes), routes.shape[1], ranks)
    return p2l, die_blocks.split_dies(p2l, torch.from_numpy(blocks), ranks, packs)


@pytest.mark.parametrize("ranks,packs,experts", [(4, 2, 32), (16, 2, 448), (8, 4, 64)])
def test_split_dies_keeps_rank_sets_and_balances_dies(ranks, packs, experts):
    rng = np.random.default_rng(7)
    layers = 3
    routes = rng.zipf(1.6, size=(layers, experts)).astype(np.int64) * 37
    blocks = -(-routes // 128) + rng.integers(0, 3, size=(layers, experts))
    stage1, p2l = _rank_then_die(routes, blocks, ranks, packs)
    spr, per = experts // ranks, experts // ranks // packs
    for l in range(layers):
        # a permutation of the logical experts
        assert sorted(p2l[l].tolist()) == list(range(experts))
        for r in range(ranks):
            a = set(stage1[l, r * spr : (r + 1) * spr].tolist())
            b = set(p2l[l, r * spr : (r + 1) * spr].tolist())
            assert a == b  # rank sets (and so rank balance) unchanged
            # die balance: LPT bound, busiest die <= mean + heaviest item
            d = [
                blocks[l, p2l[l, r * spr + k * per : r * spr + (k + 1) * per]].sum()
                for k in range(packs)
            ]
            heaviest = blocks[l, list(b)].max()
            assert max(d) <= sum(d) / packs + heaviest
            # experts already in their die keep their slot
            for k in range(packs):
                lo, hi = r * spr + k * per, r * spr + (k + 1) * per
                for j in range(lo, hi):
                    if stage1[l, j].item() in set(p2l[l, lo:hi].tolist()):
                        assert p2l[l, j] == stage1[l, j]


def test_split_dies_identity_and_beats_rank_only():
    rng = np.random.default_rng(3)
    routes = rng.zipf(1.5, size=(2, 64)).astype(np.int64) * 50
    blocks = -(-routes // 128)
    stage1, p2l = _rank_then_die(routes, blocks, 8, 2)
    assert torch.equal(
        die_blocks.split_dies(stage1, torch.from_numpy(blocks), 8, 1), stage1
    )

    def die_max(m):
        return max(
            blocks[l, m[l, i * 4 : (i + 1) * 4]].sum()
            for l in range(2)
            for i in range(16)
        )

    assert die_max(p2l) <= die_max(stage1)


def test_die_split_config_rules():
    from vllm.config.parallel import EPLBConfig

    EPLBConfig(load_metric="blocks", die_split="rank_then_die", use_async=False)
    with pytest.raises(ValueError):
        EPLBConfig(load_metric="routes", die_split="rank_then_die")
    with pytest.raises(ValueError):
        EPLBConfig(
            load_metric="blocks",
            die_split="rank_then_die",
            use_async=True,
            communicator="torch_gloo",
        )
