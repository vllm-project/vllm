# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm.distributed.eplb.policy import (
    EPLB_POLICIES,
    CovarianceEplbPolicy,
    CovarianceEplbStats,
)
from vllm.distributed.eplb.policy.covariance import (
    _placement_variance,
    compute_load_gram_from_window,
)


def test_gram_matches_exact_step_variance():
    torch.manual_seed(0)
    W, L, E, R, tile_m = 48, 3, 16, 4, 8
    win = torch.randint(0, 25, (W, L, E), dtype=torch.int64)
    win[0] = 0
    win[5] *= 12  # spike step exercising 2x median cap
    p2l = torch.stack([torch.randperm(E, dtype=torch.int64) for _ in range(L)])

    _, load_gram, act_steps = compute_load_gram_from_window(
        win, p2l, E, R, cpu_group=None, tile_m=tile_m
    )
    assert torch.equal(act_steps, torch.full((L,), float(W - 1)))

    inv = torch.argsort(p2l, dim=1)
    win_log = torch.gather(win, 2, inv.unsqueeze(0).expand_as(win))
    cost = torch.where(
        win_log > 0, 1 + (win_log + tile_m - 1) // tile_m, torch.zeros_like(win_log)
    ).float()
    rank_of = np.repeat(np.arange(R, dtype=np.int64), E // R)
    for l_idx in range(L):
        st = cost[:, l_idx].sum(dim=-1)
        act = st > 0
        med = st[act].median()
        wt = torch.where(act, st.clamp_max(2.0 * med.clamp_min(1.0)), 0.0)
        rel = torch.where(
            act.unsqueeze(-1), cost[:, l_idx] / st.clamp_min(1.0).unsqueeze(-1), 0.0
        )
        rank_load = (rel.reshape(W, R, E // R).sum(dim=-1) * R).numpy()
        step_var = ((rank_load - 1.0) ** 2).mean(axis=-1)
        expected = float((wt.numpy() * step_var).sum() / wt.sum().item())
        assert _placement_variance(
            load_gram[l_idx].numpy(), rank_of, R
        ) == pytest.approx(expected, abs=1e-4)


def test_covariance_policy_disperses_coactivated_experts_and_gates_churn():
    assert EPLB_POLICIES["covariance"] is CovarianceEplbPolicy
    W, L, E, R = 128, 2, 16, 4
    win = torch.zeros((W, L, E), dtype=torch.int64)
    for t in range(W):
        block = t % R
        win[t, :, block * (E // R) : (block + 1) * (E // R)] = 16
    old_p2l = torch.arange(E, dtype=torch.int64).unsqueeze(0).expand(L, -1).clone()

    load_sum, load_gram, act_steps = compute_load_gram_from_window(
        win, old_p2l, E, R, cpu_group=None, tile_m=16
    )
    stats = CovarianceEplbStats(
        global_expert_load_window=load_sum,
        expert_load_gram=load_gram,
        active_steps=act_steps,
        num_replicas=E,
        num_groups=1,
        num_nodes=1,
        num_gpus=R,
    )
    policy = CovarianceEplbPolicy()
    new_p2l = policy.rebalance_experts(stats, old_p2l)

    rank_init = np.repeat(np.arange(R, dtype=np.int64), E // R)
    for l_idx in range(L):
        assert sorted(new_p2l[l_idx].tolist()) == list(range(E))
        rank_new = np.empty(E, dtype=np.int64)
        rank_new[new_p2l[l_idx].numpy()] = rank_init
        assert _placement_variance(load_gram[l_idx].numpy(), rank_init, R) > 2.0
        assert _placement_variance(load_gram[l_idx].numpy(), rank_new, R) < 1e-4

    # Re-running on the already-dispersed layout produces zero churn.
    assert torch.equal(policy.rebalance_experts(stats, new_p2l), new_p2l)

    # Redundant-replica (kK > 0) and multi-node configurations fall back cleanly.
    for num_replicas, num_nodes in ((E + R, 1), (E, 2)):
        fb_stats = CovarianceEplbStats(
            global_expert_load_window=load_sum,
            expert_load_gram=load_gram,
            active_steps=act_steps,
            num_replicas=num_replicas,
            num_groups=num_nodes,
            num_nodes=num_nodes,
            num_gpus=R,
        )
        out = policy.rebalance_experts(fb_stats)
        assert out.shape == (L, num_replicas)
        assert all(set(out[l_idx].tolist()) == set(range(E)) for l_idx in range(L))
