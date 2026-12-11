# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Functional tests for covariance-aware EPLB."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm.distributed.eplb.policy import (
    EPLB_POLICIES,
    CovarianceEplbPolicy,
    CovarianceEplbStats,
    DefaultEplbPolicy,
)
from vllm.distributed.eplb.policy.covariance import (
    _placement_variance,
    compute_load_gram_from_window,
    compute_load_gram_from_window_cpu,
    infer_moe_tile_m,
)


def test_gram_matches_exact_step_variance_and_cpu_parity():
    torch.manual_seed(0)
    W, L, E, R, tile_m = 48, 3, 16, 4, 8
    win = torch.randint(0, 25, (W, L, E), dtype=torch.int64)
    win[0] = 0
    win[5] *= 12  # spike step exercising 2x median cap
    p2l = torch.stack([torch.randperm(E, dtype=torch.int64) for _ in range(L)])

    s_gpu, g_gpu, n_gpu = compute_load_gram_from_window(
        win, p2l, E, R, lambda xs: xs, chunk_size=W, tile_m=tile_m
    )
    s_cpu, g_cpu, n_cpu = compute_load_gram_from_window_cpu(
        win, p2l, E, R, cpu_group=None, tile_m=tile_m
    )

    assert torch.equal(s_gpu, s_cpu)
    assert torch.equal(n_gpu, n_cpu)
    assert torch.allclose(g_gpu, g_cpu, atol=1e-5)

    # Verify _placement_variance equals exact cap-2 weighted per-step rank variance.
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
        actual = _placement_variance(g_cpu[l_idx].numpy(), rank_of, R)
        assert actual == pytest.approx(expected, abs=1e-4)


def test_cpu_gram_parity_with_redundant_replicas():
    torch.manual_seed(1)
    W, L, E, P, R = 32, 2, 12, 16, 4
    win = torch.randint(0, 30, (W, L, P), dtype=torch.int64)
    p2l = torch.cat(
        [
            torch.arange(E, dtype=torch.int64).unsqueeze(0).expand(L, -1),
            torch.randint(0, E, (L, P - E), dtype=torch.int64),
        ],
        dim=1,
    )
    s1, g1, n1 = compute_load_gram_from_window(
        win, p2l, E, R, lambda xs: xs, chunk_size=W, tile_m=16
    )
    s2, g2, n2 = compute_load_gram_from_window_cpu(
        win, p2l, E, R, cpu_group=None, tile_m=16
    )
    assert torch.equal(s1, s2)
    assert torch.equal(n1, n2)
    assert torch.allclose(g1, g2, atol=1e-5)


def test_covariance_policy_disperses_coactivated_experts_and_gates_churn():
    assert EPLB_POLICIES["covariance"] is CovarianceEplbPolicy
    W, L, E, R = 128, 2, 16, 4
    # Uniform 1st-order means, strong 2nd-order co-activation inside each rank block.
    win = torch.zeros((W, L, E), dtype=torch.int64)
    for t in range(W):
        block = t % R
        win[t, :, block * (E // R) : (block + 1) * (E // R)] = 16
    old_p2l = torch.arange(E, dtype=torch.int64).unsqueeze(0).expand(L, -1).clone()

    load_sum, load_gram, act_steps = compute_load_gram_from_window_cpu(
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
        v_old = _placement_variance(load_gram[l_idx].numpy(), rank_init, R)
        v_new = _placement_variance(load_gram[l_idx].numpy(), rank_new, R)
        assert v_old > 2.0
        assert v_new < 1e-4

    # Re-running on the already-dispersed layout produces zero churn.
    recheck = policy.rebalance_experts(stats, new_p2l)
    assert torch.equal(recheck, new_p2l)

    # Non-Covariance stats fall back cleanly to DefaultEplbPolicy.
    fallback = policy.rebalance_experts(
        CovarianceEplbStats.__bases__[0](
            global_expert_load_window=load_sum,
            num_replicas=E,
            num_groups=1,
            num_nodes=1,
            num_gpus=R,
        ),
        old_p2l,
    )
    assert torch.equal(
        fallback,
        DefaultEplbPolicy().rebalance_experts(
            CovarianceEplbStats.__bases__[0](
                global_expert_load_window=load_sum,
                num_replicas=E,
                num_groups=1,
                num_nodes=1,
                num_gpus=R,
            ),
            old_p2l,
        ),
    )


def test_covariance_policy_hierarchical_and_redundant_replicas():
    torch.manual_seed(2)
    W, L, E, P, R, G, N = 64, 2, 16, 20, 4, 4, 2
    win = torch.randint(0, 20, (W, L, E), dtype=torch.int64)
    p2l_k0 = torch.arange(E, dtype=torch.int64).unsqueeze(0).expand(L, -1)
    load_sum, load_gram, act_steps = compute_load_gram_from_window_cpu(
        win, p2l_k0, E, R, cpu_group=None, tile_m=16
    )
    stats = CovarianceEplbStats(
        global_expert_load_window=load_sum,
        expert_load_gram=load_gram,
        active_steps=act_steps,
        num_replicas=P,
        num_groups=G,
        num_nodes=N,
        num_gpus=R,
    )
    out = CovarianceEplbPolicy().rebalance_experts(stats)
    assert out.shape == (L, P)
    for l_idx in range(L):
        # Every logical expert must have at least one physical replica.
        assert set(out[l_idx].tolist()) == set(range(E))


def test_infer_moe_tile_m():
    class _BlockM:
        def get_block_m(self, num_tokens: int) -> int:
            return 16

    class _Quant:
        weight_block_size = [128, 128]

    class _LayerBlock:
        routed_experts = _BlockM()

    class _LayerQuant:
        quant_method = _Quant()

    class _Model:
        def __init__(self, layers):
            self.moe_layers = layers

    assert infer_moe_tile_m(_Model([_LayerBlock()])) == 16
    assert infer_moe_tile_m(_Model([_LayerQuant()])) == 128
    assert infer_moe_tile_m(_Model([])) == 32
