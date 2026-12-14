# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm.distributed.eplb.eplb_communicator import EplbCommunicator, ce_copy_d2d
from vllm.distributed.eplb.policy import (
    EPLB_POLICIES,
    CovarianceEplbPolicy,
    CovarianceEplbStats,
)
from vllm.distributed.eplb.policy.covariance import (
    _placement_variance,
    compute_load_gram_from_window,
)
from vllm.distributed.eplb.rebalance_execute import (
    copy_rows,
    plan_packed_layer_batches,
    transfer_packed_layers,
)


def test_gram_matches_exact_step_variance():
    torch.manual_seed(0)
    W, L, E, R, tile_m = 48, 3, 16, 4, 8
    win = torch.randint(0, 25, (W, L, E), dtype=torch.int64)
    win[0] = 0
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
        rel = torch.where(
            act.unsqueeze(-1), cost[:, l_idx] / st.clamp_min(1.0).unsqueeze(-1), 0.0
        )
        rank_load = (rel.reshape(W, R, E // R).sum(dim=-1) * R).numpy()
        step_var = ((rank_load - 1.0) ** 2).mean(axis=-1)
        expected = float((st.numpy() * step_var).sum() / st.sum().item())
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

    # Physical token-payback gate skips low-traffic intervals and admits
    # high-traffic intervals; load_duplication scales expected load by TP size.
    low_stats = CovarianceEplbStats(
        global_expert_load_window=load_sum,
        expert_load_gram=load_gram,
        active_steps=act_steps,
        num_replicas=E,
        num_groups=1,
        num_nodes=1,
        num_gpus=R,
        step_interval=10,
        load_duplication=1,
    )
    assert torch.equal(policy.rebalance_experts(low_stats, old_p2l), old_p2l)

    high_stats = CovarianceEplbStats(
        global_expert_load_window=load_sum,
        expert_load_gram=load_gram,
        active_steps=act_steps,
        num_replicas=E,
        num_groups=1,
        num_nodes=1,
        num_gpus=R,
        step_interval=2000,
        load_duplication=1,
    )
    high_p2l = policy.rebalance_experts(high_stats, old_p2l)
    assert torch.equal(high_p2l, new_p2l)

    dup_stats = CovarianceEplbStats(
        global_expert_load_window=load_sum,
        expert_load_gram=load_gram,
        active_steps=act_steps,
        num_replicas=E,
        num_groups=1,
        num_nodes=1,
        num_gpus=R,
        step_interval=2000,
        load_duplication=8,
    )
    assert torch.equal(policy.rebalance_experts(dup_stats, old_p2l), old_p2l)

    # Stateless A/B/A check: calling on another window leaves no hidden state.
    assert torch.equal(policy.rebalance_experts(high_stats, old_p2l), high_p2l)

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


class _FakeEpGroup:
    def __init__(self, rank: int, size: int) -> None:
        self._rank, self._size = rank, size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _FakeSymmMemCommunicator(EplbCommunicator):
    """In-memory multi-rank push communicator matching SymmMemEplbCommunicator."""

    def __init__(self, rank: int, shared_buffers: list[list[torch.Tensor]]) -> None:
        self._peer_buffers, self._buffer = shared_buffers, shared_buffers[rank]
        self._sends: list[tuple[list[torch.Tensor], int, int]] = []
        self._local_copies: list[tuple[list[torch.Tensor], int]] = []

    @property
    def supports_packed_layers(self) -> bool:
        return True

    def add_send(self, tensors, dst_rank, expert_id):
        raise NotImplementedError

    def add_recv(self, tensors, src_rank, expert_id):
        raise NotImplementedError

    def add_send_to_row(
        self, tensors: list[torch.Tensor], dst_rank: int, dst_row: int
    ) -> None:
        self._sends.append((tensors, dst_rank, dst_row))

    def add_local_copy(self, tensors: list[torch.Tensor], buf_row: int) -> None:
        self._local_copies.append((tensors, buf_row))

    def execute(self) -> None:
        for tensors, buf_row in self._local_copies:
            for src, dst_buf in zip(tensors, self._buffer):
                ce_copy_d2d(dst_buf[buf_row], src)
        for tensors, dst_rank, row in self._sends:
            for src, peer in zip(tensors, self._peer_buffers[dst_rank]):
                ce_copy_d2d(peer[row], src)
        self._sends.clear()
        self._local_copies.clear()


def test_ce_copy_d2d_cpu_fallback():
    src = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    dst = torch.zeros_like(src)
    ce_copy_d2d(dst, src)
    assert torch.equal(dst, src)

    dst_nc = torch.zeros((4, 6), dtype=torch.float32)
    ce_copy_d2d(dst_nc[:, ::2], src[:, ::2])
    assert torch.equal(dst_nc[:, ::2], src[:, ::2])


def test_plan_packed_layer_batches_invariants():
    rng = np.random.default_rng(7)
    num_layers, ep_size, num_local = 20, 8, 8
    num_phys = ep_size * num_local
    old_all = np.tile(np.arange(num_phys, dtype=np.int64), (num_layers, 1))
    new_all = old_all.copy()
    for layer_idx in range(num_layers):
        if layer_idx % 5 == 0:
            continue
        for _ in range(1 + (layer_idx % 4)):
            a, b = rng.choice(num_phys, size=2, replace=False)
            new_all[layer_idx, a], new_all[layer_idx, b] = (
                new_all[layer_idx, b],
                new_all[layer_idx, a],
            )

    batches = plan_packed_layer_batches(
        old_all, new_all, num_local, ep_size, max_layers_per_batch=6
    )
    expected = [i for i in range(num_layers) if i % 5 != 0]
    assert sorted(li for b in batches for li in b) == expected
    assert len(batches) < len(expected)
    assert all(len(b) <= 6 for b in batches)


@pytest.mark.parametrize("redundant", [0, 8])
def test_transfer_packed_layers_8rank_byte_exact(redundant: int):
    rng = np.random.default_rng(123 + redundant)
    ep_size, num_logical, num_layers, feat_dim = 8, 32, 12, 6
    num_phys = num_logical + redundant
    num_local = num_phys // ep_size

    old_all = np.empty((num_layers, num_phys), dtype=np.int64)
    new_all = np.empty((num_layers, num_phys), dtype=np.int64)
    for li in range(num_layers):
        base = np.concatenate(
            [
                np.arange(num_logical, dtype=np.int64),
                rng.integers(0, num_logical, redundant),
            ]
        )
        rng.shuffle(base)
        old_all[li] = base
        if li in (2, 7):
            new_all[li] = base.copy()
        elif li == 5:
            new_all[li] = rng.permutation(base)
        else:
            cand = base.copy()
            for _ in range(3 + (li % 4)):
                a, b = rng.choice(num_phys, size=2, replace=False)
                cand[a], cand[b] = cand[b], cand[a]
            if redundant > 0:
                cand[rng.integers(0, num_phys)] = int(rng.integers(0, num_logical))
                for idx_m, m_exp in enumerate(
                    set(range(num_logical)) - set(cand.tolist())
                ):
                    cand[idx_m] = m_exp
            new_all[li] = cand

    truth_w1 = torch.randn((num_layers, num_logical, feat_dim), dtype=torch.float32)
    truth_w2 = torch.randint(
        0, 1000, (num_layers, num_logical, feat_dim), dtype=torch.int32
    )
    rank_weights = [
        [
            [
                truth_w1[li, old_all[li, r * num_local : (r + 1) * num_local]].clone(),
                truth_w2[li, old_all[li, r * num_local : (r + 1) * num_local]].clone(),
            ]
            for li in range(num_layers)
        ]
        for r in range(ep_size)
    ]
    shared_buffers = [
        [
            torch.full((num_local, feat_dim), -999.0),
            torch.full((num_local, feat_dim), -999, dtype=torch.int32),
        ]
        for _ in range(ep_size)
    ]
    comms = [_FakeSymmMemCommunicator(r, shared_buffers) for r in range(ep_size)]
    old_t, new_t = torch.from_numpy(old_all), torch.from_numpy(new_all)

    for batch in plan_packed_layer_batches(old_all, new_all, num_local, ep_size, 8):
        commits_by_rank = [
            transfer_packed_layers(
                batch,
                old_t,
                new_t,
                rank_weights[r],
                _FakeEpGroup(r, ep_size),
                comms[r],  # type: ignore[arg-type]
            )
            for r in range(ep_size)
        ]
        for r in range(ep_size):
            for item in commits_by_rank[r]:
                if item.dst_rows:
                    copy_rows(
                        rank_weights[r][item.layer_idx],
                        item.dst_rows,
                        shared_buffers[r],
                        item.buf_src_rows,
                    )

    for r in range(ep_size):
        s0, s1 = r * num_local, (r + 1) * num_local
        for li in range(num_layers):
            assert torch.equal(rank_weights[r][li][0], truth_w1[li, new_all[li, s0:s1]])
            assert torch.equal(rank_weights[r][li][1], truth_w2[li, new_all[li, s0:s1]])
