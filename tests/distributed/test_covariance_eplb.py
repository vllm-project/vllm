# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.distributed.eplb.eplb_state import _window_metadata
from vllm.distributed.eplb.policy.abstract import WindowContext
from vllm.distributed.eplb.policy.covariance import (
    CovarianceEplbPolicy,
    _load_gram,
    _solve_layer,
)
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    DeepGemmMegaMoEExperts,
)
from vllm.model_executor.layers.fused_moe.experts import (
    deep_gemm_moe as dg_moe,
)
from vllm.model_executor.layers.fused_moe.experts import (
    triton_deep_gemm_moe as tdg_moe,
)
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory


def _placement_variance(gram: np.ndarray, rank: np.ndarray, num_ranks: int) -> float:
    same_rank = rank[:, None] == rank[None, :]
    total_sq = float(gram[same_rank].sum())
    mean_sq = float(gram.sum()) / (num_ranks * num_ranks)
    return max(total_sq / num_ranks - mean_sq, 0.0)


def test_gram_matches_exact_step_variance():
    win = torch.randint(0, 25, (48, 3, 16), generator=torch.Generator().manual_seed(0))
    win[0] = 0
    gram, thresholds = _load_gram(win, 4, 8, 3, slice(None))
    assert thresholds.tolist() == [-4 / (16 * math.sqrt(47))] * 3

    cost = torch.where(win > 0, 1 + (win + 7) // 8, 0).float()
    rank_cost = cost.unflatten(-1, (4, 4)).sum(-1)
    total = rank_cost.sum(-1)
    relative = 4 * rank_cost / total.clamp_min(1).unsqueeze(-1)
    variance = (relative - 1).square().mean(-1)
    expected = (variance * total).sum(0) / total.sum(0)
    for matrix, value in zip(gram.numpy(), expected):
        assert _placement_variance(matrix, np.arange(16) // 4, 4) == pytest.approx(
            value.item(), abs=1e-5
        )


def test_dispatch_deduplicates_only_replicated_tp_before_rounding(default_vllm_config):
    default_vllm_config.parallel_config.enable_expert_parallel = True
    with override_parallel_groups(SingleRankGroup()), torch.device("cpu"):
        layers = [
            FusedMoEFactory(
                4,
                1,
                128,
                128,
                params_dtype=torch.bfloat16,
                tp_size=2,
                enable_eplb=True,
                is_sequence_parallel=sp,
                prefix=f"layers.{int(sp)}.experts",
            )
            for sp in (False, True)
        ]
    # MegaMoE exposes its dispatch metadata without allocating a device buffer.
    tile, copies = _window_metadata([DeepGemmMegaMoEExperts, *layers], tp_size=2)
    assert tile == 16
    assert copies == (1, 2, 1)
    counts = torch.tensor([32, 2]).repeat(1, 3, 1)
    gram, _ = _load_gram(counts, 2, tile, 3, slice(None), copies)
    assert torch.equal(gram[0], gram[2])
    assert gram[0, 0, 0] > gram[0, 1, 1]
    assert gram[1, 0, 0] == gram[1, 1, 1]


@pytest.fixture
def hybrid_fp8(monkeypatch):
    monkeypatch.setattr(
        dg_moe, "get_mk_alignment_for_contiguous_layout", lambda: [128, 128]
    )
    monkeypatch.setattr(tdg_moe, "has_deep_gemm", lambda: True)
    return fp8_w8a8_moe_quant_config(
        w1_scale=torch.ones(1), w2_scale=torch.ones(1), block_shape=[128, 128]
    )


def test_window_metadata_reads_wrapped_moe_runner_first_layer(
    default_vllm_config, monkeypatch, hybrid_fp8
):
    default_vllm_config.parallel_config.enable_expert_parallel = True
    with override_parallel_groups(SingleRankGroup()), torch.device("cpu"):
        small, large = [
            FusedMoEFactory(
                4,
                1,
                2048,
                inter,
                params_dtype=torch.bfloat16,
                tp_size=2,
                enable_eplb=True,
                is_sequence_parallel=sp,
                prefix=f"layers.{idx}.experts",
            )
            for idx, (inter, sp) in enumerate(((384, False), (1024, True)))
        ]
    assert _window_metadata([small], tp_size=2) == (None, (2,))

    for layer in (small, large):
        wrapper = tdg_moe.TritonOrDeepGemmExperts(layer.moe_config, hybrid_fp8)
        layer.routed_experts.quant_method.moe_kernel = SimpleNamespace(
            fused_experts=wrapper
        )

    monkeypatch.setattr(tdg_moe, "is_deep_gemm_e8m0_used", lambda: True)
    assert _window_metadata([small, large], tp_size=2) == (128, (2, 1))

    monkeypatch.setattr(tdg_moe, "is_deep_gemm_e8m0_used", lambda: False)
    assert _window_metadata([small, large], tp_size=2)[0] is None
    assert _window_metadata([large, small], tp_size=2)[0] == 128
    for changes in (
        {"intermediate_size": 512},
        {"intermediate_size": 1000},
        {"hidden_dim": 2000},
    ):
        cfg = replace(large.moe_config, **changes)
        assert tdg_moe.TritonOrDeepGemmExperts(cfg, hybrid_fp8).eplb_tile_m_hint is None

    def _fail_align():
        raise AssertionError("alignment getter should not run without DeepGEMM")

    monkeypatch.setattr(dg_moe, "get_mk_alignment_for_contiguous_layout", _fail_align)
    monkeypatch.setattr(tdg_moe, "has_deep_gemm", lambda: False)
    assert _window_metadata([large], tp_size=2)[0] is None


def test_hybrid_tile_hint_respects_local_token_limit(
    default_vllm_config, monkeypatch, hybrid_fp8
):
    default_vllm_config.parallel_config.enable_expert_parallel = True
    default_vllm_config.scheduler_config.max_num_batched_tokens = 96
    with override_parallel_groups(SingleRankGroup()), torch.device("cpu"):
        cfg = FusedMoEFactory(
            4, 1, 2048, 1024, tp_size=2, enable_eplb=True, prefix="layers.0.experts"
        ).moe_config
    monkeypatch.setattr(tdg_moe, "is_deep_gemm_e8m0_used", lambda: False)

    def hint(**changes):
        return tdg_moe.TritonOrDeepGemmExperts(
            replace(cfg, **changes), hybrid_fp8
        ).eplb_tile_m_hint

    assert hint() is None
    assert hint(max_num_tokens=128) == 128
    assert hint(elastic_ep_max_dp_size=2) == 128
    for changes in (
        dict(dp_size=2, all2all_backend="allgather_reducescatter"),
        dict(pcp_size=2),
        dict(sp_size=2, all2all_backend="deepep_v2"),
    ):
        parallel = replace(cfg.moe_parallel_config, **changes)
        assert hint(moe_parallel_config=parallel) == 128
    monkeypatch.setattr(tdg_moe, "is_deep_gemm_e8m0_used", lambda: True)
    assert hint() == 128


def test_covariance_swaps_match_exhaustive_search_with_ties():
    """Cached rank pairs must preserve row-major tie breaking and unmoved slots."""
    ranks, experts = 6, 24
    rng = np.random.default_rng(17)
    features = rng.integers(0, 3, (experts, 6))
    gram = features @ features.T
    old = rng.permutation(experts)
    expected = old.argsort() // (experts // ranks)
    steps = 64
    min_gain = max(2.0 / (experts * math.sqrt(steps)), 2e-7 / ranks)
    for _ in range(experts // 2):
        best = _placement_variance(gram, expected, ranks) - min_gain
        pair = None
        for i, j in combinations(range(experts), 2):
            candidate = expected.copy()
            candidate[i], candidate[j] = candidate[j], candidate[i]
            value = _placement_variance(gram, candidate, ranks)
            if value < best:
                best, pair = value, (i, j)
        if pair is None:
            break
        i, j = pair
        expected[i], expected[j] = expected[j], expected[i]
    slots = DefaultEplbPolicy.preserve_intragpu_slots(
        np.argsort(expected, kind="stable")[None], ranks, old[None]
    )
    new = _solve_layer(gram, old, ranks, -0.5 * ranks * min_gain)
    np.testing.assert_array_equal(new, slots[0])

    # Exact sampling-threshold boundary: delta_v == 0.25 holds at N=4 and swaps at N=9.
    vec = np.array([0.75, 0.75, 0.25, 0.25], dtype=np.float32)
    for n, slots in [(4, [0, 1, 2, 3]), (9, [2, 1, 0, 3])]:
        _, cutoff = _load_gram(torch.ones(n, 1, 4), 2, 1, 1, slice(None))
        new = _solve_layer(np.outer(vec, vec), np.arange(4), 2, cutoff.item())
        np.testing.assert_array_equal(new, slots)


_CTX = WindowContext(
    num_replicas=8,
    num_groups=1,
    num_nodes=2,
    num_gpus=2,
    num_logical=8,
    tile_m=1,
    single_nvlink_domain=True,
    is_async=True,
    fault_tolerant=False,
    elastic=False,
    policy_type=CovarianceEplbPolicy,
)


@pytest.mark.parametrize("single_domain", [False, True])
def test_covariance_preserves_hierarchical_group_packing(single_domain):
    supports = CovarianceEplbPolicy.window_planner.supports
    ctx = replace(_CTX, single_nvlink_domain=single_domain, num_groups=4)
    assert not supports(ctx)
    assert supports(replace(ctx, num_nodes=1))
    assert supports(replace(ctx, num_groups=1))
    assert supports(replace(ctx, num_nodes=4, num_gpus=4, num_groups=2))
    assert supports(replace(ctx, num_nodes=4))


def _check_layer_shards(rank: int, init_method: str) -> None:
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        policy = CovarianceEplbPolicy()
        group = dist.group.WORLD
        assert group is not None
        old = torch.tensor([[4, 2, 7, 0, 1, 6, 5, 3]]).repeat(3, 1)
        win = torch.eye(2, dtype=torch.int32).repeat_interleave(4, dim=1)
        win = win[:, None].repeat(16, 3, 1)
        win[:, ::2] *= 1000
        win[:, 0, 1] *= 2
        local = win * (rank + 1)

        def plan(ctx=_CTX, layers=3, solve=policy.rebalance_experts):
            return policy.window_planner.plan(
                local[:, :layers], old[:layers], ctx=ctx, group=group, solve=solve
            )

        full = plan(replace(_CTX, is_async=False))
        shard = plan()
        assert full is not None and shard is not None
        assert torch.equal(shard.new_map, full.new_map)

        def replicated_solve(stats, previous):
            assert len(previous) == len(old)
            return policy.rebalance_experts(stats, previous)

        replicated = plan(
            replace(_CTX, single_nvlink_domain=False), solve=replicated_solve
        )
        assert replicated is not None
        assert torch.equal(replicated.new_map, full.new_map)
        assert torch.equal(replicated.logical_load, full.logical_load)
        expected = (3 * win.sum(0)).gather(1, old.argsort(1))
        torch.testing.assert_close(shard.logical_load, expected)
        torch.testing.assert_close(full.logical_load, expected)

        moved = old[1].argsort()[shard.new_map[1]].view(2, 4)
        assert (moved < 4).sum(1).tolist() == [2, 2]

        # With one layer the empty owner still contributes its local counts.
        one = plan(layers=1)
        assert one is not None
        torch.testing.assert_close(one.logical_load, expected[:1])
        assert torch.equal(one.new_map, full.new_map[:1])

        def stopped(stats, previous):
            raise EplbPolicyProcessError("child stopped")

        if rank == 0:
            with pytest.raises(EplbPolicyProcessError, match="child stopped"):
                plan(layers=1, solve=stopped)
        else:
            cancelled = plan(layers=1, solve=stopped)
            assert cancelled is None

        # Identical TP observations and disjoint shards have the same raw totals.
        old = torch.arange(4).repeat(2, 1)
        local = torch.tensor([32, 32, 1, 1], dtype=torch.int32).repeat(256, 2, 1)
        ctx = replace(
            _CTX, num_replicas=4, num_logical=4, tile_m=32, route_copies=(2, 1)
        )
        for result in (plan(replace(ctx, is_async=False)), plan(ctx)):
            assert result is not None
            assert result.new_map.tolist() == [[0, 1, 2, 3], [2, 1, 0, 3]]
            torch.testing.assert_close(result.logical_load, 2 * local.sum(0))
    finally:
        dist.destroy_process_group()


def test_sharded_planning_empty_owner_and_peer_shutdown(tmp_path):
    mp.spawn(_check_layer_shards, args=(f"file://{tmp_path / 'gloo'}",), nprocs=2)


def test_covariance_plans_from_the_full_window():
    group = dist.ProcessGroupGloo(dist.HashStore(), 0, 1)
    policy = CovarianceEplbPolicy()
    ring = torch.tensor([3, 9, 9, 5])[:, None, None] * torch.tensor([1] * 4 + [0] * 4)
    old = torch.arange(8)[None]
    plan = policy.window_planner.plan(
        ring, old, ctx=_CTX, group=group, solve=policy.rebalance_experts
    )
    assert plan is not None
    assert plan.logical_load.tolist() == [[26] * 4 + [0] * 4]
    assert (plan.new_map.view(2, 4) < 4).sum(1).tolist() == [2, 2]
