# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import combinations
from threading import local

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.eplb.policy.abstract import WindowContext
from vllm.distributed.eplb.policy.covariance import (
    AdaptivePD,
    CovarianceEplbPolicy,
    _load_gram,
    _solve_layer,
    layer_gram,
    resolve_adaptive_pd,
)
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError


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


def test_resolve_adaptive_pd(monkeypatch):
    from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mega

    class Inkling:
        eplb_compute_m = 128
        eplb_tile_m_hint = 32

    layers = [Inkling, mega.DeepGemmMegaMoEExperts]
    pd = AdaptivePD(True, (128, 16), (64.0, 8.0))
    monkeypatch.delenv("VLLM_EPLB_ADAPTIVE_PD_MODE", raising=False)
    monkeypatch.setenv("VLLM_EPLB_PD_ROLE", "prefill")
    assert resolve_adaptive_pd(layers, 2, 256, 256) == pd
    monkeypatch.setenv("VLLM_EPLB_PD_ROLE", "decode")
    assert resolve_adaptive_pd(layers, 2, 256, 256) == replace(pd, prefill=False)
    monkeypatch.setenv("VLLM_EPLB_ADAPTIVE_PD_MODE", "off")
    assert resolve_adaptive_pd(layers, 2, 256, 256) is None


def test_eight_line_gram_and_placement():
    counts = torch.tensor([[0, 1, 127, 128], [129, 8, 0, 64]])
    for prefill, c0 in [(True, 8), (False, 8), (False, 105.477)]:
        result = layer_gram(counts, 16, prefill, c0, 8)
        assert result is not None
        gram, threshold = result
        if prefill:
            tiles = ((counts + 127) // 128 * 16).float()
            w = tiles / tiles.sum(1, True).sqrt()
            price = w.mean(1).square().sum()
        else:
            w = torch.where(counts > 0, counts / 8 + c0, 0)
            price = w.square().mean(1).sum()
        z = w - w.mean(1, True)
        assert torch.equal(gram, z.T @ z) and threshold == -price.item()

    group = dist.ProcessGroupGloo(dist.HashStore(), 0, 1)
    policy = _CTX.policy_type()
    ring = torch.tensor([3, 9, 9, 5])[:, None, None] * torch.tensor([1] * 4 + [0] * 4)
    old = torch.arange(8)[None]
    for pd, total in [(AdaptivePD(False, (16,), (8.0,)), 8), (None, 26)]:
        ctx = replace(_CTX, adaptive_pd=pd, window_step=1, window_steps=2)
        plan = policy.window_planner.plan(
            ring, old, ctx=ctx, group=group, solve=policy.rebalance_experts
        )
        assert plan.logical_load.tolist() == [[total] * 4 + [0] * 4]
        assert (plan.new_map.view(2, 4) < 4).sum(1).tolist() == [2, 2]


def test_c0_fit_and_megamoe_routing():
    from vllm.distributed.eplb.policy.c0_calib import build_megamoe_routing, fit_c0

    counts = (128, 160, 192, 256, 384, 512)
    # Archived B200 medians in microseconds.
    active = [(4, 45.056), (8, 61.376), (16, 90.048), (32, 147.456), (48, 202.752)]
    large = [235.488, 395.232, 399.392, 454.688, 689.024, 906.080]
    assert fit_c0(active, zip(counts, large), 48)[0] == pytest.approx(105.477)
    active = [(4, 73.6), (8, 106.496), (16, 180.384), (24, 247.648), (32, 326.688)]
    large = [346.112, 456.544, 610.336, 624.704, 810.016, 1048.576]
    assert fit_c0(active, zip(counts, large), 32)[0] == pytest.approx(172.707)

    hits = torch.zeros(8, 384, dtype=torch.long)
    for rank in range(8):
        for i, (ids, _) in enumerate(build_megamoe_routing(rank, "cpu")):
            assert ids.shape == (32 if i < 5 else 48, 6)
            assert ids.sort(1).values.diff(dim=1).gt(0).all()
            hits[i] += torch.bincount(ids.flatten(), minlength=384)
    for h, a in zip(hits, (12, 16, 24, 32, 48)):
        assert h.tolist() == ([192 // a] * a + [0] * (48 - a)) * 8
    assert hits[5].eq(6).all()
    assert hits[6, :48].eq(24).all()
    assert hits[6, 48:].sort().values.tolist() == [3] * 192 + [4] * 144
    assert hits[7].tolist() == [48] * 48 + [0] * 336


def test_grouped_backend_requires_sm100_and_ue8m0(monkeypatch):
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.distributed.eplb.policy import c0_calib
    from vllm.model_executor.layers.fused_moe.experts import deep_gemm_moe as dg

    class GroupedLayer(dg.DeepGemmExperts):
        w13_weight = torch.empty(1, dtype=torch.float8_e4m3fn)

    block = [128, 128]
    monkeypatch.setattr(dg, "get_mk_alignment_for_contiguous_layout", lambda: block)
    quant = dg.FusedMoEQuantConfig.make(torch.float8_e4m3fn, block_shape=block)
    layer = GroupedLayer(make_dummy_moe_config(), quant)
    fmt = dg.DeepGemmQuantScaleFMT
    monkeypatch.setattr(fmt, "from_oracle", lambda: fmt.UE8M0)
    platform = c0_calib.current_platform
    family = 90
    monkeypatch.setattr(platform, "is_device_capability_family", lambda n: n == family)
    assert c0_calib._backend(layer, None) is None
    family = 100
    assert c0_calib._backend(layer, None) == "grouped"
    monkeypatch.setattr(fmt, "from_oracle", lambda: fmt.FLOAT32)
    assert c0_calib._backend(layer, None) is None


def test_decode_c0_calibration_broadcast(monkeypatch):
    from vllm.distributed.eplb.policy import c0_calib

    store, worker = dist.HashStore(), local()
    pd = AdaptivePD(False, (16, 16), (8.0, 8.0))
    monkeypatch.setattr(c0_calib, "get_ep_group", lambda: worker)
    monkeypatch.setattr(c0_calib, "_backend", lambda layer, ep: ep.backend)
    monkeypatch.setattr(c0_calib, "_measure", lambda *args: (worker.times, 64))

    class ModelState:
        model = torch.nn.Module()
        model.moe_layers = [object(), object()]
        model_name, adaptive_pd = "test", pd

    def run(r):
        worker.cpu_group = dist.ProcessGroupGloo(store, r, 2)
        worker.rank_in_group, worker.device, worker.backend = r, "cpu", "megamoe"
        # Disjoint slow reps give All48 medians 352 and 956 only after MAX.
        base = [
            [24, 32, 48, 64, 96, 100, 208, 346],
            [48, 64, 96, 128, 192, 200, 524, 926],
        ]
        worker.times = torch.tensor(base, dtype=torch.double)[..., None].repeat(1, 1, 5)
        worker.times[:, -1, 2 * r : 2 * r + 2] += torch.tensor([[6], [30]])
        live, fallback = ModelState(), ModelState()
        c0_calib.calibrate_decode_c0(worker, live)
        if r == 1:
            worker.backend = None
        c0_calib.calibrate_decode_c0(worker, fallback)
        return live.adaptive_pd, fallback.adaptive_pd

    expected = replace(pd, layer_c0=(12.0, 12.0), c0_source="live")
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, range(2)))
        assert results == [(expected, pd)] * 2
