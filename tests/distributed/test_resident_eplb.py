# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident placement, single-layer transfers and split dispatch on CPU."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist

from tests.distributed.test_eplb_utils import _EplbTestModel, _EplbTestModelConfig
from tests.single_rank_group import SingleRankGroup
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb import async_worker, eplb_state, resident_state
from vllm.distributed.eplb.eplb_communicator import (
    SymmMemEplbCommunicator,
    TorchDistGlooStagedEplbCommunicator,
)
from vllm.distributed.eplb.policy import resident as policy
from vllm.distributed.eplb.policy.resident import solve_resident
from vllm.distributed.eplb.policy_process import (
    EplbPolicyProcess,
    EplbPolicyProcessError,
)
from vllm.distributed.eplb.rebalance_execute import (
    move_from_buffer,
    transfer_layer,
)
from vllm.distributed.eplb.resident_state import (
    ResidentState,
    init_resident_weights,
    plan_packed_transfer,
)
from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mega
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after


@pytest.mark.parametrize("m", [128, 240])
def test_resident_reuses_copies_and_protects_tail(m):
    prev = np.array([[0, 1, 2, 2, 3, 0]] * 2)
    active = np.array([[True, True, False] * 2] * 2)
    history = np.zeros((1, 2, 4), dtype=np.int32)
    history[:, :, 0] = 20 * m
    out, live = solve_resident(history, prev, active, (m, 32), (False, True), 2)
    np.testing.assert_array_equal(out, prev)
    active[0, 5] = True
    np.testing.assert_array_equal(live, active)

    # A single tile does not pay for a second host. Keep its weights dormant.
    history[:, :, 0] = m
    out, live = solve_resident(history, out, live, (m, 32), (False, True), 2)
    np.testing.assert_array_equal(out, prev)
    assert not live[:, 2::3].any()

    history[:, :, 0] = 20 * m
    out, live = solve_resident(history, out, live, (m, 32), (False, True), 2)
    np.testing.assert_array_equal(out, prev)
    np.testing.assert_array_equal(live, active)


def test_swap_ties_and_strict_cutoff_with_unequal_primary_widths():
    prev = np.array([[3, 2, 1, 3, 0, 3]])
    active = np.array([[True, True, True, False, True, False]])
    history = np.array([[[0, 0, 32, 32]], [[16, 16, 16, 16]]], dtype=np.int32)

    # Four swaps have delta -8. Expert pair (0, 2) wins across ranks 2 and 0.
    out, _ = solve_resident(history[:1], prev, active, (16,), (True,), 3)
    np.testing.assert_array_equal(out[active], [3, 0, 1, 2])

    # The uniform step raises the price from 4 to 8 without changing any delta.
    out, _ = solve_resident(history, prev, active, (16,), (True,), 3)
    np.testing.assert_array_equal(out, prev)


def test_hot_expert_on_rank_with_all_the_spares():
    prev = np.array([[0, 1, 2, 3, 0, 1]])
    active = np.array([[True] * 4 + [False] * 2])
    history = np.array([[[0, 0, 0, 4800]]], dtype=np.int32)
    out, live = solve_resident(history, prev, active, (240,), (False,), 2)
    np.testing.assert_array_equal(np.sort(out[live]), [0, 1, 2, 3, 3])
    assert ((out == 3) & live).reshape(2, -1).any(1).all()


def test_last_spare_on_source_displaces_a_dormant_match():
    prev = np.array([[0, 1, 2, 3, 3, 4, 5, 0, 6, 7, 8, 1]])
    active = np.ones_like(prev, bool)
    active[0, [3, 11]] = False
    history = np.zeros((1, 1, 9), np.int32)
    history[0, 0, ::3] = 4800
    out, live = solve_resident(history, prev, active, (240,), (False,), 3)
    # Expert 6 needs a remote spare. Keep the active copy of 0 on rank 1.
    np.testing.assert_array_equal(out[0, 3::4], [6, 0, 3])
    assert live.all()


@pytest.mark.parametrize("experts, extra", [(256, 8), (256, 16), (384, 8), (384, 16)])
def test_active_replicas_have_distinct_hosts(experts, extra):
    slots = np.tile(np.arange(experts + extra), (2, 1))
    old = slots % experts
    active = slots < experts
    primary = slots[:, :experts].copy()
    width = experts // 8
    rng = np.random.default_rng(17)
    for _ in range(3):
        history = rng.integers(0, 400, (16, 2, experts), dtype=np.int32)
        history[:, :, :: experts // extra] *= 20
        primary, _ = solve_resident(
            history, primary, np.ones_like(primary, bool), (16, 16), (True, True), 8
        )
        old, active = solve_resident(history, old, active, (240, 32), (False, True), 8)
        hosts = old.reshape(2, 8, -1)
        live = active.reshape(2, 8, -1)
        np.testing.assert_array_equal(hosts[:, :, :width], primary.reshape(2, 8, -1))
        assert live[:, :, :width].all() and not live[1, :, width:].any()
        counts = np.bincount(old[0, active[0]], minlength=experts)
        assert np.all((counts == 1) | (counts == 2))
        assert np.count_nonzero(counts == 2) == extra
        for ids in old.reshape(16, -1):
            assert np.unique(ids).size == ids.size


def test_resident_cold_small_and_decode_match_legacy(monkeypatch):
    place, spares, marginal, install = policy._kernels()
    spy = Mock(wraps=marginal)
    monkeypatch.setattr(policy, "_kernels", lambda: (place, spares, spy, install))
    prev = np.array([[0, 1, 2, 2, 3, 0]] * 3)
    active = np.array([[True, True, False] * 2] * 3)
    x = np.zeros((32, 3, 4), np.int32)
    args = x, prev, active, (16,) * 3, (False, False, True), 2
    flags, full = (True, False, True), 7 * 16

    def check(lag0=flags, routes=full):
        expected = solve_resident(*args)
        actual = solve_resident(*args, lag0, routes)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    check()
    x.fill(16)
    check()
    x.fill(0)
    x[:, :, 0] = full - 1
    check()
    x[:31, :, 0] = full
    check()
    x[31, :, 0] = full
    check((False,) * 3)
    check(routes=0)
    spy.assert_not_called()
    # Seven tiles save only three. Only the bound front layer rejects the split.
    out, live = solve_resident(*args, flags, full)
    spy.assert_called_once()
    np.testing.assert_array_equal(out, prev)
    np.testing.assert_array_equal(live.sum(1), [4, 5, 4])
    # 8192 tiles across two balanced ranks must fall back for the entire layer.
    x[0] = 2048 * 16
    check()
    assert spy.call_count == 2


def test_resident_marginal_integer_parity():
    _, _, marginal, _ = policy._kernels()
    rank = np.arange(3)
    prev = np.array([0, 1, 1, 2, 2, 0])
    live = np.array([True, False] * 3)
    x = np.array([[0, 0, 0], [1, 20, 8], [12, 32, 32], [2, 1, 36]], np.int32)

    def score(edges):
        total = 0
        for row in x.tolist():
            tiles = [(n + 1) // 2 for n in row]
            load = tiles.copy()
            shares = {}
            for e, dst in edges:
                lo, hi = sorted((e, dst))
                a, b = (row[e] + 3) // 4, (row[e] + 2) // 4
                load[e] -= tiles[e]
                load[lo] += a
                load[hi] += b
                shares[e] = a, b
            for _ in range(2):
                for e, dst in edges:
                    lo, hi = sorted((e, dst))
                    left, right = load[lo] - shares[e][0], load[hi] - shares[e][1]
                    z = tiles[e]
                    a = min(z, max(0, (z + right - left + 1) // 2))
                    load[lo], load[hi] = left + a, right + z - a
                    shares[e] = a, z - a
            p, c = max(tiles), max(load)
            total += c if p - c >= 4 else p
        return total

    # Expert 2 prefers the dormant copy on rank 1. Insert 1 before it, then stop.
    assert score([(2, 0)]) == score([(2, 1)]) == 36
    ids, dst, ok = marginal(x, rank, prev, live, 2, 3)
    edges = list(zip(ids, dst))
    assert ok and edges == [(1, 0), (2, 1)]
    assert score(edges) == score([(0, 2), *edges]) == 31
    prev[3] = 0
    ids, dst, ok = marginal(x, rank, prev, live, 2, 3)
    assert ok and list(zip(ids, dst)) == [(0, 1), (1, 2), (2, 0)]


@pytest.mark.parametrize(
    "ranks,ne,k,m", [(3, 7, 2, 32), (8, 384, 8, 240), (8, 384, 16, 128)]
)
def test_resident_marginal_capacity_and_reuse(ranks, ne, k, m):
    prefix = policy.primary_mask(ne, ne + k, ranks)
    width = (ne + k) // ranks
    widths = prefix.reshape(ranks, width).sum(1)
    starts = widths.cumsum() - widths
    prev = ((starts[:, None] + np.arange(width)) % ne).reshape(1, -1)
    history = np.zeros((32, 1, ne), np.int32)
    history[np.arange(32), 0, np.arange(32) * ne // 32] = 20 * m
    args = history, prev, prefix[None], (m,), (False,), ranks
    primary, _ = solve_resident(*args)
    out, live = solve_resident(*args, (True,), 20 * m)
    np.testing.assert_array_equal(out[:, prefix], primary[:, prefix])
    assert live.all()
    assert out.reshape(ranks, width)[-1, widths[-1]] == 0
    counts = np.bincount(out[live], minlength=ne)
    assert np.all((counts == 1) | (counts == 2))
    for row in out.reshape(ranks, width):
        assert len(set(row)) == width


def test_resident_install_reserves_matches_and_repairs_dormant_duplicates():
    _, _, _, install = policy._kernels()
    old = np.array([0, 1, 4, 5, 2, 3, 0, 1, 4, 5, 2, 3])
    new = old.copy()
    new[0], new[4] = 2, 0
    mask = np.array([True, True, False, False] * 3)
    install(old, new, mask, np.array([3, 4]), np.array([0, 0]), 3)
    np.testing.assert_array_equal(new, [2, 1, 4, 3, 0, 3, 2, 1, 4, 5, 2, 3])
    assert mask[:4].all() and not mask[6:8].any()


class _Layer:
    weight_format = mega.MEGA_MOE_MXFP4
    activation = mega.MegaMoEActivation()
    shared_spec = mega._MXFP8_WEIGHT
    num_shared_experts = 1
    post_expert_norm_eps = None
    _block_m_from_mean_tokens = True
    hidden_size = 5120
    intermediate_size = 2304
    max_num_tokens = 8192
    top_k = 6
    resident_local_experts: torch.Tensor

    def __init__(self, tail, start, num_experts=400):
        self.experts_start_idx = start
        self.num_experts = num_experts
        self.eplb_protect_tail = tail
        self.eplb_state = eplb_state.EplbLayerState()

    def get_block_m(self, tokens):
        return 240 if tokens == 8192 else 32


class _Model(_EplbTestModel):
    def __init__(self, extra=16, ranks=8, tails=(False, True)):
        super().__init__(384, extra)
        self.num_expert_groups = 1
        self.num_moe_layers = len(tails)
        self.num_local_physical_experts = self.num_physical_experts // ranks
        start = (ranks - 1) * self.num_local_physical_experts
        self.moe_layers: list[_Layer] = [
            _Layer(tail, start, self.num_physical_experts) for tail in tails
        ]
        self.resident_initial = init_resident_weights(self, ranks)
        local = self.moe_layers[0].resident_local_experts
        self.expert_weights = [[local.clone(), local.byte()] for _ in self.moe_layers]

    def set_eplb_state(
        self, expert_load_view, logical_to_physical_map, logical_replica_count
    ):
        for i, layer in enumerate(self.moe_layers):
            layer.eplb_state.set_layer_state(
                i, expert_load_view, logical_to_physical_map, logical_replica_count
            )

    def update_physical_experts_metadata(self, *args):
        raise AssertionError("fixed topology")


def _parallel(monkeypatch, *, tp=1, extra=16, filtered=False, **options):
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    return ParallelConfig(
        data_parallel_size=8,
        data_parallel_size_local=8,
        tensor_parallel_size=tp,
        _data_parallel_master_port_list=[12345],
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_ep_weight_filter=filtered,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            policy="resident",
            num_redundant_experts=extra,
            window_size=64,
            step_interval=32,
            **options,
        ),
    )


@pytest.mark.parametrize(
    "options",
    [
        {"tp": 2},
        {"extra": 0},
        {"use_async": False},
        {"rebalance": False},
        {"initial_placement": "plan.npz"},
        {"enable_migration_batching": True},
        {"communicator": "nixl"},
    ],
)
def test_invalid_resident_config(monkeypatch, options):
    with pytest.raises(ValueError, match="Resident EPLB"):
        _parallel(monkeypatch, **options)


@pytest.mark.parametrize("extra", [8, 16])
def test_resident_reads_weights_outside_modulo_shard(monkeypatch, extra):
    config = _parallel(monkeypatch, extra=extra, filtered=True)
    assert not config.enable_ep_weight_filter
    model = _Model(extra)
    # Rank 7 needs primary rows starting at 336, before its modulo shard.
    expected = torch.arange(336, 384 + extra // 8) % 384
    for layer in model.moe_layers:
        assert torch.equal(layer.resident_local_experts, expected)


class _Config(_EplbTestModelConfig):
    class hf_text_config:
        sliding_window = 128


def _binding(monkeypatch, ranks=8, extra=16, packer="native"):
    def pack(inverse, *args, min_tile_gain):
        return inverse

    packers = {"native": pack, "legacy": lambda inverse: inverse, "missing": None}
    monkeypatch.setattr(
        resident_state, "get_split_route_packer", lambda: packers[packer]
    )
    model = _Model(extra, ranks, tails=(True, False, False))
    model.moe_layers[-1].top_k = 1
    state = ResidentState(model, ranks, 0, _Config("resident"))
    inverse, _ = state.maps(state.host_map, state.active_slot_mask)
    state.bind_split_routes(model, inverse, torch.zeros_like(state.host_map))
    return model, state


@pytest.mark.parametrize(
    "ranks,extra,packer",
    [(r, k, "native") for r, k in [(4, 16), (16, 16), (8, 8), (8, 16), (8, 24)]]
    + [(8, 16, "legacy"), (8, 16, "missing")],
)
def test_resident_lag0_stats_follow_binding(monkeypatch, ranks, extra, packer):
    model, state = _binding(monkeypatch, ranks, extra, packer)
    stats = state.stats(torch.zeros(1, 3, 384), (384 + extra, 1, 1, ranks))
    bound = ranks == 8 and extra in (8, 16) and packer == "native"
    assert stats.lag0 == (False, bound, False)
    assert stats.lag0 == tuple(
        layer.eplb_state.split_route_cfg is not None for layer in model.moe_layers
    )
    assert stats.full_routes == (393216 if bound else 0)


def test_resident_warmup_compiles_all_paths(monkeypatch):
    class CheckedPolicy(policy.ResidentEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            result = super().rebalance_experts(stats, old_global_expert_indices)
            full = int(len(stats.global_expert_load_window) >= 32)
            counts = tuple(len(k.signatures) for k in policy._kernels())
            assert counts == (1, 1, full, full)
            return result

    _, unbound = _binding(monkeypatch, packer="missing")
    _, state = _binding(monkeypatch)
    snapshots = []
    with closing(EplbPolicyProcess(CheckedPolicy())) as process:

        def solve(stats, old):
            snapshots.append((stats, old))
            return process.rebalance_experts(stats, old)

        unbound.warmup(solve)
        assert len(snapshots) == 1 and snapshots[0][0].lag0 == (False,)
        snapshots.clear()
        state.warmup(solve)
        assert len(snapshots) == 2
        for (stats, old), steps in zip(snapshots, (1, 32)):
            x = stats.global_expert_load_window
            assert x.shape == (steps, 1, 384) and x.dtype == torch.int32
            assert x.sum(-1).eq(0 if steps == 1 else 393216).all()
            assert stats.plan_m == (240,) and stats.protect == (False,)
            assert stats.lag0 == (True,) and stats.full_routes == 393216
            assert torch.equal(old, state.host_map[1:2])
            assert torch.equal(stats.active, state.active_slot_mask[1:2])

        x = torch.zeros(64, 3, 384, dtype=torch.int32)
        x[:, :, 0] = state.full_routes
        stats = state.stats(x, (400, 1, 1, 8))
        old = state.host_map
        local = policy.ResidentEplbPolicy()
        for _ in range(2):
            result = process.rebalance_experts(stats, old)
            assert torch.equal(result, local.rebalance_experts(stats, old))
            old, active = result.chunk(2, dim=1)
            stats.active = active.bool()
            x[:32, :, :2] = x[:32, :, :2].flip(-1)


def _register(monkeypatch, *, native=True, extra=16, **options):
    class Group(SingleRankGroup):
        world_size = 8
        rank_in_group = 7

        def rank(self):
            return self.rank_in_group

        def size(self):
            return self.world_size

        def cpu_all_reduce_(self, tensor):
            tensor.mul_(self.world_size)

    group = Group()
    monkeypatch.setattr(torch, "Event", torch.cpu.Event)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state, "get_eplb_group", lambda: group)
    monkeypatch.setattr(async_worker, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state, "get_node_count", lambda: 1)

    def reduce(tensor, group):
        group.cpu_all_reduce_(tensor)

    monkeypatch.setattr(eplb_state, "all_reduce", reduce)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    model = _Model(extra)
    if native:
        capacity = model.num_local_physical_experts

        # A CPU descriptor exposes the number of active second hosts.
        def pack(inverse, ranks, rank, max_splits, *, min_tile_gain):
            assert min_tile_gain == 4
            assert (inverse[:, 0] % capacity < 48).all()
            assert ((inverse[:, 1] == -1) | (inverse[:, 1] % capacity >= 48)).all()
            assert (ranks, rank, max_splits) == (8, 7, extra)
            assert inverse.shape == (384, 2) and inverse.is_cpu
            return torch.full(
                (384 + extra + 2,), int((inverse[:, 1] >= 0).sum()), dtype=torch.int32
            )

        monkeypatch.setattr(resident_state, "get_split_route_packer", lambda: pack)
    config = _parallel(monkeypatch, extra=extra, **options)
    controller = EPLBController(config, torch.device("cpu"))
    controller.prepare_load()
    assert controller.maybe_register_model(model, _Config("resident"))
    (ms,) = controller.state.model_states.values()
    return controller, ms


def _wait_pending(ms, work, *, progress=None, timeout=30):
    deadline = time.monotonic() + timeout
    while (
        ms.pending_result is None
        or (progress is not None and ms.worker_progress != progress)
    ) and not work.done():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    if work.done():
        work.result()
    assert ms.pending_result is not None
    return ms.pending_result


def test_async_mask_only_commit_keeps_local_history(monkeypatch):
    controller, ms = _register(monkeypatch)
    state = controller.state
    assert ms.resident.plan_m == (240, 32)
    front, tail = (layer.eplb_state for layer in ms.model.moe_layers)
    assert tail.split_route_cfg is None and tail.split_recv_stats is None
    cfg = front.split_route_cfg
    assert not cfg.any() and ms.logical_replica_count.eq(1).all()
    before = ms.physical_to_logical_map.clone()
    ms.expert_load_pass[0, 0] = 600
    controller.step()
    state.rearrange()
    assert ms.last_expert_load[0, 0] == 4800
    assert ms.expert_load_window[0, 0, 0] == 600

    group = eplb_state.get_eplb_group()
    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(
            async_worker._transfer_cycle, state, None, False, 0, group
        )
        try:
            for i in range(2):
                pending = _wait_pending(ms, work, timeout=60)
                assert pending.layer_idx == i
                assert pending.transfer_metadata.is_unchanged.all()
                if i == 0:
                    assert not cfg.any()
                controller.step()
                assert cfg.eq(1).all()
            work.result(timeout=5)
        finally:
            state.async_worker_stop.set()
    assert not ms.rebalanced and state.expert_rearrangement_step == 0
    assert torch.equal(ms.physical_to_logical_map, before)
    assert front.logical_to_physical_map[0].tolist() == [0, 398]
    assert tail.logical_to_physical_map[0].tolist() == [0, -1]
    assert ms.logical_replica_count[:, 0].tolist() == [2, 1]


@pytest.mark.parametrize("extra", [8, 16])
def test_pack_uses_primary_first_without_reordering_hash_routes(monkeypatch, extra):
    _, ms = _register(monkeypatch, extra=extra)
    resident = ms.resident
    front = ms.model.moe_layers[0].eplb_state
    capacity = (384 + extra) // 8
    assert front.split_recv_stats.shape == (capacity,)
    # Expert 48 is primary on rank 1 and dormant on rank 0.
    active = resident.active_slot_mask[0].clone()
    active[48] = True
    resident.prepare(ms, 0, resident.host_map[0], active).publish()
    assert front.split_route_cfg.eq(1).all()
    assert ms.logical_to_physical_map[:, 48].tolist() == [
        [48, capacity],
        [capacity, -1],
    ]
    assert ms.logical_replica_count[:, 48].tolist() == [2, 1]


def test_legacy_packer_uses_mapped_routes(monkeypatch):
    def legacy(inverse, ranks, rank, max_splits):
        raise AssertionError("old packer cannot encode the admission gate")

    monkeypatch.setattr(resident_state, "get_split_route_packer", lambda: legacy)
    controller, ms = _register(monkeypatch, native=False)
    assert controller.state.split_load is None
    assert ms.logical_to_physical_map[0, 48].tolist() == [50, -1]


def test_commit_folds_old_slots_before_moving_weights_and_scales(monkeypatch):
    controller, ms = _register(monkeypatch)
    resident = ms.resident
    old = resident.host_map[0]
    new = old.clone()
    new[350:352] = torch.tensor([337, 336])
    active = resident.active_slot_mask[0].clone()
    active[398] = True
    meta = transfer_layer(
        old,
        new,
        ms.model.expert_weights[0],
        ms.expert_buffer,
        eplb_state.get_ep_group(),
        ms.communicator,
    )
    ms.rebalanced = True
    ms.pending_result = resident.prepare(ms, 0, new, active, meta)
    layer = ms.model.moe_layers[0]
    assert layer.resident_local_experts[:2].tolist() == [336, 337]
    ms.expert_load_pass[0, 350] = 9
    controller.step()
    expected = new[350:]
    assert torch.equal(layer.resident_local_experts, expected)
    weights, scales = ms.model.expert_weights[0]
    assert torch.equal(weights, expected) and torch.equal(scales, expected.byte())
    assert ms.logical_to_physical_map[0, 0].tolist() == [0, 398]
    ms.expert_load_pass[0, 350] = 7
    ms.expert_load_pass[0, 0] = 13
    ms.expert_load_pass[0, 398] = 9
    controller.step()
    assert ms.expert_load_window[:2, 0, 336:338].tolist() == [[9, 0], [0, 7]]
    assert ms.expert_load_window[1, 0, 0] == 22
    assert not ms.expert_load_pass.any()


def _migrate_gloo(rank, init_method):
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        group = dist.group.WORLD
        communicator = TorchDistGlooStagedEplbCommunicator(group)
        old = torch.tensor([0, 1, 2, 3, 0, 1])
        new = torch.tensor([3, 3, 2, 1, 0, 2])
        local = old.chunk(2)[rank]
        weights = [local.clone(), local.byte() + 10]
        buffers = [torch.empty_like(w) for w in weights]
        meta = transfer_layer(old, new, weights, buffers, group, communicator)
        assert meta.recv_count == 1
        move_from_buffer(weights, buffers, meta, new.numpy(), rank)
        expected = new.chunk(2)[rank]
        assert torch.equal(weights[0], expected)
        assert torch.equal(weights[1], expected.byte() + 10)
    finally:
        dist.destroy_process_group()


def test_gloo_migration_reuses_dormant_rows_and_duplicates_remote_weights(tmp_path):
    torch.multiprocessing.spawn(
        _migrate_gloo, args=(f"file://{tmp_path / 'init'}",), nprocs=2
    )


def test_missing_deepgemm_packer_uses_mapped_replicas(monkeypatch):
    from vllm.utils import deep_gemm

    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: object())
    controller, ms = _register(monkeypatch, native=False)
    assert controller.state.split_load is None
    layer = ms.model.moe_layers[0].eplb_state
    assert layer.split_route_cfg is None and layer.split_recv_stats is None
    assert layer.logical_to_physical_map[50].tolist() == [52, -1]
    layer.expert_load_view[52] = 11
    controller.step()
    assert ms.expert_load_window[0, 0, 50] == 11

    class Runner:
        eplb = controller

        @step_eplb_after(is_dummy=True)
        def dummy(self, **kwargs):
            layer.expert_load_view[52] = 11

    Runner().dummy(allow_skip_drafts=True)
    assert controller.state.expert_load_window_step == 2
    assert not ms.expert_load_window[1].any()


def _sm100(monkeypatch, device="cpu"):
    from vllm.platforms.cpu import CpuPlatform
    from vllm.platforms.interface import DeviceCapability

    class SM100(CpuPlatform):
        device_type = device

        @classmethod
        def get_device_capability(cls, device_id=0):
            return DeviceCapability(10, 0)

    monkeypatch.setattr(mega, "current_platform", SM100)


def test_megamoe_reload_uses_committed_slots(monkeypatch, default_vllm_config):
    from vllm.utils import deep_gemm

    _sm100(monkeypatch)
    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: None)
    layer = mega.DeepGemmMegaMoEExperts(
        default_vllm_config,
        num_experts=6,
        num_local_experts=3,
        experts_start_idx=3,
        num_logical_experts=4,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        activation=mega.MegaMoEActivation(),
        weight_format=mega.MEGA_MOE_MXFP4,
    )
    # The initial modulo layout includes two dormant rows on the last rank.
    shards = {
        f"{i}.{proj}.{name}": torch.full((128, k), i + offset, dtype=torch.uint8)
        for name, k, offset in (("weight", 64, 1), ("weight_scale", 4, 10))
        for proj in ("w1", "w2", "w3")
        for i in range(4)
    }
    for slots in (None, torch.tensor([2, 3, 0])):
        layer.resident_local_experts = slots
        loaded = set(layer.load_weights(shards.items()))
        expected = [3, 0, 1] if slots is None else slots.tolist()
        for proj in ("w13", "w2"):
            assert {f"{proj}_weight", f"{proj}_weight_scale"} <= loaded
            weight = layer.get_parameter(f"{proj}_weight")
            scale = layer.get_parameter(f"{proj}_weight_scale")
            for slot, i in enumerate(expected):
                assert weight[slot].eq(i + 1).all()
                assert scale[slot].T.view(torch.uint8).eq(i + 10).all()


@pytest.mark.parametrize("extra", [8, 16])
def test_megamoe_dispatch_counts_at_only_one_end(
    monkeypatch, default_vllm_config, extra
):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.utils import deep_gemm

    _, ms = _register(monkeypatch, extra=extra)
    front, tail = (layer.eplb_state for layer in ms.model.moe_layers)
    _sm100(monkeypatch, "meta")
    monkeypatch.setattr(mega.envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(mega, "get_ep_group", eplb_state.get_ep_group)
    stage = Mock()
    monkeypatch.setattr(mega, "prepare_megamoe_inputs", stage)

    class DeepGemm:
        _C = SimpleNamespace(get_token_alignment_for_mega_moe=lambda: 128)

        def get_symm_buffer_for_mega_moe(self, num_shared_experts):
            return buffer

        def fp8_fp4_mega_moe(
            self,
            *args,
            shared_l1_weights,
            shared_l2_weights,
            num_tokens_for_block_m,
            **kwargs,
        ):
            self.kwargs = kwargs

        bf16_mega_moe = fp8_fp4_mega_moe
        get_block_m_for_mega_moe = Mock()

    dg = DeepGemm()
    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: dg)
    x = torch.zeros(8192, 1)
    buffer = Mock(x=x, x_sf=x, topk_idx=x, topk_weights=x)

    class Experts(mega.DeepGemmMegaMoEExperts):
        def _synchronize_first_launch(self):
            pass

        def get_symm_buffer(self):
            return buffer

    def linear(n, k):
        op = torch.nn.Linear(k, n, bias=False, dtype=torch.float8_e4m3fn)
        op.weight_scale = torch.empty(n, k // 32, dtype=torch.uint8)
        return op

    # Exercise the real shape checks without allocating model weights.
    with torch.device("meta"):
        shared = torch.nn.Module()
        shared.gate_up_proj = linear(4608, 5120)
        shared.down_proj = linear(5120, 2304)
        layer = Experts(
            default_vllm_config,
            num_experts=ms.model.num_physical_experts,
            num_logical_experts=384,
            num_local_experts=ms.model.num_local_physical_experts,
            experts_start_idx=ms.model.moe_layers[0].experts_start_idx,
            top_k=6,
            hidden_size=5120,
            intermediate_size=2304,
            max_num_tokens=8192,
            weight_format=mega.MEGA_MOE_MXFP4,
            activation=mega.MegaMoEActivation(),
            shared_experts=shared,
        )
    assert resident_state.supports_split_route(layer)
    dg.get_block_m_for_mega_moe.return_value = 240
    assert resident_state._plan_block_m(layer, 8192, 8) == 240

    def launch(state, *, masked=True, tokens=8192, tile=240, capacity=9600):
        layer.eplb_state = state
        padding = torch.zeros(tokens, dtype=torch.bool) if masked else None
        dg.get_block_m_for_mega_moe.return_value = tile
        buffer.num_max_tokens_per_rank = capacity
        with override_forward_context(ForwardContext({}, {}, {}, is_padding=padding)):
            layer(x[:tokens], x, x)
        return stage.call_args.kwargs["eplb_state"], dg.kwargs

    source, kwargs = launch(front)
    assert source is None
    assert kwargs["split_route_cfg"] is front.split_route_cfg
    assert kwargs["max_splits"] == extra
    assert kwargs["cumulative_local_expert_recv_stats"] is front.split_recv_stats
    for source, kwargs in (
        launch(tail),
        launch(front, masked=False),
        launch(front, tokens=4096),
        launch(front, tile=128),
        launch(front, capacity=8192),
    ):
        assert source is not None
        assert "split_route_cfg" not in kwargs
        assert "cumulative_local_expert_recv_stats" not in kwargs


def test_live_idle_vs_probe_profile_and_suppressed_dummy(
    monkeypatch, default_vllm_config
):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    controller, ms = _register(monkeypatch)
    state = controller.state
    recv = ms.model.moe_layers[0].eplb_state.split_recv_stats

    class Runner:
        eplb = controller
        decode_query_len = max_num_tokens = 1
        vllm_config = default_vllm_config
        supports_mm_inputs = is_last_pp_rank = False

        @step_eplb_after(is_dummy=True)
        def _dummy_run(self, num_tokens, **kwargs):
            recv[0] += 7  # Native receives bypass the router recording flag.
            return None, None

        def reset_encoder_cache(self):
            pass

    class IdleWorker:
        model_runner = Runner()
        iteration_timer = None
        randomize_dummy_inputs = False

        def synchronize_device(self):
            pass

    worker = IdleWorker()
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    Worker.execute_dummy_batch(worker)
    assert ms.expert_load_window[0, 0, 336] == 7
    assert Worker.probe_forward(worker) is None
    assert not ms.expert_load_window[1].any()
    GPUModelRunner.profile_run(worker.model_runner)
    assert state.expert_load_window_step == 2 and not recv.any()
    recv[0] = 3
    with pytest.raises(RuntimeError, match="warmup"), controller.suppress():
        Worker.execute_dummy_batch(worker)
        with controller.suppress():
            worker.model_runner._dummy_run(1, skip_eplb=True)
        assert recv[0] == 17
        raise RuntimeError("warmup")
    assert recv[0] == 3 and state.should_record_tensor.item()
    assert state.expert_load_window_step == 2
    worker.model_runner._dummy_run(1, skip_eplb=True)
    assert recv[0] == 3 and state.expert_load_window_step == 2
    state.expert_rearrangement_step_interval = 128
    Worker.execute_dummy_batch(worker)
    assert not recv.any() and state.expert_load_window_step == 2


class _FakeSymmMem(SymmMemEplbCommunicator):
    """In-memory SymmMem communicator with shared peer buffers for CPU tests."""

    def __init__(self, peer_buffers, rank: int, group=None):
        self._peer_buffers = peer_buffers
        self._buffer = peer_buffers[rank]
        self._stream = None
        self._group = group
        self.barriers = 0
        self.packed_calls = 0

    def _barrier(self) -> None:
        self.barriers += 1
        if self._group is not None:
            dist.all_reduce(torch.zeros(1, dtype=torch.int32), group=self._group)

    def execute_packed(self, sends, expert_weights) -> None:
        self.packed_calls += 1
        super().execute_packed(sends, expert_weights)


@pytest.mark.parametrize("ranks,num_local", [(2, 3), (3, 4), (8, 50)])
def test_packed_prefix_and_sources(ranks, num_local):
    size = ranks * num_local
    # Layer 0 fills rank 0's entire buffer (exact fit), layer 1 overflows rank 0.
    base = torch.arange(size) % (size - ranks)
    l0_new = base.clone()
    l0_new[:num_local] = torch.roll(base[:num_local], 1)
    l1_new = base.clone()
    l1_new[0] = base[num_local]
    # Layer 2 is trailing empty (no-op).
    old = torch.stack([base, base, base])
    new = torch.stack([l0_new, l1_new, base])

    for r in range(ranks):
        p0 = plan_packed_transfer(old, new, 0, r, num_local)
        assert p0.end == 1 and p0.has_transfers
        p1 = plan_packed_transfer(old, new, 1, r, num_local)
        assert p1.end == 3 and p1.has_transfers

    # Prefer lowest local old source, then lowest global (including dormant),
    # handle duplicate destination targets with distinct buffer rows, and reject
    # missing sources.
    old2 = torch.tensor([[0, 1, 2, 2, 3, 0], [0, 1, 2, 2, 3, 0]])
    # Rank 0 wants [2, 2, 0] (two local copies of 2 from slot 2, one from slot 0),
    # Rank 1 unchanged in layer 0, then swaps in layer 1.
    new2 = torch.tensor([[2, 2, 0, 2, 3, 0], [0, 1, 2, 1, 3, 0]])
    p_r0 = plan_packed_transfer(old2, new2, 0, 0, 3)
    p_r1 = plan_packed_transfer(old2, new2, 0, 1, 3)
    assert p_r0.end == p_r1.end == 2 and p_r0.has_transfers and p_r1.has_transfers
    # Layer 0: rank 0 needs slots 0,1,2 -> all sourced locally from rank 0 (2, 2, 0).
    assert p_r0.rows[0] == ([0, 1, 2], [0, 1, 2])
    # Layer 1: rank 1 slot 3 wants expert 1 -> sourced globally from rank 0 slot 1.
    assert (1, 1, 1, 0) in p_r0.sends
    assert p_r1.rows[1] == ([0], [0])

    # Missing in-range source raises ValueError.
    bad_missing = torch.tensor([[0, 1, 2, 5, 3, 0]])
    with pytest.raises(ValueError, match="no resident source"):
        plan_packed_transfer(old2[:1], bad_missing, 0, 0, 3)

    # Negative, out-of-range, and malformed shapes/ranks raise ValueError.
    with pytest.raises(ValueError, match="lie in"):
        plan_packed_transfer(old2[:1], torch.tensor([[0, 1, 2, -1, 3, 0]]), 0, 0, 3)
    with pytest.raises(ValueError, match="lie in"):
        plan_packed_transfer(old2[:1], torch.tensor([[0, 1, 2, 99, 3, 0]]), 0, 0, 3)
    with pytest.raises(ValueError, match="out of range"):
        plan_packed_transfer(old2[:1], old2[:1], 0, 2, 3)
    with pytest.raises(ValueError, match="Invalid packed transfer range"):
        plan_packed_transfer(old2[:1], old2[:1], 0, 0, 4)
    # Invalid explicit num_ranks or num_logical raises ValueError.
    with pytest.raises(ValueError, match="implies 3 ranks"):
        plan_packed_transfer(old2[:1], old2[:1], 0, 0, 2, num_ranks=2)
    with pytest.raises(ValueError, match="lie in"):
        plan_packed_transfer(
            old2[:1], torch.tensor([[0, 1, 2, 4, 3, 0]]), 0, 0, 3, num_logical=4
        )
    with pytest.raises(ValueError, match="Expected equal 2-D maps"):
        plan_packed_transfer(old2[:1], old2, 0, 0, 3)


def test_fake_symm_packed_copy_before_routes(monkeypatch):
    # 2 ranks, 3 layers (2 bound front, 1 protected tail), 4 local slots each
    # (3 primaries + 1 dormant spare per rank: rank 0=[0,1,2|3], rank 1=[3,4,5|0]).
    ranks, num_local = 2, 4
    old = torch.tensor(
        [
            [0, 1, 2, 3, 3, 4, 5, 0],
            [0, 1, 2, 3, 3, 4, 5, 0],
            [0, 1, 2, 3, 3, 4, 5, 0],
        ]
    )
    # Layer 0: local cycle on rank 0 (0<->1) + remote write on rank 0 spare
    # (slot 3 <- 4 from rank 1); Layer 1: rank 1 stays idle while rank 0 changes
    # dormant slot 3 <- 5 (from rank 1); Layer 2: protected tail no-op.
    new = old.clone()
    new[0, 0], new[0, 1], new[0, 3] = 1, 0, 4
    new[1, 3] = 5
    active = torch.tensor([[True, True, True, False] * 2] * 3)
    new_active = active.clone()
    new_active[0, 3] = True

    weights = [
        [
            [
                old[layer, r * num_local : (r + 1) * num_local].clone(),
                old[layer, r * num_local : (r + 1) * num_local].byte() + 10,
            ]
            for layer in range(3)
        ]
        for r in range(ranks)
    ]
    peer_bufs = [[torch.empty_like(t) for t in weights[r][0]] for r in range(ranks)]
    comms = [_FakeSymmMem(peer_bufs, r) for r in range(ranks)]

    plans = [plan_packed_transfer(old, new, 0, r, num_local) for r in range(ranks)]
    assert all(p.end == 3 and p.has_transfers for p in plans)
    # Rank 1 has zero local receive rows, yet still joins execute_packed (2 barriers).
    assert plans[1].rows == {}
    for r in range(ranks):
        comms[r].execute_packed(plans[r].sends, weights[r])
    assert comms[0].barriers == 2 and comms[1].barriers == 2

    # Trace order of copy_rows vs map/route publication on rank 0.
    events: list[str] = []
    orig_copy = resident_state.copy_rows

    def traced_copy(dst_tensors, dst_rows, src_tensors, src_rows):
        events.append(f"copy:{dst_rows}")
        orig_copy(dst_tensors, dst_rows, src_tensors, src_rows)

    monkeypatch.setattr(resident_state, "copy_rows", traced_copy)

    class _MiniLayer:
        def __init__(self, tail):
            self.eplb_protect_tail = tail
            self.max_num_tokens = 128
            self.top_k = 6
            self.eplb_state = eplb_state.EplbLayerState()

        def get_block_m(self, n, for_planning=False):
            return 32

    class _MiniModel:
        def __init__(self):
            self.num_logical_experts = 6
            self.num_redundant_experts = 2
            self.num_physical_experts = 8
            self.num_local_physical_experts = 4
            self.num_moe_layers = 3
            self.moe_layers = [_MiniLayer(False), _MiniLayer(False), _MiniLayer(True)]
            self.resident_initial = old[0].clone()
            self.expert_weights = weights[0]

    model = _MiniModel()
    cfg = _Config("packed")
    res = ResidentState(model, ranks, 0, cfg)
    res.pack = lambda inv, *a, min_tile_gain: inv[:, 1].ge(0).int()
    front_cfg0 = torch.zeros(6, dtype=torch.int32)
    front_cfg1 = torch.zeros(6, dtype=torch.int32)
    ptr0, ptr1 = front_cfg0.data_ptr(), front_cfg1.data_ptr()
    model.moe_layers[0].eplb_state.split_route_cfg = front_cfg0
    model.moe_layers[1].eplb_state.split_route_cfg = front_cfg1
    model.moe_layers[2].eplb_state.split_route_cfg = None

    p2l_dev = old.clone()
    inv_dev, cnt_dev = res.maps(old, active)
    p2l_ptr, inv_ptr, cnt_ptr = (
        p2l_dev.data_ptr(),
        inv_dev.data_ptr(),
        cnt_dev.data_ptr(),
    )

    class _RecordingTensor:
        def __init__(self, inner: torch.Tensor, tag: str):
            self._inner = inner
            self._tag = tag

        def __getitem__(self, key):
            sub = self._inner[key]

            class _Slice:
                def copy_(self_s, src, non_blocking=False):
                    events.append(f"map:{self._tag}")
                    return sub.copy_(src, non_blocking=non_blocking)

            return _Slice()

    ms = Mock()
    ms.model = model
    ms.expert_buffer = peer_bufs[0]
    ms.physical_to_logical_map = _RecordingTensor(p2l_dev, "p2l")
    ms.logical_to_physical_map = _RecordingTensor(inv_dev, "inv")
    ms.logical_replica_count = _RecordingTensor(cnt_dev, "cnt")

    pub = res.prepare_range(ms, 0, 3, new, new_active, plans[0].rows)
    assert torch.equal(weights[0][0][0], old[0, :4])
    pub()
    assert events == ["copy:[0, 1, 3]", "copy:[3]", "map:p2l", "map:inv", "map:cnt"]
    assert torch.equal(weights[0][0][0], new[0, :4])
    assert torch.equal(weights[0][0][1], new[0, :4].byte() + 10)
    assert torch.equal(weights[0][1][0], new[1, :4])
    assert torch.equal(weights[0][1][1], new[1, :4].byte() + 10)
    assert torch.equal(weights[0][2][0], new[2, :4])
    assert front_cfg0.data_ptr() == ptr0 and front_cfg1.data_ptr() == ptr1
    assert p2l_dev.data_ptr() == p2l_ptr
    assert inv_dev.data_ptr() == inv_ptr and cnt_dev.data_ptr() == cnt_ptr
    assert front_cfg0[4].item() == 1 and not front_cfg1.any()
    assert torch.equal(res.host_map, new)
    assert torch.equal(res.active_slot_mask, new_active)


def test_empty_packed_mask_flip(monkeypatch):
    controller, ms = _register(monkeypatch)
    state = controller.state
    fake_symm = _FakeSymmMem([ms.expert_buffer] * 8, 7)
    ms.communicator = fake_symm
    ms.resident.enable_packed_transfers()
    copy_spy = Mock(wraps=resident_state.copy_rows)
    monkeypatch.setattr(resident_state, "copy_rows", copy_spy)

    front = ms.model.moe_layers[0].eplb_state
    cfg = front.split_route_cfg
    assert not cfg.any()
    ms.expert_load_pass[0, 0] = 600
    controller.step()
    state.rearrange()

    group = eplb_state.get_eplb_group()
    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(
            async_worker._transfer_cycle, state, None, False, 0, group
        )
        try:
            pending = _wait_pending(ms, work)
            # All 2 layers pack into one no-op/mask-flip range: 0 barriers, 0 copies.
            assert pending.layer_idx == 1
            assert pending.transfer_metadata is None
            assert fake_symm.packed_calls == 0 and fake_symm.barriers == 0
            controller.step()
            work.result(timeout=5)
        finally:
            state.async_worker_stop.set()

    assert copy_spy.call_count == 0
    assert cfg.eq(1).all()
    assert not ms.rebalanced and ms.num_committed_layers == 2
    assert state.expert_rearrangement_step == 0


def test_packed_range_progress_and_drain(monkeypatch):
    controller, ms = _register(monkeypatch)
    state = controller.state
    fake_symm = _FakeSymmMem([ms.expert_buffer] * 8, 7)
    ms.communicator = fake_symm
    ms.resident.enable_packed_transfers()

    # Force 2 packed ranges: layer 0 fills all 50 slots on rank 0, layer 1 overflows.
    old = ms.resident.host_map.clone()
    new = old.clone()
    new[0, :48] = torch.roll(old[0, :48], 1)
    new[0, 48:50] = old[0, 48:50].flip(0)
    new[1, 0], new[1, 50] = old[1, 50].item(), old[1, 0].item()
    active = ms.resident.active_slot_mask.clone()
    packed_out = torch.cat((new, active.to(new.dtype)), dim=1)
    monkeypatch.setattr(state.policy, "rebalance_experts", lambda *a: packed_out)

    # 1. Drain with a live worker through the final range (no hang, zero commits).
    state.rearrange()
    group = eplb_state.get_eplb_group()
    drain_ex = ThreadPoolExecutor(max_workers=2)
    work = drain_ex.submit(async_worker._transfer_cycle, state, None, False, 0, group)
    try:
        pending = _wait_pending(ms, work, progress=1)
        assert pending.layer_idx == 0
        # Bound drain_async itself: if the worker ever dies early, clear rebalanced
        # in cleanup so drain_async exits instead of blocking executor shutdown.
        drain_fut = drain_ex.submit(state.drain_async)
        drain_fut.result(timeout=10)
        work.result(timeout=5)
        assert ms.pending_result is None
        assert not ms.rebalanced and ms.num_committed_layers == 0
        assert torch.equal(ms.resident.host_map, old)
    finally:
        state.async_worker_stop.set()
        ms.rebalanced = False
        pending = ms.pending_result
        if pending is not None:
            ms.pending_result = None
            pending.consumed_event.record()
        drain_ex.shutdown(wait=True)

    # 2. Stopping while a range is pending exits cleanly after waking the waiter.
    state.rearrange_event.wait(timeout=1)
    state.async_worker_stop.clear()
    state.rearrange()
    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(
            async_worker._transfer_cycle, state, None, False, 0, group
        )
        try:
            pending = _wait_pending(ms, work, progress=1)
            state.async_worker_stop.set()
            ms.pending_result = None
            pending.consumed_event.record()
            work.result(timeout=5)
        finally:
            state.async_worker_stop.set()
    assert ms.num_committed_layers == 0


def test_packed_gates(monkeypatch):
    controller, ms = _register(monkeypatch)
    resident = ms.resident
    old = resident.host_map.clone()
    active = resident.active_slot_mask.clone()

    # 1. Resident Gloo never packs even if enable_packed_transfers was called.
    resident.enable_packed_transfers()
    assert resident.packed_transfer(ms, old, old, active, is_profile=False) is None

    # 2. Resident SymmMem with is_profile=True never packs.
    fake_symm = _FakeSymmMem([ms.expert_buffer] * 8, 7)
    ms.communicator = fake_symm
    assert resident.packed_transfer(ms, old, old, active, is_profile=True) is None

    # 3. Resident SymmMem without enable_packed_transfers() does not pack.
    resident._pack_transfers = False
    assert resident.packed_transfer(ms, old, old, active, is_profile=False) is None

    # 4. Empty expert_buffer declines packing.
    resident.enable_packed_transfers()
    saved_buf = ms.expert_buffer
    ms.expert_buffer = []
    assert resident.packed_transfer(ms, old, old, active, is_profile=False) is None
    ms.expert_buffer = saved_buf

    # 5. Absent communicator declines packing and is rejected by _transfer_cycle.
    ms.communicator = None
    assert resident.packed_transfer(ms, old, old, active, is_profile=False) is None
    with pytest.raises(AssertionError):
        async_worker._transfer_cycle(
            controller.state, None, False, 0, eplb_state.get_eplb_group()
        )

    # 6. Resident SymmMem non-profile enables packed context, and validates
    #    dimensions and expert IDs upfront before voting.
    ms.communicator = fake_symm
    assert resident.packed_transfer(ms, old, old, active, is_profile=False) is not None
    with pytest.raises(ValueError, match="dimensions"):
        resident.packed_transfer(
            ms, old[:, :-1], old[:, :-1], active[:, :-1], is_profile=False
        )
    bad_ids = old.clone()
    bad_ids[0, 0] = resident.num_logical
    with pytest.raises(ValueError, match="expert IDs"):
        resident.packed_transfer(ms, old, bad_ids, active, is_profile=False)

    # 7. Real static (rebalance=False) setup is rejected for resident policy,
    #    and real resident profile rearrange exits before staging or packing.
    with pytest.raises(ValueError, match="Resident EPLB requires async rebalancing"):
        _parallel(monkeypatch, rebalance=False)
    state = controller.state
    assert state.rearrange(is_profile=True) is None
    assert not ms.rebalanced

    # 8. Real non-resident SymmMem + migration batching runs legacy transfer_layer.
    state.parallel_config.eplb_config.enable_migration_batching = True
    ms.resident = None
    ms.expert_load_window = torch.zeros((64, 2, 400), dtype=torch.int64)
    ms.communicator = fake_symm
    tl_spy = Mock(wraps=async_worker.transfer_layer)
    monkeypatch.setattr(async_worker, "transfer_layer", tl_spy)
    monkeypatch.setattr(state.policy, "rebalance_experts", lambda *a: old)
    state.rearrange()
    group = eplb_state.get_eplb_group()
    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(
            async_worker._transfer_cycle, state, None, False, 0, group
        )
        try:
            for expected_layer in range(2):
                assert _wait_pending(ms, work).layer_idx == expected_layer
                controller.step()
            work.result(timeout=5)
        finally:
            state.async_worker_stop.set()
    assert tl_spy.call_count == 2
    assert fake_symm.packed_calls == 0
    assert all(c.kwargs["enable_migration_batching"] for c in tl_spy.call_args_list)


def _make_two_rank_fixture(rank, ep_group, eplb_group, peer_bufs, *, packed: bool):
    # 2 ranks, 4 layers (3 front + 1 tail), 3 slots/rank:
    # primaries [0, 1] on rank 0, [2, 3] on rank 1; dormant spares [2] on r0, [0] on r1.
    old = torch.tensor([[0, 1, 2, 2, 3, 0]] * 4, dtype=torch.int64)
    active = torch.tensor([[True, True, False, True, True, False]] * 4)

    class _Layer:
        max_num_tokens = 128
        top_k = 2

        def __init__(self, tail: bool):
            self.eplb_protect_tail = tail
            self.eplb_state = eplb_state.EplbLayerState()
            if not tail:
                self.eplb_state.split_route_cfg = torch.zeros(4, dtype=torch.int32)

        def get_block_m(self, n, for_planning=False):
            return 32

    class _Model:
        num_logical_experts = 4
        num_redundant_experts = 2
        num_physical_experts = 6
        num_local_physical_experts = 3
        num_moe_layers = 4
        model_name = "m2"

        def __init__(self):
            self.moe_layers = [
                _Layer(False),
                _Layer(False),
                _Layer(False),
                _Layer(True),
            ]
            self.resident_initial = old[0].clone()
            local = old[:, rank * 3 : (rank + 1) * 3]
            self.expert_weights = [
                [local[layer].clone(), local[layer].byte() + 10] for layer in range(4)
            ]

    model = _Model()
    res = ResidentState(model, 2, rank, _Config("two_rank"))
    res.pack = lambda inv, *a, min_tile_gain: inv[:, 1].ge(0).int()
    if packed:
        res.enable_packed_transfers()
        comm = _FakeSymmMem(peer_bufs, rank, group=eplb_group)
        buf = peer_bufs[rank]
    else:
        comm = TorchDistGlooStagedEplbCommunicator(eplb_group)
        buf = [torch.empty_like(t) for t in model.expert_weights[0]]

    class _PG:
        world_size = 2
        rank_in_group = rank

        def __init__(self, g):
            self.device_group = g
            self.cpu_group = g

        def cpu_all_reduce_(self, x):
            dist.all_reduce(x, group=self.cpu_group)

    ep_pg = _PG(ep_group)
    eplb_pg = _PG(eplb_group)
    torch.Event = torch.cpu.Event
    eplb_state.get_ep_group = lambda: ep_pg
    eplb_state.get_eplb_group = lambda: eplb_pg
    eplb_state.all_reduce = lambda t, group: dist.all_reduce(t, group=group)
    async_worker.get_eplb_group = lambda: eplb_pg
    eplb_state.PIN_MEMORY = False
    resident_state.PIN_MEMORY = False

    parallel_cfg = Mock(
        eplb_config=Mock(
            policy="resident",
            window_size=40,
            step_interval=40,
            use_async=True,
            rebalance=True,
            log_balancedness=False,
            communicator="symm_mem" if packed else "gloo",
            migration_batching_enabled=False,
        ),
        enable_eplb=True,
        enable_fault_tolerance=False,
        tensor_parallel_size=1,
    )
    state = eplb_state.EplbState(parallel_cfg, torch.device("cpu"))
    state.is_async = True
    state.expert_rearrangement_step = 5
    state.expert_rearrangement_step_interval = 40
    state.should_record_tensor = torch.tensor(True)
    state._should_record_value = True

    inv, cnt = res.maps(old, active)
    ms = eplb_state.EplbModelState(
        physical_to_logical_map=old.clone(),
        physical_to_logical_map_buffer=old.clone(),
        logical_to_physical_map=inv.clone(),
        logical_replica_count=cnt.clone(),
        expert_load_pass=torch.zeros((4, 6), dtype=torch.int64),
        expert_load_pass_buffer=torch.zeros((4, 6), dtype=torch.int64),
        expert_load_window=torch.zeros((40, 4, 4), dtype=torch.int64),
        last_expert_load=torch.ones((4, 4), dtype=torch.int64),
        model_name="m2",
        model=model,
        expert_buffer=buf,
        rebalanced=True,
        eplb_stats=res.stats(torch.zeros(1, 4, 4, dtype=torch.int32), (6, 1, 1, 2)),
        device_index=-1,
        communicator=comm,
        resident=res,
        num_unpadded_tokens_tensors=[],
    )
    state.model_states = {"m2": ms}
    return state, ms, comm, old, active, ep_pg, eplb_pg


def _two_rank_cycle_worker(
    rank: int, init_method: str, shared_w, shared_s, gate, backend: str
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        ep_group = dist.new_group([0, 1], backend="gloo")
        eplb_group = dist.new_group([0, 1], backend="gloo")
        peer_bufs = [[shared_w[r], shared_s[r]] for r in range(2)]
        packed = backend == "packed"
        state, ms, comm, old, active, ep_pg, _ = _make_two_rank_fixture(
            rank, ep_group, eplb_group, peer_bufs, packed=packed
        )
        # 4 layers: layers 0+1 pack into range 0 (rank 0 uses 2+1=3 slots),
        # layers 2+3 pack into range 1 (valid primary map [3, 1, 0 | 2, 0, 1],
        # rank 0 uses 2+0=2 slots, layer 3 unchanged).
        new = old.clone()
        new[0, 0], new[0, 1] = 1, 0  # local swap on rank 0 (2 rows)
        new[1, 2] = 3  # remote copy from rank 1 to rank 0 spare (1 row -> cap=3 full)
        new[2] = torch.tensor([3, 1, 0, 2, 0, 1], dtype=torch.int64)
        new_active = active.clone()
        new_active[1, 2] = True
        new_active[2, 5] = True

        # Hold rank 1 AFTER staging completes and BEFORE publishing pending_result
        # so rank 0 deterministically hits a failed production readiness poll in
        # both packed and Gloo modes while staged and live tensors stay intact.
        held = False
        if rank == 1:
            hook_name = "prepare_range" if packed else "prepare"
            orig_prepare = getattr(ms.resident, hook_name)

            def _hold_after_stage(*a, **kw):
                nonlocal held
                if not held:
                    held = True
                    wait_deadline = time.monotonic() + 20
                    while int(gate[0].item()) == 0:
                        assert time.monotonic() < wait_deadline
                        time.sleep(0.005)
                return orig_prepare(*a, **kw)

            setattr(ms.resident, hook_name, _hold_after_stage)

        state.policy = Mock(
            rebalance_experts=lambda *a: torch.cat((new, new_active.to(new.dtype)), 1)
        )
        ptrs = (
            ms.physical_to_logical_map.data_ptr(),
            ms.logical_to_physical_map.data_ptr(),
            ms.logical_replica_count.data_ptr(),
            ms.model.moe_layers[1].eplb_state.split_route_cfg.data_ptr(),
        )
        committed_counts: list[int] = []
        failed_polls = 0

        with ThreadPoolExecutor(max_workers=1) as executor:
            work = executor.submit(
                async_worker._transfer_cycle, state, None, False, 0, eplb_group
            )
            try:
                ms.expert_load_pass[0, 0] = 11
                prev_committed = 0
                deadline = time.monotonic() + 30
                while ms.rebalanced:
                    assert time.monotonic() < deadline
                    if work.done():
                        work.result()
                    if rank == 0 and prev_committed == 0 and int(gate[0].item()) == 0:
                        # Wait until rank 0 staged and published range/layer 0 while
                        # rank 1 is held after staging and before publication.
                        while ms.pending_result is None and not work.done():
                            assert time.monotonic() < deadline
                            time.sleep(0.005)
                    pending_before = ms.pending_result
                    w0 = ms.model.expert_weights[0][0].clone()
                    s0 = ms.model.expert_weights[0][1].clone()
                    bw0 = ms.expert_buffer[0].clone()
                    bs0 = ms.expert_buffer[1].clone()
                    before_committed = ms.num_committed_layers
                    state.step()
                    if ms.num_committed_layers == before_committed:
                        failed_polls += 1
                        if (
                            rank == 0
                            and before_committed == 0
                            and pending_before is not None
                        ):
                            assert ms.pending_result is pending_before
                            assert torch.equal(ms.model.expert_weights[0][0], w0)
                            assert torch.equal(ms.model.expert_weights[0][1], s0)
                            assert torch.equal(ms.expert_buffer[0], bw0)
                            assert torch.equal(ms.expert_buffer[1], bs0)
                            gate[0] = 1
                        time.sleep(0.005)
                    else:
                        committed_counts.append(ms.num_committed_layers)
                        prev_committed = ms.num_committed_layers
                work.result(timeout=10)
            finally:
                gate[0] = 1
                state.async_worker_stop.set()

        # Verify all weights, scales, maps, split descriptors, pointers, and history.
        assert not ms.rebalanced and ms.num_committed_layers == 4
        assert state.expert_rearrangement_step == 0
        assert ms.expert_load_window[0, 0, 0].item() == 11
        for layer in range(4):
            exp = new[layer, rank * 3 : (rank + 1) * 3]
            assert torch.equal(ms.model.expert_weights[layer][0], exp)
            assert torch.equal(ms.model.expert_weights[layer][1], exp.byte() + 10)
        assert torch.equal(ms.resident.host_map, new)
        assert torch.equal(ms.resident.active_slot_mask, new_active)
        assert torch.equal(ms.physical_to_logical_map, new)
        exp_inv, exp_cnt = ms.resident.maps(new, new_active)
        assert torch.equal(ms.logical_to_physical_map, exp_inv)
        assert torch.equal(ms.logical_replica_count, exp_cnt)
        assert (
            ms.physical_to_logical_map.data_ptr(),
            ms.logical_to_physical_map.data_ptr(),
            ms.logical_replica_count.data_ptr(),
            ms.model.moe_layers[1].eplb_state.split_route_cfg.data_ptr(),
        ) == ptrs
        assert ms.model.moe_layers[1].eplb_state.split_route_cfg[3].item() == 1
        assert ms.model.moe_layers[2].eplb_state.split_route_cfg[1].item() == 1
        if rank == 0:
            assert failed_polls >= 1
        if packed:
            assert committed_counts == [2, 4]
            assert comm.barriers == 4 and comm.packed_calls == 2
        else:
            assert committed_counts == [1, 2, 3, 4]
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["packed", "gloo"])
def test_resident_two_rank_async_cycles(tmp_path, backend):
    shared_w = torch.zeros((2, 3), dtype=torch.int64).share_memory_()
    shared_s = torch.zeros((2, 3), dtype=torch.uint8).share_memory_()
    gate = torch.zeros(1, dtype=torch.int32).share_memory_()
    torch.multiprocessing.spawn(
        _two_rank_cycle_worker,
        args=(
            f"file://{tmp_path / f'cycle_{backend}'}",
            shared_w,
            shared_s,
            gate,
            backend,
        ),
        nprocs=2,
    )


def _packed_stop_worker(
    rank: int, init_method: str, shared_w, shared_s, mode: str
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        ep_group = dist.new_group([0, 1], backend="gloo")
        eplb_group = dist.new_group([0, 1], backend="gloo")
        peer_bufs = [[shared_w[r], shared_s[r]] for r in range(2)]
        state, ms, comm, old, active, _, eplb_pg = _make_two_rank_fixture(
            rank, ep_group, eplb_group, peer_bufs, packed=True
        )
        # Valid 2-range plan across 4 layers (range 0 = layers 0..1, range 1 = 2..3).
        new = old.clone()
        new[0, 0], new[0, 1] = 1, 0
        new[1, 2] = 3
        new[2] = torch.tensor([3, 1, 0, 2, 0, 1], dtype=torch.int64)
        packed_out = torch.cat((new, active.to(new.dtype)), dim=1)

        votes = 0
        orig_ar = dist.all_reduce

        def _counted_ar(tensor, group=None, **kw):
            nonlocal votes
            if group is eplb_group and tensor.numel() == 2:
                votes += 1
            return orig_ar(tensor, group=group, **kw)

        dist.all_reduce = _counted_ar

        state.policy = Mock(rebalance_experts=lambda *a: packed_out)
        if mode == "stop_before_vote":
            if rank == 1:
                state.async_worker_stop.set()
            async_worker._transfer_cycle(state, None, False, 0, eplb_group)
            assert votes == 1 and comm.barriers == 0
            assert not ms.rebalanced
        elif mode == "policy_error":

            def _fail(*a):
                if rank == 1:
                    raise EplbPolicyProcessError("boom")
                return packed_out

            state.policy = Mock(rebalance_experts=_fail)
            with pytest.raises(EplbPolicyProcessError):
                async_worker._transfer_cycle(state, None, False, 0, eplb_group)
            assert votes == 1 and comm.barriers == 0
        elif mode in ("stale_nonterminal", "stale_terminal"):
            orig_plan = resident_state.plan_packed_transfer
            calls = 0
            bump_on = 1 if mode == "stale_nonterminal" else 2

            def _bump(*a, **kw):
                nonlocal calls
                calls += 1
                plan = orig_plan(*a, **kw)
                if calls == bump_on:
                    state.ft_reset_epoch = 1
                return plan

            resident_state.plan_packed_transfer = _bump
            if mode == "stale_nonterminal":
                async_worker._transfer_cycle(state, None, False, 0, eplb_group)
                assert votes == 2 and comm.barriers == 2 and ms.pending_result is None
            else:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    work = executor.submit(
                        async_worker._transfer_cycle, state, None, False, 0, eplb_group
                    )
                    try:
                        _wait_pending(ms, work)
                        ms._move_to_workspace(rank)
                        work.result(timeout=10)
                    finally:
                        state.async_worker_stop.set()
                        pending = ms.pending_result
                        if pending is not None:
                            ms.pending_result = None
                            pending.consumed_event.record()
                assert votes == 2 and comm.barriers == 4 and ms.pending_result is None
        elif mode == "retired_group":
            state.ft_reset_epoch = 1
            other = dist.new_group([0, 1], backend="gloo")
            eplb_pg.cpu_group = other
            async_worker._transfer_cycle(state, None, False, 0, eplb_group)
            assert votes == 0 and comm.barriers == 0
        elif mode == "one_rank_malformed":
            bad_out = packed_out.clone()
            if rank == 1:
                bad_out[0, 0] = 99  # out-of-range logical ID on rank 1 alone
            state.policy = Mock(rebalance_experts=lambda *a: bad_out)
            with pytest.raises(EplbPolicyProcessError):
                async_worker._transfer_cycle(state, None, False, 0, eplb_group)
            assert votes == 1 and comm.barriers == 0
        elif mode == "pending_reset":
            with ThreadPoolExecutor(max_workers=1) as executor:
                work = executor.submit(
                    async_worker._transfer_cycle, state, None, False, 0, eplb_group
                )
                try:
                    pending = _wait_pending(ms, work)
                    state.ft_reset_epoch = 1
                    ms.pending_result = None
                    pending.consumed_event.record()
                    work.result(timeout=10)
                finally:
                    state.async_worker_stop.set()
                    pending = ms.pending_result
                    if pending is not None:
                        ms.pending_result = None
                        pending.consumed_event.record()
            assert votes == 2 and comm.barriers == 2 and ms.pending_result is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "mode",
    [
        "stop_before_vote",
        "policy_error",
        "stale_nonterminal",
        "stale_terminal",
        "retired_group",
        "one_rank_malformed",
        "pending_reset",
    ],
)
def test_packed_coordinated_stop(tmp_path, mode):
    shared_w = torch.zeros((2, 3), dtype=torch.int64).share_memory_()
    shared_s = torch.zeros((2, 3), dtype=torch.uint8).share_memory_()
    torch.multiprocessing.spawn(
        _packed_stop_worker,
        args=(f"file://{tmp_path / f'stop_{mode}'}", shared_w, shared_s, mode),
        nprocs=2,
    )
