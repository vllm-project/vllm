# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB balance packs (`EplbStats.packs_per_gpu`, the model's `eplb_packs_per_rank`):

* the pack count is agreed across the EP group (MIN over the EP cpu group, once), so
  no rank hands the policy a different pack count or computes a different map;
  models without `eplb_packs_per_rank` balance whole GPUs without a collective;
* the policy falls back to whole GPUs when the slots do not split into the packs;
* the default policy balances every pack (e.g. each die half of a GPU) as a rank.

CPU only (gloo, 2 processes), a few seconds."""

import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.eplb import eplb_state
from vllm.distributed.eplb.eplb_state import _agree_packs_per_gpu, _policy_packs_per_gpu
from vllm.distributed.eplb.policy import EplbStats
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy


def _worker(rank, world, init_file, local_packs, out):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        group = SimpleNamespace(
            cpu_group=dist.group.WORLD, device_group=dist.group.WORLD
        )
        eplb_state.get_ep_group = lambda: group  # this process only
        model = SimpleNamespace(eplb_packs_per_rank=local_packs[rank])
        out[rank] = _agree_packs_per_gpu(model)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "local_packs,expect",
    [((2, 2), 2), ((2, 1), 1), ((1, 2), 1), ((1, 1), 1), ((2, 0), 1)],
)
def test_agree_packs_min_over_ep(local_packs, expect):
    world = len(local_packs)
    with tempfile.TemporaryDirectory() as d:
        init_file = os.path.join(d, "init")
        out = mp.Manager().dict()
        mp.spawn(_worker, args=(world, init_file, local_packs, out), nprocs=world)
        assert [out[r] for r in range(world)] == [expect] * world


def test_agree_packs_single_rank_no_collective(monkeypatch):
    group = SimpleNamespace(
        cpu_group=None, device_group=SimpleNamespace(size=lambda: 1)
    )
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: group)
    assert _agree_packs_per_gpu(SimpleNamespace(eplb_packs_per_rank=2)) == 2


def test_models_without_packs_skip_the_collective(monkeypatch):
    def no_group():
        raise AssertionError("no collective for models without packs")

    monkeypatch.setattr(eplb_state, "get_ep_group", no_group)
    assert _agree_packs_per_gpu(SimpleNamespace()) == 1


@pytest.mark.parametrize(
    "packs,replicas,gpus,nodes,expect",
    [
        (2, 896, 32, 8, 2),  # EP32: 28 slots per GPU, 14 per die
        (2, 896, 16, 4, 2),
        (2, 900, 32, 8, 1),  # the slots do not split into die halves
        (2, 896, 4, 1, 2),
        (1, 896, 32, 8, 1),
        (0, 896, 32, 8, 1),
    ],
)
def test_policy_packs_deterministic(packs, replicas, gpus, nodes, expect):
    assert _policy_packs_per_gpu(packs, replicas, gpus, nodes) == expect


def _pack_loads(phy2log, load, ranks):
    """Per-rank (pack) load of a placement: each replica takes an equal share."""
    counts = torch.bincount(phy2log, minlength=load.shape[0]).float()
    per_slot = load[phy2log] / counts[phy2log]
    return per_slot.view(ranks, -1).sum(1)


def test_default_policy_balances_packs():
    """With two packs per GPU the default policy balances every half-GPU slot group:
    a fresh placement packs the four halves (LPT: the hottest expert's half holds it
    and the coldest one)."""
    gpus, slots = 2, 8  # 4 slots per GPU, 2 per die half
    load = torch.tensor([[64.0, 32, 16, 8, 4, 2, 1, 1]])
    # Each GPU's hot experts sit in its first half.
    old = torch.tensor([[0, 3, 4, 7, 1, 2, 5, 6]])
    stats = EplbStats(load, slots, 1, 1, gpus, packs_per_gpu=2)
    packed = DefaultEplbPolicy().rebalance_experts(stats, old)
    assert sorted(packed[0].tolist()) == list(range(slots))
    half = _pack_loads(packed[0], load[0], 2 * gpus)
    assert half.max() <= _pack_loads(old[0], load[0], 2 * gpus).max()
    assert sorted(half.tolist()) == [12.0, 18.0, 33.0, 65.0]
