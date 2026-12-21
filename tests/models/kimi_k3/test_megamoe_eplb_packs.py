# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB die-half packs for the Kimi K3.1 Rubin MegaMoE (pre-flight fixes):

* the pack count is agreed across the EP group (MIN over the EP cpu group, once),
  so no rank hands the policy a different pack count / computes a different map;
* the model's pack count is keyed on die streaming (a non-dedup bucket with
  ``die_sm_mask32``), not on whether the weights were homed die-locally.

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


def _worker(rank, world, init_file, local_packs, out):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        group = SimpleNamespace(cpu_group=dist.group.WORLD, device_group=dist.group.WORLD)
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
    group = SimpleNamespace(cpu_group=None, device_group=SimpleNamespace(size=lambda: 1))
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: group)
    assert _agree_packs_per_gpu(SimpleNamespace(eplb_packs_per_rank=2)) == 2
    assert _agree_packs_per_gpu(SimpleNamespace()) == 1


@pytest.mark.parametrize(
    "packs,replicas,gpus,nodes,expect",
    [
        (2, 896, 32, 8, 2),  # EP32 P-B: 28 slots/GPU, 14 per die
        (2, 896, 16, 4, 2),
        (2, 900, 32, 8, 1),  # slots do not split into die halves
        (2, 896, 4, 1, 2),
        (1, 896, 32, 8, 1),
        (0, 896, 32, 8, 1),
    ],
)
def test_policy_packs_deterministic(packs, replicas, gpus, nodes, expect):
    assert _policy_packs_per_gpu(packs, replicas, gpus, nodes) == expect


def _bucket(mask, variant="genphase"):
    return SimpleNamespace(die_sm_mask32=mask, variant=variant)


def test_die_streams_keys_on_bucket_mask_not_placement():
    from vllm.models.kimi_k3.nvidia.megamoe_rubin.config import DEDUP_VARIANTS
    from vllm.models.kimi_k3.nvidia.megamoe_rubin.experts import KimiK3MegaMoEExperts

    die_streams = KimiK3MegaMoEExperts.die_streams.fget
    dedup = next(iter(DEDUP_VARIANTS))
    mask = (0xFFFF,) * 8
    # Die-split kernel, weights NOT homed die-locally (did not fit): still 2 packs.
    layer = SimpleNamespace(buckets=(_bucket(mask),), die_local_placed=False)
    assert die_streams(layer)
    # Homed die-locally but no die-split bucket: whole-GPU balancing.
    layer = SimpleNamespace(buckets=(_bucket(None),), die_local_placed=True)
    assert not die_streams(layer)
    # A dedup (prefill) bucket's mask does not count.
    layer = SimpleNamespace(buckets=(_bucket(mask, dedup),), die_local_placed=False)
    assert not die_streams(layer)


def test_model_packs_per_rank_from_die_streams():
    from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM

    packs = KimiLinearForCausalLM.eplb_packs_per_rank.fget
    on, off = SimpleNamespace(die_streams=True), SimpleNamespace(die_streams=False)
    assert packs(SimpleNamespace(moe_layers=[on, on])) == 2
    assert packs(SimpleNamespace(moe_layers=[on, off])) == 1
    assert packs(SimpleNamespace(moe_layers=[])) == 1


def test_eplb_first_step_config():
    from vllm.config.parallel import EPLBConfig

    assert EPLBConfig().first_step is None
    c = EPLBConfig(step_interval=16000, first_step=1600)
    assert (c.step_interval, c.first_step) == (16000, 1600)
    with pytest.raises(Exception):
        EPLBConfig(first_step=0)
