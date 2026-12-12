# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""KdaFlow phase split at q8 above 3 x SMs items: the prep grid
stays one resident wave (3 x SMs CTAs, `flow.KdaFlow.prep_grid`) and its CTAs loop over
the items, so the split serves up to `flow.SPLIT_ITEMS_PER_SM` x SMs items (B27-70 at
24 heads / 212 SMs). The split runs the fused
path's operations in the same order, so over folding verify steps (deferred records,
partial acceptance) the split core equals the fused core bit for bit: conv windows,
checkpoints, records and outputs, eager and captured. One Rubin GPU; run each case in its
own process (a launch failure is sticky)."""

import sys

import pytest
import torch

from tests.models.kimi_k3.nvidia.specialized_decode import test_specialized_decode_sp_kda_gpu as kda
from tests.models.kimi_k3.nvidia.specialized_decode.test_specialized_decode_sp_kda_flow_gpu import core_of
from tests.models.kimi_k3.nvidia.specialized_decode.test_specialized_decode_sp_recoverssm_gpu import accepted_counts
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import flow, sp

STEPS = 4
Q = 8


@pytest.fixture
def q8(monkeypatch):
    for module in (kda, sys.modules[__name__]):
        monkeypatch.setattr(module, "Q", Q)
    return Q


def test_prep_wave_by_conv_dtype():
    """Prep CTAs resident per SM follow shared memory: q8 prep is 69,760 B with a BF16
    conv window (3 per SM) and 77,440 B with the served FP32 window (2 per SM: 3 x
    (77,440 + 1 KB reserve) > 228 KB); the grid is that many x SMs (one wave)."""
    window = Q + 2
    assert flow.prep_shared_bytes(Q, window, 2) == 69760
    assert flow.prep_shared_bytes(Q, window, 4) == 77440
    assert flow.prep_resident(Q, window, 2) == 3
    assert flow.prep_resident(Q, window, 4) == 2
    for size in (2, 4):
        r = flow.prep_resident(Q, window, size)
        assert r * (flow.prep_shared_bytes(Q, window, size) + flow.CTA_RESERVED_BYTES) <= 228 * 1024


def test_split_rule_per_shape():
    """Shipped dispatch (guard): the split serves q8 up to
    SPLIT_ITEMS_PER_SM = 3 x SMs items (636 at 212 SMs: B26, as v4.4); the prep grid is one
    resident wave (items above it loop). The kernel cases below force the bound to 8."""
    assert flow.SPLIT_ITEMS_PER_SM == 3 and flow.PREP_CTAS_PER_SM == 3
    # Plus the mid band B27-40 (ABBA gain), fused above B40.
    assert flow.split_items_max(212) == 960
    assert flow.split_for(8, 24 * 26, 212) and flow.split_for(8, 24 * 27, 212)
    assert flow.split_for(8, 24 * 40, 212) and not flow.split_for(8, 24 * 41, 212)
    assert flow.prep_resident(8, 10, 4) * 212 < 24 * 26  # B18-26 FP32 now loops in one wave
    assert not flow.split_for(4, 24 * 27, 212)
    assert flow.split_words(8) * 4 * flow.split_items_max(212) < 40 << 20  # scratch below 40 MB


def _run(n, graph, smax, monkeypatch, conv32=False):
    """One core (fused for smax 0, split for smax 8) over STEPS folding verify steps
    from fixed inputs; returns per-step copies of every result. The split rule is a
    module global read at run time (scratch operand), so each core runs whole under
    its own rule."""
    monkeypatch.setattr(flow, "SPLIT_ITEMS_PER_SM", smax)
    rows, slots = Q * n, 2 * n + 2
    layer = kda.layer()  # same weights every call (seeded)
    layer.deferred_recoverssm = True
    kv = kda.caches(slots)
    if conv32:  # the served FP32 conv window (--mamba-cache-dtype float32)
        kv = (kv[0].float(), *kv[1:])
    _, metadata = kda.step(n, slots)
    record_rows = torch.randperm(kda.MAX_REQS, generator=torch.Generator().manual_seed(7))
    record_rows = record_rows[:n].to(torch.int32).to(kda.DEVICE)
    pending = torch.zeros(kda.MAX_REQS, dtype=torch.int32, device=kda.DEVICE)
    meta = kda.Module(**vars(metadata), recoverssm_deferred=kda.Module(
        record_rows=record_rows, pending=pending, flush=None))  # fmt: skip
    built = []
    real = flow.KdaFlow.__init__

    def spy(self, *args, **kwargs):
        real(self, *args, **kwargs)
        built.append((self.split, self.prep_ctas, self.prep_wave, self.conv_size))

    monkeypatch.setattr(flow.KdaFlow, "__init__", spy)
    sp.executable.cache_clear()
    core = core_of("flow", layer, rows, "deferred", kv)
    monkeypatch.setattr(flow.KdaFlow, "__init__", real)
    projected = torch.empty(rows, kda.PITCH, dtype=torch.bfloat16, device=kda.DEVICE)
    out = torch.empty(rows, kda.DIM, dtype=torch.bfloat16, device=kda.DEVICE)
    caches = list(kv)
    replay = None
    if graph:
        scratch = [t.clone() for t in caches]
        core.run(projected, out, caches=scratch, metadata=meta)
        torch.cuda.synchronize()
        replay = torch.cuda.CUDAGraph()
        # kda.no_gc: a GC inside the capture unloads dropped executables' modules (capture invalidated)
        with kda.no_gc(), torch.cuda.graph(replay, capture_error_mode="thread_local"):
            core.run(projected, out, caches=caches, metadata=meta)
    got = []
    index = record_rows.long()
    for step in range(STEPS):
        projected.copy_(kda.step(n, slots, seed=500 + step)[0])
        if replay is not None:
            replay.replay()
        else:
            core.run(projected, out, caches=caches, metadata=meta)
        torch.cuda.synchronize()
        rec = layer.recoverssm_records
        got.append([t.clone() for t in kv] + [out.clone(), rec.correction[index].clone(),
                                               rec.key_gate[index].clone()])  # fmt: skip
        pending.zero_()
        pending[index] = accepted_counts(n, step)
    del replay
    sp.executable.cache_clear()
    return built, got


@pytest.mark.parametrize("conv", ["bf16", "fp32"])
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("n", [12, 18, 20, 26, 27, 32, 33, 35, 36, 40, 48, 53, 56, 64, 70])
def test_split4_matches_fused(q8, n, graph, conv, monkeypatch):
    """Split (bound 8) vs fused (bound 0: never split) at every served decode batch
    B12-70, with the BF16 and the served FP32 conv window."""
    sms = torch.cuda.get_device_properties(kda.DEVICE).multi_processor_count
    conv32 = conv == "fp32"
    a_built, a = _run(n, graph, 0, monkeypatch, conv32)
    b_built, b = _run(n, graph, 8, monkeypatch, conv32)
    assert any(not x[0] for x in a_built), a_built
    split = [x for x in b_built if x[0]]
    resident = 2 if conv32 else 3
    assert split and all(x[1] == resident and x[2] == resident * sms
                         and x[3] == (4 if conv32 else 2) for x in split), b_built  # fmt: skip
    names = ["conv window", "state", "output", "correction", "key / gate"]
    for step, (x, y) in enumerate(zip(a, b)):
        assert torch.isfinite(x[2].float()).all(), step
        assert torch.isfinite(y[2].float()).all(), step
        for name, u, v in zip(names, x, y):
            kda.assert_bitwise(f"n {n} step {step} {name}", v, u)
