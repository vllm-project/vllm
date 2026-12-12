# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Kimi K3 SP decode, KdaWide writing the online-MXFP8 o_proj's input itself
(`mx_out`; `cutedsl.kda.sp.MX_KINDS`): its E4M3 bytes and F8_128x4 scales equal
`ops.mxfp8_act.quantize` of its own BF16 output (the standalone kernel it replaces)
bit for bit, and its BF16 output equals the plain KdaWide's, over folding steps, eager
and in a CUDA graph, at q4 and q8 (config A: q8, 3-17 requests per DP rank), with a
padded request (checkpoint slot 0: zero rows) in the batch. One Rubin GPU."""

import sys

import pytest
import torch

from tests.models.kimi_k3.nvidia.specialized_decode import test_specialized_decode_sp_kda_flow_gpu as flowt
from tests.models.kimi_k3.nvidia.specialized_decode import test_specialized_decode_sp_kda_gpu as kda
from tests.models.kimi_k3.nvidia.specialized_decode.test_specialized_decode_sp_recoverssm_gpu import (
    accepted_counts,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import sp

# ops.mxfp8_act (the reference quantizer) arrives with the specialized prefill
pytest.importorskip("vllm.models.kimi_k3.nvidia.ops.mxfp8_act")


@pytest.fixture
def verify_length(monkeypatch, request):
    q = request.param
    for module in (kda, flowt, sys.modules[__name__]):
        if hasattr(module, "Q"):
            monkeypatch.setattr(module, "Q", q)
    return q


@pytest.fixture
def conv32(monkeypatch):
    """FP32 conv window (the served --mamba-cache-dtype float32)."""
    real = kda.caches

    def caches(slots, seed=1):
        conv, state = real(slots, seed)
        return conv.float(), state

    monkeypatch.setattr(kda, "caches", caches)
    return True


@pytest.mark.parametrize("pad", [False, True], ids=["full", "pad"])
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("n", [3, 8, 12, 17])
@pytest.mark.parametrize("verify_length", [4, 8], indirect=True, ids=lambda q: f"q{q}")
def test_wide_mxfp8_output_is_the_quantized_bf16_output(verify_length, n, graph, pad, conv32):
    from vllm.models.kimi_k3.nvidia.ops import mxfp8_act
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.mxfp8 import (
        Mxfp8Input,
    )

    q = verify_length
    assert "wide" in sp.MX_KINDS
    sp.executable.cache_clear()
    rows, slots = q * n, 2 * n + 2
    plain, mx = kda.layer(), kda.layer()  # the same weights, their own records
    plain.deferred_recoverssm = mx.deferred_recoverssm = True
    kv = kda.caches(slots)
    mx_kv = tuple(t.clone() for t in kv)
    _, metadata = kda.step(n, slots)
    if pad:  # one padded request: checkpoint slot 0 -> the core's zero-row branch
        metadata.spec_state_indices_tensor[1] = 0
    record_rows = torch.randperm(kda.MAX_REQS, generator=torch.Generator().manual_seed(5))
    record_rows = record_rows[:n].to(torch.int32).to(kda.DEVICE)
    pending = torch.zeros(kda.MAX_REQS, dtype=torch.int32, device=kda.DEVICE)
    deferred = kda.Module(
        **vars(metadata),
        recoverssm_deferred=kda.Module(record_rows=record_rows, pending=pending, flush=None),
    )
    core = flowt.core_of("wide", plain, rows, "deferred", kv)
    mx_core = flowt.core_of("wide", mx, rows, "deferred", mx_kv, mx_out=True)
    assert mx_core.writes_mxfp8(rows) and not core.writes_mxfp8(rows)
    projected = torch.empty(rows, kda.PITCH, dtype=torch.bfloat16, device=kda.DEVICE)
    out = torch.empty(rows, kda.DIM, dtype=torch.bfloat16, device=kda.DEVICE)
    got = Mxfp8Input(rows, kda.DIM, kda.DEVICE).view(rows)
    want = Mxfp8Input(rows, kda.DIM, kda.DEVICE).view(rows)
    got.scale.zero_()  # (scales of the last tile's rows past R are left as they are)
    want.scale.zero_()
    caches, mx_caches = list(kv), list(mx_kv)

    def verify():
        core.run(projected, out, caches=caches, metadata=deferred)
        mx_core.run(projected, got, caches=mx_caches, metadata=deferred)

    replay = None
    if graph:
        scratch, mx_scratch = [t.clone() for t in kv], [t.clone() for t in mx_kv]
        core.run(projected, out, caches=scratch, metadata=deferred)
        mx_core.run(projected, got, caches=mx_scratch, metadata=deferred)
        torch.cuda.synchronize()
        replay = torch.cuda.CUDAGraph()
        # thread_local: in "global" mode another thread's CUDA call intermittently
        # invalidates this capture (the plain-KdaWide control fails the
        # same way, 1/48; thread_local 48/48), unrelated to the kernels under test.
        with kda.no_gc(), torch.cuda.graph(replay, capture_error_mode="thread_local"):
            verify()

    for step in range(3):
        projected.copy_(kda.step(n, slots, seed=200 + step)[0])
        if replay is not None:
            replay.replay()
        else:
            verify()
        mxfp8_act.quantize(out, out=want)
        torch.cuda.synchronize()
        where = f"q{q} n{n} step {step}"
        assert out.abs().amax() > 0, where
        assert torch.isfinite(out.float()).all(), where
        staged = mx_core.staged[:rows]
        kda.assert_bitwise(f"{where} BF16 output mx vs plain", staged, out)
        if pad:
            assert not out[q : 2 * q].any(), f"{where}: padded rows not zero"
        for name, a, b in (("E4M3", got.data, want.data), ("scales", got.scale, want.scale)):
            diff = a.view(torch.uint8) != b.view(torch.uint8)
            assert not diff.any(), f"{where} {name}: {int(diff.sum())} differ"
        pending.zero_()
        pending[record_rows.long()] = accepted_counts(n, step)
    sp.executable.cache_clear()
