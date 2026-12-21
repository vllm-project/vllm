# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 nvjet cuBLASLt pins (``VLLM_K31_NVJET1_PINS=1``): ``DecodeProjection`` runs the 385-416-row band of the DSA
projections (dsa_in 5344 x 7168, all-head q_b 18432 x 1536, dsa_o 7168 x 3072, wq_b 4096 x 1536) on the pinned
cuBLASLt algorithm, bitwise equal to torch.mm (split-K 1), on another nvjet kernel than the heuristic's (the
discriminator); knob off pins nothing new. One GPU, seconds."""

import importlib
import os

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("needs a Rubin GPU (compute capability 10.7)", allow_module_level=True)

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import ltpin  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.decode import (  # noqa: E402
    DecodeProjection,
)

DEVICE = torch.device("cuda", 0)
SHAPES = {"dsa_in": (5344, 7168), "q_b_all": (18432, 1536), "dsa_o": (7168, 3072), "wq_b": (4096, 1536)}


def _reload(on):
    os.environ["VLLM_K31_NVJET1_PINS"] = "1" if on else "0"
    return importlib.reload(ltpin)


def _kernels(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})


@pytest.fixture(scope="module", autouse=True)
def _restore():
    yield
    _reload(False)


@pytest.mark.parametrize("name", list(SHAPES))
def test_nvjet1_rows_bitwise_and_fire(name):
    torch.cuda.set_device(DEVICE)
    mod = _reload(True)
    n, k = SHAPES[name]
    pinned = sorted(r for (s, r) in mod.NVJET1_PINS if s == name)
    assert pinned and all((name, r) in mod.DECODE_PIN_ROWS for r in pinned)
    rows = tuple(pinned) + (384,)
    for seed in (1, 2):
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        w = (torch.randn(n, k, device=DEVICE, generator=g) * 0.02).bfloat16()
        proj = DecodeProjection(w, rows, {r: ("cublas", None) for r in rows}, family=f"nvjet1_{name}")
        assert proj.pin is not None and set(pinned) <= set(proj.pin.plans), proj.pin
        for r in rows:
            x = torch.randn(r, k, device=DEVICE, generator=g).bfloat16()
            out = torch.empty(r, n, device=DEVICE, dtype=torch.bfloat16)
            got = _kernels(lambda: proj.run(x, out))
            want = torch.mm(x, w.t())
            stock = _kernels(lambda: torch.mm(x, w.t()))
            assert torch.isfinite(out).all(), (name, r)
            assert torch.equal(out, want), (name, seed, r)
            if r in pinned:  # FIRES: the pinned kernel is not the heuristic's
                print(f"FIRES {name} rows={r} pin={got} stock={stock}")
                assert got != stock, (name, r, got)
        r = pinned[0]
        x = torch.randn(r, k, device=DEVICE, generator=g).bfloat16()
        out = torch.empty(r, n, device=DEVICE, dtype=torch.bfloat16)
        proj.run(x, out)
        eager = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            proj.run(x, out)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager), name


def test_knob_off_pins_nothing_new():
    mod = _reload(False)
    assert not any(key in mod.DECODE_PIN_ROWS for key in mod.NVJET1_PINS)
    assert not any(key in mod.PINS for key in mod.NVJET1_PINS)
    assert (18432, 1536, "bf16", False, False) not in mod.SHAPES


def test_knob_subset():
    os.environ["VLLM_K31_NVJET1_PINS"] = "dsa_in,dsa_o,wq_b"
    mod = importlib.reload(ltpin)
    on = {key for key in mod.NVJET1_PINS if key in mod.DECODE_PIN_ROWS}
    assert {n for n, _ in on} == {"dsa_in", "dsa_o", "wq_b"}
    assert (18432, 1536, "bf16", False, False) not in mod.SHAPES
