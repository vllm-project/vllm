# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Kimi K3.1 SP decode DSA projection pins: `DecodeProjection` runs the rows of
`ltpin.DECODE_PIN_ROWS` (dsa_in 5344 x 7168 and dsa_o 7168 x 3072 BF16 at 88/96, 392-416 and 424-448 rows) on the pinned
cuBLASLt algorithm when its tactic names a torch kind, bitwise equal to the torch kind it replaces (split-K 1, FP32
sum over K in order, one BF16 rounding); unpinned rows and residual calls keep the torch kind. One GPU, seconds."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("needs a Rubin GPU (compute capability 10.7)", allow_module_level=True)

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import ltpin  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.decode import (  # noqa: E402
    DecodeProjection,
)

DEVICE = torch.device("cuda", 0)
SHAPES = {"dsa_in": (5344, 7168), "dsa_o": (7168, 3072)}
PINNED = (88, 96, 416, 424, 432, 440, 448)  # 416: ltpin.NVJET1_PINS
OTHER = (80, 104, 384, 456)


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("kind", ["cublas", "lt"])
def test_pinned_rows_bitwise_torch(name, kind):
    torch.cuda.set_device(DEVICE)
    n, k = SHAPES[name]
    assert all((name, r) in ltpin.DECODE_PIN_ROWS for r in PINNED)
    rows = PINNED + OTHER
    for seed in (1, 2):
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        w = (torch.randn(n, k, device=DEVICE, generator=g) * 0.02).bfloat16()
        proj = DecodeProjection(w, rows, {r: (kind, None) for r in rows}, family=f"t_{name}")
        assert proj.pin is not None and sorted(proj.pin.plans) == list(PINNED), proj.pin
        for r in rows:
            x = torch.randn(r, k, device=DEVICE, generator=g).bfloat16()
            out = torch.empty(r, n, device=DEVICE, dtype=torch.bfloat16)
            proj.run(x, out)
            want = torch.mm(x, w.t())
            assert torch.isfinite(out).all(), (name, r)
            assert torch.equal(out, want), (name, kind, seed, r)
        # graph replay of a pinned row equals eager
        x = torch.randn(424, k, device=DEVICE, generator=g).bfloat16()
        out = torch.empty(424, n, device=DEVICE, dtype=torch.bfloat16)
        proj.run(x, out)
        eager = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            proj.run(x, out)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager), name
