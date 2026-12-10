# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 SP decode KDA o_proj at 769-896 rows (high-B decode, B97-B112 at q8):
the MXFP8 kind "pre" on the 1-CTA (128, 256) tile (7 M tiles x 28 = 196 CTAs, one
tile each, so the SP o-projection keeps its push epilogue) on Rubin.

* the served kind is "pre" at 17-896 rows and scaled_mm from 897;
* at every row 769-896 (partial 128-row tiles included): finite, bitwise equal to
  cuBLASLt ``_scaled_mm`` (the kind it replaced) on two weight seeds, and to the same
  kernel without PDL / prologue.

One GPU."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 7):
    pytest.skip("needs an sm_107 (Rubin) GPU", allow_module_level=True)

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (  # noqa: E402
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.mxfp8 import (  # noqa: E402
    Mxfp8Projection,
    mxfp8_tactics,
    pre_tactic,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.sm107.prewait import (  # noqa: E402
    Mxfp8PreGemm,
)

DEVICE = torch.device("cuda", 0)
N, K = 7168, 3072  # KDA o_proj per GPU (TP4)
TILE = ((128, 256), (1, 1), False, 128)
ROWS = tuple(range(769, 897))


def mx_weight(n, k, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    w = (torch.randn(n, k, device=DEVICE, generator=g) * 0.02).bfloat16()
    wq, ws = mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=False)
    ws = ws.view(torch.uint8).reshape(n, k // 32)
    return wq.contiguous(), swizzle_mxfp8_scale(ws, M=n, K=k).contiguous()


def scaled_mm(xq, xs, wq, sw):
    return torch._scaled_mm(
        xq, wq.t(), scale_a=xs.view(torch.float8_e8m0fnu),
        scale_b=sw.view(torch.float8_e8m0fnu), out_dtype=torch.bfloat16,
    )  # fmt: skip


def test_oproj_served_rows():
    tactics = mxfp8_tactics(N, K, (768, 769, 896, 897))
    assert tactics[768] == "pre" and tactics[769] == "pre", tactics
    assert tactics[896] == "pre" and tactics[897] == "scaled_mm", tactics
    for r in (769, 840, 896):
        assert pre_tactic(N, K, r)[0] == TILE, r
    assert pre_tactic(N, K, 897) is None


def test_oproj_pre_bitwise_high_rows():
    torch.accelerator.set_device_index(DEVICE.index)
    for seed in (21, 22):
        wq, sw = mx_weight(N, K, seed)
        proj = Mxfp8Projection(
            (wq, sw), ROWS, family=f"t_oproj_pre{seed}",
            tactics=dict.fromkeys(ROWS, "pre"),
        )  # fmt: skip
        for r in ROWS:
            x = torch.randn(r, K, device=DEVICE).bfloat16()
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            out = torch.full((r, N), float("nan"), device=DEVICE, dtype=torch.bfloat16)
            proj.run(x, out)
            assert torch.isfinite(out).all(), r
            assert torch.equal(out, scaled_mm(xq, xs, wq, sw)), (seed, r)
            tactic, _, _ = pre_tactic(N, K, r)
            assert tactic == TILE, (r, tactic)
            plain = Mxfp8PreGemm(N, K, r, tactic, use_pdl=False, prewait=0, device=DEVICE)
            again = torch.empty_like(out)
            plain(xq, xs, wq, sw, again)
            assert torch.equal(again, out), (seed, r)
