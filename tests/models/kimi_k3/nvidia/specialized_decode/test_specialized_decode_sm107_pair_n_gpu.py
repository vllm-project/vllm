# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 SP decode kda_in at 513-768 rows (``gemm.sm107.pair_n``): the MXFP8 kind
"pre" on the pair-N tactic (the swap_ab 2-CTA (256, 192) tile with two N192 token
sub-tiles per cluster over one weight pass) on Rubin.

* the served kind is "pre" at 1-768 rows and scaled_mm from 769;
* at every row 513-768 in steps of 8 (B65-B96 q8) plus non-multiples and the partial /
  all-out-of-bounds second sub-tile (513, 577, 767): finite, bitwise equal to cuBLASLt
  ``_scaled_mm`` (the kind it replaced: same per-output K order as the N192 tile) on
  two weight seeds, and to the same kernel without PDL / prologue;
* a pair-N tactic on any other tile, cluster or option set is refused at build.

One GPU, about a minute."""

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
N, K = 12448, 7168  # kda_in per GPU (TP4)
PAIR = ((256, 384), (2, 1), True, 256)
ROWS_PAIR = tuple(range(520, 769, 8)) + (513, 577, 767)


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


def test_pair_n_served_rows():
    tactics = mxfp8_tactics(N, K, (512, 513, 768, 769))
    assert tactics[512] == "pre" and tactics[513] == "pre", tactics
    assert tactics[768] == "pre" and tactics[769] == "scaled_mm", tactics
    for r in (513, 640, 768):
        assert pre_tactic(N, K, r)[0] == PAIR, r


def test_pair_n_bitwise_kda_in_rows():
    torch.accelerator.set_device_index(DEVICE.index)
    for seed in (21, 22):
        wq, sw = mx_weight(N, K, seed)
        proj = Mxfp8Projection(
            (wq, sw), ROWS_PAIR, family=f"t_pair_n{seed}",
            tactics=dict.fromkeys(ROWS_PAIR, "pre"),
        )  # fmt: skip
        for r in ROWS_PAIR:
            x = torch.randn(r, K, device=DEVICE).bfloat16()
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            out = torch.full((r, N), float("nan"), device=DEVICE, dtype=torch.bfloat16)
            proj.run(x, out)
            assert torch.isfinite(out).all(), r
            assert torch.equal(out, scaled_mm(xq, xs, wq, sw)), (seed, r)
            tactic, _, _ = pre_tactic(N, K, r)
            assert tactic == PAIR, (r, tactic)
            if seed == 21 and r in (520, 577, 768):
                plain = Mxfp8PreGemm(
                    N, K, r, tactic, use_pdl=False, prewait=0, device=DEVICE
                )
                again = torch.empty_like(out)
                plain(xq, xs, wq, sw, again)
                assert torch.equal(again, out), (seed, r)


def test_pair_n_rejects():
    torch.zeros(1, device=DEVICE)  # a current CUDA context before the host compile
    with pytest.raises(ValueError, match="pair-N"):
        Mxfp8PreGemm(N, K, 640, ((256, 384), (2, 1), False, 256), device=DEVICE)
    with pytest.raises(ValueError, match="pair-N"):
        Mxfp8PreGemm(N, K, 640, ((256, 384), (1, 1), True, 256), device=DEVICE)
