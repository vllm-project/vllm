# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 SP decode MXFP8 kind "pre" (``gemm.sm107.prewait``: the vendored FlashInfer
sm_107 CuTe DSL block-scaled GEMM, PDL launch, weight k-blocks issued before
griddepcontrol.wait) on Rubin:

* kda_in at the D3-32 rows: bitwise equal to cuBLASLt ``_scaled_mm`` (stock's kind above
  16 rows: both sum K in order in FP32 with one BF16 rounding) and to the same kernel
  without PDL / prologue;
* a captured graph of back-to-back "pre" projections (PDL edges) replays bitwise;
* tactics the host cannot serve raise.

One GPU, well under a minute."""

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
    pre_tactic,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.sm107.prewait import (  # noqa: E402
    Mxfp8PreGemm,
)

DEVICE = torch.device("cuda", 0)
N, K = 12448, 7168  # kda_in per GPU (TP4)
ROWS = (128, 256, 384)
# config B / C768 decode rows (B49-64 x 8) served by "pre" since the small-items bundle (MX_TUNED 1-512:pre):
# the (256, 256) 2-CTA tactic, one wave; bitwise _scaled_mm like the rows above.
ROWS_B = (392, 424, 448, 456, 488, 504, 512)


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


def test_pre_bitwise_kda_in():
    torch.cuda.set_device(DEVICE)
    wq, sw = mx_weight(N, K, 1)
    proj = Mxfp8Projection((wq, sw), ROWS, family="t_pre", tactics=dict.fromkeys(ROWS, "pre"))
    for r in ROWS:
        x = torch.randn(r, K, device=DEVICE).bfloat16()
        xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
        out = torch.empty(r, N, device=DEVICE, dtype=torch.bfloat16)
        proj.run(x, out)
        assert torch.equal(out, scaled_mm(xq, xs, wq, sw)), r
        tactic, _, _ = pre_tactic(N, K, r)
        plain = Mxfp8PreGemm(N, K, r, tactic, use_pdl=False, prewait=0, device=DEVICE)
        again = torch.empty_like(out)
        plain(xq, xs, wq, sw, again)
        assert torch.equal(again, out), r


def test_pre_graph_chain():
    torch.cuda.set_device(DEVICE)
    weights = [mx_weight(N, K, s) for s in (2, 3)]
    rows = (128, 384)
    projs = [
        Mxfp8Projection(w, rows, family=f"t_pre_g{i}", tactics=dict.fromkeys(rows, "pre"))
        for i, w in enumerate(weights)
    ]
    for r in rows:
        x = torch.randn(r, K, device=DEVICE).bfloat16()
        q = projs[0].input.quantize(x)
        outs = [torch.empty(r, N, device=DEVICE, dtype=torch.bfloat16) for _ in projs]
        for p, o in zip(projs, outs):  # warm (compile) outside the capture
            p.run(q, o)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for p, o in zip(projs, outs):
                p.run(q, o)
        x.copy_(torch.randn_like(x, dtype=torch.float32).bfloat16())
        q = projs[0].input.quantize(x)
        g.replay()
        torch.cuda.synchronize()
        for (wq, sw), o in zip(weights, outs):
            assert torch.equal(o, scaled_mm(q.data, q.scale, wq, sw)), r


def test_pre_rejects():
    with pytest.raises(ValueError):
        Mxfp8PreGemm(N, K, 128, ((256, 96), (2, 1), True, 256), device=DEVICE)
    with pytest.raises(ValueError):
        Mxfp8PreGemm(N, 256, 128, ((128, 64), (1, 1), False, 128), prewait=8, device=DEVICE)


def test_pre_push_rejects_width():
    """The push epilogue stores rows at the receive slots' fixed pitch (WIDTH =
    7168) with raw addresses bounded by row only: any other N, an N that tile
    N does not divide, or swap_ab must refuse at build; the deployed o_proj
    pre_push tactics still build."""
    o_n, o_k = 7168, 3072
    torch.zeros(1, device=DEVICE)  # a current CUDA context before the host-side compile
    with pytest.raises(ValueError, match="receive row width"):
        Mxfp8PreGemm(3072, o_k, 128, ((128, 128), (1, 1), False, 128), push=3, device=DEVICE)
    with pytest.raises(ValueError, match="receive row width"):
        Mxfp8PreGemm(o_n, o_k, 128, ((128, 96), (1, 1), False, 128), push=3, device=DEVICE)
    for rows in (32, 128, 256):
        tactic, prewait, stages = pre_tactic(o_n, o_k, rows)
        Mxfp8PreGemm(
            o_n, o_k, rows, tactic, prewait=prewait, max_stages=stages, push=3,
            device=DEVICE,
        )  # fmt: skip


def test_pre_bitwise_kda_in_config_b_rows():
    """kda_in 385-512 (small-items bundle): the served kind is "pre" and it is bitwise _scaled_mm (the kind it
    replaced) and the no-PDL kernel at every small-batch deployment row, on two weight seeds."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.mxfp8 import mxfp8_tactics

    torch.cuda.set_device(DEVICE)
    tactics = mxfp8_tactics(N, K, (384, 385, 512, 513))
    assert tactics[385] == "pre" and tactics[512] == "pre" and tactics[513] == "pre", tactics
    for seed in (11, 12):
        wq, sw = mx_weight(N, K, seed)
        proj = Mxfp8Projection((wq, sw), ROWS_B, family=f"t_pre_b{seed}", tactics=dict.fromkeys(ROWS_B, "pre"))
        for r in ROWS_B:
            x = torch.randn(r, K, device=DEVICE).bfloat16()
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            out = torch.empty(r, N, device=DEVICE, dtype=torch.bfloat16)
            proj.run(x, out)
            assert torch.isfinite(out).all(), r
            assert torch.equal(out, scaled_mm(xq, xs, wq, sw)), (seed, r)
            tactic, _, _ = pre_tactic(N, K, r)
            assert tactic == ((256, 256), (2, 1), False, 256), (r, tactic)
            plain = Mxfp8PreGemm(N, K, r, tactic, use_pdl=False, prewait=0, device=DEVICE)
            again = torch.empty_like(out)
            plain(xq, xs, wq, sw, again)
            assert torch.equal(again, out), (seed, r)



# kda_in 513-768: the pair-N tile (two N192 token sub-tiles over one weight pass); every row 513-768
# in steps of 8 (B65-B96) plus non-multiples and the partial / all-out-of-bounds second sub-tile (513, 577, 767)
ROWS_PAIR = tuple(range(520, 769, 8)) + (513, 577, 767)


def test_pre_bitwise_kda_in_pair_rows():
    """kda_in 513-768: the served kind is "pre" on the pair-N tactic, bitwise _scaled_mm (the kind it replaced)
    and the no-PDL kernel at every row, finite, on two weight seeds; 769 stays scaled_mm."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.mxfp8 import mxfp8_tactics

    torch.cuda.set_device(DEVICE)
    tactics = mxfp8_tactics(N, K, (512, 513, 768, 769))
    assert tactics[513] == "pre" and tactics[768] == "pre" and tactics[769] == "scaled_mm", tactics
    for seed in (21, 22):
        wq, sw = mx_weight(N, K, seed)
        proj = Mxfp8Projection((wq, sw), ROWS_PAIR, family=f"t_pre_p{seed}", tactics=dict.fromkeys(ROWS_PAIR, "pre"))
        for r in ROWS_PAIR:
            x = torch.randn(r, K, device=DEVICE).bfloat16()
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            out = torch.full((r, N), float("nan"), device=DEVICE, dtype=torch.bfloat16)
            proj.run(x, out)
            assert torch.isfinite(out).all(), r
            assert torch.equal(out, scaled_mm(xq, xs, wq, sw)), (seed, r)
            tactic, _, _ = pre_tactic(N, K, r)
            assert tactic == ((256, 384), (2, 1), True, 256), (r, tactic)
            if seed == 21 and r in (520, 577, 768):
                plain = Mxfp8PreGemm(N, K, r, tactic, use_pdl=False, prewait=0, device=DEVICE)
                again = torch.empty_like(out)
                plain(xq, xs, wq, sw, again)
                assert torch.equal(again, out), (seed, r)

def test_pre_bitwise_oproj_high_rows():
    """KDA o_proj 769-896 (high-B decode): the served kind is "pre" on the 1-CTA (128, 256) tile,
    bitwise _scaled_mm (the kind dev served there) and the no-PDL kernel at every row 769-896 (partial 128-row
    tiles included), two weight seeds; 897 stays scaled_mm. Rows via K31_PRE_OROWS (comma list) to shorten."""
    import os

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.mxfp8 import mxfp8_tactics

    torch.cuda.set_device(DEVICE)
    o_n, o_k = 7168, 3072
    env = os.environ.get("K31_PRE_OROWS")
    rows = [int(r) for r in env.split(",")] if env else list(range(769, 897))
    tactics = mxfp8_tactics(o_n, o_k, (768, 769, 896, 897))
    assert tactics[769] == "pre" and tactics[896] == "pre" and tactics[897] == "scaled_mm", tactics
    for seed in (21, 22):
        wq, sw = mx_weight(o_n, o_k, seed)
        proj = Mxfp8Projection((wq, sw), rows, family=f"t_pre_o{seed}", tactics=dict.fromkeys(rows, "pre"))
        for r in rows:
            x = torch.randn(r, o_k, device=DEVICE).bfloat16()
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            out = torch.empty(r, o_n, device=DEVICE, dtype=torch.bfloat16)
            proj.run(x, out)
            assert torch.isfinite(out).all(), r
            assert torch.equal(out, scaled_mm(xq, xs, wq, sw)), (seed, r)
            tactic, _, _ = pre_tactic(o_n, o_k, r)
            assert tactic == ((128, 256), (1, 1), False, 128), (r, tactic)
            plain = Mxfp8PreGemm(o_n, o_k, r, tactic, use_pdl=False, prewait=0, device=DEVICE)
            again = torch.empty_like(out)
            plain(xq, xs, wq, sw, again)
            assert torch.equal(again, out), (seed, r)
        print(f"OROWS seed {seed}: {len(rows)} rows bitwise scaled_mm", flush=True)
