# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Kimi K3] K31_PF_ATTNRES: the fused AttnRes + MXFP8 epilogue
(_C.kimi_k3_attn_res_mxfp8) is bitwise equal to the served pair
kimi_k3_attn_res -> mxfp8_e4m3_quantize(is_sf_swizzled_layout=True), for every
(num_blocks, delta, block write, BF16 store) variant, incl. the zeroed scale
bytes of the padding rows and CUDA-graph replay."""

import pytest
import torch

from vllm.platforms import current_platform

H = 7168


def _skip():
    if not torch.cuda.is_available() or not current_platform.is_device_capability_family(
        100
    ):
        pytest.skip("needs an SM100-family GPU")
    if not hasattr(torch.ops._C, "kimi_k3_attn_res_mxfp8"):
        pytest.skip("_C built without kimi_k3_attn_res_mxfp8")


def _inputs(m, slots=9, seed=5):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    prefix = (torch.randn(m, H, device=dev, generator=g) * 2).to(torch.bfloat16)
    delta = torch.randn(m, H, device=dev, generator=g).to(torch.bfloat16)
    blocks = (torch.randn(m, slots, H, device=dev, generator=g) * 3).to(torch.bfloat16)
    nw = (torch.rand(H, device=dev, generator=g) + 0.5).to(torch.bfloat16)
    qk = (torch.randn(H, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    onw = (torch.rand(H, device=dev, generator=g) + 0.5).to(torch.bfloat16)
    return prefix, delta, blocks, nw, qk, onw


def _variants():
    for nb in range(9):
        yield nb, True, -1
        yield nb, False, -1
        if nb < 8:
            yield nb, False, nb
            yield nb, True, nb


@pytest.mark.parametrize("m", [1, 37, 300, 1111, 2048, 8192])
def test_attn_res_mxfp8_bitwise(m):
    _skip()
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    prefix, delta, blocks0, nw, qk, onw = _inputs(m)
    padded = (m + 127) // 128 * 128
    bad = []
    for nb, use_delta, bw in _variants():
        d = delta if use_delta else None
        for wb in (False, True):
            pa, pb = prefix.clone(), prefix.clone()
            ba, bb = blocks0.clone(), blocks0.clone()
            ref = ops.kimi_k3_attn_res(pa, d, ba, nw, qk, onw, nb, bw, 1e-6, 1e-6)
            q0, s0 = mxfp8_e4m3_quantize(ref, is_sf_swizzled_layout=True)
            out = torch.full_like(prefix, 7.0) if wb else None
            q = torch.full((m, H), 0xAB, dtype=torch.uint8, device=prefix.device)
            sf = torch.full((padded * 224,), 0xFF, dtype=torch.uint8, device=prefix.device)
            torch.ops._C.kimi_k3_attn_res_mxfp8(
                pb, d, bb, nw, qk, onw, out, q, sf, nb, bw, 1e-6, 1e-6
            )
            ok = (
                torch.equal(q, q0.view(torch.uint8))
                and s0.numel() == sf.numel()
                and torch.equal(sf, s0.view(torch.uint8).reshape(-1))
                and torch.equal(pa.view(torch.int16), pb.view(torch.int16))
                and torch.equal(ba.view(torch.int16), bb.view(torch.int16))
                and (not wb or torch.equal(out.view(torch.int16), ref.view(torch.int16)))
            )
            if not ok:
                bad.append((nb, use_delta, bw, wb))
    assert not bad, f"M={m}: variants differ from the stock pair: {bad[:8]}"


def test_attn_res_mxfp8_graph_and_probe():
    _skip()
    from vllm.models.kimi_k3.nvidia.ops import k31_attnres_q as K

    m = 1111
    prefix, delta, blocks, nw, qk, onw = _inputs(m, slots=8)
    pe, be = prefix.clone(), blocks.clone()
    oe = K.attn_res_mxfp8(pe, delta, be, nw, qk, onw, 3, -1, 1e-6, 1e-6, True)
    pg, bg = prefix.clone(), blocks.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        K.attn_res_mxfp8(pg.clone(), delta, bg.clone(), nw, qk, onw, 3, -1, 1e-6, 1e-6, True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        og = K.attn_res_mxfp8(pg, delta, bg, nw, qk, onw, 3, -1, 1e-6, 1e-6, True)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(oe[0].view(torch.int16), og[0].view(torch.int16))
    assert torch.equal(oe[1].view(torch.uint8), og[1].view(torch.uint8))
    assert torch.equal(oe[2], og[2])
    assert torch.equal(pe.view(torch.int16), pg.view(torch.int16))
    dev = prefix.device
    assert K.ready(4, True, -1, False, 1e-6, 1e-6, dev)
    assert K.ready(2, False, -1, True, 1e-6, 1e-6, dev)
    assert K.ready(1, True, 1, False, 1e-6, 1e-6, dev)


@pytest.mark.parametrize("site,m", [(76, 6), (80, 96), (88, 112), (92, 128)])
@pytest.mark.parametrize("mx", [False, True])
def test_aux_snapshot_survives_prefix_reuse(site, m, mx):
    _skip()
    if (
        torch.cuda.get_device_capability() != (10, 3)
        or torch.cuda.get_device_properties(0).multi_processor_count != 152
    ):
        pytest.skip("needs GB300")
    from vllm import _custom_ops as ops

    p, d, blocks, rms, qk, norm = _inputs(m, slots=8)
    count = (site + 11) // 12
    expected = p + d
    ref = p.clone()
    args = (ref, d, blocks.clone(), rms, qk, norm, count, -1, 1e-6, 1e-6)
    if mx:
        _, out, sf = ops.kimi_k3_attn_res_mxfp8(*args, False)
    else:
        out = ops.kimi_k3_attn_res(*args)
        sf = p.new_empty(0, dtype=torch.uint8)

    saved = torch.empty_like(p)
    actual = torch.empty_like(out.view(torch.uint8) if mx else out)
    scales = torch.empty_like(sf)
    torch.ops._C.kimi_k3_attn_res_snapshot(
        p, d, blocks, rms, qk, norm, actual, scales, saved, site, count, mx, 1e-6, 1e-6
    )
    assert torch.equal(p.view(torch.int16), ref.view(torch.int16))
    p.zero_()
    assert torch.equal(saved.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(actual.view(torch.uint8), out.view(torch.uint8))
    assert torch.equal(scales, sf)
