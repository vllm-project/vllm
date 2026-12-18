# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's low-row experts (CuTe on SM100, Triton on SM90) against dense FP32
experts on the same FP8 weights, scales and FP8 input rows."""

import pytest
import torch

from vllm.platforms import current_platform

E, H = 16, 2048
SM100 = current_platform.is_cuda() and current_platform.is_device_capability_family(100)


def _pow2_ceil(s):
    return torch.exp2(torch.ceil(torch.log2(s)))


def _block_quantize(w):
    """[E, N, K] -> E4M3 and power-of-two FP32 scales [E, N / 128, K / 128]."""
    e, n, k = w.shape
    b = w.view(e, n // 128, 128, k // 128, 128)
    s = _pow2_ceil(b.abs().amax((2, 4)).clamp_min(1e-10) / 448)
    return (b / s[:, :, None, :, None]).to(torch.float8_e4m3fn).view(w.shape), s


def _packed(s):
    """FP32 block scales as DeepGEMM's per-row UE8M0 int32 [E, N, K / 512]."""
    ex = ((s.view(torch.int32) >> 23) & 255).repeat_interleave(128, 1)
    ex = ex.view(s.shape[0], -1, s.shape[2] // 4, 4)
    return ex[..., 0] | ex[..., 1] << 8 | ex[..., 2] << 16 | ex[..., 3] << 24


def _layer(packed, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randn(E, 2 * H, H, device="cuda", generator=g) * H**-0.5
    w2 = torch.randn(E, H, H, device="cuda", generator=g) * H**-0.5
    (q13, s13), (q2, s2) = _block_quantize(w13), _block_quantize(w2)
    if packed:
        s13, s2 = _packed(s13), _packed(s2)
    return q13, s13, q2, s2


def _inputs(rows, seed=1):
    """FP8 rows and power-of-two per-128 scales as the norm writes them, and the
    router's column-major routing with about one row in eight skipped."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, H, device="cuda", generator=g).view(rows, H // 128, 128)
    scale = _pow2_ceil(x.abs().amax(-1).clamp_min(1e-10) / 448)
    xq = (x / scale[..., None]).to(torch.float8_e4m3fn).view(rows, H)
    ids = torch.randint(0, E, (rows,), device="cuda", generator=g, dtype=torch.int32)
    weights = torch.rand(rows, device="cuda", generator=g) * 0.5 + 0.5
    skip = torch.rand(rows, device="cuda", generator=g) < 0.125
    weights[skip], ids[skip] = 0, 0
    routing = torch.empty(2, rows, device="cuda").T
    routing[:, 0] = weights
    routing[:, 1].view(torch.int32).copy_(ids)
    return xq, scale.contiguous(), routing


def _dequantize(q, s):
    """One expert's E4M3 [N, K] and FP32 block scales [N / 128, K / 128]."""
    n, k = q.shape
    return (q.float().view(n // 128, 128, k // 128, 128) * s[:, None, :, None]).view(
        n, k
    )


def _reference(xq, scale, routing, q13, s13, q2, s2):
    """Dense top-1 SiLU experts (gate rows first) in FP32 on the dequantized
    FP8 rows and weights (FP32 block scales)."""
    rows = xq.shape[0]
    x = (xq.float().view(rows, H // 128, 128) * scale[..., None]).view(rows, H)
    weights = routing[:, 0]
    ids = routing[:, 1].contiguous().view(torch.int32)
    out = torch.zeros(rows, H, device="cuda")
    for e in ids.unique().tolist():
        sel = ids == e
        gate, up = (x[sel] @ _dequantize(q13[e], s13[e]).T).split(H, -1)
        h = torch.nn.functional.silu(gate) * up
        out[sel] = weights[sel, None] * (h @ _dequantize(q2[e], s2[e]).T)
    return out


@pytest.mark.skipif(not SM100, reason="tcgen05 kernel (SM100)")
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("rows", [1, 8, 24, 32])
def test_lowrow_matches_reference(rows, packed):
    from vllm.models.zaya.nvidia.specialized_decode.cutedsl.lowrow_moe_runtime import (  # noqa: E501
        LowRowExperts,
    )

    layer = _layer(packed)
    assert LowRowExperts.supports(*layer)
    experts = LowRowExperts(*layer)
    xq, scale, routing = _inputs(rows)
    assert experts.accepts(xq, scale, routing)
    out = experts(xq, scale, routing)
    ref = _reference(xq, scale, routing, *_layer(packed=False))
    # Same weights and inputs; the hidden activation is quantized per 32 columns
    # here and stays FP32 in the reference.
    rel = (out.float() - ref.float()).abs().max() / ref.float().abs().max()
    assert rel < 5e-2, rel
    skipped = routing[:, 0] == 0
    assert bool((out[skipped] == 0).all())
    # Deterministic, and the mailbox is re-armed for the next call
    for _ in range(3):
        assert torch.equal(experts(xq, scale, routing), out)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize("rows", [1, 8, 24, 300])
def test_small_batch_matches_reference(rows):
    """Hopper's experts through the GEMVs (up to 8 rows), the tiles that read
    the routing themselves (up to 24) and the routed tiles."""
    from vllm.models.zaya.nvidia.small_batch_moe import SmallBatchExperts

    layer = _layer(packed=False)
    assert SmallBatchExperts.supports(*layer)
    xq, scale, routing = _inputs(rows)
    assert SmallBatchExperts.accepts(xq, scale, routing)
    out = SmallBatchExperts(*layer)(xq, scale, routing)
    ref = _reference(xq, scale, routing, *layer)
    # The tiles quantize the hidden activation per 128 columns; it stays FP32
    # in the GEMVs and the reference.
    rel = (out.float() - ref).abs().max() / ref.abs().max()
    assert rel < 5e-2, rel
    assert bool((out[routing[:, 0] == 0] == 0).all())


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CuTe DSL (CUDA)")
def test_weight_scales_need_powers_of_two():
    from vllm.models.zaya.nvidia.specialized_decode.cutedsl import (
        lowrow_moe_runtime as rt,
    )

    s = torch.full((E, 2 * H // 128, H // 128), 0.25)
    assert rt.exponents(s, 2 * H, H) is not None
    s[3, 1, 2] = 0.3
    assert rt.exponents(s, 2 * H, H) is None


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CuTe DSL (CUDA)")
def test_scale_pages_from_block_and_packed_scales():
    """Both stock scale forms give the same pages, at the byte the MMA reads."""
    from vllm.models.zaya.nvidia.specialized_decode.cutedsl import (
        lowrow_moe_runtime as rt,
    )

    g = torch.Generator().manual_seed(0)
    s = torch.exp2(torch.randint(-12, -4, (E, H // 128, H // 128), generator=g).float())
    from_block = rt.scale_pages(rt.exponents(s, H, H))
    from_packed = rt.scale_pages(rt.exponents(_packed(s), H, H))
    assert torch.equal(from_block, from_packed)
    for e, m, kc, b in [
        (0, 0, 0, 0),
        (5, 37, 3, 2),
        (15, 2047, 15, 3),
        (9, 1100, 7, 1),
    ]:
        byte = (m % 32) * 16 + (m // 32 % 4) * 4 + b
        expected = (s[e, m // 128, kc].view(torch.int32) >> 23) & 255
        assert int(from_block[e, m // 128, kc, byte]) == int(expected)
