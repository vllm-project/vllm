# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Ergo's low-batch sparse routed-expert decode path."""

import pytest
import torch

from vllm.models.ergo.nvidia import sparse_mxfp8
from vllm.models.ergo.nvidia.sparse_mxfp8 import (
    transpose_requant_ergo_w2_mxfp4,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _ue8m0_to_fp32(u: torch.Tensor) -> torch.Tensor:
    bits = torch.where(
        u == 0,
        torch.full_like(u, 0x00400000, dtype=torch.int32),
        (u.to(torch.int64) << 23).to(torch.int32),
    )
    return bits.view(torch.float32)


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    c = codes.to(torch.int64)
    sign = (c & 8) != 0
    exponent = (c >> 1) & 3
    mantissa = c & 1
    magnitude = torch.where(
        exponent == 0,
        0.5 * mantissa.to(torch.float32),
        (2 + mantissa).to(torch.float32)
        * 0.5
        * torch.pow(2.0, (exponent - 1).clamp_min(0).to(torch.float32)),
    )
    return torch.where(sign, -magnitude, magnitude)


def _decode_e2m1_packed(packed: torch.Tensor) -> torch.Tensor:
    """[..., N / 2] packed along the last dim -> [..., N] values."""
    lo = _decode_e2m1(packed & 0x0F)
    hi = _decode_e2m1((packed >> 4) & 0x0F)
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _quantize_e2m1_rtne(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    sign = ((bits >> 31) & 1).to(torch.int64) << 3
    ax = x.abs()
    magnitude = (
        (ax > 0.25).to(torch.int64)
        + (ax >= 0.75).to(torch.int64)
        + (ax > 1.25).to(torch.int64)
        + (ax >= 1.75).to(torch.int64)
        + (ax > 2.50).to(torch.int64)
        + (ax >= 3.50).to(torch.int64)
        + (ax > 5.00).to(torch.int64)
    )
    return sign | magnitude


def _ceil_log2_biased(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    biased = torch.where(mantissa != 0, exponent + 1, exponent)
    return torch.where(exponent == 0, torch.zeros_like(biased), biased)


def _reference_transpose_requant(w2: torch.Tensor, s2: torch.Tensor):
    experts, hidden, half_inter = w2.shape
    inter = half_inter * 2
    values = _decode_e2m1_packed(w2)
    values = values * _ue8m0_to_fp32(s2).repeat_interleave(32, dim=-1)

    # [E, D/32, 32, K/32, 32] -> per-tile transpose -> [E, K, D]
    tiles = values.view(experts, hidden // 32, 32, inter // 32, 32)
    tiles = tiles.permute(0, 3, 4, 1, 2)
    amax = tiles.abs().amax(dim=-1)
    target = amax * (1.0 / 6.0)
    u = _ceil_log2_biased(target).clamp(0, 254)
    descale = _ue8m0_to_fp32(u)[..., None]
    codes = _quantize_e2m1_rtne(tiles / descale)

    pairs = codes.view(experts, inter // 32, 32, hidden // 32, 16, 2)
    packed = (pairs[..., 0] & 0xF) | ((pairs[..., 1] & 0xF) << 4)
    packed = packed.reshape(experts, inter, hidden // 2).to(torch.uint8)
    scales = u.reshape(experts, inter, hidden // 32).to(torch.uint8)
    return packed, scales


def test_transpose_requant_matches_reference():
    torch.manual_seed(0)
    experts, hidden, inter = 2, 64, 128
    w2 = torch.randint(
        0, 256, (experts, hidden, inter // 2), dtype=torch.int64, device="cuda"
    ).to(torch.uint8)
    s2 = torch.randint(
        120, 136, (experts, hidden, inter // 32), dtype=torch.int64, device="cuda"
    ).to(torch.uint8)

    packed, scales = transpose_requant_ergo_w2_mxfp4(w2, s2)
    ref_packed, ref_scales = _reference_transpose_requant(w2, s2)

    torch.testing.assert_close(packed, ref_packed, rtol=0, atol=0)
    torch.testing.assert_close(scales, ref_scales, rtol=0, atol=0)


def test_workspace_bytes_matches_csrc():
    if not hasattr(torch.ops._C, "ergo_sparse_moe_decode_workspace_bytes"):
        pytest.skip("the Ergo sparse decode kernels are not built")
    for args in ((8, 128, 256, 4), (128, 4096, 8192, 32)):
        expected = torch.ops._C.ergo_sparse_moe_decode_workspace_bytes(*args)
        assert sparse_mxfp8._workspace_bytes(*args) == expected


def _mxfp8_round(x: torch.Tensor) -> torch.Tensor:
    """Reference of the kernel's MXFP8 activation rounding, per 32 values."""
    shape = x.shape
    x = x.float().reshape(1, -1)
    blocks = x.view(1, -1, 32)
    amax = blocks.abs().amax(dim=-1)
    u = _ceil_log2_biased(amax * (1.0 / 448.0)).clamp(0, 254)
    descale = _ue8m0_to_fp32(u)[..., None]
    quantized = (blocks / descale).to(torch.float8_e4m3fn)
    return (quantized.float() * descale).reshape(shape)


def _dense_reference(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_packed_scale: torch.Tensor,
    local_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    tokens, topk = local_ids.shape
    hidden, inter = xs.shape[1] * 32, w1.shape[1]

    x_deq = xq.float().view(tokens, hidden // 32, 32)
    x_deq = (x_deq * _ue8m0_to_fp32(xs)[..., None]).reshape(tokens, hidden)

    w1_deq = _decode_e2m1_packed(w1)
    w1_deq = w1_deq * _ue8m0_to_fp32(w1_scale).repeat_interleave(32, dim=-1)
    w2_deq = _decode_e2m1_packed(w2_packed)
    w2_deq = w2_deq * _ue8m0_to_fp32(w2_packed_scale).repeat_interleave(32, dim=-1)

    out = torch.zeros(tokens, hidden, device=xq.device, dtype=torch.float32)
    for t in range(tokens):
        for r in range(topk):
            e = int(local_ids[t, r])
            if e < 0:
                continue
            a = (x_deq[t] @ w1_deq[e].T).to(torch.bfloat16)
            a = _mxfp8_round(torch.relu(a).square())
            v = a.reshape(inter) @ w2_deq[e]
            v = v * torch.rsqrt(v.square().mean() + eps) * gamma[e]
            v = v.to(torch.bfloat16).float()
            out[t] += topk_weights[t, r] * v
    return out.to(torch.bfloat16)


def test_sparse_moe_decode_matches_dense_reference():
    if not hasattr(torch.ops._C, "ergo_sparse_moe_decode"):
        pytest.skip("the Ergo sparse decode kernels are not built")
    torch.manual_seed(0)
    tokens, hidden, inter, experts, topk = 3, 256, 128, 4, 2
    device = "cuda"
    eps = 1e-6

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    w1 = torch.randint(
        0, 256, (experts, inter, hidden // 2), dtype=torch.int64, device=device
    ).to(torch.uint8)
    w1_scale = torch.randint(
        120, 135, (experts, inter, hidden // 32), dtype=torch.int64, device=device
    ).to(torch.uint8)
    w2 = torch.randint(
        0, 256, (experts, hidden, inter // 2), dtype=torch.int64, device=device
    ).to(torch.uint8)
    w2_scale = torch.randint(
        120, 135, (experts, hidden, inter // 32), dtype=torch.int64, device=device
    ).to(torch.uint8)
    local_ids = torch.randint(
        0, experts, (tokens, topk), dtype=torch.int32, device=device
    )
    # One remote-expert route must be skipped by the kernel and the reference.
    local_ids[0, 0] = -1
    topk_weights = torch.rand(tokens, topk, dtype=torch.float32, device=device)
    gamma = torch.randn(experts, hidden, dtype=torch.float32, device=device)

    # Emulate the loader's TRT-LLM row permutation of W1.
    perm = torch.randperm(inter, device=device)
    w1_swizzled = w1[:, perm, :].contiguous()
    perm_inv = torch.argsort(perm).to(torch.int32)

    w2_packed, w2_packed_scale = transpose_requant_ergo_w2_mxfp4(w2, w2_scale)
    max_pairs = 8
    required = torch.ops._C.ergo_sparse_moe_decode_workspace_bytes(
        max_pairs, inter, hidden, experts
    )
    workspace = torch.empty(required, dtype=torch.uint8, device=device)

    xq, xs = sparse_mxfp8.mxfp8_e4m3_quantize(x, False, 0)
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    torch.ops.vllm.ergo_sparse_moe_decode(
        out,
        xq.view(torch.uint8),
        xs,
        local_ids,
        topk_weights,
        w1_swizzled,
        perm_inv,
        w1_scale,
        w2_packed,
        w2_packed_scale,
        gamma,
        workspace,
        max_pairs,
        experts,
        topk,
        eps,
        True,
    )

    ref = _dense_reference(
        xq,
        xs,
        w1,
        w1_scale,
        w2_packed,
        w2_packed_scale,
        local_ids,
        topk_weights,
        gamma,
        eps,
    )
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)
