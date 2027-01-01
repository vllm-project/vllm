# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.models.kimi_k3.amd.ops.third_party.kda.fused_recurrent import (
    _fused_kda_gate_beta,
    fused_recurrent_kda_packed_decode,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("T", [0, 1, 13, 16, 64, 73, 256])
@pytest.mark.parametrize("D", [96, 128])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
def test_kimi_k3_kda_gate_beta_parity(T: int, D: int, lower_bound: float | None):
    torch.manual_seed(0)
    H = 32
    raw_g = torch.randn((1, T, H, D), device="cuda", dtype=torch.bfloat16)
    if T >= 2:
        raw_g[0, 0, 0, :] = 100.0
        raw_g[0, -1, 0, :] = -100.0
    raw_beta = torch.randn((1, T, H), device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn((H,), device="cuda", dtype=torch.float32) * 0.25
    dt_bias = torch.randn((H, D), device="cuda", dtype=torch.bfloat16) * 0.2

    gate, beta = _fused_kda_gate_beta(raw_g, raw_beta, A_log, dt_bias, lower_bound)
    gf = raw_g.float() + dt_bias.view(1, 1, H, D).float()
    a = torch.exp(A_log).view(1, 1, H, 1)
    gate_ref = (
        lower_bound * torch.sigmoid(a * gf)
        if lower_bound is not None
        else -a * F.softplus(gf, beta=1.0, threshold=20.0)
    )
    beta_ref = torch.sigmoid(raw_beta.float())
    assert torch.isfinite(gate).all() and torch.isfinite(beta).all()
    torch.testing.assert_close(gate, gate_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(beta, beta_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_kimi_k3_kda_gate_beta_int64_strided_offsets():
    """Verify _fused_kda_gate_beta strided offsets crossing 2^31 at T=58,255."""
    H, K = 96, 128
    stride_tok = 3 * H * K  # 36,864 (packed QKV / projection token stride)
    cross_t = 2**31 // stride_tok + 1  # 58,255 -> crosses 2^31
    tail = 49
    T = cross_t + tail
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < 12 * 1024**3:
        pytest.skip("Requires >= 12 GiB free VRAM")

    gen = torch.Generator(device="cuda").manual_seed(7)
    backing = torch.zeros((T, stride_tok), device="cuda", dtype=torch.bfloat16)
    backing[cross_t:] = torch.randn(
        (tail, stride_tok), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    raw_g = backing[:, : H * K].view(1, T, H, K)
    raw_beta = torch.zeros((1, T, H), device="cuda", dtype=torch.bfloat16)
    raw_beta[:, cross_t:] = torch.randn(
        (1, tail, H), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    A_log = torch.randn((H,), device="cuda", generator=gen, dtype=torch.float32) * 0.2
    dt_bias = (
        torch.randn((H, K), device="cuda", generator=gen, dtype=torch.bfloat16) * 0.2
    )

    gate, beta = _fused_kda_gate_beta(raw_g, raw_beta, A_log, dt_bias, None)
    gate_ref, beta_ref = _fused_kda_gate_beta(
        raw_g[:, cross_t:].contiguous(),
        raw_beta[:, cross_t:].contiguous(),
        A_log,
        dt_bias,
        None,
    )
    torch.testing.assert_close(gate[:, cross_t:], gate_ref, atol=0, rtol=0)
    torch.testing.assert_close(beta[:, cross_t:], beta_ref, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_kimi_k3_packed_decode_int64_strided_offsets():
    """Verify fused_recurrent_kda_packed_decode strided offsets past 2^31."""
    H, K, V = 2, 128, 128
    stride_tok = 131072
    cross_b = 2**31 // stride_tok  # 16,384 -> 16384 * 131072 == 2^31
    tail = 16
    B = cross_b + tail  # grid.y = B * H = 32,800 <= 65,535
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < 8 * 1024**3:
        pytest.skip("Requires >= 8 GiB free VRAM")

    gen = torch.Generator(device="cuda").manual_seed(11)
    backing = torch.zeros((B, stride_tok), device="cuda", dtype=torch.bfloat16)
    backing[cross_b:] = torch.randn(
        (tail, stride_tok), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    mixed_qkv = backing[:, : 2 * H * K + H * V]
    raw_g = backing[:, : H * K].view(1, B, H, K)
    raw_beta = torch.zeros((1, B, H), device="cuda", dtype=torch.bfloat16)
    raw_beta[:, cross_b:] = torch.randn(
        (1, tail, H), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    A_log = torch.randn((H,), device="cuda", generator=gen, dtype=torch.float32) * 0.2
    dt_bias = (
        torch.randn((H, K), device="cuda", generator=gen, dtype=torch.bfloat16) * 0.2
    )

    state = torch.zeros((tail + 1, H, V, K), device="cuda", dtype=torch.bfloat16)
    state[1:] = (
        torch.randn((tail, H, V, K), device="cuda", generator=gen, dtype=torch.bfloat16)
        * 0.1
    )
    state_ref = state.clone()
    state_indices = torch.zeros((B,), device="cuda", dtype=torch.int32)
    state_indices[cross_b:] = torch.arange(
        1, tail + 1, device="cuda", dtype=torch.int32
    )

    out, _ = fused_recurrent_kda_packed_decode(
        mixed_qkv, raw_g, raw_beta, A_log, dt_bias, None, state, state_indices
    )
    out_ref, _ = fused_recurrent_kda_packed_decode(
        mixed_qkv[cross_b:].contiguous(),
        raw_g[:, cross_b:].contiguous(),
        raw_beta[:, cross_b:].contiguous(),
        A_log,
        dt_bias,
        None,
        state_ref,
        state_indices[cross_b:].contiguous(),
    )
    torch.testing.assert_close(out[:, cross_b:], out_ref, atol=0, rtol=0)
    torch.testing.assert_close(state[1:], state_ref[1:], atol=0, rtol=0)
