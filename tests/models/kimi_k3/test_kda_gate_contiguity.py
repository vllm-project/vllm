# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout guards for KDA gate parameters."""

import os

import pytest
import torch

from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
    fused_kda_gate,
    fused_kda_gate_chunk_cumsum,
)
from vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent import (
    _fused_kda_gate_beta,
)

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
requires_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"),
    reason="requires CUDA or TRITON_INTERPRET=1",
)


def _strided_1d(values: torch.Tensor) -> torch.Tensor:
    backing = torch.empty(
        values.numel() * 2, dtype=values.dtype, device=values.device
    )
    backing[::2] = values
    view = backing[::2]
    assert view.stride() == (2,)
    return view


def _strided_2d(values: torch.Tensor, layout: str) -> torch.Tensor:
    rows, cols = values.shape
    backing = torch.empty(
        rows, cols * 2, dtype=values.dtype, device=values.device
    )
    if layout == "last_dim":
        backing[:, ::2] = values
        view = backing[:, ::2]
    else:
        backing[:, :cols] = values
        view = backing[:, :cols]
    assert not view.is_contiguous()
    return view


@requires_triton
@pytest.mark.parametrize(
    ("param", "layout"),
    [
        ("A_log", "last_dim"),
        ("dt_bias", "last_dim"),
        ("dt_bias", "row"),
    ],
)
def test_fused_kda_gate_beta_rejects_noncontiguous(param: str, layout: str):
    torch.manual_seed(0)
    T, H, D = 32, 2, 64
    raw_g = torch.randn(
        1, T, H, D, dtype=torch.bfloat16, device=_DEVICE
    ) * 0.5
    raw_beta = torch.randn(1, T, H, dtype=torch.bfloat16, device=_DEVICE)
    A_log = torch.randn(H, dtype=torch.float32, device=_DEVICE) * 0.1
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=_DEVICE)
    if param == "A_log":
        A_log = _strided_1d(A_log)
    else:
        dt_bias = _strided_2d(dt_bias, layout)

    with pytest.raises(AssertionError):
        _fused_kda_gate_beta(raw_g, raw_beta, A_log, dt_bias, None)


@requires_triton
@pytest.mark.parametrize(
    ("param", "layout"),
    [
        ("A", "last_dim"),
        ("g_bias", "last_dim"),
        ("g_bias", "row"),
    ],
)
def test_fused_kda_gate_rejects_noncontiguous(param: str, layout: str):
    torch.manual_seed(0)
    T, H, D = 32, 2, 64
    g = torch.randn(T, H * D, dtype=torch.bfloat16, device=_DEVICE)
    A = torch.randn(H, dtype=torch.float32, device=_DEVICE) * 0.1
    g_bias = torch.randn(H, D, dtype=torch.float32, device=_DEVICE)
    if param == "A":
        A = _strided_1d(A)
    else:
        g_bias = _strided_2d(g_bias, layout)

    with pytest.raises(AssertionError):
        fused_kda_gate(g, A, D, g_bias=g_bias)


@requires_triton
@pytest.mark.parametrize(
    ("param", "layout"),
    [
        ("A_log", "last_dim"),
        ("g_bias", "last_dim"),
        ("g_bias", "row"),
    ],
)
def test_fused_kda_gate_chunk_cumsum_rejects_noncontiguous(
    param: str, layout: str
):
    torch.manual_seed(0)
    B, T, H, D = 1, 32, 2, 64
    raw_g = torch.randn(B, T, H, D, dtype=torch.float32, device=_DEVICE)
    raw_beta = torch.randn(B, T, H, dtype=torch.float32, device=_DEVICE)
    A_log = torch.randn(H, dtype=torch.float32, device=_DEVICE) * 0.1
    g_bias = torch.randn(H, D, dtype=torch.float32, device=_DEVICE)
    if param == "A_log":
        A_log = _strided_1d(A_log)
    else:
        g_bias = _strided_2d(g_bias, layout)

    with pytest.raises(AssertionError):
        fused_kda_gate_chunk_cumsum(raw_g, raw_beta, A_log, g_bias=g_bias)


@requires_triton
def test_fused_kda_gate_beta_contiguous_matches_reference():
    torch.manual_seed(0)
    T, H, D = 32, 2, 64
    raw_g = torch.randn(
        1, T, H, D, dtype=torch.bfloat16, device=_DEVICE
    ) * 0.5
    raw_beta = torch.randn(1, T, H, dtype=torch.bfloat16, device=_DEVICE)
    A_log = torch.randn(H, dtype=torch.float32, device=_DEVICE) * 0.1
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=_DEVICE)

    gate, beta = _fused_kda_gate_beta(
        raw_g, raw_beta, A_log, dt_bias, None
    )
    x = raw_g.float() + dt_bias
    sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    expected_gate = -torch.exp(A_log).view(1, 1, H, 1) * sp
    expected_beta = torch.sigmoid(raw_beta.float())

    torch.testing.assert_close(gate, expected_gate, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(beta, expected_beta, atol=1e-4, rtol=1e-4)


@requires_triton
def test_fused_kda_gate_contiguous_matches_reference():
    torch.manual_seed(0)
    T, H, D = 32, 2, 64
    g = torch.randn(T, H * D, dtype=torch.bfloat16, device=_DEVICE)
    A_log = torch.randn(H, dtype=torch.float32, device=_DEVICE) * 0.1
    g_bias = torch.randn(H, D, dtype=torch.float32, device=_DEVICE)

    out = fused_kda_gate(g, A_log.view(1, 1, H, 1), D, g_bias=g_bias)
    x = g.float().view(T, H, D) + g_bias
    sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    expected = -torch.exp(A_log).view(1, H, 1) * sp

    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
