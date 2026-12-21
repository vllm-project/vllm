# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the fused sink-expert SwiGLU epilogue."""

import importlib
import os

import pytest
import torch
import torch.nn.functional as F

T, S, F_DIM = 4, 8, 16

requires_triton_device = pytest.mark.skipif(
    not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="CUDA required (or set TRITON_INTERPRET=1 for the CPU interpreter)",
)


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_epilogue(backend: str):
    module = importlib.import_module(
        f"vllm.models.inkling.{backend}.ops.silu_and_mul"
    )
    return module.sink_silu_mul_epilogue


def _make_inputs(seed: int):
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randn(T, S * 2 * F_DIM, generator=generator, dtype=torch.float32) * 0.5
    alphas = torch.rand(S, generator=generator, dtype=torch.float32) + 0.5
    ratios = torch.rand(S, generator=generator, dtype=torch.float32) + 0.5
    gammas = torch.rand(T, S, generator=generator, dtype=torch.float32) + 0.5
    device = _device()
    return raw.to(device), alphas.to(device), ratios.to(device), gammas.to(device)


def _reference(raw, alphas, ratios, gammas):
    mixed = raw.float().view(T, S, 2 * F_DIM)
    gate, up = mixed[..., ::2], mixed[..., 1::2]
    a = alphas.float().view(1, S, 1)
    r = ratios.float().view(1, S, 1)
    g = gammas.float().view(T, S, 1)
    return (F.silu(gate * a) * (up * a) * g * r).reshape(T, S * F_DIM)


def _strided(values: torch.Tensor, stride: int, offset: int = 0) -> torch.Tensor:
    storage = torch.full(
        (offset + stride * (values.numel() - 1) + 1,),
        -123.0,
        dtype=values.dtype,
        device=values.device,
    )
    view = storage[offset::stride]
    view.copy_(values)
    return view


@pytest.mark.parametrize("backend", ["nvidia", "amd"])
@requires_triton_device
def test_sink_silu_mul_epilogue_contiguous(backend):
    """Contiguous per-expert parameters match the reference formula."""
    epilogue = _load_epilogue(backend)
    raw, alphas, ratios, gammas = _make_inputs(0)
    actual = epilogue(raw, alphas, gammas, ratios, S, torch.float32)
    expected = _reference(raw, alphas, ratios, gammas)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["nvidia", "amd"])
@pytest.mark.parametrize("strided", ["alphas", "ratios", "both"])
@pytest.mark.parametrize("seed", [0, 1])
@requires_triton_device
@torch.inference_mode()
def test_sink_silu_mul_epilogue_honors_strided_parameter_views(
    backend, strided, seed
):
    """Non-unit-stride alphas/ratios views select the same per-expert values."""
    epilogue = _load_epilogue(backend)
    raw, alphas, ratios, gammas = _make_inputs(seed)
    alphas_arg = (
        _strided(alphas, 4, offset=1) if strided in ("alphas", "both") else alphas
    )
    ratios_arg = (
        _strided(ratios, 3) if strided in ("ratios", "both") else ratios
    )
    actual = epilogue(raw, alphas_arg, gammas, ratios_arg, S, torch.float32)
    expected = _reference(raw, alphas, ratios, gammas)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
