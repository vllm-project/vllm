# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.qwen4_exp.cpu.ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from vllm.models.qwen4_exp.cpu.runtime import has_active_triton_cpu_backend
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu() or not has_active_triton_cpu_backend(),
    reason="CPU HC kernels require an active Triton-CPU backend",
)

HC = 4
HIDDEN_SIZE = 2560
HYPER_HIDDEN_SIZE = HC * HIDDEN_SIZE
EPS = 1e-6


def _grouped_gemma_rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    grouped = x.float().unflatten(-1, (HC, HIDDEN_SIZE))
    variance = grouped.square().mean(-1, keepdim=True)
    expected = (grouped * torch.rsqrt(variance + EPS)).flatten(-2)
    return (expected * (1.0 + weight.float())).to(torch.bfloat16)


def test_grouped_gemma_rmsnorm() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)
    weight = torch.randn(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)
    torch.testing.assert_close(
        grouped_gemma_rmsnorm(x, weight, EPS, HC),
        _grouped_gemma_rmsnorm_ref(x, weight),
    )


def test_hc_gate_mix() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)
    gate = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)
    expected = (
        torch.sigmoid(gate.float().unflatten(-1, (HC, HIDDEN_SIZE)))
        * x.float().unflatten(-1, (HC, HIDDEN_SIZE))
    ).mean(-2)
    torch.testing.assert_close(hc_gate_mix(x, gate, HC), expected.to(torch.bfloat16))


@pytest.mark.parametrize("unit_injection", [False, True])
def test_hc_combine(unit_injection: bool) -> None:
    torch.manual_seed(0)
    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16)
    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)
    injection = None if unit_injection else torch.randn(2, HC, dtype=torch.bfloat16)

    actual = hc_combine(residual, block_output, injection, HC)
    if injection is None:
        expected = (
            residual.unflatten(-1, (HC, HIDDEN_SIZE)) + block_output.unsqueeze(-2)
        ).flatten(-2)
        assert torch.equal(actual, expected)
    else:
        weight = 2.0 * torch.sigmoid(injection.float() / HC)
        expected = residual.float().unflatten(-1, (HC, HIDDEN_SIZE))
        expected = expected + block_output.float().unsqueeze(-2) * weight.unsqueeze(-1)
        torch.testing.assert_close(actual, expected.flatten(-2).to(torch.bfloat16))


@pytest.mark.parametrize("unit_injection", [False, True])
def test_hc_combine_norm(unit_injection: bool) -> None:
    torch.manual_seed(0)
    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16)
    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)
    injection = None if unit_injection else torch.randn(2, HC, dtype=torch.bfloat16)
    weight = torch.randn(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)

    actual, actual_norm = hc_combine_norm(
        residual, block_output, injection, weight, EPS, HC
    )
    if injection is None:
        expected = (
            residual.unflatten(-1, (HC, HIDDEN_SIZE)) + block_output.unsqueeze(-2)
        ).flatten(-2)
        assert torch.equal(actual, expected)
    else:
        inj_weight = 2.0 * torch.sigmoid(injection.float() / HC)
        expected = (
            (
                residual.float().unflatten(-1, (HC, HIDDEN_SIZE))
                + block_output.float().unsqueeze(-2) * inj_weight.unsqueeze(-1)
            )
            .flatten(-2)
            .to(residual.dtype)
        )
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual_norm, _grouped_gemma_rmsnorm_ref(expected, weight)
    )


def test_hc_silu() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    scaled = x.float() / HC
    expected = (scaled * torch.sigmoid(scaled)).to(torch.bfloat16)
    torch.testing.assert_close(hc_silu(x, HC), expected)


def test_hc_ops_handle_zero_tokens() -> None:
    empty_hyper = torch.empty(0, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)
    empty_hidden = torch.empty(0, HIDDEN_SIZE, dtype=torch.bfloat16)
    empty_lowrank = torch.empty(0, 16, dtype=torch.bfloat16)
    empty_inj = torch.empty(0, HC, dtype=torch.bfloat16)
    weight = torch.zeros(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16)

    assert grouped_gemma_rmsnorm(empty_hyper, weight, EPS, HC).shape == (
        0,
        HYPER_HIDDEN_SIZE,
    )
    assert hc_silu(empty_lowrank, HC).shape == (0, 16)
    assert hc_gate_mix(empty_hyper, empty_hyper, HC).shape == (0, HIDDEN_SIZE)
    assert hc_combine(empty_hyper, empty_hidden, empty_inj, HC).shape == (
        0,
        HYPER_HIDDEN_SIZE,
    )
    combined, normed = hc_combine_norm(
        empty_hyper, empty_hidden, empty_inj, weight, EPS, HC
    )
    assert combined.shape == (0, HYPER_HIDDEN_SIZE)
    assert normed.shape == (0, HYPER_HIDDEN_SIZE)
