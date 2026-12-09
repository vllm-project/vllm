# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the AMD Qwen4Exp hyper-connection kernels."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.utils import opcheck
from vllm._aiter_ops import rocm_aiter_ops
from vllm.models.qwen4_exp.amd import hyperconnection  # noqa: F401
from vllm.models.qwen4_exp.amd.ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or not HAS_TRITON,
    reason="AMD HC kernels require ROCm and Triton",
)

HC = 4
EPS = 1e-6
NUM_TOKENS = [1, 17, 2048]


@dataclass(frozen=True)
class Shape:
    hidden: int
    lora_rank: int

    @property
    def hyper(self) -> int:
        return HC * self.hidden

    @property
    def down_n(self) -> int:
        # merged down+inject weight, 16-row padded
        return self.lora_rank + HC + (-(self.lora_rank + HC)) % 16


# (hidden_size, hc_lowrank) of Qwen4Exp and Qwen4MoE.
SHAPES = [Shape(2560, 320), Shape(2048, 256)]


@pytest.fixture(params=SHAPES, ids=lambda s: f"h{s.hidden}")
def shape(request: pytest.FixtureRequest) -> Shape:
    return request.param


def _norm_size(shape: Shape, per_branch: bool) -> int:
    # A [hidden] norm weight is shared by all streams; a [HC * hidden] one is per
    # branch (hc_per_branch_norm).
    return shape.hyper if per_branch else shape.hidden


def _randn(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.randn(*shape, dtype=dtype, device="cuda")


def _injection(
    shape: Shape, num_tokens: int, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    # A column slice of the merged down+inject output, as in the model.
    down = _randn(num_tokens, shape.down_n, dtype=dtype)
    return down[:, shape.lora_rank : shape.lora_rank + HC]


def _ref_grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hidden = x.shape[-1] // HC
    grouped = x.float().unflatten(-1, (HC, hidden))
    variance = grouped.square().mean(-1, keepdim=True)
    normed = grouped * torch.rsqrt(variance + EPS)
    weight = weight.float().reshape(-1, hidden)
    return (normed * (1.0 + weight)).flatten(-2).to(x.dtype)


def _ref_hc_combine(
    residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor
) -> torch.Tensor:
    injection_weight = 2.0 * torch.sigmoid(injection.float() / HC)
    expected = residual.float().unflatten(-1, (HC, block_output.shape[-1]))
    expected = expected + block_output.float().unsqueeze(
        -2
    ) * injection_weight.unsqueeze(-1)
    return expected.flatten(-2).to(residual.dtype)


@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_grouped_gemma_rmsnorm(shape: Shape, num_tokens: int, per_branch: bool) -> None:
    set_random_seed(0)
    x = _randn(num_tokens, shape.hyper)
    weight = _randn(_norm_size(shape, per_branch))

    actual = grouped_gemma_rmsnorm(x, weight, EPS, HC)

    torch.testing.assert_close(actual, _ref_grouped_gemma_rmsnorm(x, weight))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_silu(shape: Shape, num_tokens: int) -> None:
    # lowrank is a column slice of the merged down+inject output, as in the model.
    set_random_seed(0)
    lowrank = _randn(num_tokens, shape.down_n)[:, : shape.lora_rank]

    actual = hc_silu(lowrank, HC)

    expected = F.silu(lowrank.float() / HC).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_gate_mix(shape: Shape, num_tokens: int) -> None:
    set_random_seed(0)
    x = _randn(num_tokens, shape.hyper)
    gate = _randn(num_tokens, shape.hyper)

    actual = hc_gate_mix(x, gate, HC)
    expected = (
        torch.sigmoid(gate.float().unflatten(-1, (HC, shape.hidden)))
        * x.float().unflatten(-1, (HC, shape.hidden))
    ).mean(-2)

    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_combine(shape: Shape, num_tokens: int) -> None:
    set_random_seed(0)
    block_output = _randn(num_tokens, shape.hidden)
    residual = _randn(num_tokens, shape.hyper)
    injection = _injection(shape, num_tokens)

    actual = hc_combine(residual, block_output, injection, HC)

    torch.testing.assert_close(
        actual, _ref_hc_combine(residual, block_output, injection)
    )


@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_combine_norm(shape: Shape, num_tokens: int, per_branch: bool) -> None:
    set_random_seed(0)
    block_output = _randn(num_tokens, shape.hidden)
    residual = _randn(num_tokens, shape.hyper)
    injection = _injection(shape, num_tokens)
    weight = _randn(_norm_size(shape, per_branch))

    actual, actual_norm = hc_combine_norm(
        residual, block_output, injection, weight, EPS, HC
    )

    expected = _ref_hc_combine(residual, block_output, injection)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual_norm, _ref_grouped_gemma_rmsnorm(expected, weight)
    )


@pytest.fixture
def aiter_enabled(monkeypatch: pytest.MonkeyPatch):
    # CI does not set VLLM_ROCM_USE_AITER, which gates the two-stage kernels.
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _assert_combine_and_mix_close(
    actual: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
) -> None:
    actual_out, actual_input, actual_injection = actual
    hidden, lora_rank = block_output.shape[-1], w_up.shape[-1]
    dtype = residual.dtype
    expected = _ref_hc_combine(residual, block_output, injection)
    xn = _ref_grouped_gemma_rmsnorm(expected, norm_weight).float()
    down = xn @ w_down_inject.float().T
    gate = F.silu(down[:, :lora_rank] / HC) @ w_up.float().T
    expected_input = (
        torch.sigmoid(gate.unflatten(-1, (HC, hidden))) * xn.unflatten(-1, (HC, hidden))
    ).mean(-2)
    torch.testing.assert_close(actual_out, expected)
    torch.testing.assert_close(
        actual_input, expected_input.to(dtype), atol=3e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        actual_injection,
        down[:, lora_rank : lora_rank + HC].to(dtype),
        atol=3e-2,
        rtol=2e-2,
    )


# Up to the cutoff (4) the op runs the two-stage skinny decode kernels; 5, 8 and
# 64 run the Triton chain.
@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 8, 64])
def test_hc_two_stage_combine_and_mix(
    aiter_enabled: None, shape: Shape, num_tokens: int, per_branch: bool
) -> None:
    if not rocm_aiter_ops.is_hc_two_stage_enabled():
        pytest.skip("AITER FlyDSL two-stage HC kernels are not supported here")
    set_random_seed(0)
    residual = _randn(num_tokens, shape.hyper)
    block_output = _randn(num_tokens, shape.hidden)
    injection = _injection(shape, num_tokens)
    norm_weight = _randn(_norm_size(shape, per_branch))
    w_down_inject = _randn(shape.down_n, shape.hyper) / shape.hyper**0.5
    w_up = _randn(shape.hyper, shape.lora_rank) / shape.lora_rank**0.5
    w_down_inject_folded = rocm_aiter_ops.hc_fold_norm_weight(
        w_down_inject, norm_weight, HC
    )
    max_tokens = rocm_aiter_ops.hc_two_stage_max_tokens(
        shape.hyper, shape.down_n, HC, shape.lora_rank
    )
    assert max_tokens == rocm_aiter_ops._HC_TWO_STAGE_MAX_TOKENS
    args = (
        residual,
        block_output,
        injection,
        norm_weight,
        w_down_inject,
        w_down_inject_folded,
        w_up,
        EPS,
        HC,
        shape.lora_rank,
        max_tokens,
    )
    op = torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix

    _assert_combine_and_mix_close(
        op(*args), residual, block_output, injection, norm_weight, w_down_inject, w_up
    )
    if num_tokens in (2, 5):
        opcheck(op, args)


# Up to 2 tokens the op runs the fused down and up kernels, up to 32 only the
# fused up kernel, and 33 the Triton chain.
@pytest.mark.parametrize("padded_down", [False, True])
@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 32, 33])
def test_hc_rdna3_combine_and_mix(
    shape: Shape, num_tokens: int, per_branch: bool, padded_down: bool
) -> None:
    if not hyperconnection._hc_rdna3_supported(HC, shape.hidden, shape.lora_rank):
        pytest.skip("gfx1100 HC kernels are not built here")
    from vllm.model_executor.layers.utils import (
        maybe_pad_weight_avoid_cache_aliasing,
    )

    set_random_seed(0)
    fp16 = torch.float16
    residual = _randn(num_tokens, shape.hyper, dtype=fp16)
    block_output = _randn(num_tokens, shape.hidden, dtype=fp16)
    injection = _injection(shape, num_tokens, dtype=fp16)
    norm_weight = _randn(_norm_size(shape, per_branch), dtype=fp16)
    w_down_inject = _randn(shape.down_n, shape.hyper, dtype=fp16) / shape.hyper**0.5
    w_up = _randn(shape.hyper, shape.lora_rank, dtype=fp16) / shape.lora_rank**0.5
    if padded_down:
        # As loaded on gfx11: the row stride is one cache line wider.
        w_down_inject = maybe_pad_weight_avoid_cache_aliasing(w_down_inject)
    args = (
        residual,
        block_output,
        injection,
        norm_weight,
        w_down_inject,
        w_up,
        EPS,
        HC,
        shape.lora_rank,
    )
    op = torch.ops.vllm.qwen4_exp_hc_rdna3_combine_and_mix

    _assert_combine_and_mix_close(
        op(*args), residual, block_output, injection, norm_weight, w_down_inject, w_up
    )
    if num_tokens in (2, 3, 33) and not padded_down:
        opcheck(op, args)


# Covers the module wiring: the norm fold in process_weights_after_loading and
# the dispatch to the two-stage kernels at 1-4 tokens only.
@pytest.mark.parametrize("hc_per_branch_norm", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 4, 8])
def test_gated_residual_combine_and_mix(
    dist_init,
    aiter_enabled: None,
    monkeypatch: pytest.MonkeyPatch,
    shape: Shape,
    num_tokens: int,
    hc_per_branch_norm: bool,
) -> None:
    if not rocm_aiter_ops.is_hc_two_stage_enabled():
        pytest.skip("AITER FlyDSL two-stage HC kernels are not supported here")
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=shape.hidden,
        hc_lowrank=shape.lora_rank,
        rms_norm_eps=EPS,
        hc_per_branch_norm=hc_per_branch_norm,
    )
    with torch.device("cuda"):
        module = hyperconnection.GatedResidual(config)
    max_tokens = rocm_aiter_ops._HC_TWO_STAGE_MAX_TOKENS
    assert module.hc_two_stage_max_tokens == max_tokens

    set_random_seed(0)
    norm_weight = module.hc_norm.weight
    w_down_inject = module.input_mix_weight_down_block_inject.weight
    w_up = module.input_mix_weight_up.weight
    with torch.no_grad():
        norm_weight.copy_(_randn(norm_weight.numel()))
        w_down_inject.copy_(_randn(shape.down_n, shape.hyper) / shape.hyper**0.5)
        # Checkpoints leave the 16-row alignment padding zero.
        w_down_inject[shape.lora_rank + HC :] = 0
        w_up.copy_(_randn(shape.hyper, shape.lora_rank) / shape.lora_rank**0.5)
    module.process_weights_after_loading()

    calls: list[int] = []
    two_stage = rocm_aiter_ops.hc_two_stage_combine_and_mix

    def spy(**kwargs):
        calls.append(kwargs["residual"].shape[0])
        return two_stage(**kwargs)

    monkeypatch.setattr(rocm_aiter_ops, "hc_two_stage_combine_and_mix", spy)

    residual = _randn(num_tokens, shape.hyper)
    block_output = _randn(num_tokens, shape.hidden)
    injection = _injection(shape, num_tokens)
    with torch.no_grad():
        actual = module.combine_and_mix(residual, block_output, injection)

    assert calls == ([num_tokens] if num_tokens <= max_tokens else [])
    _assert_combine_and_mix_close(
        actual, residual, block_output, injection, norm_weight, w_down_inject, w_up
    )

    # A LoRA wrapper around a projection must keep the module chain, so its
    # delta is applied.
    class Wrapped(torch.nn.Module):
        def __init__(self, base: torch.nn.Module) -> None:
            super().__init__()
            self.base = base

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x)

    module.input_mix_weight_up = Wrapped(module.input_mix_weight_up)
    calls.clear()
    with torch.no_grad():
        actual = module.combine_and_mix(residual, block_output, injection)
    assert calls == []
    _assert_combine_and_mix_close(
        actual, residual, block_output, injection, norm_weight, w_down_inject, w_up
    )


def test_gated_residual_two_stage_needs_bf16(
    dist_init, aiter_enabled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not rocm_aiter_ops.is_hc_two_stage_enabled():
        pytest.skip("AITER FlyDSL two-stage HC kernels are not supported here")
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float16))
    monkeypatch.setattr(hyperconnection, "get_current_vllm_config", lambda: vllm_config)
    config = HyperConnectionConfig(
        hc_count=HC, hidden_size=2560, hc_lowrank=320, rms_norm_eps=EPS
    )
    with torch.device("cuda"):
        module = hyperconnection.GatedResidual(config)
    assert module.hc_two_stage_max_tokens == 0
