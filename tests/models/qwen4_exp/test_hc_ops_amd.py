# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the AMD Qwen4Exp hyper-connection kernels."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from tests.utils import multi_gpu_test
from vllm._aiter_ops import rocm_aiter_ops
from vllm.models.qwen4_exp.amd import hyperconnection
from vllm.models.qwen4_exp.amd.ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from vllm.models.qwen4_exp.amd.ops.hc_rdna4 import hc_rdna4_mix
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.rocm_octave_attn import _on_rdna4
from vllm.v1.worker.workspace import lock_workspace, reset_workspace_manager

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


def _randn(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


def _injection(shape: Shape, num_tokens: int) -> torch.Tensor:
    # A column slice of the merged down+inject output, as in the model.
    down = _randn(num_tokens, shape.down_n)
    return down[:, shape.lora_rank : shape.lora_rank + HC]


def _ref_grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hidden = x.shape[-1] // HC
    grouped = x.float().unflatten(-1, (HC, hidden))
    variance = grouped.square().mean(-1, keepdim=True)
    normed = grouped * torch.rsqrt(variance + EPS)
    weight = weight.float().reshape(-1, hidden)
    return (normed * (1.0 + weight)).flatten(-2).to(torch.bfloat16)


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
    expected = _ref_hc_combine(residual, block_output, injection)
    xn = _ref_grouped_gemma_rmsnorm(expected, norm_weight).float()
    down = xn @ w_down_inject.float().T
    gate = F.silu(down[:, :lora_rank] / HC) @ w_up.float().T
    expected_input = (
        torch.sigmoid(gate.unflatten(-1, (HC, hidden))) * xn.unflatten(-1, (HC, hidden))
    ).mean(-2)
    torch.testing.assert_close(actual_out, expected)
    torch.testing.assert_close(
        actual_input, expected_input.to(torch.bfloat16), atol=3e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        actual_injection,
        down[:, lora_rank : lora_rank + HC].to(torch.bfloat16),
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
    _assert_combine_and_mix_close(
        hyperconnection._hc_two_stage_combine_and_mix(*args),
        residual,
        block_output,
        injection,
        norm_weight,
        w_down_inject,
        w_up,
    )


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


rdna4_only = pytest.mark.skipif(
    not _on_rdna4(), reason="the fused HC kernels run on RDNA4"
)

# Unit roundoff of bf16.
BF16_U = 2.0**-8


def _bf16_error_estimate(
    state: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """fp32 site math on the combined state, without intermediate rounding, and
    a first-order estimate of the error of any bf16 implementation that rounds
    the normalized input, each projection, the low-rank activation and the block
    input once: (block input, down projection, their estimates). It ignores
    overflow, underflow and higher-order terms."""
    hidden, lora_rank = state.shape[-1] // HC, w_up.shape[-1]
    x = state.float().unflatten(-1, (HC, hidden))
    xn = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    xn = (xn * (1.0 + norm_weight.float().reshape(-1, hidden))).flatten(-2)
    w_down, w_up = w_down.float(), w_up.float()
    down = xn @ w_down.T
    down_err = BF16_U * (xn.abs() @ w_down.abs().T + down.abs())
    lowrank = F.silu(down[:, :lora_rank] / HC)
    # |silu'| < 1.1 and |sigmoid'| <= 1/4.
    lowrank_err = 1.1 / HC * down_err[:, :lora_rank] + BF16_U * lowrank.abs()
    gate = lowrank @ w_up.T
    gate_err = lowrank_err @ w_up.abs().T + BF16_U * gate.abs()
    xn, gate, gate_err = (t.unflatten(-1, (HC, hidden)) for t in (xn, gate, gate_err))
    gate = torch.sigmoid(gate)
    block_input = (gate * xn).mean(-2)
    block_input_err = ((gate_err / 4 + BF16_U * gate) * xn.abs()).mean(-2)
    return block_input, down, block_input_err + BF16_U * block_input.abs(), down_err


def _assert_site_close(
    actual: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> None:
    """The state is the combine; the block input and the injection logits are
    within the first-order bf16 error estimate of the fp32 site math."""
    state, block_input, injection_out = actual
    if block_output is None:
        assert state is residual
    else:
        assert injection is not None
        torch.testing.assert_close(
            state, _ref_hc_combine(residual, block_output, injection)
        )
    ref_input, ref_down, input_err, down_err = _bf16_error_estimate(
        state, norm_weight, w_down, w_up
    )
    lora_rank = w_up.shape[-1]
    checks = [("block input", block_input, ref_input, input_err)]
    if w_down.shape[0] > lora_rank:
        cols = slice(lora_rank, lora_rank + HC)
        assert injection_out is not None
        checks.append(
            ("injection", injection_out, ref_down[:, cols], down_err[:, cols])
        )
    else:
        assert injection_out is None
    for name, out, ref, err in checks:
        excess = ((out.float() - ref).abs() / err.clamp_min(1e-30)).max().item()
        assert excess <= 1.0, f"{name}: {excess:.2f}x the bf16 error estimate"


def _unfused_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The kernel chain GatedResidual runs without the fused RDNA4 kernels."""
    lora_rank = w_up.shape[-1]
    if block_output is None:
        state = residual
        xn = grouped_gemma_rmsnorm(residual, norm_weight, EPS, HC)
    else:
        assert injection is not None
        state, xn = hc_combine_norm(
            residual, block_output, injection, norm_weight, EPS, HC
        )
    down = torch.ops.vllm.rocm_unquantized_gemm(xn, w_down, None)
    gate = torch.ops.vllm.rocm_unquantized_gemm(
        hc_silu(down[:, :lora_rank], HC), w_up, None
    )
    injection_out = None
    if w_down.shape[0] > lora_rank:
        injection_out = down[:, lora_rank : lora_rank + HC]
    return state, hc_gate_mix(xn, gate, HC), injection_out


def _rms_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref).square().mean().sqrt().item()


def _down_rounded_before_rrms(
    state: torch.Tensor, norm_weight: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The down projection with the normalized input rounded to bf16 before the
    rrms scale, as the fused kernels round it, in fp64; and the sum of the
    absolute products."""
    hidden = state.shape[-1] // HC
    x = state.double().unflatten(-1, (HC, hidden))
    rrms = torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    a = x * (1.0 + norm_weight.double().reshape(-1, hidden))
    a = (a.to(torch.bfloat16).double() * rrms).flatten(-2)
    w_down = w_down.double()
    return a @ w_down.T, a.abs() @ w_down.abs().T


# The fused down projection rounds the normalized input to bf16 before the rrms
# scale, the chain after it. Both stay within the first-order bf16 error
# estimate of the fp32 math. The fused injection logits are that rounding's
# projection to one bf16 step, up to fp32 summation order, and on random inputs
# the fused block input is about as close to the fp32 math as the chain's.
@rdna4_only
@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("combine", [True, False], ids=["combine", "mix"])
@pytest.mark.parametrize("inject", [True, False], ids=["inject", "final"])
@pytest.mark.parametrize("num_tokens", [1, 3, 4, 8, 16, 17, 32])
def test_hc_rdna4_mix(
    workspace_init, num_tokens: int, combine: bool, inject: bool, per_branch: bool
) -> None:
    shape = Shape(2048, 256)
    lora_rank = shape.lora_rank
    down_rows = shape.down_n if inject else lora_rank
    set_random_seed(0)
    residual = _randn(num_tokens, shape.hyper)
    block_output = _randn(num_tokens, shape.hidden) if combine else None
    injection = _injection(shape, num_tokens) if combine else None
    norm_weight = _randn(_norm_size(shape, per_branch))
    w_down = _randn(down_rows, shape.hyper) / shape.hyper**0.5
    w_down[lora_rank + HC :] = 0
    w_up = _randn(shape.hyper, lora_rank) / lora_rank**0.5
    args = (residual, block_output, injection, norm_weight, w_down, w_up)

    # A call on other inputs first: every call must leave its counters at zero.
    hc_rdna4_mix(_randn(*residual.shape), *args[1:], EPS, HC, lora_rank)
    actual = hc_rdna4_mix(*args, EPS, HC, lora_rank)
    chain = _unfused_mix(*args)

    _assert_site_close(actual, *args)
    _assert_site_close(chain, *args)
    torch.testing.assert_close(actual[0], chain[0], atol=0, rtol=0)
    if inject:
        # Both paths hand the injection out as a column slice of [tokens, rows].
        assert actual[2] is not None and actual[2].stride() == (down_rows, 1)
    ref_input = _bf16_error_estimate(actual[0], norm_weight, w_down, w_up)[0]
    assert _rms_error(actual[1], ref_input) <= 1.1 * _rms_error(chain[1], ref_input)
    if inject:
        assert actual[2] is not None
        down, down_abs = _down_rounded_before_rrms(actual[0], norm_weight, w_down)
        cols = slice(lora_rank, lora_rank + HC)
        down, down_abs = down[:, cols], down_abs[:, cols]
        step = torch.exp2(torch.floor(torch.log2(down.abs().clamp_min(2**-126))) - 7)
        assert ((actual[2].double() - down).abs() <= step + 2**-14 * down_abs).all()


@rdna4_only
def test_hc_rdna4_mix_cancellation(workspace_init) -> None:
    """Where a projection cancels, rounding before or after the rrms scale can
    differ by many bf16 steps of the result; both stay within the first-order
    bf16 error estimate."""
    shape = Shape(2048, 256)
    residual = torch.zeros(1, shape.hyper, dtype=torch.bfloat16, device="cuda")
    residual[0, :2] = torch.tensor([1.0, 3.0])
    norm_weight = torch.zeros(shape.hidden, dtype=torch.bfloat16, device="cuda")
    w_down = torch.zeros(shape.down_n, shape.hyper, dtype=torch.bfloat16, device="cuda")
    # The first injection logit is (3 * 1 - 1 * 3) * rrms = 0. The chain
    # rounds the normalized input [14.31, 42.93] to [14.3125, 43], so it gets
    # 3 * 14.3125 - 43 = -0.0625.
    w_down[shape.lora_rank, :2] = torch.tensor([3.0, -1.0])
    w_up = torch.zeros(
        shape.hyper, shape.lora_rank, dtype=torch.bfloat16, device="cuda"
    )
    args = (residual, None, None, norm_weight, w_down, w_up)

    fused = hc_rdna4_mix(*args, EPS, HC, shape.lora_rank)
    chain = _unfused_mix(*args)
    assert fused[2] is not None and chain[2] is not None
    assert fused[2][0, 0].item() == 0.0
    assert chain[2][0, 0].item() == -0.0625
    _assert_site_close(fused, *args)
    _assert_site_close(chain, *args)


# The other model's shape, and a residual one element longer than four streams.
@pytest.mark.parametrize(
    "dim, hidden, lora_rank, down_rows",
    [(10240, 2560, 320, 336), (8193, 2048, 256, 272)],
    ids=["h2560", "partial_stream"],
)
def test_hc_rdna4_mix_rejects_other_shapes(
    workspace_init, dim: int, hidden: int, lora_rank: int, down_rows: int
) -> None:
    args = (
        _randn(1, dim),
        _randn(1, hidden),
        _randn(1, HC),
        _randn(hidden),
        _randn(down_rows, dim),
        _randn(dim, lora_rank),
    )
    with pytest.raises(AssertionError):
        hc_rdna4_mix(*args, EPS, HC, lora_rank)


def _gated_residual(
    shape: Shape, use_combine: bool, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.nn.Module, tuple[torch.Tensor, ...]]:
    """A GatedResidual with random weights, and (norm, down, up) weights."""
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=shape.hidden,
        hc_lowrank=shape.lora_rank,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
        params_dtype=dtype,
    )
    with torch.device("cuda"):
        module = hyperconnection.GatedResidual(config, use_combine=use_combine)
    down = (
        module.input_mix_weight_down_block_inject
        if use_combine
        else module.input_mix_weight_down
    ).weight
    weights = (module.hc_norm.weight, down, module.input_mix_weight_up.weight)
    with torch.no_grad():
        for w in weights:
            w.copy_(torch.randn_like(w) / (w.shape[-1] ** 0.5 if w.ndim > 1 else 1))
        # Checkpoints leave the 16-row alignment padding zero.
        down[shape.lora_rank + HC :] = 0
    module.process_weights_after_loading()
    return module, weights


def _run_sites(
    module: torch.nn.Module, weights: tuple[torch.Tensor, ...], num_tokens: int
) -> list[tuple[tuple, tuple]]:
    """combine_and_mix and mix on fresh inputs, as (outputs, reference args)."""
    dtype = weights[0].dtype
    hyper = weights[1].shape[-1]
    shape = Shape(hyper // HC, weights[2].shape[-1])
    residual = _randn(num_tokens, hyper).to(dtype)
    block_output = _randn(num_tokens, shape.hidden).to(dtype)
    injection = _injection(shape, num_tokens).to(dtype)
    with torch.no_grad():
        mixed = module.combine_and_mix(residual, block_output, injection)
        plain = module.mix(residual)
    return [
        (mixed, (residual, block_output, injection, *weights)),
        (plain, (residual, None, None, *weights)),
    ]


def _module_chain(
    module: torch.nn.Module,
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The GatedResidual chain on main, through the module's own projections."""
    eps, rank = module.config.rms_norm_eps, module.hc_lowrank
    if block_output is None:
        state = residual
        xn = grouped_gemma_rmsnorm(residual, module.hc_norm.weight, eps, HC)
    else:
        state, xn = hc_combine_norm(
            residual, block_output, injection, module.hc_norm.weight, eps, HC
        )
    injection_out = None
    if module.use_combine:
        down = module.input_mix_weight_down_block_inject(xn)
        lowrank, injection_out = down[:, :rank], down[:, rank : rank + HC]
    else:
        lowrank = module.input_mix_weight_down(xn)
    gate = module.input_mix_weight_up(hc_silu(lowrank, HC))
    return state, hc_gate_mix(xn, gate, HC), injection_out


class _LoRALike(torch.nn.Module):
    """Wraps a projection, as LoRA does, and adds a known nonzero delta."""

    def __init__(self, base: torch.nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + 0.125


# On RDNA4, mix and combine_and_mix run the fused kernels for 1 to 32 rows and
# main's chain above. A LoRA wrapper on either projection, batch invariance,
# fp16, the other shape, no workspace manager and other GPUs keep the chain.
@pytest.mark.parametrize(
    "mode",
    [
        "fused",
        "lora_up",
        "lora_down",
        "batch_invariant",
        "fp16",
        "shape",
        "no_workspace",
    ],
)
@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("num_tokens", [1, 32, 33])
def test_gated_residual_rdna4_dispatch(
    dist_init,
    workspace_init,
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    use_combine: bool,
    mode: str,
) -> None:
    if mode == "batch_invariant":
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    if mode == "no_workspace":
        reset_workspace_manager()
    set_random_seed(0)
    module, weights = _gated_residual(
        Shape(2560, 320) if mode == "shape" else Shape(2048, 256),
        use_combine,
        torch.float16 if mode == "fp16" else torch.bfloat16,
    )
    if module.hc_two_stage_max_tokens:
        pytest.skip("the AITER two-stage kernels take the combine sites here")
    eligible = _on_rdna4() and mode in ("fused", "lora_up", "lora_down")
    assert module.hc_rdna4_max_tokens == (32 if eligible else 0)
    if mode == "lora_up":
        module.input_mix_weight_up = _LoRALike(module.input_mix_weight_up)
    elif mode == "lora_down" and use_combine:
        module.input_mix_weight_down_block_inject = _LoRALike(
            module.input_mix_weight_down_block_inject
        )
    elif mode == "lora_down":
        module.input_mix_weight_down = _LoRALike(module.input_mix_weight_down)

    calls: list[int] = []

    def spy(residual, *args):
        calls.append(residual.shape[0])
        return hc_rdna4_mix(residual, *args)

    monkeypatch.setattr(hyperconnection, "hc_rdna4_mix", spy)
    runs = _run_sites(module, weights, num_tokens)

    fused = eligible and mode == "fused" and num_tokens <= 32
    assert calls == ([num_tokens] * 2 if fused else [])
    for actual, args in runs:
        if fused:
            _assert_site_close(actual, *args)
            continue
        with torch.no_grad():
            expected = _module_chain(module, *args[:3])
        for out, ref in zip(actual, expected):
            assert out is ref is None or torch.equal(out, ref)
        if mode.startswith("lora"):
            # The adapter's delta reaches the block input.
            assert not torch.equal(actual[1], _unfused_mix(*args)[1])


@rdna4_only
def test_gated_residual_rdna4_locked_workspace(dist_init, workspace_init) -> None:
    """Modules warmed up only above the cutoff still run the fused kernels once
    the workspace is locked: their counters are reserved at init."""
    set_random_seed(0)
    modules = [_gated_residual(Shape(2048, 256), c) for c in (True, False)]
    for module, weights in modules:
        _run_sites(module, weights, 33)
    lock_workspace()
    for module, weights in modules:
        for actual, args in _run_sites(module, weights, 1):
            _assert_site_close(actual, *args)


@rdna4_only
def test_gated_residual_rdna4_graph_replay(dist_init, workspace_init) -> None:
    """Graph replays reuse the counters, so each must leave them at zero."""
    set_random_seed(0)
    module, weights = _gated_residual(Shape(2048, 256), use_combine=True)
    inputs = [
        (_randn(4, 4 * 2048), _randn(4, 2048), _injection(Shape(2048, 256), 4))
        for _ in range(2)
    ]
    with torch.no_grad():
        expected = [module.combine_and_mix(*x) for x in inputs]
        static = (*(t.clone() for t in inputs[0][:2]), _injection(Shape(2048, 256), 4))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = module.combine_and_mix(*static)
    lock_workspace()
    for i in (1, 0, 1):
        for s, x in zip(static, inputs[i]):
            s.copy_(x)
        graph.replay()
        for out, ref in zip(outputs, expected[i]):
            torch.testing.assert_close(out, ref, atol=0, rtol=0)


def _run_hc_sp(rank: int, port: int) -> None:
    from unittest.mock import patch

    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    torch.accelerator.set_device_index(rank)
    config = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=2, enable_hc_sp=True)
    )
    init_distributed_environment(
        world_size=2,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    try:
        init_workspace_manager(torch.device(f"cuda:{rank}"))
        with (
            set_current_vllm_config(config),
            torch.device(f"cuda:{rank}"),
            torch.no_grad(),
        ):
            initialize_model_parallel(tensor_model_parallel_size=2)
            set_random_seed(0)
            module, weights = _gated_residual(Shape(2048, 256), use_combine=True)
            calls: list[int] = []

            def spy(residual, *args):
                calls.append(residual.shape[0])
                return hc_rdna4_mix(residual, *args)

            # 63 and 64 tokens leave 32 rows a rank (63 with a padding row);
            # 66 leaves 33.
            for num_tokens, fused in ((63, True), (64, True), (66, False)):
                set_random_seed(num_tokens)
                full = (
                    _randn(num_tokens, 4 * 2048),
                    _randn(num_tokens, 2048),
                    _injection(Shape(2048, 256), num_tokens),
                )
                calls.clear()
                with patch.object(hyperconnection, "hc_rdna4_mix", spy):
                    local = module.combine_and_mix(*(sp_shard(x) for x in full))
                assert calls == ([32] if fused else [])
                gathered = tuple(
                    sp_all_gather(x.contiguous())[:num_tokens] for x in local
                )
                _assert_site_close(gathered, *full, *weights)
    finally:
        reset_workspace_manager()
        cleanup_dist_env_and_memory()


@rdna4_only
@multi_gpu_test(num_gpus=2)
def test_gated_residual_rdna4_hc_sp() -> None:
    """Under HC sequence parallelism the cutoff counts the rows of each rank,
    so TP 2 runs the fused kernels up to 64 tokens."""
    import torch.multiprocessing as mp

    from vllm.utils.network_utils import get_open_port

    mp.spawn(_run_hc_sp, args=(get_open_port(),), nprocs=2)
