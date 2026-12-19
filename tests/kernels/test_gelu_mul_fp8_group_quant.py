# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GeluAndMul (erf GELU) fused with dynamic 1x128 group FP8 quantization,
against the unfused path it replaces on ROCm: Inductor's kernel for the native
GeluAndMul (BF16 out), then AITER's per_1x128 quant."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.utils import opcheck
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.activation import GeluAndMul
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.model_executor.kernels.linear.fp8.aiter import (  # noqa: E402
    AiterFp8BlockLinearKernel,
)
from vllm.model_executor.layers.fusion.fused_act_quant import (  # noqa: E402
    maybe_fused_act_quant,
)
from vllm.model_executor.layers.fusion.gelu_mul_fp8_group_quant import (  # noqa: E402
    gelu_mul_fp8_group128_quant,
)

FP8 = current_platform.fp8_dtype()


def _gelu_mul(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return F.gelu(x[..., :d], approximate="none") * x[..., d:]


_gelu_mul_compiled = torch.compile(_gelu_mul, dynamic=True)


def _unfused(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pytest.importorskip("aiter")
    from vllm._aiter_ops import _rocm_aiter_group_fp8_quant_impl

    return _rocm_aiter_group_fp8_quant_impl(_gelu_mul_compiled(x), 128)


def _input(m: int, d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, 2 * d), device="cuda", generator=g)
    # rows over several decades, a few outliers per group, zero rows
    x = x * torch.exp(torch.randn((m, 1), device="cuda", generator=g))
    spikes = torch.rand((m, 2 * d), device="cuda", generator=g) < 1e-4
    x = torch.where(spikes, x * 40.0, x)
    if m > 3:
        x[1, : d // 2] = 0.0
        x[2, d:] = 0.0
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("m", [1, 6, 7, 64, 65, 191, 1024, 1025, 4097])
@pytest.mark.parametrize("d", [128, 1664, 5376, 21504])
@torch.inference_mode()
def test_gelu_mul_fp8_group_quant(m: int, d: int):
    x = _input(m, d, seed=m + d)
    q, s = torch.ops.vllm.gelu_mul_fp8_group_quant(x)
    q_ref, s_ref = _unfused(x)

    assert q.dtype == FP8 and q.shape == (m, d)
    assert s.dtype == torch.float32 and s.shape == (m, d // 128)
    assert s.is_contiguous()
    if FP8 == torch.float8_e4m3fnuz:
        # gfx942: the same bytes and scales as the unfused path
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s, s_ref)
    else:
        torch.testing.assert_close(s, s_ref, rtol=1e-6, atol=0)
        deq = q.float() * s.repeat_interleave(128, dim=1)
        deq_ref = q_ref.float() * s_ref.repeat_interleave(128, dim=1)
        torch.testing.assert_close(deq, deq_ref, rtol=0.07, atol=1e-6)
    opcheck(torch.ops.vllm.gelu_mul_fp8_group_quant, (x,), cond=m == 7 and d == 128)


@torch.inference_mode()
def test_every_bf16_gate_value():
    """All 65,536 BF16 gate values: every group whose BF16 product is finite
    matches the unfused path."""
    if FP8 != torch.float8_e4m3fnuz:
        pytest.skip("bitwise on float8_e4m3fnuz")
    gates = (
        torch.arange(65536, dtype=torch.int32, device="cuda")
        .to(torch.int16)
        .view(torch.bfloat16)
        .reshape(4, 16384)
    )
    for up in (1.0, -3.0, 0.37):
        x = torch.cat([gates, torch.full_like(gates, up)], dim=1).contiguous()
        q_ref, s_ref = _unfused(x)
        finite = torch.isfinite(_gelu_mul_compiled(x).float())
        finite = finite.reshape(4, -1, 128).all(dim=2)
        q, s = torch.ops.vllm.gelu_mul_fp8_group_quant(x)
        dq = q.view(torch.uint8) != q_ref.view(torch.uint8)
        dq = dq.reshape(4, -1, 128).any(dim=2)
        assert not ((dq | (s != s_ref)) & finite).any()


@torch.inference_mode()
def test_producer_shapes():
    x = _input(2 * 17, 1024).view(2, 17, 2048)
    qa = gelu_mul_fp8_group128_quant(x, None)
    assert isinstance(qa, QuantizedActivation)
    assert qa.quant_key == kFp8Dynamic128Sym
    assert qa.orig_shape == (2, 17, 1024) and qa.data.shape == (2, 17, 1024)
    assert qa.scale.shape == (2, 17, 8)
    q_ref, s_ref = torch.ops.vllm.gelu_mul_fp8_group_quant(x.view(34, 2048))
    assert torch.equal(qa.data.view(34, 1024).view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(qa.scale.view(34, 8), s_ref)


def _aiter_block_linear() -> torch.nn.Module:
    linear = torch.nn.Module()
    linear._input_quant_key = kFp8Dynamic128Sym
    kernel = AiterFp8BlockLinearKernel.__new__(AiterFp8BlockLinearKernel)
    linear.quant_method = SimpleNamespace(fp8_linear=kernel)
    return linear


@pytest.mark.parametrize(
    "custom_ops, fused", [(["none"], True), (["all"], False)], ids=["native", "hip"]
)
@pytest.mark.parametrize("approximate", ["none", "tanh"])
@torch.inference_mode()
def test_maybe_fused_act_quant_gelu_group128(custom_ops, fused, approximate):
    """The native GeluAndMul (erf on ROCm for either approximate value) into
    AITER's block-scaled GEMM fuses; its custom kernel does not."""
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE, custom_ops=custom_ops
        )
    )
    with set_current_vllm_config(config):
        act = GeluAndMul(approximate=approximate)
        x = _input(7, 256)
        expected = act(x)
        actual = maybe_fused_act_quant(act, x, _aiter_block_linear())
        other = maybe_fused_act_quant(act, x, torch.nn.Module())

    assert isinstance(other, torch.Tensor)
    if fused:
        assert isinstance(actual, QuantizedActivation)
        assert actual.quant_key == kFp8Dynamic128Sym
        q, s = torch.ops.vllm.gelu_mul_fp8_group_quant(x)
        assert torch.equal(actual.data.view(torch.uint8), q.view(torch.uint8))
        assert torch.equal(actual.scale, s)
    else:
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
