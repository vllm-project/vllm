# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-free dispatch and warmup tests for the SM12x ll_fp32w router path."""

import pytest
import torch

from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)


class _Platform:
    def __init__(self, *, capability: int, is_cuda: bool = True):
        self._capability = capability
        self._is_cuda = is_cuda

    def is_cuda(self) -> bool:
        return self._is_cuda

    def is_rocm(self) -> bool:
        return False

    def is_device_capability(self, capability) -> bool:
        if isinstance(capability, tuple):
            return self._capability == capability[0] * 10 + capability[1]
        return self._capability == capability

    def is_device_capability_family(self, capability: int) -> bool:
        return self._capability // 10 == capability // 10


class _DummyQuantMethod(QuantizeMethodBase):
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        layer.register_parameter("qweight", None)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.zeros(x.shape[0], layer.output_size, dtype=x.dtype)


class _DummyQuantConfig(QuantizationConfig):
    def get_name(self):
        return "dummy"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        return _DummyQuantMethod()


def _make_router_gate_linear(
    monkeypatch,
    *,
    capability: int = 120,
    is_cuda: bool = True,
    input_size: int = 4096,
    output_size: int = 128,
    bias: bool = False,
    params_dtype: torch.dtype | None = torch.float32,
    out_dtype: torch.dtype | None = torch.float32,
    force_fp32_compute: bool = False,
    quant_config: QuantizationConfig | None = None,
    batch_invariant: bool = False,
    ll_fp32w_available: bool = True,
    gate_cls=None,
):
    for target in (
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_world_size", lambda: 1)

    from vllm.model_executor.layers.fused_moe.router import gate_linear

    monkeypatch.setattr(
        gate_linear,
        "current_platform",
        _Platform(capability=capability, is_cuda=is_cuda),
    )
    monkeypatch.setattr(gate_linear.envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.is_available",
        lambda: ll_fp32w_available,
    )
    cls = gate_cls or gate_linear.GateLinear
    return cls(
        input_size=input_size,
        output_size=output_size,
        bias=bias,
        out_dtype=out_dtype,
        params_dtype=params_dtype,
        force_fp32_compute=force_fp32_compute,
        quant_config=quant_config,
    )


@pytest.mark.parametrize("capability", [120, 121])
@pytest.mark.parametrize(
    ("input_size", "output_size"),
    [(2048, 64), (3072, 256), (4096, 128), (7168, 384)],
)
def test_sm12x_gate_linear_enables_ll_fp32w_for_router_shapes(
    monkeypatch, capability, input_size, output_size
):
    gate = _make_router_gate_linear(
        monkeypatch,
        capability=capability,
        input_size=input_size,
        output_size=output_size,
    )

    assert not gate.allow_specialized_router_gemm
    assert not gate.allow_fp32_router_gemm
    assert not gate.allow_bf16x3_router_gemm
    assert not gate.allow_ll_bf16_gemm
    assert gate.allow_ll_fp32w_gemm
    assert gate._ll_fp32w_max_tokens == 16
    assert gate._ll_fp32w_fp32_max_tokens == 4


def test_sm120_gate_linear_set_out_dtype_enables_ll_fp32w_and_warmup(
    monkeypatch,
):
    warmup_calls = []

    def record_warmup(*, shapes, m_values, a_dtypes):
        warmup_calls.append((tuple(shapes), list(m_values), tuple(a_dtypes)))

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w."
        "LL_FP32W_GEMM_KERNEL.register_warmup",
        record_warmup,
    )
    gate = _make_router_gate_linear(monkeypatch, out_dtype=None)
    assert not gate.allow_ll_fp32w_gemm
    assert warmup_calls == []

    gate.set_out_dtype(torch.float32)

    assert gate.allow_ll_fp32w_gemm
    assert gate._ll_fp32w_max_tokens == 16
    assert gate._ll_fp32w_fp32_max_tokens == 4
    assert warmup_calls == [
        (((4096, 128),), list(range(1, 17)), (torch.bfloat16,)),
        (((4096, 128),), list(range(1, 5)), (torch.float32,)),
    ]


def test_sm120_gate_linear_set_out_dtype_non_fp32_keeps_ll_fp32w_off(
    monkeypatch,
):
    gate = _make_router_gate_linear(monkeypatch, out_dtype=None)
    gate.set_out_dtype(torch.bfloat16)
    assert not gate.allow_ll_fp32w_gemm


def test_sm120_gate_linear_force_fp32_compute_enables_ll_fp32w(monkeypatch):
    gate = _make_router_gate_linear(
        monkeypatch,
        params_dtype=torch.bfloat16,
        force_fp32_compute=True,
    )
    assert gate.weight.dtype == torch.float32
    assert gate.allow_ll_fp32w_gemm
    assert gate._ll_fp32w_max_tokens == 16


@pytest.mark.parametrize("override", [24, 32])
def test_sm120_gate_linear_respects_subclass_max_tokens_override(monkeypatch, override):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    class _CustomGateLinear(GateLinear):
        LL_FP32W_MAX_TOKENS = override

    gate = _make_router_gate_linear(monkeypatch, gate_cls=_CustomGateLinear)
    assert gate.allow_ll_fp32w_gemm
    assert gate._ll_fp32w_max_tokens == override
    assert gate._ll_fp32w_fp32_max_tokens == 4

    class _PlainSubclass(GateLinear):
        pass

    plain = _make_router_gate_linear(monkeypatch, gate_cls=_PlainSubclass)
    assert plain.allow_ll_fp32w_gemm
    assert plain._ll_fp32w_max_tokens == 16
    assert plain._ll_fp32w_fp32_max_tokens == 4


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"bias": True},),
        ({"params_dtype": torch.bfloat16},),
        ({"out_dtype": torch.bfloat16},),
        ({"batch_invariant": True},),
        ({"ll_fp32w_available": False},),
        ({"capability": 89},),
        ({"capability": 110},),
        ({"is_cuda": False},),
        ({"quant_config": _DummyQuantConfig()},),
    ],
)
def test_sm120_gate_linear_ll_fp32w_guards(monkeypatch, kwargs):
    gate = _make_router_gate_linear(monkeypatch, **kwargs)
    assert not gate.allow_ll_fp32w_gemm


def test_sm120_gate_linear_dispatch_limits_and_edge_cases(monkeypatch):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import (
        ll_fp32w_router_gemm_dispatch_impl,
    )

    gate = _make_router_gate_linear(monkeypatch, input_size=3072, output_size=256)
    gate.weight.data.normal_(0.0, 0.02)
    calls = []

    def fake_ll_fp32w(x, weight):
        assert x.is_contiguous()
        calls.append(("ll_fp32w", x.shape[0], x.dtype))
        return torch.zeros(x.shape[0], weight.shape[0], dtype=torch.float32)

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
        fake_ll_fp32w,
    )

    def _run(x: torch.Tensor) -> torch.Tensor:
        return ll_fp32w_router_gemm_dispatch_impl(
            x,
            gate.weight,
            gate._ll_fp32w_max_tokens,
            gate._ll_fp32w_fp32_max_tokens,
            gate.allow_bf16x3_router_gemm,
        )

    # BF16: M=16 dispatches ll_fp32w, M=17 falls back to F.linear.
    out_16 = _run(torch.randn(16, 3072, dtype=torch.bfloat16))
    assert out_16.shape == (16, 256)
    assert out_16.dtype == torch.float32
    assert calls == [("ll_fp32w", 16, torch.bfloat16)]

    out_17 = _run(torch.randn(17, 3072, dtype=torch.bfloat16))
    assert out_17.shape == (17, 256)
    assert out_17.dtype == torch.float32
    assert len(calls) == 1

    # FP32 activations: M=4 dispatches ll_fp32w, M=5 falls back to F.linear.
    out_f32_4 = _run(torch.randn(4, 3072, dtype=torch.float32))
    assert out_f32_4.shape == (4, 256)
    assert len(calls) == 2
    assert calls[-1] == ("ll_fp32w", 4, torch.float32)

    out_f32_5 = _run(torch.randn(5, 3072, dtype=torch.float32))
    assert out_f32_5.shape == (5, 256)
    assert len(calls) == 2

    # Non-contiguous 2D tensor is made contiguous before kernel dispatch.
    x_nc = torch.randn(4, 6144, dtype=torch.bfloat16)[:, ::2]
    assert not x_nc.is_contiguous()
    out_nc = _run(x_nc)
    assert out_nc.shape == (4, 256)
    assert len(calls) == 3

    # Empty batch (M=0) returns empty output without invoking kernel.
    out_0 = _run(torch.empty(0, 3072, dtype=torch.bfloat16))
    assert out_0.shape == (0, 256)
    assert out_0.dtype == torch.float32
    assert len(calls) == 3

    # 3D tensor falls back to F.linear without invoking 2D kernel.
    out_3d = _run(torch.randn(2, 3, 3072, dtype=torch.bfloat16))
    assert out_3d.shape == (2, 3, 256)
    assert out_3d.dtype == torch.float32
    assert len(calls) == 3


def test_sm120_gate_linear_forward_calls_custom_op(monkeypatch):
    """GateLinear.forward routes Tier 3 through the registered custom op."""
    gate = _make_router_gate_linear(monkeypatch, input_size=64, output_size=16)
    op_calls = []

    def fake_op(x, weight, max_tokens, fp32_max_tokens, allow_bf16x3):
        op_calls.append((x.shape[0], max_tokens, fp32_max_tokens, allow_bf16x3))
        return torch.full((x.shape[0], weight.shape[0]), 7.0, dtype=torch.float32)

    monkeypatch.setattr(torch.ops.vllm, "ll_fp32w_router_gemm_dispatch", fake_op)
    out, bias = gate(torch.randn(8, 64, dtype=torch.bfloat16))
    assert bias is None
    assert out.shape == (8, 16)
    assert torch.all(out == 7.0)
    assert op_calls == [(8, 16, 4, False)]


def test_ll_fp32w_dispatch_bf16x3_fallback_makes_noncontiguous_contiguous(
    monkeypatch,
):
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.router import gate_linear

    gate = _make_router_gate_linear(
        monkeypatch, capability=100, input_size=64, output_size=16
    )
    gate.weight.data.normal_(0.0, 0.02)
    seen = []

    def fake_bf16x3(x, weight):
        assert x.is_contiguous()
        seen.append(x.shape)
        return torch.nn.functional.linear(x.float(), weight)

    monkeypatch.setattr(
        gate_linear,
        "bf16x3_router_gemm_module",
        lambda: SimpleNamespace(_bf16x3_router_gemm=fake_bf16x3),
    )
    x_nc = torch.randn(33, 128, dtype=torch.bfloat16)[:, ::2]
    assert not x_nc.is_contiguous()
    out = gate_linear.ll_fp32w_router_gemm_dispatch_impl(
        x_nc,
        gate.weight,
        gate._ll_fp32w_max_tokens,
        gate._ll_fp32w_fp32_max_tokens,
        True,
    )
    assert seen == [(33, 64)]
    assert torch.allclose(out, torch.nn.functional.linear(x_nc.float(), gate.weight))


def test_sm100_gate_linear_keeps_m32_limit_and_warmup(monkeypatch):
    warmup_calls = []

    def record_warmup(*, shapes, m_values, a_dtypes):
        warmup_calls.append((tuple(shapes), list(m_values), tuple(a_dtypes)))

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w."
        "LL_FP32W_GEMM_KERNEL.register_warmup",
        record_warmup,
    )
    gate = _make_router_gate_linear(
        monkeypatch, capability=100, input_size=4096, output_size=128
    )

    assert gate.allow_specialized_router_gemm
    assert gate.allow_ll_fp32w_gemm
    assert gate._ll_fp32w_max_tokens == 32
    assert gate._ll_fp32w_fp32_max_tokens == 32
    assert warmup_calls == [
        (((4096, 128),), list(range(1, 33)), (torch.bfloat16, torch.float32))
    ]
