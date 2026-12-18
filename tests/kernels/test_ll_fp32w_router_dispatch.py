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
    return gate_linear.GateLinear(
        input_size=input_size,
        output_size=output_size,
        bias=bias,
        out_dtype=out_dtype,
        params_dtype=params_dtype,
        force_fp32_compute=force_fp32_compute,
        quant_config=quant_config,
    )


@pytest.mark.parametrize(
    ("input_size", "output_size"),
    [(2048, 64), (3072, 256), (4096, 128), (7168, 384)],
)
def test_sm120_gate_linear_enables_ll_fp32w_for_router_shapes(
    monkeypatch, input_size, output_size
):
    gate = _make_router_gate_linear(
        monkeypatch, input_size=input_size, output_size=output_size
    )

    assert not gate.allow_specialized_router_gemm
    assert not gate.allow_fp32_router_gemm
    assert not gate.allow_bf16x3_router_gemm
    assert not gate.allow_ll_bf16_gemm
    assert gate.allow_ll_fp32w_gemm
    assert gate.LL_FP32W_MAX_TOKENS == gate.SM120_LL_FP32W_MAX_TOKENS == 16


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
    assert gate.LL_FP32W_MAX_TOKENS == 16
    assert warmup_calls == [
        (((4096, 128),), list(range(1, 17)), (torch.bfloat16, torch.float32))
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
    assert gate.LL_FP32W_MAX_TOKENS == 16


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"bias": True},),
        ({"params_dtype": torch.bfloat16},),
        ({"out_dtype": torch.bfloat16},),
        ({"batch_invariant": True},),
        ({"ll_fp32w_available": False},),
        ({"capability": 89},),
        ({"is_cuda": False},),
        ({"quant_config": _DummyQuantConfig()},),
    ],
)
def test_sm120_gate_linear_ll_fp32w_guards(monkeypatch, kwargs):
    gate = _make_router_gate_linear(monkeypatch, **kwargs)
    assert not gate.allow_ll_fp32w_gemm


def test_sm120_gate_linear_dispatch_limit(monkeypatch):
    gate = _make_router_gate_linear(monkeypatch, input_size=3072, output_size=256)
    calls = []

    def fake_ll_fp32w(x, weight):
        calls.append(("ll_fp32w", x.shape[0]))
        return torch.zeros(x.shape[0], weight.shape[0], dtype=torch.float32)

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
        fake_ll_fp32w,
    )

    out_16, bias_16 = gate(torch.randn(16, 3072, dtype=torch.bfloat16))
    assert bias_16 is None
    assert out_16.shape == (16, 256)
    assert out_16.dtype == torch.float32
    assert calls == [("ll_fp32w", 16)]

    out_17, bias_17 = gate(torch.randn(17, 3072, dtype=torch.bfloat16))
    assert bias_17 is None
    assert out_17.shape == (17, 256)
    assert out_17.dtype == torch.float32
    assert calls == [("ll_fp32w", 16)]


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
    assert gate.LL_FP32W_MAX_TOKENS == 32
    assert warmup_calls == [
        (((4096, 128),), list(range(1, 33)), (torch.bfloat16, torch.float32))
    ]
