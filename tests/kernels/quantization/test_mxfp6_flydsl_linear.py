# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP6-activation dense linear kernels on aiter's FlyDSL MX GEMM (gfx950).

CPU tests: kernel priority and `can_implement` with a stand-in for the aiter
module. GPU tests (ROCm gfx950, aiter with `aiter.ops.flydsl.mxfp6_linear`):
every weight x activation pair against a pure-torch reference
(tests/kernels/mx_reference.py).
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.mx_reference import (
    dequant_weight,
    quant_dequant_act,
    random_packed_weight,
)
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_MXFP4_KERNELS,
    _POSSIBLE_MXFP6_KERNELS,
    _POSSIBLE_MXFP8_KERNELS,
    AiterFlyDSLMxfp4LinearKernel,
    AiterFlyDSLMxfp6LinearKernel,
    AiterFlyDSLMxfp8Fp6LinearKernel,
    EmulationMxfp6LinearKernel,
    MxFp4LinearLayerConfig,
    MxFp6LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp4.emulation import (
    EmulationMxfp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp6 import aiter_flydsl
from vllm.model_executor.kernels.linear.mxfp6.aiter_flydsl import (
    flydsl_mx_linear_formats,
)
from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E2M3Dynamic,
    kMxfp6E2M3Static,
    kMxfp6E3M2Dynamic,
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import PlatformEnum

WEIGHTS = {
    "e2m1": kMxfp4Static,
    "e2m3": kMxfp6E2M3Static,
    "e3m2": kMxfp6E3M2Static,
    "e4m3": kMxfp8Static,
}
ACTIVATIONS = {
    "e2m3": kMxfp6E2M3Dynamic,
    "e3m2": kMxfp6E3M2Dynamic,
    "e4m3": kMxfp8Dynamic,
}
# (weight, activation) pairs the FlyDSL GEMM takes: at least one MXFP6 operand,
# the MXFP6-activation or MXFP6-weight side of the matrix. This is the grid of
# pairs vLLM may claim; aiter itself has no kernel for (e4m3, e3m2), which the
# GPU test below skips through `mx_linear_supported`.
PAIRS = [
    (w, a)
    for w in WEIGHTS
    for a in ACTIVATIONS
    if (w in ("e2m3", "e3m2") or a in ("e2m3", "e3m2"))
]


def _fake_aiter_module(supported=lambda w, a: True):
    return SimpleNamespace(mx_linear_supported=supported)


@pytest.fixture
def fake_aiter(monkeypatch):
    monkeypatch.setattr(aiter_flydsl, "_flydsl_mx_linear", _fake_aiter_module)


@pytest.mark.cpu_test
def test_registered_before_emulation_on_rocm():
    for table, real in (
        (_POSSIBLE_MXFP4_KERNELS, AiterFlyDSLMxfp4LinearKernel),
        (_POSSIBLE_MXFP6_KERNELS, AiterFlyDSLMxfp6LinearKernel),
        (_POSSIBLE_MXFP8_KERNELS, AiterFlyDSLMxfp8Fp6LinearKernel),
    ):
        kernels = table[PlatformEnum.ROCM]
        assert real in kernels
        for k in kernels:
            if k.__name__.startswith("Emulation"):
                assert kernels.index(real) < kernels.index(k)
    assert EmulationMxfp6LinearKernel in _POSSIBLE_MXFP6_KERNELS[PlatformEnum.ROCM]
    assert EmulationMxfp4LinearKernel in _POSSIBLE_MXFP4_KERNELS[PlatformEnum.ROCM]


@pytest.mark.cpu_test
def test_unsupported_without_aiter_module(monkeypatch):
    # An installed aiter that has the module must not change the outcome.
    monkeypatch.setattr(
        aiter_flydsl, "_flydsl_mx_linear", lambda: "the aiter module is missing"
    )
    ok, reason = AiterFlyDSLMxfp6LinearKernel.is_supported()
    assert not ok and reason
    assert flydsl_mx_linear_formats(kMxfp6E2M3Static, kMxfp6E2M3Dynamic) is None


@pytest.mark.cpu_test
@pytest.mark.parametrize("w,a", PAIRS)
def test_formats_for_every_pair(fake_aiter, w, a):
    assert flydsl_mx_linear_formats(WEIGHTS[w], ACTIVATIONS[a]) == (w, a)


@pytest.mark.cpu_test
def test_pairs_without_mxfp6_are_not_claimed(fake_aiter):
    # W4A4, W4A8 (MXFP8 activations), W8A8 and weight-only keep their kernels
    assert flydsl_mx_linear_formats(kMxfp4Static, kMxfp4Dynamic) is None
    assert flydsl_mx_linear_formats(kMxfp4Static, kMxfp8Dynamic) is None
    assert flydsl_mx_linear_formats(kMxfp8Static, kMxfp8Dynamic) is None
    assert flydsl_mx_linear_formats(kMxfp6E2M3Static, None) is None


@pytest.mark.cpu_test
def test_can_implement_follows_aiter_support(monkeypatch):
    monkeypatch.setattr(
        aiter_flydsl,
        "_flydsl_mx_linear",
        lambda: _fake_aiter_module(lambda w, a: (w, a) == ("e2m1", "e2m3")),
    )
    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.bfloat16)
    ok, _ = AiterFlyDSLMxfp4LinearKernel.can_implement(
        MxFp4LinearLayerConfig(activation_quant_key=kMxfp6E2M3Dynamic)
    )
    assert ok
    ok, reason = AiterFlyDSLMxfp4LinearKernel.can_implement(
        MxFp4LinearLayerConfig(activation_quant_key=kMxfp6E3M2Dynamic)
    )
    assert not ok and reason
    ok, _ = AiterFlyDSLMxfp6LinearKernel.can_implement(
        MxFp6LinearLayerConfig(kMxfp6E2M3Static, kMxfp6E2M3Dynamic)
    )
    assert not ok
    ok, reason = AiterFlyDSLMxfp8Fp6LinearKernel.can_implement(
        Mxfp8LinearLayerConfig((64, 64), bmm_batch_size=2)
    )
    assert not ok and "batched" in reason


def _make_kernel(w_fmt, a_fmt, n, k):
    wk, ak = WEIGHTS[w_fmt], ACTIVATIONS[a_fmt]
    if w_fmt == "e2m1":
        return AiterFlyDSLMxfp4LinearKernel(MxFp4LinearLayerConfig(ak))
    if w_fmt == "e4m3":
        return AiterFlyDSLMxfp8Fp6LinearKernel(Mxfp8LinearLayerConfig((n, k), None, ak))
    return AiterFlyDSLMxfp6LinearKernel(MxFp6LinearLayerConfig(wk, ak))


_AITER_REASON = aiter_flydsl._flydsl_mx_linear()
requires_flydsl = pytest.mark.skipif(
    isinstance(_AITER_REASON, str),
    reason=f"FlyDSL MX linear unavailable: {_AITER_REASON}",
)


@requires_flydsl
@pytest.mark.parametrize("w_fmt,a_fmt", PAIRS)
@pytest.mark.parametrize("m", [1, 16, 130])
@pytest.mark.parametrize("n,k", [(512, 1024), (6144, 2048)])
def test_flydsl_mx_linear_matches_reference(w_fmt, a_fmt, m, n, k):
    if not aiter_flydsl._flydsl_mx_linear().mx_linear_supported(w_fmt, a_fmt):
        pytest.skip(f"aiter: no FlyDSL MX GEMM for W {w_fmt} x A {a_fmt}")
    torch.manual_seed(0)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        w, s = random_packed_weight((n,), k, w_fmt, "cuda")
        layer = torch.nn.Module()
        layer.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
        layer.register_parameter(
            "weight_scale", torch.nn.Parameter(s, requires_grad=False)
        )
        kernel = _make_kernel(w_fmt, a_fmt, n, k)
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        expected = F.linear(
            quant_dequant_act(x.float(), a_fmt), dequant_weight(w, s, w_fmt)
        )
        kernel.process_weights_after_loading(layer)
        y = kernel.apply_weights(layer, x)
    finally:
        torch.set_default_dtype(prev)
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    rel = (y.float() - expected).norm() / expected.norm()
    assert rel < 2e-2, f"relative error {rel:.4f}"
