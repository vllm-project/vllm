# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1's amd_kernels routes: host route resolution, prerequisites,
and gfx950 kernel glue smoke tests."""

import sys

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import AmdKernelsConfig
from vllm.model_executor import amd_kernels_routes
from vllm.models.minimax_m3.amd import akr_config
from vllm.platforms import current_platform


@pytest.fixture
def routes(monkeypatch):
    """Resolve MiniMax-M3.1 routes from a config, as model build does."""
    monkeypatch.setattr(amd_kernels_routes, "available", lambda: True)

    def set_routes(enabled: bool = True, disabled=()):
        akr_config._ROUTES.reset()
        cfg = VllmConfig(
            kernel_config=KernelConfig(
                amd_kernels=AmdKernelsConfig(
                    enabled=enabled, disabled_routes=list(disabled)
                )
            )
        )
        with set_current_vllm_config(cfg):
            return akr_config.routes()

    yield set_routes
    akr_config._ROUTES.reset()


def test_all_routes_on_by_default(routes):
    active = routes()
    assert active == frozenset(akr_config.ROUTES)
    for name in akr_config.ROUTES:
        assert akr_config.on(name)


def test_disabled_flag_turns_off_all_routes(routes):
    assert routes(enabled=False) == frozenset()
    for name in akr_config.ROUTES:
        assert not akr_config.on(name)


def test_route_prerequisites_cascade(routes):
    # Disabling attention turns off indexer; disabling moe turns off norm.
    assert "indexer" not in routes(disabled=["attention"])
    active = routes(disabled=["moe"])
    assert "norm" not in active
    assert "gemm" in active


def test_off_routes_without_amd_kernels_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "amd_kernels", None)
    amd_kernels_routes.available.cache_clear()
    akr_config._ROUTES.reset()
    try:
        with set_current_vllm_config(VllmConfig()):
            assert akr_config.routes() == frozenset()
    finally:
        akr_config._ROUTES.reset()
        amd_kernels_routes.available.cache_clear()


def test_akr_gemm_binds_locally_without_global_registry(routes, monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear import _POSSIBLE_MXFP8_KERNELS
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )
    from vllm.models.minimax_m3.amd import akr_gemm
    from vllm.platforms import PlatformEnum

    assert (
        akr_gemm.AkrMxfp8LinearKernel not in _POSSIBLE_MXFP8_KERNELS[PlatformEnum.ROCM]
    )
    routes(enabled=True)
    cfg = Mxfp8LinearLayerConfig(weight_shape=(2560, 6144))
    monkeypatch.setattr(
        RocmDotScaledMxfp8LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    monkeypatch.setattr(
        akr_gemm.AkrMxfp8LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    monkeypatch.setattr(
        akr_gemm.AkrMxfp8LinearKernel,
        "can_implement",
        classmethod(lambda cls, c: (c.weight_shape == (2560, 6144), None)),
    )
    layer = torch.nn.Module()
    layer.scheme = SimpleNamespace(ocp_mx_linear=RocmDotScaledMxfp8LinearKernel(cfg))
    assert akr_gemm.mark_akr_linear(layer)
    assert isinstance(layer.scheme.ocp_mx_linear, akr_gemm.AkrMxfp8LinearKernel)
    assert akr_gemm.is_akr_layer(layer)
    assert not layer.scheme.ocp_mx_linear.supports_quantized_input(layer)


def test_akr_gemm_skips_requantization_source(routes, monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear.requantization_source import (
        FakeMxFp8LinearKernel,
    )
    from vllm.models.minimax_m3.amd import akr_gemm

    routes(enabled=True)
    assert akr_config.on("gemm")
    monkeypatch.setattr(
        akr_gemm.AkrMxfp8LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    layer = torch.nn.Module()
    source = FakeMxFp8LinearKernel()
    layer.scheme = SimpleNamespace(ocp_mx_linear=source)

    assert not akr_gemm.mark_akr_linear(layer)
    assert layer.scheme.ocp_mx_linear is source
    assert not akr_gemm.is_akr_layer(layer)


def test_akr_gemm_backs_off_under_monokernel(routes, monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )
    from vllm.models.minimax_m3.amd import akr_gemm

    routes(enabled=True)
    monkeypatch.setattr(
        RocmDotScaledMxfp8LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    monkeypatch.setattr(
        akr_gemm.AkrMxfp8LinearKernel,
        "can_implement",
        classmethod(lambda cls, c: (c.weight_shape == (2560, 6144), None)),
    )

    cfg = Mxfp8LinearLayerConfig(weight_shape=(2560, 6144))
    mono_cfg = VllmConfig(kernel_config=KernelConfig(monokernel=True))
    with set_current_vllm_config(mono_cfg):
        ok, reason = akr_gemm.AkrMxfp8LinearKernel.is_supported()
        assert not ok
        assert reason is not None and "monokernel" in reason
        stock = RocmDotScaledMxfp8LinearKernel(cfg)
        layer = torch.nn.Module()
        layer.scheme = SimpleNamespace(ocp_mx_linear=stock)
        assert not akr_gemm.mark_akr_linear(layer)
        assert layer.scheme.ocp_mx_linear is stock
        assert not akr_gemm.is_akr_layer(layer)

    stock_cfg = VllmConfig(kernel_config=KernelConfig(monokernel=False))
    with set_current_vllm_config(stock_cfg):
        ok, reason = akr_gemm.AkrMxfp8LinearKernel.is_supported()
        assert ok, reason
        assert reason is None
        layer = torch.nn.Module()
        layer.scheme = SimpleNamespace(
            ocp_mx_linear=RocmDotScaledMxfp8LinearKernel(cfg)
        )
        assert akr_gemm.mark_akr_linear(layer)
        assert isinstance(layer.scheme.ocp_mx_linear, akr_gemm.AkrMxfp8LinearKernel)
        assert akr_gemm.is_akr_layer(layer)


@pytest.mark.skipif(
    not (
        current_platform.is_rocm()
        and torch.cuda.is_available()
        and amd_kernels_routes.available()
    ),
    reason="requires ROCm gfx950 GPU with amd_kernels installed",
)
def test_gfx950_core_route_entries_available(routes):
    from vllm.models.minimax_m3.amd import akr_arnorm, akr_attn, akr_gemm

    routes(enabled=True)
    ok, reason = akr_gemm.AkrMxfp8LinearKernel.is_supported()
    assert ok, reason
    assert (2560, 6144) in akr_gemm._gemm().tuned_shapes(torch.bfloat16)
    assert akr_arnorm._lib().unsupported_reason(4, 6144) is None
    assert callable(akr_attn.kernels().sparse_decode)
