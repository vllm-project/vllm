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
    cfg = Mxfp8LinearLayerConfig(weight_shape=(2048, 6144))
    monkeypatch.setattr(
        akr_gemm.AkrMxfp8LinearKernel,
        "is_supported",
        classmethod(lambda cls: (True, None)),
    )
    monkeypatch.setattr(
        akr_gemm.AkrMxfp8LinearKernel,
        "can_implement",
        classmethod(lambda cls, c: (c.weight_shape == (2048, 6144), None)),
    )
    layer = torch.nn.Module()
    layer.scheme = SimpleNamespace(ocp_mx_linear=RocmDotScaledMxfp8LinearKernel(cfg))
    assert akr_gemm.mark_akr_linear(layer)
    assert isinstance(layer.scheme.ocp_mx_linear, akr_gemm.AkrMxfp8LinearKernel)
    assert akr_gemm.is_akr_layer(layer)
    assert not layer.scheme.ocp_mx_linear.supports_quantized_input(layer)


@pytest.mark.skipif(
    not (
        current_platform.is_rocm()
        and torch.cuda.is_available()
        and amd_kernels_routes.available()
    ),
    reason="requires ROCm gfx950 GPU with amd_kernels installed",
)
def test_gfx950_top_p_override_matches_triton(monkeypatch):
    from amd_kernels.sampling.top_p_mask_f32_v200064 import (
        V,
        top_p_blocker,
        top_p_mask,
        top_p_mask_reference,
        warmup_top_p_mask,
    )

    from vllm.v1.worker.gpu.sample import topk_topp_triton

    assert top_p_blocker(V, float("-inf")) is None
    device = torch.device("cuda", 0)
    warmup_top_p_mask(device)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn((4, V), dtype=torch.float32, generator=gen) * 2.0
    head = torch.randint(0, V, (4, 64), generator=gen)
    x.scatter_(1, head, torch.rand((4, 64), generator=gen) * 12.0 + 6.0)
    logits = x.to(torch.bfloat16).float().to(device)
    p = torch.tensor([0.9, 0.95, 0.5, 1.0], dtype=torch.float32, device=device)

    monkeypatch.setattr(topk_topp_triton, "split_top_p_override", None)
    triton_ref = topk_topp_triton.apply_top_k_top_p_triton(logits.clone(), None, p)
    exact_ref = top_p_mask_reference(logits, p)

    called: list[bool] = []

    def override(buf: torch.Tensor, p_arg: torch.Tensor, mask_value: float) -> bool:
        if mask_value != float("-inf") or buf.shape[1] != V:
            return False
        called.append(True)
        top_p_mask(buf, p_arg)
        return True

    monkeypatch.setattr(topk_topp_triton, "split_top_p_override", override)
    got = topk_topp_triton.apply_top_k_top_p_triton(logits.clone(), None, p)
    assert called == [True]
    torch.testing.assert_close(got, exact_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got, triton_ref, rtol=0.0, atol=0.0)
