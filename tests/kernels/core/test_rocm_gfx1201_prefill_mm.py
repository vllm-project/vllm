# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the gfx1201 medium-batch prefill Triton GEMM."""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.utils import (
    _gfx12_prefill_mm,
    _use_gfx12_prefill_mm,
    rocm_unquantized_gemm_impl,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="Requires ROCm GPU (uses waves_per_eu)",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (300, 1024, 1024),
        (384, 4096, 4096),
        (512, 6144, 4096),
        (320, 1100, 1056),  # non-multiple of BLOCK_N=128 and BLOCK_K=64
    ],
)
def test_gfx12_prefill_mm_parity(dtype: torch.dtype, m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
    w = torch.randn((n, k), device="cuda", dtype=dtype) * 0.05

    out = _gfx12_prefill_mm(x, w)
    ref = torch.nn.functional.linear(x, w)

    tol = 2e-2 if dtype == torch.float16 else 5e-2
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="Requires ROCm GPU",
)
def test_rocm_unquantized_gemm_dispatches_gfx12_prefill_mm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.envs as envs
    import vllm.model_executor.layers.utils as utils_mod
    import vllm.platforms.rocm as rocm_plat

    monkeypatch.setattr(envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr(rocm_plat, "on_gfx1201", lambda: True)

    called = False
    orig_mm = utils_mod._gfx12_prefill_mm

    def spy_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        nonlocal called
        called = True
        return orig_mm(x, weight)

    monkeypatch.setattr(utils_mod, "_gfx12_prefill_mm", spy_mm)

    torch.manual_seed(0)
    x = torch.randn((320, 1056), device="cuda", dtype=torch.bfloat16) * 0.25
    w = torch.randn((1100, 1056), device="cuda", dtype=torch.bfloat16) * 0.05
    out = rocm_unquantized_gemm_impl(x, w, None)
    ref = torch.nn.functional.linear(x, w)

    assert called
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


def test_use_gfx12_prefill_mm_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.envs as envs
    import vllm.platforms.rocm as rocm_plat

    monkeypatch.setattr(envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr(rocm_plat, "on_gfx1201", lambda: True)

    x_ok = torch.empty((384, 4096), dtype=torch.bfloat16)
    w_narrow = torch.empty((4096, 4096), dtype=torch.bfloat16)
    w_wide = torch.empty((28672, 4096), dtype=torch.bfloat16)
    bias = torch.empty((4096,), dtype=torch.bfloat16)

    assert _use_gfx12_prefill_mm(x_ok, w_narrow, None, 384, 4096)
    assert _use_gfx12_prefill_mm(x_ok, w_wide, None, 384, 28672)
    # Bias, K mismatch, out-of-range M, wide M > 384, and disabled env must fall back.
    assert not _use_gfx12_prefill_mm(x_ok, w_narrow, bias, 384, 4096)
    assert not _use_gfx12_prefill_mm(
        torch.empty((384, 2048), dtype=torch.bfloat16), w_narrow, None, 384, 4096
    )
    assert not _use_gfx12_prefill_mm(
        torch.empty((256, 4096), dtype=torch.bfloat16), w_narrow, None, 256, 4096
    )
    assert not _use_gfx12_prefill_mm(
        torch.empty((512, 4096), dtype=torch.bfloat16), w_wide, None, 512, 28672
    )

    monkeypatch.setattr(envs, "VLLM_ROCM_USE_SKINNY_GEMM", False)
    assert not _use_gfx12_prefill_mm(x_ok, w_narrow, None, 384, 4096)

    monkeypatch.setattr(envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr(rocm_plat, "on_gfx1201", lambda: False)
    assert not _use_gfx12_prefill_mm(x_ok, w_narrow, None, 384, 4096)
