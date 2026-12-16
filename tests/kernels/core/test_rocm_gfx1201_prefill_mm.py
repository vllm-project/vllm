# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the gfx1201 medium-batch prefill Triton GEMM."""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.utils import (
    _gfx12_prefill_mm,
    _use_gfx12_prefill_mm,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Requires CUDA or ROCm GPU",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (300, 1024, 1024),
        (384, 4096, 4096),
        (512, 6144, 4096),
        (320, 1152, 1056),  # non-multiple of BLOCK_K=64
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


def test_use_gfx12_prefill_mm_guards(monkeypatch) -> None:
    import vllm.platforms.rocm as rocm_plat

    monkeypatch.setattr(rocm_plat, "on_gfx1201", lambda: True)

    x_ok = torch.empty((384, 4096), dtype=torch.bfloat16)
    w_narrow = torch.empty((4096, 4096), dtype=torch.bfloat16)
    w_wide = torch.empty((28672, 4096), dtype=torch.bfloat16)
    bias = torch.empty((4096,), dtype=torch.bfloat16)

    assert _use_gfx12_prefill_mm(x_ok, w_narrow, None, 384, 4096)
    assert _use_gfx12_prefill_mm(x_ok, w_wide, None, 384, 28672)
    # Bias, out-of-range M, and wide M > 384 must fall back.
    assert not _use_gfx12_prefill_mm(x_ok, w_narrow, bias, 384, 4096)
    assert not _use_gfx12_prefill_mm(
        torch.empty((256, 4096), dtype=torch.bfloat16), w_narrow, None, 256, 4096
    )
    assert not _use_gfx12_prefill_mm(
        torch.empty((512, 4096), dtype=torch.bfloat16), w_wide, None, 512, 28672
    )

    monkeypatch.setattr(rocm_plat, "on_gfx1201", lambda: False)
    assert not _use_gfx12_prefill_mm(x_ok, w_narrow, None, 384, 4096)
