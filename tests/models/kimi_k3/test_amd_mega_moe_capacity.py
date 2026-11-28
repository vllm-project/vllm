# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Separate main capacity must still cover captures and non-large-M calls."""

import pytest

from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.models.kimi_k3.amd.mega_moe import _select_main_mtpr


@pytest.mark.parametrize(
    "main,mode,capture,threshold,expected",
    [
        (0, CUDAGraphMode.NONE, None, 1024, 4096),
        (1024, CUDAGraphMode.NONE, None, 1024, 1024),
        (1024, CUDAGraphMode.FULL_AND_PIECEWISE, 4096, 1024, 1024),
        (2048, CUDAGraphMode.FULL_AND_PIECEWISE, 16384, 1024, 2048),
    ],
)
def test_main_capacity_covers_real_compilation_config(
    monkeypatch, main, mode, capture, threshold, expected
):
    monkeypatch.setenv("VLLM_ROCM_K31_MEGA_MOE_MAIN_MTPR", str(main))
    monkeypatch.setenv("VLLM_ROCM_K31_MEGA_MOE_LARGE_M_MIN_ROWS", str(threshold))
    config = CompilationConfig(cudagraph_mode=mode, max_cudagraph_capture_size=capture)
    assert _select_main_mtpr(config, 8, 4096) == expected


@pytest.mark.parametrize(
    "main,mode,capture,threshold",
    [
        (768, CUDAGraphMode.NONE, None, 1024),
        (8192, CUDAGraphMode.NONE, None, 1024),
        (1024, CUDAGraphMode.NONE, None, 2049),
        (1024, CUDAGraphMode.FULL_AND_PIECEWISE, 16384, 1024),
        (1024, CUDAGraphMode.FULL_AND_PIECEWISE, None, 1024),
    ],
)
def test_main_capacity_rejects_uncovered_runtime_or_capture(
    monkeypatch, main, mode, capture, threshold
):
    monkeypatch.setenv("VLLM_ROCM_K31_MEGA_MOE_MAIN_MTPR", str(main))
    monkeypatch.setenv("VLLM_ROCM_K31_MEGA_MOE_LARGE_M_MIN_ROWS", str(threshold))
    config = CompilationConfig(cudagraph_mode=mode, max_cudagraph_capture_size=capture)
    with pytest.raises(ValueError, match="MegaMoE|VLLM_ROCM_K31"):
        _select_main_mtpr(config, 8, 4096)
