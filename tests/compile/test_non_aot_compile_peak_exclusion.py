# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests that non-AOT torch.compile excludes compile peaks during profiling."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform
from vllm.utils.mem_utils import MemorySnapshot, memory_profiling


@support_torch_compile(dynamic_arg_dims={"x": 0})
class _ToyCompiledMod(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.linear = nn.Linear(64, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Requires CUDA or ROCm GPU for accelerator peak memory tracking",
)
def test_non_aot_compile_excludes_compile_peak_and_preserves_prior_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-AOT compilation inside memory_profiling() must:
    1. Exclude temporary allocations made during the compile pass.
    2. Preserve peaks recorded before compilation (e.g. multimodal encoder).
    3. Measure the compiled forward via monitor_profiling_run without
       triggering a second backend compilation.
    """
    import vllm.envs as envs
    from vllm.compilation.backends import VllmBackend

    monkeypatch.setattr(envs, "VLLM_USE_AOT_COMPILE", False)
    monkeypatch.setattr(envs, "VLLM_DISABLE_COMPILE_CACHE", True)

    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            backend="eager",
        )
    )

    # Inject a 256 MiB temporary compile spike inside VllmBackend.__call__
    # (simulating Inductor/Triton compile-time temporaries).
    orig_backend_call = VllmBackend.__call__
    compile_calls = 0

    def _spiking_backend_call(self, graph, example_inputs):
        nonlocal compile_calls
        compile_calls += 1
        spike = torch.empty((64, 1024, 1024), dtype=torch.float32, device="cuda")
        del spike
        return orig_backend_call(self, graph, example_inputs)

    monkeypatch.setattr(VllmBackend, "__call__", _spiking_backend_call)

    with set_current_vllm_config(vllm_config):
        mod = _ToyCompiledMod(vllm_config=vllm_config).to("cuda")
        x = torch.randn((8, 64), device="cuda")

        # Warm allocator and take baseline snapshot.
        _w = torch.zeros(1, device="cuda")
        del _w
        torch.accelerator.empty_cache()
        baseline = MemorySnapshot()

        with memory_profiling(baseline_snapshot=baseline, weights_memory=0) as result:
            # Prior 64 MiB peak (e.g. encoder pass before backbone compiles).
            prior = torch.empty((16, 1024, 1024), dtype=torch.float32, device="cuda")
            del prior

            out = mod(x)
            assert out.shape == (8, 64)

        assert compile_calls >= 1
        # The 256 MiB compile spike must be excluded while the 64 MiB prior peak
        # survives: peak increase should be ~64 MiB, well below 256 MiB.
        assert result.torch_peak_increase >= 60 * 1024 * 1024
        assert result.torch_peak_increase < 150 * 1024 * 1024
