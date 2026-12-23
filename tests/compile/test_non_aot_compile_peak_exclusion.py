# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests that non-AOT torch.compile excludes compile peaks during profiling."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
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
        # Allocate a 96 MiB activation temporary (> 64 MiB prior peak,
        # < 256 MiB compile spike) so the test verifies both halves:
        # compile spike excluded AND second profiling forward measured.
        act = torch.empty((24, 1024, 1024), dtype=torch.float32, device=x.device)
        del act
        return self.linear(x)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Requires CUDA or ROCm GPU for accelerator peak memory tracking",
)
def test_non_aot_compile_excludes_compile_peak_and_preserves_forward_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-AOT compilation inside memory_profiling() must:
    1. Exclude temporary allocations made during the compile pass (256 MiB).
    2. Measure the compiled forward's own activation peak (96 MiB > 64 MiB
       prior peak) via monitor_profiling_run without a second compilation.
    3. Outside memory_profiling(), run the forward only once so models that
       scale inputs in place are not multiplied twice.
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

    orig_backend_call = VllmBackend.__call__
    compile_calls = 0

    def _spiking_backend_call(self, graph, example_inputs):
        nonlocal compile_calls
        compile_calls += 1
        spike = torch.empty((64, 1024, 1024), dtype=torch.float32, device="cuda")
        del spike
        return orig_backend_call(self, graph, example_inputs)

    monkeypatch.setattr(VllmBackend, "__call__", _spiking_backend_call)

    # Count at the wrapper: a counter inside forward() is constant-folded by the
    # guard-free compiled code and reads 1 however often the forward runs.
    orig_wrapper_call = TorchCompileWithNoGuardsWrapper.__call__
    wrapper_calls = 0

    def _counting_wrapper_call(self, *args, **kwargs):
        nonlocal wrapper_calls
        wrapper_calls += 1
        return orig_wrapper_call(self, *args, **kwargs)

    monkeypatch.setattr(
        TorchCompileWithNoGuardsWrapper, "__call__", _counting_wrapper_call
    )

    with set_current_vllm_config(vllm_config):
        mod = _ToyCompiledMod(vllm_config=vllm_config).to("cuda")
        x = torch.randn((8, 64), device="cuda")

        _w = torch.zeros(1, device="cuda")
        del _w
        torch.accelerator.empty_cache()
        baseline = MemorySnapshot()

        with memory_profiling(baseline_snapshot=baseline, weights_memory=0) as result:
            # Prior 64 MiB peak (smaller than forward's 96 MiB activation).
            prior = torch.empty((16, 1024, 1024), dtype=torch.float32, device="cuda")
            del prior

            out = mod(x)
            assert out.shape == (8, 64)

        assert compile_calls >= 1
        assert wrapper_calls == 2
        # Must reflect the 96 MiB forward peak (> 80 MiB, proving the second
        # forward ran after discard_peak) and exclude the 256 MiB compile spike.
        assert result.torch_peak_increase >= 80 * 1024 * 1024
        assert result.torch_peak_increase < 180 * 1024 * 1024

        # Outside memory_profiling(), first call runs forward only once.
        mod_outside = _ToyCompiledMod(vllm_config=vllm_config).to("cuda")
        wrapper_calls = 0
        out2 = mod_outside(x)
        assert out2.shape == (8, 64)
        assert wrapper_calls == 1
