# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify GLM Loop prefill warmup skips glm_loop/CuTeDSL imports on other models."""

import subprocess
import sys


def test_non_glm_warmup_skips_importing_glm_loop_and_cutlass():
    """Calling glm_loop_prefill_warmup when glm_loop was never loaded by the
    model registry must not import glm_loop.nvidia.attention or require cutlass."""
    code = """
import sys
from types import SimpleNamespace

sys.modules["cutlass"] = None
from vllm.models.glm_loop.nvidia.warmup import glm_loop_prefill_warmup

assert "vllm.models.glm_loop.nvidia.attention" not in sys.modules

worker = SimpleNamespace(
    vllm_config=SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={})
    )
)
glm_loop_prefill_warmup(worker)

assert "vllm.models.glm_loop.nvidia.attention" not in sys.modules
assert "vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl" not in sys.modules
"""
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stderr
