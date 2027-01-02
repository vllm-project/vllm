# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused addition to tests/kernels/test_bf16_skinny_gemm.py."""

import pytest
import torch

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
    get_skinny_gemm_plan,
)
from vllm.model_executor.layers.utils import (
    cuda_unquantized_gemm,
    maybe_use_skinny_gemm,
)


@pytest.mark.parametrize("n,k", [(37888, 3584), (3584, 18944)])
@pytest.mark.parametrize("m", [1, 2, 4, 8])
@torch.inference_mode()
def test_sm90_bf16_mlp_plan(n, k, m):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    pytest.importorskip("cutlass.cute")
    layer = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="cuda")
    maybe_use_skinny_gemm(layer)
    assert layer.use_skinny_gemm
    plan = get_skinny_gemm_plan(n, k)
    expected = m in (1, 2) or (m == 4 and n == 3584)
    assert plan is not None and (m in plan) == expected
    torch.backends.cuda.matmul.allow_tf32 = False
    # A row pitch larger than K exercises the accepted strided input path.
    x = torch.randn(m, k + 16, device="cuda", dtype=torch.bfloat16)[:, :k]
    w = layer.weight
    eager = cuda_unquantized_gemm(layer, x, w)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = cuda_unquantized_gemm(layer, x, w)
    graph.replay()
    ref = x.float() @ w.float().T
    torch.testing.assert_close(y.float(), ref, rtol=2e-2, atol=2e-1)
    torch.testing.assert_close(y, eager, rtol=0, atol=0)
    if m not in plan:
        torch.testing.assert_close(y, torch.nn.functional.linear(x, w), rtol=0, atol=0)
