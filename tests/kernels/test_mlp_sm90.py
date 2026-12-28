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


@pytest.mark.parametrize(
    "n,k,tokens",
    [
        (37888, 3584, (1, 2)),
        (3584, 18944, (1, 2, 4)),
        (2048, 6144, (1, 2, 4)),
        (12288, 2048, (1,)),
        (2048, 2048, (1, 2)),
    ],
)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 16, 32])
@torch.inference_mode()
def test_sm90_bf16_decode_plan(n, k, tokens, m):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    pytest.importorskip("cutlass.cute")
    layer = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="cuda")
    maybe_use_skinny_gemm(layer)
    assert layer.use_skinny_gemm
    plan = get_skinny_gemm_plan(n, k)
    assert plan is not None and set(plan) == set(tokens)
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


@pytest.mark.parametrize("case", ["bias", "fp16", "strided", "weight"])
@torch.inference_mode()
def test_sm90_decode_fallback(case):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    pytest.importorskip("cutlass.cute")
    layer = torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16, device="cuda")
    maybe_use_skinny_gemm(layer)
    assert layer.use_skinny_gemm
    weight = layer.weight
    x = torch.randn(2, 2048, device="cuda", dtype=torch.bfloat16)
    bias = None
    if case == "bias":
        bias = torch.ones_like(weight[0])
    elif case == "fp16":
        x, weight = x.half(), weight.half()
    elif case == "strided":
        x = torch.randn(2048, 2, device="cuda", dtype=x.dtype).T
    else:
        weight = weight.T
    actual = cuda_unquantized_gemm(layer, x, weight, bias)
    expected = torch.nn.functional.linear(x, weight, bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
