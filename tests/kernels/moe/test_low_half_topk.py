# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This can also run against an installed patched wheel."""

import pytest
import torch

import vllm._custom_ops as ops
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA routing")
@pytest.mark.parametrize("num_tokens", [1, 3, 4, 5, 31, 1023, 1024, 1025])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k", [4, 8])
def test_low_half_topk_graph(num_tokens, dtype, k):
    # The int64 dispatch keeps the original packed softmax and shuffle selection.
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        x = torch.randn(num_tokens, 128, device="cuda", dtype=dtype)
        x[::3, :4] = 10
        pad = torch.arange(num_tokens, device="cuda") % 5 == 3

        def alloc(index):
            w = torch.empty((num_tokens, k), device="cuda", dtype=torch.float32)
            return (
                w,
                torch.empty_like(w, dtype=index),
                torch.empty_like(w, dtype=torch.int32),
            )

        out = alloc(torch.int32)
        ref = alloc(torch.int64)

        def run(buf):
            ops.topk_softmax(*buf, x, True, None, pad)

        for _ in range(4):
            run(out)
            run(ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            run(out)
        for _ in range(2):
            for buf in (ref, out):
                for t in buf:
                    t.fill_(-1)
            run(ref)
            graph.replay()
            for expected, result in zip(ref, out):
                assert torch.equal(
                    result.view(torch.uint8),
                    expected.to(result.dtype).view(torch.uint8),
                )
            x.neg_()
