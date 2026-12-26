# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production split-K producer and packed selector in one graph."""

import pytest
import torch


@pytest.mark.parametrize("rows", range(6, 17))
def test_packed_route_after_split_k(rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    pytest.importorskip("cutlass")
    from vllm import _custom_ops as ops
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.projection import (
        PreparedProjection,
    )

    generator = torch.Generator(device="cuda").manual_seed(4192 + rows)
    width = 8 if rows <= 8 else 16
    stages = min(8, 200 * 1024 // ((64 + width) * 256))
    weight = (
        torch.randn(896, 7168, dtype=torch.bfloat16, device="cuda", generator=generator)
        * 0.02
    )
    x = torch.randn(
        rows, 7168, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    logits = torch.empty(rows, 896, device="cuda", dtype=torch.float32)
    bias = torch.zeros(896, device="cuda", dtype=torch.float32)
    proj = PreparedProjection(
        weight, {rows: (64, width, 4, stages)}, output_dtype=torch.float32
    ).prepare()

    def step():
        proj.run(x, logits)
        return torch.ops._moe_C.k31_packed_topk(logits, bias)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            weights, ids = step()
        for trial in range(6):
            if trial == 0:
                x.zero_()
            else:
                x.normal_(generator=generator)
                bias.normal_(generator=generator)
            # A stale load must not see the preceding iteration's valid logits.
            logits.fill_(float("nan"))
            weights.fill_(float("nan"))
            ids.fill_(-1)
            graph.replay()
            expected, indices = ops.grouped_topk(logits, 1, 1, 16, True, 1.0, bias, 1)
            assert torch.isfinite(logits).all()
            assert torch.equal(ids, indices)
            assert torch.equal(weights.view(torch.int32), expected.view(torch.int32))
    torch.cuda.current_stream().wait_stream(stream)
