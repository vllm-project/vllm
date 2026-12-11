# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's gathered-K down projection (Hopper) against the dense MXFP4 product.
The prep kernel and the GEMM are tested in Humming."""

import pytest
import torch

from vllm.models.ergo.nvidia.ops.gathered_down import (
    ErgoGatheredDown,
    gathered_down_supported,
)

pytestmark = pytest.mark.skipif(
    not gathered_down_supported(), reason="needs SM90 and Humming gathered-K"
)

K = 4096
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def gemm1_outputs(counts: list[int], seed: int = 0) -> torch.Tensor:
    """Mostly negative pre-activations (ReLU² zeroes ~90% of channels), one
    channel block tiny enough to square to zero, and one all-negative row."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(sum(counts), K, device="cuda", generator=generator) - 1.3
    x[0, :64] = 1e-30
    x[counts[0] : counts[0] + 1] = -1.0
    return x.bfloat16()


def offsets_of(counts: list[int]) -> torch.Tensor:
    offsets = torch.zeros(len(counts) + 1, dtype=torch.int64, device="cuda")
    offsets[1:] = torch.tensor(counts, device="cuda").cumsum(0)
    return offsets


def dequantize_mxfp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Checkpoint MXFP4 `[E, N, K / 2]` (low nibble = even k), E8M0 `[E, N, K / 32]`."""
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
    table = torch.tensor(E2M1 + [-v for v in E2M1], device=weight.device)
    values = table[codes]
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)


@pytest.mark.parametrize("token_counts", [[1, 0, 3, 4], [9, 9, 0, 14]])
def test_gathered_down_matches_dense(token_counts: list[int]):
    experts, n, top_k = len(token_counts), 1024, 2
    generator = torch.Generator(device="cuda").manual_seed(1)
    w2 = torch.randint(
        0,
        256,
        (experts, n, K // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    w2_scale = torch.randint(
        118,
        124,
        (experts, n, K // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    max_tokens = 16
    op = ErgoGatheredDown(w2, w2_scale, max_tokens, top_k)
    rows = sum(token_counts)
    num_tokens = rows // top_k
    gate_up_output = gemm1_outputs(token_counts, seed=2)
    offsets = offsets_of(token_counts)
    down_output = torch.full((rows, n), -123.0, dtype=torch.bfloat16, device="cuda")

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert op(num_tokens, gate_up_output, offsets, down_output)
    graph.replay()
    acts = (gate_up_output.float().clamp_min(0) ** 2).bfloat16().float()
    weight = dequantize_mxfp4(w2, w2_scale)
    for e in range(experts):
        r0, r1 = offsets[e].item(), offsets[e + 1].item()
        if r1 == r0:
            continue
        reference = acts[r0:r1] @ weight[e].T
        tolerance = 0.02 * max(reference.abs().max().item(), 1.0)
        torch.testing.assert_close(
            down_output[r0:r1].float(),
            reference.bfloat16().float(),
            atol=tolerance,
            rtol=0.02,
        )
    # Above max_tokens the caller runs the dense GEMM2.
    assert not op(max_tokens + 1, gate_up_output, offsets, down_output)
