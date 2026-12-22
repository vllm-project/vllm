# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 candidate MQA regression tests."""

import pytest
import torch

from vllm.platforms import current_platform

from . import reference

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="needs an SM80-or-newer CUDA GPU",
)

DEVICE = "cuda"


def test_routed_candidate_logits_replay():
    """The same graph routes groups by their live lengths after each replay."""
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mqa_logits

    torch.manual_seed(0)
    requests, group, heads = 2, 5, 32
    rows = requests * group
    page, block, count, max_len = 64, 8, 64, 4096
    pages = requests * max_len // page
    padded_cache = torch.zeros(pages, page * 68 + 32, dtype=torch.uint8, device=DEVICE)
    cache = padded_cache[:, : page * 68].view(pages, page, 68)
    values, scales = reference.mxfp4_quantize(
        torch.randn(pages * page, 128, device=DEVICE)
    )
    positions = torch.arange(pages * page, device=DEVICE)
    reference.store_index_keys(values, scales, positions, positions, 1, cache)
    table = torch.randperm(pages, device=DEVICE, dtype=torch.int32).view(requests, -1)
    lens = torch.full((rows,), max_len, device=DEVICE, dtype=torch.int32)
    q, scales = reference.mxfp4_quantize(torch.randn(rows, heads, 128, device=DEVICE))
    weights = torch.randn(rows, heads, device=DEVICE)
    slots = torch.arange(1, count + 1, device=DEVICE, dtype=torch.int32)
    candidates = (slots * (max_len // block) // count - 1).repeat(rows, 1)
    args = (q, scales, cache, weights, lens, table, group, max_len)

    def routed():
        scores = mqa_logits.routed_paged_mqa_logits(
            *args, candidates, block, group=group
        )
        apply_candidate_mask(scores, None, lens, candidates, block)
        return scores

    routed()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = routed()
    for first, second in [(1024, 3072), (3072, 1024), (1024, 3072)]:
        lens.copy_(torch.tensor([first] * group + [second] * group, device=DEVICE))
        lens.sub_(torch.arange(rows, device=DEVICE) % group)
        candidates.copy_(slots * ((lens[:, None] + block - 1) // block) // count - 1)
        candidates[0].fill_(-1)
        graph.replay()
        expected = mqa_logits.paged_mqa_logits(*args, group=group)
        apply_candidate_mask(expected, None, lens, candidates, block)
        valid = torch.arange(max_len, device=DEVICE) < lens[:, None]
        torch.testing.assert_close(actual[valid], expected[valid], rtol=0, atol=0)
