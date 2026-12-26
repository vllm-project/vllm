# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify MoonEP prefetch selection against an independent sorted oracle."""

import pytest
import torch

from benchmarks.kernels.benchmark_moonep_planning import (
    planning_blocks,
    rank_candidates,
    sorted_reference,
    triton_candidates,
)


def test_ties_truncation_and_empty_slots():
    counts = torch.tensor(
        [[99, 0, 1, 5, 5, 5], [0, 4, 88, 0, 0, 0], [0] * 6], dtype=torch.int32
    )
    selected, groups = rank_candidates(counts, slots=2, blocks=8)
    assert selected.tolist() == [[5, 4], [1, -1], [-1, -1]]
    assert groups.tolist() == [
        [99, 0, 1, 5, 0, 0, 5, 5],
        [0, 0, 88, 0, 0, 0, 4, 0],
        [0] * 8,
    ]


@pytest.mark.parametrize("ranks,experts,slots", [(1, 8, 2), (3, 27, 6), (4, 128, 4)])
@pytest.mark.parametrize("blocks", [8, 32])
def test_random_allocations(ranks, experts, slots, blocks):
    g = torch.Generator().manual_seed(42)
    for _ in range(5):
        counts = torch.randint(0, 6, (ranks, experts), dtype=torch.int32, generator=g)
        original = counts.clone()
        ids, groups = rank_candidates(counts, slots, blocks)
        torch.testing.assert_close((ids, groups), sorted_reference(original, slots))
        assert torch.equal(counts, original)
        assert torch.equal(groups.sum(1), counts.sum(1))


def test_planning_width():
    assert planning_blocks(8192) == 8
    assert planning_blocks(8193) == 32
    assert planning_blocks(8193, default=12) == 12
    assert planning_blocks(8193, default=96) == 32
    assert planning_blocks(1, override=56) == 56
    with pytest.raises(ValueError, match="blocks"):
        planning_blocks(1, override=7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("blocks", [8, 32])
def test_triton_selector(blocks):
    g = torch.Generator().manual_seed(7)
    counts = torch.randint(0, 5, (4, 100), dtype=torch.int32, generator=g)
    expected = sorted_reference(counts, 5)
    actual = triton_candidates(counts.cuda(), 5, blocks)
    torch.testing.assert_close(tuple(t.cpu() for t in actual), expected)
