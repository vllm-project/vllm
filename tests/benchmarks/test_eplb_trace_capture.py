# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.benchmarks.eplb_trace_capture import RoutingBatch, capture_trace


def capture(batches, **kwargs):
    return capture_trace(
        batches,
        np.array([[0, 1]]),
        np.array([0, 1]),
        placement_epoch=4,
        num_experts=2,
        top_k=2,
        payload_bytes=4,
        seed=17,
        **kwargs,
    )


@pytest.mark.parametrize("max_samples", [0, 2, 8])
def test_capture_counts_all_routes_and_keeps_sample_identity(max_samples):
    batches = [
        RoutingBatch(
            0, 0, 4, np.array([2, 3, 4]), np.array([[0, 1], [-1, -1], [0, -1]])
        ),
        RoutingBatch(0, 1, 4, np.array([2, 3]), np.array([[1, -1], [1, 0]])),
    ]
    trace = capture(iter(batches), max_samples=max_samples)
    again = capture(iter(batches), max_samples=max_samples)

    np.testing.assert_array_equal(trace.expert_counts, [[[2, 1], [1, 2]]])
    assert len(trace.sample_topk_ids) == min(max_samples, 4)
    for rank, index, topk in zip(
        trace.sample_source_ranks, trace.sample_token_indices, trace.sample_topk_ids
    ):
        assert (rank, index) != (0, 3)
        np.testing.assert_array_equal(topk, batches[rank].topk_ids[index - 2])
    np.testing.assert_array_equal(trace.sample_source_ranks, again.sample_source_ranks)
    np.testing.assert_array_equal(
        trace.sample_token_indices, again.sample_token_indices
    )


def test_capture_rejects_a_batch_from_another_placement_epoch():
    batch = RoutingBatch(0, 0, 5, np.array([0]), np.array([[0, 1]]))
    with pytest.raises(ValueError, match="different placement epoch"):
        capture([batch], max_samples=2)
