# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from tests.benchmarks.test_eplb_replay import make_trace
from vllm.benchmarks.eplb_replay import compare_dispatch_layout


@pytest.mark.parametrize(
    ("observed_rank", "rank_mismatches", "node_mismatches"),
    [(1, 0, 0), (2, 1, 0), (3, 1, 1)],
)
def test_equal_remote_send_totals_can_hide_layout_mismatches(
    observed_rank, rank_mismatches, node_mismatches
):
    trace = make_trace(
        [[[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]],
        [[0, 1, 2, 3]],
        [0, 1, 1, 2],
        sample_topk=[[1]],
    )
    observed = np.zeros((1, 4), dtype=bool)
    observed[0, observed_rank] = True
    result = compare_dispatch_layout(trace, observed)

    assert result.predicted_remote_node_sends == result.observed_remote_node_sends == 1
    assert result.rank_mismatch_rows == rank_mismatches
    assert result.node_mismatch_rows == node_mismatches


def test_dispatch_comparison_requires_one_observation_per_sample():
    trace = make_trace([[[1]]], [[0]], [0], sample_topk=[[0]])
    with pytest.raises(ValueError, match="samples, ranks"):
        compare_dispatch_layout(trace, np.zeros((0, 1), dtype=bool))
