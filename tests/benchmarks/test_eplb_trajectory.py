# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from tests.benchmarks.test_eplb_replay import make_trace
from vllm.benchmarks.eplb_replay import SourceExpertTrace
from vllm.benchmarks.eplb_trajectory import replay_trajectory


def test_trajectory_scores_before_planning_and_charges_migration_once():
    initial = [[0, 1]]
    windows = [
        make_trace([[[0, 10], [10, 0]]], initial, [0, 1]),
        make_trace([[[0, 10], [10, 0]]], initial, [0, 1]),
        make_trace([[[10, 0], [0, 10]]], initial, [0, 1]),
    ]
    seen = []

    def place_at_source(window: SourceExpertTrace, placement: np.ndarray) -> np.ndarray:
        seen.append(placement.tolist())
        placement[0] = window.expert_counts[0].argmax(axis=1)
        return placement

    results = replay_trajectory(windows, place_at_source, np.array([128]))

    assert seen == [[[0, 1]], [[1, 0]]]
    assert [result.placement.tolist() for result in results] == [
        [[0, 1]],
        [[1, 0]],
        [[1, 0]],
    ]
    assert [result.replay.cross_node_pairs for result in results] == [20, 0, 20]
    assert [result.migration.incoming_bytes for result in results] == [0, 256, 0]


def test_trajectory_rejects_topology_changes():
    counts = [[[1, 0], [0, 1]]]
    windows = [
        make_trace(counts, [[0, 1]], [0, 1]),
        make_trace(counts, [[0, 1]], [0, 0]),
    ]
    with pytest.raises(ValueError, match="share topology"):
        replay_trajectory(windows, lambda _, placement: placement, np.array([128]))
