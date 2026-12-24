# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Evaluate a placement policy against consecutive offline EPLB windows."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from vllm.benchmarks.eplb_replay import (
    MigrationCost,
    ReplayResult,
    SourceExpertTrace,
    migration_cost,
    replay,
)

PlacementPolicy = Callable[[SourceExpertTrace, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class TrajectoryWindow:
    placement: np.ndarray
    replay: ReplayResult
    migration: MigrationCost


def replay_trajectory(
    windows: Sequence[SourceExpertTrace],
    plan: PlacementPolicy,
    expert_bytes_per_layer: np.ndarray,
) -> list[TrajectoryWindow]:
    """Score each window before using it to plan the next placement.

    Start at the first captured placement. Each result includes the inbound
    migration used to enter that window, with zero cost in the first window.
    The policy receives the observed demand and a copy of its own current
    placement. Counterfactual transitions commit between windows.
    """
    if not windows:
        raise ValueError("at least one observation window is required")
    first = windows[0]
    for window in windows:
        if (
            window.expert_counts.shape != first.expert_counts.shape
            or window.physical_to_logical.shape != first.physical_to_logical.shape
            or not np.array_equal(window.rank_to_node, first.rank_to_node)
        ):
            raise ValueError("trajectory windows must share topology and expert shapes")

    placement = first.physical_to_logical.copy()
    previous = placement
    results = []
    for index, window in enumerate(windows):
        metrics = replay(window, physical_to_logical=placement)
        migration = migration_cost(
            previous, placement, first.rank_to_node, expert_bytes_per_layer
        )
        results.append(TrajectoryWindow(placement, metrics, migration))
        if index + 1 < len(windows):
            previous = placement
            placement = plan(window, placement.copy()).copy()
    return results
