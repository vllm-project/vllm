# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the concept-clock phase helpers used by CUDA graph dispatch."""

import pytest

from vllm.v1.worker.gpu.concept_clock_utils import (
    get_concept_phase_for_dispatch,
    one_phase,
)


def test_one_phase_returns_none_without_decoding_requests():
    assert one_phase([], 4) is None


@pytest.mark.parametrize(
    ("counts", "stride", "expected"),
    [
        ([4, 8, 12], 4, 0),
        ([5, 9], 4, 1),
        ([7], 4, 3),
        ([6, 10, 14], 2, 0),
    ],
)
def test_one_phase_agrees_across_requests(counts, stride, expected):
    assert one_phase(counts, stride) == expected


def test_one_phase_rejects_mixed_phases():
    with pytest.raises(ValueError, match="single concept-clock phase"):
        one_phase([4, 5], 4)


def test_dispatch_phase_is_none_without_a_concept_clock():
    assert get_concept_phase_for_dispatch(None, 11, dummy_run=False) is None
    assert get_concept_phase_for_dispatch(None, None, dummy_run=True) is None


def test_dispatch_phase_for_dummy_runs_and_unknown_counts():
    # A dummy run has no real request behind it, and a warmup batch may not
    # know its computed count yet; both capture the chunk-opening phase.
    assert get_concept_phase_for_dispatch(4, 11, dummy_run=True) == 0
    assert get_concept_phase_for_dispatch(4, None, dummy_run=False) == 0


def test_dispatch_phase_follows_the_computed_count():
    assert get_concept_phase_for_dispatch(4, 8, dummy_run=False) == 0
    assert get_concept_phase_for_dispatch(4, 9, dummy_run=False) == 1
    assert get_concept_phase_for_dispatch(4, 11, dummy_run=False) == 3
