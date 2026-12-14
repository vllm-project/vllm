# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only checks of the KL gate scoring and comparison."""

import math

import numpy as np

from .kl_gate_utils import SIGNALS, gate_failures, row_metrics, summarize


def _ref_and_cand(ref_probs, cand_probs, target_prob):
    """One-row reference (top-k probs) and candidate scored at those ids."""
    ref = {
        "topk_ids": np.arange(len(ref_probs), dtype=np.int32)[None],
        "topk_logprobs": np.log(np.array([ref_probs], dtype=np.float32)),
        "target_logprobs": np.log(np.array([target_prob], dtype=np.float32)),
    }
    cand = np.log(np.array([[*cand_probs, target_prob]], dtype=np.float32))
    return ref, cand


def _band(expected, threshold=1.0):
    return {
        "expected": {s: expected for s in SIGNALS},
        "threshold": {s: threshold for s in SIGNALS},
    }


def test_nan_target_logprob_fails_gate():
    ref, cand = _ref_and_cand([0.6, 0.3], [0.6, 0.3], 0.6)
    ref = {k: np.repeat(v, 4, axis=0) for k, v in ref.items()}
    cand = np.repeat(cand, 4, axis=0)
    rows = np.array([2, 2])
    assert not gate_failures(summarize(row_metrics(ref, cand), rows), _band(0.0))

    cand[1, -1] = np.nan
    got = summarize(row_metrics(ref, cand), rows)
    assert math.isnan(got["dnll"])
    assert "dnll" in gate_failures(got, _band(0.0))


def test_gate_compares_unrounded_values():
    got = {s: 0.0 for s in SIGNALS} | {"kl": 0.0010004}
    # round(got, 6) == 0.001 would sit exactly on the band and pass.
    assert set(gate_failures(got, _band(0.0, threshold=0.001))) == {"kl"}


def test_top1_flip_is_within_reference_topk():
    # Reference top-2 is [A, B]; the candidate ranks [C, A, B] with C outside
    # the reference top-k. Only A and B are scored, so no flip is counted.
    ref, cand = _ref_and_cand([0.6, 0.3], [0.3, 0.15], 0.3)
    assert row_metrics(ref, cand)["top1_flip_within_ref_topk"][0] == 0.0
    # Reordering inside the reference top-k is a flip.
    ref, cand = _ref_and_cand([0.6, 0.3], [0.3, 0.5], 0.3)
    assert row_metrics(ref, cand)["top1_flip_within_ref_topk"][0] == 1.0
