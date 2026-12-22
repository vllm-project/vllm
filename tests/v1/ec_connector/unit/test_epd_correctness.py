# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.ec_connector.integration.test_epd_correctness import (
    _canonical_request_id,
    _compare_outputs,
    _load_baseline_outputs,
)


def test_canonical_request_id_accepts_legacy_round_suffix():
    assert _canonical_request_id("image (round 12)") == "image"
    assert _canonical_request_id("image (round nope)") == "image (round nope)"
    assert _canonical_request_id("image (round ²)") == "image (round ²)"
    assert _canonical_request_id("image") == "image"


def test_load_baseline_outputs_deduplicates_legacy_rounds(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text('{"image (round 1)": "STOP", "image (round 2)": "STOP"}')

    assert _load_baseline_outputs(str(path)) == {"image": "STOP"}


def test_load_baseline_outputs_rejects_conflicting_legacy_rounds(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text('{"image (round 1)": "STOP", "image (round 2)": "GO"}')

    with pytest.raises(ValueError, match="Inconsistent baseline outputs"):
        _load_baseline_outputs(str(path))


def test_compare_outputs_allows_a_different_repeat_count(capsys):
    baseline = {"image": "STOP", "text": "Paris"}
    observed = {
        "image": ["STOP", "STOP", "STOP", "STOP", "STOP"],
        "text": ["Paris", "Paris", "Paris", "Paris", "Paris"],
    }

    assert _compare_outputs(baseline, observed)
    assert "round 5" in capsys.readouterr().out


def test_compare_outputs_reports_missing_empty_and_mismatched_ids(capsys):
    assert not _compare_outputs(
        {"image": "STOP", "text": "Paris", "empty": "OK"},
        {"image": ["WRONG"], "empty": [], "extra": ["value"]},
    )
    output = capsys.readouterr().out
    assert "Missing request IDs" in output
    assert "No outputs recorded" in output
    assert "MISMATCH" in output
    assert "Unexpected request ID" in output
