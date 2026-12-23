# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.v1.ec_connector.integration.test_epd_correctness import (
    _canonical_request_id,
    _compare_outputs,
    _load_baseline_outputs,
    _prepare_baseline_outputs,
)


def test_canonical_request_id_accepts_legacy_round_suffix():
    assert _canonical_request_id("image (round 12)") == "image"
    assert _canonical_request_id("image (round nope)") == "image (round nope)"
    assert _canonical_request_id("image (round ²)") == "image (round ²)"
    assert _canonical_request_id("image (round 0)") == "image (round 0)"
    assert _canonical_request_id("image (round 01)") == "image (round 01)"
    assert _canonical_request_id("image") == "image"


def test_prepare_baseline_outputs_collapses_identical_and_preserves_varying():
    prepared = _prepare_baseline_outputs(
        {
            "single": ["OK"],
            "consistent": ["STOP", "STOP"],
            "varying": ["A", "B"],
        }
    )
    assert prepared == {
        "single": "OK",
        "consistent": "STOP",
        "varying": ["A", "B"],
    }

    with pytest.raises(ValueError, match="No baseline outputs recorded"):
        _prepare_baseline_outputs({"empty": []})


def test_load_baseline_outputs_deduplicates_legacy_rounds(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text('{"image (round 1)": "STOP", "image (round 2)": "STOP"}')

    assert _load_baseline_outputs(str(path)) == {"image": "STOP"}


def test_load_baseline_outputs_preserves_varying_legacy_rounds_in_order(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text('{"image (round 2)": "GO", "image (round 1)": "STOP"}')

    assert _load_baseline_outputs(str(path)) == {"image": ["STOP", "GO"]}


def test_load_baseline_outputs_normalizes_list_values(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"consistent": ["STOP", "STOP"], "varying": ["A", "B"]}))

    assert _load_baseline_outputs(str(path)) == {
        "consistent": "STOP",
        "varying": ["A", "B"],
    }


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ('{"image (round 1)": "A", "image (round 3)": "B"}', "Non-contiguous"),
        ('{"image (round 2)": "B"}', "Non-contiguous"),
        ('{"image": "A", "image (round 1)": "A"}', "Mixed round-specific"),
        ('{"image": []}', "No baseline outputs recorded"),
        ('{"image": 123}', "Invalid baseline output"),
        ('{"image (round 1)": ["A"]}', "expected str"),
    ],
)
def test_load_baseline_outputs_rejects_malformed_entries(tmp_path, payload, match):
    path = tmp_path / "baseline.json"
    path.write_text(payload)

    with pytest.raises(ValueError, match=match):
        _load_baseline_outputs(str(path))


def test_compare_outputs_allows_a_different_repeat_count(capsys):
    baseline = {"image": "STOP", "text": "Paris"}
    observed = {
        "image": ["STOP", "STOP", "STOP", "STOP", "STOP"],
        "text": ["Paris", "Paris", "Paris", "Paris", "Paris"],
    }

    assert _compare_outputs(baseline, observed)
    assert "round 5" in capsys.readouterr().out


def test_compare_outputs_preserves_round_by_round_for_varying_baseline(
    tmp_path, capsys
):
    path = tmp_path / "baseline.json"
    path.write_text('{"image (round 1)": "A", "image (round 2)": "B"}')
    baseline = _load_baseline_outputs(str(path))

    assert _compare_outputs(baseline, {"image": ["A", "B"]})
    out = capsys.readouterr().out
    assert "image (round 1): MATCH" in out
    assert "image (round 2): MATCH" in out

    assert not _compare_outputs(baseline, {"image": ["B", "A"]})
    out = capsys.readouterr().out
    assert "image (round 1): MISMATCH" in out
    assert "image (round 2): MISMATCH" in out


def test_compare_outputs_rejects_different_repeat_count_for_varying_baseline(capsys):
    baseline = {"image": ["A", "B"]}

    assert not _compare_outputs(baseline, {"image": ["A", "B", "A"]})
    assert "ROUND COUNT MISMATCH" in capsys.readouterr().out

    assert not _compare_outputs(baseline, {"image": ["A"]})
    assert "ROUND COUNT MISMATCH" in capsys.readouterr().out


def test_compare_outputs_reports_missing_empty_and_mismatched_ids(capsys):
    assert not _compare_outputs(
        {"image": "STOP", "text": "Paris", "empty": "OK", "empty_base": []},
        {"image": ["WRONG"], "empty": [], "empty_base": ["OK"], "extra": ["value"]},
    )
    output = capsys.readouterr().out
    assert "Missing request IDs" in output
    assert "No outputs recorded" in output
    assert "No baseline outputs recorded" in output
    assert "MISMATCH" in output
    assert "Unexpected request ID" in output
