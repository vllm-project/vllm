# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from benchmarks.kv_offload.utils import compare


def write_session(path, values):
    path.mkdir()
    results = [{"name": "fit-c16", "ttft_p99": value} for value in values]
    (path / "results.json").write_text(json.dumps({"mode": "cpu", "results": results}))


@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("values", [[100, 200], [200, 100]])
def test_compare_rejects_duplicate_scenarios(tmp_path, capsys, side, values):
    for name in ("a", "b"):
        write_session(tmp_path / name, values if name == side else [150])

    with pytest.raises(RuntimeError, match="Duplicate scenario 'fit-c16'") as exc:
        compare(tmp_path / "a", tmp_path / "b")
    assert str(tmp_path / side / "results.json") in str(exc.value)
    assert not capsys.readouterr().out


def test_compare_matches_unique_scenarios(tmp_path, capsys):
    write_session(tmp_path / "a", [100])
    write_session(tmp_path / "b", [150])

    compare(tmp_path / "a", tmp_path / "b")
    assert "+50.00%" in capsys.readouterr().out
