# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

from benchmarks.kv_offload.utils import GuideLLM, compare


def test_tiering_itl(tmp_path, capsys):
    """Compare successful requests and ignore empty one-token ITL distributions."""
    driver = GuideLLM(
        port=0, max_seconds=1, phases={"mixed": 256}, turns=1, random_seed=0
    )
    report = tmp_path / "guidellm.json"
    itl = {"count": 0, "mean": 0, "percentiles": {"p50": 0, "p95": 0, "p99": 0}}
    metrics = {
        "request_totals": {"successful": 1, "errored": 0, "incomplete": 0, "total": 1},
        "inter_token_latency_ms": {"successful": itl},
    }

    def parse():
        report.write_text(json.dumps({"benchmarks": [{"metrics": metrics}]}))
        return driver._parse_report(report)

    empty = parse()
    assert empty["itl_mean"] is None
    assert empty["itl_p95"] is None
    sessions = []
    for name, p95 in (("a", 10), ("b", 12)):
        itl.update(count=100, mean=8, percentiles={"p50": 7, "p95": p95, "p99": 15})
        result = parse()
        assert result["itl_mean"] == 8
        assert result["itl_p50"] == 7
        assert result["itl_p95"] == p95
        assert result["itl_p99"] == 15
        session = tmp_path / name
        session.mkdir()
        run = {"name": "mixed", **result}
        (session / "results.json").write_text(
            json.dumps({"mode": "cpu", "results": [run]})
        )
        sessions.append(session)

    compare(*sessions)
    rows = capsys.readouterr().out.splitlines()
    assert any(
        row.split() == ["GuideLLM", "10.00", "12.00", "+20.00%", "itl_p95"]
        for row in rows
    )


def test_compare_tiering_configs(tmp_path, capsys):
    """Resolve each budget relative to its session, including an explicit zero."""
    for label, budget in (("a", 0), ("b", 1024)):
        session = tmp_path / label
        session.mkdir()
        config = {"kv_connector_extra_config": {"sync_load_budget_bytes": budget}}
        (session / "config.json").write_text(json.dumps(config))
        run = {"name": "mixed", "config_path": "config.json"}
        (session / "results.json").write_text(
            json.dumps({"mode": "cpu", "results": [run]})
        )

    compare(tmp_path / "a", tmp_path / "b")
    output = capsys.readouterr().out
    assert "sync_load_budget_bytes: 0" in output
    assert "sync_load_budget_bytes: 1024" in output
    assert any(
        row.split() == ["GuideLLM", "None", "None", "n/a", "itl_p95"]
        for row in output.splitlines()
    )
