#!/usr/bin/env python3
"""Tests of `harness_select_run.py report` on a synthetic plan and run: no model, no network.

The plan has the shape `plan` writes (items with two candidates, some excluded); the run has
the shape `run` appends. The two readings taken on the covered items are checked in both
directions: a pass that counts, then the case that must not count and names itself.

Exécution : python -m pytest myia_vllm/scripts/testing/test_harness_select_report.py -v
"""
import importlib.util
import json
import os

import pytest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_select_run.py")
spec = importlib.util.spec_from_file_location("harness_select_run", SRC)
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


def item(item_id, content_a, content_b, ok_a=True, ok_b=True, calls_a=(), calls_b=(), excluded=None):
    row = dict(id=item_id, section="qa", stratum="both_pass", task="q", tools=None, candidates={
        "a": dict(label="A", ok=ok_a, content=content_a, calls=list(calls_a)),
        "b": dict(label="B", ok=ok_b, content=content_b, calls=list(calls_b))})
    if excluded:
        row["excluded"] = excluded
    return row


def call(item_id, ok, **extra):
    return dict(id=item_id, section="qa", stratum="both_pass", ok=ok, seconds=1.0, **extra)


@pytest.fixture
def report(tmp_path, capsys):
    def run(items, calls):
        plan, run = tmp_path / "PLAN.json", tmp_path / "RUN.jsonl"
        plan.write_text(json.dumps(dict(bench="b", labels={"a": "A", "b": "B"}, items=items)), encoding="utf-8")
        run.write_text("".join(json.dumps(c) + "\n" for c in calls), encoding="utf-8")
        harness.main(["report", "--plan", str(plan), "--run", str(run)])
        return capsys.readouterr().out
    return run


def test_full_verification_counts_the_covered_items_only(report):
    out = report([item("c1", "x", "y"), item("c2", "x", "z", ok_a=False), item("x", "x", "w", excluded="over")],
                 [call("c1", True), call("c2", False)])
    assert "full verification: 1/2" in out
    assert "covered: 2 items, 0 without a verifier call []" in out
    # The reading over all the items is a different figure: here the excluded one is served by A alone.
    assert "montage: 2/3" in out


def test_agreement_gate_accepts_identical_answers_without_a_call(report):
    out = report([item("same-right", "x", "x"), item("same-wrong", "x", "x", ok_a=False, ok_b=False),
                  item("differs", "x", "y")], [call("differs", True)])
    # One call instead of three; the wrong identical pair is accepted wrong and counted as such.
    assert "agreement gate: 2/3 with 1 calls (2 identical answers accepted, 1 of them wrong)" in out
    # Full verification has no call for the two identical items, so it scores only the third.
    assert "full verification: 1/3" in out
    assert "2 without a verifier call ['same-right', 'same-wrong']" in out


def test_identical_text_with_different_tool_calls_escalates(report):
    out = report([item("t1", "same", "same", calls_a=["- f(1)"], calls_b=["- f(2)"])], [call("t1", True)])
    assert "agreement gate: 1/1 with 1 calls (0 identical answers accepted, 0 of them wrong)" in out


def test_a_failed_call_is_not_a_pass(report):
    out = report([item("c1", "x", "y")], [call("c1", False, error="HTTP 502")])
    assert "full verification: 0/1" in out
    assert "agreement gate: 0/1" in out
