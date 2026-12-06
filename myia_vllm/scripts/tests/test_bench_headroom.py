"""Tests for the item-level headroom of recorded bench passes."""

import importlib.util
import json
from pathlib import Path

import pytest

TESTING = Path(__file__).resolve().parents[1] / "testing"


@pytest.fixture(scope="module")
def headroom():
    spec = importlib.util.spec_from_file_location("bench_headroom", TESTING / "bench_headroom.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_pass(tmp_path, name, verdicts, texts=None):
    """A bench pass where `verdicts` maps an item id to ok (None = truncated)."""
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in [
        {"meta": True, "profile": "x"},
        *[dict(id=i, section="qa", ok=ok, finish="length" if ok is None else "stop",
               content=(texts or {}).get(i, f"answer {i}")) for i, ok in verdicts.items()],
        {"summary": True, "passed": 1, "total": len(verdicts)}]) + "\n", encoding="utf-8")
    return path


def test_load_keeps_the_scored_items_only(headroom, tmp_path):
    items = headroom.load(write_pass(tmp_path, "a.jsonl", {"q01": True, "q02": False}))
    assert sorted(items) == ["q01", "q02"] and headroom.score(items) == 1


def test_pair_gives_the_ceiling_of_any_selector(headroom):
    a = {"q01": {"ok": True}, "q02": {"ok": True}, "q03": {"ok": False}, "q04": {"ok": None}}
    b = {"q01": {"ok": True}, "q02": {"ok": False}, "q03": {"ok": True}, "q04": {"ok": False}}
    assert headroom.pair(a, b) == dict(total=4, union=3, intersection=1, only_a=["q02"],
                                       only_b=["q03"], both_fail=["q04"])


def test_agreement_gate_separates_what_it_can_settle_from_what_it_must_escalate(headroom):
    a = {"q01": {"ok": True, "content": " 42 "}, "q02": {"ok": False, "content": "41"},
         "q03": {"ok": True, "content": "A"}, "q04": {"ok": False, "content": "A"},
         "q05": {"ok": False, "content": "x"}}
    b = {"q01": {"ok": True, "content": "42"}, "q02": {"ok": False, "content": "41"},
         "q03": {"ok": False, "content": "B"}, "q04": {"ok": True, "content": "B"},
         "q05": {"ok": False, "content": "y"}}
    assert headroom.agreement(a, b) == dict(
        total=5, accepted=["q01", "q02"], accepted_wrong=["q02"],
        escalate=["q03", "q04", "q05"], escalate_recoverable=["q03", "q04"])


def test_votes_counts_the_passes_that_get_an_item_right(headroom):
    a = {"q01": {"ok": True}, "q02": {"ok": True}, "q03": {"ok": False}}
    b = {"q01": {"ok": True}, "q02": {"ok": False}, "q03": {"ok": True}}
    assert headroom.votes([a, b]) == (["q01", "q02", "q03"], {"q01": 2, "q02": 1, "q03": 1})
    assert headroom.votes([a]) == (["q01", "q02", "q03"], {"q01": 1, "q02": 1, "q03": 0})


def flat(text):
    return " ".join(text.split())


def test_modes_read_two_passes_and_name_the_difference(headroom, tmp_path, capsys):
    first = write_pass(tmp_path, "a.jsonl", {"q01": True, "q02": True}, {"q01": "same", "q02": "one"})
    second = write_pass(tmp_path, "b.jsonl", {"q01": True, "q02": False}, {"q01": "same", "q02": "two"})
    args = ["one=" + str(first), "two=" + str(second)]
    assert headroom.main(["--mode", "pair", *args]) == 0
    out = flat(capsys.readouterr().out)
    assert "PASS one 2/2 qa 2/2 truncated=[] PASS two 1/2 qa 1/2 truncated=[]" in out
    assert "PAIR one + two: union 2/2 intersection 1" in out and "only two=[]" in out

    headroom.main(["--mode", "gate", *args])
    out = flat(capsys.readouterr().out)
    assert "GATE one + two: identical 1/2, accepted wrongly []" in out
    assert "escalate 1, of which one pass is right: 1 ['q02']" in out

    headroom.main(["--mode", "self", *args])
    out = flat(capsys.readouterr().out)
    assert "k=1: 2/2" in out and "k=2: 1/2" in out and "flaky (1): ['q02:1']" in out


def test_a_single_pass_is_refused(headroom, tmp_path):
    with pytest.raises(SystemExit):
        headroom.main(["--mode", "self", "one=" + str(write_pass(tmp_path, "a.jsonl", {"q01": True}))])
