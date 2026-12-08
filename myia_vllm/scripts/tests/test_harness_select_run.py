"""Tests for the two-producer, one-verifier montage measurement."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTING = Path(__file__).resolve().parents[1] / "testing"

STUB_BENCH = '''
TOOLS = {"calc": {"type": "function", "function": {"name": "calculator"}}}
CODE = [dict(id="c01", name="add", doc="somme", tests="add(1, 2) == 3", ref="", examples="add(1, 2) == 3")]
TOOLS_ITEMS = [dict(id="t01", t=["calc"], q="Calcule.", check=lambda c, x: (False, "no"))]
FR_ITEMS = [dict(id="f01", q="Reponds.", check=lambda x: (x == "oui", "ok"))]
QA_ITEMS = [("q01", "Capitale ?", lambda x: (x == "Paris", "ok"))]
NIAH_ITEMS = [dict(id="n01", prompt="x" * 30000, check=lambda x: (False, "no"))]
def simulate(name, args): return {"result": 1}
def extract_code(text, name): return text
def run_tests(code, tests): return (True, "tests pass")
'''


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("harness_select_run", TESTING / "harness_select_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_choice_reads_the_three_forms(run):
    assert run.parse_choice("CHOICE: A") == ("A", None)
    assert run.parse_choice("**CHOICE:**\nB") == ("B", None)
    assert run.parse_choice("CHOICE: NEITHER\nANSWER: 42") == ("NEITHER", "42")
    assert run.parse_choice(None) == (None, None)
    assert run.parse_choice("I cannot decide.") == (None, None)


def row():
    return dict(id="f01", section="fr", candidates={
        "a": dict(label="model-one", ok=True, content="", calls=[]),
        "b": dict(label="model-two", ok=False, content="", calls=[])})


def test_judge_takes_the_picked_candidate_as_it_scored(run):
    assert run.judge(None, row(), "A", None) == (True, "picked model-one (right)")
    assert run.judge(None, row(), "B", None) == (False, "picked model-two (wrong)")
    assert run.judge(None, row(), None, None) == (False, "unusable reply (no CHOICE line)")
    assert run.judge(None, row(), "NEITHER", None) == (False, "unusable reply (NEITHER without answer)")


def test_judge_scores_the_own_answer_with_the_bench_oracle(run):
    bench = SimpleNamespace(FR_ITEMS=[dict(id="f01", q="q", check=lambda x: (x.strip() == "42", "vowel count"))],
                            CODE=[], TOOLS_ITEMS=[], QA_ITEMS=[], NIAH_ITEMS=[])
    assert run.judge(bench, row(), "NEITHER", "42") == (True, "own answer: vowel count")
    assert run.judge(bench, row(), "NEITHER", "41") == (False, "own answer: vowel count")


def test_user_prompt_shows_task_and_answers_but_never_the_model_names(run):
    prompt = run.user_prompt(dict(row(), task="TASK", tools=None))
    assert "TASK" in prompt and "Candidate A" in prompt and "Candidate B" in prompt
    assert "model-one" not in prompt and "model-two" not in prompt


def test_transcript_replays_the_calls_with_the_tool_replies(run):
    bench = SimpleNamespace(simulate=lambda name, args: {"value": 12})
    assert run.transcript({"calls": [["lookup", {"key": "alpha"}]]}, bench) == [
        '- lookup({"key": "alpha"}) -> {"value": 12}']
    assert run.transcript({}, bench) == []


def test_load_pass_keeps_the_scored_items_only(run, tmp_path):
    path = tmp_path / "pass.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"meta": True, "id": "meta"}, {"id": "c01", "section": "code", "ok": True},
        {"id": "p_n1", "section": "perf", "ok": True}, {"summary": True, "id": "sum"}]) + "\n",
        encoding="utf-8")
    assert list(run.load_pass(path)) == ["c01"]


def test_resolve_route_takes_the_seat_key_and_skips_a_placeholder(run, tmp_path, monkeypatch):
    config = tmp_path / "sk_agent_config.json"
    config.write_text(json.dumps({"models": [
        {"id": "x", "model_id": "m", "base_url": "http://hub/v1", "api_key": "YOUR_HUB_CLIENT_KEY_HERE"},
        {"id": "m", "model_id": "m", "base_url": "http://hub/v1", "api_key_env": "SEAT_KEY"}]}), encoding="utf-8")
    monkeypatch.setenv("SEAT_KEY", "seat-value")
    assert run.resolve_route(config, "m") == ("http://hub/v1", "seat-value")
    monkeypatch.delenv("SEAT_KEY")
    with pytest.raises(SystemExit):
        run.resolve_route(config, "m")
    with pytest.raises(SystemExit):
        run.resolve_route(config, "other")


def fake_gate(monkeypatch, run, readings):
    monkeypatch.setattr(run.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout=next(readings), stderr="", returncode=0))
    sleeps = []
    monkeypatch.setattr(run.time, "sleep", sleeps.append)
    return sleeps


def test_gate_waits_while_red_and_returns_the_first_open_reading(run, monkeypatch):
    sleeps = fake_gate(monkeypatch, run, iter(['{"verdict": "red"}', '{"verdict": "red"}',
                                               '{"verdict": "green", "running": 3.0}']))
    assert run.gate("http://engine/metrics", tries=5, wait_s=120)["verdict"] == "green"
    assert sleeps == [120, 120]


def test_gate_gives_up_at_the_limit_with_the_red_reading(run, monkeypatch):
    sleeps = fake_gate(monkeypatch, run, iter(['{"verdict": "red"}'] * 3))
    assert run.gate("http://engine/metrics", tries=2, wait_s=120)["verdict"] == "red"
    assert sleeps == [120, 120]


def write_pass(path, results):
    path.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")


def two_passes(tmp_path):
    """A stub bench and two recorded passes of it: c01 both pass, f01 only A, q01 only B, t01 and n01 (over the ceiling)."""
    bench = tmp_path / "bench.py"
    bench.write_text(STUB_BENCH, encoding="utf-8")
    items = ("c01", "t01", "f01", "q01", "n01")
    sections = {"c01": "code", "t01": "tools", "f01": "fr", "q01": "qa", "n01": "niah"}
    ok_a = {"c01": True, "t01": False, "f01": True, "q01": False, "n01": True}
    ok_b = {"c01": True, "t01": False, "f01": False, "q01": True, "n01": True}
    paths = {}
    for side, ok in (("a", ok_a), ("b", ok_b)):
        paths[side] = tmp_path / f"pass-{side}.jsonl"
        write_pass(paths[side], [dict(id=i, section=sections[i], ok=ok[i], content=f"answer-{side}",
                                      prompt_tokens=30000 if i == "n01" else 40) for i in items])
    return bench, paths, ok_a, ok_b


def test_plan_stratifies_blinds_and_excludes_what_the_verifier_cannot_read(run, tmp_path, capsys):
    bench, paths, ok_a, ok_b = two_passes(tmp_path)
    items = ("c01", "t01", "f01", "q01", "n01")
    plan_path = tmp_path / "plan.json"
    run.main(["plan", "--bench", str(bench), "--a", "one=" + str(paths["a"]), "--b", "two=" + str(paths["b"]),
              "--out", str(plan_path)])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in plan["items"]}
    assert {i: r["stratum"] for i, r in rows.items()} == {
        "c01": "both_pass", "f01": "a_only", "q01": "b_only", "t01": "both_fail", "n01": "both_pass"}
    assert "over the 7500 ceiling" in rows["n01"]["excluded"]
    assert json.loads(capsys.readouterr().out.strip())["verifier_calls"] == 4
    first = {rows[i]["candidates"]["a"]["label"] for i in items}
    assert first == {"one", "two"}, "the candidate order is drawn per item"
    for i in items:  # whatever the order, each side keeps its own verdict
        sides = {rows[i]["candidates"][s]["label"]: rows[i]["candidates"][s]["ok"] for s in ("a", "b")}
        assert sides == {"one": ok_a[i], "two": ok_b[i]}


def test_plan_swap_reverses_each_order_and_only_keeps_the_named_strata(run, tmp_path):
    bench, paths, _, _ = two_passes(tmp_path)
    plans = []
    for extra in ([], ["--swap", "--only", "a_only,b_only"]):
        plan_path = tmp_path / f"plan-{len(plans)}.json"
        run.main(["plan", "--bench", str(bench), "--a", "one=" + str(paths["a"]), "--b", "two=" + str(paths["b"]),
                  "--out", str(plan_path), *extra])
        plans.append({r["id"]: r for r in json.loads(plan_path.read_text(encoding="utf-8"))["items"]})
    for item_id, first in plans[0].items():
        for side, other in (("a", "b"), ("b", "a")):
            assert plans[1][item_id]["candidates"][side] == first["candidates"][other], "same draw, the other order"
    excluded = {i: r.get("excluded") for i, r in plans[1].items()}
    assert excluded.pop("n01").endswith("over the 7500 ceiling")  # the first reason wins
    assert excluded == {"c01": "stratum not selected", "t01": "stratum not selected", "f01": None, "q01": None}
    with pytest.raises(SystemExit):
        run.main(["plan", "--bench", str(bench), "--a", "one=" + str(paths["a"]), "--b", "two=" + str(paths["b"]),
                  "--out", str(tmp_path / "never.json"), "--only", "both_wrong"])


def test_report_scores_an_unverified_item_as_its_producer_alone(run, tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(
        labels={"a": "one", "b": "two"}, items=[
            dict(id="c01", stratum="both_pass", candidates={"a": dict(label="one", ok=True), "b": dict(label="two", ok=True)}),
            dict(id="c02", stratum="both_pass", excluded="ceiling",
                 candidates={"a": dict(label="one", ok=True), "b": dict(label="two", ok=False)}),
            dict(id="c03", stratum="a_only", candidates={"a": dict(label="one", ok=True), "b": dict(label="two", ok=False)}),
            dict(id="c04", stratum="a_only", candidates={"a": dict(label="two", ok=False), "b": dict(label="one", ok=True)}),
        ])), encoding="utf-8")
    run_file = tmp_path / "run.jsonl"
    write_pass(run_file, [dict(id="c01", stratum="both_pass", ok=True, choice="A", seconds=1.0, prompt_tokens=10, completion_tokens=2),
                          dict(id="c03", stratum="a_only", ok=True, choice="A", seconds=1.0, prompt_tokens=10, completion_tokens=2),
                          dict(id="c04", stratum="a_only", ok=False, choice="A", seconds=1.0, prompt_tokens=10, completion_tokens=2)])
    run.main(["report", "--plan", str(plan), "--run", str(run_file)])
    out = capsys.readouterr().out
    assert "producer alone: one=4  two=1  oracle union=4  items=4" in out
    assert "montage: 3/4 with 3 verifier calls (1 items served by one alone)" in out
