"""The copy-bench reader builds and parses its answers without a network.

No model, no endpoint: `build_prompt` and `parse_answer` are the parts that decide
what a reader is asked and how its answer is read, so they are the parts pinned.
"""
import importlib.util
import json
import os
from pathlib import Path

PATH = Path(__file__).with_name("copy_bench_reader.py")
spec = importlib.util.spec_from_file_location("copy_bench_reader", PATH)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)

ROW = {
    "id": "org/repo#7",
    "decision": "pause",
    "gold_passage": "C2",
    "passages": [["T", "Titre du fil"], ["B1", "Corps du fil"],
                 ["C1", "Premier commentaire"], ["C2", "Le commentaire qui porte la preuve"]],
}


def test_prompt_carries_the_decision_every_passage_and_the_json_form():
    prompt = reader.build_prompt(ROW)
    assert "org/repo#7" in prompt
    assert "pause" in prompt
    for pid, text in ROW["passages"]:
        assert "[%s] %s" % (pid, text) in prompt
    assert '"passage_id"' in prompt


def test_answer_naming_a_passage():
    assert reader.parse_answer('{"passage_id": "C2"}', "u#1") == {"id": "u#1", "passage_id": "C2"}


def test_answer_in_a_fenced_block_or_behind_prose():
    fenced = 'Voici :\n```json\n{"passage_id": "C2"}\n```\n'
    assert reader.parse_answer(fenced, "u#1")["passage_id"] == "C2"
    prose = 'Le passage est le suivant.\n{"passage_id": "C2"}\nVoilà.'
    assert reader.parse_answer(prose, "u#1")["passage_id"] == "C2"


def test_answer_copying_text():
    answer = reader.parse_answer(json.dumps({"text": "Le commentaire qui porte la preuve"}), "u#1")
    assert answer == {"id": "u#1", "text": "Le commentaire qui porte la preuve"}


def test_no_usable_answer():
    assert reader.parse_answer("", "u#1") is None
    assert reader.parse_answer("Je ne sais pas.", "u#1") is None
    assert reader.parse_answer('{"passage_id": "   "}', "u#1") is None
    assert reader.parse_answer('{"other": 1}', "u#1") is None


def test_window_shows_only_the_last_passages_under_their_ids():
    prompt = reader.build_prompt(ROW, window=2)
    assert "[C1] Premier commentaire" in prompt
    assert "[C2] Le commentaire qui porte la preuve" in prompt
    assert "[T] Titre du fil" not in prompt and "[B1] Corps du fil" not in prompt


def test_without_a_window_every_passage_is_shown():
    assert reader.build_prompt(ROW, window=0) == reader.build_prompt(ROW)


def test_reverse_lists_the_window_newest_first():
    prompt = reader.build_prompt(ROW, window=4, reverse=True)
    order = [prompt.index("[%s]" % pid) for pid in ("T", "B1", "C1", "C2")]
    assert order == sorted(order, reverse=True)
    assert reader.build_prompt(ROW) == reader.build_prompt(ROW, reverse=False)


def test_the_request_carries_the_thinking_switch_and_the_budget():
    off = json.loads(reader.build_body("m", "p", 0.0, False, 600))
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert off["max_tokens"] == 600 and off["temperature"] == 0.0
    on = json.loads(reader.build_body("m", "p", 0.0, True, 4096))
    assert on["chat_template_kwargs"] == {"enable_thinking": True}
    assert on["max_tokens"] == 4096


def test_a_first_broken_object_does_not_hide_the_answer():
    content = '{"broken": \n{"passage_id": "C2"}'
    assert reader.parse_answer(content, "u#1")["passage_id"] == "C2"


def test_call_reports_how_an_answer_ended():
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            choice = {"finish_reason": "length", "message": {"content": ""}}
            usage = {"completion_tokens": 16384}
            return json.dumps({"choices": [choice], "usage": usage}).encode("utf-8")

    opener, reader.urllib.request.urlopen = reader.urllib.request.urlopen, (
        lambda *args, **kwargs: Response())
    try:
        got = reader.call("http://h/v1", "k", "m", "p", 0.0, 1.0, True, 16384)
    finally:
        reader.urllib.request.urlopen = opener
    assert got == ("", "length", {"completion_tokens": 16384})


def test_a_cut_answer_logs_its_cause_and_its_cost(tmp_path, capsys, monkeypatch):
    bench, out, env = (tmp_path / name for name in
                       ("bench.jsonl", "answers.jsonl", "mellum.env"))
    bench.write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    env.write_text("VLLM_API_KEY=test\n", encoding="utf-8")
    cut = ("", "length", {"completion_tokens": 16384})
    monkeypatch.setattr(reader, "call", lambda *args, **kwargs: cut)
    assert reader.main(["--bench", str(bench), "--out", str(out),
                        "--env-file", str(env)]) == 1
    log = capsys.readouterr().out
    assert "no-json finish=length tokens=16384" in log
    assert "cut_completion_tokens=16384" in log and not out.read_text(encoding="utf-8")


def test_the_key_line_is_named_so_a_seat_env_can_be_used(tmp_path, monkeypatch):
    env = tmp_path / "seat.env"
    env.write_text("VLLM_API_KEY_SHORT=other\nVLLM_API_KEY_MEDIUM=right\n", encoding="utf-8")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    assert reader.read_key(str(env), "VLLM_API_KEY_MEDIUM") == "right"


def test_gate_retries_a_red_reading_and_passes_an_open_one(monkeypatch):
    monkeypatch.setattr(reader.time, "sleep", lambda seconds: None)
    readings = iter([{"verdict": "red"}, {"verdict": "green", "running": 2}])
    urls = []

    def run(script, env):
        urls.append(env.get("SWIFT_GATE_URL"))
        return next(readings)

    got = reader.gate("http://h/metrics", tries=3, wait_s=0, runner=run)
    assert got["verdict"] == "green" and len(urls) == 2
    assert urls[0] == "http://h/metrics"


def test_gate_exhausts_its_readings_and_unknown_is_never_open(monkeypatch):
    monkeypatch.setattr(reader.time, "sleep", lambda seconds: None)
    for verdict in ("red", "unknown"):
        seen = []

        def run(script, env, verdict=verdict):
            seen.append(1)
            return {"verdict": verdict}

        assert reader.gate(tries=2, wait_s=0, runner=run)["verdict"] == verdict
        assert len(seen) == 2


def test_run_gate_reads_the_last_json_line_and_carries_the_exit(tmp_path):
    script = tmp_path / "fake_gate.py"
    script.write_text('print("noise")\n'
                      'print(\'{"verdict": "red", "reason": "host-commit"}\')\n'
                      "raise SystemExit(2)\n", encoding="utf-8")
    assert reader._run_gate(script, dict(os.environ)) == {
        "verdict": "red", "reason": "host-commit", "exit": 2}
    silent = tmp_path / "silent.py"
    silent.write_text("raise SystemExit(3)\n", encoding="utf-8")
    assert reader._run_gate(silent, dict(os.environ))["verdict"] == "unknown"


def test_a_closed_gate_stops_before_any_call(tmp_path, capsys, monkeypatch):
    bench, out, env = (tmp_path / name for name in
                       ("bench.jsonl", "answers.jsonl", "mellum.env"))
    bench.write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    env.write_text("VLLM_API_KEY=test\n", encoding="utf-8")

    def boom(*args, **kwargs):
        raise AssertionError("the engine was called behind a closed gate")

    monkeypatch.setattr(reader, "call", boom)
    monkeypatch.setattr(reader, "gate", lambda *a, **k: {"verdict": "red"})
    code = reader.main(["--bench", str(bench), "--out", str(out),
                        "--env-file", str(env), "--gate"])
    assert code == 2
    log = capsys.readouterr().out
    assert "STOP: gate red" in log and "stopped=gate" in log
    assert not out.read_text(encoding="utf-8")


def test_an_open_gate_lets_every_unit_through(tmp_path, monkeypatch):
    bench, out, env = (tmp_path / name for name in
                       ("bench.jsonl", "answers.jsonl", "mellum.env"))
    bench.write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    env.write_text("VLLM_API_KEY=test\n", encoding="utf-8")
    calls = []

    def gated(*args, **kwargs):
        calls.append(1)
        return {"verdict": "yellow"}

    monkeypatch.setattr(reader, "gate", gated)
    monkeypatch.setattr(reader, "call",
                        lambda *a, **k: ('{"passage_id": "C2"}', "stop", {}))
    code = reader.main(["--bench", str(bench), "--out", str(out),
                        "--env-file", str(env), "--gate"])
    assert code == 0 and len(calls) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["passage_id"] == "C2"
