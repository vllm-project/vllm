#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The OpenAI-protocol contract bench: judge, request shape, client paths.

No network beyond a loopback server started here, no GPU, no harness: the client
under test only needs ``/v1/chat/completions`` to answer.
"""
import json
import os
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_openai_contracts as ob  # noqa: E402
import bench_voltron_contracts as vc  # noqa: E402


# ------------------------------------------------------------------- the judge

def ideal_answer(contract, i):
    """An answer that carries exactly the expected values."""
    values = ob.expected(contract, i)
    if contract == "classify":
        return json.dumps({"classe": values[0]})
    if contract == "numbers":
        return json.dumps({"rapport": f"Le service a traite {values[0]} requetes, p95 {values[1]} ms, "
                                      f"decode {values[2]} tok/s. Rien d'autre a signaler."})
    if contract == "extract":
        values = ob.expected(contract, i)
        if i % 2:
            return json.dumps(dict(zip(vc.BUILDERS[contract](i)["fields"], values)))
        return json.dumps({"fenetre": f"{values[0]} -> {values[1]}", "lignes": values[2],
                           "erreurs": values[3], "service": values[4]})
    return json.dumps({"cles_modifiees": values})


@pytest.mark.parametrize("contract", ob.CONTRACTS)
def test_ideal_answers_pass_for_every_task_shape(contract):
    for i in range(60):
        ok, missing = ob.judge(contract, i, ideal_answer(contract, i))
        assert ok, (contract, i, missing)


@pytest.mark.parametrize("contract", ob.CONTRACTS)
def test_a_missing_value_fails(contract):
    values = ob.expected(contract, 0)
    wrong = list(values)
    wrong[0] = "valeur-absente-du-texte"
    ok, missing = ob.judge(contract, 0, json.dumps(wrong))
    assert not ok and missing == [values[0]]


def test_expected_values_are_really_in_the_task_data():
    """extract and numbers: the judge must not expect something the task never carried."""
    for i in range(60):
        task = vc.extract_task(i)
        hay = ob.fold(json.dumps(task, ensure_ascii=False))
        for value in ob.expected("extract", i):
            assert ob.found(hay, value), (i, value)
        task = vc.numbers_task(i)
        assert task["numbers"] == ob.expected("numbers", i)
        assert len(ob.expected("diff", i)) == 3


def test_classify_rejects_an_answer_naming_every_class():
    ok, missing = ob.judge("classify", 0, '{"classe": "incident demande reclamation"}')
    wanted = ob.expected("classify", 0)[0]
    assert not ok
    assert sorted(missing) == sorted("!" + c for c in vc.CLASSES if c != wanted)


def test_number_matching_is_whole_word_and_accent_free():
    assert ob.found(ob.fold("120 lignes"), "120")
    assert not ob.found(ob.fold("1212 lignes"), "12")
    assert ob.found(ob.fold("Equipe Recouvrement"), "Équipe recouvrement")


# ------------------------------------------------------------ the request shape

def test_request_carries_the_task_and_the_model():
    body = ob.build("extract", 1, "some-model", 64, 0.0, {"enable_thinking": False})
    assert body["model"] == "some-model" and body["max_tokens"] == 64
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    user = body["messages"][-1]["content"]
    task = vc.extract_task(1)
    for key, value in task.items():
        if key != "type":
            assert json.dumps(value, ensure_ascii=False) in user, key
    assert "chat_template_kwargs" not in ob.build("diff", 0, "m", 8, 0.0, "")


# ------------------------------------------------------- the client's outcomes

def test_answer_text_handles_the_shapes_directly():
    assert ob.answer_text({"choices": [{"message": "string"}]}) == (None, "shape")
    assert ob.answer_text({"choices": [{"message": {"content": {"a": 1}}}]}) == (None, "shape")
    assert ob.answer_text({"choices": []}) == (None, "no-choice")
    assert ob.answer_text({"choices": [{"message": {"content": ""}}]}) == (None, "empty")
    assert ob.answer_text({"choices": [{"message": {"content": "  ", "reasoning": {"a": 1}}}]}) == (
        None, "empty")


def test_a_shape_answer_does_not_stop_the_run(server, monkeypatch):
    """A 200 whose usage is not an object raised outside the parse guard."""
    c = client(server)
    body = json.dumps({"choices": [{"message": {"content": "incident"}}],
                       "usage": "not-an-object"}).encode()

    class Resp:
        status = 200

        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Resp())
    r = c.send(("classify", 0))
    assert r["stage"] == "shape" and not r["ok"] and r["detail"]
    s = ob.summarize([r], 1.0)
    assert s["stages"] == {"shape": 1} and s["failures"]["shape"]


def run_main_offline(monkeypatch, *argv):
    """main() without network or waiting: sends succeed at once, pauses are recorded."""
    events = []

    class Ex:  # synchronous: a run's whole sequence is recorded, then its tasks are sent
        def __init__(self, max_workers=0):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, fn, seq):
            seq = list(seq)
            events.append(("run", tuple(item[0] for item in seq)))
            return [fn(item) for item in seq]

    monkeypatch.setattr(ob, "ThreadPoolExecutor", Ex)
    monkeypatch.setattr(ob.time, "sleep", lambda s: events.append(("pause", s)))
    monkeypatch.setattr(ob.Client, "send", lambda self, item: {
        "contract": item[0], "wall": 0.1, "ok": True, "stage": "ok", "served": "m",
        "detail": "", "completion_tokens": 1})
    monkeypatch.setattr(ob.sys, "argv", ["bench", "--base", "http://x", "--model", "m",
                                         "--min-tasks", "1", "--tasks-per-worker", "2"] + list(argv))
    ob.main()
    return events


def test_a_pause_separates_every_pair_of_runs_including_before_the_mix(monkeypatch):
    events = run_main_offline(
        monkeypatch, "--contracts", "classify", "extract", "--ns", "1", "--pause-s", "7")
    assert events == [
        ("run", ("classify", "classify")),
        ("pause", 7),
        ("run", ("extract", "extract")),
        ("pause", 7),
        ("run", ("classify", "extract")),
    ]


def test_no_pause_is_asked_none_is_taken(monkeypatch):
    events = run_main_offline(monkeypatch, "--contracts", "classify", "extract",
                              "--ns", "1", "--pause-s", "0")
    assert [e[0] for e in events] == ["run", "run", "run"]


class Handler(BaseHTTPRequestHandler):
    script = {}

    def log_message(self, *args):
        pass

    def do_POST(self):
        n = len(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        kind = self.script.get(n, "ok")
        if kind == "500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")
            return
        if kind == "echo-key":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b"invalid api key: not-a-real-key")
            return
        if kind == "echo-key-late":
            self.send_response(401)
            self.end_headers()
            # The key starts at byte 150, so a cut at 160 bytes would keep a
            # recognisable prefix of it.
            self.wfile.write(b"x" * 150 + b"not-a-real-key")
            return
        if kind == "garbage":
            body = b"not json"
        else:
            content = {
                "ok": ideal_answer(*self._contract(n)),
                "wrong": "aucune valeur demandee ici",
                "empty": "",
            }[kind if kind != "usage-string" else "ok"]
            message = {"role": "assistant", "content": content}
            if kind == "empty":
                message["reasoning_content"] = "je reflechis sans conclure"
            tokens = "7" if kind == "usage-string" else 7
            body = json.dumps({"model": "served-as", "usage": {"completion_tokens": tokens},
                               "choices": [{"message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _contract(n):
        for contract in ob.CONTRACTS:
            for i in range(60):
                if len(json.dumps(ob.build(contract, i, "some-model", 64, 0.0, None),
                                    ensure_ascii=False).encode()) == n:
                    return contract, i
        return "diff", 0


@pytest.fixture()
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def scripted(kind, contract, i):
    Handler.script = {len(json.dumps(ob.build(contract, i, "some-model", 64, 0.0, None),
                                     ensure_ascii=False).encode()): kind}


def client(base):
    return ob.Client(base, {"Authorization": "Bearer not-a-real-key"}, 10, "some-model", 64, 0.0, None)


def test_ok_wrong_and_http_error_paths(server):
    c = client(server)
    for kind, stage, ok in (("ok", "ok", True), ("wrong", "wrong", False), ("500", "http_500", False),
                            ("garbage", "unparsable", False), ("empty", "reasoning-only", False)):
        scripted(kind, "extract", 3)
        r = c.send(("extract", 3))
        assert (r["stage"], r["ok"]) == (stage, ok), kind
        if stage in ("ok", "wrong"):
            assert r["served"] == "served-as" and r["completion_tokens"] == 7


def test_transport_failure_is_reported_not_raised():
    r = client("http://127.0.0.1:9").send(("classify", 0))
    assert r["stage"] == "transport" and not r["ok"] and r["wall"] >= 0


def test_a_non_numeric_token_count_does_not_stop_the_report(server):
    c = client(server)
    scripted("ok", "extract", 3)
    good = c.send(("extract", 3))
    scripted("usage-string", "extract", 3)
    r = c.send(("extract", 3))
    assert r["stage"] == "ok" and r["completion_tokens"] is None
    s = ob.summarize([good, r], 1.0)
    assert s["tasks"] == 2 and s["completion_tokens_mean"] == 7.0


def test_an_echoed_key_is_scrubbed_from_the_report(server):
    c = client(server)
    scripted("echo-key", "extract", 3)
    r = c.send(("extract", 3))
    assert r["stage"] == "http_401" and "<key>" in r["detail"]
    assert "not-a-real-key" not in r["detail"]
    assert "not-a-real-key" not in json.dumps(ob.summarize([r], 1.0))


def test_a_key_straddling_the_160_byte_cut_leaves_no_prefix(server):
    c = client(server)
    scripted("echo-key-late", "extract", 3)
    r = c.send(("extract", 3))
    assert r["stage"] == "http_401" and "<key>" in r["detail"]
    # Truncating before scrubbing kept 'not-a-real-' here.
    assert "not-a-real" not in r["detail"]
    assert "not-a-real" not in json.dumps(ob.summarize([r], 1.0))


def test_every_failing_path_carries_a_reason(server):
    c = client(server)
    for kind, stage in (("wrong", "wrong"), ("500", "http_500"), ("garbage", "unparsable")):
        scripted(kind, "extract", 3)
        r = c.send(("extract", 3))
        assert r["stage"] == stage and r["detail"].strip(), kind
    scripted("empty", "extract", 3)
    r = c.send(("extract", 3))
    assert r["stage"] == "reasoning-only" and r["detail"].strip()


def test_failures_keep_the_reason_in_the_summary(server):
    c = client(server)
    scripted("500", "extract", 3)
    r = c.send(("extract", 3))
    scripted("wrong", "extract", 3)
    w = c.send(("extract", 3))
    assert r["detail"] and r["detail"] not in w["detail"]
    s = ob.summarize([r, w], 1.0)
    assert s["failures"]["http_500"][r["detail"]]["n"] == 1
    entry = s["failures"]["wrong"][w["detail"]]
    assert entry["n"] == 1 and entry["contracts"] == {"extract": 1}


def test_failures_cap_distinct_texts_without_losing_counts():
    rows = [{"contract": "extract", "wall": 0.1, "ok": False, "stage": "transport",
             "detail": f"raison-{i}"} for i in range(5)]
    rows.append({"contract": "extract", "wall": 0.1, "ok": True, "stage": "ok", "detail": ""})
    f = ob.failure_details(rows, limit=2)["transport"]
    assert sum(e["n"] for e in f.values()) == 5 and len(f) == 3
    assert f["<more>"]["n"] == 3
    assert ob.failure_details(rows[:0]) == {}


def test_summarize_counts_stages_and_served_models():
    rows = [{"contract": "extract", "wall": 0.2, "ok": True, "stage": "ok", "served": "m",
             "completion_tokens": 4},
            {"contract": "extract", "wall": 0.4, "ok": False, "stage": "wrong", "served": "m",
             "completion_tokens": 6}]
    s = ob.summarize(rows, 1.0)
    assert s["ok_per_s"] == 1.0 and s["fail_rate"] == 0.5 and s["p50_s"] == 0.2
    assert s["stages"] == {"ok": 1, "wrong": 1} and s["served"] == {"m": 2}
    assert s["completion_tokens_mean"] == 5.0
    assert ob.summarize([], 0.0)["p50_s"] is None and ob.summarize([], 0.0)["fail_rate"] is None
