# -*- coding: utf-8 -*-
"""Tests de la campagne de charge #624 (`campagne_624.py`).

Aucun moteur, aucune charge reelle : fonctions pures, forme de la requete de
sonde, arrets propres, et deux executions completes de `main()` hors ligne.

Le pilote est archive OCTET POUR OCTET tel qu'il a produit les chiffres du
06/12 (`myia_vllm/_iteration_log/624_campagne_charge/NOTES.md`). Ses defauts
connus y sont consignes, pas corriges ici : un test ne doit pas figer un
comportement qu'on veut changer (voir § « Instrument defects » du NOTES).
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campagne_624 as camp  # noqa: E402

KEY = "not-a-real-key"


# --------------------------------------------------------------- the neighbour

def test_the_driver_finds_the_bench_it_imports_next_to_it():
    """Archive dans le depot, le pilote doit trouver `bench_voltron_contracts.py`."""
    bench = camp.load_bench("")
    assert os.path.basename(bench.__file_used) == "bench_voltron_contracts.py"
    import hashlib
    with open(bench.__file_used, "rb") as fh:
        assert bench.__digest__ == hashlib.sha256(fh.read()).hexdigest()
    for helper in ("read_metrics", "counters_delta", "summarize", "usage_delta", "Sampler"):
        assert hasattr(bench, helper), helper


# ------------------------------------------------------------------- the corpus

def write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_load_corpus_keeps_real_headers_only(tmp_path):
    digest = write(tmp_path, "digest.jsonl", [
        json.dumps({"number": 71700, "title": "  Fix the pool  ", "is_pr": True}),
        json.dumps({"number": 71701, "title": "RFC: one tier", "is_pr": False}),
        json.dumps({"number": 71700, "title": "duplicate", "is_pr": True}),
        json.dumps({"number": "71702", "title": "not an int", "is_pr": True}),
        json.dumps({"number": 71703, "title": "   ", "is_pr": True}),
        "not json at all",
        "",
    ])
    assert camp.load_corpus(digest) == [
        {"ligne": "PR #71700 : Fix the pool"},
        {"ligne": "Issue #71701 : RFC: one tier"},
    ]


def test_load_corpus_of_an_empty_digest_is_empty(tmp_path):
    assert camp.load_corpus(write(tmp_path, "empty.jsonl", [""])) == []


# ---------------------------------------------------------------------- the key

def test_read_key_prefers_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CAMP_TEST_KEY", "from-env")
    assert camp.read_key(write(tmp_path, "x.env", ["CAMP_TEST_KEY=from-file"]), "CAMP_TEST_KEY") == "from-env"


def test_read_key_reads_the_env_file_and_strips_quotes(monkeypatch, tmp_path):
    monkeypatch.delenv("CAMP_TEST_KEY", raising=False)
    env = write(tmp_path, "x.env", ["OTHER=1", 'CAMP_TEST_KEY="quoted-value"'])
    assert camp.read_key(env, "CAMP_TEST_KEY") == "quoted-value"


# ---------------------------------------------------------------- the stop-sign

def test_stop_keeps_the_first_reason(capsys):
    stop = camp.Stop(None)
    assert stop.stopped is None
    stop.set("plafond etage c depasse : 17 > 16 appels")
    stop.set("66.7 % d'echec (seuil 5 %)")
    assert stop.stopped == "plafond etage c depasse : 17 > 16 appels"
    assert "ARRET PROPRE : plafond etage c depasse : 17 > 16 appels" in capsys.readouterr().out


def test_stop_file_arms_the_stop(tmp_path):
    stop = camp.Stop(str(tmp_path / "absent.STOP"))
    stop.check_file()
    assert stop.stopped is None
    (tmp_path / "campagne.STOP").write_text("", encoding="utf-8")
    other = camp.Stop(str(tmp_path / "campagne.STOP"))
    other.check_file()
    assert other.stopped == "fichier d'arret present"


# -------------------------------------------------------------------- the maths

def test_prefix_hit_ratio():
    assert camp.prefix_hit_ratio({"prefix_cache_queries_total": 800.0,
                                  "prefix_cache_hits_total": 200.0}) == 0.25
    assert camp.prefix_hit_ratio({"prefix_cache_queries_total": 800.0,
                                  "prefix_cache_hits_total": 0.0}) == 0.0
    assert camp.prefix_hit_ratio({"prefix_cache_queries_total": 800.0}) is None
    assert camp.prefix_hit_ratio({"prefix_cache_queries_total": 0.0,
                                  "prefix_cache_hits_total": 0.0}) is None
    assert camp.prefix_hit_ratio({}) is None


def test_utc_is_iso_z():
    assert camp.utc(0) == "1970-01-01T00:00:00Z"


# ------------------------------------------------------- the probe request shape

class Handler(BaseHTTPRequestHandler):
    seen = []
    reply = {"status": 200, "body": b"{}"}

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        Handler.seen.append({"path": self.path, "headers": dict(self.headers.items()),
                             "body": json.loads(raw.decode("utf-8"))})
        self.send_response(Handler.reply["status"])
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(Handler.reply["body"])


@pytest.fixture()
def server():
    Handler.seen = []
    Handler.reply = {"status": 200, "body": b"{}"}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d" % httpd.server_port
    httpd.shutdown()


def reply(status, payload):
    Handler.reply = {"status": status,
                     "body": payload if isinstance(payload, bytes) else json.dumps(payload).encode()}


def test_task_sends_the_extract_contract_and_the_probe_header(server):
    reply(200, {"ok": True, "stage": "a", "turns": 1})
    r = camp.Client(server, KEY, 10).task({"ligne": "PR #71980 : Fix the offsets"})
    assert (r["ok"], r["stage"], r["turns"]) == (True, "a", 1)
    sent = Handler.seen[-1]
    assert sent["path"] == "/v1/task"
    assert sent["headers"]["X-Voltron-Probe"] == "1"
    assert sent["headers"]["X-Voltron-Caller"] == camp.CALLER
    assert sent["headers"]["Authorization"] == "Bearer " + KEY
    body = sent["body"]
    assert body["type"] == "extract" and body["data"] == "PR #71980 : Fix the offsets"
    assert body["fields"] == camp.FIELDS and body["spec"] == camp.SPEC
    assert body["instruction"] == camp.INSTR


def test_a_structured_http_error_keeps_its_stage(server):
    reply(500, {"ok": False, "stage": "b", "turns": 4, "detail": "second lecteur"})
    r = camp.Client(server, KEY, 10).task({"ligne": "x"})
    assert (r["ok"], r["stage"], r["turns"]) == (False, "b", 4)


def test_a_non_json_http_error_becomes_the_status_stage(server):
    reply(401, b"invalid api key: " + KEY.encode())
    r = camp.Client(server, KEY, 10).task({"ligne": "x"})
    assert r["stage"] == "http-401" and not r["ok"]
    assert KEY not in r["detail"]


def test_a_non_json_200_is_unparsable(server):
    reply(200, b"not json")
    r = camp.Client(server, KEY, 10).task({"ligne": "x"})
    assert r["stage"] == "unparsable" and r["detail"].startswith("HTTP 200")


def test_a_key_straddling_the_cut_leaves_no_prefix(server):
    """`detail` est coupe a 120 octets : la substitution doit passer AVANT."""
    reply(500, {"ok": False, "stage": "b", "detail": "x" * 110 + KEY + "y" * 40})
    r = camp.Client(server, KEY, 10).task({"ligne": "x"})
    assert "<cle>" in r["detail"] and len(r["detail"]) == 120
    for cut in range(8, len(KEY)):
        assert KEY[:cut] not in r["detail"]


def test_a_transport_failure_is_reported_not_raised():
    r = camp.Client("http://127.0.0.1:9", KEY, 5).task({"ligne": "x"})
    assert r["stage"] == "transport" and not r["ok"] and r["turns"] == 0


# --------------------------------------------------------- host instrumentation

class FakeProc:
    def __init__(self, stdout):
        self.stdout = stdout


def test_run_cmd_decodes_oem_bytes_instead_of_dying(monkeypatch):
    """`text=True` lit en cp1252 et meurt sur un octet OEM (netstat, tasklist)."""
    monkeypatch.setattr(camp, "subprocess",
                        type("S", (), {"run": staticmethod(lambda *a, **k: FakeProc(b"ab\x90cd"))}))
    assert camp.run_cmd(["netstat"]) == "ab�cd"


def test_run_cmd_returns_none_for_an_unknown_command():
    assert camp.run_cmd(["definitely-not-a-command-xyz-624"]) is None


def test_find_facade_pid_matches_the_listening_line_only(monkeypatch):
    text = "\n".join([
        "  TCP    0.0.0.0:5029         0.0.0.0:0              LISTENING       80872",
        "  TCP    127.0.0.1:5029       127.0.0.1:52344        ESTABLISHED     80872",
        "  TCP    0.0.0.0:15029        0.0.0.0:0              LISTENING       99999",
    ])
    monkeypatch.setattr(camp, "run_cmd", lambda cmd: text)
    assert camp.find_facade_pid(5029) == 80872
    monkeypatch.setattr(camp, "run_cmd", lambda cmd: None)
    assert camp.find_facade_pid(5029) is None


def test_host_sample_reads_the_french_memory_field(monkeypatch):
    """tasklist fr-FR separe les milliers par une espace fine (U+202F)."""
    replies = {
        "tasklist": '"python.exe","80872","Console","1","38 640 Ko"',
        "nvidia-smi": "7173, 69",
    }

    def fake(cmd):
        return replies["tasklist"] if cmd[0] == "tasklist" else replies["nvidia-smi"]

    monkeypatch.setattr(camp, "run_cmd", fake)
    assert camp.host_sample(80872, "nvidia-smi") == (38640, 7173.0, 69.0)
    monkeypatch.setattr(camp, "run_cmd", lambda cmd: None)
    assert camp.host_sample(80872, "nvidia-smi") == (None, None, None)


class FakeSampler:
    def __init__(self, engine=""):
        self.brackets = []
        self.stop = threading.Event()

    def start(self):
        pass

    def begin(self):
        self.brackets.append("begin")

    def end_window(self):
        self.brackets.append("end")
        return {"vllm:num_requests_running": 4.0}


class FakeBench:
    def __init__(self, snaps):
        self.snaps, self.reads = list(snaps), 0

    def read_metrics(self, engine):
        self.reads += 1
        return self.snaps.pop(0) if len(self.snaps) > 1 else self.snaps[0]

    def counters_delta(self, before, after):
        return {"delta": (before, after)}

    def usage_delta(self, before, after):
        return []

    def summarize(self, results, wall):
        stages = {}
        for r in results:
            stages[r["stage"]] = stages.get(r["stage"], 0) + 1
        ok = sum(1 for r in results if r["ok"])
        return {"tasks": len(results), "wall_s": wall,
                "fail_rate": round(1 - ok / len(results), 4) if results else None,
                "ok_per_s": ok / wall if wall else 0.0, "stages": stages,
                "p50_s": 0.01, "p95_s": 0.02}


def test_wave_brackets_the_sampler_and_returns_the_delta():
    bench, sampler = FakeBench([{"a": 1}, {"b": 2}]), FakeSampler()
    sent = []
    results, wall, peaks, delta = camp.wave(
        lambda item: sent.append(item) or {"ok": True}, bench, sampler, "http://x", [1, 2, 3], 2)
    assert len(results) == 3 and sent == [1, 2, 3]
    assert sampler.brackets == ["begin", "end"]
    assert peaks == {"vllm:num_requests_running": 4.0}
    assert delta == {"delta": ({"a": 1}, {"b": 2})}
    assert wall >= 0


def test_settle_waits_only_while_requests_are_in_flight(monkeypatch):
    sleeps = []
    monkeypatch.setattr(camp.time, "sleep", lambda s: sleeps.append(s))
    camp.settle(FakeBench([{}]), "http://x")
    assert sleeps == []
    camp.settle(FakeBench([{("vllm:num_requests_running", ""): 1.0}, {}]), "http://x")
    assert sleeps == [0.5]


# ------------------------------------------------- the whole campaign, offline

class FakeClient:
    stage = "a"
    turn_c_after = None      # tous les appels au-dela du Nieme montent en etage c

    def __init__(self, base, key, timeout):
        self.calls = []

    def get(self, path, timeout=20):
        if path == "/v1/usage":
            return {"tasks_total": 6319}
        return {"engine": True, "engine_url": "http://127.0.0.1:1"}

    def task(self, item):
        FakeClient.calls.append(item["ligne"])
        time.sleep(0.02)      # laisse les ouvriers entrer : le sort des appels en vol est deterministe
        if FakeClient.turn_c_after is not None and len(FakeClient.calls) > FakeClient.turn_c_after:
            FakeClient.stage = "c"
        return {"wall": 0.02, "ok": True, "stage": FakeClient.stage, "turns": 1, "detail": ""}


@pytest.fixture()
def offline(monkeypatch, tmp_path):
    FakeClient.calls = []
    FakeClient.stage = "a"
    FakeClient.turn_c_after = None
    monkeypatch.setattr(camp, "Client", FakeClient)
    monkeypatch.setattr(camp, "find_facade_pid", lambda port: None)
    monkeypatch.setattr(camp, "host_sample", lambda pid, smi: (38656, 7173.0, 69.8))
    monkeypatch.setenv("CAMP_TEST_KEY", KEY)
    monkeypatch.setattr(camp.shutil, "which", lambda name: None)
    bench = FakeBench([{}])
    bench.Sampler = FakeSampler
    bench.__file_used, bench.__digest__ = "fake_bench.py", "0" * 64
    monkeypatch.setattr(camp, "load_bench", lambda path: bench)
    digest = write(tmp_path, "digest.jsonl",
                   [json.dumps({"number": 100 + i, "title": "t%d" % i, "is_pr": True})
                    for i in range(6)])
    return tmp_path, digest


def run_main(tmp_path, digest, *argv):
    out = tmp_path / "rapport.json"
    argv = ["campagne", "--base", "http://x", "--digest", digest,
            "--env-file", str(tmp_path / "absent.env"), "--key-env", "CAMP_TEST_KEY",
            "--stop-file", str(tmp_path / "absent.STOP"), "--soak-n", "4",
            "--timeout", "5", "--out", str(out)] + list(argv)
    old = sys.argv
    sys.argv = argv
    try:
        camp.main()
    finally:
        sys.argv = old
    return json.loads(out.read_text(encoding="utf-8"))


def test_a_campaign_stops_itself_at_the_stage_c_cap_and_sends_nothing_after(offline):
    """Le chemin qui a arrete la campagne du 06/12 : raison gardee verbatim."""
    tmp_path, digest = offline
    FakeClient.turn_c_after = 0
    report = run_main(tmp_path, digest, "--ns", "1", "--passes", "1", "--soak-min", "0",
                      "--limit-items", "6", "--stage-c-cap", "1")
    assert report["aborted"] == "plafond etage c depasse : 2 > 1 appels"
    assert report["stage_c_calls"] == 2
    # 6 elements a N=1 : 2 appels emis (c), les 4 suivants restent `skipped`.
    assert len(FakeClient.calls) == 2
    assert report["pass_runs"][0]["stages"] == {"c": 2, "skipped": 4}
    assert report["usage_changed_keys_total"] == []


def test_calls_already_in_flight_finish_above_the_cap(offline):
    """16 -> 18 en production : les appels deja en vol finissent au-dela du plafond.
    Les vagues restent calmes, c'est le soak (ici 20 s a N=4) qui depasse."""
    tmp_path, digest = offline
    FakeClient.turn_c_after = 4          # les 4 appels de la vague N=4, puis le soak monte
    report = run_main(tmp_path, digest, "--ns", "4", "--passes", "2", "--soak-min", "0.02",
                      "--limit-items", "4", "--stage-c-cap", "1")
    assert report["aborted"] == "plafond etage c depasse : 2 > 1 appels"
    # 4 appels en vol au moment du depassement + au plus quelques-uns deja engages :
    # le plafond n'annule jamais les appels partis, il borne la vague suivante.
    assert report["stage_c_calls"] > report["stage_c_cap"] >= 1
    soak_calls = report["soak_buckets"][0]["stages"]
    assert soak_calls == {"c": report["stage_c_calls"]}
    assert report["stage_c_calls"] >= 4
    assert report["pass_runs"][0]["stages"] == {"a": 4}


def test_a_calm_campaign_reports_every_wave(offline):
    tmp_path, digest = offline
    report = run_main(tmp_path, digest, "--ns", "1", "3", "--passes", "1", "--soak-min", "0",
                      "--limit-items", "4")
    assert report["aborted"] is None
    assert [(r["pass"], r["n"], r["stages"]) for r in report["pass_runs"]] == [
        (1, 1, {"a": 4}), (1, 3, {"a": 4})]
    assert len(FakeClient.calls) == 8
