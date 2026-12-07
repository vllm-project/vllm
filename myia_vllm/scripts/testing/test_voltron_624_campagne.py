# -*- coding: utf-8 -*-
"""Tests de la campagne de charge #624 (`campagne_624.py`).

Aucun moteur, aucune charge reelle : fonctions pures, forme de la requete de
sonde, arrets propres, et des executions completes de `main()` hors ligne.

Le pilote qui a produit les chiffres du 06/12
(`myia_vllm/_iteration_log/624_campagne_charge/NOTES.md`, sha256 1efe9725…)
reste dans l'historique au commit `baa416863e`. La v2 corrige ses cinq defauts
d'instrument (D1-D5, § « Instrument defects » du NOTES) et ajoute `--plan`,
`--ns-later` et la gate de capacite de l'etage c ; chaque correctif a son test.
"""
import hashlib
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


def test_d3_a_missing_env_file_is_an_empty_key_not_a_traceback(monkeypatch, tmp_path):
    """06/12, D3 : `FileNotFoundError` au lieu de la sortie amicale."""
    monkeypatch.delenv("CAMP_TEST_KEY", raising=False)
    assert camp.read_key(str(tmp_path / "absent.env"), "CAMP_TEST_KEY") == ""
    assert camp.read_key("", "CAMP_TEST_KEY") == ""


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


def test_d1_bucket_span_is_truncated_by_the_end_of_the_soak():
    """06/12, D1 : 2 620 appels en 180 s imprimes a 8,73 ok/s (span de 300 s)."""
    assert camp.bucket_span(300.0, 180.4, 0) == 180.4
    assert camp.bucket_span(300.0, 1800.0, 0) == 300.0
    assert camp.bucket_span(300.0, 1800.0, 5) == 300.0
    assert camp.bucket_span(300.0, 1750.5, 4) == 300.0
    assert camp.bucket_span(300.0, 1750.5, 5) == 250.5
    assert camp.bucket_span(300.0, 0.0, 0) == 0.001


def test_d4_the_docstring_and_the_default_agree_on_the_waves():
    """06/12, D4 : la docstring oubliait N=1."""
    assert camp.DEFAULT_NS == [1, 6, 16, 32, 48, 64]
    assert "N = 1 / 6 / 16 / 32 / 48 / 64" in camp.__doc__


def test_port_of():
    assert camp.port_of("http://127.0.0.1:5031") == 5031
    assert camp.port_of("http://127.0.0.1:5029/") == 5029
    assert camp.port_of("http://x") == 80
    assert camp.port_of("https://hub.example/v1") == 443
    assert camp.port_of("") == 80


def test_parse_plan_reads_steps_and_refuses_the_rest():
    assert camp.parse_plan("w, s16:30 ,S64:7.5") == [("w", None, None), ("s", 16, 30.0), ("s", 64, 7.5)]
    assert camp.parse_plan("") == []
    assert camp.parse_plan(" , ") == []
    with pytest.raises(SystemExit, match="plan illisible : 'soak16'"):
        camp.parse_plan("w,soak16")
    with pytest.raises(SystemExit, match="attendu : w, s<N>:<minutes>"):
        camp.parse_plan("s16")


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


# --------------------------------------------------------------- the stage-c gate

def test_gate_probe_reads_the_verdict_line_and_the_exit_code(tmp_path):
    """Le script de gate est un processus a part : exit 0/1/2/3 = green/yellow/red/unknown.
    Le verdict doit etre dans la derniere ligne ET etre celui du code de sortie."""
    script = tmp_path / "gate.py"
    green, red = {"verdict": "green", "running": 3.0}, {"verdict": "red"}
    cases = [(0, '{"verdict": "green", "running": 3.0}', ("green", green)),
             (1, '{"verdict": "yellow"}', ("yellow", {"verdict": "yellow"})),
             (2, '{"verdict": "red"}', ("red", red)),
             (3, "metrics unreachable", ("unknown", {"error": "reponse illisible", "exit": 3,
                                                     "raw": "metrics unreachable"})),
             (7, "pas un code connu", ("unknown", {"error": "reponse illisible", "exit": 7,
                                                   "raw": "pas un code connu"})),
             (1, "", ("unknown", {"error": "reponse illisible", "exit": 1, "raw": ""})),
             (0, '{"verdict": "red"}', ("unknown", {"error": "reponse illisible", "exit": 0,
                                                    "raw": '{"verdict": "red"}'}))]
    for code, out, expected in cases:
        script.write_text("import sys\nsys.stdout.write(%r)\nsys.exit(%d)\n" % (out, code),
                          encoding="utf-8")
        assert camp.Gate(str(script), "http://x", 60, "", False)._probe() == expected, (code, out)
    # Une ligne de bruit avant la ligne de verdict, un exit qui la contredit : sonde aveugle.
    script.write_text("import sys\nprint('warn')\nprint('%s')\nsys.exit(0)\n"
                      % json.dumps(green), encoding="utf-8")
    assert camp.Gate(str(script), "http://x", 60, "", False)._probe() == ("green", green)


def test_gate_probe_never_raises_and_never_invents_a_verdict(tmp_path, monkeypatch):
    """Un script introuvable : python sort en 2 — le code seul dirait `red`."""
    gate = camp.Gate(str(tmp_path / "absent.py"), "http://x", 60, "", True)
    verdict, detail = gate._probe()
    assert verdict == "unknown" and detail["exit"] == 2

    def dead(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(camp, "subprocess", type("S", (), {"run": staticmethod(dead)}))
    assert gate._probe() == ("unknown", {"error": "OSError"})


def test_gate_red_holds_the_load_until_green():
    verdict, gate, stop = ["red"], camp.Gate("gate.py", "http://x", 3600, "", True), camp.Stop(None)
    gate._probe = lambda: (verdict[0], {"verdict": verdict[0]})
    gate.poll()
    assert gate.blocking() and gate.holds == 1 and gate.overlap(0.0, time.time()) < 0.05

    def release():
        time.sleep(0.2)
        verdict[0] = "green"
        gate.poll()

    threading.Thread(target=release, daemon=True).start()
    t = time.time()
    assert gate.wait(stop) is True                 # reprise au green
    held = time.time() - t
    assert held >= 0.15
    assert 0.15 <= gate.overlap(t - 1.0, time.time()) <= held + 0.05
    assert gate.overlap(0.0, t - 5.0) == 0.0        # hors fenetre de suspension
    assert not gate.blocking() and stop.stopped is None
    verdict[0] = "unknown"                         # sonde aveugle : pas un verdict, on suspend
    gate.poll()
    assert gate.blocking() and gate.holds == 2


def test_gate_that_stays_red_stops_the_campaign():
    gate, stop = camp.Gate("gate.py", "http://x", 3600, "", True), camp.Stop(None)
    gate._probe = lambda: ("red", {"verdict": "red"})
    gate.max_wait = 0.2
    gate.poll()
    t = time.time()
    assert gate.wait(stop) is False
    assert time.time() - t >= 0.2
    assert stop.stopped == "gate red depuis plus de 0.2 s"


def test_gate_without_hold_never_blocks():
    gate, stop = camp.Gate("gate.py", "http://x", 60, "", False), camp.Stop(None)
    gate._probe = lambda: ("red", {})
    gate.poll()
    assert gate.verdict == "red" and not gate.blocking()
    assert gate.wait(stop) is True and gate.holds == 0
    assert gate.summary() == {"url": "http://x", "hold": False, "polls": 1, "counts": {"red": 1},
                              "holds": 0, "paused_s": 0.0, "history": [(gate.history[0][0], "red")],
                              "last": {}}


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
        "tasklist": '"python.exe","80872","Console","1","38 640 Ko"',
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
    calls = []
    stamps = []              # instant de chaque appel (D5)

    def __init__(self, base, key, timeout):
        pass

    def get(self, path, timeout=20):
        if path == "/v1/usage":
            return {"tasks_total": 6319}
        return {"engine": True, "engine_url": "http://127.0.0.1:1"}

    def task(self, item):
        FakeClient.calls.append(item["ligne"])
        FakeClient.stamps.append(time.time())
        time.sleep(0.02)      # laisse les ouvriers entrer : le sort des appels en vol est deterministe
        if FakeClient.turn_c_after is not None and len(FakeClient.calls) > FakeClient.turn_c_after:
            FakeClient.stage = "c"
        return {"wall": 0.02, "ok": True, "stage": FakeClient.stage, "turns": 1, "detail": ""}


@pytest.fixture()
def offline(monkeypatch, tmp_path):
    FakeClient.calls = []
    FakeClient.stamps = []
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


def test_d2_a_stopped_soak_keeps_its_rows_its_total_and_its_real_span(offline):
    """06/12, D1 + D2 : le soak interrompu rendait son bucket a 300 s et perdait ses lignes."""
    tmp_path, digest = offline
    FakeClient.turn_c_after = 4
    report = run_main(tmp_path, digest, "--ns", "4", "--passes", "2", "--soak-min", "0.02",
                      "--limit-items", "4", "--stage-c-cap", "1")
    soak = report["soaks"][0]
    assert soak["complete"] is False
    assert soak["total"] == report["soak_total"]
    assert soak["buckets"] == report["soak_buckets"]
    # Soak arrete des le depassement (4 appels en vol) : le bucket dure le temps REEL du soak,
    # pas 300 s, et l'ok/s en decoule (4 appels en ~0,02 s).
    assert 0.0 < report["soak_buckets"][0]["span_s"] < 5.0
    assert report["soak_total"]["wall_s"] < 5.0
    assert report["soak_total"]["ok_per_s"] >= 4.0
    rows = [json.loads(line) for line in
            (tmp_path / "rapport.soak.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == report["soak_total"]["calls"] == report["stage_c_calls"] >= 4
    assert {row[3] for row in rows} == {"c"}      # aucune ligne `skipped` : un appel non parti n'est pas un appel
    assert rows == sorted(rows)


def test_a_calm_campaign_reports_every_wave(offline):
    tmp_path, digest = offline
    report = run_main(tmp_path, digest, "--ns", "1", "3", "--passes", "1", "--soak-min", "0",
                      "--limit-items", "4")
    assert report["aborted"] is None
    assert [(r["pass"], r["n"], r["stages"]) for r in report["pass_runs"]] == [
        (1, 1, {"a": 4}), (1, 3, {"a": 4})]
    assert len(FakeClient.calls) == 8


def test_d5_a_wave_is_stamped_before_its_first_call(offline):
    """06/12, D5 : `started_utc` etait l'heure de FIN de la vague."""
    tmp_path, digest = offline
    report = run_main(tmp_path, digest, "--ns", "1", "--passes", "1", "--soak-min", "0",
                      "--limit-items", "4")
    run = report["pass_runs"][0]
    assert run["started_ts"] <= min(FakeClient.stamps)
    assert max(FakeClient.stamps) <= run["finished_ts"]
    assert run["finished_ts"] - run["started_ts"] >= 0.08      # 4 appels de 20 ms, en sequence
    assert run["started_utc"] <= report["finished_utc"]
    assert run["gate"] is None


def test_d3_a_campaign_without_any_key_exits_before_sending_anything(offline, monkeypatch):
    tmp_path, digest = offline
    monkeypatch.delenv("CAMP_TEST_KEY", raising=False)
    built = []

    class Never:
        def __init__(self, *a, **k):
            built.append(a)

    monkeypatch.setattr(camp, "Client", Never)
    with pytest.raises(SystemExit) as excinfo:
        run_main(tmp_path, digest, "--ns", "1", "--passes", "1", "--soak-min", "0")
    message = str(excinfo.value)
    assert "cle entrante introuvable" in message and str(tmp_path / "absent.env") in message
    assert message.endswith("aucune charge envoyee")
    assert built == [] and FakeClient.calls == []
    assert not (tmp_path / "rapport.json").exists()


def test_a_plan_runs_its_soaks_between_its_passes(offline):
    tmp_path, digest = offline
    report = run_main(tmp_path, digest, "--plan", "w,s2:0.01,s3:0.01,w", "--ns", "2", "3",
                      "--ns-later", "3", "--limit-items", "4")
    assert report["aborted"] is None
    assert report["plan"] == [["w", None, None], ["s", 2, 0.01], ["s", 3, 0.01], ["w", None, None]]
    assert [(r["pass"], r["n"], r["stages"]) for r in report["pass_runs"]] == [
        (1, 2, {"a": 4}), (1, 3, {"a": 4}), (2, 3, {"a": 4})]
    assert [(s["index"], s["n"], s["complete"]) for s in report["soaks"]] == [(0, 2, True), (1, 3, True)]
    passes, soaks = report["pass_runs"], report["soaks"]
    assert passes[0]["finished_utc"] <= soaks[0]["started_utc"] <= soaks[0]["finished_utc"]
    assert soaks[0]["finished_utc"] <= soaks[1]["started_utc"] <= soaks[1]["finished_utc"]
    assert soaks[1]["finished_utc"] <= passes[2]["started_utc"] <= passes[2]["finished_utc"]
    for i, soak in enumerate(soaks, start=1):
        lines = (tmp_path / ("rapport.soak%d.jsonl" % i)).read_text(encoding="utf-8").splitlines()
        assert len(lines) == soak["total"]["calls"] > 0
        assert all(json.loads(line)[2] for line in lines)            # ok
        assert soak["total"]["wall_s"] >= 0.6                        # 0,01 min de charge, rien ne suspend
    assert not (tmp_path / "rapport.soak.jsonl").exists()           # un fichier par soak des qu'il y en a deux


def test_without_a_plan_the_structure_of_the_6th_is_kept(offline):
    tmp_path, digest = offline
    report = run_main(tmp_path, digest, "--ns", "2", "--passes", "3", "--soak-min", "0.001",
                      "--limit-items", "4", "--pass-gap-min", "0")
    assert report["plan"] == [["w", None, None], ["s", 4, 0.001], ["w", None, None], ["w", None, None]]
    assert [r["pass"] for r in report["pass_runs"]] == [1, 2, 3]
    assert len(report["soaks"]) == 1 and report["soaks"][0]["complete"] is True


def test_a_gate_that_stays_red_stops_the_campaign_before_any_call(offline, monkeypatch):
    tmp_path, digest = offline
    monkeypatch.setattr(camp.Gate, "_probe", lambda self: ("red", {"verdict": "red"}))
    report = run_main(tmp_path, digest, "--gate-script", "gate.py", "--gate-url", "http://x:2/metrics",
                      "--gate-hold", "--gate-max-wait-s", "0.2", "--gate-every-s", "3600",
                      "--ns", "1", "--passes", "1", "--soak-min", "0", "--limit-items", "4")
    assert report["aborted"] == "gate red depuis plus de 0.2 s"
    assert FakeClient.calls == [] and report["pass_runs"] == []
    assert report["gate"]["hold"] is True and report["gate"]["holds"] == 1
    assert report["gate"]["counts"] == {"red": 1}
    assert report["gate"]["paused_s"] >= 0.2


def test_a_gate_in_information_only_never_stops_the_load(offline, monkeypatch):
    tmp_path, digest = offline
    monkeypatch.setattr(camp.Gate, "_probe", lambda self: ("yellow", {"verdict": "yellow"}))
    report = run_main(tmp_path, digest, "--gate-script", "gate.py", "--gate-url", "http://x:2/metrics",
                      "--gate-every-s", "3600", "--ns", "1", "--passes", "1", "--soak-min", "0",
                      "--limit-items", "4")
    assert report["aborted"] is None and len(FakeClient.calls) == 4
    assert report["pass_runs"][0]["gate"] == "yellow"
    assert report["gate"]["hold"] is False and report["gate"]["holds"] == 0
    assert report["gate"]["url"] == "http://x:2/metrics" and report["gate"]["paused_s"] == 0.0


def _usage_reader(clock, tasks_total, monkeypatch):
    # le banc factice du fixture rend toujours [] : on branche la VRAIE fonction de l'outil
    from bench_voltron_contracts import usage_delta
    monkeypatch.setattr(FakeBench, "usage_delta", staticmethod(usage_delta))

    def get(self, path, timeout=20):
        if path == "/v1/usage":
            clock["n"] += 1
            return {"tasks_total": tasks_total(clock["n"]), "ok": 0, "by_stage": {},
                    "first": "2026-12-07T03:5%d:00+00:00" % clock["n"], "last": None, "readable": True}
        return {"engine": True, "engine_url": "http://127.0.0.1:1"}
    return get


def test_d6_a_bookkeeping_timestamp_is_not_a_counter_move(offline, monkeypatch):
    """Mesure 07/12 : la facade de campagne reecrit `first` a chaque ecriture de son fichier
    d'usage ; 432 appels de sonde y laissent `tasks_total` a 0. Le driver ne doit pas
    s'arreter sur un horodatage."""
    tmp_path, digest = offline
    monkeypatch.setattr(FakeClient, "get", _usage_reader({"n": 0}, lambda n: 0, monkeypatch))
    report = run_main(tmp_path, digest, "--ns", "1", "2", "--passes", "1", "--soak-min", "0",
                      "--limit-items", "4")
    assert report["aborted"] is None and len(FakeClient.calls) == 8
    assert report["usage_changed_keys_total"] == [] and report["usage_ignored_keys_total"] == ["first"]
    assert all(r["usage_changed_keys"] == [] and r["usage_ignored_keys"] == ["first"]
               for r in report["pass_runs"])


def test_d6_a_real_counter_move_still_stops_the_campaign(offline, monkeypatch):
    tmp_path, digest = offline
    monkeypatch.setattr(FakeClient, "get",
                        _usage_reader({"n": 0}, lambda n: 0 if n == 1 else 1, monkeypatch))
    report = run_main(tmp_path, digest, "--ns", "1", "2", "--passes", "1", "--soak-min", "0",
                      "--limit-items", "4")
    assert report["aborted"] == "compteur d'adoption bouge : ['tasks_total']"
    assert len(FakeClient.calls) == 4 and len(report["pass_runs"]) == 1
    assert report["usage_changed_keys_total"] == ["tasks_total"]


def test_a_gate_hold_inside_a_soak_is_removed_from_the_load_time(offline, monkeypatch):
    """Le soak tourne 2 s ; la gate suspend ~0,3 s au milieu : ok/s = appels / temps de charge.
    Le thread de fond de la gate (ici un thread de test) relit le verdict pendant que les
    ouvriers attendent."""
    tmp_path, digest = offline
    verdict, box = ["green"], {}
    monkeypatch.setattr(camp.Gate, "_probe", lambda self: (verdict[0], {}))
    monkeypatch.setattr(camp.Gate, "start",
                        lambda self: (box.__setitem__("g", self), self.poll())[1])

    def flip():
        time.sleep(0.5)
        verdict[0] = "red"
        box["g"].poll()
        time.sleep(0.3)
        verdict[0] = "green"
        box["g"].poll()

    threading.Thread(target=flip, daemon=True).start()
    report = run_main(tmp_path, digest, "--plan", "s2:0.033", "--limit-items", "4",
                      "--gate-script", "gate.py", "--gate-url", "http://x", "--gate-hold",
                      "--gate-max-wait-s", "30", "--gate-every-s", "3600")
    assert report["aborted"] is None
    soak = report["soaks"][0]
    assert soak["complete"] is True and report["gate"]["holds"] == 1
    assert report["gate"]["counts"] == {"green": 2, "red": 1}
    assert 0.3 <= soak["paused_s"] <= 0.6
    assert 0.3 <= soak["buckets"][0]["paused_s"] <= 0.6
    assert soak["wall_s"] - soak["paused_s"] == pytest.approx(soak["total"]["wall_s"], abs=0.11)
    # 2 s de soak, 0,3 s suspendus : les ouvriers n'ont tourne que pendant le temps de charge.
    assert 1.3 <= soak["total"]["wall_s"] <= 2.1
