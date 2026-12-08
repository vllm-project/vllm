"""Tests de la sonde par chemin (jsboige/vllm#681) : sans réseau, urlopen est remplacé.

Exécution : python -m pytest myia_vllm/scripts/testing/test_embedding_path_reset_probe.py
"""
import argparse
import importlib.util
import io
import os
import urllib.error

import pytest

SRC = os.environ.get("PROBE_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "embedding_path_reset_probe.py"))
spec = importlib.util.spec_from_file_location("embedding_path_reset_probe", SRC)
probe_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe_module)

SERVED, WALLED = (401, 0.4), (502, 30.0)


def serve(monkeypatch, answers):
    """answers: one outcome per call, (status, seconds) or an exception; the last one repeats."""
    calls, now = [], [0.0]

    def peer(request, timeout):
        calls.append(request)
        answer = answers[min(len(calls) - 1, len(answers) - 1)]
        if isinstance(answer, Exception):
            raise answer
        now[0] += answer[1]
        if answer[0] >= 400:
            raise urllib.error.HTTPError(request.full_url, answer[0], "walled", {}, io.BytesIO(b""))
        served = io.BytesIO(b"{}")
        served.status = answer[0]          # a context manager that carries its status
        return served

    monkeypatch.setattr(probe_module.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(probe_module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(probe_module.OPENER, "open", peer)
    return calls


@pytest.mark.parametrize("answer, status, outcome, error", [
    (SERVED, 401, "served", ""), (WALLED, 502, "walled", ""),
    (ConnectionResetError("reset by the peer"), 0, "failed", "ConnectionResetError"),
    (TimeoutError("timed out"), 0, "failed", "TimeoutError"),
])
def test_one_request_is_served_walled_or_failed(monkeypatch, answer, status, outcome, error):
    serve(monkeypatch, [answer])
    row = probe_module.probe("http://h", "/v1/models", "GET", 401, {})
    assert (row["status"], row["outcome"], row["error"]) == (status, outcome, error)


def test_two_keyless_paths_one_fresh_connection_each(monkeypatch, capsys, tmp_path):
    calls = serve(monkeypatch, [SERVED])
    out = str(tmp_path / "p.jsonl")
    assert probe_module.run(args(3, out)) == 0
    assert [c.full_url for c in calls] == [probe_module.LAN + "/v1/models", probe_module.PUBLIC + "/v1/models"] * 3
    assert calls[0].get_header("Authorization") is None and calls[0].get_method() == "GET"
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["lan-get n=3 served=3 walled=0 failed=0 p50=0.400s max=0.40s",
                     "public-get n=3 served=3 walled=0 failed=0 p50=0.400s max=0.40s"]
    assert os.path.getsize(out) > 0


def test_a_walled_request_is_counted_and_named(monkeypatch, capsys, tmp_path):
    serve(monkeypatch, [SERVED, WALLED])
    assert probe_module.run(args(2, str(tmp_path / "p.jsonl"))) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["lan-get n=2 served=1 walled=1 failed=0 p50=15.200s max=30.00s",
                         "public-get n=2 served=0 walled=2 failed=0 p50=30.000s max=30.00s"]
    assert [line.split()[1:] for line in lines[2:]] == [["public-get", "status=502", "30.00s"],
                                                        ["lan-get", "status=502", "30.00s"],
                                                        ["public-get", "status=502", "30.00s"]]


def test_the_post_paths_carry_the_key_in_a_header_only(monkeypatch, capsys, tmp_path):
    env = tmp_path / "emb.env"
    env.write_text("QDRANT_API_KEY=not-the-one\nVLLM_API_KEY=" + "k" * 12 + "\n", encoding="utf-8")
    calls = serve(monkeypatch, [(401, 0.4), (401, 0.4), (200, 0.4), (200, 0.4)])
    out = str(tmp_path / "o.jsonl")
    assert probe_module.run(args(1, out, post_env=str(env))) == 0
    assert [(c.get_method(), c.get_header("Authorization")) for c in calls] == [
        ("GET", None), ("GET", None), ("POST", "Bearer " + "k" * 12), ("POST", "Bearer " + "k" * 12)]
    assert calls[2].data.startswith(b'{"model": "qwen3-4b-awq-embedding"') and os.path.getsize(out) > 0
    assert "kkk" not in capsys.readouterr().out + open(out, encoding="utf-8").read()
    env.write_text("QDRANT_API_KEY=only-this-one\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        probe_module.service_key(str(env))


def args(pairs, out, post_env=False):
    return argparse.Namespace(pairs=pairs, gap=0.0, post_env=post_env, out=out)
