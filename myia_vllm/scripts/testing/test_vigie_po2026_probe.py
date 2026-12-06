#!/usr/bin/env python3
"""vigie_po2026_probe.py — the vector search sends one request and retries it once.

No network: `req` and `time` are replaced and the keys come from a temporary env
file. Run from the repository root:

  python -I -m pytest myia_vllm/scripts/testing/test_vigie_po2026_probe.py \
      -q -p no:cacheprovider --rootdir myia_vllm/scripts/testing
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROBE = Path(__file__).with_name('vigie_po2026_probe.py')
EMBEDDINGS = '/v1/embeddings'
PUBLIC_EMB = 'https://embeddings.myia.io' + EMBEDDINGS
LAN_EMB = 'http://192.168.0.46:8004' + EMBEDDINGS
COLLECTION = ('http://192.168.0.47:6333'
              '/collections/roo_tasks_semantic_index')
QUERY = COLLECTION + '/points/query'
EMBEDDING = json.dumps({'data': [{'embedding': [0.1, 0.2, 0.3]}]}).encode()
OK = (200, EMBEDDING, 0.04)
POINTS = json.dumps({'result': {'points': [{'id': 1}, {'id': 2}, {'id': 3}]}}).encode()
METADATA = json.dumps({'result': {
    'status': 'green', 'points_count': 10, 'indexed_vectors_count': 10,
    'config': {'params': {'vectors': {'size': 3}}}}}).encode()
FAILED = (500, b'{"status":{"error":"Service internal error"}}', 60.35)
HEALTH = {'/healthz': [(200, b'healthz check passed', 0.01)],
          '/readyz': [(200, b'', 0.01)]}
SEARCH = 'qdrant vector-search roo_tasks'
JAUNE = 'VERDICT=JAUNE exit=1 reasons='


def scripted(*query_answers, search_embedding=OK):
    """One scripted answer per URL or URL suffix; the last answer of a list repeats."""
    return {PUBLIC_EMB: [OK], LAN_EMB: [OK] * 5 + [search_embedding],
            COLLECTION: [(200, METADATA, 0.05)], QUERY: list(query_answers), **HEALTH}


def run_probe(tmp_path, monkeypatch, capsys, answers, *extra_args):
    spec = importlib.util.spec_from_file_location('vigie_po2026_probe', PROBE)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    calls, sleeps = [], []

    def req(method, url, headers=None, data=None, timeout=90, direct=True):
        if url.endswith(EMBEDDINGS) and 'Authorization' not in (headers or {}):
            return 401, b'', 0.01
        key = url if url in answers else next(s for s in answers if url.endswith(s))
        calls.append(key)
        queue = answers[key]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(probe, 'req', req)
    monkeypatch.setattr(probe, 'time', SimpleNamespace(sleep=sleeps.append))
    env = tmp_path / 'emb.env'
    env.write_text('VLLM_API_KEY=k\nQDRANT_API_KEY=q\n', encoding='utf-8')
    argv = [str(PROBE), '--env-emb', str(env), '--skip-mellum', '--skip-ws',
            '--state', str(tmp_path / 'state.json'), *extra_args]
    monkeypatch.setattr(sys, 'argv', argv)
    return probe.main(), calls, sleeps, capsys.readouterr().out.splitlines()


def test_one_fast_answer_needs_no_retry(tmp_path, monkeypatch, capsys):
    code, calls, sleeps, out = run_probe(tmp_path, monkeypatch, capsys,
                                         scripted((200, POINTS, 0.12)))
    assert code == 0 and sleeps == []
    assert calls.count(QUERY) == 1
    assert f'{SEARCH}: HTTP 200 0.12 s hits=3' in out


def test_a_slow_answer_is_reported_and_not_retried(tmp_path, monkeypatch, capsys):
    code, calls, sleeps, out = run_probe(tmp_path, monkeypatch, capsys,
                                         scripted((200, POINTS, 58.68)))
    assert code == 1 and sleeps == []
    assert calls.count(QUERY) == 1
    assert JAUNE + "['vector-search-slow-58.7s']" in out


@pytest.mark.parametrize('flag, wait',
                         [([], 600.0), (['--search-retry-wait', '5'], 5.0)])
def test_a_failed_answer_is_retried_once_after_the_wait(
        tmp_path, monkeypatch, capsys, flag, wait):
    code, calls, sleeps, out = run_probe(tmp_path, monkeypatch, capsys,
                                         scripted(FAILED, (200, POINTS, 0.6)), *flag)
    assert code == 1 and sleeps == [wait]
    assert calls.count(QUERY) == 2
    assert f'{SEARCH} retry: HTTP 200 0.60 s hits=3' in out
    assert JAUNE + "['vector-search-first-500']" in out


def test_two_failed_answers_stay_a_search_failure(tmp_path, monkeypatch, capsys):
    code, calls, sleeps, out = run_probe(tmp_path, monkeypatch, capsys,
                                         scripted(FAILED, FAILED))
    assert code == 1 and sleeps == [600.0]
    assert calls.count(QUERY) == 2
    assert JAUNE + "['vector-search-first-500', 'vector-search-500']" in out


def test_an_embedding_failure_never_reaches_qdrant(tmp_path, monkeypatch, capsys):
    code, calls, sleeps, out = run_probe(tmp_path, monkeypatch, capsys,
                                         scripted(search_embedding=FAILED))
    assert code == 1 and sleeps == [] and calls.count(QUERY) == 0
    assert JAUNE + "['vector-search-embedding-failed']" in out
