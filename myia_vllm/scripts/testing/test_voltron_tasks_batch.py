#!/usr/bin/env python3
"""Tests du lot synchrone /v1/tasks (03/12).

Né d'un aléa MESURÉ le 03/12 06:01Z (jsboige/vllm#624) : un `data` portant
plusieurs éléments passé à /v1/task rend UN objet avec `ok=true` — `ok` valide
la présence des clés, pas la couverture des éléments. Le lot rend un résultat
PAR élément, dans l'ordre, avec `failed` explicite.

SANS engine : module chargé hors main(), `run_task` factice, serveur éphémère
sur un port libre (jamais :5029). Aucun test ne lance Docker.

Couvre :
  1. un résultat PAR élément, dans l'ordre (`len(results) == n`), réponses
     distinctes, compteur d'adoption +1 par élément ;
  2. un échec d'élément est EXPLICITE : `ok=false`, `failed` porte son indice,
     les autres éléments restent livrés ;
  3. les 400 : `items` absent / vide / non-chaîne / > 32 / élément trop long /
     contrat partagé invalide / `diff` (qui ne lit pas `data`) / `items` posté
     sur /v1/task — rien n'est exécuté, le compteur ne bouge pas ;
  4. `X-Voltron-Probe: 1` : lot exécuté, hors compteur ;
  5. 32 éléments (le plafond) : 32 résultats, aucun perdu ;
  6. /openapi.json publie /v1/tasks (et laisse /v1/task inchangé).

Exécution : python -m pytest myia_vllm/scripts/testing/test_voltron_tasks_batch.py -v
Preuve rouge : VOLTRON_SERVER_SRC=<serveur d'avant cette route> \\
               python test_voltron_tasks_batch.py   (404 / route inconnue)
"""
import http.client
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("VOLTRON_SERVER_SRC") or os.path.join(HERE, "voltron_harness_server.py")

TASK = {"type": "extract", "fields": ["temp", "score"], "verbatim": False}


class DockerInterdit(BaseException):
    """Un test ne lance jamais Docker."""


def _no_docker(*args, **kwargs):
    raise DockerInterdit("un test ne lance jamais Docker : poser un faux subprocess.run")


def fake_run_task(t):
    """Le contrat est déjà validé par build_contract ; ici on rend l'élément,
    sauf s'il contient ECHEC (échec explicite d'un seul élément)."""
    data = t.get("data") or ""
    if "ECHEC" in data:
        return {"ok": False, "stage": "reject", "answer": "", "turns": 1,
                "detail": "élément refusé par le contrat", "dt_s": 0.01}
    return {"ok": True, "stage": "a", "answer": data, "detail": "",
            "turns": 1, "dt_s": 0.01}


def load_module(scratch):
    spec = importlib.util.spec_from_file_location("vht_test_%d" % id(scratch), SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # __name__ != __main__ -> pas de serveur
    mod.JOBS_DIR = os.path.join(scratch, "jobs")
    mod.USAGE_PATH = os.path.join(scratch, "usage.json")
    mod.engine_healthy = lambda timeout=2: True
    mod.subprocess = types.SimpleNamespace(run=_no_docker)
    mod.HUB_KEY = None
    mod.run_task = fake_run_task
    return mod


def serve(mod):
    mod.Handler.log_message = lambda self, fmt, *args: None
    srv = mod.ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def call(port, method, path, payload=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        body = None if payload is None else json.dumps(payload).encode()
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        return r.status, dict(r.getheaders()), r.read()
    finally:
        conn.close()


def post(port, path, payload, headers=None):
    status, _hdrs, raw = call(port, "POST", path, payload, headers)
    return status, json.loads(raw)


def read_usage(mod):
    if not os.path.exists(mod.USAGE_PATH):
        return {"tasks_total": 0}
    with open(mod.USAGE_PATH, encoding="utf-8") as f:
        return json.load(f)


def batch(items, **extra):
    return {**TASK, "items": items, **extra}


def test_un_resultat_par_element_dans_l_ordre_et_un_compteur_par_element():
    scratch = tempfile.mkdtemp(prefix="vht_tasks_")
    mod = load_module(scratch)
    srv, port = serve(mod)
    try:
        items = ["Rapport A : temp 42, score 97",
                 "Rapport B : temp 11, score 55",
                 "Rapport C : temp 3, score 12"]
        status, res = post(port, "/v1/tasks", batch(items))
        assert status == 200, res
        assert res["ok"] is True and res["stage"] == "batch", res
        assert res["n"] == 3 and len(res["results"]) == 3, res
        assert res["failed"] == [], res
        assert [r["item"] for r in res["results"]] == [0, 1, 2], res
        # réponses DISTINCTES et rattachées au bon élément (pas trois fois la même)
        assert [r["answer"] for r in res["results"]] == items, res
        u = read_usage(mod)
        assert u["tasks_total"] == 3, u
        assert u["ok"] == 3, u
        assert u["by_type"]["extract"] == {"n": 3, "ok": 3}, u
    finally:
        srv.shutdown()


def test_echec_d_un_element_explicite_les_autres_livres():
    scratch = tempfile.mkdtemp(prefix="vht_tasks_")
    mod = load_module(scratch)
    srv, port = serve(mod)
    try:
        items = ["Rapport ok", "ECHEC celui-ci", "Rapport ok aussi"]
        status, res = post(port, "/v1/tasks", batch(items))
        assert status == 200, res
        assert res["ok"] is False, res
        assert res["failed"] == [1], res
        assert [r["ok"] for r in res["results"]] == [True, False, True], res
        assert res["results"][1]["detail"], res
        assert res["n"] == 3 and len(res["results"]) == 3, res
        u = read_usage(mod)
        assert u["tasks_total"] == 3 and u["ok"] == 2, u
    finally:
        srv.shutdown()


def test_400_avant_toute_execution_et_compteur_intact():
    scratch = tempfile.mkdtemp(prefix="vht_tasks_")
    mod = load_module(scratch)
    srv, port = serve(mod)
    try:
        cas = [
            ("items absent", {"type": "extract", "fields": ["a"]}),
            ("items vide", batch([])),
            ("items non-liste", {**TASK, "items": "un texte"}),
            ("element non-chaine", batch(["ok", 42])),
            ("element vide", batch(["ok", ""])),
            ("trop d'elements", batch([f"t{i}" for i in range(mod.MAX_BATCH_ITEMS + 1)])),
            ("element trop long",
             batch(["x" * (mod.MAX_DATA_CHARS + 1)])),
            ("contrat partage invalide", {"type": "extract", "items": ["a", "b"]}),
            ("diff sans objet", {"type": "diff", "a": '{"x":1}', "b": '{"x":2}',
                                 "items": ["a"]}),
        ]
        for nom, payload in cas:
            status, res = post(port, "/v1/tasks", payload)
            assert status == 400, (nom, status, res)
            assert res.get("error"), (nom, res)
        # un lot sur la route UNITAIRE : refus explicite, pas une tâche vide
        status, res = post(port, "/v1/task", batch(["a", "b"]))
        assert status == 400 and "/v1/tasks" in res["error"], (status, res)
        assert read_usage(mod)["tasks_total"] == 0, read_usage(mod)
    finally:
        srv.shutdown()


def test_sonde_hors_compteur():
    scratch = tempfile.mkdtemp(prefix="vht_tasks_")
    mod = load_module(scratch)
    srv, port = serve(mod)
    try:
        status, res = post(port, "/v1/tasks", batch(["a", "b"]),
                           headers={"X-Voltron-Probe": "1"})
        assert status == 200 and res["ok"] is True, res
        assert res["n"] == 2, res
        assert read_usage(mod)["tasks_total"] == 0, read_usage(mod)
    finally:
        srv.shutdown()


def test_plafond_32_elements_aucun_perdu():
    scratch = tempfile.mkdtemp(prefix="vht_tasks_")
    mod = load_module(scratch)
    srv, port = serve(mod)
    try:
        items = [f"Rapport {i} : temp {i}, score {i * 2}" for i in range(mod.MAX_BATCH_ITEMS)]
        status, res = post(port, "/v1/tasks", batch(items))
        assert status == 200, res
        assert res["n"] == len(items) and len(res["results"]) == len(items), res
        assert [r["item"] for r in res["results"]] == list(range(len(items))), res
        assert res["failed"] == [], res
        assert read_usage(mod)["tasks_total"] == len(items), read_usage(mod)
    finally:
        srv.shutdown()


def test_openapi_publie_la_route_sans_toucher_v1_task():
    scratch = tempfile.mkdtemp(prefix="vht_tasks_")
    mod = load_module(scratch)
    srv, port = serve(mod)
    try:
        status, _hdrs, raw = call(port, "GET", "/openapi.json")
        assert status == 200
        doc = json.loads(raw)
        paths = doc["paths"]
        assert "/v1/tasks" in paths, sorted(paths)
        body = paths["/v1/tasks"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        assert body["properties"]["items"]["maxItems"] == mod.MAX_BATCH_ITEMS, body
        assert "data" not in body["properties"], body  # data EST l'élément
        # /v1/task garde exactement son schéma (les parseurs existants ne bougent pas)
        single = paths["/v1/task"]["post"]["responses"]["200"]["content"][
            "application/json"]["schema"]
        assert single["properties"]["stage"]["enum"] == [
            "a", "b", "c", "reject", "error", "engine-down", "engine-error"], single
    finally:
        srv.shutdown()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                fails += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if fails else 0)
