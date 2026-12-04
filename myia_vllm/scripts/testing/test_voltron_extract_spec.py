#!/usr/bin/env python3
"""Tests du contrat de vérification PAR CHAMP (`extract.spec`, 04/12).

Mesure fondatrice (28/11, session duo, journal) : `extract` sans `verbatim`
ne vérifie que les CLÉS — 6 erreurs de valeur sur 12 traversaient toute la
chaîne, et un 3ᵉ modèle ne les voyait pas davantage. Ce qui les voit est un
gate plus fort, déterministe : `spec = {champ: {type|enum|pattern}}`.

SANS engine : `build_contract` est pur, le gate est une closure ; le chemin
HTTP n'atteint jamais le moteur (un contrat invalide rend `stage: reject`
AVANT `ensure_engine`).

Couvre :
  1. sans `spec`, rien ne change (le gate d'hier : clés seules) ;
  2. `type` exact : number refuse "42" (chaîne) et true ; integer refuse true
     et 42.5 ; string refuse un nombre ; boolean refuse "true" ;
  3. `enum` refuse hors liste ; `pattern` exige une correspondance TOTALE ;
  4. les spec invalides sont des contrats invalides (champ hors `fields`,
     objet vide, type inconnu, regex cassée, enum vide, clé inconnue) ;
  5. le prompt est IDENTIQUE avec et sans spec — la contrainte part au
     feedback de réparation (mesuré 04/12 : l'ajouter au prompt a basculé un
     booléen juste en faux) ;
  6. HTTP : spec invalide → 200 `stage: reject`, hors compteur en sonde ;
  7. /openapi.json publie `spec` dans le schéma de /v1/task.

Exécution : python -m pytest myia_vllm/scripts/testing/test_voltron_extract_spec.py -v
Preuve rouge : VOLTRON_SERVER_SRC=<serveur sans spec> python test_voltron_extract_spec.py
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


class DockerInterdit(BaseException):
    """Un test ne lance jamais Docker."""


def _no_docker(*args, **kwargs):
    raise DockerInterdit("un test ne lance jamais Docker : poser un faux subprocess.run")


def load_module(scratch, fake_engine=True):
    spec = importlib.util.spec_from_file_location("vhs_test_%d" % id(scratch), SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.JOBS_DIR = os.path.join(scratch, "jobs")
    mod.USAGE_PATH = os.path.join(scratch, "usage.json")
    mod.engine_healthy = lambda timeout=2: True
    mod.subprocess = types.SimpleNamespace(run=_no_docker)
    mod.HUB_KEY = None
    if fake_engine:  # un moteur joignable ne doit jamais être appelé ici
        mod.ensure_engine = lambda *a, **k: (_ for _ in ()).throw(
            DockerInterdit("le moteur ne doit pas être atteint"))
        mod.call_engine = lambda *a, **k: (_ for _ in ()).throw(
            DockerInterdit("le moteur ne doit pas être atteint"))
    return mod


def build(mod, **task):
    t = {"type": "extract", "data": "capteur A : temp 42, statut ok, id A1B2C3D4",
         "fields": ["temp", "statut", "id"], "verbatim": False}
    t.update(task)
    return mod.build_contract(t)


def gate_of(mod, **task):
    built = build(mod, **task)
    assert built[0] is not None, built
    return built[0], built[2], built[1]  # contract, gate, prompt


def test_sans_spec_rien_ne_change():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    contract, gate, _prompt = gate_of(mod)
    assert contract["spec"] == {}, contract
    ok, why = gate('{"temp": "42", "statut": "n’importe quoi", "id": 7}')
    assert ok is True, why  # clés seules : le gate d'hier, intact


def test_type_exact_par_champ():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    _c, gate, _p = gate_of(mod, spec={"temp": {"type": "number"}})
    assert gate('{"temp": 42, "statut": "ok", "id": "A1B2C3D4"}')[0] is True
    assert gate('{"temp": 42.5, "statut": "ok", "id": "A1B2C3D4"}')[0] is True
    ok, why = gate('{"temp": "42", "statut": "ok", "id": "A1B2C3D4"}')
    assert ok is False and "spec" in why, why
    # bool n'est pas un nombre ; 42.5 n'est pas un entier
    _c, g_int, _p = gate_of(mod, spec={"temp": {"type": "integer"}})
    assert g_int('{"temp": true, "statut": "ok", "id": "A1B2C3D4"}')[0] is False
    assert g_int('{"temp": 42.5, "statut": "ok", "id": "A1B2C3D4"}')[0] is False
    assert g_int('{"temp": 42, "statut": "ok", "id": "A1B2C3D4"}')[0] is True
    _c, g_str, _p = gate_of(mod, spec={"temp": {"type": "string"}})
    assert g_str('{"temp": 42, "statut": "ok", "id": "A1B2C3D4"}')[0] is False
    _c, g_bool, _p = gate_of(mod, spec={"temp": {"type": "boolean"}})
    assert g_bool('{"temp": "true", "statut": "ok", "id": "A1B2C3D4"}')[0] is False
    assert g_bool('{"temp": true, "statut": "ok", "id": "A1B2C3D4"}')[0] is True


def test_enum_et_pattern():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    _c, gate, _p = gate_of(mod, spec={"statut": {"enum": ["ok", "warn"]}})
    assert gate('{"temp": 42, "statut": "ok", "id": "A1B2C3D4"}')[0] is True
    ok, why = gate('{"temp": 42, "statut": "critique", "id": "A1B2C3D4"}')
    assert ok is False and "spec" in why, why
    _c, g_pat, _p = gate_of(mod, spec={"id": {"pattern": "^[A-F0-9]{8}$"}})
    assert g_pat('{"temp": 42, "statut": "ok", "id": "A1B2C3D4"}')[0] is True
    assert g_pat('{"temp": 42, "statut": "ok", "id": "a1b2c3d4"}')[0] is False   # casse
    assert g_pat('{"temp": 42, "statut": "ok", "id": "A1B2C3D4 "}')[0] is False  # total
    # enum en sémantique JSON : true n'est pas 1 ; 1 et 1.0 sont le même nombre
    _c, g_num, _p = gate_of(mod, spec={"statut": {"enum": [1, 2]}})
    assert g_num('{"temp": 42, "statut": true, "id": "A1B2C3D4"}')[0] is False
    assert g_num('{"temp": 42, "statut": 1.0, "id": "A1B2C3D4"}')[0] is True
    assert g_num('{"temp": 42, "statut": 1, "id": "A1B2C3D4"}')[0] is True


def test_spec_invalide_est_un_contrat_invalide():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    cas = [
        ("spec non objet", {"spec": ["temp"]}),
        ("champ hors fields", {"spec": {"absent": {"type": "string"}}}),
        ("objet vide", {"spec": {"temp": {}}}),
        ("type inconnu", {"spec": {"temp": {"type": "float"}}}),
        ("regex cassee", {"spec": {"id": {"pattern": "("}}}),
        ("enum vide", {"spec": {"statut": {"enum": []}}}),
        ("cle inconnue", {"spec": {"temp": {"min": 0}}}),
    ]
    for nom, extra in cas:
        built = build(mod, **extra)
        assert built[0] is None and built[1], (nom, built)
        assert "spec" in built[1], (nom, built)


def test_le_prompt_ne_change_pas_la_contrainte_va_au_feedback():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    _c0, _g0, prompt_sans = gate_of(mod)
    _c1, gate, prompt_avec = gate_of(mod, spec={"statut": {"enum": ["ok", "warn"]}})
    # Mesuré 04/12 : une ligne de contraintes AJOUTÉE au prompt a fait basculer
    # un booléen juste en faux (pack fail-extract, temp 0, A/A stable). Le gate
    # ne doit pas changer la question.
    assert prompt_avec == prompt_sans, "le spec ne doit pas modifier le prompt"
    ok, why = gate('{"temp": 42, "statut": "critique", "id": "A1B2C3D4"}')
    assert ok is False and "statut" in why and "warn" in why, why


def test_http_spec_invalide_reject_avant_le_moteur_et_hors_compteur():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)  # PAS de faux run_task : le chemin réel, sans moteur
    mod.Handler.log_message = lambda self, fmt, *args: None
    srv = mod.ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        payload = {"type": "extract", "data": "temp 42", "fields": ["temp"],
                   "verbatim": False, "spec": {"temp": {"type": "float"}}}
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        conn.request("POST", "/v1/task", body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json",
                              "X-Voltron-Probe": "1"})
        r = conn.getresponse()
        res = json.loads(r.read())
        conn.close()
        assert r.status == 200, res
        assert res["stage"] == "reject" and "spec" in res["detail"], res
        assert not os.path.exists(mod.USAGE_PATH) or json.load(
            open(mod.USAGE_PATH, encoding="utf-8"))["tasks_total"] == 0
    finally:
        srv.shutdown()


def test_openapi_publie_spec():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    props = mod.OPENAPI["paths"]["/v1/task"]["post"]["requestBody"]["content"][
        "application/json"]["schema"]["properties"]
    assert "spec" in props, sorted(props)
    assert "pattern" in props["spec"]["description"], props["spec"]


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
