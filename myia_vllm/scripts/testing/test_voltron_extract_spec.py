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
  2. `type` exact : number accepte "42" canonique et refuse true ; integer refuse true
     et 42.5 ; string refuse un nombre ; boolean refuse "true" ;
  3. `enum` refuse hors liste ; `pattern` exige une correspondance TOTALE ;
  4. les spec invalides sont des contrats invalides (champ hors `fields`,
     objet vide, type inconnu, regex cassée, enum vide, clé inconnue) ;
  5. le prompt est IDENTIQUE avec et sans spec — la contrainte part au
     feedback de réparation (mesuré 04/12 : l'ajouter au prompt a basculé un
     booléen juste en faux) ;
  6. HTTP : spec invalide → 200 `stage: reject`, hors compteur en sonde ;
  7. /openapi.json publie `spec` dans le schéma de /v1/task ;
  8. #694 : sous `verbatim`, un nombre absent des Données est refusé même
     s'il est dans l'enum (le verbatim ne couvrait que les chaînes) ;
     `verbatim:false` en dispense.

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
    assert ok is True, why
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


def test_normalisation_nombres_canoniques():
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    mod.ensure_engine = lambda: (True, "")
    mod.chat = lambda *a, **k: '{"nom": "Nakamura", "personnes": "4"}'
    mod.duo_ready = lambda: (_ for _ in ()).throw(AssertionError("escalade"))
    task = {"type": "extract", "data": "Réserve pour 4 personnes au nom de Nakamura",
            "fields": ["nom", "personnes"],
            "spec": {"nom": {"type": "string"}, "personnes": {"type": "integer"}}}
    result = mod.run_task(task)
    assert result["ok"] and result["stage"] == "a", result
    assert json.loads(result["answer"]) == {"nom": "Nakamura", "personnes": 4}
    assert type(json.loads(result["answer"])["personnes"]) is int

    def verdict(value, kind, data=None):
        _c, gate, _p = gate_of(mod, fields=["n"], data=data or f"valeur {value}",
                               verbatim=True, spec={"n": {"type": kind}})
        return gate(json.dumps({"n": value}))[0]

    for value in ("04", "4,5", "abc", "4.5", "+4", " 4", "4e0", "1 000", "-0"):
        assert not verdict(value, "integer"), value
    assert verdict("-3", "integer")
    assert verdict("0", "integer")
    assert verdict("4.5", "number")
    assert not verdict("999", "integer", "valeur 1250")
    assert not verdict("4", "integer", "valeur 14")
    # une chaîne numérique canonique suit la règle des NOMBRES, pas celle des
    # chaînes : la source a un séparateur de milliers ou une virgule décimale
    assert verdict("1250", "integer", "montant 1 250 euros")
    assert verdict("12.5", "number", "taux de 12,5 ici")
    # la virgule n'est pas un séparateur de milliers (décision #705)
    assert not verdict("1250", "integer", "montant 1,250 euros")
    # un champ `string` n'est pas concerné : la règle des chaînes s'applique
    _c, gate_s, _p = gate_of(mod, fields=["n"], data="valeur 14", verbatim=True,
                             spec={"n": {"type": "string"}})
    assert gate_s(json.dumps({"n": "14"}))[0] is True
    assert gate_s(json.dumps({"n": "15"}))[0] is False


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


def test_nombre_absent_de_la_source_rejete_meme_dans_enum():
    """#694 : sous `verbatim`, un nombre absent des Données est refusé, même
    s'il figure dans l'enum.

    Mesuré 04/12 18:0xZ (service :5029, `main` 6919e8ba3b) : `spec = {montant:
    {enum: [999]}}` sur une source qui dit 1250 → tour 1 le modèle extrait 1250,
    le gate le refuse (hors enum), le feedback porte l'enum, tour 2 le modèle
    écrit 999 — absent de la source — et le gate l'ACCEPTAIT : une extraction
    juste devenue fausse et valide (`ok:true`, 2 tours). Cause : `verbatim` ne
    vérifiait que les chaînes. Un nombre doit figurer dans les Données, même
    règle de bornes que le contrat `numbers`.
    """
    facture = "La facture F-22 s'eleve a 1250 euros, payee le 3 mars."
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    # 1. le reproducer : 999 dans l'enum, absent de la source ⇒ refusé.
    #    Depuis #705 point 4 ce refus tombe AVANT le moteur (contrat insatisfiable,
    #    0 tour) : le gate n'a plus à le prononcer, la conclusion est la même et
    #    plus forte. Le contrôle « nombre absent » reste couvert par le cas 2
    #    ci-dessous (spec sans enum ⇒ le moteur rend une valeur, le gate juge).
    built = build(mod, data=facture, fields=["montant"], verbatim=True,
                  spec={"montant": {"enum": [999]}})
    assert built[0] is None and "insatisfiable" in built[1], built
    # 2. sans enum non plus : un nombre inventé ne passe pas
    _c, g_int, _p = gate_of(mod, data=facture, fields=["montant"], verbatim=True,
                            spec={"montant": {"type": "integer"}})
    assert g_int('{"montant": 1250}')[0] is True, g_int('{"montant": 1250}')
    ok, why = g_int('{"montant": 999}')
    assert ok is False and "999" in why, (ok, why)
    # 3. la vraie valeur, dans l'enum ⇒ acceptée ; 1250.0 = 1250
    _c, g_ok, _p = gate_of(mod, data=facture, fields=["montant"], verbatim=True,
                           spec={"montant": {"enum": [1250]}})
    assert g_ok('{"montant": 1250}')[0] is True, g_ok('{"montant": 1250}')
    assert g_ok('{"montant": 1250.0}')[0] is True, g_ok('{"montant": 1250.0}')
    # 4. décimal : la source écrit « , », le JSON rend « . » — même nombre
    _c, g_dec, _p = gate_of(mod, data="montant 12,5 euros", fields=["montant"],
                            verbatim=True, spec={"montant": {"type": "number"}})
    assert g_dec('{"montant": 12.5}')[0] is True, g_dec('{"montant": 12.5}')
    # 5. `verbatim:false` en dispense : c'est son sens (valeurs reconstruites)
    _c, g_libre, _p = gate_of(mod, data=facture, fields=["montant"], verbatim=False,
                              spec={"montant": {"enum": [999]}})
    assert g_libre('{"montant": 999}')[0] is True, g_libre('{"montant": 999}')


def test_bornes_numeriques_et_milliers_705():
    """#705 : trois défauts mesurés du verbatim numérique, corrigés le 06/12.

    Mesuré 05/12 sur le service :5029 (`main` 33cb5abb51) :
      1. « 1 250 » (séparateur de milliers par espace) pour 1250 → REFUSÉ
         (aucune forme concaténée dans la source) : faux refus, corrigé ;
      2. « 12 » sur une source qui dit 12.5 → ACCEPTÉ : le préfixe entier
         d'un décimal passait, corrigé (refusé) ;
      3. « 5 » sur la même source → ACCEPTÉ : la partie décimale servie seule
         passait, corrigé (refusé).
    Ce qui reste volontairement hors périmètre, et pourquoi : la virgule et
    le point comme séparateurs de MILLIERS (« 1,250 » vaut 1.25 en français —
    l'accepter comme 1250 laisserait passer une valeur fausse) et les nombres
    à zéro de tête (« 03/2026 » : identifiant ou nombre ? décision de
    sémantique, consignée sur #705).
    """
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)

    def g(data):
        _c, gate, _p = gate_of(mod, data=data, fields=["valeur"], verbatim=True)
        return gate

    # 1. séparateurs de milliers par espace (y compris insécables)
    assert g("La facture s'eleve a 1 250 euros.")('{"valeur": 1250}')[0] is True
    assert g("La facture s'eleve a 1 250 euros.")('{"valeur": 1250}')[0] is True
    assert g("Total : 1 250 euros.")('{"valeur": 1250}')[0] is True
    assert g("Total : 1 234 567 euros.")('{"valeur": 1234567}')[0] is True
    assert g("Total : 1 250,5 euros.")('{"valeur": 1250.5}')[0] is True
    assert g("Total : 1 250.5 euros.")('{"valeur": 1250.5}')[0] is True
    # la concaténation ne traverse pas des nombres séparés
    assert g("Deux lignes : 1 et 250.")('{"valeur": 1250}')[0] is False
    assert g("Colonne 1 2500")('{"valeur": 1250}')[0] is False
    # la virgule de milliers reste refusée (1,250 = 1.25 en fr)
    assert g("Montant : 1,250 euros.")('{"valeur": 1250}')[0] is False

    # 2. et 3. bornes décimales : ni préfixe entier, ni partie décimale seule
    gdec = g("Temperature 12.5 degres.")
    assert gdec('{"valeur": 12}')[0] is False, gdec('{"valeur": 12}')
    assert gdec('{"valeur": 5}')[0] is False, gdec('{"valeur": 5}')
    assert gdec('{"valeur": 12.5}')[0] is True, gdec('{"valeur": 12.5}')
    # un entier légitime reste accepté, et un décimal d'une autre source aussi
    assert g("Temperature 12 degres.")('{"valeur": 12}')[0] is True
    assert g("Prix 1,500 kg")('{"valeur": 500}')[0] is False


def test_enum_insatisfiable_705():
    """#705 point 4 : un `enum` dont AUCUN membre ne figure dans les Données est
    refusé AVANT le moteur (stage `reject`, 0 tour), au lieu de payer la chaîne
    de réparation complète pour un verdict décidable sans moteur.

    Mesuré 05/12 sur `main` 33cb5abb51 : `spec {montant: {enum: [999]}}` sur une
    source qui dit 1250 → valeur vraie rendue puis refusée, `ok=false` APRÈS
    5 tours et ~28 s de mur (17:52:14→17:52:42Z), dont un appel d'étage `c`.

    Le pré-refus est un SOUS-ENSEMBLE STRICT des refus que le gate produirait :
    sous `verbatim`, une valeur doit figurer dans les Données (chaîne) ou y être
    trouvée comme nombre, ET appartenir à l'`enum`. Aucun membre atteignable ⇒
    aucune valeur ne peut passer. Il ne peut donc pas transformer un `ok=true`
    en refus. Les interactions `type`/`pattern` ne sont pas pré-jugées.
    """
    scratch = tempfile.mkdtemp(prefix="vhs_")
    mod = load_module(scratch)
    facture = "La facture F-22 s'eleve a 1 250 euros, payee le 3 mars."

    # 1. le cas mesuré : 999 absent de la source ⇒ contrat refusé, sans moteur
    built = build(mod, data=facture, fields=["montant"], verbatim=True,
                  spec={"montant": {"enum": [999]}})
    assert built[0] is None, built
    assert "insatisfiable" in built[1] and "999" in built[1], built

    # 2. la vraie valeur, écrite « 1 250 », reste atteignable (#709) ⇒ servie
    _c, gate, _p = gate_of(mod, data=facture, fields=["montant"], verbatim=True,
                           spec={"montant": {"enum": [1250]}})
    assert gate('{"montant": 1250}')[0] is True, gate('{"montant": 1250}')

    # 3. enum de chaînes : atteignable si un membre est sous-chaîne des Données
    _c, g_str, _p = gate_of(mod, data="priorite P1, service facturation",
                            fields=["priorite"], verbatim=True,
                            spec={"priorite": {"enum": ["P1", "P2"]}})
    assert g_str('{"priorite": "P1"}')[0] is True, g_str('{"priorite": "P1"}')
    built = build(mod, data="priorite absolue, service facturation",
                  fields=["priorite"], verbatim=True,
                  spec={"priorite": {"enum": ["P1", "P2"]}})
    assert built[0] is None and "insatisfiable" in built[1], built

    # 4. un seul membre atteignable suffit
    _c, g_mix, _p = gate_of(mod, data="statut ko, montant 1250",
                            fields=["statut", "montant"], verbatim=True,
                            spec={"statut": {"enum": [999, "ko"]},
                                  "montant": {"enum": [1250]}})
    assert g_mix('{"statut": "ko", "montant": 1250}')[0] is True
    built = build(mod, data="statut ok, montant 1250",
                  fields=["statut", "montant"], verbatim=True,
                  spec={"statut": {"enum": [999, "ko"]},
                        "montant": {"enum": [1250]}})
    # "ok" figure dans les Données mais n'est PAS dans l'enum : le champ reste
    # insatisfiable (999 et "ko" sont absents), et le détecteur le nomme.
    assert built[0] is None and "statut" in built[1], built

    # 5. `verbatim: false` : valeurs reconstruites ⇒ aucun pré-refus, et le gate
    #    accepte 999 comme avant (sémantique inchangée, test #694 le prouve).
    _c, g_libre, _p = gate_of(mod, data=facture, fields=["montant"], verbatim=False,
                              spec={"montant": {"enum": [999]}})
    assert g_libre('{"montant": 999}')[0] is True, g_libre('{"montant": 999}')

    # 6. membres non contrôlés par le verbatim : booléens et null restent
    #    atteignables — jamais un pré-refus sur eux.
    _c, g_bool, _p = gate_of(mod, data="capteur A : temp 42", fields=["actif"],
                             verbatim=True, spec={"actif": {"enum": [True]}})
    assert g_bool('{"actif": true}')[0] is True
    _c, g_null, _p = gate_of(mod, data="capteur A : temp 42", fields=["actif"],
                             verbatim=True, spec={"actif": {"enum": [None]}})
    assert g_null('{"actif": null}')[0] is True, g_null('{"actif": null}')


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
