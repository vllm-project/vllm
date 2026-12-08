# -*- coding: utf-8 -*-
"""Tests du service de veille amont (`voltron_upstream_watch.py`).

Aucun réseau, aucun moteur, aucun `gh` : on teste les fonctions pures et, pour
le CLI, en substituant `gh_items` / `http_json`. Un test qui lancerait un vrai
appel serait un test d'intégration — il vit dans le cycle, pas ici.
"""
import importlib.util
import io
import json
import os
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("VOLTRON_WATCH_SRC") or os.path.join(HERE, "voltron_upstream_watch.py")


def load():
    spec = importlib.util.spec_from_file_location("vuw_test", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # __name__ != "__main__" -> aucun main()
    return mod


M = load()

# Plusieurs tests substituent `gh_items`/`http_json`/`subprocess` : sans remise en
# état, le premier qui patche gagne pour tous les suivants (constaté : les tests de
# `gh_items` ne voyaient plus la vraie fonction et passaient dans le vide).
_ORIG = {n: getattr(M, n) for n in ("gh_items", "http_json", "subprocess")}


@pytest.fixture(autouse=True)
def _restore_module_state():
    for name, value in _ORIG.items():
        setattr(M, name, value)
    yield


def item(number, title="t", body="", is_pr=False):
    return {"number": number, "title": title, "body": body,
            "is_pr": is_pr, "html_url": "https://x/%d" % number,
            "created_at": "2026-12-04T00:00:00Z"}


# --- sélection du curseur -------------------------------------------------

def test_select_new_keeps_only_above_cursor_oldest_first():
    items = [item(9), item(12), item(10), item(11)]
    selected, dropped = M.select_new(items, 10, 50)
    assert [it["number"] for it in selected] == [11, 12]
    assert dropped == 0


def test_select_new_caps_and_reports_the_remainder():
    items = [item(n) for n in range(20, 30)]
    selected, dropped = M.select_new(items, 19, 4)
    assert [it["number"] for it in selected] == [20, 21, 22, 23]
    assert dropped == 6          # le reste n'est pas perdu : il sera repris


def test_select_new_empty_when_cursor_is_ahead():
    assert M.select_new([item(3)], 9, 10)[0] == []


# --- mise en forme du travail --------------------------------------------

def test_task_data_puts_title_first_and_bounds_body():
    d = M.task_data(item(7, title="Crash on AWQ load", body="x" * 5000, is_pr=True))
    assert d.startswith("PR #7 : Crash on AWQ load")
    assert len(d) < M.BODY_CHARS + 80
    assert M.task_data(item(8, is_pr=False)).startswith("issue #8 :")


def test_payload_uses_the_closed_taxonomy_and_its_definitions():
    p = M.payload_for(item(1))
    assert p["type"] == "classify"
    assert p["classes"] == M.CLASSES
    assert set(p["class_definitions"]) == set(M.CLASSES)
    assert "unrelated" in p["classes"]     # la classe de repli existe


# --- lecture de la réponse moteur ----------------------------------------

def test_parse_result_reads_a_clean_answer():
    resp = {"ok": True, "stage": "a",
            "answer": '{"classe": "wsl2", "ligne_cle": "WSL2 pinned memory"}'}
    assert M.parse_result(resp) == ("wsl2", "WSL2 pinned memory", "a", "")


def test_parse_result_survives_prose_around_the_json():
    resp = {"ok": True, "answer": 'voici\n{"classe":"qwen","ligne_cle":"Qwen3 GDN"}\nfin'}
    classe, ligne, stage, _ = M.parse_result(resp)
    assert (classe, ligne, stage) == ("qwen", "Qwen3 GDN", "a")


def test_parse_result_garbage_answer_is_an_empty_class_not_a_crash():
    classe, ligne, stage, _ = M.parse_result({"ok": True, "answer": "aucune idée"})
    assert (classe, ligne, stage) == ("", "", "a")


def test_parse_result_keeps_the_stage_of_a_refusal():
    classe, _, stage, detail = M.parse_result(
        {"ok": False, "stage": "engine-down", "detail": "503"})
    assert (classe, stage, detail) == ("", "engine-down", "503")


def test_parse_result_reads_detail_from_an_error_body():
    """Le service rend `{"error": …}` sur un refus HTTP, jamais `detail`.

    Relevé par la revue du 04/12 : sans ce repli, `detail` restait vide et le
    journal ne disait pas pourquoi le lot avait été brûlé.
    """
    _, _, stage, detail = M.parse_result({"error": {"message": "invalid api key"}})
    assert stage == "failed"
    assert "invalid api key" in detail


def test_is_transport_failure_covers_http_and_engine_and_nothing_else():
    assert M.is_transport_failure("http-401")
    assert M.is_transport_failure("engine-down")
    assert M.is_transport_failure("engine-error")
    assert M.is_transport_failure("failed")
    assert not M.is_transport_failure("a")
    assert not M.is_transport_failure("")


# --- rendu ----------------------------------------------------------------

def _rec(number, classe, ligne="preuve"):
    return {"number": number, "title": "t%d" % number, "is_pr": False,
            "classe": classe, "ligne": ligne, "stage": "a"}


def test_render_groups_relevant_classes_and_counts_the_noise():
    md = M.render_markdown([_rec(1, "wsl2"), _rec(2, "unrelated"),
                            _rec(3, "kv-cache"), _rec(4, "")], {"run_at": "X"})
    assert "4 ticket(s) classé(s), 2 retenu(s)" in md
    assert "**wsl2** (1)" in md and "**kv-cache** (1)" in md
    assert "Écartés : 1 `unrelated`, 1 non classés" in md
    assert "justesse non mesurée" in md       # la réserve honnête est publiée
    assert "non classé : issue#4" in md


def test_render_with_nothing_relevant_still_says_so():
    md = M.render_markdown([_rec(1, "unrelated")], {"run_at": "X"})
    assert "0 retenu(s)" in md


# --- qualité de la preuve (défaut mesuré au 1er passage réel) --------------

def test_proof_quality_flags_a_title_echo():
    it = item(71826, title="Implement async repair execution behind the startup guard",
              body="The repair worker runs behind a startup guard so no request observes a "
                   "half-initialised engine.", is_pr=True)
    assert M.proof_quality("PR #71826 : Implement async repair execution behind the "
                           "startup guard", it) == "titre"


def test_proof_quality_flags_a_bare_title_echo_too():
    it = item(71827, title="Support disjoint regions in selective KV repair",
              body="Two disjoint regions can be repaired in one pass without invalidating "
                   "the other.")
    assert M.proof_quality("[Scheduler] Support disjoint regions in selective KV repair",
                           it) == "titre"


def test_proof_quality_says_vide_when_the_body_is_empty():
    # rien d'autre à recopier que le titre : ce n'est pas une faiblesse du modèle
    it = item(71833, title="Withdrawn", body="", is_pr=True)
    assert M.proof_quality("PR #71833 : Withdrawn", it) == "vide"
    assert M.proof_quality("PR #71834 : [ROCm] Decide split-KV",
                           item(71834, title="[ROCm] Decide split-KV", is_pr=True)) == "vide"


def test_proof_quality_accepts_a_body_quote():
    it = item(71822, title="[Recipe] Add HY4 MXFP4 deployment recipe")
    assert M.proof_quality("The runtime uses the compressed-tensors MXFP4 W4A16 MoE support",
                           it) == "corps"


def test_proof_quality_marks_an_empty_line():
    assert M.proof_quality("", item(1)) == "absente"


def test_render_counts_weak_proofs_instead_of_hiding_them():
    weak = _rec(5, "kv-cache", ligne="")
    weak["title"] = "Implement async repair"
    weak["preuve"] = "titre"
    md = M.render_markdown([weak], {"run_at": "X"})
    assert "⟨preuve = titre, à confirmer⟩" in md
    assert "**1 sur 1** ne recopient que la ligne de titre" in md


def test_render_marks_empty_body_proofs_separately_from_weak_ones():
    empty = _rec(6, "kv-cache", ligne="")
    empty["preuve"] = "vide"
    md = M.render_markdown([empty], {"run_at": "X"})
    assert "⟨corps vide : le titre est la seule preuve possible⟩" in md
    assert "Corps vide : **1 sur 1**" in md
    assert "Preuves faibles" not in md          # pas accusé à tort


def test_render_announces_reprises_and_the_class_they_may_change():
    r = _rec(7, "kv-cache", ligne="the scheduler now pins chunks during the step")
    r["preuve"] = "corps"
    r["reprise"] = True
    r["classe_avant_reprise"] = "unrelated"
    md = M.render_markdown([r], {"run_at": "X"})
    assert "Reprises (consigne en tête, sur preuve faible uniquement) : **1**" in md
    assert "la classe peut avoir changé à la reprise" in md


# --- reprise ciblée sur preuve faible (A/B mesuré 04/12 : +6/7) -----------

def test_task_data_strict_puts_the_instruction_first():
    it = item(11, title="Crash on AWQ load", body="y" * 120, is_pr=True)
    assert M.task_data(it, strict=True).startswith(M.STRICT_INSTR)
    assert M.task_data(it, strict=False) == M.task_data(it)
    assert M.STRICT_INSTR not in M.task_data(it)


def test_strict_retry_is_kept_when_the_proof_moves_to_the_body():
    calls = []
    BODY = "the runtime compresses activations before the KV write each step"

    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 1}), 0.0
        calls.append(body["data"])
        echo = "issue #11 : Crash on AWQ load" if len(calls) == 1 else BODY
        return 200, json.dumps({"ok": True, "stage": "a",
                                "answer": json.dumps({"classe": "wsl2",
                                                      "ligne_cle": echo})}), 0.1

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11, title="Crash on AWQ load", body=BODY)]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 0
        assert len(calls) == 2                       # première + reprise
        assert calls[1].startswith(M.STRICT_INSTR)   # la reprise porte la consigne
        assert not calls[0].startswith(M.STRICT_INSTR)
        rec = json.loads(io.open(os.path.join(d, "digest.jsonl"), encoding="utf-8")
                         .read().strip().split("\n")[0])
        assert rec["preuve"] == "corps" and rec["reprise"] is True
        assert rec["classe_avant_reprise"] == "wsl2"
        assert rec["ligne"] == BODY


def test_strict_retry_is_dropped_when_it_still_echoes_the_title():
    calls = []
    BODY = "the runtime compresses activations before the KV write each step"

    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 1}), 0.0
        calls.append(1)
        return 200, json.dumps({"ok": True, "stage": "a",
                                "answer": json.dumps(
                                    {"classe": "wsl2",
                                     "ligne_cle": "issue #11 : Crash on AWQ load"})}), 0.1

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11, title="Crash on AWQ load", body=BODY)]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 0
        assert len(calls) == 2                       # la reprise a bien été tentée
        rec = json.loads(io.open(os.path.join(d, "digest.jsonl"), encoding="utf-8")
                         .read().strip().split("\n")[0])
        assert rec["preuve"] == "titre" and "reprise" not in rec


def test_no_retry_when_the_body_is_empty():
    calls = []

    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 1}), 0.0
        calls.append(1)
        return 200, json.dumps({"ok": True, "stage": "a",
                                "answer": json.dumps(
                                    {"classe": "wsl2",
                                     "ligne_cle": "issue #11 : Crash"})}), 0.1

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11, title="Crash on AWQ load", body="")]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 0
        assert len(calls) == 1                       # rien à recopier : pas de reprise


# --- disque ---------------------------------------------------------------

def test_read_key_returns_fingerprint_and_never_the_value():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "v.env")
        io.open(p, "w", encoding="utf-8").write('OTHER=1\nVOLTRON_INBOUND_KEY="sekret"\n')
        key, fp = M.read_key(p)
        assert key == "sekret"
        assert fp and fp != "sekret" and fp == M.hashlib.sha256(b"sekret").hexdigest()[:12]


def test_read_key_missing_file_is_silent():
    assert M.read_key(os.path.join(tempfile.gettempdir(), "nope-xyz.env")) == ("", "")


def test_write_atomic_leaves_no_tmp_behind():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "out.md")
        M.write_atomic(p, "bonjour")
        assert io.open(p, encoding="utf-8").read() == "bonjour"
        assert not os.path.exists(p + ".tmp")


# --- CLI (réseau substitué) ----------------------------------------------

def test_bootstrap_returns_2_and_does_not_classify():
    with tempfile.TemporaryDirectory() as d:
        M.gh_items = lambda *a, **k: [item(40), item(41)]
        M.http_json = lambda *a, **k: (_ for _ in ()).throw(AssertionError("appel moteur !"))
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 2
        state = json.load(io.open(os.path.join(d, "state.json"), encoding="utf-8"))
        assert state["last_number"] == 41


def test_bootstrap_window_lowers_the_cursor_so_the_first_pass_does_real_work():
    with tempfile.TemporaryDirectory() as d:
        M.gh_items = lambda *a, **k: [item(40), item(41)]
        M.http_json = lambda *a, **k: (_ for _ in ()).throw(AssertionError("appel moteur !"))
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env"),
                     "--bootstrap-window", "1"])
        assert rc == 2
        state = json.load(io.open(os.path.join(d, "state.json"), encoding="utf-8"))
        assert state["last_number"] == 40


def test_dry_run_classifies_nothing_and_writes_nothing():
    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11), item(12)]
        M.http_json = lambda *a, **k: (_ for _ in ()).throw(AssertionError("appel moteur !"))
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env"), "--dry-run"])
        assert rc == 0
        assert json.load(io.open(os.path.join(d, "state.json"), encoding="utf-8"))["last_number"] == 10
        assert not os.path.exists(os.path.join(d, "latest.md"))


def test_a_real_pass_counts_work_and_advances_the_cursor():
    calls = []

    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 100 + len(calls)}), 0.0
        calls.append((body, headers))
        return 200, json.dumps({"ok": True, "stage": "a",
                                "answer": '{"classe": "wsl2", "ligne_cle": "WSL2"}'}), 0.1

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11, title="WSL2 UVA"), item(12, title="AWQ")]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 0
        assert len(calls) == 2
        assert all(h.get("X-Voltron-Caller") == M.CALLER for _, h in calls)
        assert not any("X-Voltron-Probe" in h for _, h in calls)   # du travail, pas une sonde
        assert json.load(io.open(os.path.join(d, "state.json"), encoding="utf-8"))["last_number"] == 12
        md = io.open(os.path.join(d, "latest.md"), encoding="utf-8").read()
        assert "2 ticket(s) classé(s), 2 retenu(s)" in md
        lines = io.open(os.path.join(d, "digest.jsonl"), encoding="utf-8").read().strip().split("\n")
        assert len(lines) == 2


def test_probe_flag_marks_validation_calls_out_of_the_counter():
    calls = []

    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 7}), 0.0
        calls.append(headers)
        return 200, json.dumps({"ok": True, "stage": "a",
                                "answer": '{"classe": "wsl2", "ligne_cle": "WSL2"}'}), 0.1

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11, title="WSL2 UVA")]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env"),
                     "--probe"])
        assert rc == 0
        assert all(h.get("X-Voltron-Probe") == "1" for h in calls)   # hors compteur
        assert all(h.get("X-Voltron-Caller") == M.CALLER for h in calls)
        md = io.open(os.path.join(d, "latest.md"), encoding="utf-8").read()
        assert "PASSAGE DE VALIDATION, hors compteur" in md


def test_engine_down_stops_without_advancing_past_the_failure():
    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 5}), 0.0
        return 200, json.dumps({"ok": False, "stage": "engine-down",
                                "detail": "connection refused"}), 0.1

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11), item(12)]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 1
        # le curseur reste sur 10 : les deux items seront repris au prochain passage
        assert json.load(io.open(os.path.join(d, "state.json"), encoding="utf-8"))["last_number"] == 10


def test_http_refusal_is_a_failure_not_a_burned_batch():
    """Revue du 04/12 (A) : un 401 rendait `{"error": …}` sans `ok`/`stage`.

    L'ancien code le lisait « non classé », continuait, avançait le curseur et
    rendait `rc=0` : trois items brûlés en silence par un refus d'authentification.
    """
    calls = []

    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 5}), 0.0
        calls.append(1)
        return 401, json.dumps({"error": {"message": "invalid api key"}}), 0.0

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11), item(12), item(13)]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 1                          # une panne, pas un passage
        assert len(calls) == 1                  # on s'arrête au premier refus
        assert json.load(io.open(os.path.join(d, "state.json"), encoding="utf-8"))[
            "last_number"] == 10                # curseur intact : rien n'est brûlé
        assert not os.path.exists(os.path.join(d, "digest.jsonl"))


def test_transport_failure_during_the_retry_keeps_the_first_classification():
    BODY = "the runtime compresses activations before the KV write each step"
    calls = []

    def fake_http(method, url, body=None, headers=None, timeout=120, key=""):
        if url.endswith("/v1/usage"):
            return 200, json.dumps({"tasks_total": 5}), 0.0
        calls.append(1)
        if len(calls) == 1:
            return 200, json.dumps({"ok": True, "stage": "a",
                                    "answer": json.dumps(
                                        {"classe": "wsl2",
                                         "ligne_cle": "issue #11 : Crash on AWQ load"})}), 0.1
        return 500, json.dumps({"error": {"message": "boom"}}), 0.1

    with tempfile.TemporaryDirectory() as d:
        io.open(os.path.join(d, "state.json"), "w", encoding="utf-8").write(
            json.dumps({"last_number": 10}))
        M.gh_items = lambda *a, **k: [item(11, title="Crash on AWQ load", body=BODY)]
        M.http_json = fake_http
        rc = M.main(["--out-dir", d, "--env-file", os.path.join(d, "absent.env")])
        assert rc == 1
        # le classement initial est acquis : il est écrit, et le curseur avance jusque là
        assert json.load(io.open(os.path.join(d, "state.json"), encoding="utf-8"))[
            "last_number"] == 11
        rec = json.loads(io.open(os.path.join(d, "digest.jsonl"), encoding="utf-8")
                         .read().strip())
        assert rec["classe"] == "wsl2" and rec["preuve"] == "titre"
        assert "reprise impossible" in rec["detail"]


# --- lecture gh : le décodage et l'échec bruyant -------------------------

class _Run:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def _gh_item(number):
    return {"number": number, "title": "t%d" % number, "created_at": "t",
            "html_url": "u", "is_pr": False, "body": ""}


def _install_pages(pages):
    """`subprocess.run` factice : rend les pages dans l'ordre, note chaque appel."""
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return _Run(stdout=json.dumps(pages[min(len(calls) - 1, len(pages) - 1)]))

    M.subprocess = type("S", (), {"run": staticmethod(run)})
    return calls


def test_gh_items_paginates_until_the_cursor_is_covered():
    """Revue du 04/12 (B) : une seule page de 100 sautait les non lus au-delà.

    Curseur #60, deux pages pleines : il faut descendre jusqu'à la page qui le
    couvre, sinon les items 51..60 ne seraient jamais classés.
    """
    pages = [[_gh_item(n) for n in range(200, 100, -1)],     # 200..101
             [_gh_item(n) for n in range(100, 50, -1)]]      # 100..51
    calls = _install_pages(pages)
    items = M.gh_items(last_number=60)
    assert len(calls) == 2
    assert min(int(it["number"]) for it in items) == 51
    assert len(items) == 150


def test_gh_items_stops_at_the_first_page_when_the_cursor_is_inside_it():
    calls = _install_pages([[_gh_item(n) for n in range(200, 100, -1)]])
    items = M.gh_items(last_number=150)
    assert len(calls) == 1                   # le curseur est couvert dès la page 1
    assert len(items) == 100


def test_gh_items_first_pass_reads_only_the_top_page():
    calls = _install_pages([[_gh_item(n) for n in range(200, 100, -1)]])
    assert len(M.gh_items(last_number=None)) == 100
    assert len(calls) == 1                   # bootstrap : le sommet suffit


def test_gh_items_page_cap_without_reaching_the_cursor_is_loud():
    pages = [[_gh_item(n) for n in range(200, 100, -1)],
             [_gh_item(n) for n in range(180, 80, -1)]]      # jamais <= 10
    _install_pages(pages)
    try:
        M.gh_items(last_number=10, max_pages=2)
    except RuntimeError as exc:
        assert "sans atteindre le curseur" in str(exc)
    else:
        raise AssertionError("un plafond de pages atteint sans le curseur doit lever")


def test_gh_items_decodes_utf8_whatever_the_host_codepage():
    """Défaut trouvé au premier dry-run réel : sans `encoding`, cp1252 casse sur « 0x90 »."""
    title = "Crash on load — 50 % plus lent, étape 2 ✓"
    payload = json.dumps([{"number": 1, "title": title, "created_at": "t",
                           "html_url": "u", "is_pr": False, "body": ""}],
                         ensure_ascii=False)
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return _Run(stdout=payload)

    M.subprocess = type("S", (), {"run": staticmethod(fake_run)})
    items = M.gh_items()
    assert seen.get("encoding") == "utf-8"          # pas de décodage implicite de l'hôte
    assert items[0]["title"] == title


def test_gh_items_empty_stdout_is_a_loud_failure_not_zero_new():
    class S:
        @staticmethod
        def run(cmd, **kw):
            return _Run(stdout="  ", stderr="gh: rate limited", returncode=0)

    M.subprocess = S
    try:
        M.gh_items()
    except RuntimeError as exc:
        assert "rien rendu" in str(exc)
    else:
        raise AssertionError("un stdout vide doit lever, pas rendre [] (=« nouveaux=0 »)")


def test_gh_items_nonzero_exit_is_loud():
    class S:
        @staticmethod
        def run(cmd, **kw):
            return _Run(stdout="", stderr="HTTP 403", returncode=1)

    M.subprocess = S
    try:
        M.gh_items()
    except RuntimeError as exc:
        assert "rc=1" in str(exc)
    else:
        raise AssertionError("un rc non nul doit lever")
