#!/usr/bin/env python3
"""Tests du harnais S1 (triage de stagnation) : règle seule, preuve mécanique, collecteur, scoreur.

SANS modèle et SANS réseau : le module est chargé par chemin, `gh` est remplacé par une fonction
factice. Chaque contrôle de la preuve est joué dans les deux sens (passe, puis échoue et se nomme).

Exécution : python -m pytest myia_vllm/scripts/testing/test_s1_stagnation.py -v
"""
import argparse
import importlib.util
import json
import os

import pytest

SRC = os.environ.get("S1_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s1_stagnation.py"))
spec = importlib.util.spec_from_file_location("s1_stagnation", SRC)
s1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s1)

NOW = s1.utc("2026-12-07T04:00:00Z")
RELANCE = ("Le correctif dépend toujours de la taille du lot que personne n'a arbitrée. "
           "Peux-tu trancher entre a) 8 et b) 16 ?")


def unit(**overrides):
    base = dict(id="o/r#1", repo="o/r", number=1, kind="issue", title="Titre de l'issue de test", state="open",
                author="alice", created_at="2026-11-01T00:00:00Z", updated_at="2026-12-01T00:00:00Z",
                labels=[], assignees=[], body="Le corps de l'issue décrit le blocage.", comments=[], reviews=[], url="u")
    base.update(overrides)
    return base


def answer(decision="relancer", **fields):
    out = dict(decision=decision, who_holds_the_ball="other: bob",
               evidence_quote="Le corps de l'issue décrit le blocage.",
               reason="Aucune réponse depuis six jours.", something_new="", resume_when="")
    out.update(fields)
    return out


def failed(checks):
    return [c["name"] for c in checks if not c["ok"]]


def never(*rest):
    raise AssertionError("the model must not be called")


def test_rule_decides_ras_alone():
    assert s1.allowed_decisions(unit(state="closed"), NOW) == ["RAS"]
    assert s1.allowed_decisions(unit(merged=True), NOW) == ["RAS"]
    assert s1.allowed_decisions(unit(updated_at="2026-12-06T10:00:00Z"), NOW) == ["RAS"]       # 18 h
    assert s1.allowed_decisions(unit(updated_at="2026-12-05T03:59:59Z"), NOW) == s1.STALE      # 48 h and 1 s


def test_registre_needs_a_marker_in_the_thread():
    waiting = unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body="Ce critère attend le user.")])
    quiet = unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body="Je regarde la semaine prochaine.")])
    assert s1.allowed_decisions(waiting, NOW) == s1.STALE + ["registre"]
    assert s1.allowed_decisions(quiet, NOW) == s1.STALE


def test_a_valid_triage_passes_every_check():
    assert failed(s1.prove(unit(), answer(something_new=RELANCE), NOW)) == []
    pause = answer("pause", resume_when="dès que la PR amont est fusionnée")
    assert failed(s1.prove(unit(), pause, NOW)) == []


@pytest.mark.parametrize("change, name", [
    (dict(evidence_quote="une phrase qui n'est dans aucun fil"), "quote_verbatim"),
    (dict(evidence_quote="trop courte"), "quote_verbatim"),
    (dict(something_new="Pas de question fermée ici, juste une constatation libre et longue."), "ask_closed_form"),
    (dict(something_new="Peux-tu répondre ?"), "carries_something_new"),
    (dict(decision="registre"), "decision_allowed"),
    (dict(who_holds_the_ball="nobody"), "field_who_holds_the_ball"),
    (dict(reason="t" * 501), "field_reason"),
])
def test_one_failing_check_names_itself(change, name):
    fields = dict(something_new=RELANCE)
    fields.update(change)
    assert name in failed(s1.prove(unit(), answer(**fields), NOW))


def test_a_recopied_message_is_not_a_relance():
    earlier = "La réponse de bob sur la taille du lot est attendue depuis le 3 décembre avant la suite."
    threaded = unit(comments=[dict(author="alice", created_at="2026-12-01T00:00:00Z", body=earlier)])
    assert failed(s1.prove(threaded, answer(something_new=earlier + " Peux-tu répondre ?"), NOW)) == ["carries_something_new"]
    assert failed(s1.prove(threaded, answer(something_new=RELANCE), NOW)) == []


def test_a_secret_in_a_draft_fails_without_being_echoed():
    token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1L2M3N4O5P6Q7R8"
    checks = s1.prove(unit(), answer(something_new="Voici la clé, peux-tu confirmer par oui/non ? " + token), NOW)
    assert "no_secret" in failed(checks)
    assert token not in json.dumps(checks)


def test_pause_needs_its_resume_condition():
    assert failed(s1.prove(unit(), answer("pause"), NOW)) == ["resume_condition"]


def test_the_answer_is_read_whatever_wraps_it():
    assert s1.parse_output('```json\n{"decision": "pause"}\n```') == {"decision": "pause"}
    assert s1.parse_output('Voici : {"decision": "RAS"} fin.') == {"decision": "RAS"}
    with pytest.raises(ValueError):
        s1.parse_output("pas d'objet ici")


def test_fresh_or_closed_never_calls_the_model():
    record = s1.triage(unit(state="closed"), never, NOW)
    assert (record["decision"], record["proof_ok"], record["error"]) == ("RAS", True, None)
    assert s1.triage(unit(updated_at="2026-12-06T10:00:00Z"), never, NOW)["decision"] == "RAS"


def test_a_model_failure_drops_the_unit_and_goes_on():
    def broken(unit_, system, user):
        return dict(raw="je ne réponds pas en JSON", latency_s=0.1, prompt_tokens=5, completion_tokens=5)

    record = s1.triage(unit(), broken, NOW)
    assert record["proof_ok"] is False and record["error"].startswith("ValueError")


def test_the_prompt_keeps_the_end_of_the_thread_within_its_budget():
    threaded = unit(body="A" * 50000, comments=[
        dict(author="bob", created_at="2026-12-01T00:00:00Z", body="message %d " % i + "B" * 1500) for i in range(12)])
    system, user = s1.build_prompt(threaded, NOW, 8000, "seat:lane")
    assert len(system) + len(user) <= 8000
    assert "message 11" in user and "message 0" not in user
    assert "Décisions permises : relancer, session_deep, pause." in system and "« us » = cette lane" in system


def test_gold_replayed_as_producer_scores_perfect(tmp_path):
    marked = unit(id="o/r#2", number=2, comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body="attend le user")])
    units = [unit(), marked, unit(id="o/r#3", number=3, state="closed")]
    s1.write_jsonl(tmp_path / "units.jsonl", units)
    s1.write_jsonl(tmp_path / "gold.jsonl", [dict(id="o/r#1", decision="relancer"), dict(id="o/r#2", decision="registre"),
                                             dict(id="o/r#3", decision="RAS")])
    s1.write_jsonl(tmp_path / "gold2.jsonl", [dict(id="o/r#1", decision="pause"), dict(id="o/r#2", decision="registre"),
                                              dict(id="o/r#3", decision="RAS")])
    args = argparse.Namespace(units=str(tmp_path / "units.jsonl"), gold=str(tmp_path / "gold.jsonl"),
                              out=str(tmp_path / "results.jsonl"), now=NOW.strftime("%Y-%m-%dT%H:%M:%SZ"),
                              lane="", max_chars=24000, workers=2)
    gold, gold2 = str(tmp_path / "gold.jsonl"), str(tmp_path / "gold2.jsonl")

    def scored(results, labels):
        return s1.score(argparse.Namespace(results=results, gold=labels, max_drift=0, max_spam=0))

    assert s1.run(args) == 0 and scored(args.out, gold) == 0
    assert scored(args.out, gold2) == 1                              # relancer where the gold says pause
    args.gold, args.out = gold2, str(tmp_path / "results2.jsonl")
    assert s1.run(args) == 0 and scored(args.out, gold2) == 0
    assert scored(args.out, gold) == 1                               # a relance answered pause: drift


def test_build_unit_reads_the_whole_thread(monkeypatch):
    def fake(path):
        if path == "repos/o/r/pulls/7":
            return {"merged": False, "draft": True, "requested_reviewers": [{"login": "reviewer"}]}
        if "reviews" in path:
            return [{"user": {"login": "reviewer"}, "state": "CHANGES_REQUESTED",
                     "submitted_at": "2026-12-02T00:00:00Z", "body": "Revoir le test."}]
        return [{"user": {"login": "bob"}, "created_at": "2026-12-03T00:00:00Z", "body": "En attente de ton retour."}]

    monkeypatch.setattr(s1, "gh", fake)
    monkeypatch.setattr(s1, "gh_all", lambda path: fake(path))
    built = s1.build_unit("o/r", {"number": 7, "title": "PR", "state": "open", "user": {"login": "alice"},
                                  "created_at": "2026-12-01T00:00:00Z", "updated_at": "2026-12-03T00:00:00Z",
                                  "labels": [{"name": "harness"}], "assignees": [], "body": "Corps",
                                  "pull_request": {"url": "x"}, "html_url": "u"})
    assert (built["id"], built["kind"], built["labels"], built["draft"]) == ("o/r#7", "pr", ["harness"], True)
    assert built["review_requested"] == ["reviewer"] and built["reviews"][0]["state"] == "CHANGES_REQUESTED"
    assert built["comments"] == [dict(author="bob", created_at="2026-12-03T00:00:00Z", body="En attente de ton retour.")]
