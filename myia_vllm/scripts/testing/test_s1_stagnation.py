#!/usr/bin/env python3
"""Tests du harnais S1 (triage de stagnation) : règle seule, passages citables, preuve mécanique, reprise,
collecteur, scoreur.

SANS modèle et SANS réseau : le module est chargé par chemin, `gh` et `urlopen` sont remplacés par des
fonctions factices. Chaque contrôle de la preuve est joué dans les deux sens (passe, puis échoue et se nomme).

Exécution : python -m pytest myia_vllm/scripts/testing/test_s1_stagnation.py -v
"""
import argparse
import importlib.util
import io
import json
import os

import pytest

SRC = os.environ.get("S1_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s1_stagnation.py"))
spec = importlib.util.spec_from_file_location("s1_stagnation", SRC)
s1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s1)

NOW = s1.utc("2026-12-07T04:00:00Z")
QUOTE = "Le corps de l'issue décrit le blocage et la marche à suivre."
RELANCE = ("Le correctif dépend toujours de la taille du lot que personne n'a arbitrée. "
           "Peux-tu trancher entre a) 8 et b) 16 ?")


def unit(**overrides):
    base = dict(id="o/r#1", repo="o/r", number=1, kind="issue", title="Titre de l'issue de test", state="open",
                author="alice", created_at="2026-11-01T00:00:00Z", updated_at="2026-12-01T00:00:00Z",
                labels=[], assignees=[], body=QUOTE, comments=[], reviews=[], url="u")
    base.update(overrides)
    return base


def answer(decision="relancer", **fields):
    out = dict(decision=decision, ball="other", ball_who="bob", evidence_ids=["B1"],
               reason="Aucune réponse depuis six jours.", something_new="", resume_when="")
    out.update(fields)
    return out


def said(output, **spent):
    return dict(raw=json.dumps(output, ensure_ascii=False), latency_s=spent.get("latency_s", 0.1),
                prompt_tokens=spent.get("prompt_tokens", 5), completion_tokens=spent.get("completion_tokens", 5),
                finish_reason="stop")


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


def test_the_schema_holds_the_keys_the_decisions_and_the_passage_ids():
    schema = s1.output_schema(s1.STALE, ["T", "B1"])
    assert schema["required"] == list(s1.FIELDS) and schema["additionalProperties"] is False
    assert schema["properties"]["decision"]["enum"] == s1.STALE
    assert schema["properties"]["ball"]["enum"] == list(s1.BALLS)
    assert schema["properties"]["evidence_ids"]["items"]["enum"] == ["T", "B1"]


def test_the_thread_is_cut_into_cited_passages():
    long = "Une première phrase qui va bien au-delà de la limite. " * 30       # one line, no sentence cut
    threaded = unit(title="Un titre assez long pour être cité", body="Intro.\n\n" + long, comments=[
        dict(author="bob", created_at="2026-12-01T00:00:00Z", body="Court.\n\nSecond paragraphe assez long pour compter."),
        dict(author="alice", created_at="2026-12-02T00:00:00Z", body="Premier paragraphe assez long pour compter.\n\nEt voici le second, assez long.")],
        reviews=[dict(author="rev", state="APPROVED", submitted_at="2026-12-02T00:00:00Z",
                      body="Lu et approuvé par le relecteur.")])
    assert [pid for pid, _ in s1.passages(threaded)] == ["T", "B1", "B2", "B3", "C1", "C2", "C2.2", "R1"]
    texts = dict(s1.passages(threaded))
    assert texts["T"] == "Un titre assez long pour être cité" and texts["C1"].startswith("Second paragraphe")
    assert texts["C2.2"] == "Et voici le second, assez long."
    assert all(len(s1.norm(text)) <= s1.PASSAGE_MAX for text in texts.values())
    assert " ".join(texts["B%d" % k] for k in (1, 2, 3)).replace(" ", "") == long.replace(" ", "")


def test_a_valid_triage_passes_every_check():
    assert failed(s1.prove(unit(), answer(something_new=RELANCE), NOW)) == []
    pause = answer("pause", resume_when="dès que la PR amont est fusionnée")
    assert failed(s1.prove(unit(), pause, NOW)) == []


@pytest.mark.parametrize("change, name", [
    (dict(evidence_ids=["C9"]), "evidence_anchored"),
    (dict(evidence_ids=[]), "evidence_anchored"),
    (dict(evidence_ids=["B1", "B1"]), "evidence_anchored"),
    (dict(evidence_ids=["B1"] * 4), "evidence_anchored"),
    (dict(evidence_ids="B1"), "evidence_anchored"),
    (dict(something_new="Pas de question fermée ici, juste une constatation libre et longue."), "ask_closed_form"),
    (dict(something_new="Peux-tu répondre ?"), "carries_something_new"),
    (dict(decision="registre"), "decision_allowed"),
    (dict(ball="jsboige"), "field_ball"),
    (dict(ball="other", ball_who=""), "field_ball"),
    (dict(reason="t" * 501), "field_reason"),
])
def test_one_failing_check_names_itself(change, name):
    fields = dict(something_new=RELANCE)
    fields.update(change)
    assert name in failed(s1.prove(unit(), answer(**fields), NOW))


def test_evidence_is_the_passage_itself_whatever_its_typography():
    curly = unit(body="L’admission n’est « pas » un filtre — il attend une réponse depuis trois semaines.")
    record = s1.triage(curly, lambda unit_, turns: said(answer(something_new=RELANCE)), NOW)
    assert (record["proof_ok"], record["evidence"]) == (True, [dict(id="B1", text=curly["body"])])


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
        s1.parse_output("pause")


def test_fresh_or_closed_never_calls_the_model():
    record = s1.triage(unit(state="closed"), never, NOW)
    assert (record["decision"], record["proof_ok"], record["error"]) == ("RAS", True, None)
    assert s1.triage(unit(updated_at="2026-12-06T10:00:00Z"), never, NOW)["decision"] == "RAS"


def test_an_artifact_with_nothing_to_read_is_dropped():
    record = s1.triage(unit(title="x", body="y"), never, NOW)
    assert (record["proof_ok"], record["error"]) == (False, "ValueError: nothing to read: no passage of this artifact fits the budget")


def test_the_prompt_keeps_the_end_of_the_thread_within_its_budget():
    threaded = unit(body="A" * 50000, comments=[
        dict(author="bob", created_at="2026-12-01T00:00:00Z", body="message %d " % i + "B" * 1500) for i in range(12)])
    system, user = s1.build_prompt(threaded, NOW, 8000, "seat:lane")
    assert len(system) + len(user) <= 8000
    assert "[T] Titre de l'issue de test" in user and "[B1] AAAA" in user and "[B2]" not in user
    assert "[C11] message 10 " in user and "[C12] message 11 " in user and "message 9" not in user and "message 0" not in user
    assert "--- bob -- 2026-12-01T00:00:00Z :" in user and user.count("CORPS :") == 1
    assert [user.index("[%s] " % pid) for pid in ("T", "B1", "C11", "C12")] == sorted(user.index("[%s] " % pid) for pid in ("T", "B1", "C11", "C12"))
    assert user.endswith(s1.REMINDER)
    assert system == s1.SYSTEM                                          # the contract is the system message, never dropped
    assert "Décisions permises : relancer, session_deep, pause." in user and "« us » = cette lane" in user
    assert "Aujourd'hui : 2026-12-07 (UTC)." in user                         # an expiry test needs today's date


def test_a_resume_condition_is_surfaced_without_the_harness_deciding():
    thread = unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z",
                                 body="Le volet est parké. Condition de reprise : la lane hub écrit sur son dashboard.")])
    signals = s1.resume_signals(thread)
    assert [pid for pid, _ in signals] == ["C1"]
    system, user = s1.build_prompt(thread, NOW, 8000, "seat:lane")
    assert "Signal de pause [C1] : Le volet est parké. Condition de reprise" in user
    assert system == s1.SYSTEM                                       # the marker informs the prompt, the model decides
    assert s1.prove(thread, answer("pause", resume_when="la lane hub écrit sur son dashboard"), NOW)


def test_a_plain_deadline_or_generic_word_is_not_a_resume_condition():
    for body in ("Rendez-vous au 07/12 pour la mesure.",
                 "C'est chiffrable dès que le modèle exact est nommé.",
                 "La preuve est en attente de la publication du banc."):
        assert s1.resume_signals(unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body)])) == []


def test_only_the_three_latest_resume_conditions_are_shown():
    comments = [dict(author="bob", created_at="2026-12-0%dT00:00:00Z" % i,
                     body="Condition de reprise numero %d : un evenement." % i) for i in range(1, 6)]
    signals = s1.resume_signals(unit(comments=comments))
    assert [pid for pid, _ in signals] == ["C3", "C4", "C5"]


def test_a_relance_is_refused_where_no_past_date_closes_a_named_pause():
    def thread(*bodies):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body) for body in bodies])

    undated = thread("Condition de reprise : la lane hub écrit sur son dashboard.")
    expired = thread("Pause datée : ce volet est suspendu jusqu'au 02/12/2026 17:47Z inclus.",
                     "Condition de reprise : un chiffre pair posté par une lane.")     # a second, undated one
    running = thread("Ce volet est suspendu jusqu'au 2026-12-07 00:00Z inclus.")      # today is not past
    other_date = thread("Le 2026-11-30 la mesure a eu lieu. Condition de reprise : la lane hub écrit sur son dashboard.")
    assert [s1.open_pause(u, NOW) for u in (undated, expired, running, other_date, unit())] == [True, False, True, True, False]
    assert failed(s1.prove(undated, answer(something_new=RELANCE), NOW)) == ["pause_not_closed"]
    assert failed(s1.prove(expired, answer(something_new=RELANCE), NOW)) == []        # the expiry is shown, so the relance goes
    pause = answer("pause", resume_when="la lane hub écrit sur son dashboard")
    assert failed(s1.prove(undated, pause, NOW)) == []                                # the marker never forces a pause
    assert failed(s1.prove(undated, answer("session_deep", something_new=""), NOW)) == []


def test_a_relance_refused_by_that_gate_is_not_asked_again():
    gated = unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z",
                                body="Condition de reprise : la lane hub écrit sur son dashboard.")])
    calls = []

    def counter(unit_, turns):
        calls.append(len(turns))
        return said(answer(something_new="Peux-tu confirmer ?"))                     # fails a repairable check too

    record = s1.triage(gated, counter, NOW, repairs=2)
    assert (record["proof_ok"], record["repairs"], calls) == (False, 0, [2])
    assert failed(record["proof"]) == ["carries_something_new", "pause_not_closed"]


def test_a_model_failure_drops_the_unit_and_goes_on():
    def broken(unit_, turns):
        return dict(raw="je ne réponds pas en JSON", latency_s=0.1, prompt_tokens=5, completion_tokens=5)

    record = s1.triage(unit(), broken, NOW)
    assert record["proof_ok"] is False and record["error"].startswith("ValueError")


def test_a_transport_failure_is_tried_once_more_then_drops_the_unit(monkeypatch):
    calls = []

    def peer(request, timeout):
        calls.append(request)
        if len(calls) in (1, 3, 4):
            raise ConnectionResetError("reset by the peer")
        served = io.BytesIO(json.dumps(dict(choices=[dict(message=dict(
            content=json.dumps(answer(something_new=RELANCE))), finish_reason="stop")], usage={})).encode("utf-8"))
        served.status = 200
        return served

    monkeypatch.setattr(s1.urllib.request, "urlopen", peer)
    monkeypatch.setattr(s1.time, "sleep", lambda seconds: None)
    args = argparse.Namespace(model="m", temperature=0.6, seed=1, max_tokens=64, thinking=None, base_url="http://x/v1",
                              timeout=5, max_chars=24000, lane="")
    ask = s1.model_ask(args, {}, NOW)
    record = s1.triage(unit(), ask, NOW)
    assert (record["proof_ok"], len(calls)) == (True, 2)
    assert json.loads(calls[0].data)["response_format"]["json_schema"]["schema"]["properties"]["evidence_ids"]["items"]["enum"] == ["T", "B1"]
    record = s1.triage(unit(), ask, NOW)
    assert (record["error"].split(":")[0], len(calls)) == ("ConnectionResetError", 4)


def test_one_repair_ask_answers_the_failed_check():
    weak = answer(something_new="Rien de nouveau, je constate simplement la situation sans rien demander.")
    heard = []

    def flaky(unit_, turns):
        if len(turns) == 2:
            return said(weak)
        heard.append(turns[-1]["content"])
        return said(answer(something_new=RELANCE), prompt_tokens=7, latency_s=0.1)

    record = s1.triage(unit(), flaky, NOW, repairs=1)
    assert (record["proof_ok"], record["first_pass_ok"], record["repairs"]) == (True, False, 1)
    assert "forme fermée" in heard[0]
    assert (record["prompt_tokens"], record["completion_tokens"], record["latency_s"]) == (12, 10, 0.2)
    assert s1.triage(unit(), flaky, NOW)["proof_ok"] is False                  # no repair allowed: dropped


def test_a_repair_that_still_fails_drops_the_unit():
    def stubborn(unit_, turns):
        return said(answer(something_new="Peux-tu répondre ?"))

    record = s1.triage(unit(), stubborn, NOW, repairs=2)
    assert (record["proof_ok"], record["repairs"]) == (False, 2)


def test_gold_replayed_as_producer_scores_perfect(tmp_path, capsys):
    marked = unit(id="o/r#2", number=2, comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body="Ce point attend le user.")])
    units = [unit(), marked, unit(id="o/r#3", number=3, state="closed")]
    s1.write_jsonl(tmp_path / "units.jsonl", units)
    gold = [dict(id="o/r#1", decision="relancer", who="other: bob", evidence_quote=QUOTE),
            dict(id="o/r#2", decision="registre", who="user", evidence_quote="Ce point attend le user."),
            dict(id="o/r#3", decision="RAS", who="us")]
    gold2 = [dict(gold[0], decision="pause", who="us"), gold[1], gold[2]]
    s1.write_jsonl(tmp_path / "gold.jsonl", gold)
    s1.write_jsonl(tmp_path / "gold2.jsonl", gold2)
    args = argparse.Namespace(units=str(tmp_path / "units.jsonl"), gold=str(tmp_path / "gold.jsonl"),
                              out=str(tmp_path / "results.jsonl"), now=NOW.strftime("%Y-%m-%dT%H:%M:%SZ"),
                              lane="", max_chars=24000, workers=2, repairs=1)

    def scored(results, labels):
        capsys.readouterr()
        code = s1.score(argparse.Namespace(results=results, gold=labels, max_drift=0, max_spam=0))
        return code, [line for line in capsys.readouterr().out.splitlines() if line.startswith("delivered")]

    assert s1.run(args) == 0
    code, lines = scored(args.out, str(tmp_path / "gold.jsonl"))
    assert (code, lines) == (0, ["delivered (proof held): 2/2, agreement on delivered 2/2 = 100.0% | evidence on the gold passage 2/2"])
    first = s1.read_jsonl(args.out)[0]
    assert first["evidence"] == [dict(id="B1", text=QUOTE)]
    assert s1.read_jsonl(args.out)[1]["evidence"] == [dict(id="C1", text="Ce point attend le user.")]
    assert scored(args.out, str(tmp_path / "gold2.jsonl"))[0] == 1           # relancer where the gold says pause
    args.gold, args.out = str(tmp_path / "gold2.jsonl"), str(tmp_path / "results2.jsonl")
    assert s1.run(args) == 0 and scored(args.out, str(tmp_path / "gold2.jsonl"))[0] == 0
    assert scored(args.out, str(tmp_path / "gold.jsonl"))[0] == 1            # a relance answered pause: drift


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
