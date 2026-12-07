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
    signals = s1.signals(thread)
    assert [pid for pid, _ in signals] == ["C1"]
    system, user = s1.build_prompt(thread, NOW, 8000, "seat:lane")
    assert "Signal de pause [C1] : Condition de reprise : la lane hub écrit sur son dashboard. -- juge" in user
    assert system == s1.SYSTEM                                       # the marker informs the prompt, the model decides
    assert s1.prove(thread, answer("pause", resume_when="la lane hub écrit sur son dashboard"), NOW)


def test_a_plain_deadline_or_generic_word_is_not_a_resume_condition():
    for body in ("Rendez-vous au 07/12 pour la mesure.",
                 "C'est chiffrable dès que le modèle exact est nommé.",
                 "La preuve est en attente de la publication du banc."):
        assert s1.signals(unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body)])) == []


def test_only_the_three_latest_resume_conditions_are_shown():
    comments = [dict(author="bob", created_at="2026-12-0%dT00:00:00Z" % i,
                     body="Condition de reprise numero %d : un evenement." % i) for i in range(1, 6)]
    signals = s1.signals(unit(comments=comments))
    assert [pid for pid, _ in signals] == ["C3", "C4", "C5"]


def test_a_condition_deep_in_a_long_sentence_is_shown_where_it_sits():
    def thread(body):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body)])

    long = "Contexte : " + "fait établi ; " * 25 + "Condition de reprise : un chiffre pair." + " Suite " * 20
    assert not s1.RESUME_MARK.search(s1.clip(long, 220))                    # the head of the passage names no condition
    line = next(part for part in s1.build_prompt(thread(long), NOW, 8000)[1].splitlines() if "Signal de pause" in part)
    assert line.startswith("Signal de pause [C1] : … ") and "Condition de reprise : un chiffre pair." in line
    twice = thread("Condition de reprise : un chiffre pair. Autre condition de reprise : la lane répond.")
    assert ("Signal de pause [C1] : Condition de reprise : un chiffre pair. … Autre condition de reprise : "
            "la lane répond. -- juge") in s1.build_prompt(twice, NOW, 8000)[1]


def test_a_relance_is_refused_where_no_past_date_closes_a_named_pause():
    def thread(*bodies):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body) for body in bodies])

    undated = thread("Condition de reprise : la lane hub écrit sur son dashboard.")
    expired = thread("Pause datée : ce volet est suspendu jusqu'au 02/12/2026 17:47Z inclus.",
                     "Condition de reprise : un chiffre pair posté par une lane.")     # a second, undated one
    running = thread("Ce volet est suspendu jusqu'au 2026-12-07 23:59Z inclus.")      # today, not yet past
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


def test_a_deferred_followup_and_a_declared_pause_are_resume_signals():
    def thread(body):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body)])

    for body in ("La remontée est en cours ; le driver suivra quand la file de PRs de cette lane sera stabilisée.",
                 "**Décision datée : mise en pause explicite, périmètre réduit (24/11/2026).**",
                 "**Reprise si** : ratio de préfixe servi sous 85 % sur deux cycles consécutifs.",
                 "P1/P2 en pause datée, P3 rattachée à #239."):
        assert len(s1.signals(thread(body))) == 1
    for body in ("Le driver suit la file de PRs de la lane.",
                 "Waiting until #65676 merges would be cleanest for the GPTQ int8 part."):   # measured: a just relance lost
        assert s1.signals(thread(body)) == []


def test_the_phrasings_this_other_repo_writes_close_their_pause_and_a_proposal_does_not_gate():
    def thread(*bodies):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body) for body in bodies])

    # measured out of sample on jsboige/roo-extensions: a condition the thread says is met closes its pause
    met_long = thread("La pause du 21/11 a atteint sa condition de reprise il y a 8 jours, et rien n'a suivi.")
    met_short = thread("La condition de reprise est donc atteinte depuis le 22/11, sans reprise.")
    not_met = thread("La condition de reprise n'est pas encore atteinte.")
    # a bare French day/month is read against the clock, so a deadline of today at 02:10Z is past at 04:00Z
    same_day = thread("**Pause datée jusqu'au 07/12 02:10Z** ; une preuve de déploiement est attendue d'ici là.")
    tonight = thread("Pause datée jusqu'au 07/12 23:00Z ; une preuve est attendue d'ici là.")
    # a pause one only proposes to write later is not a pause in the thread
    proposed = thread("Si la session glisse encore : je poserai une pause datée, avec l'obstacle nommé.")
    proposed_next = thread("Sans réponse, je consigne au prochain cycle une pause explicite datée.")
    assert [s1.open_pause(u, NOW) for u in (met_long, met_short, same_day, not_met, tonight, proposed, proposed_next)] \
        == [False, False, False, True, True, False, False]
    assert s1.expiry("Pause datée jusqu'au 07/12 02:10Z.", NOW) == "2026-12-07"      # the year this keeps it past
    assert "le fil dit la condition remplie" in s1.build_prompt(
        thread("La condition de reprise est donc atteinte, sans reprise."), NOW, 8000)[1]



    def thread(*bodies):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body) for body in bodies])

    assert s1.expiry("suspendu jusqu'au 02/12/2026 17:47Z inclus.", NOW) == "2026-12-02"
    assert s1.expiry("Réévaluation au 24/01/2027 : fermeture.", NOW) is None       # a deadline to come
    assert s1.expiry("Décision datée : mise en pause explicite (24/11/2026, lane seat).", NOW) is None
    held = thread("**Décision datée : mise en pause explicite (24/11/2026, lane seat).** Réponse à la relance.",
                  "**Reprise si** : ratio servi sous 85 % sur deux cycles.", "**Réévaluation au 24/01/2027** : fermeture.")
    lapsed = thread("**Pause explicite, datée** : volet suspendu jusqu'au 02/12/2026.", "Condition de reprise : un chiffre pair.")
    reviewed = thread("- **Condition de reprise :** (a) une demande du consommateur, ou (b) un régime stable.\n"
                      "- **Revue de la pause :** au plus tard le 2026-12-05.")     # measured on #228: the review is not the pause
    assert (s1.open_pause(held, NOW), s1.open_pause(lapsed, NOW), s1.open_pause(reviewed, NOW)) == (True, False, True)
    assert failed(s1.prove(held, answer(something_new=RELANCE), NOW)) == ["pause_not_closed"]
    assert failed(s1.prove(lapsed, answer(something_new=RELANCE), NOW)) == []
    assert "échéance passée le 2026-12-02" in s1.build_prompt(lapsed, NOW, 8000)[1]
    assert "échéance passée" not in s1.build_prompt(held, NOW, 8000)[1]


def relance(day):
    return dict(author="bob", created_at="2026-%sT06:40:00Z" % day, body="## Relance du %s -- même fichier" % day)


def test_the_relances_a_thread_already_carries_are_counted_and_shown():
    twice = unit(comments=[relance("12-01"), relance("12-03")])
    assert s1.relances(twice) == ([1, 2], 2)
    assert s1.relances(unit(comments=[relance("11-21")])) == ([1], 1)
    assert s1.relances(unit(comments=[relance("12-01"), relance("12-03"),
                                      dict(author="bob", created_at="2026-12-04T00:00:00Z",
                                           body="Mesuré : le fichier est réduit.")])) == ([1, 2], 0)   # answered since
    for body in ("**[ai-01:vllm] État au 20/11 : issue gardée ouverte** (relancée par po-2025).",
                 "Réponse à la 3ᵉ relance de Hermes : rien n'a changé depuis."):
        assert s1.relances(unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body)])) == ([], 0)
    head = s1.build_prompt(twice, NOW, 8000)[1]
    assert ("Relances déjà dans le fil : 2 (C1 du 2026-12-01, C2 du 2026-12-03), sans réponse depuis la dernière."
            in head)
    assert "Relances déjà dans le fil : aucune." in s1.build_prompt(unit(), NOW, 8000)[1]


def test_the_fleet_sweep_writes_its_relances_with_a_tag_and_the_number():
    def thread(*bodies):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body) for body in bodies])

    # measured on jsboige/roo-extensions: 4 threads in 12 carried relances the marker read as none
    for body in ("**[RELANCE] #2245 - myia-po-2027:roo-extensions, balayage des issues du 30/11 (04:42Z). La pause",
                 "[INFO] #1997 - relance (myia-po-2027:roo-extensions, balayage des issues, 30/11) : la pause",
                 "[RELANCE] Mesure neuve du 30/11 vers 02:35Z, depuis myia-po-2025",
                 "**[RELANCE - audit flotte 2026-08-31]** (34 agents, issue rapport à venir)"):
        assert s1.relances(thread(body)) == ([1], 1), body
    for body in ("[RESULT] myia-ai-01: FAIL - no actionable result produced",
                 "[RELEASED] myia-ai-01:roo-extensions",
                 "**Réponse du coordinateur à la relance de po-2027 (30/11) : option (b), adaptée.**",
                 "[INFO] myia-po-2027:roo-extensions - reprise de `wt/2245-responsive-wake` : suite du listener"):
        assert s1.relances(thread(body)) == ([], 0), body


def test_a_choice_already_put_before_the_user_is_shown_and_the_rule_reaches_the_registry():
    def thread(*bodies):
        return unit(comments=[dict(author="bob", created_at="2026-12-01T00:00:00Z", body=body) for body in bodies])

    # measured on jsboige/roo-extensions: "registre" was allowed on 4 threads in 12 and chosen on none,
    # and the rule of order held no branch that led to it
    order = s1.SYSTEM.index
    assert order('"registre" ; (2)') < order('"session_deep" ; (4)') < order('(4) sinon "relancer"')
    asked = unit(body="## Ce qui est demandé (choix)\n\n- **(a) recommandé** : rendre le parseur tolérant.\n\n"
                       "- **(b)** : laisser tel quel.")
    assert [pid for pid, _ in s1.signals(asked, limit=2, marker=s1.ASK_USER_FORM)] == ["B1", "B2"]
    later = thread("**Je ne coche donc pas ce critère comme entièrement satisfait.** La décision à trancher est : "
                   "exclusivité stricte, ou amendement explicite du critère.")
    assert [pid for pid, _ in s1.signals(later, marker=s1.ASK_USER_FORM)] == ["C1"]
    line = next(part for part in s1.build_prompt(later, NOW, 8000)[1].splitlines() if "Choix mis au user" in part)
    assert line.startswith("Choix mis au user [C1] : ") and "La décision à trancher est" in line and "juge" in line
    for body in ("Recommandation : **(a)**. Elle ne touche pas l'infra. Sans réponse, je ne lance rien.",
                 "## [DECISION USER] Option (a): the ring shows only the summary.",
                 "Porter les leviers P1-P6 au registre user avec ces deux mesures."):
        assert s1.signals(thread(body), marker=s1.ASK_USER_FORM) == [], body
        assert "Choix mis au user" not in s1.build_prompt(thread(body), NOW, 8000)[1]


def test_a_third_relance_is_refused_and_asked_again():
    twice = unit(comments=[relance("12-01"), relance("12-03")])
    assert failed(s1.prove(twice, answer(something_new=RELANCE), NOW)) == ["already_relanched"]
    assert failed(s1.prove(unit(comments=[relance("11-21")]), answer(something_new=RELANCE), NOW)) == []
    assert failed(s1.prove(twice, answer("session_deep", something_new=""), NOW)) == []
    heard = []

    def then_a_session(unit_, turns):
        if len(turns) == 2:
            return said(answer(something_new=RELANCE))
        heard.append(turns[-1]["content"])
        return said(answer("session_deep", something_new=""))

    record = s1.triage(twice, then_a_session, NOW, repairs=1)
    assert (record["proof_ok"], record["first_decision"], record["decision"], record["repairs"]) == (
        True, "relancer", "session_deep", 1)
    assert "recopierait la précédente" in heard[0]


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
                              timeout=5, max_chars=24000, lane="", gate=False, gate_url="")
    ask = s1.model_ask(args, {}, NOW)
    record = s1.triage(unit(), ask, NOW)
    assert (record["proof_ok"], len(calls), record["gate"]) == (True, 2, [None])   # no gate: one ask, two tries
    assert json.loads(calls[0].data)["response_format"]["json_schema"]["schema"]["properties"]["evidence_ids"]["items"]["enum"] == ["T", "B1"]
    record = s1.triage(unit(), ask, NOW)
    assert (record["error"].split(":")[0], len(calls)) == ("ConnectionResetError", 4)


def served(output):
    choice = dict(message=dict(content=json.dumps(output, ensure_ascii=False)), finish_reason="stop")
    reply = io.BytesIO(json.dumps(dict(choices=[choice], usage={})).encode("utf-8"))
    reply.status = 200
    return reply


def through_hub(gate):
    return argparse.Namespace(model="m", temperature=0.6, seed=1, max_tokens=64, thinking=None,
                              base_url="http://x/v1", timeout=5, max_chars=24000, lane="", gate=gate,
                              gate_url="http://swift:5002/metrics")


def reading(verdict):
    return argparse.Namespace(returncode={"green": 0, "yellow": 1, "red": 2}.get(verdict, 3),
                              stdout=json.dumps({"verdict": verdict}), stderr="")


def test_a_shared_engine_is_asked_for_room_before_every_call(monkeypatch):
    events = []
    monkeypatch.setattr(s1.subprocess, "run", lambda *rest, **keywords: events.append(
        keywords["env"]["SWIFT_GATE_URL"]) or reading("yellow"))

    def peer(request, timeout):
        events.append("call")
        return served(answer(something_new=RELANCE))

    monkeypatch.setattr(s1.urllib.request, "urlopen", peer)
    record = s1.triage(unit(), s1.model_ask(through_hub(gate=True), {}, NOW), NOW, repairs=1)
    assert (record["proof_ok"], record["gate"]) == (True, ["yellow"])
    assert events == ["http://swift:5002/metrics", "call"]    # the engine's own gauge, never a call without it


@pytest.mark.parametrize("verdict", ["red", "unknown"])
def test_an_engine_without_room_or_unreadable_leaves_the_unit_to_the_next_pass(monkeypatch, verdict):
    waits = []
    monkeypatch.setattr(s1, "GATE_TRIES", 2)
    monkeypatch.setattr(s1.time, "sleep", waits.append)
    monkeypatch.setattr(s1.subprocess, "run", lambda *rest, **keywords: reading(verdict))
    monkeypatch.setattr(s1.urllib.request, "urlopen", never)
    record = s1.triage(unit(), s1.model_ask(through_hub(gate=True), {}, NOW), NOW)
    assert (record["proof_ok"], record["decision"], record.get("gate")) == (False, None, None)
    assert record["error"] == "Deferred: capacity gate %s on 2 readings" % verdict
    assert waits == [300]                 # read again later, never called: an unreadable gauge is not room either


def test_a_route_through_a_hub_carries_the_url_and_the_key(tmp_path, monkeypatch):
    config = tmp_path / "sk_agent_config.json"
    config.write_text(json.dumps({"models": [
        {"id": "swift", "base_url": "http://hub:3000/v1/", "api_key_env": "HUB_KEY"},
        {"id": "alias", "model_id": "swift", "base_url": "http://nowhere/v1", "api_key": "YOUR_KEY"},
        {"id": "mellum", "base_url": "http://x/v1", "api_key": "k"}]}), encoding="utf-8")
    monkeypatch.setenv("HUB_KEY", "k-test")
    assert s1.route(str(config), "swift") == ("http://hub:3000/v1", {"Authorization": "Bearer k-test"})
    monkeypatch.delenv("HUB_KEY")
    for model in ("swift", "nobody"):                 # a placeholder is not a key: no route, nothing to send
        with pytest.raises(SystemExit):
            s1.route(str(config), model)


def test_run_resolves_the_route_before_asking(tmp_path, monkeypatch):
    config = tmp_path / "sk_agent_config.json"
    config.write_text(json.dumps({"models": [
        {"id": "swift", "base_url": "http://hub:3000/v1", "api_key": "k-test"}]}), encoding="utf-8")
    (tmp_path / "units.jsonl").write_text(json.dumps(unit()) + "\n", encoding="utf-8")
    seen = {}

    def fake_ask(args, headers, now):
        seen.update(url=args.base_url, auth=headers.get("Authorization"))
        return lambda unit_, turns: said(answer(something_new=RELANCE))

    monkeypatch.setattr(s1, "model_ask", fake_ask)
    args = argparse.Namespace(out=str(tmp_path / "r.jsonl"), units=str(tmp_path / "units.jsonl"), gold=None,
                              route=str(config), model="swift", base_url=None, env_file=None, env_name=None,
                              now="2026-12-07T04:00:00Z", lane="", max_chars=24000, workers=1, repairs=0, gate=False,
                              gate_url="")
    assert s1.run(args) == 0
    assert seen == {"url": "http://hub:3000/v1", "auth": "Bearer k-test"}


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


def test_a_repair_that_returns_another_decision_is_dropped():
    def triages_again(unit_, turns):
        return said(answer(something_new="Rien de nouveau, je constate la situation.")) if len(turns) == 2 \
            else said(answer("pause", resume_when="la lane hub écrit sur son dashboard"))   # measured: 3 right relances turned pause

    record = s1.triage(unit(), triages_again, NOW, repairs=1)
    assert (record["decision"], record["first_decision"], record["proof_ok"], record["repairs"]) == (
        "relancer", "relancer", False, 1)
    assert record["repair_dropped"] and failed(record["proof"]) == ["ask_closed_form"]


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
        return code, [line for line in capsys.readouterr().out.splitlines()
                      if line.startswith(("delivered", "reading list"))]

    assert s1.run(args) == 0
    code, lines = scored(args.out, str(tmp_path / "gold.jsonl"))
    assert (code, lines) == (0, [
        "delivered (proof held): 2/2, agreement on delivered 2/2 = 100.0% | evidence on the gold passage 2/2",
        "reading list (the draft's form aside): 2/2, agreement 2/2 = 100.0% | evidence on the gold passage 2/2"])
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
