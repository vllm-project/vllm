#!/usr/bin/env python3
"""Tests du banc « copie » (s1_copy_bench.py) : construction depuis une unité et son or, choix des règles sans
modèle, verdict d'une réponse (exacte, tronquée, fausse, introuvable). SANS modèle et SANS réseau.

Exécution : python -m pytest myia_vllm/scripts/testing/test_s1_copy_bench.py -v
"""
import importlib.util
import json
import os

import pytest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s1_copy_bench.py")
spec = importlib.util.spec_from_file_location("s1_copy_bench", SRC)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

WAIT = "Le harnais attend la fusion de la demande d'ajout avant de pouvoir relancer qui que ce soit. "


def unit():
    """Body in two paragraphs, three comments; the last one has two passages, the first is the longest."""
    return dict(
        id="org/repo#1", title="Titre court", state="open",
        body="Premier paragraphe du corps, assez long pour etre cite.\n\nSecond paragraphe du corps, assez long.",
        comments=[dict(body=WAIT * 2),
                  dict(body=WAIT + "La suite attend une reponse du proprietaire.\n\nSecond passage du second commentaire."),
                  dict(body="Dernier commentaire, premier passage assez long pour etre cite.\n\nDernier passage du fil.")],
        reviews=[])


@pytest.fixture
def frozen(tmp_path):
    """One golded unit, frozen: the bench row and the bench file."""
    units, gold, out = tmp_path / "units.jsonl", tmp_path / "gold.jsonl", tmp_path / "BENCH.jsonl"
    units.write_text(json.dumps(unit(), ensure_ascii=False) + "\n", encoding="utf-8")
    gold.write_text(json.dumps(dict(id="org/repo#1", decision="pause", evidence_quote="La suite attend une reponse"),
                               ensure_ascii=False) + "\n", encoding="utf-8")
    bench.main(["build", "--corpus", "t", str(units), str(gold), "--out", str(out)])
    return bench.s1.read_jsonl(out)[0], out


def test_build_freezes_the_shown_passages_and_the_gold_passage(frozen):
    row, _ = frozen
    assert [pid for pid, _ in row["passages"]] == ["B1", "B2", "C1", "C2", "C2.2", "C3", "C3.2"]
    assert (row["gold_passage"], row["corpus"], row["decision"]) == ("C2", "t", "pause")


def test_each_no_model_rule_picks_its_own_passage(frozen):
    row, _ = frozen
    assert bench.baselines([row])["org/repo#1"] == {
        "last": "C3.2", "last-comment-head": "C3", "body-head": "B1", "longest": "C1"}


def test_a_copied_passage_is_judged_on_its_words(frozen):
    row, _ = frozen
    gold = dict(row["passages"])["C2"]
    assert bench.judge(row, {"passage_id": "C2"}) == "exact"
    assert bench.judge(row, {"passage_id": "C1"}) == "wrong"
    assert bench.judge(row, {"text": "  " + gold.replace(" ", "  ")}) == "exact"
    assert bench.judge(row, {"text": gold[:int(len(gold) * 0.9)]}) == "partial"
    assert bench.judge(row, {"text": gold[:len(gold) // 2]}) == "wrong"
    assert bench.judge(row, {"text": gold + " " + WAIT * 3}) == "wrong"
    assert bench.judge(row, {"text": ""}) == "empty"


def test_a_gold_passage_outside_the_shown_thread_is_unavailable(frozen):
    row, _ = frozen
    assert bench.judge(dict(row, gold_passage="R1"), {"passage_id": "C2"}) == "unavailable"


def test_score_prints_one_table_per_rule_and_per_reader(frozen, tmp_path, capsys):
    _, bench_path = frozen
    answers = tmp_path / "reader.jsonl"
    answers.write_text(json.dumps(dict(id="org/repo#1", passage_id="C1")) + "\n", encoding="utf-8")
    bench.main(["score", "--bench", str(bench_path), "--answers", str(answers)])
    out = capsys.readouterr().out
    assert "baseline last" in out and "baseline longest" in out and "reader reader.jsonl" in out
    assert "answers: 1 naming a passage, 0 copying text" in out
    assert "not exact: org/repo#1:wrong" in out
