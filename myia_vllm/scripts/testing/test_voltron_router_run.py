"""Tests for voltron_router_run.py -- no network, no key: the facade is never called."""
import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("voltron_router_run", HERE / "voltron_router_run.py")
router = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(router)


@pytest.mark.parametrize("result,expected", [
    ({"answer": "code"}, "code"),
    ({"answer": '{"classe": "tools", "ligne_cle": "Renvoie la somme de a et b."}'}, "tools"),
    ({"answer": '{"class": "fr"}'}, "fr"),
    ({"answer": '{"classe": "NIAH"}'}, "niah"),
    ({"class": "qa"}, "qa"),
    ({"classe": "niah"}, "niah"),
    ({"answer": "je ne sais pas"}, None),
    ({}, None),
    ({"answer": '{"classe": 3}'}, None),
])
def test_answer_class_reads_every_wrapper_the_facade_used(result, expected):
    assert router.answer_class(result) == expected


def test_routing_text_keeps_both_ends_of_a_long_document():
    text = "debut " + ("remplissage " * 3000) + "fin"
    cut = router.routing_text("niah", {"prompt": text})
    assert len(cut) <= router.DATA_MAX
    assert cut.startswith("debut ")
    assert cut.endswith("fin")
    assert "[...]" in cut


def test_routing_text_sends_the_function_name_for_code():
    assert router.routing_text("code", {"name": "f", "doc": "Renvoie 1."}) == "Ecris une fonction Python `f` : Renvoie 1."


def _tsv(tmp_path, rows):
    head = "id\tsection\ta_label\ta_ok\tb_label\tb_ok"
    body = ["\t".join(r) for r in rows]
    path = tmp_path / "items.tsv"
    path.write_text("\n".join([head] + body) + "\n", encoding="utf-8")
    return str(path)


def test_a_confusion_inside_the_same_arm_does_not_move_the_score(tmp_path, capsys):
    tsv = _tsv(tmp_path, [
        ("c01", "code", "mellum", "True", "minicpm5", "False"),
        ("t01", "tools", "minicpm5", "True", "mellum", "False"),
        ("q01", "qa", "minicpm5", "True", "mellum", "False"),
    ])
    results = [
        dict(id="c01", section="code", predicted="code", stage="b", ok=True),
        dict(id="t01", section="tools", predicted="qa", stage="b", ok=True),   # confused, same arm
        dict(id="q01", section="qa", predicted="qa", stage="a", ok=True),
    ]
    code = router.score_all(results, tsv)
    out = capsys.readouterr().out
    assert code == 0
    assert "class accuracy: 2/3 = 66.7%" in out
    assert "(('tools', 'qa'), 1)" in out
    assert "oracle routing (true section): 3/3" in out
    assert "voltron routing:               3/3" in out
    assert "defaulted=0" in out


def test_an_unreadable_class_falls_to_the_default_arm_and_fails_the_run(tmp_path, capsys):
    tsv = _tsv(tmp_path, [("q02", "qa", "minicpm5", "True", "mellum", "False")])
    results = [dict(id="q02", section="qa", predicted=None, stage="c", ok=False)]
    code = router.score_all(results, tsv)
    out = capsys.readouterr().out
    assert code == 1
    assert "voltron routing:               1/1" in out
    assert "defaulted=1" in out
    assert "unparsed / unknown class: 1 ['q02']" in out
