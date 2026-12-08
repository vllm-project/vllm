"""The copy-bench reader builds and parses its answers without a network.

No model, no endpoint: `build_prompt` and `parse_answer` are the parts that decide
what a reader is asked and how its answer is read, so they are the parts pinned.
"""
import importlib.util
import json
from pathlib import Path

PATH = Path(__file__).with_name("copy_bench_reader.py")
spec = importlib.util.spec_from_file_location("copy_bench_reader", PATH)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)

ROW = {
    "id": "org/repo#7",
    "decision": "pause",
    "gold_passage": "C2",
    "passages": [["T", "Titre du fil"], ["B1", "Corps du fil"],
                 ["C1", "Premier commentaire"], ["C2", "Le commentaire qui porte la preuve"]],
}


def test_prompt_carries_the_decision_every_passage_and_the_json_form():
    prompt = reader.build_prompt(ROW)
    assert "org/repo#7" in prompt
    assert "pause" in prompt
    for pid, text in ROW["passages"]:
        assert "[%s] %s" % (pid, text) in prompt
    assert '"passage_id"' in prompt


def test_answer_naming_a_passage():
    assert reader.parse_answer('{"passage_id": "C2"}', "u#1") == {"id": "u#1", "passage_id": "C2"}


def test_answer_in_a_fenced_block_or_behind_prose():
    fenced = 'Voici :\n```json\n{"passage_id": "C2"}\n```\n'
    assert reader.parse_answer(fenced, "u#1")["passage_id"] == "C2"
    prose = 'Le passage est le suivant.\n{"passage_id": "C2"}\nVoilà.'
    assert reader.parse_answer(prose, "u#1")["passage_id"] == "C2"


def test_answer_copying_text():
    answer = reader.parse_answer(json.dumps({"text": "Le commentaire qui porte la preuve"}), "u#1")
    assert answer == {"id": "u#1", "text": "Le commentaire qui porte la preuve"}


def test_no_usable_answer():
    assert reader.parse_answer("", "u#1") is None
    assert reader.parse_answer("Je ne sais pas.", "u#1") is None
    assert reader.parse_answer('{"passage_id": "   "}', "u#1") is None
    assert reader.parse_answer('{"other": 1}', "u#1") is None


def test_window_shows_only_the_last_passages_under_their_ids():
    prompt = reader.build_prompt(ROW, window=2)
    assert "[C1] Premier commentaire" in prompt
    assert "[C2] Le commentaire qui porte la preuve" in prompt
    assert "[T] Titre du fil" not in prompt and "[B1] Corps du fil" not in prompt


def test_without_a_window_every_passage_is_shown():
    assert reader.build_prompt(ROW, window=0) == reader.build_prompt(ROW)


def test_reverse_lists_the_window_newest_first():
    prompt = reader.build_prompt(ROW, window=4, reverse=True)
    order = [prompt.index("[%s]" % pid) for pid in ("T", "B1", "C1", "C2")]
    assert order == sorted(order, reverse=True)
    assert reader.build_prompt(ROW) == reader.build_prompt(ROW, reverse=False)


def test_the_request_carries_the_thinking_switch_and_the_budget():
    off = json.loads(reader.build_body("m", "p", 0.0, False, 600))
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert off["max_tokens"] == 600 and off["temperature"] == 0.0
    on = json.loads(reader.build_body("m", "p", 0.0, True, 4096))
    assert on["chat_template_kwargs"] == {"enable_thinking": True}
    assert on["max_tokens"] == 4096


def test_a_first_broken_object_does_not_hide_the_answer():
    content = '{"broken": \n{"passage_id": "C2"}'
    assert reader.parse_answer(content, "u#1")["passage_id"] == "C2"
