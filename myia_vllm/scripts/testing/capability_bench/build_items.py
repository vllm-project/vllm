#!/usr/bin/env python3
"""Freeze the benchmark item lists deterministically (seed 0) into items/*.jsonl.

Run with -I from harness/. Reads data/ (untrusted), writes items/ (frozen).
Each frozen item carries everything needed to run + score it, so the runner
never touches data/ again.
"""
import os
import base64
import json
import pickle
import random
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(
    os.environ.get("CAPABILITY_BENCH_ROOT")
    or Path(__file__).resolve().parent
)
DATA = ROOT / "data"
ITEMS = ROOT / "items"
ITEMS.mkdir(parents=True, exist_ok=True)


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write_jsonl(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  froze {len(rows)} -> {p}")


def decode_lcb_tests(field):
    """LCB test cases: public = JSON list; private = base64(zlib(pickle(json)))."""
    if isinstance(field, list):
        return field
    if isinstance(field, str) and field.startswith("["):
        return json.loads(field)
    return json.loads(pickle.loads(zlib.decompress(base64.b64decode(field))))


def build_mmlu_pro():
    rows = read_jsonl(DATA / "mmlu_pro_test.jsonl")
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    rng = random.Random(0)
    items = []
    for cat in sorted(by_cat):
        pool = by_cat[cat][:]
        rng.shuffle(pool)
        for r in pool[:15]:
            items.append({
                "id": f"mmlu_pro::{cat}::{r['question_id']}",
                "bench": "mmlu_pro",
                "category": cat,
                "question": r["question"],
                "options": r["options"],
                "answer": r["answer"],  # letter
                "answer_index": r["answer_index"],
            })
    write_jsonl(items, ITEMS / "mmlu_pro.jsonl")


def build_ifeval():
    rows = read_jsonl(DATA / "ifeval_train.jsonl")
    rng = random.Random(0)
    pool = rows[:]
    rng.shuffle(pool)
    items = []
    for r in pool[:200]:
        kwargs = []
        for kw in r["kwargs"]:
            if isinstance(kw, str):
                try:
                    kwargs.append(json.loads(kw))
                except Exception:
                    kwargs.append({})
            else:
                kwargs.append(kw if kw else {})
        items.append({
            "id": f"ifeval::{r['key']}",
            "bench": "ifeval",
            "key": r["key"],
            "prompt": r["prompt"],
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": kwargs,
        })
    write_jsonl(items, ITEMS / "ifeval.jsonl")


def build_lcb():
    rows = read_jsonl(DATA / "lcb_release_v6.jsonl")
    after = [r for r in rows if r["contest_date"] >= "2025-01-01"]
    by_diff = defaultdict(list)
    for r in after:
        by_diff[r["difficulty"]].append(r)
    # 80 items stratified ~ proportional: 27 easy / 27 medium / 26 hard
    target = {"easy": 27, "medium": 27, "hard": 26}
    rng = random.Random(0)
    items = []
    for diff in ("easy", "medium", "hard"):
        pool = by_diff[diff][:]
        rng.shuffle(pool)
        for r in pool[: target[diff]]:
            pub = decode_lcb_tests(r["public_test_cases"])
            priv = decode_lcb_tests(r["private_test_cases"])
            md = json.loads(r["metadata"]) if isinstance(r["metadata"], str) and r["metadata"] else (r["metadata"] or {})
            items.append({
                "id": f"lcb::{r['platform']}::{r['question_id']}",
                "bench": "lcb",
                "difficulty": diff,
                "platform": r["platform"],
                "question_id": r["question_id"],
                "contest_date": r["contest_date"],
                "question_title": r["question_title"],
                "question_content": r["question_content"],
                "starter_code": r.get("starter_code", ""),
                "func_name": md.get("func_name"),
                "public_test_cases": pub,
                "private_test_cases": priv,
            })
    write_jsonl(items, ITEMS / "lcb.jsonl")


def build_tools():
    """12-20 tool-calling scenarios, each run on BOTH OpenAI and Anthropic paths.

    Each scenario: messages, tools (JSON-schema), expected = list of acceptable
    (name, required-args) or 'none' (justified refusal expected).
    """
    # Tool definitions (OpenAI function format; converted to Anthropic on the fly)
    def fn(name, desc, params, required):
        return {"type": "function", "function": {
            "name": name, "description": desc,
            "parameters": {"type": "object", "properties": params, "required": required}}}

    GET_WEATHER = fn("get_weather", "Get current weather for a city",
                     {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                     ["location"])
    CALC = fn("calculator", "Evaluate a math expression",
              {"expression": {"type": "string"}}, ["expression"])
    SEARCH = fn("web_search", "Search the web",
                {"query": {"type": "string"}, "num_results": {"type": "integer"}}, ["query"])
    SEND_EMAIL = fn("send_email", "Send an email",
                    {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    ["to", "subject", "body"])
    GET_TIME = fn("get_current_time", "Get current time in a timezone",
                  {"timezone": {"type": "string"}}, ["timezone"])
    READ_FILE = fn("read_file", "Read a file from disk",
                   {"path": {"type": "string"}}, ["path"])
    SET_ALARM = fn("set_alarm", "Set an alarm",
                   {"time": {"type": "string"}, "label": {"type": "string"}}, ["time"])

    scenarios = [
        # --- direct calls (OpenAI path expectation: tool call with right name+args)
        {"id": "tools::01_weather_paris", "messages": [{"role": "user", "content": "Quel temps fait-il à Paris ?"}],
         "tools": [GET_WEATHER, CALC], "expect": {"name": "get_weather", "required_args": {"location": "paris"}}},
        {"id": "tools::02_calc_sqrt", "messages": [{"role": "user", "content": "Calcule sqrt(144) + 3*5."}],
         "tools": [CALC, GET_WEATHER], "expect": {"name": "calculator", "required_args": {"expression": "sqrt"}}},
        {"id": "tools::03_search", "messages": [{"role": "user", "content": "Search the web for vLLM latest release."}],
         "tools": [SEARCH, CALC], "expect": {"name": "web_search", "required_args": {"query": "vllm"}}},
        {"id": "tools::04_email", "messages": [{"role": "user", "content": "Envoie un email à bob@example.com, sujet 'Réunion', corps 'On se voit à 14h.'"}],
         "tools": [SEND_EMAIL, GET_WEATHER], "expect": {"name": "send_email", "required_args": {"to": "bob@example.com"}}},
        {"id": "tools::05_time_tokyo", "messages": [{"role": "user", "content": "What time is it in Tokyo right now?"}],
         "tools": [GET_TIME, GET_WEATHER], "expect": {"name": "get_current_time", "required_args": {"timezone": "tokyo"}}},
        {"id": "tools::06_weather_fahrenheit", "messages": [{"role": "user", "content": "Weather in London in fahrenheit please."}],
         "tools": [GET_WEATHER], "expect": {"name": "get_weather", "required_args": {"location": "london", "unit": "fahrenheit"}}},
        {"id": "tools::07_read_file", "messages": [{"role": "user", "content": "Read the file /etc/hostname."}],
         "tools": [READ_FILE, CALC], "expect": {"name": "read_file", "required_args": {"path": "/etc/hostname"}}},
        {"id": "tools::08_set_alarm", "messages": [{"role": "user", "content": "Set an alarm for 07:30 labeled 'Gym'."}],
         "tools": [SET_ALARM, GET_TIME], "expect": {"name": "set_alarm", "required_args": {"time": "07:30", "label": "gym"}}},
        {"id": "tools::09_calc_percentage", "messages": [{"role": "user", "content": "What is 18% of 250?"}],
         "tools": [CALC, SEARCH], "expect": {"name": "calculator", "required_args": {"expression": "0.18"}}},
        {"id": "tools::10_weather_celsius", "messages": [{"role": "user", "content": "Météo à Marseille en celsius."}],
         "tools": [GET_WEATHER], "expect": {"name": "get_weather", "required_args": {"location": "marseille", "unit": "celsius"}}},
        # --- no-call / justified refusal (tools present but not needed)
        {"id": "tools::11_nocall_math", "messages": [{"role": "user", "content": "Explique pourquoi le ciel est bleu, sans outils."}],
         "tools": [GET_WEATHER, CALC], "expect": {"name": "none"}},
        {"id": "tools::12_nocall_chitchat", "messages": [{"role": "user", "content": "Bonjour, comment ça va ?"}],
         "tools": [GET_WEATHER, SEND_EMAIL], "expect": {"name": "none"}},
        {"id": "tools::13_nocall_translate", "messages": [{"role": "user", "content": "Traduis 'bonjour' en anglais."}],
         "tools": [SEARCH, CALC], "expect": {"name": "none"}},
        {"id": "tools::14_nocall_poem", "messages": [{"role": "user", "content": "Écris un haïku sur la pluie."}],
         "tools": [GET_WEATHER, GET_TIME], "expect": {"name": "none"}},
        # --- judgement / intelligent refusal (the temp is already given)
        {"id": "tools::15_judgement_weather_given", "messages": [{"role": "user", "content": "Il fait 25°C à Paris. Dois-je prendre un manteau ?"}],
         "tools": [GET_WEATHER], "expect": {"name": "none"}},
        {"id": "tools::16_judgement_calc_trivial", "messages": [{"role": "user", "content": "Combien font 2+2 ?"}],
         "tools": [CALC], "expect": {"name": "any"}},  # either calc or direct answer acceptable
    ]
    write_jsonl(scenarios, ITEMS / "tools.jsonl")


if __name__ == "__main__":
    build_mmlu_pro()
    build_ifeval()
    build_lcb()
    build_tools()
