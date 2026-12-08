"""Run one reader over the copy bench and write an answers file.

The bench (`s1_copy_bench.py build`) is a frozen list of units: the passages a
thread shows, the gold decision and the passage whose text carries the evidence.
This runner asks a reader, per unit, to copy that passage, and appends one answer
per unit in the form `s1_copy_bench.py score --answers` expects.

    python -I copy_bench_reader.py --bench BENCH.jsonl --out ANSWERS.jsonl \
        [--model NAME] [--base-url URL] [--env-file FILE] [--window N] \
        [--reverse] [--thinking] [--max-tokens N]

The credential is read from `VLLM_API_KEY` in the environment, or from the first
`VLLM_API_KEY=` line of `--env-file`. It is never printed. Thread text is never
printed either: the bench is private in two of its four corpora.

`--window N` shows a reader only the N last passages of each thread, under
their ids from the bench: the task becomes "which of these" instead of "which
of all". `--reverse` lists them newest first, so a choice that follows the
display order can be told from one that follows the content.

`--thinking` lets the model reason before it answers; `--max-tokens`, 600 by
default, is the room it gets for both. An answer the budget cuts short carries
no JSON: it is counted as failed, and its log line carries the `finish_reason`
and the tokens it spent.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

INSTRUCTION = """Tu reçois le fil d'une issue, découpé en passages numérotés, et une décision déjà prise à son sujet.
Recopie le passage qui justifie cette décision. Ne le reformule pas, ne le résume pas.
Réponds par un seul objet JSON : {"id": "<issue>", "passage_id": "<C3>"} ou {"id": "<issue>", "text": "<texte>"}.
"""

def read_key(path=None):
    if path:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip().startswith("VLLM_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    key = os.environ.get("VLLM_API_KEY")
    if key:
        return key
    raise SystemExit("no VLLM_API_KEY in the environment or in --env-file")


def build_prompt(row, window=0, reverse=False):
    passages = row["passages"][-window:] if window > 0 else row["passages"]
    if reverse:
        passages = passages[::-1]
    lines = [INSTRUCTION, "", "Issue : %s" % row["id"],
             "Décision prise : %s" % row["decision"], "", "Passages :"]
    for pid, text in passages:
        lines.append("[%s] %s" % (pid, text))
    lines += ["", "Réponds par un seul objet JSON, rien d'autre."]
    return "\n".join(lines)


def parse_answer(content, unit_id):
    """Take the first JSON object that carries a passage id or a text copy."""
    if not content:
        return None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", content):
        try:
            obj, _ = decoder.raw_decode(content, match.start())
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("passage_id"), str) and obj["passage_id"].strip():
            return {"id": unit_id, "passage_id": obj["passage_id"].strip()}
        if isinstance(obj.get("text"), str) and obj["text"].strip():
            return {"id": unit_id, "text": obj["text"]}
    return None


def build_body(model, prompt, temperature, thinking, max_tokens):
    return json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        # reasoning is on by default on our service and, under a short
        # budget, consumes it all before the answer (measured: empty content)
        "chat_template_kwargs": {"enable_thinking": thinking},
    }).encode("utf-8")


def call(base_url, key, model, prompt, temperature, timeout, thinking=False,
         max_tokens=600):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=build_body(model, prompt, temperature, thinking, max_tokens),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    choice = payload["choices"][0]
    return (choice["message"].get("content") or "", choice.get("finish_reason"),
            payload.get("usage") or {})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="po2026-mellum-awq")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--env-file", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=240.0)
    a = p.parse_args(argv)

    key = read_key(a.env_file)
    rows = [json.loads(line) for line in open(a.bench, encoding="utf-8") if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    done = failed = prompt_tokens = completion_tokens = reasoning_tokens = cut = 0
    started = time.time()
    with open(a.out, "a", encoding="utf-8") as sink:
        for index, row in enumerate(rows, 1):
            t0 = time.time()
            try:
                content, finish, usage = call(a.base_url, key, a.model,
                                      build_prompt(row, a.window, a.reverse),
                                      a.temperature, a.timeout, a.thinking,
                                      a.max_tokens)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                    KeyError) as exc:
                failed += 1
                print("%3d/%d %-32s FAILED %s" % (index, len(rows), row["id"],
                                                  type(exc).__name__), flush=True)
                continue
            answer = parse_answer(content, row["id"])
            if answer is None:
                failed += 1
                cut += usage.get("completion_tokens") or 0
                print("%3d/%d %-32s no-json finish=%s tokens=%s %.0fs"
                      % (index, len(rows), row["id"], finish,
                         usage.get("completion_tokens"), time.time() - t0), flush=True)
                continue
            sink.write(json.dumps(answer, ensure_ascii=False) + "\n")
            sink.flush()
            done += 1
            prompt_tokens += usage.get("prompt_tokens") or 0
            completion_tokens += usage.get("completion_tokens") or 0
            details = usage.get("completion_tokens_details") or {}
            reasoning_tokens += details.get("reasoning_tokens") or 0
            kind = "id" if "passage_id" in answer else "text"
            print("%3d/%d %-32s %-4s %.0fs" % (index, len(rows), row["id"], kind,
                                               time.time() - t0), flush=True)
    print("done=%d failed=%d prompt_tokens=%s completion_tokens=%s minutes=%.1f"
          % (done, failed, prompt_tokens or "?", completion_tokens or "?",
             (time.time() - started) / 60.0)
          + (" reasoning_tokens=%d" % reasoning_tokens if reasoning_tokens else "")
          + (" cut_completion_tokens=%d" % cut if cut else ""))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
