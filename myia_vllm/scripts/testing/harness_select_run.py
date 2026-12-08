#!/usr/bin/env python
"""harness_select_run.py - measure a two-producer, one-verifier montage on a frozen bench.

Two models (the producers) have already answered the 91-item bench; their passes are on
disk. A third, larger model (the verifier) sees each task with the two candidate final
answers and either picks one or answers itself. The outcome is scored with the bench's
own oracle, so no label is ever shown to the verifier.

Three steps, three artefacts:

  plan    pair two passes, split the items into strata (both pass, only A, only B,
          neither), assign the candidates to A/B at random per item (position and
          model identity are blurred), and write PLAN.json. No network call.
  run     one verifier call per planned item, after a capacity gate before each call.
          Append-only RUN.jsonl, resumable: an item already in the file is not re-sent.
  report  per-stratum outcome and the montage score against each producer alone; on the
          covered items (those the plan sends to the verifier), two more readings: full
          verification, and the agreement gate (identical answers accepted without a call).

usage:
  python -I harness_select_run.py plan --bench BENCH.py --a LABEL=PASS.jsonl --b LABEL=PASS.jsonl --out PLAN.json
                                      [--sample-both-pass N] [--only STRATA] [--swap] [--seed S]
  python -I harness_select_run.py run --plan PLAN.json --out RUN.jsonl --model M --key-config CONFIG.json
                                      [--gate-url URL] [--gate-tries N] [--gate-wait S] [--max-tokens N] [--limit N]
  python -I harness_select_run.py report --plan PLAN.json --run RUN.jsonl

The key is read in-process from the model entry of --key-config (sk-agent config: the
seat's own route to the model) and never printed, logged or written.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SCORED = ("code", "tools", "fr", "qa", "niah")
# Coordinator's rule for verifier calls on the shared engine: prompts under 8K tokens.
TOKEN_CEILING = 7500
STRATA = ("both_pass", "a_only", "b_only", "both_fail")
# ai-01's engine, published on the LAN; a seat that hosts it uses its own loopback.
DEFAULT_GATE_URL = os.environ.get("SWIFT_GATE_URL", "http://192.168.0.47:5002/metrics")
GATE_SCRIPT = Path(__file__).resolve().parents[1] / "adoption" / "swift_capacity_gate.py"
CALL_TIMEOUT = 600
SYSTEM = (
    "You are the verifier of a two-candidate harness. You get a task and the final answers "
    "that two different models produced for it, labelled A and B. Judge each answer on its "
    'own merits: correctness first, then every explicit constraint of the task (language, '
    'length, format, "answer only with"). Do not favour an answer for being longer or more '
    "confident.\n"
    "- If both answers are acceptable, return the letter of the one that follows the "
    "constraints most exactly.\n"
    "- If exactly one is acceptable, return its letter.\n"
    "- If neither is acceptable, return NEITHER and give your own answer to the task, in "
    "exactly the format the task asks for.\n"
    "Reply with exactly one line `CHOICE: A`, `CHOICE: B` or `CHOICE: NEITHER`; after "
    "NEITHER only, add one line `ANSWER:` followed by your answer."
)
CHOICE = re.compile(r"CHOICE\s*:\s*\**\s*(A|B|NEITHER)\b", re.I)
ANSWER = re.compile(r"ANSWER\s*:\s*(.*)", re.S)
PLACEHOLDER = ("YOUR_", "${")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bench(path):
    """Import the frozen bench as a module: its items (the tasks) and its oracles are reused verbatim."""
    spec = importlib.util.spec_from_file_location("frozen_bench", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    bench.QA_ITEMS = [dict(id=row[0], q=row[1], check=row[2]) for row in bench.QA_ITEMS]
    return bench


def load_pass(path):
    """Item records of one bench pass; meta and summary lines are dropped."""
    recs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("id") and rec.get("section") in SCORED:
                recs[rec["id"]] = rec
    return recs


def task_of(bench, section, item_id):
    """The task exactly as the producer saw it: (task, item, tool schemas or None)."""
    items = {"code": bench.CODE, "tools": bench.TOOLS_ITEMS, "fr": bench.FR_ITEMS,
             "qa": bench.QA_ITEMS, "niah": bench.NIAH_ITEMS}[section]
    item = next(i for i in items if i["id"] == item_id)
    if section == "code":
        # Mirrors the prompt built by the bench's code_run(); the bench is frozen by sha256.
        prompt = ('Écris une fonction Python `%s`. %s\n\nExemples :\n```\n%s\n```\n\n'
                  'Réponds uniquement avec le code de la fonction, sans exemple ni texte, '
                  'dans un seul bloc ```python.' % (item["name"], item["doc"], item["examples"]))
        return prompt, item, None
    if section == "tools":
        return item["q"], item, [bench.TOOLS[k] for k in item["t"]]
    return item["q"] if "q" in item else item["prompt"], item, None


def own_score(bench, section, item, answer):
    """Score the verifier's own answer with the bench's oracle. A tool item is scored on the
    final text alone: an answer without the calls cannot pass a check that requires them."""
    if section == "code":
        return bench.run_tests(bench.extract_code(answer, item["name"]), item["tests"])
    verdict = item["check"]([], answer) if section == "tools" else item["check"](answer)
    return verdict if isinstance(verdict, tuple) else (verdict, "ok" if verdict else "mismatch")


def transcript(rec, bench):
    lines = []
    for name, args in rec.get("calls") or []:
        lines.append("- %s(%s) -> %s" % (name, json.dumps(args, ensure_ascii=False),
                                         json.dumps(bench.simulate(name, args), ensure_ascii=False)))
    return lines


def cmd_plan(a):
    bench = load_bench(a.bench)
    a_label, _, a_path = a.a.partition("=")
    b_label, _, b_path = a.b.partition("=")
    if not a_path or not b_path:
        raise SystemExit("--a and --b take LABEL=PATH")
    only = {s for s in a.only.split(",") if s}
    if only - set(STRATA):
        raise SystemExit("unknown stratum in --only: %s" % sorted(only - set(STRATA)))
    pass_a, pass_b = load_pass(a_path), load_pass(b_path)
    if set(pass_a) != set(pass_b):
        raise SystemExit("the two passes do not cover the same items")
    rng = random.Random(a.seed)
    rows, tokens = [], {"a": max(r.get("prompt_tokens") or 0 for r in pass_a.values()),
                        "b": max(r.get("prompt_tokens") or 0 for r in pass_b.values())}
    for item_id in sorted(pass_a):
        ra, rb = pass_a[item_id], pass_b[item_id]
        pa, pb = ra["ok"] is True, rb["ok"] is True
        stratum = "both_pass" if pa and pb else "a_only" if pa else "b_only" if pb else "both_fail"
        row = dict(id=item_id, section=ra["section"], stratum=stratum)
        task, _, tools = task_of(bench, ra["section"], item_id)
        drawn = rng.random() < 0.5
        first, second = (rb, ra) if drawn != a.swap else (ra, rb)  # --swap: same draw, the other order
        row["candidates"] = {
            "a": dict(label=a_label if first is ra else b_label, ok=first["ok"] is True,
                      content=first.get("content") or "", calls=transcript(first, bench)),
            "b": dict(label=a_label if second is ra else b_label, ok=second["ok"] is True,
                      content=second.get("content") or "", calls=transcript(second, bench)),
        }
        row.update(task=task, tools=tools)
        estimate = max(ra.get("prompt_tokens") or 0, rb.get("prompt_tokens") or 0) \
            + sum(len(c["content"]) + sum(len(l) for l in c["calls"]) for c in row["candidates"].values()) // 3 + 600
        row["prompt_tokens_est"] = estimate
        if estimate > TOKEN_CEILING:
            row["excluded"] = "prompt about %d tokens, over the %d ceiling" % (estimate, TOKEN_CEILING)
        if only and stratum not in only and not row.get("excluded"):
            row["excluded"] = "stratum not selected"
        rows.append(row)
    both = [r for r in rows if r["stratum"] == "both_pass" and not r.get("excluded")]
    if a.sample_both_pass:
        for row in rng.sample(both, max(0, len(both) - a.sample_both_pass)):
            row["excluded"] = "both_pass, not in the sample"
    plan = dict(plan=True, bench=str(Path(a.bench).resolve()), bench_sha256=sha256(a.bench),
                passes={"a": a_path, "b": b_path}, labels={"a": a_label, "b": b_label},
                seed=a.seed, max_prompt_tokens=tokens, items=rows)
    Path(a.out).write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {s: [sum(1 for r in rows if r["stratum"] == s), sum(1 for r in rows if r["stratum"] == s and not r.get("excluded"))]
              for s in STRATA}
    print(json.dumps(dict(items=len(rows), strata=counts,
                          verifier_calls=sum(1 for r in rows if not r.get("excluded")),
                          bench_sha256=plan["bench_sha256"][:12]), ensure_ascii=False))


def user_prompt(row):
    blocks = []
    for side in ("a", "b"):
        cand = row["candidates"][side]
        text = "Tool calls (in order, with the tool's reply):\n" + ("\n".join(cand["calls"]) or "none") \
            if row["tools"] else ""
        blocks.append("## Candidate %s\n%s%sFinal answer:\n%s" % (side.upper(), text, "\n" if text else "", cand["content"]))
    tools = "\n## Tools the candidates could call\n" + json.dumps(row["tools"], ensure_ascii=False) if row["tools"] else ""
    return "## Task\n%s\n%s\n\n%s\n\n%s\n\nWhich candidate answers the task?" % (row["task"], tools, blocks[0], blocks[1])


def resolve_route(config_path, model):
    """base_url and key of the seat's route to `model`, from the model entry of the sk-agent config."""
    entries = json.loads(Path(config_path).read_text(encoding="utf-8")).get("models", [])
    if isinstance(entries, dict):
        entries = [dict(value, id=key) if isinstance(value, dict) else {"id": key} for key, value in entries.items()]
    matches = [entry for entry in entries if model in (entry.get("id"), entry.get("model_id"))]
    matches.sort(key=lambda entry: entry.get("id") != model)  # stable: an entry named exactly `model` comes first
    for entry in matches:
        key = entry.get("api_key") or os.environ.get(entry.get("api_key_env") or "", "")
        if key and not any(mark in key for mark in PLACEHOLDER):
            return entry["base_url"], key
    raise SystemExit("no usable route to %s in %s (unknown model, or placeholder or missing key)" % (model, config_path))


def gate(url, tries, wait_s):
    """Capacity verdict of the engine before a call; waits while it is red, returns the last reading."""
    env = dict(os.environ, SWIFT_GATE_URL=url)
    for attempt in range(tries):
        proc = subprocess.run([sys.executable, str(GATE_SCRIPT)], capture_output=True, text=True, env=env)
        line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("{")), "{}")
        try:
            out = json.loads(line)
        except ValueError:
            out = {"verdict": "unknown", "error": proc.stderr.strip()[-200:]}
        out["exit"] = proc.returncode
        if out.get("verdict") != "red":
            return out
        print("GATE red (%d/%d): waiting %ds" % (attempt + 1, tries, wait_s), flush=True)
        time.sleep(wait_s)
    return out


def post(url, key, body):
    headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
    req = urllib.request.Request(url, json.dumps(body, ensure_ascii=False).encode("utf-8"), headers)
    with urllib.request.urlopen(req, timeout=CALL_TIMEOUT) as response:
        return json.load(response)


def parse_choice(content):
    match = CHOICE.search(content or "")
    if not match:
        return None, None
    answer = re.search(ANSWER, content or "") if match.group(1).upper() == "NEITHER" else None
    return match.group(1).upper(), answer.group(1).strip() if answer else None


def judge(bench, row, choice, answer):
    """Outcome of the montage on one item, scored with the bench's oracle."""
    if choice in ("A", "B"):
        cand = row["candidates"][choice.lower()]
        picked = "picked %s (%s)" % (cand["label"], "right" if cand["ok"] else "wrong")
        return cand["ok"], picked
    if choice == "NEITHER" and answer:
        ok, detail = own_score(bench, row["section"], task_of(bench, row["section"], row["id"])[1], answer)
        return bool(ok), "own answer: %s" % detail
    return False, "unusable reply (%s)" % ("NEITHER without answer" if choice else "no CHOICE line")


def cmd_run(a):
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    bench = load_bench(plan["bench"])
    if sha256(plan["bench"]) != plan["bench_sha256"]:
        raise SystemExit("the bench changed since the plan was written")
    base_url, key = resolve_route(a.key_config, a.model)
    out = Path(a.out)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    if not out.exists():
        out.write_text("", encoding="utf-8")
    items = [r for r in plan["items"] if not r.get("excluded") and r["id"] not in done]
    sent = 0
    with out.open("a", encoding="utf-8") as fh:
        for row in items[:a.limit] if a.limit else items:
            reading = gate(a.gate_url, a.gate_tries, a.gate_wait)
            if reading.get("verdict") == "red":
                print("STOP: engine still red after %d readings; %d items left (resumable)" % (a.gate_tries, len(items) - sent))
                break
            body = dict(model=a.model, seed=plan["seed"], temperature=0.0, max_tokens=a.max_tokens,
                        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(row)}])
            start = time.monotonic()
            rec = dict(id=row["id"], section=row["section"], stratum=row["stratum"], gate=reading.get("verdict"))
            try:
                response = post(base_url.rstrip("/") + "/chat/completions", key, body)
            except urllib.error.HTTPError as exc:
                rec.update(ok=False, detail="HTTP %s" % exc.code, error=exc.read().decode("utf-8", "replace")[:300])
            except (urllib.error.URLError, OSError, ValueError) as exc:
                rec.update(ok=False, detail="call failed", error=type(exc).__name__)
            else:
                message = response["choices"][0]["message"]
                choice, answer = parse_choice(message.get("content"))
                ok, detail = judge(bench, row, choice, answer)
                rec.update(ok=ok, detail=detail, choice=choice, finish=response["choices"][0]["finish_reason"],
                           content=(message.get("content") or "")[:1500],
                           reasoning_chars=len(message.get("reasoning") or message.get("reasoning_content") or ""),
                           prompt_tokens=response["usage"]["prompt_tokens"],
                           completion_tokens=response["usage"]["completion_tokens"])
            rec["seconds"] = round(time.monotonic() - start, 2)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            sent += 1
            print(row["id"], row["section"], row["stratum"], rec.get("choice"), rec["ok"], rec["detail"],
                  rec.get("prompt_tokens"), rec.get("completion_tokens"), rec["seconds"], flush=True)


def cmd_report(a):
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    runs = [json.loads(l) for l in Path(a.run).read_text(encoding="utf-8").splitlines() if l.strip()]
    items = {r["id"]: r for r in plan["items"]}
    labels = plan["labels"]

    def producer_passes(label, rows):
        return sum(any(c["ok"] for c in r["candidates"].values() if c["label"] == label) for r in rows)

    union = sum(r["candidates"]["a"]["ok"] or r["candidates"]["b"]["ok"] for r in items.values())
    print("producer alone: %s=%d  %s=%d  oracle union=%d  items=%d" % (
        labels["a"], producer_passes(labels["a"], items.values()), labels["b"],
        producer_passes(labels["b"], items.values()), union, len(items)))
    for stratum in STRATA:
        rows = [r for r in runs if r["stratum"] == stratum]
        if rows:
            outcomes = {}
            for r in rows:
                outcomes.setdefault("%s -> %s" % (r.get("choice"), "pass" if r["ok"] else "fail"), []).append(r["id"])
            print("%-10s %d items, %d pass: %s" % (stratum, len(rows), sum(r["ok"] is True for r in rows),
                  json.dumps(outcomes, ensure_ascii=False)))
    # An item with no verifier call (over the token ceiling, or not sampled) is served by producer A alone.
    unverified = [r for r in items.values() if r.get("excluded")]
    montage = sum(r["ok"] is True for r in runs) + producer_passes(labels["a"], unverified)
    print("montage: %d/%d with %d verifier calls (%d items served by %s alone)"
          % (montage, len(items), len(runs), len(unverified), labels["a"]))
    print("verifier tokens: prompt %d, completion %d; wall %.1f min" % (
        sum(r.get("prompt_tokens") or 0 for r in runs), sum(r.get("completion_tokens") or 0 for r in runs),
        sum(r["seconds"] for r in runs) / 60))
    # Two readings on the covered items, the only set the verifier was asked about.
    verified = {run["id"]: run for run in runs}

    def verifier_ok(row):
        return verified.get(row["id"], {}).get("ok") is True

    covered = [r for r in items.values() if not r.get("excluded")]
    same = {r["id"] for r in covered if all(r["candidates"]["a"][k] == r["candidates"]["b"][k]
                                            for k in ("content", "calls"))}
    uncalled = sorted(r["id"] for r in covered if r["id"] not in verified)
    full = sum(verifier_ok(r) for r in covered)
    gate = sum(r["candidates"]["a"]["ok"] is True for r in covered if r["id"] in same) + sum(
        verifier_ok(r) for r in covered if r["id"] not in same)
    print("covered: %d items, %d without a verifier call %s" % (len(covered), len(uncalled), uncalled))
    print("full verification: %d/%d" % (full, len(covered)))
    print("agreement gate: %d/%d with %d calls (%d identical answers accepted, %d of them wrong)" % (
        gate, len(covered), len(covered) - len(same), len(same),
        sum(r["candidates"]["a"]["ok"] is not True for r in covered if r["id"] in same)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--bench", required=True)
    p.add_argument("--a", required=True, help="LABEL=PASS.jsonl")
    p.add_argument("--b", required=True, help="LABEL=PASS.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--sample-both-pass", type=int, default=0, help="verify only N random items of the both_pass stratum (0 = all)")
    p.add_argument("--only", default="", help="verify only these strata (comma-separated); empty = all")
    p.add_argument("--swap", action="store_true", help="same draw, the two candidates in the other order")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, help="model entry of --key-config")
    p.add_argument("--key-config", required=True)
    p.add_argument("--gate-url", default=DEFAULT_GATE_URL)
    p.add_argument("--gate-tries", type=int, default=5)
    p.add_argument("--gate-wait", type=int, default=120)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N planned items")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--plan", required=True)
    p.add_argument("--run", required=True)
    p.set_defaults(fn=cmd_report)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
