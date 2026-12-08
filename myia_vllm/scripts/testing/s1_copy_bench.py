#!/usr/bin/env python
"""s1_copy_bench.py - the golded S1 corpora as a "copy" bench, with its no-model baselines.

The S1 harness cuts a thread into passages with an id (T, B1, C4, C4.2, R1). Every golded unit
carries one quote, written blind, that grounds its decision. This freezes, per unit, the passages
the harness shows and the passage that carries the quote. Any reader - a model or a rule - is
then asked to return that passage's text, and is scored without a model.

  build   UNITS.jsonl + GOLD.jsonl -> BENCH.jsonl (one row per golded unit; a corpus may be
          given several times under the same NAME, its gold rows are read from each file)
  score   the baselines over BENCH.jsonl; with --answers, one table per reader answer file

The baselines use no model; they are the "always copy the line" of this bench:
  last                the last passage shown (the end of a thread decides)
  last-comment-head   the first passage of the last comment
  body-head           the first passage of the body
  longest             the longest passage shown
A random pick averages 1 / (passages shown).

A reader answers one JSON object per line: {"id": ..., "passage_id": "C4"} or {"id": ..., "text": ...}.
  exact        the passage is named, or its text is copied word for word (whitespace and typography folded)
  partial      a near-complete copy: one contiguous block covers at least 80 % of the gold
               passage and 80 % of the answer (a truncated, padded or re-spaced copy)
  wrong / empty   another passage, or nothing
  unavailable  the gold passage is not in what the harness shows: no reader could find it

usage:
  python -I s1_copy_bench.py build --corpus NAME UNITS.jsonl GOLD.jsonl [--corpus ...] --out BENCH.jsonl
  python -I s1_copy_bench.py score --bench BENCH.jsonl [--answers READER.jsonl ...]
"""
import argparse
import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("s1_stagnation", Path(__file__).with_name("s1_stagnation.py"))
s1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s1)

BASELINES = ("last", "last-comment-head", "body-head", "longest")
VERDICTS = ("exact", "partial", "wrong", "empty", "unavailable")


def baselines(rows):
    """The passage each no-model rule picks, per unit id."""
    picks = {}
    for row in rows:
        ids = list(dict(row["passages"]))
        comments = [int(pid[1:].split(".")[0]) for pid in ids if pid[0] == "C"]
        picks[row["id"]] = {
            "last": ids[-1] if ids else None,
            "last-comment-head": "C%d" % max(comments) if comments else None,
            "body-head": next((pid for pid in ids if pid[0] == "B"), None),
            "longest": max(ids, key=lambda pid: len(s1.norm(dict(row["passages"])[pid]))) if ids else None,
        }
    return picks


def judge(row, answer):
    """One reader answer against one unit."""
    gold = dict(row["passages"]).get(row["gold_passage"])
    if gold is None:
        return "unavailable"
    if answer.get("passage_id"):
        return "exact" if answer["passage_id"] == row["gold_passage"] else "wrong"
    said, gold = s1.norm(answer.get("text") or ""), s1.norm(gold)
    if not said:
        return "empty"
    if said == gold:
        return "exact"
    block = difflib.SequenceMatcher(None, said, gold, autojunk=False).find_longest_match(
        0, len(said), 0, len(gold)).size
    if block >= 0.8 * len(gold) and block >= 0.8 * len(said):
        return "partial"
    return "wrong"


def table(title, counts):
    """One line per decision class, then the total; `counts[decision][verdict]` is a number."""
    print(title)
    for decision in sorted(counts) + ["all"]:
        lines = list(counts.values()) if decision == "all" else [counts[decision]]
        verdicts = {v: sum(line.get(v, 0) for line in lines) for v in VERDICTS}
        print("  %-9s exact %d  partial %d  wrong %d  unavailable %d  of %d" % (
            decision, verdicts["exact"], verdicts["partial"], verdicts["wrong"] + verdicts["empty"],
            verdicts["unavailable"], sum(verdicts.values())))


def cmd_build(a):
    rows = []
    for corpus in a.corpus:
        name, units_path, gold_path = corpus
        gold = {g["id"]: g for g in s1.read_jsonl(gold_path)}
        before = len(rows)
        for unit in s1.read_jsonl(units_path):
            if unit["id"] in gold:
                passages = s1.shown(unit, a.room)
                rows.append(dict(
                    id=unit["id"], corpus=name, decision=gold[unit["id"]]["decision"],
                    gold_passage=s1.gold_passage(unit, gold[unit["id"]].get("evidence_quote")),
                    quote=gold[unit["id"]].get("evidence_quote") or "", passages=passages))
        mine = rows[before:]
        print("%s: %d units, gold passage shown in %d, %d passages shown on average" % (
            name, len(mine), sum(r["gold_passage"] in dict(r["passages"]) for r in mine),
            sum(len(r["passages"]) for r in mine) // max(1, len(mine))))
    s1.write_jsonl(a.out, rows)
    print(json.dumps(dict(units=len(rows), bytes=Path(a.out).stat().st_size,
                          sha256=hashlib.sha256(Path(a.out).read_bytes()).hexdigest()[:16])))


def cmd_score(a):
    rows = s1.read_jsonl(a.bench)
    picks = baselines(rows)
    print("units: %d, gold passage shown in %d" % (
        len(rows), sum(r["gold_passage"] in dict(r["passages"]) for r in rows)))
    for rule in BASELINES:
        counts = {}
        for row in rows:
            verdict = judge(row, {"passage_id": picks[row["id"]][rule]})
            counts.setdefault(row["decision"], {}).setdefault(verdict, 0)
            counts[row["decision"]][verdict] += 1
        table("baseline %s" % rule, counts)
    print("baseline random: %.1f %% on average (1 / passages shown)" % (
        100 * sum(1 / max(1, len(r["passages"])) for r in rows) / max(1, len(rows))))
    for path in a.answers:
        answers = {ans["id"]: ans for ans in s1.read_jsonl(path)}
        counts, missed = {}, []
        for row in rows:
            verdict = judge(row, answers[row["id"]]) if row["id"] in answers else "empty"
            counts.setdefault(row["decision"], {}).setdefault(verdict, 0)
            counts[row["decision"]][verdict] += 1
            if verdict != "exact":
                missed.append("%s:%s" % (row["id"], verdict))
        table("reader %s" % Path(path).name, counts)
        print("  answers: %d naming a passage, %d copying text" % (
            sum(bool(ans.get("passage_id")) for ans in answers.values()),
            sum(not ans.get("passage_id") for ans in answers.values())))
        print("  not exact: %s" % " ".join(missed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--corpus", nargs=3, action="append", required=True, metavar=("NAME", "UNITS", "GOLD"))
    p.add_argument("--room", type=int, default=24000, help="characters of thread shown, as in the S1 prompt")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("score")
    p.add_argument("--bench", required=True)
    p.add_argument("--answers", action="append", default=[])
    p.set_defaults(fn=cmd_score)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
