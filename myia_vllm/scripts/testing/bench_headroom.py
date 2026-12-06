#!/usr/bin/env python
"""bench_headroom.py - what a harness of recorded bench passes could gain, before any verifier runs.

Reads passes of the frozen 91-item bench (one JSONL per pass, same items) and compares
them item by item. No model call, no network: the ceiling of every selector is computed
from verdicts that already exist.

  --mode pair (default)  the first pass against each of the others: oracle union (an item
                         counts when at least one member passes - no selector can beat it)
                         and intersection, with the items each member alone gets right.
  --mode self            the passes as samples of one model: items surviving a vote of
                         "at least k passes", the always/never/flaky items.
  --mode gate            the first pass against each of the others, as an agreement gate:
                         byte-identical final answers are accepted without a verifier, the
                         rest escalate. Shows what the gate accepts wrongly and what
                         escalation would recover.

usage: python -I bench_headroom.py [--mode pair|self|gate] LABEL=PASS.jsonl [LABEL=PASS.jsonl ...]
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

SCORED = ("code", "tools", "fr", "qa", "niah")


def load(path):
    """Item verdicts of one pass: id -> record (meta, summary and perf lines dropped)."""
    recs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("id") and rec.get("section") in SCORED:
                recs[rec["id"]] = rec
    return recs


def score(items):
    return sum(rec["ok"] is True for rec in items.values())


def by_section(items):
    out = {}
    for rec in items.values():
        got, seen = out.get(rec["section"], (0, 0))
        out[rec["section"]] = (got + (rec["ok"] is True), seen + 1)
    return out


def truncated(items):
    return sorted(i for i, rec in items.items() if rec.get("finish") == "length")


def pair(items_a, items_b):
    ids = sorted(set(items_a) & set(items_b))
    right = lambda items: {i for i in ids if items[i]["ok"] is True}  # noqa: E731
    right_a, right_b = right(items_a), right(items_b)
    return dict(
        total=len(ids), union=len(right_a | right_b), intersection=len(right_a & right_b),
        only_a=sorted(right_a - right_b), only_b=sorted(right_b - right_a),
        both_fail=sorted(set(ids) - right_a - right_b))


def agreement(items_a, items_b):
    """An agreement gate over two passes: identical final text is accepted, the rest escalates."""
    ids = sorted(set(items_a) & set(items_b))
    text = lambda items, i: (items[i].get("content") or "").strip()  # noqa: E731
    same = {i for i in ids if text(items_a, i) == text(items_b, i)}
    right = {i for i in ids if items_a[i]["ok"] is True or items_b[i]["ok"] is True}
    return dict(total=len(ids), accepted=sorted(same), accepted_wrong=sorted(same - right),
                escalate=sorted(set(ids) - same), escalate_recoverable=sorted(right - same))


def votes(passes):
    """Items common to every pass, with the number of passes that get each one right."""
    ids = sorted(set.intersection(*(set(items) for items in passes)))
    return ids, {i: sum(items[i]["ok"] is True for items in passes) for i in ids}


def line(label, items):
    pretty = " ".join(f"{s} {g}/{n}" for s, (g, n) in sorted(by_section(items).items()))
    return f"PASS {label:<22} {score(items):>2}/{len(items)}  {pretty}  truncated={truncated(items)}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("pair", "self", "gate"), default="pair")
    parser.add_argument("passes", nargs="+", help="LABEL=PASS.jsonl")
    a = parser.parse_args(argv)
    specs = []
    for arg in a.passes:
        label, sep, path = arg.partition("=")
        if not sep:
            parser.error(f"expected LABEL=PASS.jsonl, got {arg}")
        specs.append((label, path))
    if len(specs) < 2:
        parser.error("at least two passes are needed")
    passes = [(label, load(path)) for label, path in specs]
    for label, items in passes[1:]:
        if set(items) != set(passes[0][1]):
            print(f"WARNING {label}: item set differs from {passes[0][0]} ({len(items)} vs {len(passes[0][1])})")
    for label, items in passes:
        print(line(label, items))
    print()
    if a.mode == "self":
        ids, tally = votes([items for _, items in passes])
        n = len(passes)
        print(f"SELF-CONSISTENCY over {n} passes: an item passes with at least k of them")
        for k in range(1, n + 1):
            print(f"  k={k}: {sum(tally[i] >= k for i in ids)}/{len(ids)}")
        never = [i for i in ids if tally[i] == 0]
        flaky = [f"{i}:{tally[i]}" for i in ids if 0 < tally[i] < n]
        print(f"  always pass {sum(tally[i] == n for i in ids)}, never pass {len(never)}: {never}")
        print(f"  flaky ({len(flaky)}): {flaky}")
        return 0
    for (label_a, items_a), (label_b, items_b) in itertools.product(passes[:1], passes[1:]):
        if a.mode == "pair":
            r = pair(items_a, items_b)
            print(f"PAIR {label_a} + {label_b}: union {r['union']}/{r['total']}  intersection {r['intersection']}")
            print(f"     only {label_a}={r['only_a']}  only {label_b}={r['only_b']}  both fail={r['both_fail']}")
        else:
            r = agreement(items_a, items_b)
            print(f"GATE {label_a} + {label_b}: identical {len(r['accepted'])}/{r['total']}, "
                  f"accepted wrongly {r['accepted_wrong']}")
            print(f"     escalate {len(r['escalate'])}, of which one pass is right: "
                  f"{len(r['escalate_recoverable'])} {r['escalate_recoverable']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
