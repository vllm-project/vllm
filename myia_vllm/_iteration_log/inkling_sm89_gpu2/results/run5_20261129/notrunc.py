"""Truncation-free reading of the paired bench (both models), 2026-11-29.

Strict reading = compare.py (length-truncated counts as wrong).
This adds: (1) pairs where NEITHER side was truncated, with exact McNemar;
(2) each side on its own non-truncated items; (3) LCB by difficulty;
(4) median latency and completion tokens.
"""
import json
import sys
from math import comb
from pathlib import Path

R = Path(sys.argv[1])
BENCHES = ["mmlu_pro", "ifeval", "lcb", "tools"]


def load(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        d[r["id"]] = r
    return d


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2)


def trunc(r):
    return r.get("finish_reason") == "length"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


for b in BENCHES:
    s = load(R / "swift" / f"{b}.jsonl")
    i = load(R / "inkling" / f"{b}.jsonl")
    ids = sorted(set(s) & set(i))
    both = [k for k in ids if not trunc(s[k]) and not trunc(i[k])]
    ps = sum(1 for k in both if s[k].get("ok") and not i[k].get("ok"))
    pi = sum(1 for k in both if i[k].get("ok") and not s[k].get("ok"))
    ks = sum(1 for k in both if s[k].get("ok"))
    ki = sum(1 for k in both if i[k].get("ok"))
    print(f"=== {b} (paired n={len(ids)})")
    if both:
        print(f"  neither truncated n={len(both)}: swift {ks}/{len(both)} = {100*ks/len(both):.1f}% "
              f"| inkling {ki}/{len(both)} = {100*ki/len(both):.1f}% | +swift={ps} +inkling={pi} "
              f"McNemar p={mcn(ps, pi):.4f}")
    for lab, d in (("swift", s), ("inkling", i)):
        nt = [k for k in ids if not trunc(d[k])]
        ok = sum(1 for k in nt if d[k].get("ok"))
        lat = med(d[k].get("latency_s") for k in ids)
        ct = med(d[k].get("completion_tokens") for k in ids)
        print(f"  {lab}: own non-truncated {ok}/{len(nt)} = {100*ok/max(1,len(nt)):.1f}% "
              f"| trunc={len(ids)-len(nt)} | med latency {lat} s | med ctok {ct}")
    if b == "lcb":
        for lab, d in (("swift", s), ("inkling", i)):
            by = {}
            for k in ids:
                diff = d[k].get("difficulty") or "?"
                t = by.setdefault(diff, [0, 0, 0])
                t[0] += 1
                t[1] += 1 if d[k].get("ok") else 0
                t[2] += 1 if trunc(d[k]) else 0
            print(f"  {lab} by difficulty (n/ok/trunc): " +
                  ", ".join(f"{k} {v[0]}/{v[1]}/{v[2]}" for k, v in sorted(by.items())))
