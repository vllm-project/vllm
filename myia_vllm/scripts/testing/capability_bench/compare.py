#!/usr/bin/env python3
"""Paired comparison per bench: accuracy, Wilson CI, exact McNemar, truncations.

Usage (from harness/):
  python -I compare.py --a results/swift --b results/inkling --label-a swift --label-b inkling

If only one side exists, prints single-side stats (accuracy, Wilson, trunc).
"""
import argparse
import json
import math
from pathlib import Path

BENCHES = ["mmlu_pro", "ifeval", "lcb", "tools"]


def load(path):
    d = {}
    p = Path(path)
    if not p.exists():
        return d
    for line in open(p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        d[r["id"]] = r
    return d


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b, c):
    """Exact two-sided McNemar = binomial test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided exact p-value
    from math import comb
    p = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def stats_single(records):
    n = len(records)
    k = sum(1 for r in records.values() if r.get("ok"))
    trunc = sum(1 for r in records.values() if r.get("finish_reason") == "length")
    ctoks = sorted(r["completion_tokens"] for r in records.values() if r.get("completion_tokens") is not None)
    med_ctok = ctoks[len(ctoks) // 2] if ctoks else 0
    p, lo, hi = wilson(k, n)
    return {"n": n, "ok": k, "acc": p, "lo": lo, "hi": hi, "trunc": trunc, "med_ctok": med_ctok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default=None)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    args = ap.parse_args()

    for bench in BENCHES:
        a = load(Path(args.a) / f"{bench}.jsonl")
        if not a:
            continue
        sa = stats_single(a)
        print(f"\n=== {bench} ===")
        print(f"{args.label_a}: n={sa['n']} acc={100*sa['acc']:.1f}% "
              f"[{100*sa['lo']:.1f},{100*sa['hi']:.1f}] trunc={sa['trunc']} med_ctok={sa['med_ctok']}")
        if args.b:
            b = load(Path(args.b) / f"{bench}.jsonl")
            if not b:
                print(f"{args.label_b}: not run")
                continue
            sb = stats_single(b)
            print(f"{args.label_b}: n={sb['n']} acc={100*sb['acc']:.1f}% "
                  f"[{100*sb['lo']:.1f},{100*sb['hi']:.1f}] trunc={sb['trunc']} med_ctok={sb['med_ctok']}")
            common = sorted(set(a) & set(b))
            if not common:
                print("  no common ids")
                continue
            only_a = sum(1 for i in common if a[i].get("ok") and not b[i].get("ok"))
            only_b = sum(1 for i in common if b[i].get("ok") and not a[i].get("ok"))
            p = mcnemar_exact(only_a, only_b)
            sig = "SIGNIFICATIF" if p < 0.05 else "ns"
            print(f"  apparié n={len(common)} +{args.label_a}={only_a} +{args.label_b}={only_b} "
                  f"McNemar exact p={p:.4f} {sig}")


if __name__ == "__main__":
    main()
