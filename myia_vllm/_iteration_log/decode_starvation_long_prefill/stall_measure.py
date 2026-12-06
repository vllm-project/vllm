"""Decode starvation under long prefills, read from the engine's 10 s logger lines.

stall = Running >= 1 and generation < 5 tok/s.

The logger adds a request's prompt tokens when its prefill COMPLETES, so the prompt
throughput of a sample says nothing about a chunked prefill still in flight (40 s at
0 tok/s, then one 9,166 tok/s burst).  Stalls are therefore attributed by what the KV
cache did over the sample: it grows by 1-3 % per 10 s while a long prefill is computed.

Usage: python stall_measure.py <engine.log>   (docker logs --tail 5000 <engine> > engine.log)
"""
import re
import statistics
import sys

RE = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) .*Avg prompt throughput: ([\d.]+) tokens/s, "
    r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, "
    r"(?:Deferred: (\d+) reqs, )?GPU KV cache usage: ([\d.]+)%"
)
KV_TOKENS = 793_516  # GPU KV capacity of the served profile, tokens


def main(path: str) -> None:
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = RE.search(line)
        if m:
            t, p, g, r, w, d, kv = m.groups()
            rows.append((t, float(p), float(g), int(r), int(w), int(d or 0), float(kv)))
    busy = [x for x in rows if x[3] >= 1]
    stalls = [x for x in busy if x[2] < 5]
    print(f"samples={len(rows)} {rows[0][0]} -> {rows[-1][0]}; busy={len(busy)} "
          f"stall={len(stalls)} ({100 * len(stalls) / len(busy):.1f}%)")

    cause = {"prefill in flight": 0, "deferred KV load": 0, "neither": 0}
    per_stream = []
    for prev, cur in zip(rows, rows[1:]):
        _, p, g, r, _, d, kv = cur
        dkv = kv - prev[6]
        if r >= 1 and g < 5:
            if d > 0:
                cause["deferred KV load"] += 1
            elif dkv >= 0.5 or p >= 1000:
                cause["prefill in flight"] += 1
            else:
                cause["neither"] += 1
        if r >= 2 and d == 0 and dkv >= 0.5:
            per_stream.append(g / (r - 1))  # one running request is the prefill itself
    print("stall attribution:", cause)

    best = cur_run = 0
    start = best_start = None
    for t, _, g, r, *_ in rows:
        if r >= 1 and g < 5:
            cur_run += 1
            start = start or t
            if cur_run > best:
                best, best_start = cur_run, start
        else:
            cur_run, start = 0, None
    print(f"longest stall run: ~{best * 10} s from {best_start}")

    q = sorted(per_stream)
    print(f"decode tok/s per stream while a prefill is in flight (n={len(q)}): "
          f"p25 {q[len(q) // 4]:.2f} median {statistics.median(q):.2f} p75 {q[3 * len(q) // 4]:.2f}")
    print(f"waiting>0 samples={sum(1 for x in rows if x[4] > 0)}; "
          f"max KV {max(x[6] for x in rows):.1f}% of {KV_TOKENS:,} tokens")


if __name__ == "__main__":
    main(sys.argv[1])
