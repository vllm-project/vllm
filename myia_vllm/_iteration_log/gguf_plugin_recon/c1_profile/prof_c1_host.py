"""Host-side split of one profiled c1 request: CUDA sync waits vs the rest (stdlib)."""
import collections, glob, json, os, sys
d = sys.argv[1]
f = [p for p in glob.glob(os.path.join(d, "rank0.*.pt.trace.json"))][0]
ev = json.load(open(f))["traceEvents"]
k = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
t0 = min(e["ts"] for e in k); t1 = max(e["ts"] + e["dur"] for e in k); span = t1 - t0
rt = collections.defaultdict(float); n = collections.Counter()
for e in ev:
    if e.get("cat") in ("cuda_runtime", "cuda_driver") and "dur" in e and t0 <= e["ts"] <= t1:
        rt[e["name"]] += e["dur"]; n[e["name"]] += 1
print(f"span {span/1e3:.1f} ms")
for name, t in sorted(rt.items(), key=lambda x: -x[1])[:8]:
    print(f"  {name:<28} {t/1e3:8.1f} ms  {n[name]:6d}x  {100*t/span:5.1f}% of span")
# per-step: graph launches mark decode steps; GPU work per step vs step period
gl = sorted(e["ts"] for e in ev if e.get("name") == "cudaGraphLaunch" and t0 - 1e5 <= e["ts"] <= t1)
if len(gl) > 2:
    per = [(b - a) / 1e3 for a, b in zip(gl, gl[1:])]
    per.sort(); m = per[len(per)//2]
    print(f"  graph launches {len(gl)}, median gap between launches {m:.2f} ms")
top = collections.Counter()
for e in ev:
    if e.get("cat") in ("cpu_op", "user_annotation", "python_function") and "dur" in e and t0 <= e["ts"] <= t1:
        top[e["name"][:70]] += e["dur"]
print("  top host ops (inclusive, may nest):")
for name, t in top.most_common(10):
    print(f"    {t/1e3:8.1f} ms  {name}")
