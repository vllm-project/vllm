"""Summarise torch-profiler worker traces of one c1 request.

Usage: python -I prof_c1_analyze.py <trace dir> <generated tokens>
Prints GPU busy fraction over the kernel span, kernel time per token, top kernels,
and runtime launch counts. Stdlib only.
"""

import collections
import glob
import json
import os
import re
import sys

d, ntok = sys.argv[1], int(sys.argv[2])
files = [
    f
    for f in glob.glob(os.path.join(d, "**", "*.json"), recursive=True)
    if "trace" in os.path.basename(f)
]
CATS = [
    ("gguf/quant", re.compile(r"(?i)gguf|dequant|mmvq|mmq|q4_k|q6_k|vec_dot|marlin")),
    ("gemm", re.compile(r"(?i)gemm|cutlass|xmma|cublas|sm80_|sm89_|ampere_")),
    ("attention", re.compile(r"(?i)flash|attn|attention|paged|reshape_and_cache")),
    ("sampling", re.compile(r"(?i)sort|topk|top_k|softmax|argmax|sample|multinomial")),
    ("norm/act", re.compile(r"(?i)rms|norm|silu|act_and_mul|rotary")),
]


def cat_of(name):
    for c, rx in CATS:
        if rx.search(name):
            return c
    return "other"


for f in sorted(files):
    with open(f) as fh:
        ev = json.load(fh).get("traceEvents", [])
    k = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
    rt = collections.Counter(
        e["name"] for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver")
    )
    print(f"== {os.path.relpath(f, d)}  events={len(ev)} kernels={len(k)}")
    if not k:
        print("   no GPU kernel events (API-server/CPU trace)")
        continue
    t0 = min(e["ts"] for e in k)
    t1 = max(e["ts"] + e["dur"] for e in k)
    span = t1 - t0
    busy = sum(e["dur"] for e in k)
    print(
        f"   span={span / 1e3:.1f} ms  kernel_sum={busy / 1e3:.1f} ms  "
        f"busy={100 * busy / span:.1f}%  per_token: span={span / ntok / 1e3:.3f} ms "
        f"kernels={busy / ntok / 1e3:.3f} ms  launches/token={len(k) / ntok:.0f}"
    )
    by_cat = collections.Counter()
    by_name = collections.Counter()
    cnt = collections.Counter()
    for e in k:
        by_cat[cat_of(e["name"])] += e["dur"]
        by_name[e["name"]] += e["dur"]
        cnt[e["name"]] += 1
    for c, t in by_cat.most_common():
        print(f"   cat {c:<11} {t / 1e3:9.1f} ms  {100 * t / busy:5.1f}%")
    for n, t in by_name.most_common(15):
        print(f"   {t / 1e3:8.1f} ms {cnt[n]:6d}x  {100 * t / busy:5.1f}%  {n[:110]}")
    for n in ("cudaGraphLaunch", "cudaLaunchKernel", "cuLaunchKernel",
              "cudaMemcpyAsync", "cudaStreamSynchronize", "cudaEventSynchronize"):
        if rt[n]:
            print(f"   runtime {n}: {rt[n]}")
