"""Warm up, then profile exactly one single-stream greedy request (stdlib only)."""

import json
import sys
import time
import urllib.request

BASE = sys.argv[1]
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."


def post(path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def gen(n):
    t0 = time.perf_counter()
    r = json.loads(
        post(
            "/v1/completions",
            {
                "model": "m",
                "prompt": PROMPT,
                "max_tokens": n,
                "temperature": 0,
                "ignore_eos": True,
            },
        )
    )
    dt = time.perf_counter() - t0
    return r["usage"]["completion_tokens"], dt


for _ in range(3):
    print("warmup", *gen(128), flush=True)
post("/start_profile")
n, dt = gen(128)
post("/stop_profile")
print(f"profiled tokens={n} wall={dt:.3f}s tok/s={n / dt:.1f}", flush=True)
n, dt = gen(128)
print(f"after tokens={n} wall={dt:.3f}s tok/s={n / dt:.1f}", flush=True)
