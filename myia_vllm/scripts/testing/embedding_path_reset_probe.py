#!/usr/bin/env python3
"""Counts, per path, the requests that die at the ~30 s wall in front of the embeddings relay
(jsboige/vllm#681).

A seat that does not host the service sees two of the three paths: the LAN route
(192.168.0.46:8004) and the public route (embeddings.myia.io). The loopback route is the
hosting seat's own. Every request opens a fresh connection: the wall is met before the relay
handler, so one connection is one trial. The GET probes are keyless (a sound path answers 401
in under 100 ms). The POST probes carry the service key, read from --post-env and sent in a
header; it is never written.

  python -I embedding_path_reset_probe.py --pairs 60
  python -I embedding_path_reset_probe.py --pairs 60 --post-env <env-file> --out probes.jsonl

Exit 0 when every request was served, 1 when one hit the wall or failed.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LAN, PUBLIC = "http://192.168.0.46:8004", "https://embeddings.myia.io"
WALL = 20.0            # served-slow requests of the record took 16.9-33.7 s; a sound one stays far under 1 s
TIMEOUT = 45           # longer than the 30.0 s wall: a walled request resolves by itself
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROBES = [("lan-get", LAN, "/v1/models", "GET", 401), ("public-get", PUBLIC, "/v1/models", "GET", 401),
          ("lan-post", LAN, "/v1/embeddings", "POST", 200), ("public-post", PUBLIC, "/v1/embeddings", "POST", 200)]


def service_key(env_file):
    """The service key, read in-process; nothing is printed, here or later."""
    for line in Path(env_file).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("VLLM_API_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    raise SystemExit("VLLM_API_KEY absent from %s" % env_file)


def probe(base, path, method, wanted, headers, payload=None):
    started, error = time.perf_counter(), ""
    request = urllib.request.Request(base + path, data=payload, headers=headers, method=method)
    try:
        with OPENER.open(request, timeout=TIMEOUT) as reply:
            status, _ = reply.status, reply.read()
    except urllib.error.HTTPError as exc:
        status, _ = exc.code, exc.read()
    except Exception as exc:            # a connection error is a measurement too
        status, error = 0, type(exc).__name__
    elapsed = time.perf_counter() - started
    return dict(at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), status=status, error=error,
                elapsed_s=round(elapsed, 2), outcome="walled" if elapsed >= WALL else
                "served" if status == wanted else "failed")


def run(args):
    probes = PROBES if args.post_env else PROBES[:2]
    plain = {"Content-Type": "application/json", "User-Agent": "generic-client/1.0"}
    keyed = dict(plain, Authorization="Bearer " + service_key(args.post_env)) if args.post_env else plain
    rows = []
    for pair in range(args.pairs):
        for name, base, path, method, wanted in probes:
            payload = None
            if method == "POST":
                payload = json.dumps({"model": "qwen3-4b-awq-embedding",
                                      "input": "path probe %d %d" % (pair, time.time_ns())}).encode("utf-8")
            rows.append(dict(path=name, **probe(base, path, method, wanted, keyed if payload else plain, payload)))
            time.sleep(args.gap)
    if args.out:
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    for name, _, _, _, _ in probes:
        mine = [r for r in rows if r["path"] == name]
        counts = ["%s=%d" % (word, sum(r["outcome"] == word for r in mine)) for word in ("served", "walled", "failed")]
        print(" ".join([name, "n=%d" % len(mine)] + counts + ["p50=%.3fs" % statistics.median(r["elapsed_s"] for r in mine),
                                                             "max=%.2fs" % max(r["elapsed_s"] for r in mine)]))
    for r in rows:
        if r["outcome"] != "served":
            print("  %s %s status=%s %s %.2fs" % (r["at"], r["path"], r["status"], r["error"], r["elapsed_s"]))
    return 0 if all(r["outcome"] == "served" for r in rows) else 1


def main():
    parser = argparse.ArgumentParser(description="per-path count of the ~30 s wall (jsboige/vllm#681)")
    parser.add_argument("--pairs", type=int, default=60, help="one request per path and pair")
    parser.add_argument("--gap", type=float, default=1.0, help="seconds between two requests")
    parser.add_argument("--post-env", help="env file holding VLLM_API_KEY: adds the two POST paths")
    parser.add_argument("--out", help="writes every probe as JSONL")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
