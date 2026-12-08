#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Throughput and latency PER CONTRACT of the voltron harness service, under load.

Adapted from the seat's generic concurrency bench (distinct ~200-token prompts,
N workers, stdlib only): same ThreadPoolExecutor skeleton, but the load is the
five SERVED contracts and every call carries ``X-Voltron-Probe: 1`` — without
that header the adoption counter would absorb the bench's own load. The
``/v1/usage`` counters are read before and after every run and must not move.

Per contract (classify, numbers, extract, diff, facade) and per concurrency N:
tasks/s, p50/p95 wall time per task, failure rate, stage split. Then the
envelope of a 50 % classify + 50 % extract mix. The engine's ``/metrics`` is
sampled while the load runs (peak running/waiting requests, peak KV usage,
counter deltas).

``facade`` is the extract payload sent through ``POST /v1/chat/completions``
(the task JSON in the last user message) — the same work, another door.

The payloads are built here, deterministically: no corpus is needed, so the
measurement replays anywhere the service answers.

    python bench_voltron_contracts.py                       # full plan
    python bench_voltron_contracts.py --contracts extract --ns 1 6 --mix-ns
    python bench_voltron_contracts.py --env-file D:\\some\\v2_service.env

The inbound key is read from ``--key-env`` (default VOLTRON_INBOUND_KEY) or, if
absent, by regex from ``--env-file``. It is never printed: only its sha256[:12].
Results go to ``--out`` as JSON (never inside the repository: they carry the
seat's measurements, not the instrument).
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROBE = {"X-Voltron-Probe": "1"}
CONTRACTS = ("classify", "numbers", "extract", "diff", "facade")
FACADE_MODEL = "voltron-harness"

SERVICES = ("facturation", "recouvrement", "provisioning", "reporting", "support")
TEAMS = ("Equipe Recouvrement", "Equipe Facturation", "Equipe Provisioning",
         "Equipe Support N2")
CLIENTS = ("Aldera", "Borealis", "Cimeca", "Deltane", "Epsilon", "Ferrals")
CLASSES = ("incident", "demande", "reclamation")
# One diagnostic line per class: the gate wants it back verbatim (>= 8 chars).
SHAPES = {
    "incident": "Le service {svc} renvoie des erreurs 500 depuis {t} pour {n} clients.",
    "demande": "Nous souhaitons obtenir l'acces au module {svc} pour {n} utilisateurs.",
    "reclamation": "Nous contestons la facture du mois pour {svc}, montant {n} euros.",
}
IMPACTS = ("bloquant", "degrade", "sans impact client")
PRIORITIES = ("P1", "P2", "P3")
BASE_CONFIG = {
    "gpu_memory_utilization": 0.70,
    "max_num_seqs": 48,
    "max_num_batched_tokens": 8192,
    "kv_cache_dtype": "nvfp4",
    "kv_offloading_gb": 24,
    "prefix_match_unit": 16,
}
# Value each key takes in config B; three keys diverge per task, cyclically.
CHANGED = {
    "gpu_memory_utilization": 0.73,
    "max_num_seqs": 64,
    "max_num_batched_tokens": 16384,
    "kv_cache_dtype": "fp8",
    "kv_offloading_gb": 32,
    "prefix_match_unit": 32,
}


def classify_task(i):
    cls = CLASSES[i % len(CLASSES)]
    svc = SERVICES[i % len(SERVICES)]
    return {"type": "classify", "classes": list(CLASSES), "data": "\n".join([
        f"Ticket TIC-{4200 + i}",
        f"Ouvert le 2026-11-{10 + i % 19} a {8 + i % 10}:{10 + i % 49:02d} par {CLIENTS[i % len(CLIENTS)]}",
        SHAPES[cls].format(svc=svc, t=f"{9 + i % 8}h{i % 60:02d}", n=3 + i % 40),
        f"Impact : {IMPACTS[i % len(IMPACTS)]}",
        f"Priorite {PRIORITIES[i % len(PRIORITIES)]}",
    ])}


def numbers_task(i):
    a, b = 120 + i * 37, i % 9
    c, d, e = 180 + i * 11, 4 + i % 4, 12 + i % 30
    f, g = 6000 + i * 13, 60 + i % 17
    data = "\n".join([
        f"Rapport de consommation du 2026-11-{10 + i % 19}",
        f"Service {SERVICES[i % len(SERVICES)]} : {a} requetes, {b} erreurs, latence p95 {c} ms.",
        f"Tier RAM {d} Gio, KV occupee {e} pour cent.",
        f"Prefill {f} tok/s, decode {g} tok/s.",
    ])
    return {"type": "numbers", "data": data,
            "report_prompt": "Redige un rapport court en deux phrases sur la consommation "
                             "du service, en citant les chiffres demandes.",
            "numbers": [str(a), str(c), str(g)]}


def extract_task(i):
    if i % 2:
        return {"type": "extract",
                "data": f"Ticket INC-{4400 + i}, priorite {PRIORITIES[i % 3]}, "
                        f"service {SERVICES[i % 5]}, dette {3 + i % 20} jours, "
                        f"proprietaire {TEAMS[i % 4]}.",
                "fields": ["ticket", "priorite", "service", "dette", "proprietaire"]}
    return {"type": "extract",
            "data": f"Fenetre {7 + i % 12}h -> {9 + i % 12}h : {120 + i * 7} lignes, "
                    f"{i % 15} erreurs, service {SERVICES[(i + 2) % 5]}.",
            "fields": ["fenetre", "lignes", "erreurs", "service"]}


def diff_task(i):
    keys = list(BASE_CONFIG)
    a = dict(BASE_CONFIG)
    b = dict(BASE_CONFIG)
    for k in range(3):
        key = keys[(i + k) % len(keys)]
        b[key] = CHANGED[key]
    return {"type": "diff", "a": json.dumps(a, ensure_ascii=False),
            "b": json.dumps(b, ensure_ascii=False)}


BUILDERS = {"classify": classify_task, "numbers": numbers_task,
            "extract": extract_task, "diff": diff_task}


def build(contract, i):
    """-> (path, body). The facade wraps the extract payload in a chat call."""
    if contract == "facade":
        return "/v1/chat/completions", {
            "model": FACADE_MODEL,
            "messages": [{"role": "user", "content": json.dumps(extract_task(i), ensure_ascii=False)}]}
    return "/v1/task", BUILDERS[contract](i)


# ------------------------------------------------------------------- plumbing

class Bench:
    def __init__(self, base, headers, timeout):
        self.base, self.headers, self.timeout = base.rstrip("/"), headers, timeout

    def get(self, path, timeout=20):
        with urllib.request.urlopen(
                urllib.request.Request(self.base + path, headers=self.headers), timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def send(self, item):
        contract, i = item
        path, body = build(contract, i)
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={**PROBE, **self.headers, "Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw, status = resp.read(), resp.status
        except urllib.error.HTTPError as exc:
            raw, status = exc.read(), exc.code
        except Exception as exc:
            return {"contract": contract, "wall": time.perf_counter() - t0, "ok": False,
                    "stage": "transport", "turns": 0, "dt_s": None,
                    "detail": f"{type(exc).__name__}: {exc}"[:200]}
        wall = time.perf_counter() - t0
        try:
            payload = json.loads(raw.decode("utf-8", "replace"))
            if contract == "facade":
                payload = json.loads(payload["choices"][0]["message"]["content"])
        except Exception as exc:
            return {"contract": contract, "wall": wall, "ok": False, "stage": "unparsable",
                    "turns": 0, "dt_s": None, "detail": f"HTTP {status} {type(exc).__name__}: {exc}"[:200]}
        return {"contract": contract, "wall": wall, "ok": bool(payload.get("ok")),
                "stage": payload.get("stage"), "turns": payload.get("turns") or 0,
                "dt_s": payload.get("dt_s"), "detail": (payload.get("detail") or "")[:160]}


GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")
COUNTERS = ("vllm:prompt_tokens_total", "vllm:generation_tokens_total",
            "vllm:request_success_total", "vllm:num_preemptions_total",
            "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
            "vllm:prompt_tokens_cached_by_source_total")
LABELLED = {"vllm:request_success_total": "finished_reason",
            "vllm:prompt_tokens_cached_by_source_total": "source"}
LINE = re.compile(r'^(vllm:[a-z_]+)(\{[^}]*\})? ([-+0-9.eE]+)$')


def read_metrics(engine, timeout=5):
    """-> {(name, label value or ""): value} for the metrics this bench reads."""
    try:
        with urllib.request.urlopen(engine.rstrip("/") + "/metrics", timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception:
        return None
    out = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if not m or (m.group(1) not in GAUGES and m.group(1) not in COUNTERS):
            continue
        label = ""
        want = LABELLED.get(m.group(1))
        if want and m.group(2):
            lm = re.search(want + r'="([^"]*)"', m.group(2))
            label = lm.group(1) if lm else ""
        out[(m.group(1), label)] = float(m.group(3))
    return out


class Sampler(threading.Thread):
    """Polls the engine gauges while a load runs; keeps the peaks of each window."""

    def __init__(self, engine):
        super().__init__(daemon=True)
        self.engine, self.stop = engine, threading.Event()
        self.lock, self.window, self.active = threading.Lock(), None, False

    def begin(self):
        with self.lock:
            self.window = {g: 0.0 for g in GAUGES}
            self.active = True

    def end_window(self):
        with self.lock:
            self.active, w = False, self.window
        return w or {}

    def run(self):
        while not self.stop.is_set():
            if self.active:
                snap = read_metrics(self.engine)
                if snap:
                    with self.lock:
                        if self.active:
                            for g in GAUGES:
                                for (name, _), v in snap.items():
                                    if name == g:
                                        self.window[g] = max(self.window[g], v)
            self.stop.wait(0.5)


def counters_delta(before, after):
    out = {}
    for key, v in (before or {}).items():
        if key[0] in GAUGES or key not in (after or {}):
            continue
        d = after[key] - v
        if d:
            out[f"{key[0].split(':', 1)[1]}{('[' + key[1] + ']') if key[1] else ''}"] = round(d, 3)
    return out


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    return sorted_vals[max(0, math.ceil(q * len(sorted_vals)) - 1)]


def summarize(results, wall):
    ok = [r for r in results if r["ok"]]
    stages = {}
    for r in results:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    walls = sorted(r["wall"] for r in results)
    ok_walls = sorted(r["wall"] for r in ok)
    return {
        "tasks": len(results), "wall_s": round(wall, 2),
        "tasks_per_s": round(len(results) / wall, 2) if wall else 0.0,
        "ok_per_s": round(len(ok) / wall, 2) if wall else 0.0,
        "fail_rate": round(1 - len(ok) / len(results), 4) if results else None,
        "p50_s": round(pct(walls, 0.50), 3), "p95_s": round(pct(walls, 0.95), 3),
        "p50_ok_s": round(pct(ok_walls, 0.50), 3) if ok_walls else None,
        "p95_ok_s": round(pct(ok_walls, 0.95), 3) if ok_walls else None,
        "stages": dict(sorted(stages.items(), key=lambda kv: -kv[1])),
        "mean_turns": round(statistics.mean(r["turns"] for r in results), 2) if results else None,
    }


def knee(points):
    """Smallest N after which ok/s gains < 10 %; None if the curve keeps rising."""
    for (n0, t0), (n1, t1) in zip(points, points[1:]):
        if t0 and (t1 - t0) / t0 < 0.10:
            return n0
    return None


def load_key(args):
    key = os.environ.get(args.key_env, "")
    if not key and args.env_file:
        try:
            with open(args.env_file, encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = re.match(r"^%s=(.*)$" % re.escape(args.key_env), line.strip())
                    if m:
                        key = m.group(1).strip().strip('"').strip("'")
                        break
        except OSError as exc:
            sys.exit(f"env file unreadable: {exc}")
    return key


def usage_delta(before, after):
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:5029")
    ap.add_argument("--engine", default="", help="metrics base; default: /health engine_url")
    ap.add_argument("--key-env", default="VOLTRON_INBOUND_KEY")
    ap.add_argument("--env-file", default="")
    ap.add_argument("--contracts", nargs="*", default=list(CONTRACTS))
    ap.add_argument("--ns", nargs="*", type=int, default=[1, 6, 16, 32])
    ap.add_argument("--mix-ns", nargs="*", type=int, default=[16, 32, 48, 64])
    ap.add_argument("--tasks-per-worker", type=int, default=3)
    ap.add_argument("--min-tasks", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    for c in args.contracts:
        if c not in CONTRACTS:
            sys.exit(f"unknown contract: {c}")

    key = load_key(args)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    bench = Bench(args.base, headers, args.timeout)

    health = bench.get("/health")
    engine = args.engine or health.get("engine_url") or ""
    print(f"base={args.base} engine={engine} engine_healthy={health.get('engine')} "
          f"key_sha256_12={hashlib.sha256(key.encode()).hexdigest()[:12] if key else '-'} "
          f"probe_header=always", flush=True)
    if not health.get("engine"):
        sys.exit("engine is not healthy: no measurement (refusing to bench a dead engine)")
    sampler = Sampler(engine)
    sampler.start()

    report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "base": args.base, "engine": engine,
              "tasks_per_worker": args.tasks_per_worker, "min_tasks": args.min_tasks,
              "usage_before": bench.get("/v1/usage"), "runs": []}

    def execute(label, n, stream, extra=None):
        total = max(args.min_tasks, args.tasks_per_worker * n)
        seq = [next(stream) for _ in range(total)]
        m0 = read_metrics(engine)
        sampler.begin()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(bench.send, seq))
        wall = time.perf_counter() - t0
        peaks = sampler.end_window()
        m1 = read_metrics(engine)
        run = {"label": label, "n": n, "started_utc": time.strftime("%H:%M:%SZ", time.gmtime()),
               **summarize(results, wall),
               "engine_peak": {g.split(":", 1)[1]: round(v, 4) for g, v in peaks.items()},
               "engine_delta": counters_delta(m0, m1)}
        if extra:
            for sub in extra:
                run[f"{sub}_p50_s"] = summarize([r for r in results if r["contract"] == sub], wall)["p50_s"]
                run[f"{sub}_fail_rate"] = summarize([r for r in results if r["contract"] == sub], wall)["fail_rate"]
        report["runs"].append(run)
        changed = usage_delta(report["usage_before"], bench.get("/v1/usage"))
        run["usage_changed_keys"] = changed
        print(f"{label:>9} N={n:>2} | {run['tasks']:>3} tasks in {wall:>6.1f}s | "
              f"{run['ok_per_s']:>6.2f} ok/s | p50 {run['p50_s']:>6.3f}s p95 {run['p95_s']:>7.3f}s | "
              f"fail {100 * run['fail_rate']:>5.1f}% | stages {run['stages']} | "
              f"run-peak {peaks.get(GAUGES[0], 0):.0f} wait-peak {peaks.get(GAUGES[1], 0):.0f} "
              f"kv-peak {100 * peaks.get(GAUGES[2], 0):.1f}% | usage moved: {changed or 'no'}", flush=True)
        # settle: let the engine drain before the next run
        for _ in range(60):
            snap = read_metrics(engine) or {}
            if not snap.get(("vllm:num_requests_running", "")) and \
                    not snap.get(("vllm:num_requests_waiting", "")):
                break
            time.sleep(0.5)

    def cycler(contract):
        i = 0
        while True:
            yield contract, i
            i += 1

    def mixer():
        i = 0
        while True:
            yield ("classify", "extract")[i % 2], i // 2
            i += 1

    try:
        for contract in args.contracts:
            for n in args.ns:
                execute(contract, n, cycler(contract))
        for n in args.mix_ns:
            execute("mix", n, mixer(), extra=("classify", "extract"))
    finally:
        sampler.stop.set()

    report["usage_after"] = bench.get("/v1/usage")
    report["usage_changed_keys_total"] = usage_delta(report["usage_before"], report["usage_after"])
    report["knee"] = {}
    for contract in args.contracts:
        pts = [(r["n"], r["ok_per_s"]) for r in report["runs"] if r["label"] == contract]
        report["knee"][contract] = knee(pts)

    print("\n| contract | N | ok/s | p50 s | p95 s | fail % | stages |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for r in report["runs"]:
        print(f"| {r['label']} | {r['n']} | {r['ok_per_s']} | {r['p50_s']} | {r['p95_s']} | "
              f"{100 * (r['fail_rate'] or 0):.1f} | {r['stages']} |")
    print("knee (first N after which ok/s gains < 10 %):", report["knee"])
    print("/v1/usage keys changed over the whole run:",
          report["usage_changed_keys_total"] or "none (probe header honoured)")
    if report["usage_changed_keys_total"]:
        print("WARNING: the adoption counter moved during the bench — treat it as polluted.")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print("results:", args.out)


if __name__ == "__main__":
    main()
