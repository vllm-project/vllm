#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Campagne #624 - `extract` sur materiel REEL sous charge : trois passes horaires + un soak.

Repond au trou restant de jsboige/vllm#624 : aucun chiffre de debit `extract` sous
concurrence sur une charge reelle (le banc synthetique a etabli le genou a N=48 ;
le pilote #663 a mesure le sequentiel reel a 1,81 element/s, un appel en vol).

Plan, en UTC :
  passe 1  : vagues N = 6 / 16 / 32 / 48 / 64 ; chaque vague = tout le corpus eligible
             du digest de la veille amont (en-tetes reels `PR #N : titre`).
  soak     : boucle fermee a N = 16 pendant --soak-min (defaut 30) minutes.
  passe 2  : a t0 + --pass-gap-min (defaut 60).   passe 3 : a t0 + 2 x ce delai.

Chaque appel : POST /v1/task, contrat `extract` IDENTIQUE au pilote #663 ( champs,
instruction, spec ), en-tetes `X-Voltron-Probe: 1` (hors compteur d'adoption :
/v1/usage est relu avant/apres chaque vague) et `X-Voltron-Caller`.

Arrets propres (raison consignee telle quelle dans le rapport) : plus de 5 % d'echec
sur une vague ou un bucket, compteur d'adoption qui bouge, plus de --stage-c-cap
appels d'etage c, moteur mort, fichier d'arret present (--stop-file).

    python campagne_624.py --smoke
    python campagne_624.py --env-file <v2_service.env> --out <rapport.json>

La cle entrante n'est jamais imprimee (empreinte sha256[:12] seulement). Les
resultats vont hors depot. Le module du banc est charge depuis le meme dossier
(bench_voltron_contracts.py en depot, sinon la copie bench_voltron_contracts_snapshot.py).
"""
import argparse
import hashlib
import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DIGEST = r"D:/vllm-data/bench/seat-po2028/veille/digest.jsonl"
BASE = "http://127.0.0.1:5029"
CALLER = "po-2028:vllm:624-campagne"
FIELDS = ["numero", "genre", "titre"]
SPEC = {"numero": {"type": "integer"}, "genre": {"enum": ["PR", "Issue"]}}
INSTR = ("Extrais de cette ligne de veille GitHub le numéro du ticket ou de la PR "
         "(entier), le genre (PR ou Issue) et le titre complet, recopié mot pour mot.")
GAUGE_RUNNING, GAUGE_WAITING, GAUGE_KV = ("vllm:num_requests_running",
                                          "vllm:num_requests_waiting",
                                          "vllm:kv_cache_usage_perc")


def utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts if ts is not None else time.time()))


def load_bench(path):
    """Le banc du depot (bench_voltron_contracts.py) : ses helpers sont reutilises tels quels."""
    candidates = [path] if path else [os.path.join(HERE, "bench_voltron_contracts.py"),
                                      os.path.join(HERE, "bench_voltron_contracts_snapshot.py")]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            with open(cand, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            spec = importlib.util.spec_from_file_location("bench_snapshot", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.__digest__, mod.__file_used = digest, cand
            return mod
    sys.exit("module du banc introuvable : %s" % candidates)


def read_key(env_file, key_env):
    key = os.environ.get(key_env, "")
    if not key and env_file:
        with io.open(env_file, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = re.match(r"^%s=(.*)$" % re.escape(key_env), line.strip())
                if m:
                    key = m.group(1).strip().strip('"').strip("'")
                    break
    return key


def load_corpus(digest):
    """En-tetes reels du digest de la veille amont (meme construction que le pilote #663)."""
    items, seen = [], set()
    for raw in io.open(digest, encoding="utf-8", errors="replace"):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        num, title = rec.get("number"), (rec.get("title") or "").strip()
        if not isinstance(num, int) or not title or num in seen:
            continue
        seen.add(num)
        genre = "PR" if rec.get("is_pr") else "Issue"
        items.append({"ligne": "%s #%d : %s" % (genre, num, title)})
    return items


class Client:
    def __init__(self, base, key, timeout):
        self.base, self.key, self.timeout = base.rstrip("/"), key, timeout

    def get(self, path, timeout=20):
        req = urllib.request.Request(self.base + path, headers={"Authorization": "Bearer " + self.key})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))

    def task(self, item):
        body = {"type": "extract", "data": item["ligne"], "fields": FIELDS,
                "instruction": INSTR, "spec": SPEC}
        req = urllib.request.Request(
            self.base + "/v1/task", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"X-Voltron-Probe": "1", "X-Voltron-Caller": CALLER,
                     "Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
            method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw, status = resp.read(), resp.status
        except urllib.error.HTTPError as exc:
            raw, status = exc.read(), exc.code
        except Exception as exc:
            return {"wall": time.perf_counter() - t0, "ok": False, "stage": "transport", "turns": 0,
                    "detail": ("%s: %s" % (type(exc).__name__, exc)).replace(self.key, "<cle>")[:160]}
        wall = time.perf_counter() - t0
        err = ""
        try:
            payload = json.loads(raw.decode("utf-8", "replace"))
        except Exception as exc:
            payload, err = {}, "%s: %s" % (type(exc).__name__, exc)
        stage = payload.get("stage") or ("http-%d" % status if status != 200 else "unparsable")
        if err:
            payload["detail"] = "HTTP %d %s" % (status, err)
        return {"wall": wall, "ok": bool(payload.get("ok")), "stage": stage,
                "turns": payload.get("turns") or 0,
                "detail": (payload.get("detail") or "").replace(self.key, "<cle>")[:120]}


class Stop:
    def __init__(self, path):
        self.path, self.reason, self.lock = path, None, threading.Lock()

    def set(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = reason
        print("ARRET PROPRE : %s" % reason, flush=True)

    @property
    def stopped(self):
        with self.lock:
            return self.reason

    def check_file(self):
        if self.path and os.path.exists(self.path):
            self.set("fichier d'arret present")


def run_cmd(cmd):
    """Sortie standard d'une commande hote, en texte ; jamais d'exception (None si echec).
    `text=True` lit en cp1252 et meurt sur un octet OEM (netstat, tasklist) : on decode
    soi-meme, octets incompris remplaces."""
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=30).stdout
    except Exception:
        return None
    return raw.decode("utf-8", "replace") if raw else ""


def find_facade_pid(port):
    out = run_cmd(["netstat", "-ano", "-p", "TCP"])
    if out is None:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[1].endswith(":%d" % port) and parts[3] == "LISTENING":
            try:
                return int(parts[4])
            except ValueError:
                return None
    return None


def host_sample(pid, nvidia_smi):
    """(RSS du serveur de facade en Ko, memoire GPU MiB, utilisation GPU %) - None si illisible."""
    rss = None
    if pid:
        out = (run_cmd(["tasklist", "/FI", "PID eq %d" % pid, "/FO", "CSV", "/NH"]) or "").strip()
        # Dernier champ entre guillemets = la memoire : "38<espace fine>640 Ko" en fr-FR.
        m = re.search(r'"([^"]*)"\s*$', out)
        digits = re.sub(r"[^\d]", "", m.group(1)) if m else ""
        if digits:
            rss = int(digits)
    gpu_mem = gpu_util = None
    if nvidia_smi:
        out = (run_cmd([nvidia_smi, "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"]) or "").strip().splitlines()
        try:
            gpu_mem, gpu_util = (float(x) for x in out[0].split(","))
        except (ValueError, IndexError):
            pass
    return rss, gpu_mem, gpu_util


def wave(send, bench, sampler, engine, items, n):
    m0 = bench.read_metrics(engine)
    sampler.begin()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(send, items))
    wall = time.perf_counter() - t0
    peaks = sampler.end_window()
    return results, wall, peaks, bench.counters_delta(m0, bench.read_metrics(engine))


def settle(bench, engine):
    for _ in range(60):
        snap = bench.read_metrics(engine) or {}
        if not snap.get((GAUGE_RUNNING, "")) and not snap.get((GAUGE_WAITING, "")):
            return
        time.sleep(0.5)


def prefix_hit_ratio(delta):
    q, h = delta.get("prefix_cache_queries_total"), delta.get("prefix_cache_hits_total")
    return round(h / q, 3) if q and h is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--engine", default="", help="base des /metrics ; defaut = /health engine_url")
    ap.add_argument("--env-file", default=r"D:\vllm-data\bench\v2_service.env")
    ap.add_argument("--key-env", default="VOLTRON_INBOUND_KEY")
    ap.add_argument("--digest", default=DIGEST)
    ap.add_argument("--bench", default="", help="chemin de bench_voltron_contracts.py")
    ap.add_argument("--ns", nargs="*", type=int, default=[1, 6, 16, 32, 48, 64],
                    help="N=1 en passe 1 = cache froid, comparable au pilote #663 (sequentiel)")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--pass-gap-min", type=float, default=60.0)
    ap.add_argument("--soak-min", type=float, default=30.0)
    ap.add_argument("--soak-n", type=int, default=16)
    ap.add_argument("--bucket-s", type=float, default=300.0)
    ap.add_argument("--stage-c-cap", type=int, default=16)
    ap.add_argument("--fail-cap", type=float, default=0.05)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--limit-items", type=int, default=0)
    ap.add_argument("--stop-file", default=os.path.join(HERE, "campagne_624.STOP"))
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", action="store_true",
                    help="validation : 16 elements, N=2/4, soak 20 s a N=4, passes espacees de 40 s")
    args = ap.parse_args()
    if args.smoke:
        args.ns, args.soak_n = [1, 2, 4], 4
        args.soak_min, args.bucket_s, args.pass_gap_min = 1 / 3.0, 10.0, 2 / 3.0
        args.limit_items, args.stage_c_cap = 16, 2

    bench = load_bench(args.bench)
    key = read_key(args.env_file, args.key_env)
    if not key:
        sys.exit("cle entrante introuvable (%s)" % args.key_env)
    client = Client(args.base, key, args.timeout)
    try:
        usage0 = client.get("/v1/usage")
    except urllib.error.HTTPError as exc:
        sys.exit("cle refusee par /v1/usage : HTTP %d - aucune charge envoyee" % exc.code)
    health = client.get("/health")
    engine = args.engine or health.get("engine_url") or ""
    items = load_corpus(args.digest)
    if args.limit_items:
        items = items[:args.limit_items]
    if not items:
        sys.exit("corpus vide : %s" % args.digest)
    pid = find_facade_pid(5029)
    nvidia_smi = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    if not os.path.isfile(nvidia_smi) and not shutil.which("nvidia-smi"):
        nvidia_smi = None
    stop = Stop(args.stop_file)
    stop.check_file()

    report = {
        "started_utc": utc(), "base": args.base, "engine": engine, "health": health,
        "key_sha256_12": hashlib.sha256(key.encode()).hexdigest()[:12], "caller": CALLER,
        "bench_file": bench.__file_used, "bench_sha256": bench.__digest__,
        "digest": args.digest, "digest_mtime_utc": utc(os.path.getmtime(args.digest)),
        "corpus_items": len(items), "ns": args.ns, "passes": args.passes,
        "pass_gap_min": args.pass_gap_min, "soak_min": args.soak_min, "soak_n": args.soak_n,
        "bucket_s": args.bucket_s, "stage_c_cap": args.stage_c_cap, "fail_cap": args.fail_cap,
        "smoke": bool(args.smoke), "facade_pid": pid,
        "usage_before": usage0, "pass_runs": [], "soak_buckets": [],
    }
    print("campagne #624 - debut %s | corpus=%d elements | facade_pid=%s | moteur=%s | "
          "bench_sha256=%s | cle=%s" % (report["started_utc"], len(items), pid, engine,
                                        bench.__digest__[:12], report["key_sha256_12"]), flush=True)
    print("plan : %d passes (ecart %.0f min) x N=%s, soak %.1f min a N=%d, buckets de %.0f s, "
          "plafond etage c = %d" % (args.passes, args.pass_gap_min, args.ns, args.soak_min,
                                    args.soak_n, args.bucket_s, args.stage_c_cap), flush=True)
    sampler = bench.Sampler(engine)
    sampler.start()
    state = {"stage_c": 0}
    state_lock = threading.Lock()

    def tracked(item):
        """Un appel de sonde, compte au fil de l'eau : etage c (plafond) et echecs en chaine.
        Apres un arret demande, plus aucun appel ne part (marque `skipped`)."""
        if stop.stopped:
            return {"wall": 0.0, "ok": False, "stage": "skipped", "turns": 0, "detail": ""}
        r = client.task(item)
        if r["stage"] == "c":
            with state_lock:
                state["stage_c"] += 1
            if state["stage_c"] > args.stage_c_cap:
                stop.set("plafond etage c depasse : %d > %d appels" % (state["stage_c"], args.stage_c_cap))
        return r

    def account(results, wall):
        """Bilan d'une vague ou d'un bucket (ok/s sur la duree reelle) + arrets propres."""
        summ = bench.summarize(results, wall)
        stages = summ["stages"]
        if summ["fail_rate"] and summ["fail_rate"] > args.fail_cap:
            stop.set("%.1f %% d'echec (seuil %.0f %%)" % (100 * summ["fail_rate"], 100 * args.fail_cap))
        if state["stage_c"] > args.stage_c_cap:
            stop.set("plafond etage c depasse : %d > %d appels" % (state["stage_c"], args.stage_c_cap))
        return summ, stages

    def run_pass(index):
        rss, gpu_mem, _ = host_sample(pid, nvidia_smi)
        for n in args.ns:
            results, wall, peaks, delta = wave(tracked, bench, sampler, engine, items, n)
            summ, stages = account(results, wall)
            changed = bench.usage_delta(usage0, client.get("/v1/usage"))
            if changed:
                stop.set("compteur d'adoption bouge : %s" % changed)
            if not client.get("/health").get("engine"):
                stop.set("moteur mort (/health engine faux)")
            run = {"pass": index, "n": n, "started_utc": utc(), **summ,
                   "engine_peak": {g.split(":", 1)[1]: round(v, 4) for g, v in peaks.items()},
                   "engine_delta": delta, "prefix_hit_ratio": prefix_hit_ratio(delta),
                   "usage_changed_keys": changed, "facade_rss_kb": rss}
            report["pass_runs"].append(run)
            print("passe %d N=%-2d | %d taches en %5.1f s | %6.2f ok/s | p50 %6.3f s p95 %7.3f s | "
                  "echec %5.1f %% | etages %s | run-peak %.0f wait-peak %.0f kv-peak %.1f %% | "
                  "prefix-hit %s | usage bouge : %s" % (
                      index, n, summ["tasks"], wall, summ["ok_per_s"], summ["p50_s"], summ["p95_s"],
                      100 * (summ["fail_rate"] or 0), stages, peaks.get(GAUGE_RUNNING, 0),
                      peaks.get(GAUGE_WAITING, 0), 100 * peaks.get(GAUGE_KV, 0),
                      run["prefix_hit_ratio"], changed or "non"), flush=True)
            if stop.stopped:
                return
            settle(bench, engine)

    def run_soak():
        t0 = time.time()
        deadline = t0 + args.soak_min * 60.0
        per_worker = [[] for _ in range(args.soak_n)]
        series, buckets_max = [], []
        lock = threading.Lock()
        last_bucket = [-1]

        def roll(b):
            last_bucket[0] = b
            with lock:
                buckets_max.append({"b": b, "running": 0.0, "waiting": 0.0, "kv": 0.0})

        roll(0)

        def observer():
            tick = 0
            while time.time() < deadline and not stop.stopped:
                now = time.time()
                b = int((now - t0) // args.bucket_s)
                if b != last_bucket[0]:
                    roll(b)
                snap = bench.read_metrics(engine) or {}
                with lock:
                    cur = buckets_max[-1]
                    cur["running"] = max(cur["running"], snap.get((GAUGE_RUNNING, ""), 0.0))
                    cur["waiting"] = max(cur["waiting"], snap.get((GAUGE_WAITING, ""), 0.0))
                    cur["kv"] = max(cur["kv"], snap.get((GAUGE_KV, ""), 0.0))
                tick += 1
                if tick % 3 == 0:
                    series.append((round(now - t0, 1),) + host_sample(pid, nvidia_smi))
                    stop.check_file()
                if tick % 30 == 0:
                    try:
                        if not client.get("/health").get("engine"):
                            stop.set("moteur mort pendant le soak")
                    except Exception as exc:
                        stop.set("/health illisible pendant le soak : %s" % type(exc).__name__)
                time.sleep(max(0.0, 2.0 - (time.time() - now)))

        def worker(w):
            cyc, streak = itertools.cycle(items[w:] + items[:w]), 0
            while time.time() < deadline and not stop.stopped:
                r = tracked(next(cyc))
                t_end = time.time() - t0
                per_worker[w].append((round(t_end - r["wall"], 3), r["wall"], r["ok"], r["stage"],
                                      r["turns"]))
                streak = 0 if r["ok"] else streak + 1
                if streak >= 5:
                    stop.set("5 echecs en chaine chez un ouvrier du soak")

        obs = threading.Thread(target=observer, daemon=True)
        obs.start()
        with ThreadPoolExecutor(max_workers=args.soak_n) as ex:
            list(ex.map(worker, range(args.soak_n)))
        obs.join(timeout=30)
        rows = [row for out in per_worker for row in out]
        rows.sort()
        nb = (int(max(row[0] for row in rows) // args.bucket_s) + 1) if rows else 0
        print("soak : %d appels en %.0f s a N=%d (bucket = heure de DEPART de l'appel)" % (
            len(rows), time.time() - t0, args.soak_n), flush=True)
        for b in range(nb):
            sel = [row for row in rows if int(row[0] // args.bucket_s) == b]
            dicts = [{"wall": row[1], "ok": row[2], "stage": row[3], "turns": row[4]} for row in sel]
            span = min(args.bucket_s, max(0.001, min(time.time(), deadline) - b * args.bucket_s))
            summ, stages = account(dicts, span)
            hs = [s for s in series if int(s[0] // args.bucket_s) == b]
            rss = [s[1] for s in hs if s[1] is not None]
            gmem = [s[2] for s in hs if s[2] is not None]
            gutil = [s[3] for s in hs if s[3] is not None]
            bx = next((e for e in buckets_max if e["b"] == b), {"running": 0, "waiting": 0, "kv": 0})
            bucket = {"bucket": b, "span_s": round(span, 1), **summ, "stage_c_total": state["stage_c"],
                      "facade_rss_mb": [round(min(rss) / 1024, 1), round(max(rss) / 1024, 1)] if rss else None,
                      "gpu_mem_mib_max": max(gmem) if gmem else None,
                      "gpu_util_mean": round(sum(gutil) / len(gutil), 1) if gutil else None,
                      "engine_peak": {k: round(v, 4) for k, v in bx.items()}}
            report["soak_buckets"].append(bucket)
            print("  bucket %d (%3.0f s) | %5d appels | %6.2f ok/s | p50 %6.3f s p95 %7.3f s | "
                  "echec %4.1f %% | etages %s | facade RSS %s Mo | GPU %s MiB / %s %% | "
                  "run-peak %.0f wait-peak %.0f kv-peak %.1f %%" % (
                      b, span, summ["tasks"], summ["ok_per_s"], summ["p50_s"] or 0, summ["p95_s"] or 0,
                      100 * (summ["fail_rate"] or 0), stages,
                      "%s->%s" % tuple(bucket["facade_rss_mb"]) if rss else "?",
                      bucket["gpu_mem_mib_max"] if gmem else "?",
                      bucket["gpu_util_mean"] if gutil else "?",
                      bx["running"], bx["waiting"], 100 * bx["kv"]), flush=True)
        if stop.stopped:
            return
        summ, _ = account([{"wall": row[1], "ok": row[2], "stage": row[3], "turns": row[4]}
                           for row in rows], time.time() - t0)
        report["soak_total"] = {**summ, "calls": len(rows), "wall_s": round(time.time() - t0, 1),
                                "stage_c_total": state["stage_c"]}
        report["_soak_rows"] = rows

    def wait_until(target):
        while time.time() < target and not stop.stopped:
            stop.check_file()
            time.sleep(min(5.0, max(0.1, target - time.time())))

    t_start = time.time()
    try:
        for index in range(1, args.passes + 1):
            if index == 2 and args.soak_min > 0:
                run_soak()
            wait_until(t_start + (index - 1) * args.pass_gap_min * 60.0)
            if stop.stopped:
                break
            print("--- passe %d a %s ---" % (index, utc()), flush=True)
            run_pass(index)
            if stop.stopped:
                break
    finally:
        sampler.stop.set()
    report["finished_utc"] = utc()
    report["elapsed_s"] = round(time.time() - t_start, 1)
    report["aborted"] = stop.stopped
    report["stage_c_calls"] = state["stage_c"]
    report["facade_pid_end"] = find_facade_pid(5029)
    try:
        report["usage_after"] = client.get("/v1/usage")
        report["usage_changed_keys_total"] = bench.usage_delta(usage0, report["usage_after"])
    except Exception as exc:
        report["usage_after"], report["usage_changed_keys_total"] = None, ["illisible : %s" % type(exc).__name__]
    soak_rows = report.pop("_soak_rows", None)

    print("\n| passe | N | taches | ok/s | p50 s | p95 s | echec % | etages | prefix-hit |")
    print("|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for r in report["pass_runs"]:
        print("| %d | %d | %d | %s | %s | %s | %.1f | %s | %s |" % (
            r["pass"], r["n"], r["tasks"], r["ok_per_s"], r["p50_s"], r["p95_s"],
            100 * (r["fail_rate"] or 0), r["stages"], r["prefix_hit_ratio"]))
    devs = []
    for n in args.ns:
        pts = [r for r in report["pass_runs"] if r["n"] == n]
        if len(pts) >= 2:
            oks, p50s = [p["ok_per_s"] for p in pts], [p["p50_s"] for p in pts]
            devs.append({"n": n, "passes": len(pts),
                         "ok_per_s": oks, "p50_s": p50s,
                         "ok_dev_pct": round(100 * (max(oks) - min(oks)) / max(oks), 1) if max(oks) else None,
                         "p50_dev_pct": round(100 * (max(p50s) - min(p50s)) / max(p50s), 1) if max(p50s) else None})
    report["inter_pass"] = devs
    for d in devs:
        print("ecart entre passes N=%-2d : ok/s %s (%.1f %%) | p50 %s (%.1f %%)" % (
            d["n"], d["ok_per_s"], d["ok_dev_pct"] or 0, d["p50_s"], d["p50_dev_pct"] or 0))
    print("etage c : %d appels (plafond %d) | /v1/usage : %s | arrete : %s | duree %.0f min" % (
        report["stage_c_calls"], args.stage_c_cap,
        report["usage_changed_keys_total"] or "inchange (en-tete de sonde honore)",
        report["aborted"] or "non", report["elapsed_s"] / 60.0))
    if args.out:
        with io.open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
        if soak_rows is not None:
            with io.open(args.out.replace(".json", ".soak.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
                for row in soak_rows:
                    fh.write(json.dumps(row) + "\n")
        print("rapport : %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
