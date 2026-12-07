#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Campagne #624 - `extract` sur materiel REEL sous charge : vagues et soaks, a etapes.

Repond au trou restant de jsboige/vllm#624 : aucun chiffre de debit `extract` sous
concurrence sur une charge reelle (le banc synthetique a etabli le genou a N=48 ;
le pilote #663 a mesure le sequentiel reel a 1,81 element/s, un appel en vol).

Plan (`--plan`, etapes separees par des virgules) :
  w            une passe de vagues N = 1 / 6 / 16 / 32 / 48 / 64 (--ns ; les passes 2 et
               suivantes utilisent --ns-later, defaut = --ns). Chaque vague = tout le corpus
               eligible du digest de la veille amont (en-tetes reels `PR #N : titre`).
  s<N>:<min>   un soak : boucle fermee a N ouvriers pendant <min> minutes, par buckets.
Exemple : --plan w,s16:30,w  =  passe 1, soak 30 min a N=16, passe 2.
Sans --plan : la structure d'origine du 06/12 — passe 1, soak (--soak-min a --soak-n),
puis une passe par passe supplementaire, espacees de --pass-gap-min (defaut 60).

Chaque appel : POST /v1/task, contrat `extract` IDENTIQUE au pilote #663 ( champs,
instruction, spec ), en-tetes `X-Voltron-Probe: 1` (hors compteur d'adoption :
/v1/usage est relu avant/apres chaque vague) et `X-Voltron-Caller`.

Arrets propres (raison consignee telle quelle dans le rapport) : plus de 5 % d'echec
sur une vague ou un bucket, compteur d'adoption qui bouge, plus de --stage-c-cap
appels d'etage c, moteur mort, fichier d'arret present (--stop-file).

Gate de capacite du moteur de l'etage c (--gate-script, --gate-url) : lue en
arriere-plan et tracee. Avec --gate-hold, un verdict `red` — ou `unknown`, sonde
aveugle qui n'est pas un verdict — SUSPEND la charge : plus aucun appel ne part,
ceux en vol finissent ; reprise au `green` ou au `yellow`. La duree de charge d'un
bucket de soak est son span moins le temps suspendu. Un suspend plus long que
--gate-max-wait-s est un arret propre.

    python campagne_624.py --smoke
    python campagne_624.py --env-file <v2_service.env> --out <rapport.json>

La cle entrante n'est jamais imprimee (empreinte sha256[:12] seulement). Les
resultats vont hors depot. Le module du banc est charge depuis le meme dossier
(bench_voltron_contracts.py en depot, sinon la copie bench_voltron_contracts_snapshot.py).

Defauts d'instrument du 06/12, corriges ici (NOTES § « Instrument defects ») :
D1 span de bucket (fin du soak relative), D2 un soak arrete garde ses lignes,
D3 fichier d'environnement absent = sortie amicale, D4 cette docstring, D5 heure
de DEPART de vague consignee avant la vague.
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
DEFAULT_NS = [1, 6, 16, 32, 48, 64]
FIELDS = ["numero", "genre", "titre"]
SPEC = {"numero": {"type": "integer"}, "genre": {"enum": ["PR", "Issue"]}}
INSTR = ("Extrais de cette ligne de veille GitHub le numéro du ticket ou de la PR "
         "(entier), le genre (PR ou Issue) et le titre complet, recopié mot pour mot.")
GAUGE_RUNNING, GAUGE_WAITING, GAUGE_KV = ("vllm:num_requests_running",
                                          "vllm:num_requests_waiting",
                                          "vllm:kv_cache_usage_perc")
# Bilan d'un bucket SANS appel (temps de suspension, queue vide).
EMPTY_SUMMARY = {"tasks": 0, "wall_s": 0.0, "tasks_per_s": 0.0, "ok_per_s": 0.0, "fail_rate": None,
                 "p50_s": None, "p95_s": None, "p50_ok_s": None, "p95_ok_s": None, "stages": {},
                 "mean_turns": None}
SKIPPED = {"wall": 0.0, "ok": False, "stage": "skipped", "turns": 0, "detail": ""}


def utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts if ts is not None else time.time()))


def port_of(base):
    """Port d'ecoute d'une base http(s) : celui de l'URL, sinon 80 / 443."""
    base = (base or "").strip().lower()
    m = re.match(r"^[a-z][a-z0-9+.-]*://[^/]*:(\d+)", base)
    if m:
        return int(m.group(1))
    return 443 if base.startswith("https://") else 80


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
    """La variable d'environnement d'abord, sinon la ligne du fichier (guillemets otes).

    Fichier absent ou illisible (D3) : chaine vide — la sortie amicale de main() suit,
    jamais une trace. La cle n'est jamais ecrite ni journalisee."""
    key = os.environ.get(key_env, "")
    if key or not env_file:
        return key
    try:
        fh = io.open(env_file, encoding="utf-8", errors="replace")
    except OSError:
        return ""
    with fh:
        for line in fh:
            m = re.match(r"^%s=(.*)$" % re.escape(key_env), line.strip())
            if m:
                return m.group(1).strip().strip('"').strip("'")
    return ""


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


def parse_plan(plan):
    """`--plan` -> liste d'etapes (kind, n, minutes) ; kind = 'w' (vagues) ou 's' (soak).

    Illisible -> sortie amicale (SystemExit), avant toute charge."""
    steps = []
    for raw in (plan or "").split(","):
        raw = raw.strip().lower()
        if not raw:
            continue
        m = re.fullmatch(r"s(\d+):(\d+(?:\.\d+)?)", raw)
        if raw == "w":
            steps.append(("w", None, None))
        elif m:
            steps.append(("s", int(m.group(1)), float(m.group(2))))
        else:
            sys.exit("plan illisible : %r (attendu : w, s<N>:<minutes>)" % raw)
    return steps


def bucket_span(bucket_s, soak_end, b):
    """Duree de charge du bucket b, TRONQUEE par la fin du soak (D1).

    `soak_end` (duree reelle du soak) et le debut du bucket sont tous deux RELATIFS
    au depart du soak. Le 06/12 melangeait une epoque absolue et cet offset : 300 s
    sur un soak de 180 s, d'ou 8,73 ok/s imprimes pour 2 620 appels en 180 s."""
    return max(0.001, min(bucket_s, soak_end - b * bucket_s))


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


class Gate:
    """Verdict de capacite du moteur de l'etage c (`swift_capacity_gate.py`), lu en arriere-plan.

    Le script est un processus a part (jamais importe) : exit 0 green, 1 yellow, 2 red,
    3 unknown (sonde aveugle — pas un verdict). `hold` vrai : `red` et `unknown`
    SUSPENDENT la charge jusqu'a `green`/`yellow` ; chaque suspension est datee, la duree
    de charge d'un bucket est son span moins le temps suspendu. `hold` faux : le verdict
    est seulement releve (trace par vague, resume dans le rapport)."""

    CODES = {0: "green", 1: "yellow", 2: "red", 3: "unknown"}

    def __init__(self, script, url, every_s, state_path, hold):
        self.script, self.url, self.every_s, self.state_path = script, url, every_s, state_path
        self.hold, self.max_wait = bool(hold), 600.0
        self.verdict, self.detail, self.polls = None, {}, 0
        self.history, self.pauses, self.holds = [], [], 0
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None

    def _probe(self):
        """(verdict, detail) d'UNE lecture — jamais d'exception. Tout ce qui ne se lit pas
        clairement est `unknown` (sonde aveugle), jamais un verdict."""
        env = dict(os.environ, SWIFT_GATE_URL=self.url)
        if self.state_path:
            env["SWIFT_GATE_STATE"] = self.state_path
        try:
            proc = subprocess.run([sys.executable, self.script], capture_output=True,
                                  timeout=40, env=env)
        except Exception as exc:
            return "unknown", {"error": type(exc).__name__}
        out = (proc.stdout or b"").decode("utf-8", "replace").strip()
        try:
            detail = json.loads(out.splitlines()[-1]) if out else {}
        except ValueError:
            detail = {}
        # Le verdict est dans la derniere ligne (JSON) ET doit etre celui du code de sortie.
        # Le code seul ment : python lui-meme sort en 2 sur un script introuvable (faux `red`),
        # en 1 sur une erreur de syntaxe (faux `yellow`).
        verdict = detail.get("verdict") if isinstance(detail, dict) else None
        if verdict not in self.CODES.values() or self.CODES.get(proc.returncode) != verdict:
            return "unknown", {"error": "reponse illisible", "exit": proc.returncode, "raw": out[-160:]}
        return verdict, detail

    def poll(self):
        verdict, detail = self._probe()
        now = time.time()
        with self.lock:
            was = self.blocking()
            self.polls += 1
            self.verdict, self.detail = verdict, detail
            self.history.append((utc(now), verdict))
            if self.hold:
                if not was and self.blocking():
                    self.pauses.append([now, None])
                    self.holds += 1
                elif was and not self.blocking() and self.pauses and self.pauses[-1][1] is None:
                    self.pauses[-1][1] = now
        return verdict

    def blocking(self):
        with self.lock:
            return self.hold and self.verdict in ("red", "unknown")

    def wait(self, stop, until=None):
        """Attend que la gate laisse partir un appel. Faux = arrete demande, ou `until`
        (deadline d'un soak, instant absolu) atteinte pendant la suspension.
        Une suspension plus longue que `max_wait` est un arret propre."""
        entered = time.time()
        while self.blocking() and not stop.stopped:
            if until is not None and time.time() >= until:
                return False
            if time.time() - entered > self.max_wait:
                stop.set("gate %s depuis plus de %g s" % (self.verdict, self.max_wait))
            time.sleep(0.25)
        return not stop.stopped

    def overlap(self, a, b):
        """Temps de suspension dans la fenetre [a, b] (instants absolus)."""
        now = time.time()
        with self.lock:
            return sum(max(0.0, min(b, now if end is None else end) - max(a, start))
                       for start, end in self.pauses)

    def start(self):
        """Un verdict AVANT le premier appel, puis une lecture par periode."""
        self.poll()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.stop.wait(self.every_s):
            self.poll()

    def summary(self):
        with self.lock:
            counts = {}
            for _, verdict in self.history:
                counts[verdict] = counts.get(verdict, 0) + 1
            return {"url": self.url, "hold": self.hold, "polls": self.polls, "counts": counts,
                    "holds": self.holds, "paused_s": round(self.overlap(0.0, time.time()), 1),
                    "history": self.history, "last": self.detail}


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


BOOKKEEPING_KEYS = ("first", "last", "readable")   # horodatages et drapeau : pas des compteurs


def counted_keys(changed):
    """Cles de COMPTAGE qui ont bouge dans /v1/usage.

    `first`/`last` sont des horodatages : une facade les reecrit a chaque ecriture de son
    fichier d'usage, appels de sonde compris (mesure 07/12 : `first` 03:53:20 -> 03:57:41
    -> 03:58:19 alors que `tasks_total` restait a 0). Ils ne disent rien d'un consommateur
    reel. Toute autre cle, inconnue comprise, compte : le doute arrete.
    """
    return [k for k in changed if k not in BOOKKEEPING_KEYS]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--engine", default="", help="base des /metrics ; defaut = /health engine_url")
    ap.add_argument("--env-file", default=r"D:\vllm-data\bench\v2_service.env")
    ap.add_argument("--key-env", default="VOLTRON_INBOUND_KEY")
    ap.add_argument("--digest", default=DIGEST)
    ap.add_argument("--bench", default="", help="chemin de bench_voltron_contracts.py")
    ap.add_argument("--ns", nargs="*", type=int, default=DEFAULT_NS,
                    help="N=1 en passe 1 = cache froid, comparable au pilote #663 (sequentiel)")
    ap.add_argument("--ns-later", nargs="*", type=int, default=None,
                    help="N des vagues des passes 2 et suivantes (defaut = --ns)")
    ap.add_argument("--plan", default="",
                    help="etapes separees par des virgules : w = une passe de vagues, "
                         "s<N>:<minutes> = un soak. Defaut : structure du 06/12 (passes, soak)")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--pass-gap-min", type=float, default=None,
                    help="minutes entre les passes (defaut : 60 sans --plan, 0 avec)")
    ap.add_argument("--soak-min", type=float, default=30.0)
    ap.add_argument("--soak-n", type=int, default=16)
    ap.add_argument("--bucket-s", type=float, default=300.0)
    ap.add_argument("--stage-c-cap", type=int, default=16)
    ap.add_argument("--fail-cap", type=float, default=0.05)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--limit-items", type=int, default=0)
    ap.add_argument("--stop-file", default=os.path.join(HERE, "campagne_624.STOP"))
    ap.add_argument("--gate-script", default="",
                    help="chemin de swift_capacity_gate.py ; vide = pas de gate")
    ap.add_argument("--gate-url", default="", help="URL des /metrics du moteur de l'etage c")
    ap.add_argument("--gate-every-s", type=float, default=60.0)
    ap.add_argument("--gate-state", default="", help="fichier d'etat de la gate (hor depot)")
    ap.add_argument("--gate-hold", action="store_true",
                    help="red/unknown SUSPENDENT la charge (defaut : verdict seulement releve)")
    ap.add_argument("--gate-max-wait-s", type=float, default=600.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", action="store_true",
                    help="validation : 16 elements, N=2/4, soak 20 s a N=4, passes espacees de 40 s")
    args = ap.parse_args()
    if args.smoke:
        args.ns, args.soak_n = [1, 2, 4], 4
        args.soak_min, args.bucket_s, args.pass_gap_min = 1 / 3.0, 10.0, 2 / 3.0
        args.limit_items, args.stage_c_cap = 16, 2
    gap = args.pass_gap_min if args.pass_gap_min is not None else (0.0 if args.plan else 60.0)
    steps = parse_plan(args.plan)
    if not steps:
        steps = [("w", None, None)]
        if args.passes >= 2 and args.soak_min > 0:
            steps.append(("s", args.soak_n, args.soak_min))
        steps += [("w", None, None)] * (args.passes - 1)
    ns_later = args.ns_later or args.ns

    bench = load_bench(args.bench)
    key = read_key(args.env_file, args.key_env)
    if not key:
        sys.exit("cle entrante introuvable : ni variable %s ni ligne dans %s -- aucune charge envoyee"
                 % (args.key_env, args.env_file))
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
    port = port_of(args.base)
    pid = find_facade_pid(port)
    nvidia_smi = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    if not os.path.isfile(nvidia_smi) and not shutil.which("nvidia-smi"):
        nvidia_smi = None
    stop = Stop(args.stop_file)
    stop.check_file()
    gate = Gate(args.gate_script, args.gate_url, args.gate_every_s, args.gate_state, args.gate_hold)
    gate.max_wait = args.gate_max_wait_s

    report = {
        "started_utc": utc(), "base": args.base, "facade_port": port, "engine": engine,
        "health": health,
        "key_sha256_12": hashlib.sha256(key.encode()).hexdigest()[:12], "caller": CALLER,
        "bench_file": bench.__file_used, "bench_sha256": bench.__digest__,
        "digest": args.digest, "digest_mtime_utc": utc(os.path.getmtime(args.digest)),
        "corpus_items": len(items), "ns": args.ns, "ns_later": ns_later, "plan": steps,
        "pass_gap_min": gap, "soak_min": args.soak_min, "soak_n": args.soak_n,
        "bucket_s": args.bucket_s, "stage_c_cap": args.stage_c_cap, "fail_cap": args.fail_cap,
        "smoke": bool(args.smoke), "facade_pid": pid,
        "usage_before": usage0, "pass_runs": [], "soaks": [],
    }
    print("campagne #624 - debut %s | cible %s | corpus=%d elements | facade_pid=%s | moteur=%s | "
          "bench_sha256=%s | cle=%s" % (report["started_utc"], args.base, len(items), pid, engine,
                                        bench.__digest__[:12], report["key_sha256_12"]), flush=True)
    print("plan : %s | buckets de %.0f s, plafond etage c = %d, gate %s" % (
        ", ".join("w" if k == "w" else "s%d:%g" % (n, m) for k, n, m in steps), args.bucket_s,
        args.stage_c_cap, ("relevee + SUSPEND sur red/unknown" if args.gate_hold else "relevee")
        if args.gate_script else "absente"), flush=True)
    if args.gate_script:
        gate.start()
        print("gate : %s %s" % (gate.verdict, gate.detail), flush=True)
    sampler = bench.Sampler(engine)
    sampler.start()
    state = {"stage_c": 0}
    state_lock = threading.Lock()

    def tracked(item, until=None):
        """Un appel de sonde, compte au fil de l'eau : etage c (plafond) et echecs en chaine.
        Apres un arret demande, plus aucun appel ne part (marque `skipped`) ; une gate qui
        suspend retient l'appel jusqu'au `green` (ou jusqu'a `until`)."""
        if stop.stopped or not gate.wait(stop, until):
            return dict(SKIPPED)
        r = client.task(item)
        if r["stage"] == "c":
            with state_lock:
                state["stage_c"] += 1
            if state["stage_c"] > args.stage_c_cap:
                stop.set("plafond etage c depasse : %d > %d appels" % (state["stage_c"], args.stage_c_cap))
        return r

    def account(results, wall):
        """Bilan d'une vague ou d'un bucket (ok/s sur la duree reelle de charge) + arrets propres."""
        if not results:
            return dict(EMPTY_SUMMARY, wall_s=round(wall, 2)), {}
        summ = bench.summarize(results, wall)
        stages = summ["stages"]
        if summ["fail_rate"] and summ["fail_rate"] > args.fail_cap:
            stop.set("%.1f %% d'echec (seuil %.0f %%)" % (100 * summ["fail_rate"], 100 * args.fail_cap))
        if state["stage_c"] > args.stage_c_cap:
            stop.set("plafond etage c depasse : %d > %d appels" % (state["stage_c"], args.stage_c_cap))
        return summ, stages

    def run_pass(index):
        rss, gpu_mem, _ = host_sample(pid, nvidia_smi)
        for n in (args.ns if index == 1 else ns_later):
            gate.wait(stop)
            if stop.stopped:
                return
            started_utc, started_ts = utc(), time.time()          # D5 : AVANT la vague
            results, wall, peaks, delta = wave(tracked, bench, sampler, engine, items, n)
            summ, stages = account(results, wall)
            moved = bench.usage_delta(usage0, client.get("/v1/usage"))
            changed = counted_keys(moved)
            ignored = sorted(set(moved) - set(changed))
            if changed:
                stop.set("compteur d'adoption bouge : %s" % changed)
            if not client.get("/health").get("engine"):
                stop.set("moteur mort (/health engine faux)")
            run = {"pass": index, "n": n, "started_utc": started_utc, "finished_utc": utc(),
                   "started_ts": round(started_ts, 3), "finished_ts": round(time.time(), 3),
                   "gate": gate.verdict, **summ,
                   "engine_peak": {g.split(":", 1)[1]: round(v, 4) for g, v in peaks.items()},
                   "engine_delta": delta, "prefix_hit_ratio": prefix_hit_ratio(delta),
                   "usage_changed_keys": changed, "usage_ignored_keys": ignored,
                   "facade_rss_kb": rss}
            report["pass_runs"].append(run)
            print("passe %d N=%-2d [%s -> %s] | %d taches en %5.1f s | %6.2f ok/s | p50 %6.3f s "
                  "p95 %7.3f s | echec %5.1f %% | etages %s | run-peak %.0f wait-peak %.0f "
                  "kv-peak %.1f %% | prefix-hit %s | usage bouge : %s" % (
                      index, n, started_utc[11:19], run["finished_utc"][11:19], summ["tasks"], wall,
                      summ["ok_per_s"], summ["p50_s"] or 0, summ["p95_s"] or 0,
                      100 * (summ["fail_rate"] or 0), stages, peaks.get(GAUGE_RUNNING, 0),
                      peaks.get(GAUGE_WAITING, 0), 100 * peaks.get(GAUGE_KV, 0),
                      run["prefix_hit_ratio"], changed or "non"), flush=True)
            if stop.stopped:
                return
            settle(bench, engine)

    def run_soak(n, minutes, index):
        started_utc = utc()
        t0 = time.time()
        deadline = t0 + minutes * 60.0
        per_worker = [[] for _ in range(n)]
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
            while gate.wait(stop, until=deadline) and time.time() < deadline:
                r = tracked(next(cyc), until=deadline)
                if r["stage"] == "skipped":
                    break          # arret demande, ou deadline atteinte pendant une suspension
                t_end = time.time() - t0
                per_worker[w].append((round(t_end - r["wall"], 3), r["wall"], r["ok"], r["stage"],
                                      r["turns"]))
                streak = 0 if r["ok"] else streak + 1
                if streak >= 5:
                    stop.set("5 echecs en chaine chez un ouvrier du soak")

        obs = threading.Thread(target=observer, daemon=True)
        obs.start()
        with ThreadPoolExecutor(max_workers=n) as ex:
            list(ex.map(worker, range(n)))
        # Duree RELATIVE du soak, mesuree a la fin des ouvriers (D1) : ni l'epoque absolue
        # du 06/12, ni la seconde d'attente de l'observateur.
        soak_end = max(0.0, min(time.time(), deadline) - t0)
        obs.join(timeout=30)
        rows = [row for out in per_worker for row in out]
        rows.sort()
        nb = int((soak_end - 1e-6) // args.bucket_s) + 1 if soak_end > 0 else 0
        if rows:
            nb = max(nb, int(max(row[0] for row in rows) // args.bucket_s) + 1)
        paused_total = gate.overlap(t0, t0 + soak_end)
        print("soak %d : %d appels en %.0f s (%.0f s suspendus par la gate) a N=%d, %s -> %s%s" % (
            index + 1, len(rows), soak_end, paused_total, n, started_utc, utc()[11:19],
            "" if stop.stopped is None else " — ARRETE : %s" % stop.stopped), flush=True)
        buckets = []
        for b in range(nb):
            sel = [row for row in rows if int(row[0] // args.bucket_s) == b]
            dicts = [{"wall": row[1], "ok": row[2], "stage": row[3], "turns": row[4]} for row in sel]
            span = bucket_span(args.bucket_s, soak_end, b)
            paused = gate.overlap(t0 + b * args.bucket_s, t0 + b * args.bucket_s + span)
            summ, stages = account(dicts, max(0.001, span - paused))
            hs = [s for s in series if int(s[0] // args.bucket_s) == b]
            rss = [s[1] for s in hs if s[1] is not None]
            gmem = [s[2] for s in hs if s[2] is not None]
            gutil = [s[3] for s in hs if s[3] is not None]
            bx = next((e for e in buckets_max if e["b"] == b), {"running": 0, "waiting": 0, "kv": 0})
            bucket = {"bucket": b, "span_s": round(span, 3), "paused_s": round(paused, 3), **summ,
                      "stage_c_total": state["stage_c"],
                      "facade_rss_mb": [round(min(rss) / 1024, 1), round(max(rss) / 1024, 1)] if rss else None,
                      "gpu_mem_mib_max": max(gmem) if gmem else None,
                      "gpu_util_mean": round(sum(gutil) / len(gutil), 1) if gutil else None,
                      "engine_peak": {k: round(v, 4) for k, v in bx.items()}}
            buckets.append(bucket)
            print("  bucket %d (%3.0f s%s) | %5d appels | %6.2f ok/s | p50 %6.3f s p95 %7.3f s | "
                  "echec %4.1f %% | etages %s | facade RSS %s Mo | GPU %s MiB / %s %% | "
                  "run-peak %.0f wait-peak %.0f kv-peak %.1f %%" % (
                      b, span, ", %3.0f s suspendus" % paused if paused >= 0.5 else "",
                      summ["tasks"], summ["ok_per_s"], summ["p50_s"] or 0, summ["p95_s"] or 0,
                      100 * (summ["fail_rate"] or 0), stages,
                      "%s->%s" % tuple(bucket["facade_rss_mb"]) if rss else "?",
                      bucket["gpu_mem_mib_max"] if gmem else "?",
                      bucket["gpu_util_mean"] if gutil else "?",
                      bx["running"], bx["waiting"], 100 * bx["kv"]), flush=True)
        # D2 : le bilan et les lignes restent attaches au soak, ARRETE ou non.
        dicts = [{"wall": row[1], "ok": row[2], "stage": row[3], "turns": row[4]} for row in rows]
        active_total = max(0.001, soak_end - paused_total)
        summ, _ = account(dicts, active_total)
        soak = {"index": index, "n": n, "soak_min": minutes, "started_utc": started_utc,
                "finished_utc": utc(), "complete": stop.stopped is None,
                "wall_s": round(soak_end, 1), "paused_s": round(paused_total, 1),
                "total": {**summ, "calls": len(rows), "wall_s": round(active_total, 1),
                          "stage_c_total": state["stage_c"]},
                "buckets": buckets, "_rows": rows}
        report["soaks"].append(soak)
        if index == 0:                      # cles du rapport d'origine (une seule soak le 06/12)
            report["soak_total"], report["soak_buckets"] = soak["total"], buckets
        print("soak %d total : %d appels en %.0f s de charge a N=%d | %.2f ok/s | p50 %.3f s p95 %.3f s"
              " | echec %.1f %% | etages %s | %s" % (
                  index + 1, summ["tasks"], active_total, n, summ["ok_per_s"], summ["p50_s"] or 0,
                  summ["p95_s"] or 0, 100 * (summ["fail_rate"] or 0), summ["stages"],
                  "complet" if soak["complete"] else "ARRETE"), flush=True)

    def wait_until(target):
        while time.time() < target and not stop.stopped:
            stop.check_file()
            time.sleep(min(5.0, max(0.1, target - time.time())))

    t_start = time.time()
    passes_done = soaks_done = 0
    try:
        for kind, n, minutes in steps:
            if stop.stopped:
                break
            if kind == "w":
                if passes_done >= 1 and gap > 0:
                    wait_until(t_start + passes_done * gap * 60.0)
                if stop.stopped:
                    break
                passes_done += 1
                print("--- passe %d a %s ---" % (passes_done, utc()), flush=True)
                run_pass(passes_done)
            elif minutes > 0:
                print("--- soak %d a %s : N=%d, %.1f min ---" % (soaks_done + 1, utc(), n, minutes),
                      flush=True)
                run_soak(n, minutes, soaks_done)
                soaks_done += 1
    finally:
        gate.stop.set()
        sampler.stop.set()
    report["finished_utc"] = utc()
    report["elapsed_s"] = round(time.time() - t_start, 1)
    report["aborted"] = stop.stopped
    report["stage_c_calls"] = state["stage_c"]
    report["facade_pid_end"] = find_facade_pid(port)
    report["gate"] = gate.summary() if args.gate_script else None
    try:
        report["usage_after"] = client.get("/v1/usage")
        moved = bench.usage_delta(usage0, report["usage_after"])
        report["usage_changed_keys_total"] = counted_keys(moved)
        report["usage_ignored_keys_total"] = sorted(set(moved) - set(report["usage_changed_keys_total"]))
    except Exception as exc:
        report["usage_after"], report["usage_changed_keys_total"] = None, ["illisible : %s" % type(exc).__name__]
        report["usage_ignored_keys_total"] = []
    soak_rows = [(s["index"], s.pop("_rows")) for s in report["soaks"]]

    print("\n| passe | N | depart | taches | ok/s | p50 s | p95 s | echec % | etages | prefix-hit |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|---|---:|")
    for r in report["pass_runs"]:
        print("| %d | %d | %s | %d | %s | %s | %s | %.1f | %s | %s |" % (
            r["pass"], r["n"], r["started_utc"][11:19], r["tasks"], r["ok_per_s"], r["p50_s"],
            r["p95_s"], 100 * (r["fail_rate"] or 0), r["stages"], r["prefix_hit_ratio"]))
    devs = []
    for n in sorted({r["n"] for r in report["pass_runs"]}):
        pts = [r for r in report["pass_runs"] if r["n"] == n]
        if len(pts) >= 2:
            oks, p50s = [p["ok_per_s"] for p in pts], [p["p50_s"] for p in pts]
            devs.append({"n": n, "passes": len(pts),
                         "ok_per_s": oks, "p50_s": p50s,
                         "ok_dev_pct": round(100 * (max(oks) - min(oks)) / max(oks), 1) if max(oks) else None,
                         "p50_dev_pct": round(100 * (max(p50s) - min(p50s)) / max(p50s), 1) if max(p50s) else None})
    report["inter_pass"] = devs
    for d in devs:
        print("ecart entre passes N=%-2d : ok/s %s (%.1f %%) | p50s %s (%.1f %%)" % (
            d["n"], d["ok_per_s"], d["ok_dev_pct"] or 0, d["p50_s"], d["p50_dev_pct"] or 0))
    if report["soaks"]:
        print("\n| soak | N | charge | appels | ok/s | p50 s | p95 s | echec % | etages | complet |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for s in report["soaks"]:
            t = s["total"]
            print("| %d | %d | %.0f s | %d | %s | %s | %s | %.1f | %s | %s |" % (
                s["index"] + 1, s["n"], t["wall_s"], t["calls"], t["ok_per_s"], t["p50_s"],
                t["p95_s"], 100 * (t["fail_rate"] or 0), t["stages"],
                "oui" if s["complete"] else "NON"))
    print("etage c : %d appels (plafond %d) | /v1/usage : %s | arrete : %s | duree %.0f min" % (
        report["stage_c_calls"], args.stage_c_cap,
        report["usage_changed_keys_total"] or "inchange (en-tete de sonde honore)",
        report["aborted"] or "non", report["elapsed_s"] / 60.0))
    if report["gate"]:
        g = report["gate"]
        print("gate : %d lectures %s, %d suspension(s), %.0f s suspendus, derniere %s" % (
            g["polls"], g["counts"], g["holds"], g["paused_s"], g["last"]), flush=True)
    if args.out:
        with io.open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
        for index, rows in soak_rows:
            suffix = ".soak.jsonl" if len(soak_rows) == 1 else ".soak%d.jsonl" % (index + 1)
            with io.open(args.out.replace(".json", suffix), "w", encoding="utf-8", newline="\n") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
        print("rapport : %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
