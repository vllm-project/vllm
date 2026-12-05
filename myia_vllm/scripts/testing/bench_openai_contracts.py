#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The voltron contract loads against ANY OpenAI-compatible chat endpoint.

Same tasks as ``bench_voltron_contracts.py`` (built by the same builders, so the
two benches send identical work), another door: ``POST /v1/chat/completions``
with one user message per task. Any model served behind an OpenAI-compatible
API can therefore be measured on the same loads as the harness, with no harness
and no ``X-Voltron-Probe`` header.

The judge is deterministic and lives here, not in the model's answer: a task is
``ok`` only when every expected value is found in the answer (see ``judge``).
That is a necessary condition, not a schema check — a model that answers in
prose instead of JSON still passes if the values are right, and a wrong value
that happens to contain an expected digit can pass. Treat ``ok`` as "the values
came back", never as "the answer is correct".

Outcome per task: ``ok`` / ``wrong`` / ``empty`` / ``reasoning-only`` /
``shape`` (an answer of an unexpected form) / ``no-choice`` / ``http_<code>`` /
``unparsable`` / ``transport``. A ``shape`` answer counts as a failure, with
its reason in the report, and never stops the run.

``fold`` + ``found`` are tuned to THIS bench's short values. Do not reuse them
to compare two real readings (vllm#662, review 6158141849: escaped JSON,
accents, spacing and decimal commas raise false alarms; short needles match
inside words). Parse both answers and compare decoded values instead.

    python bench_openai_contracts.py --base http://host:8000 --model some-model
    python bench_openai_contracts.py --base http://192.168.0.50:3000 --model frognano-4b \\
        --contracts classify extract --ns 1 8 --out D:\\\\some\\\\report.json

The key is read from ``--key-env`` (default OPENAI_API_KEY) or, if absent, by
regex from ``--env-file``; no Authorization header is sent when there is none.
It is never printed: only its sha256[:12]. An echoed key in an error body is
scrubbed from ``detail`` before it reaches the report, and a non-numeric
``usage.completion_tokens`` is dropped rather than summed. Results go to
``--out`` as JSON (never inside the repository: they carry the seat's
measurements). Each run keeps ``stages`` and ``failures`` (per-stage reasons,
capped at 200 distinct texts, no answers or prompts), so a failing report still
says why. The printed banner and the report carry ``--base``: keep them out of
public issues.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def secret_of(headers):
    """The credential the client presents, so any echo of it can be scrubbed."""
    for name, value in (headers or {}).items():
        if name.lower() == "authorization" and isinstance(value, str):
            parts = value.split(None, 1)
            return parts[1].strip() if len(parts) == 2 else ""
    return ""


def scrub(text, secret):
    return text.replace(secret, "<key>") if secret and secret in text else text

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_voltron_contracts as vc  # noqa: E402

CONTRACTS = ("classify", "numbers", "extract", "diff")
INSTRUCTIONS = {
    "classify": 'Classe ce ticket dans une de ces classes : incident, demande, reclamation. '
                'Reponds uniquement par un JSON : {"classe": "<la classe>"}.',
    "numbers": "Recopie ce rapport, puis ecris deux phrases qui citent les trois nombres demandes. "
               "Reponds uniquement par un JSON : {\"rapport\": \"<tes deux phrases>\"}.",
    "extract": "Extrais de ce texte les champs demandes, avec leurs valeurs exactement telles "
               "qu'elles y sont ecrites. Reponds uniquement par un JSON dont les cles sont les "
               "champs demandes.",
    "diff": "Ces deux configurations JSON different sur trois cles. Reponds uniquement par un "
            "JSON : {\"cles_modifiees\": [\"<cle>\", \"<cle>\", \"<cle>\"]}.",
}


def fold(text):
    """Lower-case and accent-free, so that JSON escaping and casing do not count."""
    return unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()


def found(haystack, needle):
    """Substring, and a whole number for a purely numeric value (12 must not match 120)."""
    n = fold(needle).strip()
    if not n:
        return False
    if n.isdigit():
        return re.search(r"(?<!\d)" + n + r"(?!\d)", haystack) is not None
    return n in haystack


def expected(contract, i):
    """The values the answer must carry, computed from the same builder inputs."""
    if contract == "classify":
        return [vc.CLASSES[i % len(vc.CLASSES)]]
    if contract == "numbers":
        return vc.numbers_task(i)["numbers"]
    if contract == "extract":
        if i % 2:
            return [f"INC-{4400 + i}", vc.PRIORITIES[i % 3], vc.SERVICES[i % 5],
                    f"{3 + i % 20} jours", vc.TEAMS[i % 4]]
        return [f"{7 + i % 12}h", f"{9 + i % 12}h", str(120 + i * 7), str(i % 15),
                vc.SERVICES[(i + 2) % 5]]
    a, b = json.loads(vc.diff_task(i)["a"]), json.loads(vc.diff_task(i)["b"])
    return [k for k in a if a[k] != b[k]]


def judge(contract, i, answer):
    """-> (ok, missing values). For classify the two other classes must be absent."""
    hay = fold(answer)
    missing = [v for v in expected(contract, i) if not found(hay, v)]
    if contract == "classify":
        wanted = expected(contract, i)[0]
        missing += ["!" + c for c in vc.CLASSES if c != wanted and fold(c) in hay]
    return not missing, missing


def build(contract, i, model, max_tokens, temperature, template_kwargs):
    task = vc.BUILDERS[contract](i)
    data = {k: v for k, v in task.items() if k != "type"}
    body = {
        "model": model, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "Tu reponds en JSON strict, sans aucun texte autour."},
            {"role": "user", "content": INSTRUCTIONS[contract] + "\n\n" + json.dumps(
                data, ensure_ascii=False)},
        ],
    }
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    return body


def answer_text(payload):
    """The answer, or (text, stage) when it cannot be used."""
    try:
        message = payload["choices"][0]["message"]
    except Exception:
        return None, "no-choice"
    if not isinstance(message, dict):
        return None, "shape"
    text = message.get("content")
    if isinstance(text, list):  # some servers return content parts
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    if text is not None and not isinstance(text, str):
        return None, "shape"
    if fold(text).strip():
        return text, "answer"
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and fold(value).strip():
            return value, "reasoning-only"
    return None, "empty"


class Client:
    def __init__(self, base, headers, timeout, model, max_tokens, temperature, template_kwargs):
        self.base, self.headers, self.timeout = base.rstrip("/"), headers, timeout
        self.secret = secret_of(headers)
        self.model, self.max_tokens = model, max_tokens
        self.temperature, self.template_kwargs = temperature, template_kwargs

    def send(self, item):
        contract, i = item
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(build(contract, i, self.model, self.max_tokens,
                                  self.temperature, self.template_kwargs),
                            ensure_ascii=False).encode("utf-8"),
            headers={**self.headers, "Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw, status = resp.read(), resp.status
        except urllib.error.HTTPError as exc:
            raw, status = exc.read(), exc.code
        except Exception as exc:
            return {"contract": contract, "wall": time.perf_counter() - t0, "ok": False,
                    "stage": "transport", "served": "", "detail": f"{type(exc).__name__}: {exc}"[:200]}
        wall = time.perf_counter() - t0
        out = {"contract": contract, "wall": wall, "ok": False, "stage": "", "served": "",
               "detail": ""}
        if status != 200:
            out["stage"] = f"http_{status}"
            # Scrub before truncating. Cutting at 160 bytes first would leave a
            # recognisable prefix of the key in ``detail`` whenever the key
            # straddles that byte. The window only has to cover the retained
            # cut: 160 characters is at most 640 bytes, so 4 KiB always holds
            # any occurrence that survives truncation.
            body = raw[:4096].decode("utf-8", "replace")
            out["detail"] = scrub(body, self.secret)[:160]
            return out
        try:
            payload = json.loads(raw.decode("utf-8", "replace"))
        except Exception as exc:
            out["stage"], out["detail"] = "unparsable", f"{type(exc).__name__}: {exc}"[:200]
            return out
        # A last resort: "any OpenAI-compatible endpoint" also means shapes this
        # client did not expect. One such answer must count as a failure, not
        # stop the run before the report is written.
        try:
            text, stage = answer_text(payload)
            out["served"] = str(payload.get("model") or "")
            usage = payload.get("usage") or {}
            v = usage.get("completion_tokens")
            # A non-numeric count (a string, a dict) must not reach sum() below.
            out["completion_tokens"] = v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
        except Exception as exc:
            out["stage"], out["detail"] = "shape", f"{type(exc).__name__}: {exc}"[:200]
            return out
        if text is None or stage != "answer":
            out["stage"] = stage
            out["detail"] = "no usable answer: " + stage
            return out
        ok, missing = judge(contract, i, text)
        out["ok"], out["stage"] = ok, "ok" if ok else "wrong"
        out["detail"] = "missing: " + ", ".join(missing)[:160]
        return out


def failure_details(results, limit=200):
    """Per-stage failure reasons, so the report says WHY a run failed.

    ``Client.send`` fills ``detail`` on every failing path (transport, HTTP
    status, unparsable body, empty/reasoning-only answer, missing values);
    ``summarize`` only counts the stages. Keep the reasons themselves, without
    answers or prompts, grouped by stage so a report stays small.
    """
    by_stage = {}
    for r in results:
        if r["ok"]:
            continue
        stage = r.get("stage") or "?"
        text = (r.get("detail") or "").strip()
        key = text or "-"
        bucket = by_stage.setdefault(stage, {})
        if key not in bucket and len(bucket) >= limit:
            key = "<more>"
        entry = bucket.setdefault(key, {"n": 0, "contracts": {}})
        entry["n"] += 1
        contract = r.get("contract") or "?"
        entry["contracts"][contract] = entry["contracts"].get(contract, 0) + 1
    return by_stage


def summarize(results, wall):
    ok = [r for r in results if r["ok"]]
    stages, served = {}, {}
    for r in results:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
        served[r["served"] or "-"] = served.get(r["served"] or "-", 0) + 1
    walls = sorted(r["wall"] for r in results)
    ok_walls = sorted(r["wall"] for r in ok)
    def q(vals, p):
        v = vc.pct(vals, p)
        return round(v, 3) if v is not None else None
    tokens = [r["completion_tokens"] for r in results if r.get("completion_tokens") is not None]
    return {
        "tasks": len(results), "wall_s": round(wall, 2),
        "tasks_per_s": round(len(results) / wall, 2) if wall else 0.0,
        "ok_per_s": round(len(ok) / wall, 2) if wall else 0.0,
        "fail_rate": round(1 - len(ok) / len(results), 4) if results else None,
        "p50_s": q(walls, 0.50), "p95_s": q(walls, 0.95),
        "p50_ok_s": q(ok_walls, 0.50), "p95_ok_s": q(ok_walls, 0.95),
        "stages": dict(sorted(stages.items(), key=lambda kv: -kv[1])),
        "failures": failure_details(results),
        "served": served,
        "completion_tokens_mean": round(sum(tokens) / len(tokens), 1) if tokens else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="OpenAI-compatible base, e.g. http://host:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-env", default="OPENAI_API_KEY")
    ap.add_argument("--env-file", default="")
    ap.add_argument("--contracts", nargs="*", default=list(CONTRACTS))
    ap.add_argument("--ns", nargs="*", type=int, default=[1, 8, 32])
    ap.add_argument("--tasks-per-worker", type=int, default=3)
    ap.add_argument("--min-tasks", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--chat-template-kwargs", default="",
                    help='JSON object sent as chat_template_kwargs, e.g. \'{"enable_thinking": false}\'')
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--pause-s", type=float, default=2.0, help="pause between two runs")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    for c in args.contracts:
        if c not in CONTRACTS:
            sys.exit(f"unknown contract: {c}")
    try:
        template_kwargs = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None
    except ValueError as exc:
        sys.exit(f"--chat-template-kwargs is not JSON: {exc}")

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
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    client = Client(args.base, headers, args.timeout, args.model, args.max_tokens,
                    args.temperature, template_kwargs)
    print(f"base={args.base} model={args.model} "
          f"key_sha256_12={hashlib.sha256(key.encode()).hexdigest()[:12] if key else '-'} "
          f"chat_template_kwargs={template_kwargs}", flush=True)

    report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "base": args.base, "model": args.model, "max_tokens": args.max_tokens,
              "temperature": args.temperature, "chat_template_kwargs": template_kwargs,
              "tasks_per_worker": args.tasks_per_worker, "min_tasks": args.min_tasks,
              "runs": []}

    def execute(label, n, stream, extra=None):
        total = max(args.min_tasks, args.tasks_per_worker * n)
        seq = [next(stream) for _ in range(total)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(client.send, seq))
        wall = time.perf_counter() - t0
        run = {"label": label, "n": n, "started_utc": time.strftime("%H:%M:%SZ", time.gmtime()),
               **summarize(results, wall)}
        if extra:
            for sub in extra:
                part = [r for r in results if r["contract"] == sub]
                run[f"{sub}_p50_s"] = summarize(part, wall)["p50_s"]
                run[f"{sub}_fail_rate"] = summarize(part, wall)["fail_rate"]
        report["runs"].append(run)
        print(f"{label:>9} N={n:>2} | {run['tasks']:>3} tasks in {wall:>6.1f}s | "
              f"{run['ok_per_s']:>6.2f} ok/s | p50 {run['p50_s']:>6.3f}s p95 {run['p95_s']:>7.3f}s | "
              f"fail {100 * (run['fail_rate'] or 0):>5.1f}% | {run['stages']} | "
              f"served {run['served']} | tokens {run['completion_tokens_mean']}", flush=True)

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

    plan = [(contract, n, cycler(contract), None) for contract in args.contracts for n in args.ns]
    if len(args.contracts) > 1:
        plan += [("mix", n, mixer(), tuple(args.contracts)) for n in args.ns]
    for place, (label, n, stream, extra) in enumerate(plan):
        if place and args.pause_s:  # between two runs: never before the first, nor after the last
            time.sleep(args.pause_s)
        execute(label, n, stream, extra)

    print("\n| contract | N | ok/s | p50 s | p95 s | fail % | stages |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for r in report["runs"]:
        print(f"| {r['label']} | {r['n']} | {r['ok_per_s']} | {r['p50_s']} | {r['p95_s']} | "
              f"{100 * (r['fail_rate'] or 0):.1f} | {r['stages']} |")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print("results:", args.out)


if __name__ == "__main__":
    main()
