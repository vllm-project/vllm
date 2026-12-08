"""Montage (e) recast as a router: Voltron classifies each frozen-bench item into one of the five
sections, the harness routes by that class (code -> Mellum, the rest -> MiniCPM5) and scores the
routing against the producers' recorded verdicts. Prints codes, counts and classes -- never the key.

Usage (python -I):
  python -I voltron_router_run.py --bench <bench.py> --tsv <items.tsv> --dry-run    # size the batches
  python -I voltron_router_run.py --bench <bench.py> --tsv <items.tsv> --probe      # 3 items, raw shape
  python -I voltron_router_run.py --bench <bench.py> --tsv <items.tsv>              # full scoring
  python -I voltron_router_run.py --bench <bench.py> --tsv <items.tsv> --offline    # oracle only

The key is read from an env file (--env-file) and never printed. The TSV is the one written by
harness_select_run.py plan: id, section, and for each side the producer label and its verdict.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://192.168.0.54:5029"
CALLER = "po-2026-emb"
DATA_MAX = 20000          # facade limit on `data`
BATCH_MAX = 32            # /v1/tasks maxItems
CLASSES = ["code", "tools", "fr", "qa", "niah"]
DEFINITIONS = {
    "code": "Ecrire ou corriger une fonction Python complete qui passe des tests automatiques.",
    "tools": "Decider d'appeler ou non un outil (meteo, calculatrice, lookup, prix, commandes) et le faire avec les bons arguments.",
    "fr": "Consigne de forme en francais : nombre de phrases ou de mots, puces, traduction, conjugaison, orthographe, accentuation, JSON contraint.",
    "qa": "Question courte de connaissance ou de calcul dont la reponse est un mot ou un nombre unique verifiable.",
    "niah": "Retrouver une information precise enfouie dans un tres long document de remplissage.",
}
ROUTE = {"code": "mellum", "tools": "minicpm5", "fr": "minicpm5", "qa": "minicpm5", "niah": "minicpm5"}


def key_of(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name, _, value = line.strip().partition("=")
        if name == "VOLTRON_INBOUND_KEY":
            return value.strip().strip('"').strip("'")
    raise SystemExit("VOLTRON_INBOUND_KEY absent from %s" % path)


def post(body, key, timeout=180):
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        BASE + "/v1/tasks",
        data=payload,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "generic-client/1.0",
            "X-Voltron-Key": key,
            "X-Voltron-Caller": CALLER,
            "X-Voltron-Probe": "1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, json.loads(reply.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def load_bench(path):
    spec = importlib.util.spec_from_file_location("frozen_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def routing_text(section, item):
    if section == "code":
        return "Ecris une fonction Python `%s` : %s" % (item["name"], item["doc"])
    if section in ("tools", "fr"):
        return item["q"]
    if section == "qa":
        return item["q"] if isinstance(item, dict) else item[1]
    text = item["prompt"]                       # niah: keep the head and the question at the end
    if len(text) > DATA_MAX - 200:
        half = (DATA_MAX - 300) // 2
        text = text[:half] + "\n[...]\n" + text[-half:]
    return text


def items_of(module):
    qa = [dict(id=r[0], q=r[1]) if not isinstance(r, dict) else r for r in module.QA_ITEMS]
    return [("code", module.CODE), ("tools", module.TOOLS_ITEMS), ("fr", module.FR_ITEMS),
            ("qa", qa), ("niah", module.NIAH_ITEMS)]


def build_tasks(module):
    tasks = []
    for section, items in items_of(module):
        for item in items:
            text = routing_text(section, item)
            assert len(text) <= DATA_MAX, (item["id"], len(text))
            tasks.append(dict(id=item["id"], section=section, data=text))
    return tasks


def answer_class(result):
    """The class the facade returned, whatever wrapping it chose."""
    for key in ("answer", "classe", "class", "label"):
        value = result.get(key)
        if isinstance(value, str):
            low = value.strip().lower()
            for name in CLASSES:
                if re.search(r"\b%s\b" % name, low):
                    return name
            try:
                obj = json.loads(value)
            except ValueError:
                return None
            if isinstance(obj, dict):
                for k in ("classe", "class", "label"):
                    if isinstance(obj.get(k), str):
                        return answer_class({"answer": obj[k]})
    if isinstance(result.get("classe"), str):
        return result["classe"].strip().lower()
    return None


def score_all(results, tsv):
    """Class accuracy + routed scores, all computed on the same instrument the live run uses."""
    by_id = {r["id"]: r for r in results}
    correct = [r for r in results if r["predicted"] == r["section"]]
    print("class accuracy: %d/%d = %.1f%%" % (len(correct), len(results), 100.0 * len(correct) / len(results)))
    confusions = {}
    for r in results:
        if r["predicted"] != r["section"]:
            confusions[(r["section"], r["predicted"])] = confusions.get((r["section"], r["predicted"]), 0) + 1
    print("confusions:", sorted(confusions.items(), key=lambda kv: -kv[1]))
    print("stages:", {s: sum(1 for r in results if r["stage"] == s) for s in sorted({r["stage"] for r in results})})

    rows = []
    lines = Path(tsv).read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    for line in lines[1:]:
        if line.strip():
            rows.append(dict(zip(head, line.split("\t"))))

    def producer_ok(row, name):
        for side in ("a", "b"):
            if row["%s_label" % side].startswith(name):
                return row["%s_ok" % side] == "True"
        raise SystemExit("producer %s not found on %s" % (name, row["id"]))

    unparsed = sorted(r["id"] for r in results if r["predicted"] not in CLASSES)
    print("unparsed / unknown class: %d %s" % (len(unparsed), unparsed[:20]))

    def score(predict):
        ok = 0
        wrong = []
        defaulted = 0
        for row in rows:
            cls = predict(row)
            name = ROUTE.get(cls)
            if name is None:                    # no usable class: the default arm, never the true section
                name, defaulted = "minicpm5", defaulted + 1
            got = producer_ok(row, name)
            ok += got
            if not got:
                wrong.append((row["id"], cls, name))
        return ok, wrong, defaulted

    total, wrong, _ = score(lambda row: row["section"])                                # oracle: true section
    print("oracle routing (true section): %d/%d wrong=%s" % (total, len(rows), wrong))
    total, wrong, defaulted = score(lambda row: by_id.get(row["id"], {}).get("predicted"))
    print("voltron routing:               %d/%d wrong=%s defaulted=%d" % (total, len(rows), wrong, defaulted))
    print("mellum alone: %d/%d" % (sum(producer_ok(r, "mellum") for r in rows), len(rows)))
    print("minicpm5 alone: %d/%d" % (sum(producer_ok(r, "minicpm5") for r in rows), len(rows)))
    print("either right: %d/%d" % (sum(producer_ok(r, "mellum") or producer_ok(r, "minicpm5") for r in rows), len(rows)))
    return 1 if unparsed else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True, help="frozen bench module")
    p.add_argument("--tsv", required=True, help="per-item TSV written by harness_select_run.py plan")
    p.add_argument("--env-file", default=r"C:\Production\vllm-po2026\voltron_po2028.env")
    p.add_argument("--out", default="router-results.json")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--offline", action="store_true", help="score a perfect classifier -- validates the oracle, no network")
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()

    module = load_bench(a.bench)
    tasks = build_tasks(module)
    batches = [tasks[i:i + BATCH_MAX] for i in range(0, len(tasks), BATCH_MAX)]
    print("items=%d batches=%d sizes=%s max_data=%d" % (
        len(tasks), len(batches), [len(b) for b in batches], max(len(t["data"]) for t in tasks)))
    if a.offline:
        return score_all([dict(id=t["id"], section=t["section"], predicted=t["section"], stage="offline", ok=True,
                               detail="") for t in tasks], a.tsv)
    if a.dry_run:
        print("per-section sizes:", {s: sum(1 for t in tasks if t["section"] == s) for s in CLASSES})
        return 0

    key = key_of(a.env_file)
    print("key fingerprint:", hashlib.sha256(key.encode()).hexdigest()[:12])
    if a.probe:
        body = dict(type="classify", classes=CLASSES, class_definitions=DEFINITIONS,
                    items=[t["data"] for t in tasks[:3]])
        status, reply = post(body, key)
        print("probe HTTP", status)
        print(json.dumps(reply, ensure_ascii=False)[:3000])
        return 0

    results = []
    for index, batch in enumerate(batches):
        body = dict(type="classify", classes=CLASSES, class_definitions=DEFINITIONS,
                    items=[t["data"] for t in batch])
        status, reply = post(body, key)
        print("batch %d HTTP %s dt=%s" % (index, status, reply.get("dt_s") if isinstance(reply, dict) else "?"))
        if not isinstance(reply, dict) or "results" not in reply:
            print("UNEXPECTED:", str(reply)[:1500])
            return 2
        for task, result in zip(batch, reply["results"]):
            results.append(dict(id=task["id"], section=task["section"], predicted=answer_class(result),
                                stage=result.get("stage"), ok=result.get("ok"),
                                detail=(result.get("detail") or "")[:160]))
        print("  ok=%s failed=%s stages=%s" % (
            reply.get("ok"), reply.get("failed"),
            sorted({r["stage"] for r in reply["results"] if isinstance(r, dict)})))
    Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return score_all(results, a.tsv)


if __name__ == "__main__":
    raise SystemExit(main())
