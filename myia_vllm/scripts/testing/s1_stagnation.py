#!/usr/bin/env python3
"""S1 -- triage de stagnation, the scheduled harness of the seat po-2026:Embeddings
(mandate of 2026-12-06, jsboige/vllm#663 comment 7465270119).

A local model reads one GitHub artifact (issue or PR: body and thread) and sorts it the way the
stagnation rule sorts a point de relachement: RAS (closed, or active less than 48 h ago),
relancer, session_deep, pause, or registre when a criterion waits for the user. Each triage
carries a mechanical proof; one that fails a check is dropped, never delivered.

The rule alone decides RAS, without a model call. The model is asked only about an open artifact
with no activity for 48 h or more, where the rule admits no fourth state.

v0 collects, triages and scores. It writes nothing to GitHub nor to a dashboard: the lane reads
the artifact in full before any action and stays the actor of its own sweep.

  python -I s1_stagnation.py collect --repo jsboige/vllm --state open --out units.jsonl
  python -I s1_stagnation.py collect --repo vllm-project/vllm --numbers 63551,58813 --append u.jsonl
  python -I s1_stagnation.py run units.jsonl --gold gold.jsonl --out offline.jsonl   # gold as producer
  python -I s1_stagnation.py run units.jsonl --base-url http://127.0.0.1:5027/v1 --model <served-name>
         --env-file <path> --env-name <VARIABLE> --out results.jsonl
  python -I s1_stagnation.py score results.jsonl --gold gold.jsonl

Tests: python -m pytest myia_vllm/scripts/testing/test_s1_stagnation.py
"""
import argparse
import concurrent.futures
import difflib
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MIN_AGE_DAYS = 2.0          # the rule's own threshold: no progress for more than 48 h
STALE = ["relancer", "session_deep", "pause"]
NUDGE = ("relancer", "registre")
LENGTHS = {"evidence_quote": 400, "reason": 500, "something_new": 900, "resume_when": 400}
COPIED_MAX = 0.6            # a relance that copies this share of an earlier message is a recopy
USER_WAIT = re.compile(
    r"ask[\s_-]?user"
    r"|(?:en\s+attente|attend\w*)\s+(?:de\s+la\s+|de\s+|du\s+|des\s+|d'|le\s+|la\s+|l'|un(?:e)?\s+)?"
    r"(?:user|r[ée]ponse|arbitrage|d[ée]cision|go|verdict)\b"
    r"|arbitrage\s+user|go\s+user|verdict\s+(?:explicite\s+)?(?:du\s+)?user"
    r"|\bq-p?\d+\b|au\s+registre|registre\s+global|dashboard\s+global", re.I)
ASK = re.compile(r"\?|oui\s*/\s*non|oui\s+ou\s+non|\b[a-c]\)")
SECRET = re.compile(
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|Bearer\s+\S+"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|xox[baprs]-[A-Za-z0-9-]{10,}")
SYSTEM = """Tu tries un artefact GitHub (issue ou PR) pour le balayage de stagnation d'une lane d'agents.
- Trois sorties existent, jamais aucune : "relancer" (une communication d'initiative qui apporte du neuf : un fait, une échéance passée, une demande en forme fermée), "session_deep" (le point est re-scanné en surface à chaque cycle sans progrès : il demande une session dédiée), "pause" (une pause datée, motivée, avec sa condition de reprise : déjà écrite dans le fil, ou à consigner).
- Un critère qui attend le user vit au registre (dashboard global), jamais dans le corps d'une issue : decision = "registre".
- Une relance qui recopie un message précédent n'est pas une relance.
Tous les agents de la flotte publient sous le même compte GitHub : qui parle se lit dans le texte (signature de lane), pas dans le login.
Réponds avec un seul objet JSON, sans texte autour :
{"decision": "", "who_holds_the_ball": "", "evidence_quote": "", "reason": "", "something_new": "", "resume_when": ""}
- decision : une des valeurs permises listées plus bas.
- who_holds_the_ball : "us" (cette lane doit agir), "user", ou "other: <qui>".
- evidence_quote : copie verbatim d'un passage du fil qui justifie la décision (400 caractères au plus).
- reason : phrases simples, 500 caractères au plus.
- something_new : pour relancer et registre seulement : ce qui se passe, ce qui est demandé (oui/non ou a/b/c), ce qui arrive sans réponse ; 900 caractères au plus ; sinon "".
- resume_when : pour pause seulement, la condition de reprise ; sinon ""."""


def utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def now_or(text):
    return utc(text) if text else datetime.now(timezone.utc)


def age_days(unit, now):
    return (now - utc(unit["updated_at"])).total_seconds() / 86400.0


def is_closed(unit):
    return unit["state"] == "closed" or bool(unit.get("merged"))


def thread_parts(unit):
    parts = [unit.get("title") or "", unit.get("body") or ""]
    parts += [c.get("body") or "" for c in unit.get("comments", [])]
    parts += [r.get("body") or "" for r in unit.get("reviews", [])]
    return [p for p in parts if p]


def norm(text):
    return " ".join(text.split())


def allowed_decisions(unit, now):
    """What the rule admits for this artifact; RAS alone never needs a model."""
    if is_closed(unit) or age_days(unit, now) < MIN_AGE_DAYS:
        return ["RAS"]
    marker = USER_WAIT.search(norm(" ".join(thread_parts(unit))))
    return STALE + (["registre"] if marker else [])


def clip(text, head, tail=0):
    if len(text) <= head + tail + 200:
        return text
    return text[:head] + "\n[...]\n" + (text[-tail:] if tail else "")


def build_prompt(unit, now, max_chars=24000, lane=""):
    allow = allowed_decisions(unit, now)
    head = ["Artefact : %s %s -- %s" % (unit["kind"], unit["id"], clip(unit.get("title") or "", 300)),
            "État : %s%s. Auteur : %s. Créé : %s. Dernière activité : %s (il y a %.1f j)." % (
                unit["state"], " (fusionnée)" if unit.get("merged") else "", unit.get("author"),
                unit["created_at"], unit["updated_at"], age_days(unit, now)),
            "Labels : %s." % (", ".join(unit.get("labels") or []) or "aucun"),
            "Revues demandées à : %s." % (", ".join(unit.get("review_requested") or []) or "personne"),
            "Décisions permises : %s." % ", ".join(allow)]
    if lane:
        head.append("Lane qui balaie : %s. « us » = cette lane." % lane)
    body = clip(unit.get("body") or "", min(9000, max_chars // 2), min(3000, max_chars // 8))
    blocks, room = [], max_chars - sum(len(line) + 1 for line in head) - len(body) - 10
    for comment in reversed(unit.get("comments", [])[-8:]):       # the end of a thread decides
        block = "--- %s -- %s :\n%s" % (comment.get("author"), comment.get("created_at"),
                                        clip(comment.get("body") or "", 1800))
        if len(block) <= room:
            blocks.insert(0, block)
            room -= len(block) + 2
    for review in reversed(unit.get("reviews", [])[-5:]):
        block = "--- revue %s (%s) -- %s :\n%s" % (review.get("author"), review.get("state"),
                                                   review.get("submitted_at"), clip(review.get("body") or "", 1800))
        if len(block) <= room:
            blocks.insert(0, block)
            room -= len(block) + 2
    return "\n".join(head), "\n\n".join(["CORPS :\n" + body] + blocks)


def parse_output(raw):
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the answer")
    output = json.loads(text[start:end + 1])
    if not isinstance(output, dict):
        raise ValueError("the answer is not a JSON object")
    return output


def copied_share(draft, unit):
    """Share of the draft copied verbatim from one earlier part of the thread."""
    if len(draft) < 20:
        return 1.0
    best = 0
    for part in thread_parts(unit):
        match = difflib.SequenceMatcher(None, part, draft, autojunk=False).find_longest_match(
            0, len(part), 0, len(draft))
        best = max(best, match.size)
    return best / len(draft)


def prove(unit, output, now):
    """The mechanical proof of one triage; one failing check drops the unit."""
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    allow = allowed_decisions(unit, now)
    decision = output.get("decision")
    check("decision_allowed", decision in allow, "allowed=%s" % ",".join(allow))
    for field, limit in LENGTHS.items():
        value = output.get(field)
        check("field_" + field, isinstance(value, str) and len(value) <= limit,
              "len=%d" % len(value) if isinstance(value, str) else "absent-or-not-text")
    ball = output.get("who_holds_the_ball")
    check("field_who_holds_the_ball",
          ball in ("us", "user") or (isinstance(ball, str) and ball.startswith("other:") and len(ball) <= 80),
          "absent-or-out-of-vocabulary")
    quote = norm(output.get("evidence_quote") or "")
    check("quote_verbatim", len(quote) >= 20 and quote in norm(" ".join(thread_parts(unit))), "len=%d" % len(quote))
    draft = norm(output.get("something_new") or "")
    if decision in NUDGE:
        check("ask_closed_form", bool(ASK.search(draft)))
        copied = copied_share(draft, unit)
        check("carries_something_new", len(draft) >= 40 and copied <= COPIED_MAX, "copied_share=%.2f" % copied)
    if decision == "pause":
        check("resume_condition", len(norm(output.get("resume_when") or "")) >= 15)
    secret = SECRET.search(json.dumps(output, ensure_ascii=False))
    check("no_secret", secret is None, "pattern hit, %d chars" % len(secret.group(0)) if secret else "")
    return checks


def triage(unit, answer, now, max_chars=24000, lane=""):
    """One unit: the rule alone when it suffices, the model otherwise. A failure drops the unit."""
    record = {"id": unit["id"], "decision": None, "output": None, "proof": [], "proof_ok": False, "error": None}
    if allowed_decisions(unit, now) == ["RAS"]:
        record.update(decision="RAS", proof_ok=True, proof=[{
            "name": "mechanical", "ok": True,
            "detail": "closed or active less than %g days ago" % MIN_AGE_DAYS}])
        return record
    try:
        system, user = build_prompt(unit, now, max_chars, lane)
        record.update(answer(unit, system, user))
        output = parse_output(record.get("raw") or "")
        record["output"], record["decision"] = output, output.get("decision")
        record["proof"] = prove(unit, output, now)
    except Exception as error:                   # recorded, never raised: the other units go on
        record["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
    record["proof_ok"] = record["error"] is None and all(c["ok"] for c in record["proof"])
    return record


def secret_headers(env_file, env_name):
    """The bearer of the producer, read in-process; nothing is printed, here or later."""
    if not (env_file and env_name):
        return {}
    prefix = env_name + "="
    for line in Path(env_file).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith(prefix):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return {"Authorization": "Bearer " + value}
    raise SystemExit("%s absent from %s" % (env_name, env_file))


def model_ask(args, headers):
    def ask(unit, system, user):
        body = dict(model=args.model, temperature=args.temperature, top_p=0.95, top_k=20, seed=args.seed,
                    max_tokens=args.max_tokens,
                    messages=[dict(role="system", content=system), dict(role="user", content=user)])
        if args.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": args.thinking}
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=dict(headers, **{"Content-Type": "application/json", "User-Agent": "generic-client/1.0"}),
            method="POST")
        started = time.time()
        with urllib.request.urlopen(request, timeout=args.timeout) as reply:
            data = json.loads(reply.read().decode("utf-8", "replace"))
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return dict(raw=choice["message"].get("content") or "", latency_s=round(time.time() - started, 2),
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                    finish_reason=choice.get("finish_reason"))
    return ask


def gold_answer(gold, now):
    """The gold label replayed as a producer answer: validates the proof and the scorer."""
    def answer(unit, system, user):
        label = gold[unit["id"]]
        thread = norm(" ".join(thread_parts(unit)))
        output = dict(decision=label["decision"], who_holds_the_ball=label.get("who", "us"),
                      evidence_quote=thread[:200], reason="gold label replayed as a producer answer",
                      something_new="", resume_when="")
        if label["decision"] in NUDGE:
            output["something_new"] = ("Validation du harnais : ce message apporte un fait nouveau. "
                                       "Peux-tu répondre par oui ou non ?")
        if label["decision"] == "pause":
            output["resume_when"] = "à la prochaine collecte du harnais, condition posée le %s" % now.strftime("%Y-%m-%d")
        return dict(raw=json.dumps(output, ensure_ascii=False), latency_s=0.0, prompt_tokens=0, completion_tokens=0,
                    finish_reason="offline")
    return answer


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def report(records):
    """The proof table of a run; 0 when every unit carries its proof."""
    fails, by = {}, {}
    for record in records:
        by[str(record["decision"])] = by.get(str(record["decision"]), 0) + 1
        for check in record["proof"]:
            if not check["ok"]:
                fails[check["name"]] = fails.get(check["name"], 0) + 1
    print("units=%d proof_ok=%d decisions=%s failed_checks=%s errors=%d prompt_tokens=%d completion_tokens=%d "
          "max_latency_s=%s" % (
              len(records), sum(r["proof_ok"] for r in records), by, fails, sum(r["error"] is not None for r in records),
              sum(r.get("prompt_tokens") or 0 for r in records), sum(r.get("completion_tokens") or 0 for r in records),
              max([r.get("latency_s") or 0 for r in records] or [0])))
    return 0 if all(r["proof_ok"] for r in records) else 1


def score(args):
    """Without gold: the proof table. With gold: agreement, confusions and the two costly errors."""
    records = read_jsonl(args.results)
    code = report(records)
    if not args.gold:
        return code
    gold = {g["id"]: g for g in read_jsonl(args.gold)}
    records = [r for r in records if r["id"] in gold]
    rule = [r for r in records if any(c["name"] == "mechanical" for c in r["proof"])]
    read = [r for r in records if r not in rule]

    def agree(rows):
        return sum(r["decision"] == gold[r["id"]]["decision"] for r in rows)

    pairs = {}
    for record in read:
        want = gold[record["id"]]["decision"]
        if record["decision"] != want:
            pairs[(want, str(record["decision"]))] = pairs.get((want, str(record["decision"])), 0) + 1
    drift = [r["id"] for r in read if gold[r["id"]]["decision"] in NUDGE and r["decision"] not in NUDGE]
    spam = [r["id"] for r in read if r["decision"] in NUDGE and gold[r["id"]]["decision"] not in NUDGE]
    print("gold: units=%d agreement=%d | rule-decided units=%d, gold other than RAS on %d | model-read units=%d "
          "agreement=%d/%d = %.1f%%" % (
              len(records), agree(records), len(rule), len(rule) - agree(rule),
              len(read), agree(read), len(read), 100.0 * agree(read) / max(1, len(read))))
    print("confusions (gold -> answered):", sorted(pairs.items(), key=lambda kv: -kv[1]))
    print("accepted drift (gold %s answered otherwise): %d %s" % (" or ".join(NUDGE), len(drift), drift))
    print("relance where the gold says RAS or pause: %d %s" % (len(spam), spam))
    return 1 if code or len(drift) > args.max_drift or len(spam) > args.max_spam else 0


def run(args):
    if Path(args.out).exists():
        raise SystemExit("%s exists: a run never overwrites an earlier one" % args.out)
    units, now, lane = read_jsonl(args.units), now_or(args.now), args.lane
    if args.gold:
        gold = {g["id"]: g for g in read_jsonl(args.gold)}
        units = [u for u in units if u["id"] in gold]
        answer = gold_answer(gold, now)
    else:
        answer = model_ask(args, secret_headers(args.env_file, args.env_name))
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(lambda unit: triage(unit, answer, now, args.max_chars, lane), units))
    write_jsonl(args.out, records)
    return report(records)


def gh(path):
    proc = subprocess.run(["gh", "api", path], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit("gh api %s failed (exit %d): %s" % (path, proc.returncode, proc.stderr.strip()[-300:]))
    time.sleep(0.15)                     # the shared REST bucket: bulked reads, never a burst
    return json.loads(proc.stdout)


def gh_all(path):
    rows, page = [], 1
    while True:
        chunk = gh("%s%sper_page=100&page=%d" % (path, "&" if "?" in path else "?", page))
        rows += chunk
        if len(chunk) < 100:
            return rows
        page += 1


def build_unit(repo, item):
    """One artifact with its whole thread; the proof reads the full text, only the prompt clips."""
    number, kind = item["number"], "pr" if item.get("pull_request") else "issue"

    def who(row):
        return (row.get("user") or {}).get("login")

    unit = dict(id="%s#%d" % (repo, number), repo=repo, number=number, kind=kind, title=item.get("title") or "",
                state=item["state"], author=who(item), created_at=item["created_at"], updated_at=item["updated_at"],
                labels=[label["name"] for label in item.get("labels", [])],
                assignees=[a["login"] for a in item.get("assignees", [])], body=item.get("body") or "",
                comments=[], reviews=[], url=item["html_url"])
    if kind == "pr":
        pull = gh("repos/%s/pulls/%d" % (repo, number))
        unit.update(merged=bool(pull.get("merged")), draft=bool(pull.get("draft")),
                    review_requested=[r["login"] for r in pull.get("requested_reviewers", [])])
        unit["reviews"] = [dict(author=who(r), state=r.get("state"), submitted_at=r.get("submitted_at"), body=r.get("body") or "")
                           for r in gh_all("repos/%s/pulls/%d/reviews" % (repo, number))]
    unit["comments"] = [dict(author=who(c), created_at=c.get("created_at"), body=c.get("body") or "")
                        for c in gh_all("repos/%s/issues/%d/comments" % (repo, number))]
    return unit


def collect(args):
    """Freeze the corpus: every artifact with its body and whole thread, by REST."""
    units = {u["id"]: u for u in read_jsonl(args.append)} if args.append else {}
    for repo in args.repo:
        if args.numbers:
            items = [gh("repos/%s/issues/%d" % (repo, int(n))) for n in args.numbers.split(",")]
        else:
            items = gh_all("repos/%s/issues?state=%s&sort=updated&direction=desc" % (repo, args.state))
        for item in items:
            unit = build_unit(repo, item)
            units[unit["id"]] = unit
    ordered = [units[key] for key in sorted(units)]
    if not args.dry_run:
        write_jsonl(args.out, ordered)
    print("units=%d written=%s comments=%d reviews=%d" % (
        len(ordered), not args.dry_run, sum(len(u["comments"]) for u in ordered),
        sum(len(u["reviews"]) for u in ordered)))
    return 0


def main():
    parser = argparse.ArgumentParser(description="S1 -- triage de stagnation")
    sub = parser.add_subparsers(dest="command", required=True)

    def output(target):
        target.add_argument("--out", required=True)

    collecting = sub.add_parser("collect", help="freeze GitHub artifacts with their whole thread")
    collecting.add_argument("--repo", nargs="+", required=True)
    collecting.add_argument("--numbers", help="comma-separated issue or PR numbers; default: every artifact of the state")
    collecting.add_argument("--state", default="open", choices=("open", "closed", "all"))
    collecting.add_argument("--append", help="an earlier units file: same ids are replaced, the others kept")
    collecting.add_argument("--dry-run", action="store_true")
    output(collecting)

    running = sub.add_parser("run", help="triage every unit")
    running.add_argument("units")
    running.add_argument("--gold", help="gold labels: replayed as the producer, no model call")
    running.add_argument("--base-url")
    running.add_argument("--model")
    running.add_argument("--env-file")
    running.add_argument("--env-name")
    running.add_argument("--lane", default="", help="the lane that sweeps; it is « us » in the prompt")
    running.add_argument("--now", help="UTC time of the sweep, ISO; default: now")
    running.add_argument("--max-chars", type=int, default=24000)
    running.add_argument("--workers", type=int, default=4)
    running.add_argument("--timeout", type=int, default=600)
    running.add_argument("--max-tokens", type=int, default=4096)
    running.add_argument("--temperature", type=float, default=0.6)
    running.add_argument("--seed", type=int, default=42)
    thinking = running.add_mutually_exclusive_group()
    thinking.add_argument("--thinking", dest="thinking", action="store_true", help="send enable_thinking: true")
    thinking.add_argument("--no-thinking", dest="thinking", action="store_false", help="send enable_thinking: false")
    running.set_defaults(thinking=None)
    output(running)

    scoring = sub.add_parser("score", help="proof table, and agreement when gold is given")
    scoring.add_argument("results")
    scoring.add_argument("--gold")
    scoring.add_argument("--max-drift", type=int, default=0, help="accepted drift allowed before exit 1")
    scoring.add_argument("--max-spam", type=int, default=0, help="relances on a gold RAS or pause allowed before exit 1")
    args = parser.parse_args()
    if args.command == "run" and not args.gold and not (args.base_url and args.model):
        parser.error("run needs --base-url and --model, or --gold")
    return {"collect": collect, "run": run, "score": score}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
