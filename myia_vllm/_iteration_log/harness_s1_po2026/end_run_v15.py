#!/usr/bin/env python3
"""v15 -- two closed fields, the rule decides from the second alone.

Written before any model call (v15-preregistration.md, 2026-12-08). C4's two costly mechanisms were readings of
the last comment: a delivery report followed as if it were the decision, and a wait on a coordinator's decision
copied into a pause's condition. So the producer no longer answers one four-way question: it names what the last
comment reports delivered (`reported`, never an input to the decision) and what the NEXT step waits for and on
whom (`next`, the only input). The third class is admitted on a test, not on a keyword list: the marker already
shown in the prompt, or the producer's own `next = user`.

  python -I end_run_v15.py <s1_stagnation.py> run units.jsonl --base-url http://127.0.0.1:5027/v1 \
         --model <served-name> --env-file <path> --env-name <VARIABLE> --out results.jsonl
  python -I end_run_v15.py <s1_stagnation.py> score results.jsonl --gold gold.jsonl
"""
import argparse
import concurrent.futures
import importlib.util
import json
import sys
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

NEXTS = ("nobody", "lane", "coordinator", "outside", "user", "date", "event")
BALLS = {"nobody": "us", "lane": "us", "coordinator": "us", "outside": "other", "user": "user",
         "date": "none", "event": "none"}
FIELDS = ("reported", "next", "next_who", "next_what", "date", "evidence_ids", "reported_ids", "reason",
          "something_new")
LENGTHS = {"reported": 400, "next_what": 400, "reason": 400, "something_new": 900}
ROOM = 8000              # characters of the thread's end; the last message is always whole
PAST_WINDOW = 31         # a bare day/month this close behind us is a deadline that passed; further, it is ahead
SYSTEM = """Tu lis la fin d'un fil GitHub (issue ou PR) d'une flotte d'agents, pour le balayage de stagnation d'une lane.
Le fil est ouvert et sans activité depuis au moins 48 h. Tu remplis DEUX champs indépendants, chacun avec ses citations.
Tous les agents de la flotte publient sous le même compte GitHub : qui parle se lit dans le texte (signature de lane), pas dans le login.
Réponds avec un seul objet JSON, sans texte autour :
{"reported": "", "next": "", "next_who": "", "next_what": "", "date": "", "evidence_ids": [""], "reported_ids": [""], "reason": "", "something_new": ""}

1. "reported" : ce que le dernier message RAPPORTE de livré (un résultat, une PR fusionnée, une mesure, un rapport posté), en une phrase ; "rien de livré" s'il ne rapporte rien. Ne juge pas : rapporte seulement. 400 caractères au plus.
   "reported_ids" : de 0 à 2 passages qui portent ce compte rendu (vide si rien de livré).
2. "next" : ce qu'attend LA SUITE, et de qui. Une seule valeur :
   - "nobody" : la suite n'attend rien de personne — le point est clos, ou le fil ne nomme aucune étape suivante ;
   - "lane" : une lane de la flotte doit agir ou répondre (un GO, un claim, un travail, une réponse attendue d'une lane, y compris d'une autre machine) ;
   - "coordinator" : le coordinateur, le propriétaire d'un script ou d'un harnais, ou une lane qui doit trancher (clôturer, attribuer un créneau, arbitrer entre lanes) ;
   - "outside" : quelqu'un hors de la flotte (mainteneur amont, relecteur humain d'une PR, bot) ;
   - "user" : le propriétaire humain de la flotte doit trancher (arbitrage, GO, accès, geste qu'une personne seule peut faire, sign-off demandé au user) ;
   - "date" : une date ou une échéance fixée, sans personne à relancer avant ;
   - "event" : un événement ou une condition qu'aucune personne ne peut déclencher maintenant (une fusion amont, un correctif à paraître, une mesure à refaire quand la charge reviendra).
   "next_who" : nomme la lane, le coordinateur, la personne ou l'événement attendu, en quelques mots ; "" pour "nobody".
   "next_what" : ce que la suite attend, dans les mots du fil, en une phrase COMPLÈTE ; pour "date" et "event", la condition de reprise telle qu'écrite, avec ce qui doit arriver, pas seulement son heure ; "" pour "nobody".
   "date" : la prochaine date ou échéance que le fil fixe pour la suite, recopiée telle qu'écrite ; "" s'il n'en fixe pas.
   "evidence_ids" : de 1 à 3 passages qui portent ce que la suite attend — la demande, la pause, la condition de reprise ou l'échéance — recopiés tels qu'affichés entre crochets (C12, C13.2).

Un message peut rapporter une livraison ET nommer ce que la suite attend : les deux champs se remplissent alors tous les deux, et "next" ne recopie pas "reported".
"reprise quand X livrera" = "event". "X, livre avant le 20/12" = "lane". "en attente de la réponse de la lane Y" = "lane", pas "event".
- reason : phrases simples, 400 caractères au plus : pourquoi ce "next", pas pourquoi le fil est terminé.
- something_new : seulement si la suite attend quelqu'un ("lane", "coordinator", "outside", "user") ou si elle n'attend rien ("nobody") : ce qui se passe, ce qui est demandé, ce qui arrive sans réponse, terminé par une question à laquelle on répond par oui/non ou un choix a/b/c ; 900 caractères au plus ; sinon ""."""

HOW_TO_FIX = {
    "evidence_anchored": "les identifiants de passages ne conviennent pas : donne de 1 à 3 identifiants différents, "
                         "recopiés tels qu'ils sont affichés entre crochets dans le fil (C12, C13.2...).",
    "ask_closed_form": "something_new ne porte pas de demande en forme fermée : termine-la par une question à laquelle "
                       "on répond par oui/non, ou par un choix a/b/c.",
    "carries_something_new": "something_new recopie un message précédent : dis ce qui est demandé en tes propres mots.",
    "resume_condition": "la condition est vide : écris ce qui lèvera l'attente, dans les mots du fil.",
    "date_readable": "la date ne se lit pas : recopie-la telle qu'écrite dans le fil (08/12, 2026-12-19), ou laisse \"\".",
    "no_secret": "le texte contient un motif de secret : retire-le.",
    "field": "corrige ce champ : présent, texte, dans la limite de taille demandée.",
}


def load(path):
    spec = importlib.util.spec_from_file_location("s1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def when(match, today):
    """The date a match names: a bare day/month is its occurrence nearest today (behind inside the window, ahead otherwise)."""
    y, m, d, d2, m2, y2, d3, m3 = match.groups()
    if y:
        return date(int(y), int(m), int(d))
    if y2:
        return date(int(y2), int(m2), int(d2))
    for year in (today.year, today.year + 1):
        try:
            day = date(year, int(m3), int(d3))
        except ValueError:
            return None
        if day >= today - timedelta(days=PAST_WINDOW):
            return day
    return day


def deadline_passed(kept, now):
    """A deadline phrase introduces a date in the thread's last message and every such date is behind us:
    the wait ran out. Read in the thread, not in the date the producer copied."""
    if not kept:
        return False
    last = kept[-1][0].split(".")[0]
    days = [day for pid, text in kept if pid.split(".")[0] == last
            for match in DATE.finditer(text) if s1.EXPIRY.search(text[max(0, match.start() - 28):match.start()])
            for day in [when(match, now.date())] if day]
    return bool(days) and max(days) < now.date()


def latest(unit, room=ROOM):
    """The thread's end, oldest first. The last message is whole, cut at a paragraph boundary if needed:
    a lone markdown heading (B14) is not a passage that can carry the wait."""
    allp = [p for p in s1.passages(unit) if p[0][0] == "C"] or s1.passages(unit)
    kept, used = [], 0
    for pid, text in reversed(allp):
        if kept and used + len(text) + len(pid) + 80 > room:
            break
        kept.append((pid, text))
        used += len(text) + len(pid) + 80
    kept = kept[::-1]
    last = kept[-1][0].split(".")[0]
    start = next(i for i, (pid, _) in enumerate(kept) if pid.split(".")[0] == last)
    before, tail = kept[:start], kept[start:]
    total = sum(len(text) + len(pid) + 80 for pid, text in tail)
    if total > room:
        text = tail[-1][1]
        paragraphs = text.split("\n\n")
        selected = []
        for paragraph in reversed(paragraphs):
            if selected and sum(len(p) for p in selected) + len(paragraph) > room:
                break
            selected.append(paragraph)
        tail[-1] = (tail[-1][0], "\n\n".join(reversed(selected)))
    return before + tail


def build(unit, now, lane=""):
    system = SYSTEM
    head = ["Artefact : %s %s -- %s" % (unit["kind"], unit["id"], s1.clip(unit.get("title") or "", 300)),
            "Aujourd'hui : %s (UTC). Le fil a %d commentaires." % (now.strftime("%Y-%m-%d"), len(unit["comments"])),
            "Dernière activité : %s (il y a %.1f j)." % (unit["updated_at"], s1.age_days(unit, now))]
    if lane:
        head.append("Lane qui balaie : %s. « us » = cette lane." % lane)
    numbers, unanswered = s1.relances(unit)
    stamps = ", ".join("C%d du %s" % (k, (unit["comments"][k - 1].get("created_at") or "?")[:10]) for k in numbers)
    head.append("Relances déjà dans le fil : %s." % (
        "%d (%s)%s" % (len(numbers), stamps, ", sans réponse depuis la dernière" if unanswered else "")
        if numbers else "aucune"))
    for pid, sentences in s1.signals(unit, limit=2, marker=s1.ASK_USER_FORM):
        head.append("Choix mis au user [%s] : %s -- un passage du fil y répond-il déjà ?" % (
            pid, " … ".join(s1.around(sentence, s1.ASK_USER_FORM) for sentence in sentences)))
    kept = latest(unit)
    blocks, source = [], None
    for pid, text in kept:
        group = pid.split(".")[0] if pid[0] in "CR" else pid[0]
        if group != source:
            if group[0] == "C":
                row = unit["comments"][int(group[1:]) - 1]
                blocks.append("--- %s -- %s :" % (row.get("author"), row.get("created_at")))
            elif group[0] == "R":
                row = (unit.get("reviews") or [])[int(group[1:]) - 1]
                blocks.append("--- revue %s (%s) -- %s :" % (row.get("author"), row.get("state"), row.get("submitted_at")))
            else:
                blocks.append("TITRE :" if group == "T" else "CORPS :")
            source = group
        blocks.append("[%s] %s" % (pid, text))
    user = "\n\n".join(["\n".join(head), "FIN DU FIL, du plus ancien au plus récent :", "\n".join(blocks)])
    return system, user, [pid for pid, _ in kept]


def registry_admitted(unit, state, now):
    """The third class on a test, not on a keyword list: a user choice already shown in the prompt, a wait the
    thread states on a user decision, or the producer's own `next = user`. Recorded per unit."""
    return bool(s1.signals(unit, limit=1, marker=s1.ASK_USER_FORM)
                or s1.USER_WAIT.search(s1.norm(" ".join(s1.thread_parts(unit))))
                or state.get("next") == "user")


def decide(state, unit, now, allow):
    """The rule reads `next` alone. `reported` is never an input: naming the delivery is what stops the producer
    from following it."""
    nxt = state.get("next")
    if nxt == "user":
        return ("registre" if "registre" in allow else "pause"), "user"
    if nxt in ("lane", "coordinator", "outside"):
        who = "other" if nxt == "outside" else "us"
        if s1.relances(unit)[1] >= s1.RELANCE_REPEAT:
            return "session_deep", who
        return "relancer", who
    if nxt == "date":
        return (("relancer", "us") if deadline_passed(latest(unit), now) else ("pause", "us"))
    if nxt == "event":
        return "pause", "us"
    if nxt == "nobody":
        return "relancer", "us"
    return "relancer", "us"          # an unreadable answer never parks a thread


def prove(unit, state, decision, ids, allow):
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    check("decision_allowed", decision in allow, "decision=%s" % decision)
    asked, known = state.get("evidence_ids"), [i for i in state.get("evidence_ids") or [] if i in ids]
    check("evidence_anchored", isinstance(asked, list) and 1 <= len(asked) <= s1.EVIDENCE_MAX_COUNT
          and len(known) == len(asked) and len(set(known)) == len(known),
          "%d/%d known" % (len(known), len(asked) if isinstance(asked, list) else 0))
    reported = state.get("reported_ids") or []
    check("reported_anchored", isinstance(reported, list) and len(reported) <= 2
          and all(isinstance(i, str) and i in ids for i in reported) and len(set(reported)) == len(reported),
          "%d ids" % len(reported) if isinstance(reported, list) else "not-a-list")
    for field, limit in LENGTHS.items():
        value = state.get(field)
        check("field_" + field, isinstance(value, str) and len(value) <= limit,
              "len=%d" % len(value) if isinstance(value, str) else "absent-or-not-text")
    if s1.norm(state.get("date") or ""):
        check("date_readable", bool(s1.DATE.search(state["date"])))
    draft = s1.norm(state.get("something_new") or "")
    if decision in s1.NUDGE:
        check("ask_closed_form", bool(s1.ASK.search(draft)))
        check("carries_something_new", len(draft) >= 40 and s1.copied_share(draft, unit) <= s1.COPIED_MAX,
              "copied_share=%.2f" % s1.copied_share(draft, unit))
    if decision == "pause":
        check("resume_condition", len(s1.norm(state.get("next_what") or "")) >= 15)
    secret = s1.SECRET.search(json.dumps(state, ensure_ascii=False))
    check("no_secret", secret is None, "pattern hit, %d chars" % len(secret.group(0)) if secret else "")
    return checks


NOW = None            # set by run(): one clock for the whole pass


def advice(checks):
    return "\n".join("- %s : %s" % (c["name"], HOW_TO_FIX.get(c["name"], HOW_TO_FIX["field"])) for c in checks if not c["ok"])


def triage(unit, ask, repairs, lane):
    now = NOW
    allow = s1.allowed_decisions(unit, now)
    # `registre` is admitted on a test, not on the harness's keyword regex: a user choice already shown in the
    # prompt, a wait on a user decision the thread states, or the producer's own `next = user` (re-read after
    # each answer, in decide).
    if registry_admitted(unit, {}, now) and "registre" not in allow:
        allow = allow + ["registre"]
    record = {"id": unit["id"], "decision": None, "output": None, "evidence": [], "proof": [], "proof_ok": False,
              "error": None, "first_pass_ok": None, "first_decision": None, "repairs": 0, "allowed": allow}
    if allow == ["RAS"]:
        record.update(decision="RAS", proof_ok=True, first_pass_ok=True, first_decision="RAS", proof=[{
            "name": "mechanical", "ok": True, "detail": "closed or active less than %g days ago" % s1.MIN_AGE_DAYS}])
        return record
    try:
        system, user, ids = build(unit, now, lane)
        turns = [dict(role="system", content=system), dict(role="user", content=user)]
        raw = ask(turns, ids)
        record.update(raw, gate=[raw.get("gate")])
        state = s1.parse_output(raw["raw"])
        decision, ball = decide(state, unit, now, allow)
        checks = prove(unit, state, decision, ids, allow)
        record["first_decision"], record["first_pass_ok"] = decision, all(c["ok"] for c in checks)
        first = state, decision, ball, checks
        for _ in range(repairs):
            if all(c["ok"] for c in checks):
                break
            turns = turns + [dict(role="assistant", content=raw["raw"]), dict(role="user", content=advice(checks))]
            raw = ask(turns, ids)
            record["repairs"] += 1
            record["gate"].append(raw.get("gate"))
            record["raw"], record["finish_reason"] = raw["raw"], raw.get("finish_reason")
            for field in ("prompt_tokens", "completion_tokens", "latency_s"):
                record[field] = round((record.get(field) or 0) + (raw.get(field) or 0), 2)
            try:
                state = s1.parse_output(raw["raw"])
            except ValueError:
                continue               # the repair did not parse: the failed proof stands
            decision, ball = decide(state, unit, now, allow)
            checks = prove(unit, state, decision, ids, allow)
            if decision != record["first_decision"]:
                state, decision, ball, checks = first   # asked about a field, it read the thread again: the first reading stands
                record["repair_dropped"] = True
                break
        cited = [i for i in state.get("evidence_ids") or [] if i in ids]
        output = dict(state, decision=decision, ball=BALLS.get(ball, "us"), ball_who=state.get("next_who") or "",
                      resume_when=state.get("next_what", "") if decision == "pause" else "",
                      something_new=state.get("something_new", "") if decision in s1.NUDGE else "")
        record.update(output=output, decision=decision, proof=checks,
                      registry_admitted=registry_admitted(unit, state, now),
                      evidence=[dict(id=pid, text=text) for pid, text in s1.passages(unit) if pid in cited])
    except Exception as error:         # recorded, never raised: the other units go on
        record["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
    record["proof_ok"] = record["error"] is None and all(c["ok"] for c in record["proof"])
    return record


def model_ask(args, headers):
    def ask(turns, ids):
        text = {"type": "string"}
        schema = {"type": "object", "additionalProperties": False, "required": list(FIELDS), "properties": {
            "reported": text, "next": {"type": "string", "enum": list(NEXTS)}, "next_who": text,
            "next_what": text, "date": text,
            "evidence_ids": {"type": "array", "items": {"type": "string", "enum": ids}, "minItems": 1,
                             "maxItems": s1.EVIDENCE_MAX_COUNT},
            "reported_ids": {"type": "array", "items": {"type": "string", "enum": ids}, "maxItems": 2},
            "reason": text, "something_new": text}}
        body = dict(model=args.model, temperature=args.temperature, top_p=0.95, top_k=20, seed=args.seed,
                    max_tokens=args.max_tokens, messages=turns,
                    response_format={"type": "json_schema", "json_schema": {"name": "end_state", "strict": True,
                                                                            "schema": schema}})
        if args.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": args.thinking}
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=dict(headers, **{"Content-Type": "application/json", "User-Agent": "generic-client/1.0"}),
            method="POST")
        for attempt in (1, 2):
            started = time.time()
            try:
                with urllib.request.urlopen(request, timeout=args.timeout) as reply:
                    data = json.loads(reply.read().decode("utf-8", "replace"))
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return dict(raw=choice["message"].get("content") or "", latency_s=round(time.time() - started, 2),
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                    finish_reason=choice.get("finish_reason"), gate=None)
    return ask


def run(args):
    global s1, DATE, NOW
    s1, DATE = load(args.s1), None
    DATE = s1.DATE
    if Path(args.out).exists():
        raise SystemExit("%s exists: a run never overwrites an earlier one" % args.out)
    units = s1.read_jsonl(args.units)
    NOW = s1.now_or(args.now)
    units = [u for u in units if s1.allowed_decisions(u, NOW) != ["RAS"]]
    ask = model_ask(args, s1.secret_headers(args.env_file, args.env_name))
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(lambda unit: triage(unit, ask, args.repairs, args.lane), units))
    s1.write_jsonl(args.out, records)
    return s1.report(records)


def status(r):
    if r["error"]:
        return "ERROR " + r["error"][:90]
    if r["proof_ok"]:
        return "delivered"
    return "HELD: " + ",".join(c["name"] for c in r["proof"] if not c["ok"])


def show(args):
    """One line per unit: gold, the state the producer named, the decision the rule drew, whether it was delivered."""
    s1 = load(args.s1)
    records = s1.read_jsonl(args.results)
    gold = {g["id"]: g for g in s1.read_jsonl(args.gold)} if args.gold else {}
    short = {"relancer": "rel", "pause": "pau", "registre": "reg", "session_deep": "deep", None: "None"}
    agree = total = 0
    for r in sorted(records, key=lambda r: r["id"]):
        want = gold.get(r["id"], {}).get("decision")
        o = r.get("output") or {}
        ok = want == r["decision"]
        agree, total = agree + bool(ok), total + bool(want)
        print("%-34s %-4s %-4s%s | %-8s %-5s %-10s user=%-3s | %s" % (
            r["id"], short.get(want, "?"), short.get(r["decision"]), " " if ok else "!" if want else " ",
            o.get("next"), o.get("next_who") or "-", (o.get("date") or "-")[:10],
            "reg" if r.get("registry_admitted") else "-",
            status(r)))
    print("agreement %d/%d = %.1f%%" % (agree, total, 100.0 * agree / max(1, total)))
    return 0


def main():
    parser = argparse.ArgumentParser(description="v15 -- two closed fields; the rule decides from the second alone")
    parser.add_argument("s1", help="path of s1_stagnation.py")
    sub = parser.add_subparsers(dest="command", required=True)
    running = sub.add_parser("run")
    running.add_argument("units")
    running.add_argument("--base-url", required=True)
    running.add_argument("--model", required=True)
    running.add_argument("--env-file")
    running.add_argument("--env-name")
    running.add_argument("--lane", default="")
    running.add_argument("--now")
    running.add_argument("--workers", type=int, default=4)
    running.add_argument("--timeout", type=int, default=900)
    running.add_argument("--max-tokens", type=int, default=16384)
    running.add_argument("--temperature", type=float, default=0.6)
    running.add_argument("--seed", type=int, default=42)
    running.add_argument("--repairs", type=int, default=1)
    thinking = running.add_mutually_exclusive_group()
    thinking.add_argument("--thinking", dest="thinking", action="store_true")
    thinking.add_argument("--no-thinking", dest="thinking", action="store_false")
    running.set_defaults(thinking=None)
    running.add_argument("--out", required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("results")
    scoring.add_argument("--gold")
    scoring.add_argument("--max-drift", type=int, default=0)
    scoring.add_argument("--max-spam", type=int, default=0)
    showing = sub.add_parser("show")
    showing.add_argument("results")
    showing.add_argument("--gold")
    args = parser.parse_args()
    if args.command == "run":
        return run(args)
    if args.command == "score":
        return load(args.s1).score(args)
    return show(args)


if __name__ == "__main__":
    sys.exit(main())
