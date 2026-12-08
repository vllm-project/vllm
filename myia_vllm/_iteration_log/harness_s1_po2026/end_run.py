#!/usr/bin/env python3
"""v14 -- the model reads the END of the thread and names its state; the rule decides.

Arm x is the first measured form. Arm y is what the x errors on BL-24 asked for (2026-12-07): the producer
said "user" for 4 demands addressed to lanes (2 of them then fell to "pause" because "registre" was not
allowed), copied the date of a state line into "date" (a past date ends a wait), and answered "oui" to
"asked_user" on 3 units where no user decision was asked (while missing the one gold "registre" of the
body). So arm y: says who "user" is, drops "asked_user", keeps a wait for the user only where the rule
itself admits "registre", and ends a wait on a deadline read in the last message, not on the copied date.

An experiment on BL-24 (in-sample since 2026-12-07): measured on v13, the producer answers "pause"
almost every time the head carries a "Signal de pause" line and "relancer" every time it does not,
whatever the gold; the marker itself is wrong on 4 of 7 and misses 3 pauses of 6. The gold reasons
all read the latest state of the thread. So the producer is asked one narrow thing -- how the thread
ends (demande / attente / reponse), who it waits for, the date it fixes -- on the last messages only,
and the decision is a rule over that answer. Records and scoring are those of s1_stagnation.py.

Kept beside NOTES.md; run from the worktree root:
  python -I myia_vllm/_iteration_log/harness_s1_po2026/end_run.py <s1_stagnation.py> run units.jsonl --base-url http://127.0.0.1:5027/v1 \
         --model <served-name> --env-file <path> --env-name <VARIABLE> --out results.jsonl
  python -I end_run.py <s1_stagnation.py> score results.jsonl --gold gold.jsonl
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

ENDS = ("demande", "attente", "reponse")
WHOS = ("us", "user", "other", "none")
FIELDS = {"x": ("end", "who", "date", "condition", "asked_user", "evidence_ids", "reason", "something_new"),
          "y": ("end", "who", "date", "condition", "evidence_ids", "reason", "something_new")}
ARM = "x"              # set by run()
LENGTHS = {"condition": 400, "reason": 400, "something_new": 900}
ROOM = 8000              # characters of the thread's end; the last message is always whole
PAST_WINDOW = 31         # a bare day/month this close behind us is a deadline that passed; further, it is ahead
SYSTEM = """Tu lis la fin d'un fil GitHub (issue ou PR) d'une flotte d'agents, pour le balayage de stagnation d'une lane.
Le fil est ouvert et sans activité depuis au moins 48 h. Dis, par définition et non par le ton, comment il se termine :
- "demande" : le dernier message demande quelque chose à quelqu'un et rien n'y a répondu : une question, un GO donné à une lane, un travail ouvert au claim, un hand-off, une relance, un avertissement avec échéance.
- "attente" : le dernier message met le fil en attente et ne demande de geste à personne maintenant : un obstacle nommé, une pause (posée, renouvelée ou inchangée), un statu quo, une condition de reprise, un rendez-vous ou un réexamen à date, une mesure à refaire quand une condition sera réunie.
- "reponse" : le dernier message répond à une demande ou rend compte (résultat, mesure, décision prise, livraison, constat) sans demander rien à personne et sans mettre personne en attente.
Quand un message rend compte ET conclut, sa conclusion compte, pas son compte rendu : il finit sur une demande ou sur une attente si ses dernières lignes en posent une.
Un état daté qui nomme un obstacle tient le fil en attente, même si d'autres points de l'issue restent ouverts. Un état daté qui donne un GO à une lane est une demande.
Tous les agents de la flotte publient sous le même compte GitHub : qui parle se lit dans le texte (signature de lane), pas dans le login.
Réponds avec un seul objet JSON, sans texte autour :
{"end": "", "who": "", "date": "", "condition": "", "asked_user": "", "evidence_ids": [""], "reason": "", "something_new": ""}
- end : "demande", "attente" ou "reponse".
- who : pour une demande, à qui elle est faite ; pour une attente, qui doit agir ou trancher pour la lever, et "none" si sa levée dépend d'une date ou d'un événement et d'aucune personne ; pour une réponse, "us". Valeurs : "us" (une lane de la flotte), "user", "other" (quelqu'un hors de la flotte : mainteneur amont, tiers, bot), "none".
- date : la prochaine date ou échéance que le dernier message fixe (réexamen, revue, rendez-vous, "au plus tard", "sans réponse au"), recopiée telle qu'écrite ; "" s'il n'en fixe pas.
- condition : pour une attente seulement, ce qui la lèvera, dans les mots du fil ; sinon "".
- asked_user : "oui" si un passage du fil pose au user une décision (arbitrage, GO, changement de règle, case "User decision") qu'aucun passage ne tranche ; sinon "non".
- evidence_ids : de 1 à 3 identifiants de passages, recopiés tels qu'affichés entre crochets (C12, C13.2).
- reason : phrases simples, 400 caractères au plus.
- something_new : pour une demande et pour une réponse seulement : ce qui se passe, ce qui est demandé, ce qui arrive sans réponse, terminé par une question à laquelle on répond par oui/non ou un choix a/b/c ; 900 caractères au plus ; sinon ""."""
SYSTEM_Y = """Tu lis la fin d'un fil GitHub (issue ou PR) d'une flotte d'agents, pour le balayage de stagnation d'une lane.
Le fil est ouvert et sans activité depuis au moins 48 h. Dis, par définition et non par le ton, comment il se termine :
- "demande" : le dernier message demande quelque chose à quelqu'un et rien n'y a répondu : une question, un GO donné à une lane, une proposition soumise à l'avis d'une lane ou du user, un travail ouvert au claim, un hand-off, une relance, un avertissement avec échéance.
- "attente" : le dernier message met le fil en attente sans demander de geste à personne maintenant : un obstacle nommé, une pause (posée, renouvelée ou inchangée), un statu quo (décision de ne rien faire tant qu'un événement ne revient pas), une condition de reprise, un rendez-vous ou un réexamen à date, une mesure à refaire quand une condition sera réunie.
- "reponse" : le dernier message répond à une demande ou rend compte (résultat, mesure, livraison, constat, décision qui referme le point) sans demander rien à personne et sans mettre personne en attente.
Une condition de reprise n'est pas une demande : "reprise quand X livrera" est une attente ; "X, livre avant le 20/12" est une demande.
Quand un message rend compte ET conclut, sa conclusion compte, pas son compte rendu : il finit sur une demande ou sur une attente si ses dernières lignes en posent une.
Un état daté qui nomme un obstacle tient le fil en attente, même si d'autres points de l'issue restent ouverts. Un état daté qui donne un GO à une lane est une demande.
Tous les agents de la flotte publient sous le même compte GitHub : qui parle se lit dans le texte (signature de lane), pas dans le login.
Réponds avec un seul objet JSON, sans texte autour :
{"end": "", "who": "", "date": "", "condition": "", "evidence_ids": [""], "reason": "", "something_new": ""}
- end : "demande", "attente" ou "reponse".
- who : pour une demande, à qui elle est faite ; pour une attente, qui doit agir ou trancher pour la lever, et "none" si sa levée dépend d'une date ou d'un événement et d'aucune personne ; pour une réponse, "us". Valeurs : "us" (une lane de la flotte), "user", "other" (quelqu'un hors de la flotte : mainteneur amont, tiers, bot), "none".
  "user" vaut seulement pour une décision demandée au propriétaire humain de la flotte : un arbitrage, un GO, un accès, un geste qu'une personne seule peut faire. Une demande faite à une lane, même d'un autre siège, au coordinateur, au propriétaire ou au responsable d'un script ou d'un harnais, ou par un bot aux mainteneurs du dépôt, est pour "us". Une décision du user seulement envisagée pour plus tard ("si..., je la porterai au registre") ne fait pas du message une demande au user.
- date : la prochaine date ou échéance que le dernier message fixe (réexamen, revue, rendez-vous, "au plus tard", "sans réponse au"), recopiée telle qu'écrite ; "" s'il n'en fixe pas.
- condition : pour une attente seulement, ce qui la lèvera, dans les mots du fil ; sinon "".
- evidence_ids : de 1 à 3 identifiants de passages, recopiés tels qu'affichés entre crochets (C12, C13.2) : pour une demande, le passage qui la formule ; pour une attente, celui qui pose la pause, l'obstacle ou la condition de reprise ; pour une réponse, le résultat.
- reason : phrases simples, 400 caractères au plus.
- something_new : pour une demande et pour une réponse seulement : ce qui se passe, ce qui est demandé, ce qui arrive sans réponse, terminé par une question à laquelle on répond par oui/non ou un choix a/b/c ; 900 caractères au plus ; sinon ""."""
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


def passed(text, now):
    """Every date the text names is behind us: a deadline that passed ends a wait."""
    days = [day for day in (when(m, now.date()) for m in DATE.finditer(text or "")) if day]
    return bool(days) and max(days) < now.date()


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
    """The passages of the thread's end, oldest first; the last message is whole whatever its size."""
    allp = [p for p in s1.passages(unit) if p[0][0] == "C"] or s1.passages(unit)
    kept, used = [], 0
    for pid, text in reversed(allp):
        if kept and used + len(text) + len(pid) + 80 > room:
            break
        kept.append((pid, text))
        used += len(text) + len(pid) + 80
    return kept[::-1]


def build(unit, now, lane=""):
    system = SYSTEM_Y if ARM == "y" else SYSTEM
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


# 2026-12-08 00:3xZ: the experiment copy of build_prompt was stale -- it assumed every kept passage belongs to a
# comment (`group = pid.split(".")[0]` then `int(group[1:])`), while latest() also keeps the title (T) and the body
# (B). On any artifact whose kept set holds a T/B passage it raised `ValueError: invalid literal for int() with
# base 10: ''` before the call: 4 of the 24 C3 units (#237 #429 #463 #547) in every pass. s1_stagnation.py:376
# already carried the guard; the branch below is that guard, and no prompt line moves.


def decide(state, unit, now, allow):
    """The rule over the state the producer named: who or what the thread waits for decides."""
    end, who = state.get("end"), state.get("who")
    if ARM == "x" and state.get("asked_user") == "oui" and "registre" in allow:
        return "registre", "user"
    if end == "reponse":
        return "relancer", "us"
    if who == "user" and (ARM == "x" or "registre" in allow):
        return ("registre" if "registre" in allow else "pause"), "user"
    who = who if who in ("us", "other") else "us"
    if end == "attente":
        spent = passed(state.get("date"), now) if ARM == "x" else deadline_passed(latest(unit), now)
        return (("relancer", "us") if spent else ("pause", who))
    if s1.relances(unit)[1] >= s1.RELANCE_REPEAT:
        return "session_deep", who
    return "relancer", who


def prove(unit, state, decision, ids, allow):
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    check("decision_allowed", decision in allow, "decision=%s" % decision)
    asked, known = state.get("evidence_ids"), [i for i in state.get("evidence_ids") or [] if i in ids]
    check("evidence_anchored", isinstance(asked, list) and 1 <= len(asked) <= s1.EVIDENCE_MAX_COUNT
          and len(known) == len(asked) and len(set(known)) == len(known),
          "%d/%d known" % (len(known), len(asked) if isinstance(asked, list) else 0))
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
        check("resume_condition", len(s1.norm(state.get("condition") or "")) >= 15)
    secret = s1.SECRET.search(json.dumps(state, ensure_ascii=False))
    check("no_secret", secret is None, "pattern hit, %d chars" % len(secret.group(0)) if secret else "")
    return checks


NOW = None            # set by run(): one clock for the whole pass


def advice(checks):
    return "\n".join("- %s : %s" % (c["name"], HOW_TO_FIX.get(c["name"], HOW_TO_FIX["field"])) for c in checks if not c["ok"])


def triage(unit, ask, repairs, lane):
    now = NOW
    allow = s1.allowed_decisions(unit, now)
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
        output = dict(state, decision=decision, ball=ball, ball_who="",
                      resume_when=state.get("condition", "") if decision == "pause" else "",
                      something_new=state.get("something_new", "") if decision in s1.NUDGE else "")
        record.update(output=output, decision=decision, proof=checks,
                      evidence=[dict(id=pid, text=text) for pid, text in s1.passages(unit) if pid in cited])
    except Exception as error:         # recorded, never raised: the other units go on
        record["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
    record["proof_ok"] = record["error"] is None and all(c["ok"] for c in record["proof"])
    return record


def model_ask(args, headers):
    def ask(turns, ids):
        text = {"type": "string"}
        schema = {"type": "object", "additionalProperties": False, "required": list(FIELDS[ARM]), "properties": {
            "end": {"type": "string", "enum": list(ENDS)}, "who": {"type": "string", "enum": list(WHOS)},
            "date": text, "condition": text, "asked_user": {"type": "string", "enum": ["oui", "non"]},
            "evidence_ids": {"type": "array", "items": {"type": "string", "enum": ids}, "minItems": 1,
                             "maxItems": s1.EVIDENCE_MAX_COUNT},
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
    global s1, DATE, NOW, ARM
    s1, DATE, ARM = load(args.s1), None, args.arm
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
            o.get("end"), o.get("who"), (o.get("date") or "-")[:10], o.get("asked_user") or "-",
            status(r)))
    print("agreement %d/%d = %.1f%%" % (agree, total, 100.0 * agree / max(1, total)))
    return 0


def main():
    parser = argparse.ArgumentParser(description="v14 -- the end of the thread, read then decided by rule")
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
    running.add_argument("--arm", choices=("x", "y"), default="x")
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
