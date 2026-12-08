#!/usr/bin/env python3
"""S1 -- triage de stagnation, the scheduled harness of the seat po-2026:Embeddings
(mandate of 2026-12-06, jsboige/vllm#663 comment 7465270119).

A local model reads one GitHub artifact (issue or PR: body and thread) and sorts it the way the
stagnation rule sorts a point de relachement: RAS (closed, or active less than 48 h ago),
relancer, session_deep, pause, or registre when a criterion waits for the user. Each triage
carries a mechanical proof; one that fails a check is dropped, never delivered.

The rule alone decides RAS, without a model call. The model is asked only about an open artifact
with no activity for 48 h or more, where the rule admits no fourth state. Its answer is held to a
strict JSON schema (the server guarantees the keys, the decision vocabulary and the passage ids),
proved, and asked again with the failed checks while the proof fails, up to --repairs times.

Four facts are read mechanically and shown above the thread; the model judges them: the resume
signals of the thread (found by marker, never decided by it), the deadline of a signal that has
passed, the relances the thread already carries, and the choices it already puts before the user.
Two are also held: a relance is refused without a second ask where a named pause is not closed by
a passed deadline, and asked again where the thread already ends on two relances without an
answer. Asked again about a field, a model that returns another decision is not repairing: that
answer is dropped, the first triage stands.

The thread is cut into passages with an id (T, B2, C4.1, R1). The model cites ids, never copies
text: it locates the evidence, the harness renders the passage from the source, so a delivered
quote is verbatim by construction. (A free-copy contract was measured and dropped: without
reasoning the producer returned 32 non-verbatim quotes out of 46 and no quote at all on 6 of 23
units; with reasoning on, its reasoning ran to the token budget on 14 of 23 units at 4096 and on
7 of 23 at 16384.)

v0 collects, triages and scores. It writes nothing to GitHub nor to a dashboard: the lane reads
the artifact in full before any action and stays the actor of its own sweep.

  python -I s1_stagnation.py collect --repo jsboige/vllm --state open --out units.jsonl
  python -I s1_stagnation.py collect --repo vllm-project/vllm --numbers 63551,58813 --append u.jsonl
  python -I s1_stagnation.py run units.jsonl --gold gold.jsonl --out offline.jsonl   # gold as producer
  python -I s1_stagnation.py run units.jsonl --base-url http://127.0.0.1:5027/v1 --model <served-name>
         --env-file <path> --env-name <VARIABLE> --out results.jsonl
  python -I s1_stagnation.py run units.jsonl --model <hub model id> --route <sk-agent config>
         --gate --workers 1 --out results.jsonl            # a shared engine: capacity read before every call
  python -I s1_stagnation.py score results.jsonl --gold gold.jsonl

Tests: python -m pytest myia_vllm/scripts/testing/test_s1_stagnation.py
"""
import argparse
import concurrent.futures
import difflib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MIN_AGE_DAYS = 2.0          # the rule's own threshold: no progress for more than 48 h
STALE = ["relancer", "session_deep", "pause"]
NUDGE = ("relancer", "registre")
NEW_DECISION = ("already_relanched",)      # the checks whose advice asks for another decision
FORM = ("ask_closed_form", "carries_something_new")   # the draft's form: a lane writing its own message does not need it
BALLS = ("us", "user", "other")
FIELDS = ("decision", "ball", "ball_who", "evidence_ids", "reason", "something_new", "resume_when")
LENGTHS = {"ball_who": 80, "reason": 500, "something_new": 900, "resume_when": 400}
EVIDENCE_MAX_COUNT = 3
PASSAGE_MIN, PASSAGE_MAX = 15, 600     # a citable passage: one paragraph, or one cut of a longer one
COPIED_MAX = 0.6            # a relance that copies this share of an earlier message is a recopy
FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-",
                      "—": "-", " ": " ", "…": "..."})
USER_WAIT = re.compile(
    r"ask[\s_-]?user"
    r"|(?:en\s+attente|attend\w*)\s+(?:de\s+la\s+|de\s+|du\s+|des\s+|d'|le\s+|la\s+|l'|un(?:e)?\s+)?"
    r"(?:user|r[ée]ponse|arbitrage|d[ée]cision|go|verdict)\b"
    r"|arbitrage\s+user|go\s+user|verdict\s+(?:explicite\s+)?(?:du\s+)?user"
    r"|\bq-p?\d+\b|au\s+registre|registre\s+global|dashboard\s+global", re.I)
ASK = re.compile(r"\?|oui\s*/\s*non|oui\s+ou\s+non|\b[a-c]\)")
RESUME_MARK = re.compile(                 # French alone: an English marker cost a just relance on the corpus
    r"(?:condition|crit[eè]re)s?\s+de\s+reprise"
    r"|reprise\s+si\b"
    r"|on\s+reprend\s+(?:quand|d[eè]s\s+que|si)"
    r"|reprend(?:re)?\s+(?:quand|d[eè]s\s+que)"
    r"|bloqu[eé]\w*\s+jusqu"
    r"|repouss[eé]\w*\s+jusqu"
    r"|suspendu\w*\s+(?:jusqu|pour|tant)"
    r"|(?:suivra|suivront|reviendra|reviendront)\s+(?:quand|d[eè]s\s+que|une\s+fois|si)"
    r"|mise\s+en\s+pause|pause\s+(?:explicite|dat[ée]e)"
    r"|au\s+premier\s+des\s+deux", re.I)
DATE = re.compile(                        # ISO, French day/month/year, or a bare French day/month
    r"\b(20\d\d)-(\d\d)-(\d\d)\b|\b(\d\d)/(\d\d)/(20\d\d)\b|\b(\d\d)/(\d\d)\b")
TIME = re.compile(r"\b(\d\d):(\d\d)\s*(?:Z|UTC)?\b")
EXPIRY = re.compile(                      # a deadline phrase: the date it introduces closes a pause
    r"jusqu\s*'?\s*(?:au|a|en)\s+(?:au\s+|le\s+|la\s+|l')?"
    r"|d[èe]s\s+(?:le|la|l')\s*|pour\s+le\s+|au\s+plus\s+tard\s+(?:le\s+)?|avant\s+le\s+"
    r"|(?:r[ée][ée]valuation|[eé]ch[ée]ance|cl[ôo]ture)\s*(?:pr[ée]vue\s*)?(?:au|le|la|pour|:)?\s*", re.I)
MET = re.compile(                         # a sentence saying the resume condition is met closes its pause
    r"condition[s]?\s+de\s+reprise\s+(?:est|sont)\s+(?:(?:d[ée]j[àa]|donc|bien)\s+)*(?:atteinte|remplie)"
    r"|a\s+(?:sa\s+condition\s+de\s+reprise\s+atteinte|atteint\s+sa\s+condition\s+de\s+reprise)"
    r"|condition[s]?\s+de\s+reprise\s*:?\s*(?:atteinte|remplie)", re.I)
NEGATED = re.compile(r"\b(?:pas|jamais|non)\b", re.I)
HYPOTHETICAL = re.compile(                # a pause one proposes to write later is not a pause in the thread
    r"\bje\s+(?:pos(?:erai|erais|e)|consign(?:erai|erais|e)|class(?:erai|erais|e))\b"
    r"|sera\s+pos[ée]e|\bau\s+prochain\s+(?:cycle|balayage)\b|\bsi\s+la\s+session\s+glisse\b", re.I)
ASK_USER_FORM = re.compile(                 # a sentence that puts a choice before the user, in the registry's own form
    r"[àa]\s+trancher|ce\s+qui\s+est\s+demand[ée]|choix\s+a/b/c|\(a\)\s*recommand[ée]", re.I)
RELANCE_HEAD = re.compile(                # a comment that opens on a relance, markdown decoration aside
    r"^(?:[#*_>\-\s]|\[(?![^\]]*relan)[^\]]{1,60}\])*"    # decoration, and a leading [TAG] that is not the relance
    r"(?:#\d+\s*[-–—:]*\s*)?"                               # the fleet's sweep repeats the artifact number first
    r"\[?\s*(?:(?:on|je|nous)\s+)?(?:relance(?:nt|r|z|s)?|relan[cç]ons|relancement)\b",
    re.I)
RELANCE_REPEAT = 2            # relances in a row without an answer: the next move is a session, not a third copy
SECRET = re.compile(
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|Bearer\s+\S+"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|xox[baprs]-[A-Za-z0-9-]{10,}")
SYSTEM = """Tu tries un artefact GitHub (issue ou PR) pour le balayage de stagnation d'une lane d'agents.
Trois sorties existent, jamais aucune. Choisis par la définition, pas par le ton du fil :
- "relancer" : la prochaine action est un message que la lane peut envoyer maintenant, sans travail nouveau : un fait, une échéance passée, une demande en forme fermée. C'est la sortie par défaut d'un artefact ouvert sans activité depuis 48 h.
- "session_deep" : déjà relancé plusieurs fois sans progrès : il demande une session dédiée, avec son périmètre et son livrable. Rare.
- "pause" : une pause explicite, datée et motivée, portant sa condition de reprise, déjà écrite dans le fil (« on reprend quand X ») ou à consigner. « Attendre de voir » n'est jamais une pause.
- "registre" : le fil demande une décision au user (arbitrage, GO, oui/non) : la question vit au registre global (dashboard global), jamais dans le corps d'une issue.
Règle de départage, dans cet ordre : (1) si "registre" est permise et que le fil met déjà un choix devant le user (a/b/c, GO, oui/non) sans qu'aucun passage n'y réponde ⇒ "registre" ; (2) si un passage nomme une condition de reprise, juge si elle est remplie : remplie, ou datée et la date passée, la pause a expiré ⇒ "relancer" ; non remplie ⇒ "pause" et recopie-la dans resume_when ; (3) plusieurs relances déjà faites sans progrès : "session_deep" ; (4) sinon "relancer". Une échéance ou un rendez-vous à venir n'est pas une condition de reprise. Attendre un tiers n'est pas une pause : chez un mainteneur, la relance est le commentaire qu'on lui doit. Une relance qui recopie un message précédent n'est pas une relance.
Tous les agents de la flotte publient sous le même compte GitHub : qui parle se lit dans le texte (signature de lane), pas dans le login.
Réponds avec un seul objet JSON, sans texte autour :
{"decision": "", "ball": "", "ball_who": "", "evidence_ids": [""], "reason": "", "something_new": "", "resume_when": ""}
- decision : une des valeurs permises listées plus bas.
- ball : "us" (une lane de la flotte doit agir), "user" (le user doit arbitrer), ou "other" (quelqu'un hors de la flotte : un mainteneur amont, un relecteur étranger, un bot).
- ball_who : qui doit agir, en clair ; requis seulement si ball vaut "other".
- evidence_ids : de 1 à 3 identifiants de passages du fil, recopiés tels qu'affichés entre crochets (T, B2, C4.1, R1) : ceux qui justifient la décision.
- reason : phrases simples, 500 caractères au plus.
- something_new : pour relancer et registre seulement : ce qui se passe, ce qui est demandé (une question à laquelle on répond par oui/non, ou un choix a/b/c), ce qui arrive sans réponse ; 900 caractères au plus ; sinon "".
- resume_when : pour pause seulement, la condition de reprise ; sinon ""."""
REMINDER = ("Rappel avant de répondre : ball vaut \"us\", \"user\" ou \"other\" (jamais un login) ; evidence_ids "
            "contient de 1 à 3 identifiants de passages affichés entre crochets (T, B2, C4.1...), rien d'autre ; "
            "pour relancer et registre, something_new se termine par une question à laquelle on répond par oui/non, "
            "ou par un choix a/b/c.")
HOW_TO_FIX = {
    "decision_allowed": "la décision n'est pas permise pour cet artefact ; choisis en une parmi celles listées.",
    "evidence_anchored": "les identifiants de passages ne conviennent pas : donne de 1 à 3 identifiants différents, "
                         "recopiés tels qu'ils sont affichés entre crochets dans le fil (T, B2, C4.1...).",
    "ask_closed_form": "la relance n'a pas de demande en forme fermée : termine-la par une question à laquelle on "
                       "répond par oui/non, ou par un choix a/b/c.",
    "carries_something_new": "la relance recopie un message précédent : apporte un fait, une échéance passée ou "
                             "une demande nouvelle, en tes propres mots.",
    "resume_condition": "la pause n'a pas de condition de reprise : écris ce qui la lèvera.",
    "already_relanched": "le fil se termine déjà sur plusieurs relances sans réponse : une relance de plus "
                         "recopierait la précédente ; choisis parmi les autres décisions permises.",
    "field_ball": "ball vaut \"us\", \"user\" ou \"other\" ; si ball vaut \"other\", ball_who dit qui.",
    "no_secret": "le texte contient un motif de secret : retire-le.",
}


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
    """Whitespace and typography folded: a copy is judged on its words, not on its apostrophes."""
    return " ".join(text.translate(FOLD).split())


def allowed_decisions(unit, now):
    """What the rule admits for this artifact; RAS alone never needs a model."""
    if is_closed(unit) or age_days(unit, now) < MIN_AGE_DAYS:
        return ["RAS"]
    marker = USER_WAIT.search(norm(" ".join(thread_parts(unit))))
    return STALE + (["registre"] if marker else [])


def passages(unit):
    """The thread cut into citable passages with an id (T, B2, C4.1, R1)."""
    out = []

    def pieces(paragraph):
        if len(norm(paragraph)) <= PASSAGE_MAX:
            return [paragraph]
        cut, piece = [], ""
        for line in paragraph.splitlines():
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                if len(piece) + len(sentence) + 1 > PASSAGE_MAX and piece:
                    cut.append(piece)
                    piece = ""
                piece = piece + " " + sentence if piece else sentence
        return [piece[start:start + PASSAGE_MAX] for piece in cut + [piece]
                for start in range(0, len(piece), PASSAGE_MAX)]

    def add(text, prefix, numbered=False):
        parts = [part.strip() for paragraph in re.split(r"\n\s*\n", text or "") for part in pieces(paragraph)]
        for k, part in enumerate((p for p in parts if len(norm(p)) >= PASSAGE_MIN), 1):
            out.append(("%s%d" % (prefix, k) if numbered else prefix if k == 1 else "%s.%d" % (prefix, k), part))

    add(unit.get("title"), "T")
    add(unit.get("body"), "B", numbered=True)
    for k, comment in enumerate(unit.get("comments", []), 1):
        add(comment.get("body"), "C%d" % k)
    for k, review in enumerate(unit.get("reviews", []), 1):
        add(review.get("body"), "R%d" % k)
    return out


def marked(unit, marker=RESUME_MARK):
    """The sentences of the thread that carry a marker, each with the id of its passage."""
    return [(pid, sentence) for pid, text in passages(unit)
            for sentence in re.split(r"(?<=[.!?])\s+", norm(text)) if marker.search(sentence)]


def signals(unit, limit=3, marker=RESUME_MARK):
    """The passages that carry a marker, each with its marked sentences, found by marker alone.
    Shown above the thread so the model judges them; the harness never decides by a marker."""
    found = {}
    for pid, sentence in marked(unit, marker):
        found.setdefault(pid, []).append(sentence)
    return list(found.items())[-limit:]      # the most recent first-hand declarations win over the older ones


def around(sentence, marker=RESUME_MARK, width=220, lead=100):
    """The sentence around its marker: the condition stays visible wherever it sits in a long sentence."""
    begin = max(0, min(marker.search(sentence).start() - lead, len(sentence) - width))
    return ("… " if begin else "") + sentence[begin:begin + width] + (" …" if begin + width < len(sentence) else "")


def met(text):
    """The sentence states that the resume condition is met (and does not negate it)."""
    for match in MET.finditer(text):
        if not NEGATED.search(text[max(0, match.start() - 30):match.end() + 15]):
            return True
    return False


def as_date(match, today):
    """The date a match names, in ISO: a bare French day/month takes the year that keeps it in the past."""
    y, m, d, d2, m2, y2, d3, m3 = match.groups()
    if y:
        return "%s-%s-%s" % (y, m, d)
    if y2:
        return "%s-%s-%s" % (y2, m2, d2)
    year = today.year if (int(m3), int(d3)) <= (today.month, today.day) else today.year - 1
    return "%04d-%02d-%02d" % (year, int(m3), int(d3))


def expiry(text, now):
    """The latest date earlier than now that a deadline phrase (or a met resume condition) introduces,
    or None: a passed deadline closes a pause, the date of its declaration does not. A time given with
    today's date is read against the clock, so a deadline of today at 02:10Z is past at 13:45Z."""
    dates, closed = [], met(text)
    for match in DATE.finditer(text):
        if not (closed or EXPIRY.search(text[max(0, match.start() - 28):match.start()])):
            continue
        value = as_date(match, now.date())
        day = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        clock = TIME.search(text)
        passed = day.date() < now.date() or (day.date() == now.date() and clock
                                             and (int(clock.group(1)), int(clock.group(2)))
                                             <= (now.hour, now.minute))
        if passed:
            dates.append(value)
    return max(dates) if dates else None


def open_pause(unit, now):
    """The thread names a resume condition and no marked sentence meets it or closes it with a passed
    deadline. The deadline is read in the marked sentence itself: the review of a pause is not the pause,
    and a pause one only proposes to write later is not a pause. A relance there is the one gesture the
    proof refuses without asking the model again: whether an undated condition is met is the lane's
    reading, not the marker's."""
    sentences = [(pid, sentence) for pid, sentence in marked(unit) if not HYPOTHETICAL.search(sentence)]
    return bool(sentences) and not any(expiry(sentence, now) or met(sentence)
                                       for _, sentence in sentences)


def relances(unit):
    """The comments that open on a relance, by their number in the thread, and how many of them end
    the thread: the model reads the count, the proof refuses a relance where they already repeat."""
    comments = unit.get("comments") or []
    numbers = [k for k, comment in enumerate(comments, 1)
               if RELANCE_HEAD.match(norm(comment.get("body") or "")[:80])]
    unanswered = 0
    while unanswered < len(numbers) and numbers[-1 - unanswered] == len(comments) - unanswered:
        unanswered += 1
    return numbers, unanswered


def shown(unit, room):
    """The passages the prompt carries: the head of the body first (a quarter of the room), then the end
    of the thread before its start, because the end of a thread decides. Returned in thread order."""
    allp, kept, used = passages(unit), {}, 0

    def take(pid, text, limit):
        nonlocal used
        if used + len(text) + len(pid) + 60 > limit:          # 60: the passage's line and its share of a header
            return False
        kept[pid], used = text, used + len(text) + len(pid) + 60
        return True

    for pid, text in allp:
        if pid[0] not in "TB" or not take(pid, text, room // 4):
            break                    # a head is a prefix: no passage of the body is shown after a gap
    tail = lambda letter: [p for p in allp if p[0][0] == letter][::-1]
    for pid, text in tail("C") + tail("R") + [p for p in tail("B") if p[0] not in kept]:
        take(pid, text, room)
    return [p for p in allp if p[0] in kept]


def output_schema(allow, ids):
    """The strict schema sent to the producer: keys, decision vocabulary and passage ids are the server's job."""
    text = {"type": "string"}
    return {"type": "object", "additionalProperties": False, "required": list(FIELDS), "properties": {
        "decision": {"type": "string", "enum": allow}, "ball": {"type": "string", "enum": list(BALLS)},
        "ball_who": text, "evidence_ids": {"type": "array", "items": {"type": "string", "enum": ids},
                                           "minItems": 1, "maxItems": EVIDENCE_MAX_COUNT},
        "reason": text, "something_new": text, "resume_when": text}}


def clip(text, head, tail=0):
    if len(text) <= head + tail + 200:
        return text
    return text[:head] + "\n[...]\n" + (text[-tail:] if tail else "")


def prompt_parts(unit, now, max_chars=24000, lane=""):
    """The prompt in three pieces: the system text, the metadata head, the passages shown."""
    allow = allowed_decisions(unit, now)
    head = ["Artefact : %s %s -- %s" % (unit["kind"], unit["id"], clip(unit.get("title") or "", 300)),
            "Aujourd'hui : %s (UTC)." % now.strftime("%Y-%m-%d"),
            "État : %s%s. Auteur : %s. Créé : %s. Dernière activité : %s (il y a %.1f j)." % (
                unit["state"], " (fusionnée)" if unit.get("merged") else "", unit.get("author"),
                unit["created_at"], unit["updated_at"], age_days(unit, now)),
            "Labels : %s." % (", ".join(unit.get("labels") or []) or "aucun"),
            "Revues demandées à : %s." % (", ".join(unit.get("review_requested") or []) or "personne"),
            "Décisions permises : %s." % ", ".join(allow)]
    if lane:
        head.append("Lane qui balaie : %s. « us » = cette lane." % lane)
    for pid, sentences in signals(unit):
        passed = [value for value in (expiry(sentence, now) for sentence in sentences) if value]
        filled = any(met(sentence) for sentence in sentences)
        head.append("Signal de pause [%s] : %s -- juge si cette condition est remplie%s." % (
            pid, " … ".join(around(sentence) for sentence in sentences),
            " ; échéance passée le %s" % max(passed) if passed
            else " ; le fil dit la condition remplie" if filled else ""))
    numbers, unanswered = relances(unit)
    stamps = ", ".join("C%d du %s" % (k, (unit["comments"][k - 1].get("created_at") or "?")[:10]) for k in numbers)
    head.append("Relances déjà dans le fil : %s." % (
        "%d (%s)%s" % (len(numbers), stamps, ", sans réponse depuis la dernière" if unanswered else "")
        if numbers else "aucune"))
    for pid, sentences in signals(unit, limit=2, marker=ASK_USER_FORM):
        head.append("Choix mis au user [%s] : %s -- juge si un passage du fil y répond déjà." % (
            pid, " … ".join(around(sentence, ASK_USER_FORM) for sentence in sentences)))
    kept = shown(unit, max(0, max_chars - len(SYSTEM) - sum(len(line) + 1 for line in head) - len(REMINDER) - 200))
    if not kept:
        raise ValueError("nothing to read: no passage of this artifact fits the budget")
    return SYSTEM, head, kept


def build_prompt(unit, now, max_chars=24000, lane=""):
    system, head, kept = prompt_parts(unit, now, max_chars, lane)
    blocks, source = [], None
    for pid, text in kept:
        group = pid.split(".")[0] if pid[0] in "CR" else pid[0]
        if group != source:
            if group[0] == "C":
                row = unit["comments"][int(group[1:]) - 1]
                blocks.append("--- %s -- %s :" % (row.get("author"), row.get("created_at")))
            elif group[0] == "R":
                row = unit["reviews"][int(group[1:]) - 1]
                blocks.append("--- revue %s (%s) -- %s :" % (row.get("author"), row.get("state"), row.get("submitted_at")))
            else:
                blocks.append("TITRE :" if group == "T" else "CORPS :")
            source = group
        blocks.append("[%s] %s" % (pid, text))
    return system, "\n\n".join(["\n".join(head), "\n".join(blocks), REMINDER])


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


def cited_ids(unit, output):
    """The evidence ids the model cited that exist in this artifact."""
    ids = output.get("evidence_ids")
    known = dict(passages(unit))
    return [i for i in ids if isinstance(i, str) and i in known] if isinstance(ids, list) else []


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
    ball = output.get("ball")
    check("field_ball", ball in BALLS and (ball != "other" or len(norm(output.get("ball_who") or "")) >= 3),
          "absent-or-out-of-vocabulary")
    asked, cited = output.get("evidence_ids"), cited_ids(unit, output)
    check("evidence_anchored", isinstance(asked, list) and 1 <= len(asked) <= EVIDENCE_MAX_COUNT
          and len(cited) == len(asked) and len(set(cited)) == len(cited),
          "%d/%d known" % (len(cited), len(asked) if isinstance(asked, list) else 0))
    draft = norm(output.get("something_new") or "")
    if decision in NUDGE:
        check("ask_closed_form", bool(ASK.search(draft)))
        copied = copied_share(draft, unit)
        check("carries_something_new", len(draft) >= 40 and copied <= COPIED_MAX, "copied_share=%.2f" % copied)
    if decision == "pause":
        check("resume_condition", len(norm(output.get("resume_when") or "")) >= 15)
    if decision == "relancer":
        unanswered = relances(unit)[1]
        check("pause_not_closed", not open_pause(unit, now), "resume condition, no passed deadline")
        check("already_relanched", unanswered < RELANCE_REPEAT, "relances_without_answer=%d" % unanswered)
    secret = SECRET.search(json.dumps(output, ensure_ascii=False))
    check("no_secret", secret is None, "pattern hit, %d chars" % len(secret.group(0)) if secret else "")
    return checks


def feedback(checks):
    """What a failing proof tells the model, check by check."""
    return "\n".join("- %s : %s" % (c["name"], HOW_TO_FIX.get(
        c["name"], "corrige ce champ : présent, texte, dans la limite de taille et le vocabulaire demandés."))
                     for c in checks if not c["ok"])


def triage(unit, answer, now, max_chars=24000, lane="", repairs=0):
    """One unit: the rule alone when it suffices, the model otherwise, one more ask per failed proof.
    A failure that stands drops the unit."""
    allow = allowed_decisions(unit, now)
    record = {"id": unit["id"], "decision": None, "output": None, "evidence": [], "proof": [], "proof_ok": False,
              "error": None, "first_pass_ok": None, "repairs": 0, "allowed": allow}
    if allow == ["RAS"]:
        record.update(decision="RAS", proof_ok=True, first_pass_ok=True, proof=[{
            "name": "mechanical", "ok": True,
            "detail": "closed or active less than %g days ago" % MIN_AGE_DAYS}])
        return record
    try:
        system, user = build_prompt(unit, now, max_chars, lane)
        turns = [dict(role="system", content=system), dict(role="user", content=user)]
        raw = answer(unit, turns)
        record.update(raw, gate=[raw.get("gate")])
        output = parse_output(raw["raw"])
        record["first_decision"] = output.get("decision")      # kept apart: a repair may change the decision
        checks = prove(unit, output, now)
        record["first_pass_ok"] = all(c["ok"] for c in checks)
        first = output, checks
        for _ in range(repairs):
            if all(c["ok"] for c in checks) or any(not c["ok"] and c["name"] not in HOW_TO_FIX for c in checks):
                break                   # nothing left to fix, or a failure no advice can fix: the proof stands
            asked = {c["name"] for c in checks if not c["ok"]}
            turns = turns + [dict(role="assistant", content=raw["raw"]), dict(role="user", content=feedback(checks))]
            raw = answer(unit, turns)
            record["repairs"] += 1
            record["gate"].append(raw.get("gate"))
            record["raw"], record["finish_reason"] = raw["raw"], raw.get("finish_reason")
            for field in ("prompt_tokens", "completion_tokens", "latency_s"):
                record[field] = round((record.get(field) or 0) + (raw.get(field) or 0), 2)
            try:
                output = parse_output(raw["raw"])
            except ValueError:
                continue               # the repair did not parse: the failed proof stands
            checks = prove(unit, output, now)
            if output.get("decision") != record["first_decision"] and not asked & set(NEW_DECISION):
                output, checks = first
                record["repair_dropped"] = True
                break                   # asked about a field, it triaged again: the first triage stands
        cited = cited_ids(unit, output)
        record.update(output=output, decision=output.get("decision"), proof=checks,
                      evidence=[dict(id=pid, text=text) for pid, text in passages(unit) if pid in cited])
    except Exception as error:         # recorded, never raised: the other units go on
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


def route(config, model):
    """The seat's route to a model served through a hub: its entry of the sk-agent config names the base URL
    and the key, both read here and nowhere else. An entry without a usable key is passed over."""
    entries = json.loads(Path(config).read_text(encoding="utf-8")).get("models", [])
    entries = [dict(value, id=key) for key, value in entries.items()] if isinstance(entries, dict) else entries
    for entry in sorted((e for e in entries if model in (e.get("id"), e.get("model_id"))),
                        key=lambda e: e.get("id") != model):
        key = entry.get("api_key") or os.environ.get(entry.get("api_key_env") or "", "")
        if key and not any(mark in key for mark in ("YOUR_", "${")):
            return entry["base_url"].rstrip("/"), {"Authorization": "Bearer " + key}
    raise SystemExit("no usable route to %s in %s" % (model, config))


GATE_SCRIPT = Path(__file__).resolve().parents[1] / "adoption" / "swift_capacity_gate.py"
GATE_URL = "http://192.168.0.47:5002/metrics"      # the Swift engine of ai-01: the fleet's shared verifier
GATE_TRIES, GATE_WAIT = 12, 300      # an engine without room is read again every 5 min, an hour at most


class Deferred(Exception):
    """A shared engine had no room for the call, or its room could not be read: the unit waits for the next pass."""


def gate(url):
    """The capacity verdict of a shared engine, read before each call. Green and yellow let the call through;
    red waits, an unreadable gauge is never taken for room, and both refuse the unit after GATE_TRIES readings."""
    for attempt in range(GATE_TRIES):
        proc = subprocess.run([sys.executable, str(GATE_SCRIPT)], capture_output=True, text=True,
                              env=dict(os.environ, SWIFT_GATE_URL=url))
        reading = next((line for line in proc.stdout.splitlines() if line.startswith("{")), "{}")
        try:
            verdict = json.loads(reading).get("verdict", "unknown")
        except ValueError:
            verdict = "unknown"
        if verdict in ("green", "yellow"):
            return verdict
        if attempt < GATE_TRIES - 1:
            time.sleep(GATE_WAIT)
    raise Deferred("capacity gate %s on %d readings" % (verdict, GATE_TRIES))


def model_ask(args, headers, now):
    def ask(unit, turns):
        shown_ids = [pid for pid, _ in prompt_parts(unit, now, args.max_chars, args.lane)[2]]
        room = gate(args.gate_url) if args.gate else None
        body = dict(model=args.model, temperature=args.temperature, top_p=0.95, top_k=20, seed=args.seed,
                    max_tokens=args.max_tokens, messages=turns,
                    response_format={"type": "json_schema", "json_schema": {
                        "name": "triage", "strict": True,
                        "schema": output_schema(allowed_decisions(unit, now), shown_ids)}})
        if args.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": args.thinking}
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=dict(headers, **{"Content-Type": "application/json", "User-Agent": "generic-client/1.0"}),
            method="POST")
        for attempt in (1, 2):                # one more try on a transport failure, never on a model answer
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
                    finish_reason=choice.get("finish_reason"), gate=room)
    return ask


def gold_passage(unit, quote):
    """The passage that carries a gold evidence quote: the one it overlaps the most."""
    known, quote, best = passages(unit), norm(quote or ""), (0, None)
    if not quote:
        return next((pid for pid, _ in known if pid[0] == "B"), known[0][0])
    for pid, text in known:
        size = difflib.SequenceMatcher(None, norm(text), quote, autojunk=False).find_longest_match(
            0, len(norm(text)), 0, len(quote)).size
        if size > best[0]:
            best = (size, pid)
    return best[1]


def gold_answer(gold, now):
    """The gold label replayed as a producer answer: validates the proof and the scorer."""
    def answer(unit, turns):
        label = gold[unit["id"]]
        who = label.get("who", "us")
        output = dict(decision=label["decision"], ball=ball_of(who),
                      ball_who=who.split(":", 1)[1].strip() if who.startswith("other") else "",
                      evidence_ids=[gold_passage(unit, label.get("evidence_quote"))],
                      reason="gold label replayed as a producer answer", something_new="", resume_when="")
        if label["decision"] in NUDGE:
            output["something_new"] = ("Validation du harnais : ce message apporte un fait nouveau. "
                                       "Peux-tu répondre par oui ou non ?")
        if label["decision"] == "pause":
            output["resume_when"] = "à la prochaine collecte du harnais, condition posée le %s" % now.strftime("%Y-%m-%d")
        return dict(raw=json.dumps(output, ensure_ascii=False), latency_s=0.0, prompt_tokens=0, completion_tokens=0,
                    finish_reason="offline")
    return answer


def ball_of(who):
    who = str(who)
    return who if who in BALLS else ("other" if who.startswith("other") else "us")


def read_jsonl(path):
    return [json.loads(line.lstrip("﻿")) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def report(records):
    """The proof table of a run; 0 when every unit carries its proof."""
    fails, by, gates = {}, {}, Counter()
    for record in records:
        by[str(record["decision"])] = by.get(str(record["decision"]), 0) + 1
        gates.update(str(reading) for reading in record.get("gate") or [] if reading)
        for check in record["proof"]:
            if not check["ok"]:
                fails[check["name"]] = fails.get(check["name"], 0) + 1
    changed = sum(bool(r.get("repairs")) and r.get("first_decision") != r["decision"] for r in records)
    dropped = sum(bool(r.get("repair_dropped")) for r in records)
    print("units=%d proof_ok=%d first_pass_ok=%d repairs=%d (decision changed on %d, another decision dropped "
          "on %d) decisions=%s failed_checks=%s errors=%d prompt_tokens=%d completion_tokens=%d "
          "max_latency_s=%s gate=%s" % (
              len(records), sum(r["proof_ok"] for r in records), sum(bool(r.get("first_pass_ok")) for r in records),
              sum(r.get("repairs") or 0 for r in records), changed, dropped, by, fails,
              sum(r["error"] is not None for r in records),
              sum(r.get("prompt_tokens") or 0 for r in records), sum(r.get("completion_tokens") or 0 for r in records),
              max([r.get("latency_s") or 0 for r in records] or [0]), dict(gates)))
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
    # a gold the rule does not admit (a stale artifact labelled RAS) is outside the schema: it is
    # counted on its own, never as a model error and never in the agreement
    outside = [r["id"] for r in records if r not in rule and r.get("allowed")
               and gold[r["id"]]["decision"] not in r["allowed"]]
    read = [r for r in records if r not in rule and r["id"] not in outside]

    def agree(rows):
        return sum(r["decision"] == gold[r["id"]]["decision"] for r in rows)

    pairs = {}
    for record in read:
        want = gold[record["id"]]["decision"]
        if record["decision"] != want:
            pairs[(want, str(record["decision"]))] = pairs.get((want, str(record["decision"])), 0) + 1
    proved = [r for r in read if r["proof_ok"]]          # only a proved triage is delivered
    drift = [r["id"] for r in proved if gold[r["id"]]["decision"] in NUDGE and r["decision"] not in NUDGE]
    spam = [r["id"] for r in proved if r["decision"] in NUDGE and gold[r["id"]]["decision"] not in NUDGE]
    balls = [r for r in read if isinstance(r.get("output"), dict)]

    def on_gold(record):
        quote = norm(gold[record["id"]].get("evidence_quote") or "")
        return any(difflib.SequenceMatcher(None, quote, norm(e["text"]), autojunk=False).find_longest_match(
            0, len(quote), 0, len(e["text"])).size >= 0.5 * len(quote) for e in record.get("evidence") or [])

    print("gold outside the admissible answers: %d %s" % (len(outside), outside))
    print("gold: units=%d agreement=%d | rule-decided units=%d, gold other than RAS on %d | model-read units=%d "
          "agreement=%d/%d = %.1f%% | ball agreement=%d/%d" % (
              len(records), agree(records), len(rule), len(rule) - agree(rule),
              len(read), agree(read), len(read), 100.0 * agree(read) / max(1, len(read)),
              sum(r["output"].get("ball") == ball_of(gold[r["id"]].get("who")) for r in balls), len(balls)))
    print("delivered (proof held): %d/%d, agreement on delivered %d/%d = %.1f%% | evidence on the gold passage %d/%d" % (
        len(proved), len(read), agree(proved), len(proved), 100.0 * agree(proved) / max(1, len(proved)),
        sum(on_gold(r) for r in proved), len(proved)))
    reading = [r for r in read if r["error"] is None and r.get("output")
               and not [c for c in r["proof"] if not c["ok"] and c["name"] not in FORM]]
    print("reading list (the draft's form aside): %d/%d, agreement %d/%d = %.1f%% | evidence on the gold passage %d/%d" % (
        len(reading), len(read), agree(reading), len(reading), 100.0 * agree(reading) / max(1, len(reading)),
        sum(on_gold(r) for r in reading), len(reading)))
    print("confusions (gold -> answered):", sorted(pairs.items(), key=lambda kv: -kv[1]))
    print("accepted drift (delivered triage, gold %s answered otherwise): %d %s" % (" or ".join(NUDGE), len(drift), drift))
    print("relance delivered where the gold says RAS or pause: %d %s" % (len(spam), spam))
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
        if args.route:                  # a model reached through a hub: the route carries the URL and the key
            args.base_url, headers = route(args.route, args.model)
        else:
            headers = secret_headers(args.env_file, args.env_name)
        answer = model_ask(args, headers, now)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(lambda unit: triage(unit, answer, now, args.max_chars, lane, args.repairs), units))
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
    running.add_argument("--model", help="the served name of the producer; its hub id with --route")
    running.add_argument("--env-file")
    running.add_argument("--env-name")
    running.add_argument("--route", help="the sk-agent config: the entry named --model carries the URL and the key")
    running.add_argument("--gate", action="store_true",
                         help="read the capacity of a shared engine before every call; red or unreadable waits, "
                              "then leaves the unit to the next pass")
    running.add_argument("--gate-url", default=GATE_URL, help="the /metrics of that engine")
    running.add_argument("--lane", default="", help="the lane that sweeps; it is « us » in the prompt")
    running.add_argument("--now", help="UTC time of the sweep, ISO; default: now")
    running.add_argument("--max-chars", type=int, default=24000)
    running.add_argument("--workers", type=int, default=4)
    running.add_argument("--timeout", type=int, default=600)
    running.add_argument("--max-tokens", type=int, default=4096)
    running.add_argument("--temperature", type=float, default=0.6)
    running.add_argument("--seed", type=int, default=42)
    running.add_argument("--repairs", type=int, default=1, help="more asks while the proof fails")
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
    if args.command == "run" and not args.gold and not (args.route or args.base_url):
        parser.error("run needs --base-url, or --route, or --gold")
    if args.command == "run" and not args.gold and not args.model:
        parser.error("run needs --model unless --gold is given")
    return {"collect": collect, "run": run, "score": score}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
