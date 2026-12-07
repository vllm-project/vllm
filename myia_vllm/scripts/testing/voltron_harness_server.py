#!/usr/bin/env python3
"""Service harnais voltron — API HTTP locale (adoption flotte, mandat user 18/11).

UNE requête → réponse déjà fiabilisée. La chaîne worker (voltron-1.7B local,
:5028) + réparation dirigée (≤2 tours, delta signé du gate) + coordinateur
(swift-1.5-27b via hub claudish) tourne DANS le service ; chaque étage est
re-gaté par le CONTRAT fourni par l'appelant. L'appelant lit ok/détail — le
coût de vérification est déjà payé (critère d'adoption FrogNano : vérification
≪ refaire soi-même).

Types de tâches (familles mesurées, banc real_task_bench 40/40 en chaîne
complète ; le service exécute a → réparation → b (second lecteur mini, si
VOLTRON_DUO_MODEL) → c, chaque étage re-gaté — cf.
docs/voltron-harness-adoption.md) :

  extract  {data, fields[, verbatim=True]}   → JSON exact, valeurs verbatim
  classify {data, classes}                   → {"classe","ligne_cle"} preuve verbatim
  numbers  {data, report_prompt, numbers}    → rapport citant exactement ces nombres
  diff     {a, b}  (JSON tous deux)          → l'outil calcule le diff, le modèle
                                               rédige le rapport (pivot-outil v2.1)

Tâches longues : POST /v1/jobs {"tasks":[...]} → job_id (exécution en fond,
persistée sur disque) ; GET /v1/jobs/<id> pour suivre. Reprise : au boot, un
job 'running' dont le thread est mort voit ses tâches restantes RELANCÉES
(la charge est persistée) ; les jobs pré-reprise deviennent 'orphaned'.

Lot SYNCHRONE (03/12) : POST /v1/tasks {"type":..., <contrat partagé>,
"items":[<data 1>, ...]} → UNE tâche gatée PAR élément, réponse dans l'ordre,
`failed` = indices en échec, `len(results) == len(items)` toujours. Répond à
l'aléa mesuré le 03/12 (#624) : un `data` multi-lignes passé à /v1/task rend
UN objet — `ok=true` ne prouvait que la présence des clés, pas la couverture.
Au-delà de 32 éléments (ou sans attente client) : /v1/jobs.

Façade OpenAI (26/11) : GET /v1/models + POST /v1/chat/completions — pour les
clients qui ne savent qu'appeler un modèle (SDK OpenAI, proxys, présets
sk-agent). UNE tâche par appel : l'objet JSON de /v1/task dans le contenu du
dernier message user, le JSON du résultat dans choices[0].message.content.
Pas de chat libre pour autant — le service n'a jamais livré de texte non gaté :
un message sans tâche reconnaissable reçoit la carte d'emploi (FACADE_HELP).

Attribution (26/11) : X-Voltron-Caller: <nom> range l'appel sous ce nom dans
`by_caller` (GET /v1/usage) ; X-Voltron-Probe: 1 exécute HORS compteur
d'adoption ; le journal d'accès des routes d'exécution porte l'appelant, la
nature sonde/adoption et le User-Agent. Déclaratif — distingue, n'autorise rien.
Repli hub (03/12) : sans X-Voltron-Caller, l'en-tête `x-claudish-client:
<machine>:<workspace>` que compose claudish pour un endpoint opté en
attribution client sert d'appelant — un appel via le hub n'est jamais
« anonymous » (voir HUB_CALLER_HEADER).

Auto-guérison : si l'engine :5028 est muet, `docker start voltron-harness`
puis attente santé ≤240 s. Une tâche coupée par une indisponibilité TRANSITOIRE
de l'engine est attendue puis rejouée (≤2 fois ; 1 h d'attente pour un job en
fond, 2 min pour un appel synchrone) — elle n'est plus livrée en échec.
Bind par défaut 127.0.0.1:5029 (usage local machine, même politique que l'engine d'éval :
keyless en boucle locale). VOLTRON_BIND hors loopback (hub claudish, 28/11) exige
VOLTRON_INBOUND_KEY : sans clé le démarrage est REFUSÉ, et les appels distants
portent `Authorization: Bearer <clé>` ou `X-Voltron-Key`. /health reste ouvert.

Clé hub : env ZAI_API_KEY au lancement du serveur (résolue en mémoire par
start_voltron_service.ps1 depuis ~/.claude.json, jamais écrite sur disque).
Absent → phase C sautée, la réponse porte stage="a" + note. VOLTRON_DUO_MODEL
(phase B) exige la même clé : vide (défaut) = chaîne a→c d'avant.
"""
import concurrent.futures
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys_dir = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, sys_dir)
import real_task_bench as rb  # checkers + extraction JSON éprouvés du banc

# Les logs du service sont FRANÇAIS (accents, tirets cadratins, « ≤ ») et les
# réponses HTTP de l'UTF-8 ; le log doit l'être aussi. Défaut mesuré 24/11 : la
# console Windows cp1252 levait UnicodeEncodeError DANS un print de rejeu —
# une coupure d'engine devenait « stage: error » au lieu d'être rejouée.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass  # flux redirigé sans reconfigure : on garde le comportement d'avant

ENGINE_URL = "http://127.0.0.1:5028"
# Modèle et conteneur surchargeables par l'environnement : une bascule de
# modèle (voltron 1.0 -> 1.1, 27/11) ne touche pas au code.
ENGINE_MODEL = os.environ.get("VOLTRON_ENGINE_MODEL", "voltron-1-mini")
ENGINE_CONTAINER = os.environ.get("VOLTRON_ENGINE_CONTAINER", "voltron-harness")
# CHANGES_REQUESTED ai-01 §7-8 : aucune adresse LAN ni chemin machine versionnés
# — tout par environnement, le lanceur local fournit les valeurs (exemple
# documenté dans docs/voltron-harness-adoption.md §1).
HUB_URL = os.environ.get("VOLTRON_HUB_URL", "")  # chat() ajoute /v1/chat/completions
HUB_MODEL = os.environ.get("VOLTRON_HUB_MODEL", "swift-1.5-27b")
PORT = 5029
# --- exposition reseau (28/11) : le hub claudish ne peut pas joindre le
# loopback d'une AUTRE machine. Le proprietaire du hub a donc nomme le
# prerequis : ecoute LAN sur ce siege AVEC garde de cle entrante. La garde
# passe en premier — un bind non-loopback sans cle refuse le demarrage.
BIND = os.environ.get("VOLTRON_BIND", "127.0.0.1")
INBOUND_KEY = os.environ.get("VOLTRON_INBOUND_KEY", "")
INBOUND_HEADER = "X-Voltron-Key"


def _is_loopback(ip):
    """127.0.0.1/::1 (et la forme mappee ::ffff:127.0.0.1) = le siege lui-meme."""
    ip = (ip or "").strip()
    if ip.startswith("::ffff:"):
        ip = ip[7:]
    return ip in ("127.0.0.1", "::1") or ip.startswith("127.")


def validate_bind(bind, key):
    """None si l'exposition demandee est sure, message d'erreur sinon.

    Loopback : aucune cle requise (comportement d'avant, service local).
    Toute autre adresse : cle entrante OBLIGATOIRE — un bind LAN sans garde
    ouvrirait a tout le reseau un service qui depense des jetons hub.
    """
    if _is_loopback(bind) or key:
        return None
    return ("VOLTRON_BIND=%r sans VOLTRON_INBOUND_KEY : exposition reseau refusee "
            "(un service sans cle ne sort pas du loopback)" % bind)


def inbound_authorized(client_ip, headers, key=None):
    """True si la requete peut etre servie.

    - aucune cle configuree : le service ne doit ecouter qu'en loopback
      (validate_bind le garantit) ;
    - requete du siege (loopback) : toujours servie — sondes de vigie inchangees ;
    - sinon : cle exigee, en `Authorization: Bearer` (convention OpenAI, ce que
      le hub sait deja envoyer) ou en en-tete `X-Voltron-Key`.

    Comparaison a temps constant : une cle ne se devine pas au chronometre.
    """
    key = INBOUND_KEY if key is None else key
    if not key or _is_loopback(client_ip):
        return True
    given = headers.get(INBOUND_HEADER) or ""
    if not given:
        auth = headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            given = auth[7:].strip()
    return hmac.compare_digest(given, key)


_data_root = os.path.join(os.path.expanduser("~"), ".voltron_harness")
JOBS_DIR = os.environ.get("VOLTRON_JOBS_DIR") or os.path.join(_data_root, "jobs")
USAGE_PATH = os.environ.get("VOLTRON_USAGE_PATH") or os.path.join(_data_root, "usage.json")
# compteur DURABLE (piège po-2025 : les compteurs engine avancent en fin de
# requête et repartent à zéro au boot — l'instrument d'adoption doit survivre
# aux restarts)
MAX_DATA_CHARS = 20000  # garde contexte 32K : data + prompt + réponse
MAX_DEFS_CHARS = 4000   # class_definitions sérialisées (contexte, pas corpus)
MAX_BODY_BYTES = 2 * 1024 * 1024  # borne POST (CHANGES_REQUESTED §6)
# Attribution d'un appel (26/11). `X-Voltron-Caller` est DÉCLARATIF : l'appelant
# se nomme pour être distingué dans `by_caller` (/v1/usage) et dans le journal
# d'accès. Mesure fondatrice : deux appels comptés comme adoption le 26/11 à
# 00:04Z étaient la sonde d'une session sœur sans X-Voltron-Probe — aucune
# trace ne disait QUI avait appelé.
CALLER_HEADER = "X-Voltron-Caller"
# Repli quand l'appel vient du HUB plutôt que d'un client direct (03/12). Un
# `customEndpoint` claudish peut être opté en attribution client (#686) ; le
# hub ajoute alors à CHAQUE requête `x-claudish-client: <machine>:<workspace>`,
# composé de ses propres en-têtes entrants, une partie manquante lisant
# `unknown` — jamais absent. C'est le seul discriminant d'appelant derrière un
# endpoint servi sous UNE clé, exactement notre cas : sans ce repli, tout appel
# hub tomberait en `anonymous` et l'adoption ne serait pas attribuable (le
# critère de sortie de #626 est « attribués par appelant »). Déclaratif comme
# CALLER_HEADER, même normalisation ; jamais une authentification.
HUB_CALLER_HEADER = "x-claudish-client"
CALLER_MAX = 32           # au-delà, les nouveaux noms tombent dans « _others »
CALLER_MAX_LEN = 40       # longueur de la clé AVANT le condensat de troncature
_CALLER_KEEP = re.compile(r"[A-Za-z0-9.-]")
_UA_RE = re.compile(r"[^\x20-\x7e]")
# Routes d'EXÉCUTION : les seules dont le journal d'accès porte l'appelant
_EXEC_ROUTES = {"/v1/task", "/v1/tasks", "/v1/jobs", "/v1/chat/completions"}
JOB_CONCURRENCY = 6     # moteur mesuré N=64 (3 673 t/s) ; 6 laisse la place
                         # aux appels /v1/task directs et borne la charge hub
MAX_BATCH_ITEMS = 32    # lot SYNCHRONE /v1/tasks : 32 éléments / 6 en vol
                         # ≈ 6 vagues ; au-delà le client HTTP risque son
                         # propre timeout → /v1/jobs (pas de borne client)
MAX_REPAIR_ROUNDS = 2
# Coupure d'engine TRANSITOIRE (moteur tué, VM WSL recyclée, boot en cours) :
# on attend le moteur et on REJOUE la tâche au lieu de la livrer en échec.
# Bornes mesurées sur po-2028 (8 tirs de la garde anti-famine du commit,
# 20-23/11) : moteur servi 1 min 49 s à 2 min 06 s après le tir, 8 min 52 s au
# pire — au-delà des 240 s d'ensure_engine.
ENGINE_BOOT_WAIT_S = 240  # auto-guérison avant une tâche ; boot mesuré 115-150 s
ENGINE_NUDGE_EVERY_S = 30  # moteur muet pendant une attente : docker start / 30 s
ENGINE_RETRIES = 2
ENGINE_WAIT_JOB_S = 3600  # job en fond : personne n'attend — tolérance 1 h
ENGINE_RETRIES_SYNC = 1
ENGINE_WAIT_SYNC_S = 120  # borne d'ATTENTE du rejeu synchrone ; s'ajoute aux
                          # appels modèle en cours. Pour une tâche longue :
                          # préférer /v1/jobs, qui n'a pas de timeout client.

# Ancrage de format par contrat (mesuré 20/11) : sans préremplissage, le 1.7B
# délibère en prose et le livrable arrive noyé — ou jamais (max_tokens épuisé
# en raisonnement). Prérempli, il complète mécaniquement. La réponse du moteur
# ne contient PAS le préfixe : gate et assemblage le recollent.
PREFILLS = {"extract": "{", "numbers": "Rapport : "}
HUB_KEY = os.environ.get("ZAI_API_KEY")  # figé au démarrage du serveur

# --- phase B : second lecteur, le mini tier de la flotte (frognano-4b, po-2025)
# par le hub claudish, inséré entre le worker local (a) et le coordinateur 27B
# (c). Mesuré le 28/11 sur les deux bancs gelés, tâche à tâche : la cascade
# GÂTÉE a→b atteint le plafond de l'union — socle 93/120 (voltron 87, frog
# 82), pack réel 32/40 (18, 28) — pour un appel mini par échec de a, et sans
# coordinateur sur les tâches que b résout. Vide = étage absent (chaîne
# d'avant). Jamais l'endpoint vLLM direct de po-2025 (:5003) : le mini se
# consomme par le hub, qui porte l'attribution et garde sa clé de transport.
DUO_MODEL = os.environ.get("VOLTRON_DUO_MODEL", "")
DUO_MAX_TOKENS = int(os.environ.get("VOLTRON_DUO_MAX_TOKENS", "400"))
DUO_TIMEOUT_S = float(os.environ.get("VOLTRON_DUO_TIMEOUT_S", "120"))
# thinking coupé : mesuré sur le hub — réponse directe (36 jetons), sans trace
# de raisonnement à extraire ; chat_template_kwargs est un corps de requête.
DUO_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
# User-Agent des appels au hub (revue #646) : le « Python-urllib/3.x » par
# défaut ne dit pas quel étage a appelé — le hub attribue ainsi b et c.
UA_STAGE_B = "voltron-harness/stage-b"
UA_STAGE_C = "voltron-harness/stage-c"

_jobs_lock = threading.Lock()
_jobs = {}  # id -> dict(status, name, total, done, results)


# ---------------------------------------------------------------- transport

def chat(url, model, messages, max_tokens=400, timeout=120, api_key=None, prefill=None,
         extra_body=None, user_agent=None):
    msgs = list(messages)
    if prefill:
        msgs.append({"role": "assistant", "content": prefill})
    payload = {"model": model, "messages": msgs,
               "max_tokens": max_tokens, "temperature": 0.0}
    if prefill:
        # continuation assistant : vLLM exige ce couple, 400 BadRequest sinon
        # (mesuré 20/11). La réponse ne contient PAS le préfixe — l'appelant
        # concatène prefill + complétion pour reconstituer le JSON complet.
        payload["continue_final_message"] = True
        payload["add_generation_prompt"] = False
    if extra_body:
        # corps propre au lecteur (ex. chat_template_kwargs du mini)
        payload.update(extra_body)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if user_agent:
        headers["User-Agent"] = user_agent
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"] or ""


_ALIVE_TTL_S = 10.0  # un verdict VRAI est réutilisé 10 s : les sondes de
                     # surveillance ne facturent pas un forward chacune
_alive_lock = threading.Lock()
_engine_state = {"status": None, "detail": "", "at": 0.0}


def _probe_generation(timeout):
    """UNE génération d'un jeton : la seule preuve de vie du moteur.

    Mesuré 27/11 21:08Z : `/health` rendait 200 sur un moteur au contexte
    CUDA déjà perdu ; la première génération a rendu 500 (`EngineDeadError`).
    Retourne (constat, détail) :
      - "ok"     : le moteur génère ;
      - "down"   : rien n'écoute, ou sonde sans réponse sous `timeout`
                   (surcharge possible) -> start et attente, jamais restart ;
      - "dead"   : l'API répond mais la sonde rend 5xx ou est coupée ->
                   `docker restart` est le geste (`start` est un no-op) ;
      - "config" : 4xx (nom de modèle inconnu) -> restart inutile, le
                   détail est exposé par /health.
    """
    payload = {"model": ENGINE_MODEL, "max_tokens": 1, "temperature": 0.0,
               "ignore_eos": True,
               "messages": [{"role": "user", "content": "ok"}]}
    req = urllib.request.Request(ENGINE_URL + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return "ok", ""
    except urllib.error.HTTPError as exc:
        try:
            body = (exc.read() or b"")[:200].decode("utf-8", errors="replace")
        except Exception:
            body = ""
        kind = "dead" if 500 <= exc.code < 600 else "config"
        return kind, f"génération HTTP {exc.code}: {body}"
    except Exception as exc:
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(reason, TimeoutError):
            return "down", f"génération sans réponse sous {timeout} s: {exc!r}"[:200]
        return "dead", f"génération coupée: {exc!r}"[:200]


def engine_healthy(timeout=2):
    """Vivacité REELLE : `/health` puis une génération d'un jeton.

    Un verdict VRAI est mémorisé _ALIVE_TTL_S ; un verdict FAUX ne l'est
    jamais — une décision de soin ou un échec de tâche ne se prennent pas
    sur un cache. Le dernier constat reste lisible dans _engine_state."""
    with _alive_lock:
        if (_engine_state["status"] == "ok"
                and time.monotonic() - _engine_state["at"] < _ALIVE_TTL_S):
            return True
    prev = _engine_state["status"]
    status, detail = "down", ""
    try:
        with urllib.request.urlopen(ENGINE_URL + "/health", timeout=timeout) as r:
            if r.status == 200:
                status, detail = _probe_generation(max(timeout, 10))
            else:
                detail = f"/health {r.status}"
    except Exception as exc:
        detail = repr(exc)[:200]
    with _alive_lock:
        _engine_state.update(status=status, detail=detail, at=time.monotonic())
    if status != "ok" and status != prev:
        print(f"[engine] vivacité {status}: {detail}", flush=True)
    return status == "ok"


def _docker_start():
    """Relance le conteneur de l'engine, sans attendre. Le verbe suit le
    dernier constat de vivacité (`_engine_state`) :
      - rien n'écoute -> `docker start` : un conteneur arrêté ou en boot
        n'est jamais redémarré (un restart tuerait le boot en cours) ;
      - l'API répond mais la génération de sonde rend 5xx -> `docker restart` :
        `start` est un no-op sur un conteneur en marche ;
      - conteneur démarré depuis moins de ENGINE_BOOT_WAIT_S -> rien : le
        boot n'est pas fini.
    Retourne (tentative, message) : faux seulement si la CLI est absente —
    plus rien à tenter de ce côté. Une CLI bloquée ou un daemon injoignable
    (VM WSL en cours de recyclage) n'est PAS une raison de renoncer : la
    politique de restart du conteneur peut le ramener seule."""
    with _alive_lock:
        dead = _engine_state["status"] == "dead"
    verb = "start"
    if dead:
        try:
            p = subprocess.run(
                ["docker", "inspect", "--format",
                 "{{.State.Running}} {{.State.StartedAt}}", ENGINE_CONTAINER],
                capture_output=True, timeout=20)
            fields = (p.stdout or b"").decode("utf-8", errors="replace").split()
            running = p.returncode == 0 and bool(fields) and fields[0] == "true"
            age = None
            if running and len(fields) > 1:
                try:
                    started = datetime.strptime(
                        fields[1][:19], "%Y-%m-%dT%H:%M:%S").replace(
                        tzinfo=timezone.utc)
                    age = (datetime.now(timezone.utc) - started).total_seconds()
                except Exception:
                    age = None
            if running and (age is None or age < ENGINE_BOOT_WAIT_S):
                return True, (f"{ENGINE_CONTAINER} démarré depuis moins de "
                              f"{ENGINE_BOOT_WAIT_S} s ou date illisible — pas "
                              f"de restart, boot en cours")
            if running:
                verb = "restart"
        except FileNotFoundError as exc:
            return False, f"docker inspect échoué: {exc!r}"
        except Exception as exc:
            # inspect illisible : on ne redémarre pas à l'aveugle
            return True, f"docker restart non tenté ({exc!r})"
    try:
        p = subprocess.run(["docker", verb, ENGINE_CONTAINER],
                           capture_output=True,
                           timeout=120 if verb == "restart" else 30)
        if p.returncode != 0:
            # Un refus (conteneur inconnu, daemon indisponible) n'est pas un
            # succès : le diagnostic accompagne le retry, sans journal à 30 s.
            err = (p.stderr or b"").decode("utf-8", errors="replace").strip()
            return True, f"docker {verb} returncode={p.returncode}: {err[:400]}"
    except FileNotFoundError as exc:
        return False, f"docker {verb} échoué: {exc!r}"
    except Exception as exc:
        return True, f"docker {verb} sans effet ({exc!r})"
    return True, ""


def ensure_engine():
    """Auto-guérison : docker start + attente santé. Retourne (ok, message)."""
    if engine_healthy():
        return True, ""
    # La même porte single-flight que l'attente : six tâches simultanées sur un
    # engine muet ne doivent pas lancer six `docker start` (revue #599 D2).
    started, msg = _nudge_engine(time.monotonic())
    if not started:
        return False, msg
    if _wait_engine(ENGINE_BOOT_WAIT_S):
        return True, ""
    return False, f"engine {ENGINE_CONTAINER} muet après relance docker " \
                  f"({ENGINE_BOOT_WAIT_S} s)" + (f" ; {msg}" if msg else "")


def _is_engine_blip(exc):
    """Vrai pour une COUPURE de transport vers l'engine (moteur tué, VM
    recyclée, boot en cours) — à opposer à un refus du moteur (HTTPError 4xx/5xx :
    la requête est en cause, la rejouer ne sert à rien)."""
    if isinstance(exc, urllib.error.HTTPError):
        return False
    return isinstance(exc, (urllib.error.URLError, OSError,
                            http.client.HTTPException))


def _engine_error(step, exc, t0, turns):
    """Résultat d'échec engine ; `transient` dit si la coupure est rejouable
    par _run_task_resilient."""
    return {"ok": False, "stage": "engine-error", "answer": "",
            "detail": f"{step}: appel engine échoué: {exc!r}", "turns": turns,
            "dt_s": round(time.time() - t0, 2), "transient": _is_engine_blip(exc)}


# ---------------------------------------------------------------- contrats

def top_diff(a, b):
    """Diff de PREMIER niveau {clé: [valeur_a, valeur_b]} — le contrat mesuré
    v2.1 (check_report : valeurs sérialisées >60 chars exemptées de citation
    verbatim, la mention de clé + qualificatif suffit). Les sous-objets restent
    des valeurs entières."""
    return {k: [a.get(k), b.get(k)] for k in set(a) | set(b) if a.get(k) != b.get(k)}


_SPEC_TYPES = {"string", "number", "integer", "boolean"}


def extract_spec(raw, fields):
    """Contrat de vérification PAR CHAMP (`spec`, optionnel) :
    {champ: {type|enum|pattern}} → (spec normalisé, erreur).

    Pourquoi (mesuré 28/11, session duo) : `extract` sans `verbatim` ne vérifie
    que les CLÉS — 6 erreurs de valeur sur 12 traversaient toute la chaîne, et
    un 3ᵉ modèle ne les voyait pas davantage. Ce qui les voit est un gate plus
    fort et déterministe : type, énumération, motif. Rien d'inféré."""
    if raw is None:
        return {}, None
    if not isinstance(raw, dict):
        return None, "'spec' = objet {champ: {type|enum|pattern}}"
    out = {}
    for k, v in raw.items():
        if k not in fields:
            return None, f"spec: champ {k!r} absent de 'fields'"
        if not isinstance(v, dict) or not v:
            return None, f"spec[{k!r}] = objet non vide {{type|enum|pattern}} requis"
        extra = set(v) - {"type", "enum", "pattern"}
        if extra:
            return None, f"spec[{k!r}]: clés inconnues {sorted(extra)}"
        s = {}
        if "type" in v:
            if v["type"] not in _SPEC_TYPES:
                return None, f"spec[{k!r}].type doit être {sorted(_SPEC_TYPES)}"
            s["type"] = v["type"]
        if "enum" in v:
            if not isinstance(v["enum"], list) or not v["enum"]:
                return None, f"spec[{k!r}].enum = liste non vide"
            s["enum"] = v["enum"]
        if "pattern" in v:
            if not isinstance(v["pattern"], str) or not v["pattern"]:
                return None, f"spec[{k!r}].pattern = chaîne non vide"
            try:
                s["pattern"] = re.compile(v["pattern"])
            except re.error as exc:
                return None, f"spec[{k!r}].pattern invalide: {exc}"
        out[k] = s
    return out, None


def _json_eq(a, b):
    """Égalité JSON : `true` n'est PAS `1` ; `1` et `1.0` sont le même nombre
    (Python les compare égaux, `bool` est une sous-classe de `int` — d'où ceci)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _spec_ok(s, val):
    """Un champ est conforme à son spec : type EXACT (bool n'est pas un
    nombre), valeur dans `enum`, `pattern` en correspondance TOTALE."""
    if not s:
        return True
    t = s.get("type")
    if t == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            return False
    elif t == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
    elif t == "boolean":
        if not isinstance(val, bool):
            return False
    elif t == "string":
        if not isinstance(val, str):
            return False
    if "enum" in s and not any(_json_eq(val, e) for e in s["enum"]):
        return False
    if "pattern" in s and not (isinstance(val, str) and s["pattern"].fullmatch(val)):
        return False
    return True


def _normalize_extract_value(spec, value):
    """Normalize only canonical numeric strings that fail their original spec."""
    if not spec or not isinstance(value, str) or _spec_ok(spec, value):
        return value
    kind = spec.get("type")
    integer = r"(?:0|-[1-9][0-9]*|[1-9][0-9]*)"
    if kind == "integer" and re.fullmatch(integer, value):
        try:
            return int(value)
        except ValueError:
            return value
    if kind == "number" and re.fullmatch(
            rf"(?:{integer}|-?(?:0|[1-9][0-9]*)\.[0-9]+)", value):
        try:
            result = float(value) if "." in value else int(value)
            if isinstance(result, float) and not math.isfinite(result):
                return value
            return result
        except ValueError:
            return value
    return value


_SEP_MILLIERS = "    "  # espace, insécable, fine insécable, fine


def _bornes_nombre(motif):
    """Bornes d'un nombre dans du texte libre : ni chiffre/lettre/underscore
    accolé, et surtout pas un morceau d'un AUTRE nombre. `(?<![.,])` refuse la
    partie décimale servie seule (« 5 » dans « 12.5 », « 500 » dans « 1,500 ») ;
    `(?![.,]\\d)` refuse le préfixe entier d'un décimal (« 12 » dans « 12.5 »).
    Mesuré 05/12 (#705) : les deux passaient, donc `{"montant": 12}` et
    `{"montant": 5}` étaient acceptés sur une source qui dit 12.5."""
    return (rf"(?<![A-Za-z0-9_])(?<![.,]){motif}"
            rf"(?![A-Za-z0-9_])(?![.,]\d)")


def _motifs_milliers(v):
    """Écritures d'un nombre avec séparateurs de MILLIERS par espace :
    `1 250` pour 1250, `1 250,5` pour 1250.5, `1 234 567` pour 1234567.

    Le point et la virgule ne sont PAS traités comme séparateurs de milliers :
    « 1,250 » vaut 1.25 en français, et l'accepter comme 1250 laisserait passer
    une valeur fausse — c'est le sens du gate. Décision consignée sur #705."""
    s = str(v)
    if "e" in s or "E" in s:
        return []
    negatif = s.startswith("-")
    if negatif:
        s = s[1:]
    entier, _, frac = s.partition(".")
    if not entier.isdigit() or len(entier) <= 3:
        return []
    groupes, i = [], len(entier)
    while i > 3:
        groupes.insert(0, entier[i - 3:i])
        i -= 3
    groupes.insert(0, entier[:i])
    sep = "[" + re.escape(_SEP_MILLIERS) + "]+"
    motif = ("-" if negatif else "") + groupes[0] + "".join(
        sep + g for g in groupes[1:])
    if frac:
        motif += "[.,]" + frac
    return [motif]


def _number_in_data(v, data):
    """Un nombre extrait figure-t-il dans les Données ? Même règle de bornes
    que le contrat `numbers` (aucun chiffre ni caractère d'identifiant accolé),
    plus les bornes décimales de `_bornes_nombre` ; « . » et « , » sont
    acceptés comme séparateur décimal, et les séparateurs de milliers par
    espace sont tolérés (`1 250` = 1250). `1250.0` = `1250` (le JSON n'a qu'un
    type nombre)."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    motif = re.escape(str(v)).replace(r"\.", "[.,]")
    if re.search(_bornes_nombre(motif), data):
        return True
    return any(re.search(_bornes_nombre(m), data)
               for m in _motifs_milliers(v))


def _enum_reachable(member, data):
    """Un membre d'`enum` peut-il seulement ÊTRE RENDU sous le gate `extract` ?

    Le gate contrôle deux classes de valeurs : les chaînes (`str(v) in data`,
    verbatim par sous-chaîne) et les nombres (`_number_in_data`). Booléens,
    `null`, objets et listes n'y sont pas soumis ⇒ toujours atteignables.
    C'est la définition EXACTE du gate, pas une heuristique : si aucun membre
    n'est atteignable, aucun des deux contrôles ne peut être satisfait en même
    temps que l'`enum`, donc le spec est insatisfiable (#705 point 4).

    Volontairement PAS pris en compte : les interactions `type`/`pattern`.
    Un membre atteignable mais incompatible avec le type reste envoyé au
    moteur (5 tours) — un raté, jamais un faux refus."""
    if isinstance(member, bool) or member is None:
        return True
    if isinstance(member, str):
        return member in data
    if isinstance(member, (int, float)):
        return _number_in_data(member, data)
    return True


def build_contract(t):
    """Valide la tâche entrante → (contract, prompt, gate_fn, feedback_fn, max_tokens)."""
    ty = t.get("type")
    if ty == "extract":
        data, fields = t.get("data", ""), t.get("fields")
        if not isinstance(fields, list) or not fields or not all(isinstance(f, str) for f in fields):
            return None, "extract: 'fields' = liste non vide de chaînes requis"
        if len(data) > MAX_DATA_CHARS:
            return None, f"extract: data > {MAX_DATA_CHARS} caractères"
        spec, spec_err = extract_spec(t.get("spec"), fields)
        if spec_err:
            return None, f"extract: {spec_err}"
        instruction = t.get("instruction") or (
            f"Extrais les champs suivants des Données : {fields}")
        contract = {"data": data, "fields": fields, "verbatim": bool(t.get("verbatim", True)),
                    "spec": spec}

        # `enum` insatisfiable (#705 point 4, mesuré 05/12) : sous `verbatim`,
        # le gate exige que la valeur figure dans les Données ; un `enum` dont
        # AUCUN membre n'y figure est donc insatisfiable par construction. Le
        # refus coûtait la chaîne entière — 5 tours, ~28 s de mur, dont un appel
        # d'étage `c` sur le Swift partagé (journal 17:52:14→17:52:42Z) — pour
        # un verdict décidable sans moteur. `verbatim: false` lève le contrôle :
        # c'est son sens (valeurs reconstruites).
        if contract["verbatim"] and spec:
            dead = {k: s["enum"] for k, s in spec.items()
                    if "enum" in s
                    and not any(_enum_reachable(m, data) for m in s["enum"])}
            if dead:
                shown = json.dumps(dead, ensure_ascii=False)
                if len(shown) > 300:
                    shown = shown[:297] + "..."
                return None, ("extract: spec insatisfiable — aucun membre de 'enum' "
                              f"ne figure dans les Données pour {shown} (le gate "
                              "verbatim l'exigerait ; 'verbatim': false si les "
                              "valeurs sont reconstruites, pas recopiées)")

        def gate(out):
            objs = rb.extract_json_objs(out)
            if not objs:
                return False, "aucun objet JSON parsable dans la réponse"
            obj = objs[0] if any(o.get(f) is not None for o in objs for f in fields) \
                else rb.merged_json_obj(out)
            missing = [f for f in fields if f not in obj]
            extra = [k for k in obj if k not in fields]
            if missing or extra:
                return False, f"clés manquantes {missing}, en trop {extra}"
            # Une chaîne numérique canonique (#705 point 5) suit la règle des
            # Nombres, pas celle des chaînes : une source écrite « 1 250 » est
            # souvent rendue "1250". Le contrôle des chiffres, lui, lit la
            # chaîne d'origine.
            normalized = {f: _normalize_extract_value(contract["spec"].get(f), obj[f])
                          for f in fields}
            if contract["verbatim"]:
                bad = [k for k, v in obj.items()
                       if isinstance(v, str) and str(v) not in data
                       and isinstance(normalized[k], str)]
                if bad:
                    return False, f"valeurs non verbatim (reformulées): {bad}"
                # Nombres (#694) : le verbatim ne couvrait que les chaînes, donc
                # un `enum` qui exclut la vraie valeur faisait écrire au modèle
                # un nombre absent de la source — et le gate l'acceptait (mesuré
                # 04/12 : enum [999] sur une source à 1250 → {"montant": 999},
                # ok:true, en 2 tours). Une valeur numérique doit figurer dans
                # les Données. `verbatim:false` en dispense : c'est son sens
                # (valeurs reconstruites). Les booléens restent hors contrôle.
                inv = {k: v for k, v in obj.items()
                       if isinstance(v, (int, float)) and not isinstance(v, bool)
                       and not _number_in_data(v, data)}
                if inv:
                    return False, ("valeurs numériques absentes des Données "
                                   f"(inventées ?): {inv}")
            if contract["spec"]:
                if contract["verbatim"]:
                    inv = {f: obj[f] for f in fields
                           if isinstance(obj[f], str) and not isinstance(normalized[f], str)
                           and not _number_in_data(obj[f], data)}
                    if inv:
                        return False, f"valeurs numériques absentes des Données (inventées ?): {inv}"
                bad = [f for f in fields if not _spec_ok(contract["spec"].get(f), normalized[f])]
                if bad:
                    # la contrainte part dans le FEEDBACK, jamais dans le premier
                    # prompt : mesuré 04/12, une ligne de contraintes ajoutée au
                    # prompt a fait basculer un booléen juste en faux (tâche 11
                    # du pack fail-extract, temp 0, A/A stable) — le gate ne doit
                    # pas changer la question, seulement corriger la réponse.
                    return False, ("valeurs hors spec (type/enum/pattern): "
                                   + json.dumps({f: t["spec"][f] for f in bad},
                                                ensure_ascii=False))
            return True, ""

        prompt = (f"Données :\n{data}\n\n{instruction}\nRenvoie UNIQUEMENT un objet JSON avec "
                  f"exactement ces clés : {fields}. Les valeurs sont recopiées mot pour mot "
                  f"depuis les Données, sans reformulation. Les éventuels placeholders entre "
                  f"< > ou \"...\" dans l'instruction sont des indications de FORMAT, pas des "
                  f"valeurs — remplace-les par la valeur réelle extraite des Données. "
                  f"Rien d'autre que le JSON.")

        def fb(detail):
            return (f"Le vérificateur a rejeté ton JSON : {detail}. Renvoie UNIQUEMENT le "
                    f"JSON corrigé, clés exactement {fields}, valeurs recopiées mot pour "
                    f"mot des Données.")
        return contract, prompt, gate, fb, 600

    if ty == "classify":
        data, classes = t.get("data", ""), t.get("classes")
        if not isinstance(classes, list) or not classes:
            return None, "classify: 'classes' = liste non vide requis"
        if len(data) > MAX_DATA_CHARS:
            return None, f"classify: data > {MAX_DATA_CHARS} caractères"
        contract = {"data": data, "classes": classes}

        def gate(out):
            objs = rb.extract_json_objs(out)
            if not objs:
                return False, "aucun objet JSON parsable dans la réponse"
            obj = objs[0]
            cls = obj.get("classe")
            if cls not in classes:
                return False, f"classe '{cls}' hors taxonomie autorisée"
            ev = str(obj.get("ligne_cle", ""))
            # seuil 8 (était 15, héritage FrogNano) : une ligne de code juste
            # fait souvent 8-14 chars — à 15, les cellules courtes sont
            # structurellement ingatables en stage a (mesuré 20/11 : queue
            # stage c 17 % sur cellules C# réelles)
            if len(ev) < 8 or ev not in data:
                return False, "ligne_cle introuvable mot pour mot dans le texte (ou <8 caractères)"
            return True, ""

        prompt = (f"Texte :\n{data}\n\nClasse ce texte dans EXACTEMENT une de ces classes : "
                  f"{classes}. Renvoie UNIQUEMENT un JSON {{\"classe\": ..., \"ligne_cle\": ...}} "
                  f"où ligne_cle est la ligne la plus diagnostique du texte, recopiée mot pour "
                  f"mot (au moins 8 caractères).")
        return contract, prompt, gate, lambda d: (
            f"Classe incorrecte ou preuve invalide : {d}. Classes autorisées : {classes}. "
            f"Renvoie le JSON corrigé, ligne_cle recopiée mot pour mot depuis le Texte."), 400

    if ty == "numbers":
        data, wanted = t.get("data", ""), t.get("numbers")
        rp = t.get("report_prompt", "")
        # isinstance(list) : une chaîne est itérée caractère par caractère
        # (CHANGES_REQUESTED §6) — "44" devenait ["4", "4"]
        if not isinstance(wanted, list) or not wanted or not rp:
            return None, "numbers: 'report_prompt' et 'numbers' (liste non vide) requis"
        if len(data) > MAX_DATA_CHARS:
            return None, f"numbers: data > {MAX_DATA_CHARS} caractères"
        wanted_s = [str(n) for n in wanted]
        contract = {"data": data, "numbers": wanted_s}

        def gate(out):
            miss = [n for n in wanted_s
                    if not re.search(rf"(?<!\d){re.escape(n)}(?!\d)", out)]
            if miss:
                return False, f"nombres manquants dans le rapport : {miss}"
            for m in rb.NUM_RE.findall(out):
                # garde alphanum (celle du banc) : le chiffre d'un identifiant
                # (« le 51 de fable51 ») n'est pas un nombre récitable
                if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(m)}(?![A-Za-z0-9_])", data):
                    return False, f"nombre absent des Données (inventé ?): {m}"
            return True, ""

        prompt = (f"Données :\n{data}\n\n{rp}\nRécite exactement les nombres demandés tels "
                  f"qu'ils figurent dans les Données. N'écris AUCUN nombre qui n'y figure pas.")
        return contract, prompt, gate, lambda d: (
            f"Le vérificateur a rejeté ton rapport : {d}. Récite exactement les nombres "
            f"{wanted_s} depuis les Données, supprime tout nombre absent des Données."), 600

    if ty == "diff":
        a, b = t.get("a", ""), t.get("b", "")
        # bornes d'entrée (CHANGES_REQUESTED §6) : même garde que data
        if not isinstance(a, str) or not isinstance(b, str) \
                or len(a) > MAX_DATA_CHARS or len(b) > MAX_DATA_CHARS:
            return None, f"diff: 'a' et 'b' = chaînes JSON ≤{MAX_DATA_CHARS} caractères"
        try:
            ja, jb = json.loads(a), json.loads(b)
        except Exception as exc:
            return None, f"diff: a et b doivent être du JSON parsable ({exc})"
        diff = top_diff(ja, jb)
        src = json.dumps(ja, ensure_ascii=False) + "\n" + json.dumps(jb, ensure_ascii=False)
        if not diff:
            return None, "diff: aucun écart entre a et b (rien à rapporter)"
        contract = {"diff": diff, "source": src}
        lines = "\n".join(f"- {k} : A={json.dumps(v[0], ensure_ascii=False)} / "
                          f"B={json.dumps(v[1], ensure_ascii=False)}"
                          for k, v in diff.items())
        prompt = (f"Diff calculé par outil entre la config A et la config B :\n{lines}\n\n"
                  f"Rédige un rapport court (2 à 5 phrases) qui cite CHAQUE clé divergente "
                  f"avec ses deux valeurs. Sans clé ni valeur inventée.")
        return contract, prompt, \
            lambda out: rb.CHECKERS["report"](out, contract), \
            lambda d: (f"Le vérificateur a rejeté ton rapport : {d}. Cite CHAQUE clé "
                       f"divergente du diff fourni avec ses deux valeurs, en 2 à 5 phrases, "
                       f"sans clé ni valeur inventée."), 1000

    return None, f"type inconnu: {ty!r} (extract|classify|numbers|diff)"


# ---------------------------------------------------------------- chaîne A→C

COORD_NOTE = ("\n\n(Les tentatives précédentes d'un modèle plus petit ont toutes été rejetées "
              "par un vérificateur mécanique. Réponds au format exact demandé, rien d'autre.)")


def clean_answer(out):
    """Le 1.7B « réfléchit en prose » : ne livrer que la partie après le bloc
    de raisonnement quand il y en a un (mesuré : rapport final correct mais
    noyé après un pavé de brouillon)."""
    return out.split("</think>")[-1].strip() if "</think>" in out else out.strip()


def duo_ready():
    return bool(DUO_MODEL and HUB_URL and HUB_KEY)


def ask_duo(prompt):
    """Phase B : prompt SEC (jamais les brouillons de a), réponse nettoyée ;
    le gate de l'appelant juge. Lève si le hub échoue — l'appelant continue."""
    return clean_answer(chat(HUB_URL, DUO_MODEL, [{"role": "user", "content": prompt}],
                            max_tokens=DUO_MAX_TOKENS, timeout=DUO_TIMEOUT_S,
                            api_key=HUB_KEY, extra_body=DUO_EXTRA_BODY,
                            user_agent=UA_STAGE_B))


def run_classify(t):
    """Classify en DEUX appels préremplis, un champ chacun. Sur un prompt
    combiné, le 1.7B délibère en prose et n'émet jamais le JSON (mesuré 20/11 :
    3/3 escalades en stage c, max_tokens épuisé en raisonnement) ; prérempli,
    il complète mécaniquement. La preuve est LIÉE au verdict : l'étape B
    reçoit la classe choisie en A et copie la ligne qui la justifie — gate
    inchangé (classe ∈ taxonomie, ligne_cle verbatim ≥8)."""
    built = build_contract(t)
    if isinstance(built, tuple) and built[0] is None and len(built) == 2:
        return {"ok": False, "stage": "reject", "answer": "", "detail": built[1],
                "turns": 0, "dt_s": 0.0}
    contract, prompt, gate, feedback, _ = built
    data, classes = contract["data"], contract["classes"]
    t0 = time.time()

    # définitions optionnelles (axe consommateur claudish-cd 20/11 : confusion
    # fondations=def réutilisable vs exercice=consigne à compléter = 60-75 %
    # de précision fine sans elles). Injectées comme contexte, la gate reste
    # inchangée (classe ∈ taxonomie, preuve verbatim).
    defs = t.get("class_definitions")
    defs_ctx = ""
    if isinstance(defs, dict) and defs:
        defs_ctx = "\n".join(f"- {k} : {v}" for k, v in defs.items()) + "\n"
        # borne d'entrée (CHANGES_REQUESTED §6) : les définitions sont du
        # contexte, pas un corpus — même famille de garde que data
        if len(defs_ctx) > MAX_DEFS_CHARS:
            return {"ok": False, "stage": "reject", "answer": "",
                    "detail": f"classify: class_definitions > {MAX_DEFS_CHARS} "
                    "caractères sérialisés", "turns": 0, "dt_s": 0.0}

    ok_engine, msg = ensure_engine()
    if not ok_engine:
        return {"ok": False, "stage": "engine-down", "answer": "", "detail": msg,
                "turns": 0, "dt_s": round(time.time() - t0, 2), "transient": True}

    pre_classe = '{"classe": "'
    p_a = (f"Texte :\n{data}\n\nClasse ce texte dans EXACTEMENT une de ces "
           f"classes : {classes}.\n{defs_ctx}")
    # defs APRÈS la taxonomie, jamais au-dessus du Texte (mesuré 20/11 : en
    # amont, l'étape B recopiait la ligne de la définition — absente de data —
    # → gate rejette → stage c ×4)
    turns, classe, ligne, out_a = 0, "", "", ""
    try:
        turns += 1
        out_a = chat(ENGINE_URL, ENGINE_MODEL, [{"role": "user", "content": p_a}],
                     max_tokens=60, prefill=pre_classe)
        objs = rb.extract_json_objs(pre_classe + out_a)
        if objs:
            classe = str(objs[0].get("classe", ""))
    except Exception as exc:
        return _engine_error("étape classe", exc, t0, turns)

    def step_b(extra=""):
        p_b = (f"Texte :\n{data}\n\nCe texte relève de la classe {classe}. "
               f"Recopie la ligne qui justifie le mieux cette classe "
               f"(au moins 8 caractères ; s'il y a le choix, la plus diagnostique "
               f"et longue), mot pour mot, sans rien changer.\n"
               f"Réponds UNIQUEMENT cette ligne.{extra}")
        # ancre BRUTE (pas de contexte JSON) : la complétion n'a aucun
        # échappement à réussir, la première ligne EST la copie — mesuré 20/11 :
        # l'ancre JSON faisait échouer l'échappement sur une part des lignes C#
        out = chat(ENGINE_URL, ENGINE_MODEL, [{"role": "user", "content": p_b}],
                   max_tokens=200, prefill="LIGNE : ")
        return out.split("\n")[0].strip()

    try:
        turns += 1
        ligne = step_b()
        if not ligne:  # A avait parfois déjà les deux champs — repli
            objs = rb.extract_json_objs(pre_classe + out_a)
            if objs:
                ligne = str(objs[0].get("ligne_cle", ""))
    except Exception as exc:
        # Une COUPURE d'engine ne se rabat pas sur « preuve vide » : elle ferait
        # brûler les tours de réparation puis payer le coordinateur hub pour une
        # indisponibilité de 2 min — on la remonte, le rejeu s'en charge.
        if _is_engine_blip(exc):
            return _engine_error("étape preuve", exc, t0, turns)
        ligne = ""

    combined = json.dumps({"classe": classe, "ligne_cle": ligne}, ensure_ascii=False)
    ok, detail = gate(combined)
    stage = "a"
    # réparation dirigée : on relance l'ÉTAPE fautive avec le delta signé
    while not ok and turns - 2 < MAX_REPAIR_ROUNDS:
        turns += 1
        try:
            if "taxonomie" in detail:
                out = chat(ENGINE_URL, ENGINE_MODEL,
                           [{"role": "user", "content": p_a + "\n" + feedback(detail)}],
                           max_tokens=60, prefill=pre_classe)
                objs = rb.extract_json_objs(pre_classe + out)
                if objs:
                    classe = str(objs[0].get("classe", ""))
            else:
                ligne = step_b("\n" + feedback(detail))
        except Exception as exc:
            if _is_engine_blip(exc):
                return _engine_error("réparation", exc, t0, turns)
        combined = json.dumps({"classe": classe, "ligne_cle": ligne},
                              ensure_ascii=False)
        ok, detail = gate(combined)

    if ok:
        return {"ok": True, "stage": "a", "answer": combined, "detail": "",
                "turns": turns, "dt_s": round(time.time() - t0, 2)}

    # --- phase B : second lecteur mini par le hub, même contrat, re-gaté. Un
    # seul prompt (le mini ne délibère pas en prose comme le 1.7B) ; les
    # définitions du consommateur restent APRÈS la taxonomie, comme en a.
    duo_trace = ""
    if duo_ready():
        stage = "b"
        turns += 1
        detail_a = detail
        p_duo = prompt
        if defs_ctx:
            p_duo = prompt.replace(f"{classes}. Renvoie", f"{classes}.\n{defs_ctx}Renvoie", 1)
        try:
            out = ask_duo(p_duo)
            ok, detail = gate(out)
        except Exception as exc:
            ok, detail = False, f"appel hub échoué: {exc!r}"
        if ok:
            return {"ok": True, "stage": stage, "answer": clean_answer(out), "detail": "",
                    "turns": turns, "dt_s": round(time.time() - t0, 2)}
        duo_trace = f"; second lecteur {DUO_MODEL} échoué: {detail}"
        detail = detail_a

    # --- phase C : coordinateur hub sur le prompt combiné original, re-gaté.
    # stage/turns ne marquent QUE si l'appel a réellement eu lieu (complément
    # relecture ai-01 : posés avant le test de clé, ils étiquetaient "c" une
    # phase qui n'a pas tourné et gonflaient la métrique appels/tâche).
    coord_note = ""
    # `stage` reste celui du dernier étage ayant TOURNÉ (b si b a échoué) : ne
    # le remettre à "a" ici étiquetait "a" un échec de b quand c ne tourne pas.
    if HUB_KEY and HUB_URL:
        stage = "c"
        turns += 1
        try:
            out = clean_answer(chat(HUB_URL, HUB_MODEL,
                                    [{"role": "user", "content": prompt + COORD_NOTE}],
                                    max_tokens=3000, timeout=300, api_key=HUB_KEY,
                                    user_agent=UA_STAGE_C))
            ok, detail = gate(out)
            return {"ok": ok, "stage": stage, "answer": clean_answer(out),
                    "detail": detail + duo_trace, "turns": turns,
                    "dt_s": round(time.time() - t0, 2)}
        except Exception as exc:
            # duo_trace est recollé par le retour commun : pas deux fois
            detail = f"worker 2-étapes échoué ({detail}); coordinateur hub échoué: {exc!r}"
    else:
        coord_note = " (coordinateur indisponible: ZAI_API_KEY ou VOLTRON_HUB_URL absent au démarrage)"
    return {"ok": False, "stage": stage, "answer": combined,
            "detail": detail + duo_trace + coord_note, "turns": turns,
            "dt_s": round(time.time() - t0, 2)}


def run_task(t):
    """Chaîne complète pour UNE tâche. Retourne le dict de réponse du service."""
    if t.get("type") == "classify":
        return run_classify(t)
    built = build_contract(t)
    if isinstance(built, tuple) and built[0] is None and len(built) == 2:
        return {"ok": False, "stage": "reject", "answer": "", "detail": built[1],
                "turns": 0, "dt_s": 0.0}
    contract, prompt, gate, feedback, max_tokens = built
    t0 = time.time()

    ok_engine, msg = ensure_engine()
    if not ok_engine:
        return {"ok": False, "stage": "engine-down", "answer": "", "detail": msg,
                "turns": 0, "dt_s": round(time.time() - t0, 2), "transient": True}

    # --- phase A : worker local + réparation dirigée (delta signé, jamais la réponse)
    # Le gate porte TOUJOURS la réponse nettoyée : on certifie ce qu'on livre
    # (mesuré 18/11 : clé citée dans le brouillon de raisonnement mais absente
    # du livrable final → svc OK / vérité FAIL).
    msgs = [{"role": "user", "content": prompt}]
    pre = PREFILLS.get(t.get("type"))
    try:
        out = clean_answer(chat(ENGINE_URL, ENGINE_MODEL, msgs,
                                max_tokens=max_tokens, prefill=pre))
    except Exception as exc:
        return _engine_error("phase A", exc, t0, 0)
    ok, detail = gate((pre or "") + out)
    turns = 1
    stage = "a"
    while not ok and turns <= MAX_REPAIR_ROUNDS:
        msgs.append({"role": "assistant", "content": (pre or "") + out})
        msgs.append({"role": "user", "content": feedback(detail)})
        try:
            out = clean_answer(chat(ENGINE_URL, ENGINE_MODEL, msgs,
                                    max_tokens=max_tokens, prefill=pre))
        except Exception as exc:
            # sans cette garde, l'exception traversait one() : « stage: error »
            # en job, connexion fermée sans réponse en appel synchrone
            return _engine_error("réparation", exc, t0, turns + 1)
        ok, detail = gate((pre or "") + out)
        turns += 1

    # --- phase B : second lecteur mini par le hub, même prompt SEC que le
    # coordinateur, réponse re-gatée comme les autres (jamais préremplie).
    duo_trace = ""
    if not ok and duo_ready():
        stage = "b"
        turns += 1
        detail_a = detail
        out_a = out          # complétion de a (sans le préremplissage)
        try:
            out = ask_duo(prompt)
            ok, detail = gate(out)
        except Exception as exc:
            ok, detail = False, f"appel hub échoué: {exc!r}"
        if not ok:
            duo_trace = f"; second lecteur {DUO_MODEL} échoué: {detail}"
            detail = detail_a
            # le brouillon livré est celui que `detail` décrit (celui de a) ;
            # l'échec de b reste lisible dans duo_trace
            out = out_a

    # --- phase C : coordinateur hub, prompt SEC (mesuré : les brouillons du 1.7B
    # polluent le 27B), réponse re-gatée comme les autres.
    coord_note = ""
    if not ok and HUB_KEY and HUB_URL:
        stage = "c"
        turns += 1
        try:
            out = clean_answer(chat(HUB_URL, HUB_MODEL,
                                    [{"role": "user", "content": prompt + COORD_NOTE}],
                                    max_tokens=3000, timeout=300, api_key=HUB_KEY,
                                    user_agent=UA_STAGE_C))
            ok, detail = gate(out)
        except Exception as exc:
            # duo_trace est recollé par le retour commun : pas deux fois
            detail = f"résiduel après worker (phase A échouée: {detail}); coordinateur hub échoué: {exc!r}"
    elif not ok:
        coord_note = " (coordinateur indisponible: ZAI_API_KEY ou VOLTRON_HUB_URL absent au démarrage du serveur)"

    ans = clean_answer(out)
    if ok and t.get("type") == "extract":
        # livrer le JSON parsé, pas la prose autour (le 1.7B l'enveloppe
        # parfois de délibération — objs[0] EST le livrable). Le préfixe de
        # préremplissage doit être recollé AVANT parse ; le repli nu couvre
        # une sortie de coordinateur (stage c, jamais préremplie).
        objs = rb.extract_json_objs((pre or "") + ans) or rb.extract_json_objs(ans)
        if objs:
            obj = objs[0]
            obj = {f: _normalize_extract_value(contract["spec"].get(f), value)
                   for f, value in obj.items()}
            ans = json.dumps(obj, ensure_ascii=False)
    return {"ok": ok, "stage": stage, "answer": ans,
            "detail": detail + duo_trace + coord_note,
            "turns": turns, "dt_s": round(time.time() - t0, 2)}


class EngineOutage(Exception):
    """Tâche non lancée : son job a épuisé son attente d'engine (voir _run_tasks)."""


def _is_transient(res):
    """Échec REJOABLE = une coupure d'engine (engine-down, ou engine-error de
    transport). Un reject du contrat, un refus HTTP du moteur, un échec du hub
    ne le sont pas : les rejouer redonne le même résultat."""
    return (res.get("stage") in ("engine-down", "engine-error")
            and bool(res.get("transient")))


def _run_task_resilient(t, wait_s, job, retries, ctx=""):
    """run_task + REJEU sur coupure transitoire d'engine (mesuré po-2028 : la
    garde anti-famine du commit hôte recycle la VM WSL 1 à 4 fois par jour, le
    moteur revient 2 à 9 min plus tard — une tâche en vol échouait pour de bon,
    ou payait le coordinateur hub pour une coupure de 2 min).

    `job` : le dict du job (un dict jetable pour un appel synchrone). Chaque
    coupure a droit à son attente ; une attente ÉPUISÉE (moteur muet pendant
    tout le délai) pose `engine_outage` sur le job et le reste du job échoue
    tout de suite (sinon N tâches restantes × wait_s) — les résultats portent
    `transient: true`, l'appelant re-POSTe les tâches en échec une fois le
    moteur revenu."""
    res = run_task(t)
    for _ in range(retries):
        if not _is_transient(res) or job.get("engine_outage"):
            break
        with _jobs_lock:
            job["waiting_engine"] = job.get("waiting_engine", 0) + 1
        print(f"[engine] coupure transitoire {ctx}{res['stage']}: "
              f"{res.get('detail', '')[:140]} — attente du moteur ≤{wait_s} s",
              flush=True)
        back = _wait_engine(wait_s)
        with _jobs_lock:
            job["waiting_engine"] -= 1
            if not back:
                job["engine_outage"] = True
                job["engine_outages"] = job.get("engine_outages", 0) + 1
        if not back:
            print(f"[engine] moteur toujours muet après {wait_s} s {ctx}— échec "
                  f"rapide des tâches restantes (transient=true, à re-POSTer)",
                  flush=True)
            break
        print(f"[engine] moteur revenu {ctx}— rejeu de la tâche", flush=True)
        res = run_task(t)
    return res


def _run_sync(t, ctx, job=None):
    """Appel synchrone (/v1/task, façade chat) : le rejeu sur coupure
    transitoire d'engine, et une exception inattendue devient un résultat
    d'erreur — même règle qu'en job (_run_tasks.one). Sans cette garde, une
    tâche malformée (extract avec `data` numérique) fermait la connexion sans
    réponse. `job` partagé : le lot /v1/tasks pose `engine_outage` une seule
    fois pour toutes ses vagues au lieu d'attendre 120 s par élément."""
    try:
        return _run_task_resilient(t, ENGINE_WAIT_SYNC_S, job if job is not None else {},
                                   ENGINE_RETRIES_SYNC, ctx=ctx)
    except Exception as exc:
        return {"ok": False, "stage": "error", "answer": "", "transient": False,
                "detail": f"exécution tâche: {exc!r}", "turns": 0, "dt_s": 0.0}


def _run_batch(t, items, ctx=""):
    """Lot synchrone (/v1/tasks) : UNE tâche gatée par élément de `items`, même
    contrat pour tous, `data` = l'élément. Les résultats sont rendus dans
    l'ordre des éléments et `len(results) == len(items)` TOUJOURS — aucun
    élément ne peut se perdre en silence (aléa mesuré 03/12 06:01Z, #624).
    Concurrence = celle des jobs (mesurée sur ce moteur)."""
    job = {}  # partagé : une coupure d'engine ne se paie qu'une fois
    t0 = time.time()

    def one(i_item):
        i, item = i_item
        res = dict(_run_sync({**t, "data": item}, f"{ctx}élément {i}: ", job))
        res["item"] = i
        return res

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(items), JOB_CONCURRENCY)) as ex:
        results = list(ex.map(one, enumerate(items)))
    failed = [r["item"] for r in results if not r.get("ok")]
    return {"ok": not failed, "stage": "batch", "n": len(items),
            "results": results, "failed": failed,
            "dt_s": round(time.time() - t0, 3)}


def _run_tasks(job_id, idx_tasks, count_usage=True,
               wait_s=ENGINE_WAIT_JOB_S, retries=ENGINE_RETRIES):
    """Exécute un SOUS-ENSEMBLE (index, tâche) d'un job — plein ou reprise.
    Concurrence : le moteur tient N=64 (3 673 t/s mesurés) alors qu'un job
    séquentiel plafonne à ~1 req — 5 586 tâches = des heures vs ~15 min (20/11).
    count_usage=False sur la REPRISE (CHANGES_REQUESTED §4) : une tâche relancée
    ne re-bump pas tasks_total — le compteur d'adoption compte des exécutions
    complétées une fois, pas des tentatives (un rejeu après coupure non plus :
    le comptage a lieu sur le résultat FINAL)."""
    job = _jobs[job_id]

    def one(i_t):
        i, t = i_t
        try:
            if not isinstance(t, dict):
                raise ValueError(
                    f"objet JSON attendu, reçu {type(t).__name__} — contrat §2")
            if job.get("engine_outage"):
                # attente d'engine ÉPUISÉE par une autre tâche du job : plus
                # rien ne tourne tant que le moteur est muet (ni run_task, ni
                # docker start, ni attente) ; moteur revenu → le job reprend
                if not engine_healthy():
                    raise EngineOutage()
                with _jobs_lock:
                    job.pop("engine_outage", None)
                print(f"[engine] moteur revenu — le job {job_id} reprend",
                      flush=True)
            res = _run_task_resilient(t, wait_s, job, retries,
                                      ctx=f"job {job_id} tâche {i}: ")
        except Exception as exc:  # une tâche ne tue JAMAIS le job — même
            # malformée : elle devient un résultat d'erreur consultable, les
            # autres avancent (mesuré 21/11 : un str dans le lot gelait le
            # pool entier via ex.map, job 'running' à vie)
            transient = isinstance(exc, EngineOutage)
            res = {"ok": False, "stage": "engine-down" if transient else "error",
                   "answer": "", "transient": transient,
                   "detail": (f"tâche {i}: attente d'engine épuisée pour ce job "
                              f"— re-POSTer quand le moteur est revenu") if transient
                   else f"exécution tâche {i}: {exc!r}",
                   "turns": 0, "dt_s": 0.0}
        res["task"] = i
        with _jobs_lock:
            job["results"].append(res)
            job["done"] += 1
        # CHANGES_REQUESTED §1 : la persistance ne doit JAMAIS casser le pool —
        # un échec d'écriture se loggue (voir _persist_safe), le résultat reste
        # en mémoire et la persistance suivante reprend l'état complet. Le
        # compteur est HORS du try de la tâche : un instrument qui ne peut pas
        # écrire ne doit pas changer une tâche réussie en « stage: error ».
        _persist_safe(job_id)
        if count_usage and isinstance(t, dict):
            _bump_usage(t.get("type", "?"), res.get("ok"), via_job=True,
                        stage=res.get("stage"), caller=job.get("caller"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=JOB_CONCURRENCY) as ex:
        list(ex.map(one, idx_tasks))
    # finalisation dans le CHEMIN PARTAGÉ : vrai pour un job complet (run_job)
    # comme pour une reprise (le sous-ensemble restant achève le job).
    with _jobs_lock:
        if job["done"] >= job["total"]:
            job["status"] = "done"
    _persist_safe(job_id)


def run_job(job_id):
    # un job de sonde (X-Voltron-Probe) ne gonfle pas le compteur d'adoption
    _run_tasks(job_id, list(enumerate(_jobs[job_id]["tasks"])),
               count_usage=not _jobs[job_id].get("probe"))


_persist_lock = threading.Lock()
_persist_seq = 0


def _persist(job_id):
    # La CHARGE est persistée aussi (depuis la reprise 21/11) : c'est elle qui
    # rend un job interrompu relançable. Écriture atomique tmp+replace — un
    # serveur tué mi-écriture ne laisse pas de JSON tronqué.
    # CHANGES_REQUESTED §1 (bloquant) : jusqu'à JOB_CONCURRENCY threads
    # persistent le MÊME job — sérialisation par verrou dédié + tmp À NOM
    # UNIQUE par écriture (un tmp partagé produisait du JSON entrelacé via
    # os.replace, ou un PermissionError Windows en remplaçant un tmp encore
    # ouvert) + snapshot des résultats sous _jobs_lock (un append concurrent
    # pendant json.dump lèverait « list changed size during iteration »).
    global _persist_seq
    os.makedirs(JOBS_DIR, exist_ok=True)
    with _persist_lock:
        # Snapshot DANS _persist_lock (re-review 22/11 : pris avant, deux
        # threads pouvaient écrire à rebours — le fichier régressait d'un
        # résultat). Ordre _persist_lock -> _jobs_lock sûr : rien ne tient
        # _jobs_lock en appelant _persist (vérifié ligne par ligne en review).
        with _jobs_lock:
            job = dict(_jobs[job_id])
            job["results"] = list(job["results"])
        _persist_seq += 1
        tmp = os.path.join(JOBS_DIR, f"{job_id}.{threading.get_ident()}-"
                                     f"{_persist_seq}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(job, f, ensure_ascii=False, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, os.path.join(JOBS_DIR, f"{job_id}.json"))
        except BaseException:
            # le tmp de CETTE écriture n'a pas été commité : un essai raté ne
            # doit pas laisser un fichier de plus à côté des jobs
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise


def _persist_safe(job_id):
    """_persist qui ne lève JAMAIS. Un refus Windows transitoire sur os.replace
    (la destination est tenue par un lecteur ou un antivirus — mesuré 24/11 :
    PermissionError WinError 5, ~1 passage sur 12) tuait le thread du job à la
    FINALISATION : le statut `done` ne touchait jamais le disque, et la reprise
    au boot relançait un job déjà fini. Au boot (_recover_orphans), la même
    exception empêchait le serveur de démarrer. Échec définitif : se loggue,
    l'état reste en mémoire et la prochaine écriture le reprend."""
    for attempt in range(6):
        try:
            _persist(job_id)
            return True
        except Exception as exc:
            err = exc
            time.sleep(0.05 * 2 ** attempt)  # 3,15 s cumulés au pire
    print(f"[persist] job {job_id}: écriture échouée ({err!r}) — "
          f"état conservé en mémoire", flush=True)
    return False


def _wait_engine(timeout_s=300):
    """Attend que l'engine réponde /health (poll 5 s). Reprise après restart
    serveur : l'engine partage souvent la fenêtre de redémarrage (reboot hôte)
    — boot mesuré 115-150 s, on attend 300 s avant de brûler les tâches. Même
    attente après une coupure transitoire, du délai passé par l'appelant.

    Tant que l'engine est muet, son conteneur est RELANCÉ toutes les 30 s
    (mesuré 24/11 : après un `docker kill`, la politique de restart n'a rien
    fait pendant 20 min ; et un `docker start` émis pendant l'agonie du
    conteneur est un no-op — un seul start avant l'attente ne suffit pas).
    `docker start` est sans effet sur un conteneur qui démarre déjà : le retour
    spontané après recyclage WSL (1 min 49 s – 2 min 06 s mesurés) est respecté."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if engine_healthy(timeout=5):
            return True
        _nudge_engine(time.monotonic())
        time.sleep(5)
    return False


_nudge_lock = threading.Lock()
_last_nudge = [None]  # temps monotone du dernier start, partagé entre threads
_last_nudge_error = [None]


def _nudge_engine(now):
    """`docker start` au plus toutes les 30 s, à partager entre tous les
    threads qui attendent (6 tâches coupées = un seul start par période).
    Retourne (tentative, message) : diagnostic sans journal répétitif."""
    with _nudge_lock:
        if _last_nudge[0] is not None and now - _last_nudge[0] < ENGINE_NUDGE_EVERY_S:
            return True, ""
        _last_nudge[0] = now
    attempted, msg = _docker_start()
    if msg:
        with _nudge_lock:
            if _last_nudge_error[0] != msg:
                _last_nudge_error[0] = msg
                # Une ligne par NOUVELLE erreur, pas un bruit permanent à 30 s.
                print(f"[engine] {msg} — attente du retour", flush=True)
    return attempted, msg


def _recover_orphans():
    """Reprise après restart serveur (mandat « tâches longues en background ») :
    un job 'running' SUR DISQUE est un job dont le thread est mort — le statut
    ment. Les résultats déjà faits sont gardés, les tâches restantes sont
    RELANCÉES. Les fichiers d'avant la reprise (sans 'tasks') deviennent
    'orphaned' : terminal honnête, le consommateur re-POST."""
    if not os.path.isdir(JOBS_DIR):
        return
    for fn in sorted(os.listdir(JOBS_DIR)):
        if not fn.endswith(".json"):
            continue
        jid = fn[:-5]
        try:
            with open(os.path.join(JOBS_DIR, fn), encoding="utf-8") as f:
                job = json.load(f)
        except Exception as exc:
            print(f"[reprise] {fn} illisible ({exc!r}) — ignoré, pas supprimé",
                  flush=True)
            continue
        if job.get("status") != "running":
            continue
        with _jobs_lock:
            _jobs[jid] = job
        if "tasks" not in job:  # pré-reprise : charge jamais persistée
            job["status"] = "orphaned"
            job["orphaned_at"] = datetime.now(timezone.utc).isoformat()
            _persist_safe(jid)
            print(f"[reprise] {jid}: sans charge -> orphaned (re-POST conseillé)",
                  flush=True)
            continue
        done_idx = {r.get("task") for r in job.get("results", [])}
        pending = [(i, t) for i, t in enumerate(job["tasks"]) if i not in done_idx]
        if not pending:  # tué entre dernière tâche et finalisation
            job["status"] = "done"
            _persist_safe(jid)
            print(f"[reprise] {jid}: déjà complet -> finalisé", flush=True)
            continue
        # un boot serveur tombe souvent dans une fenêtre de coupure : un
        # conteneur arrêté est RELANCÉ pendant l'attente (_wait_engine), et non
        # seulement attendu ; le drapeau d'avant restart est effacé juste après
        _wait_engine()
        # un boot est une NOUVELLE coupure : le drapeau d'une attente épuisée
        # avant le restart ne doit pas faire échouer le reste du job tout de
        # suite — il reçoit sa propre attente (voir _run_task_resilient)
        job.pop("engine_outage", None)
        job.pop("waiting_engine", None)
        job["recovered"] = job.get("recovered", 0) + 1
        _persist_safe(jid)
        # count_usage=False : les tâches relancées ne re-bumpent pas le
        # compteur d'adoption (CHANGES_REQUESTED §4 — la direction prudente
        # pour un instrument de mesure : sous-compter, jamais sur-compter)
        threading.Thread(target=_run_tasks, args=(jid, pending),
                         kwargs={"count_usage": False}, daemon=True).start()
        print(f"[reprise] {jid}: {len(pending)}/{job.get('total', '?')} tâches "
              f"relancées (recovery #{job['recovered']})", flush=True)


# ------------------------------------------------- compteur d'usage durable

_usage_lock = threading.Lock()


def _usage():
    """Compteurs persistés — l'instrument de mesure d'ADOPTION (usage réel,
    survit aux restarts serveur ET engine). Lecture tolérante (affichage),
    mais JAMAIS un zéro plausible sur un fichier endommagé : `readable: false`
    le dit (un lecteur de vigie qui ne l'aurait pas lu rapporterait « historique
    perdu » alors que le fichier est intact sur disque, écriture refusée)."""
    u, writable = _load_usage()
    if u is None:
        return {"tasks_total": 0, "ok": 0, "by_type": {}, "by_stage": {},
                "by_caller": {}, "jobs_total": 0,
                "job_tasks": 0, "first": datetime.now(timezone.utc).isoformat(),
                "last": None, "readable": writable}
    return dict(u, readable=True)


def _load_usage():
    """(dict|None, writable) — writable=False : fichier PRÉSENT mais illisible ;
    l'appelant doit refuser d'écrire plutôt que repartir de zéro
    (CHANGES_REQUESTED §3 : c'est l'historique d'adoption, un dict à zéro
    l'écraserait au bump suivant). None+writable = premier boot légitime."""
    try:
        with open(USAGE_PATH, encoding="utf-8") as f:
            u = json.load(f)
        if not isinstance(u, dict):
            # Valide en JSON mais inutilisable comme compteur : traiter comme
            # illisible, jamais comme un historique à zéro (#599 D1).
            raise ValueError("le compteur d'usage n'est pas un objet JSON")
        return u, True
    except FileNotFoundError:
        return None, True
    except Exception as exc:
        print(f"[usage] {USAGE_PATH} illisible ({exc!r}) — écriture REFUSÉE, "
              f"l'historique n'est pas écrasé", flush=True)
        return None, False


def _caller_key(raw):
    """Nom d'appelant → clé de compteur INJECTIVE (revue #618 : l'ancien
    `sub("")` SUPPRIMAIT les caractères interdits, et fusionnait deux appelants
    distincts — « po-2028 claudish » et « po-2028:claudish » tombaient dans la
    même clé, le compteur attribuait à l'un les tâches de l'autre).
    Tout caractère hors [A-Za-z0-9.-] devient `_xx_` (hex des octets UTF-8) et
    le `_` lui-même est échappé (`_5f_`) : un nom ne contient jamais de `_`
    littéral, la relecture est donc sans ambiguïté."""
    out = []
    for ch in raw:
        if _CALLER_KEEP.match(ch):
            out.append(ch)
        else:
            out.append("_" + ch.encode("utf-8").hex() + "_")
    return "".join(out)


def _header(headers, name):
    """Valeur d'un en-tête, insensible à la casse. Un `HTTPMessage` l'est
    nativement, un mapping de test non : les deux formes circulent."""
    if headers is None:
        return ""
    val = headers.get(name)
    if val is not None:
        return val
    low = name.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return v
    return ""


def caller_id(headers):
    """Nom déclaré par l'appelant, normalisé : minuscules, caractères sûrs
    conservés, les autres ÉCHAPPÉS (jamais supprimés), clé de ≤ 40 caractères
    (+ un condensat si le nom dépasse). Absent ou sans aucun caractère lisible
    → None (compté comme « anonymous »).

    Deux sources, dans cet ordre : `X-Voltron-Caller` (la déclaration propre du
    client, la plus spécifique) puis `x-claudish-client` (l'en-tête composé par
    le hub quand l'endpoint est opté en attribution client, #686). Le repli
    n'existe que pour qu'un appel hub soit ATTRIBUABLE au lieu de tomber en
    « anonymous » — le critère de sortie de #626 est « attribués par
    appelant ». Un en-tête est une déclaration, pas une authentification : il
    sert à distinguer, jamais à autoriser."""
    raw = ""
    for name in (CALLER_HEADER, HUB_CALLER_HEADER):
        raw = (_header(headers, name) or "").strip()
        if raw and any(_CALLER_KEEP.match(ch) for ch in raw):
            break
        raw = ""
    if not raw:
        return None
    key = _caller_key(raw).lower()
    if len(key) > CALLER_MAX_LEN:
        # troncature : deux noms longs qui partagent leur début ne doivent pas
        # fusionner — le condensat porte sur le nom ENTIER
        key = key[:CALLER_MAX_LEN] + "_" + hashlib.sha256(
            raw.encode("utf-8")).hexdigest()[:8]
    return key or None


def _bump_usage(ttype, ok, job=False, via_job=False, stage=None, caller=None):
    """+1 tâche (ou +1 job si job=True) → écriture atomique tmp+fsync+replace.
    `stage` (voir run_task) tient `by_stage` : {a|b|c: {n, ok}} — l'effet
    mesurable du duo (28/11). `caller` (voir caller_id) tient `by_caller` :
    {nom: {n, ok, jobs}} — la répartition de l'adoption par appelant, née le
    26/11 (les tâches d'avant n'y sont pas : la somme de by_caller peut être
    < tasks_total)."""
    with _usage_lock:
        u, writable = _load_usage()
        if not writable:
            return None
        if u is None:
            u = {"tasks_total": 0, "ok": 0, "by_type": {}, "by_stage": {},
                 "by_caller": {}, "jobs_total": 0,
                 "job_tasks": 0, "first": datetime.now(timezone.utc).isoformat(),
                 "last": None}
        if job:
            u["jobs_total"] = u.get("jobs_total", 0) + 1
        else:
            u["tasks_total"] = u.get("tasks_total", 0) + 1
            if via_job:
                u["job_tasks"] = u.get("job_tasks", 0) + 1
            bt = u["by_type"].setdefault(str(ttype), {"n": 0, "ok": 0})
            bt["n"] += 1
            bt["ok"] += int(bool(ok))
            if stage:  # distribution par étage : l'effet mesurable du duo
                bs = u.setdefault("by_stage", {}).setdefault(str(stage), {"n": 0, "ok": 0})
                bs["n"] += 1
                bs["ok"] += int(bool(ok))
            u["ok"] = u.get("ok", 0) + int(bool(ok))
        bc = u.setdefault("by_caller", {})
        if not isinstance(bc, dict):
            bc = u["by_caller"] = {}
        name = caller or "anonymous"
        if name not in bc and len(bc) >= CALLER_MAX:
            name = "_others"  # un nom forgé à chaque appel ne peut pas gonfler le fichier
        entry = bc.setdefault(name, {"n": 0, "ok": 0, "jobs": 0})
        if job:
            entry["jobs"] += 1
        else:
            entry["n"] += 1
            entry["ok"] += int(bool(ok))
        u["last"] = datetime.now(timezone.utc).isoformat()
        # Même refus transitoire que sur les jobs (voir _persist_safe) : un
        # lecteur tient le fichier au moment du remplacement — mesuré 24/11,
        # 0,2 à 10 % des remplacements sous un lecteur qui sonde. On réessaie ;
        # un instrument qui ne peut pas écrire ne doit JAMAIS altérer le
        # résultat d'une tâche (il était appelé dans le try de la tâche : un
        # refus changeait une tâche réussie en « error »).
        tmp = f"{USAGE_PATH}.{threading.get_ident()}.tmp"
        for attempt in range(6):
            try:
                os.makedirs(os.path.dirname(USAGE_PATH), exist_ok=True)
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(u, f, ensure_ascii=False, indent=1)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, USAGE_PATH)
                return u
            except Exception as exc:
                err = exc
                try:
                    os.remove(tmp)  # un essai raté ne laisse rien à côté du compteur
                except OSError:
                    pass
                time.sleep(0.05 * 2 ** attempt)  # 3,15 s cumulés au pire
        print(f"[usage] écriture échouée ({err!r}) — compteur non incrémenté",
              flush=True)
        return None


# ---------------------------------------------------------------- HTTP

CAPABILITIES = {
    "service": "harnais voltron — une requête, une réponse déjà gatée",
    "chain": "A worker voltron-1.7B (réparation ≤2 tours, delta signé) → B second lecteur "
             "mini (hub, si VOLTRON_DUO_MODEL) → C coordinateur swift-1.5-27b (hub) ; "
             "chaque sortie re-gatée par le contrat de l'appelant",
    "endpoints": {
        "POST /v1/task": {"type": "extract|classify|numbers|diff", "...": "voir types",
                          "_": "UN texte → UN objet (un data multi-éléments rend un seul "
                               "objet) — pour N textes : /v1/tasks ou /v1/jobs"},
        "POST /v1/tasks": {"type": "<contrat partagé, sans data>", "items": ["<texte 1>", "..."],
                           "_": "lot SYNCHRONE ≤32 éléments : une tâche gatée PAR élément, "
                                "résultats dans l'ordre, `failed` = indices en échec ; "
                                "400 avant toute exécution si le lot est invalide"},
        "POST /v1/jobs": {"tasks": ["<task>..."], "name": "optionnel"},
        "GET /v1/jobs/<id>": "statut + résultats (persistés, REPRIS au restart serveur — "
                             "les tâches restantes d'un job interrompu sont relancées au boot)",
        "GET /v1/usage": "compteurs d'usage DURABLES (survivent aux restarts) — l'instrument "
                         "d'adoption ; by_type par tâche, by_caller par appelant déclaré",
        "GET /health": "engine + hub + serveur",
        "POST /v1/chat/completions": "façade OpenAI — UNE tâche par appel : l'objet JSON de /v1/task dans "
                                     "le dernier message user ; content = JSON du résultat (ou carte "
                                     "d'emploi) ; stream: SSE",
        "GET /v1/models": "façade OpenAI — un seul modèle: voltron-harness",
        "GET /openapi.json": "contrat OpenAPI 3.1 du service (montage en tools)",
        "GET /v1/capabilities": "ce document"},
    "attribution": "en-tête X-Voltron-Caller: <nom> (optionnel, déclaratif) range vos appels sous "
                   "votre nom dans by_caller (GET /v1/usage) et dans le journal d'accès ; "
                   "X-Voltron-Probe: 1 exécute la tâche HORS compteur d'adoption — toute sonde, "
                   "toute vigie doit le poser (un appel sans en-tête est compté comme adoption)",
    "coupure_engine": "une tâche coupée par une indisponibilité transitoire du moteur est "
                       "attendue puis rejouée (1 h max par tâche en job, 2 min en appel "
                       "direct) ; un conteneur du moteur arrêté est relancé par le service ; "
                       "si le moteur ne revient pas, les résultats portent transient=true — "
                       "re-POSTer ces tâches",
    "types": {
        "extract": {"champs": "data (≤20000 chars), fields [str], verbatim (défaut true), "
                              "instruction (la sémantique de l'extraction, ex. « la catégorie "
                              "à la PLUS BASSE accuracy » — mesuré : sans elle, valeurs "
                              "verbatim mais hors-sujet)",
                    "gate": "JSON exact à ces clés ; verbatim=true exige en plus des "
                            "valeurs chaînes recopiées de la source ET des nombres présents "
                            "dans la source (aucun nombre inventé, même permis par un enum)"},
        "classify": {"champs": "data, classes [str] ; class_definitions {classe: definition} "
                               "OPTIONNEL (désambiguïsation fine — axe consommateur 20/11)",
                     "gate": "classe dans la taxonomie ; ligne_cle verbatim ≥8 chars"},
        "numbers": {"champs": "data, report_prompt, numbers [str|int]",
                    "gate": "chaque nombre cité (bornes digits) ; aucun nombre inventé"},
        "diff": {"champs": "a, b (JSON tous deux)",
                 "gate": "l'OUTIL calcule le diff de PREMIER niveau (top_diff) ; le modèle "
                         "rédige le rapport (chaque clé divergente + deux valeurs ; valeurs "
                         ">60 chars exemptées de citation verbatim)"}},
    "refuse": "verdicts/jugements, sorties non gatées, data >20000 chars — cf. docs/voltron-harness-adoption.md",
    "mesures": "banc real_task_bench : chaîne complète 40/40 ; service a→b→c mesuré "
               "le 28/11 sur 40 tâches réelles : service 40/40, vérité 32/40, 3 appels "
               "27B évités sur 4, aucune perte (docs/voltron-harness-adoption.md §4bis)",
}

# Contrat OpenAPI 3.1 du service — le contrat doit être découvrable par un
# chargeur de tools. Signal mesuré 23/11 08:44Z : un appelant du siège a sondé
# /openapi.json puis /docs (404 tous deux) et OPTIONS /v1/task a rendu 501 —
# faute de contrat, il n'a pas osé POSTer (pas un consommateur externe : la
# seconde vigie de la lane). Pas de `servers` : le service bind la boucle
# locale et aucune adresse ne vit dans le code — le chargeur monte l'URL
# qu'il a appelée.
_TASK_SCHEMA = {
    "type": "object",
    "required": ["type"],
    "properties": {
        "type": {"type": "string", "enum": ["extract", "classify", "numbers", "diff"]},
        "data": {"type": "string", "maxLength": MAX_DATA_CHARS,
                 "description": "Texte source (extract, classify, numbers)."},
        "fields": {"type": "array", "items": {"type": "string"},
                   "description": "extract : clés EXACTES du JSON attendu."},
        "verbatim": {"type": "boolean", "default": True,
                     "description": "extract : chaque valeur chaîne doit être une "
                                    "sous-chaîne de data, et chaque nombre doit figurer dans "
                                    "data (bornes digits ; « . » et « , » décimaux). false "
                                    "dispense (valeurs reconstruites) ; les booléens sont "
                                    "hors de ce contrôle."},
        "instruction": {"type": "string",
                        "description": "extract : ce qu'il faut extraire (la sémantique)."},
        "spec": {"type": "object", "additionalProperties": {"type": "object"},
                 "description": "extract, optionnel : {champ: {type|enum|pattern}} — vérification "
                                "DÉTERMINISTE de la valeur (type exact string|number|integer|"
                                "boolean, enum = valeurs permises, pattern = regex en "
                                "correspondance totale). Sans spec ni verbatim, seules les clés "
                                "sont vérifiées. Un enum DOIT contenir la valeur de la source : "
                                "sous verbatim, une valeur numérique hors source est refusée "
                                "même si l'enum l'autorise (la tâche rend ok:false, jamais une "
                                "valeur fabriquée)."},
        "classes": {"type": "array", "items": {"type": "string"},
                    "description": "classify : taxonomie fermée."},
        "class_definitions": {"type": "object", "additionalProperties": {"type": "string"},
                              "description": "classify, optionnel : {classe: définition}."},
        "report_prompt": {"type": "string", "description": "numbers : la consigne de rédaction."},
        "numbers": {"type": "array", "items": {"type": ["string", "integer"]},
                    "description": "numbers : les nombres à réciter."},
        "a": {"type": "string", "description": "diff : config A (JSON sérialisé)."},
        "b": {"type": "string", "description": "diff : config B (JSON sérialisé)."},
    },
}
_RESULT_SCHEMA = {
    "type": "object",
    "required": ["ok", "stage", "answer", "detail", "turns", "dt_s"],
    "properties": {
        "ok": {"type": "boolean", "description": "Le contrat de l'appelant est tenu."},
        "stage": {"type": "string",
                  "enum": ["a", "b", "c", "reject", "error", "engine-down", "engine-error"],
                  "description": "a = worker local seul ; b = second lecteur mini (hub) ; "
                                 "c = coordinateur 27B ; reject = contrat d'entrée invalide ; "
                                 "error = tâche non exécutable (job) ; engine-* = moteur "
                                 "indisponible."},
        "answer": {"type": "string", "description": "Le livrable, déjà gaté (vide si ok=false)."},
        "detail": {"type": "string", "description": "Pourquoi ok=false — actionnable."},
        "turns": {"type": "integer", "description": "Appels modèle effectués."},
        "dt_s": {"type": "number"},
        "transient": {"type": "boolean",
                      "description": "Échec par coupure d'engine, déjà rejoué : "
                                     "re-POSTer la tâche plus tard."},
    },
}
# Lot SYNCHRONE (/v1/tasks, 03/12) : le contrat partagé une fois, un texte par
# élément. `data` n'y figure pas — il EST l'élément.
_TASKS_SCHEMA = {
    "type": "object",
    "required": ["type", "items"],
    "properties": {
        **{k: v for k, v in _TASK_SCHEMA["properties"].items() if k != "data"},
        "items": {"type": "array", "minItems": 1, "maxItems": MAX_BATCH_ITEMS,
                  "items": {"type": "string", "minLength": 1,
                            "maxLength": MAX_DATA_CHARS},
                  "description": "Un texte source PAR élément : une tâche gatée "
                                 "par élément, dans l'ordre. `data` de /v1/task "
                                 "devient cet élément."},
    },
}
_BATCH_SCHEMA = {
    "type": "object",
    "required": ["ok", "stage", "n", "results", "failed", "dt_s"],
    "properties": {
        "ok": {"type": "boolean", "description": "Aucun élément en échec."},
        "stage": {"const": "batch"},
        "n": {"type": "integer", "description": "Nombre d'éléments reçus."},
        "results": {"type": "array", "description": "Un résultat PAR élément, "
                                                    "dans l'ordre ; `item` = son indice.",
                    "items": {"allOf": [_RESULT_SCHEMA, {
                        "type": "object", "required": ["item"],
                        "properties": {"item": {"type": "integer"}}}]}},
        "failed": {"type": "array", "items": {"type": "integer"},
                   "description": "Indices en échec — vide si ok=true."},
        "dt_s": {"type": "number"},
    },
}

# Façade OpenAI : la réponse chat est de forme OpenAI, son `content` reste le
# JSON du résultat du service (ou la carte d'emploi).
_CHAT_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["id", "object", "created", "model", "choices", "usage"],
    "properties": {
        "object": {"const": "chat.completion"},
        "model": {"type": "string"},
        "choices": {"type": "array", "minItems": 1, "maxItems": 1, "items": {
            "type": "object",
            "required": ["index", "message", "finish_reason"],
            "properties": {
                "index": {"const": 0},
                "message": {"type": "object", "required": ["role", "content"],
                            "properties": {"role": {"const": "assistant"},
                                           "content": {"type": "string"}}},
                "finish_reason": {"const": "stop"},
            }}},
        "usage": {"type": "object", "description": "Des zéros : le service ne compte pas en tokens."},
        "x_voltron": {"type": "object", "required": ["kind"],
                      "properties": {
                          "kind": {"type": "string",
                                   "enum": ["task", "batch", "invalid", "help"],
                                   "description": "task = un résultat ; help = carte d'emploi "
                                                  "(message sans tâche) ; batch = un tableau "
                                                  "reçu (→ /v1/jobs) ; invalid = JSON cassé."},
                          "ignored_params": {"type": "array", "items": {"type": "string"}},
                      }},
    },
}
_ERROR_SCHEMA = {
    "type": "object", "required": ["error"],
    "properties": {"error": {"type": "object", "required": ["message", "type"],
                             "properties": {"message": {"type": "string"},
                                            "type": {"type": "string"}}}},
}
# En-têtes d'attribution, communs aux trois routes d'exécution.
_ATTR_HEADERS = [
    {"name": "X-Voltron-Caller", "in": "header", "required": False,
     "schema": {"type": "string", "maxLength": 40, "pattern": "^[A-Za-z0-9._-]+$"},
     "description": "Nom de l'appelant (lane, agent, lot) — rangé dans `by_caller` de "
                    "/v1/usage et dans le journal d'accès. Déclaratif : il distingue, "
                    "il n'autorise rien."},
    {"name": "X-Voltron-Probe", "in": "header", "required": False,
     "schema": {"type": "string", "enum": ["1"]},
     "description": "`1` = sonde de vigie : la tâche s'exécute mais n'entre pas dans le "
                    "compteur d'adoption. Toute sonde doit le poser."},
]

OPENAPI = {
    "openapi": "3.1.0",
    "info": {
        "title": "harnais voltron",
        "version": "2026-11-26",
        "description": "Une requête HTTP → une réponse déjà fiabilisée. Un petit modèle "
                       "local exécute la tâche, la répare (≤2 tours) et, si le vérificateur "
                       "mécanique refuse encore, un coordinateur 27B la reprend. La réponse "
                       "est TOUJOURS 200 : lire `ok` ; `ok=false` vient avec `detail` "
                       "(actionnable). Consommer `answer` — le coût de vérification est déjà "
                       "payé. Ne pas déléguer : verdict, jugement, comptage.",
    },
    "paths": {
        "/v1/task": {"post": {
            "parameters": _ATTR_HEADERS,
            "summary": "Tâche gatée en un appel : extraire des champs, classer un texte "
                       "avec preuve citée, rédiger un rapport de nombres fidèle, ou comparer "
                       "deux configs JSON",
            "description": "0,3 à 30 s. `stage` dit qui a fini la tâche (a : modèle local ; "
                           "b : second lecteur mini ; c : coordinateur 27B). UN texte source "
                           "→ UN objet : un `data` qui contient plusieurs éléments rend un "
                           "seul objet. Pour N textes : `/v1/tasks` (synchrone) ou `/v1/jobs`.",
            "requestBody": {"required": True,
                            "content": {"application/json": {"schema": _TASK_SCHEMA}}},
            "responses": {"200": {"description": "Toujours 200 — lire `ok`.",
                                  "content": {"application/json": {
                                      "schema": _RESULT_SCHEMA}}}},
        }},
        "/v1/tasks": {"post": {
            "parameters": _ATTR_HEADERS,
            "summary": "Lot synchrone : une tâche gatée PAR élément de `items`, dans l'ordre",
            "description": "Même contrat pour tous les éléments, `data` = l'élément. "
                           "Réponse 200 avec un résultat par élément et `failed` explicite ; "
                           "`len(results) == n` toujours. 400 avant toute exécution si le lot "
                           "ou le contrat partagé est invalide. Au-delà de 32 éléments : "
                           "`/v1/jobs`.",
            "requestBody": {"required": True,
                            "content": {"application/json": {"schema": _TASKS_SCHEMA}}},
            "responses": {"200": {"description": "Un résultat par élément.",
                                  "content": {"application/json": {
                                      "schema": _BATCH_SCHEMA}}}},
        }},
        "/v1/jobs": {"post": {
            "parameters": _ATTR_HEADERS,
            "summary": "Lancer une liste de tâches en background et relire le résultat plus tard",
            "description": "Exécution en fond (concurrence 6), chaque résultat persisté au "
                           "fil de l'eau — survive au redémarrage du service et aux coupures "
                           "du moteur local.",
            "requestBody": {"required": True,
                            "content": {"application/json": {"schema": {
                                "type": "object",
                                "required": ["tasks"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "tasks": {"type": "array", "items": _TASK_SCHEMA},
                                }}}}},
            "responses": {"200": {"description": "Job créé.",
                                  "content": {"application/json": {"schema": {
                                      "type": "object",
                                      "required": ["job_id", "total"],
                                      "properties": {"job_id": {"type": "string"},
                                                     "total": {"type": "integer"}}}}}}},
        }},
        "/v1/jobs/{id}": {"get": {
            "summary": "Relire un job : statut, avancement, résultats",
            "description": "`status` : running | done | orphaned. Chaque élément de "
                           "`results` porte son index `task` et le schéma d'un résultat. "
                           "`engine_outage: true` : le moteur local est resté muet, les "
                           "résultats en `transient: true` sont à re-POSTer.",
            "responses": {"200": {"description": "L'état du job."}},
        }},
        "/v1/usage": {"get": {
            "summary": "Compteurs d'usage durables du service",
            "responses": {"200": {"description": "Totaux par type de tâche (`by_type`) et par "
                                             "appelant déclaré (`by_caller` : {nom: {n, ok, jobs}}, "
                                             "noms absents avant le 26/11 — sa somme peut être "
                                             "inférieure à tasks_total)."}},
        }},
        "/health": {"get": {
            "summary": "Santé du serveur et de son moteur local",
            "responses": {"200": {"description": "Toujours 200 — lire `engine`."}},
        }},
        "/v1/capabilities": {"get": {
            "summary": "Le contrat du service en prose : types de tâches, gates, refus",
            "responses": {"200": {"description": "Le document de capacités."}},
        }},
        "/v1/chat/completions": {"post": {
            "parameters": _ATTR_HEADERS,
            "summary": "Façade OpenAI : UNE tâche par appel chat-completions (SDK, proxy, préset)",
            "description": "Le contenu du dernier message `user` porte l'objet JSON de `/v1/task` "
                           "(seul, en bloc ```json, ou imbriqué dans du texte). "
                           "`choices[0].message.content` est le JSON du résultat — ou la carte "
                           "d'emploi si rien n'est reconnaissable (`x_voltron.kind`). Messages "
                           "system, historique et paramètres d'échantillonnage sont ignorés "
                           "(listés dans `x_voltron.ignored_params`) : le contrat de l'appelant "
                           "décide, pas le tirage. Pas de chat libre, pas d'outils, pas d'image. "
                           "`stream: true` : SSE (rôle, contenu, fin, `[DONE]`).",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {
                "type": "object",
                "required": ["messages"],
                "properties": {
                    "model": {"type": "string", "description": "Ignoré — un seul modèle existe."},
                    "messages": {"type": "array", "minItems": 1, "items": {"type": "object"}},
                    "stream": {"type": "boolean", "default": False},
                }}}}},
            "responses": {
                "200": {"description": "Toujours 200 — lire `ok` dans le contenu.",
                        "content": {"application/json": {"schema": _CHAT_RESPONSE_SCHEMA},
                                    "text/event-stream": {"schema": {"type": "string"}}}},
                "400": {"description": "`messages` absent ou sans message `user`.",
                        "content": {"application/json": {"schema": _ERROR_SCHEMA}}},
            },
        }},
        "/v1/models": {"get": {
            "summary": "Façade OpenAI : le modèle servi — `voltron-harness` (le harnais, pas le 1.7B nu)",
            "responses": {"200": {"description": "Un seul modèle : voltron-harness."}},
        }},
    },
}


# ------------------------------------------------------- façade OpenAI chat
# Un harnais de tâches n'est pas un modèle de chat — mais tous les clients
# savent déjà appeler /v1/chat/completions (SDK OpenAI, proxys, présets
# sk-agent). La façade fait tenir UNE tâche dans un appel chat : l'objet JSON
# de POST /v1/task se lit dans le contenu du dernier message user ;
# `choices[0].message.content` est le JSON du résultat. Pas de chat libre pour
# autant — le service n'a jamais livré de texte non gaté : un message sans
# tâche reconnaissable reçoit la carte d'emploi.
FACADE_MODEL = "voltron-harness"
FACADE_STARTED = int(time.time())
# Clés de la requête chat que la façade lit ; toute autre est IGNORÉE et
# signalée dans x_voltron.ignored_params (tools, temperature… : le contrat de
# l'appelant décide, pas le tirage).
_CHAT_KEYS_READ = {"model", "messages", "stream"}
_FENCE_RE = re.compile(r"```[a-zA-Z]*[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.S)
FACADE_HELP = {
    "service": "harnais voltron — ce service exécute des tâches déjà vérifiées, "
               "il ne fait pas de conversation",
    "howto": "envoyer UNE tâche par appel : l'objet JSON ci-dessous (ou son bloc "
             "```json) comme contenu du dernier message user",
    "example": {"type": "extract", "data": "Rapport : temp 42, score 97",
                "fields": ["temp", "score"], "verbatim": False},
    "types": {"extract": "data + fields → JSON exact, valeurs recopiées",
              "classify": "data + classes → classe + ligne prouvée (recopiée)",
              "numbers": "data + report_prompt + numbers → rapport sans nombre inventé",
              "diff": "a + b (JSON) → rapport des écarts"},
    "result": "choices[0].message.content = JSON {ok, stage, answer, detail, turns, dt_s} ; "
              "consommer answer quand ok=true, lire detail sinon",
    "more": "GET /v1/capabilities (contrats, gates, refus) · plusieurs tâches ou tâche "
            "longue : POST /v1/jobs",
}


def _first_json_value(text, opener):
    """Premier objet (`{`) ou tableau (`[`) JSON complet balayé dans du texte.
    La fin de la valeur vient du parseur (raw_decode), jamais de la dernière
    accolade : une phrase qui SUIT l'objet et contient une `}` — ou un second
    objet — ne casse plus la lecture (revue #617). None si rien ne se parse."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != opener:
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except ValueError:
            continue
        return obj
    return None


def task_from_text(text):
    """Contenu du dernier message user → (nature, tâche). 'task' : l'objet JSON
    de POST /v1/task, seul, en bloc ```json, ou imbriqué dans du texte (premier
    objet que le parseur referme) ; 'batch' : un tableau JSON — plusieurs tâches,
    un job ; 'invalid' : tâche annoncée mais JSON cassé, `tâche` porte l'erreur ;
    'help' : rien de reconnaissable."""
    text = (text or "").strip()
    if text.startswith(("{", "[")):
        try:
            obj = json.loads(text)
        except Exception as exc:
            return ("invalid", f"JSON invalide ({exc})") if text.startswith("{") \
                else ("help", None)
        if isinstance(obj, dict):
            return "task", obj
        return ("batch", None) if isinstance(obj, list) else ("help", None)
    fenced = [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    for cand in fenced:
        try:
            obj = json.loads(cand)
        except Exception as exc:
            if cand.startswith("{"):
                return "invalid", f"JSON invalide ({exc})"
            continue
        if isinstance(obj, dict):
            return "task", obj
        if isinstance(obj, list):
            return "batch", None
    obj = _first_json_value(text, "{")
    if isinstance(obj, dict):
        return "task", obj
    if "{" in text and "}" in text:
        # rien ne se referme : rendre l'erreur du premier objet, pas le silence
        try:
            json.loads(text[text.index("{"):text.rindex("}") + 1])
        except Exception as exc:
            return "invalid", f"JSON invalide ({exc})"
    return "help", None


def last_user_text(messages):
    """Texte du dernier message user — une chaîne, ou la jointure des parties
    `{type: text}` (une image n'est pas une entrée du harnais). None sans
    message user."""
    for m in reversed(messages):
        if not (isinstance(m, dict) and m.get("role") == "user"):
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return "\n".join(str(p.get("text") or "") for p in c
                             if isinstance(p, dict) and p.get("type") == "text")
        return ""
    return None


def facade_model():
    return {"id": FACADE_MODEL, "object": "model", "created": FACADE_STARTED,
            "owned_by": "voltron-harness"}


def _reject(detail):
    return {"ok": False, "stage": "reject", "answer": "", "detail": detail,
            "turns": 0, "dt_s": 0.0}


class Handler(BaseHTTPRequestHandler):
    # HTTP/1.1 sur la ligne de statut (revue #617 : la façade répondait
    # « HTTP/1.0 ») — et la connexion est FERMÉE après chaque réponse : le flux
    # SSE n'a pas de Content-Length (il est délimité par la fermeture) et aucune
    # connexion ne reste ouverte côté serveur.
    protocol_version = "HTTP/1.1"

    def _close_after(self):
        self.send_header("Connection", "close")
        self.close_connection = True

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._close_after()
        self.end_headers()
        self.wfile.write(body)

    def _denied(self):
        """401 si la cle entrante manque ou differe (corps non lu, ferme)."""
        if inbound_authorized(self.client_address[0], self.headers):
            return False
        self.close_connection = True
        self._send(401, {"error": {
            "message": "cle entrante requise : Authorization: Bearer <cle> ou "
                       "en-tete X-Voltron-Key (empreinte a demander au siege)",
            "type": "invalid_request_error", "param": None, "code": "unauthorized"}})
        return True

    def _send_openai_error(self, status, message, param=None, err_code=None):
        """Erreur au format OpenAI : un SDK affiche error.message."""
        self._send(status, {"error": {"message": message, "type": "invalid_request_error",
                                      "param": param, "code": err_code}})

    def _sse(self, event):
        self.wfile.write(("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode())

    def _chat_completions(self, body):
        """Façade OpenAI : UNE tâche par appel chat (voir FACADE_HELP)."""
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_openai_error(400, "'messages' = liste non vide de messages requise",
                                    "messages")
            return
        text = last_user_text(messages)
        if text is None:
            self._send_openai_error(
                400, "aucun message role=user : la tâche se lit dans le dernier message user",
                "messages")
            return
        model = body["model"] if isinstance(body.get("model"), str) and body["model"] \
            else FACADE_MODEL
        if model != FACADE_MODEL:
            # même refus que GET /v1/models/<id> : un id inconnu n'est jamais
            # servi en silence (la réponse l'aurait renvoyé comme servi)
            self._send_openai_error(404, f"le service ne sert qu'un modèle: {FACADE_MODEL}",
                                    "model", err_code="model_not_found")
            return
        cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        stream = bool(body.get("stream"))
        head = {"id": cid, "created": created, "model": model}
        if stream:
            # en-têtes + premier morceau AVANT la tâche : un flux ouvert n'a pas
            # l'air d'un appel mort pendant un long préfill
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self._close_after()
            self.end_headers()  # pas de Content-Length : corps délimité par la fermeture
            self._sse({**head, "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "logprobs": None, "finish_reason": None,
                                    "delta": {"role": "assistant", "content": ""}}]})

        kind, task = task_from_text(text)
        if kind == "task":
            probe = self.headers.get("X-Voltron-Probe") == "1"
            res = _run_sync(task, "appel /v1/chat/completions: ")
            if not probe:  # trafic de test du siège : hors compteur d'adoption
                _bump_usage(task.get("type", "?"), res.get("ok"), stage=res.get("stage"),
                            caller=caller_id(self.headers))
            content = res
        elif kind == "batch":
            content = _reject("la façade exécute UNE tâche par appel ; un lot se confie à "
                              "POST /v1/jobs {\"tasks\": [...]} (exécution en fond)")
        elif kind == "invalid":
            content = _reject(f"tâche illisible: {task}")
        else:
            content = FACADE_HELP
        out = json.dumps(content, ensure_ascii=False)
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        extra = {"kind": kind,
                 "ignored_params": sorted(k for k in body if k not in _CHAT_KEYS_READ)}
        if not stream:
            self._send(200, {**head, "object": "chat.completion", "usage": usage,
                             "x_voltron": extra,
                             "choices": [{"index": 0, "logprobs": None, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": out}}]})
            return
        self._sse({**head, "object": "chat.completion.chunk",
                   "choices": [{"index": 0, "logprobs": None, "finish_reason": None,
                                "delta": {"content": out}}]})
        self._sse({**head, "object": "chat.completion.chunk", "usage": usage,
                   "x_voltron": extra,
                   "choices": [{"index": 0, "logprobs": None, "finish_reason": "stop",
                                "delta": {}}]})
        self.wfile.write(b"data: [DONE]\n\n")

    def log_request(self, code="-", size="-"):
        # Journal d'accès ATTRIBUÉ sur les routes d'exécution : appelant déclaré,
        # sonde ou adoption, User-Agent. Un appel sans X-Voltron-Probe est compté
        # comme adoption — cette ligne est la seule trace qui dise QUI a appelé
        # (26/11 00:04Z : deux appels comptés, attribués à la sonde d'une session
        # sœur par recoupement de dashboards, faute de mieux).
        line = f'"{self.command} {self.path} {self.request_version}" {code} {size}'
        if self.path.split("?", 1)[0] in _EXEC_ROUTES:
            ua = _UA_RE.sub(" ", self.headers.get("User-Agent") or "-").strip()
            probe = self.headers.get("X-Voltron-Probe") == "1"
            line += (f" caller={caller_id(self.headers) or '-'}"
                     f" kind={'probe' if probe else 'adoption'} ua={ua[:60]!r}")
        self.log_message("%s", line)

    def log_message(self, fmt, *args):
        print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] {fmt % args}", flush=True)

    def do_GET(self):
        # /health reste ouvert : c'est la sonde de vivacite (hub,
        # surveillance). Toute autre route exige la cle entrante
        # quand le service ecoute hors loopback.
        if self.path != "/health" and self._denied():
            return
        if self.path == "/health":
            alive = engine_healthy()
            with _alive_lock:
                engine_detail = _engine_state["detail"]
            self._send(200, {"server": "up", "engine": alive,
                             "engine_detail": engine_detail,
                             "hub_key": bool(HUB_KEY), "jobs": len(_jobs),
                             "engine_url": ENGINE_URL})
        elif self.path in ("/", "/v1/capabilities"):
            # "/" sert les capacités : premier réflexe d'un consommateur (mesuré,
            # claudish-cd 20/11 — un 404 "route inconnue" à la racine est une friction)
            self._send(200, CAPABILITIES)
        elif self.path == "/openapi.json":
            self._send(200, OPENAPI)
        elif self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [facade_model()]})
        elif self.path == f"/v1/models/{FACADE_MODEL}":
            self._send(200, facade_model())
        elif self.path.startswith("/v1/models/"):
            self._send_openai_error(404, f"le service ne sert qu'un modèle: {FACADE_MODEL}",
                                    "model", err_code="model_not_found")
        elif self.path == "/v1/usage":
            with _usage_lock:
                self._send(200, _usage())
        elif self.path.startswith("/v1/jobs/"):
            jid = self.path.split("/", 3)[3]
            # CHANGES_REQUESTED §5 : valider le format AVANT tout os.path.join
            # (un jid forgé ne traverse pas vers le disque)
            if not re.fullmatch(r"job-\d{8}T\d{6}Z-[0-9a-f]{6}", jid):
                self._send(400, {"error": "identifiant de job malformé"})
                return
            with _jobs_lock:
                job = _jobs.get(jid)
                # Instantané SOUS le verrou : le job gagne des clés en cours de
                # route (waiting_engine, engine_outage, engine_outages) — itérer
                # le dict live lèverait « dictionary changed size during
                # iteration » : la connexion du consommateur se fermerait.
                view = (None if job is None else
                        {k: v for k, v in job.items() if k != "tasks"})
            if view is None:
                # relire depuis le disque (serveur redémarré)
                p = os.path.join(JOBS_DIR, f"{jid}.json")
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as f:
                        disk = json.load(f)
                    view = {k: v for k, v in disk.items() if k != "tasks"}
            if view is None:
                self._send(404, {"error": f"job inconnu: {jid}"})
            else:
                self._send(200, view)
        else:
            self._send(404, {"error": "route inconnue"})

    def do_POST(self):
        if self._denied():  # avant le corps : rien n'est lu, la
            return           # connexion se ferme sur le 401
        length = int(self.headers.get("Content-Length", 0))
        if length < 0:  # re-review 22/11 : read(-1) lit jusqu'à l'EOF
            self._send(400, {"error": "Content-Length négatif"})
            return
        if length > MAX_BODY_BYTES:  # CHANGES_REQUESTED §6 : corps borné
            self._send(413, {"error": f"corps > {MAX_BODY_BYTES} octets"})
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception as exc:
            self._send(400, {"error": f"JSON invalide: {exc}"})
            return
        if not isinstance(body, dict):
            # même réponse qu'une charge de job malformée — avant, un corps non
            # objet fermait la connexion sans réponse
            self._send(400, {"error": "objet JSON attendu (la tâche)"})
        elif self.path == "/v1/task":
            if "items" in body:
                # un lot posté sur la route unitaire serait lu comme UNE tâche
                # sans `data` : refus explicite plutôt qu'un objet vide
                self._send(400, {"error": "'items' = un lot : POST /v1/tasks "
                                          "(une tâche par élément)"})
                return
            probe = self.headers.get("X-Voltron-Probe") == "1"
            who = caller_id(self.headers)
            # coupure transitoire d'engine : UNE attente courte + rejeu
            res = _run_sync(body, "appel /v1/task: ")
            if not probe:  # trafic de test du siège : hors compteur d'adoption
                _bump_usage(body.get("type", "?"), res.get("ok"), stage=res.get("stage"), caller=who)
            self._send(200, res)
        elif self.path == "/v1/tasks":
            self._tasks_batch(body)
        elif self.path == "/v1/chat/completions":
            self._chat_completions(body)
        elif self.path == "/v1/jobs":
            tasks = body.get("tasks")
            if not isinstance(tasks, list) or not tasks:
                self._send(400, {"error": "'tasks' = liste non vide requis"})
                return
            probe = self.headers.get("X-Voltron-Probe") == "1"
            who = caller_id(self.headers)
            if not probe:
                _bump_usage(None, None, job=True, caller=who)
            jid = f"job-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
            with _jobs_lock:
                _jobs[jid] = {"status": "running", "name": body.get("name", ""),
                              "total": len(tasks), "done": 0, "results": [],
                              "tasks": tasks, "probe": probe, "caller": who,
                              "created": datetime.now(timezone.utc).isoformat()}
            # la charge est sur disque AVANT le premier tour — un kill immédiat
            # reste reprisable (reprise au boot, 21/11). Un refus d'écriture ne
            # ferme pas la connexion : le job vit en mémoire, la persistance
            # suivante reprend tout son état.
            _persist_safe(jid)
            threading.Thread(target=run_job, args=(jid,), daemon=True).start()
            self._send(200, {"job_id": jid, "total": len(tasks)})
        else:
            self._send(404, {"error": "route inconnue"})

    def _tasks_batch(self, body):
        """Lot synchrone /v1/tasks (03/12). Validation AVANT toute exécution :
        un lot invalide ne lance rien et ne compte rien (400 + le motif). Le
        compteur d'adoption compte l'ÉLÉMENT — même unité que /v1/task — sous
        le nom de l'appelant ; une sonde (X-Voltron-Probe) reste hors compteur."""
        items = body.get("items")
        shared = {k: v for k, v in body.items() if k != "items"}
        if not isinstance(items, list) or not items:
            err = "'items' = liste non vide requise"
        elif len(items) > MAX_BATCH_ITEMS:
            err = f"lot de {len(items)} éléments > {MAX_BATCH_ITEMS} — /v1/jobs au-delà"
        elif not all(isinstance(x, str) and x for x in items):
            err = "chaque élément de 'items' = chaîne non vide"
        elif any(len(x) > MAX_DATA_CHARS for x in items):
            err = f"un élément de 'items' dépasse {MAX_DATA_CHARS} caractères"
        elif shared.get("type") == "diff":
            err = "diff ne lit pas `data` : un lot d'éléments n'a pas d'objet — /v1/task"
        else:
            built = build_contract({**shared, "data": items[0]})
            err = built[1] if built[0] is None else ""
        if err:
            self._send(400, {"error": err})
            return
        res = _run_batch(shared, items, "lot /v1/tasks: ")
        if self.headers.get("X-Voltron-Probe") != "1":
            who = caller_id(self.headers)
            for r in res["results"]:
                _bump_usage(shared.get("type", "?"), r.get("ok"),
                            stage=r.get("stage"), caller=who)
        self._send(200, res)

    def do_OPTIONS(self):
        # Pré-vol d'un chargeur de tools (mesuré 23/11 08:44Z : OPTIONS /v1/task
        # → 501, l'appelant n'a pas poursuivi). PAS d'en-tête CORS : le service
        # est sans clé et dépense des tokens hub en phase C — une page web ne
        # doit pas pouvoir l'appeler.
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self._close_after()
        self.end_headers()


def main():
    err = validate_bind(BIND, INBOUND_KEY)
    if err:  # la garde d'abord : jamais d'ecoute nue
        print("REFUS DE DEMARRAGE : " + err, flush=True)
        raise SystemExit(1)
    # Boucle interdite : le hub route « voltron-harness » vers CE service —
    # lui demander ce modèle se renverrait la tâche à soi-même (revue #646).
    for _role, _name in (("VOLTRON_DUO_MODEL", DUO_MODEL),
                         ("VOLTRON_HUB_MODEL", HUB_MODEL)):
        if _name and _name == FACADE_MODEL:
            print(f"REFUS de démarrer: {_role}={_name} est le modèle de CE "
                  f"service — le hub le routerait vers lui (boucle)", flush=True)
            raise SystemExit(2)
    _fp = hashlib.sha256(INBOUND_KEY.encode()).hexdigest()[:12] if INBOUND_KEY else "-"
    print(f"harnais serveur sur {BIND}:{PORT} — engine {ENGINE_URL}, "
          f"hub {HUB_URL or '(VOLTRON_HUB_URL absent)'} "
          f"({'clé OK' if HUB_KEY else 'SANS clé → phase C désactivée'}), "
          f"second lecteur {DUO_MODEL or '(VOLTRON_DUO_MODEL vide)'}, "
          f"clé entrante {('empreinte ' + _fp) if INBOUND_KEY else 'aucune (loopback)'}",
          flush=True)
    # BIND AVANT REPRISE (complément relecture ai-01) : le bind qui échoue
    # garantit l'instance unique — un second lancement meurt ici au lieu de
    # relancer les jobs 'running' du disque en double exécution.
    srv = ThreadingHTTPServer((BIND, PORT), Handler)
    _recover_orphans()  # instance unique acquise : reprendre, puis servir
    srv.serve_forever()


if __name__ == "__main__":
    main()
