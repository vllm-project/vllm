"""
Sidecar proxy in front of vLLM: forwards the allowed paths and logs embedding requests.

Listens on LISTEN_PORT (default 8004), forwards to TARGET_PORT (default 8005).
Only the paths allowed by ALLOWED_PATHS are forwarded; every other path is answered
404 by the relay itself, so the engine's keyless routes (/metrics, /docs, ...) never
leave the container network through it (#657 item 1).
Logs POST /v1/embeddings request bodies to embedding_requests.jsonl.

Usage:
    python scripts/embedding-proxy-logger.py
    LISTEN_PORT=8004 TARGET_PORT=8005 MAX_LOG=200 python scripts/embedding-proxy-logger.py
    ALLOWED_PATHS=/v1/,/health python scripts/embedding-proxy-logger.py
"""

import asyncio
import concurrent.futures
import hashlib
import json
import os
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector
from aiohttp.client_exceptions import ServerDisconnectedError
from yarl import URL

LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8004"))
TARGET = os.environ.get("TARGET_URL") or f"http://localhost:{os.environ.get('TARGET_PORT', '8005')}"
MAX_LOG = int(os.environ.get("MAX_LOG", "200"))
LOG_FILE = Path("embedding_requests.jsonl")

# Routes the relay forwards (#657 item 1). A rule ending in "/" is a prefix, any other
# rule is an exact path. The engine serves /metrics, /version, /docs, /openapi.json ...
# without a key, so they are answered here instead of being passed through.
ALLOWED_PATHS = tuple(
    rule.strip() for rule in (os.environ.get("ALLOWED_PATHS") or "/v1/,/health").split(",") if rule.strip()
)
TARGET_TIMEOUT = ClientTimeout(total=120)

# WEDGE FIX (2026-10-06, épisode #4) : l'écriture du log est synchrone vers un volume
# monté Windows (gRPC-FUSE). Quand la couche de partage de fichiers stall (pression
# mémoire host), open()/write() gèle l'event loop entier -> le proxy meurt y compris
# /_proxy_stats (signature : process vivant, logs gelés, connexions refusées).
# L'écriture part dans un pool dédié de 2 threads : si le volume re-stall, seuls les
# threads de log pendent, le service continue. Les entrées s'accumulent alors dans la
# file du pool (petites, tolérable pour un sidecar) au lieu de tuer la chaîne publique.
LOG_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="log")


def _write_log(entry):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


class RequestTracker:
    """Numbers every embedding request; caps only the payload log.

    `received` has no ceiling (#657): once MAX_LOG payloads have been written,
    the sidecar keeps numbering requests so the stdout line never goes silent.
    `refused` counts the paths the allowlist turned away (#657 item 1).
    """

    def __init__(self, max_log=None):
        self.max_log = MAX_LOG if max_log is None else max_log
        self.count = 0
        self.received = 0
        self.logged = 0
        self.refused = 0

    def next_sequence(self):
        """Number one embedding request; return True if its payload should be logged."""
        self.received += 1
        if self.logged < self.max_log:
            self.logged += 1
            return True
        return False


tracker = RequestTracker()
session: ClientSession = None


def is_forwarded(path):
    """True when `path` matches an ALLOWED_PATHS rule: a prefix for a rule ending in "/", else exact."""
    return any(path.startswith(rule) if rule.endswith("/") else path == rule for rule in ALLOWED_PATHS)


async def handle(request: web.Request):
    method = request.method

    # The URL the engine would receive, rebuilt from the decoded path: yarl folds the
    # "." and ".." segments here, so the allowlist judges the path the engine would
    # serve ("/v1/../metrics" is "/metrics") and the forwarded URL is the judged one.
    target = URL(f"{TARGET}{request.path}")
    if not is_forwarded(target.path):
        tracker.refused += 1
        return web.Response(status=404, text='{"detail":"Not Found"}', content_type="application/json")

    headers = dict(request.headers)
    headers.pop("Host", None)

    body = await request.read()

    # Log embedding requests. Past MAX_LOG payloads the line keeps counting (#657).
    if method == "POST" and "/v1/embeddings" in target.path:
        if tracker.next_sequence():
            try:
                payload = json.loads(body)
                entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "seq": tracker.logged,
                    "size_bytes": len(body),
                    "model": payload.get("model", ""),
                    "input_count": 0,
                    "input_preview": None,
                    "input_lengths": [],
                }

                inp = payload.get("input", "")
                if isinstance(inp, list):
                    entry["input_count"] = len(inp)
                    entry["input_lengths"] = [len(str(s)) for s in inp[:20]]
                    entry["input_preview"] = [
                        str(s)[:300] for s in inp[:3]
                    ]
                    entry["input_hashes"] = [
                        hashlib.sha256(str(s).encode("utf-8", "replace")).hexdigest()[:16]
                        for s in inp[:64]
                    ]
                elif isinstance(inp, str):
                    entry["input_count"] = 1
                    entry["input_lengths"] = [len(inp)]
                    entry["input_preview"] = inp[:300]
                    entry["input_hashes"] = [
                        hashlib.sha256(inp.encode("utf-8", "replace")).hexdigest()[:16]
                    ]

                extra_keys = [k for k in payload if k not in ("input", "model")]
                if extra_keys:
                    entry["extra_params"] = {k: payload[k] for k in extra_keys}

                LOG_POOL.submit(_write_log, entry)

                print(
                    f"[{tracker.received}/{tracker.max_log}] {entry['input_count']} input(s), "
                    f"model={entry['model']}, sizes={entry['input_lengths'][:5]}, "
                    f"total={len(body)} bytes"
                )
            except Exception as e:
                print(f"[LOG ERROR] {e}")
        else:
            print(
                f"[{tracker.received}/{tracker.max_log}] payload log full, "
                f"counting only, total={len(body)} bytes"
            )

    tracker.count += 1

    # Forward to vLLM.
    # KEEP-ALIVE FIX (2026-10-20) : uvicorn (vLLM) ferme ses connexions idle pendant
    # que le pool client les réutilise -> ServerDisconnectedError sporadique (bruit de
    # fond ~25/j mesuré 13-20/10). Une tentative de plus sur une connexion fraîche
    # couvre la classe entière ; les fenêtres mortes réelles (port publié par Docker
    # avant le boot complet de l'APIServer vLLM, cf. boots 15/10 et 19/10) restent des
    # erreurs légitimes qui remontent après épuisement du retry.
    for attempt in range(2):
        try:
            async with session.request(
                method, target, headers=headers, data=body, timeout=TARGET_TIMEOUT
            ) as resp:
                response_headers = dict(resp.headers)
                response_headers.pop("Transfer-Encoding", None)
                response_body = await resp.read()
                return web.Response(
                    status=resp.status,
                    headers=response_headers,
                    body=response_body,
                )
        except ServerDisconnectedError:
            if attempt == 1:
                raise
            print(f"[RETRY 1/2] upstream disconnected on {target.path}, retrying")


async def stats(request: web.Request):
    return web.json_response({
        "total_requests": tracker.count,
        "refused": tracker.refused,
        "allowed_paths": ALLOWED_PATHS,
        "received": tracker.received,
        "logged": tracker.logged,
        "max_log": tracker.max_log,
        "target": TARGET,
    })


async def on_startup(app):
    global session
    # force_close : une connexion TCP fraîche par requête (localhost, coût nul) —
    # supprime la course keep-alive uvicorn/pool client à la source (2026-10-20).
    session = ClientSession(connector=TCPConnector(force_close=True))
    print(f"Proxy started: :{LISTEN_PORT} -> {TARGET}")
    print(f"Forwarding {', '.join(ALLOWED_PATHS)}; any other path is answered 404")
    print(f"Logging up to {MAX_LOG} embedding requests to {LOG_FILE}")
    if LOG_FILE.exists():
        LOG_FILE.unlink()
        print(f"Cleared previous {LOG_FILE}")


async def on_cleanup(app):
    if session:
        await session.close()


app = web.Application()
app.on_startup.append(on_startup)
app.on_cleanup.append(on_cleanup)
app.router.add_route("*", "/{path:.*}", handle)
app.router.add_get("/_proxy_stats", stats)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=LISTEN_PORT, print=None)
