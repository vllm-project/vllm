#!/usr/bin/env python3
"""vigie_po2026_probe.py — seat vigie probe for myia-po-2026 (embeddings + Qdrant + Mellum).

Built for a seat that does NOT host the embeddings production: po-2023 does since
2026-10-20, so every measurement goes over the LAN (192.168.0.46:8004) and the public
route (embeddings.myia.io). The historical skill curls `localhost:8004`; on this seat
they would measure nothing. This script is the deterministic instrument the 6 h cron
runs instead.

Standard library only. Read-only. API keys are read from the seat's env files and
never printed.

What it measures
  1. embeddings, public route — 3 real POSTs with a UNIQUE input each (a fixed literal
     is served from the prefix cache at ~37 ms: a false "excellent"), plus a no-key
     control that must answer 401.
  2. embeddings, LAN route (.46:8004) — same.
  3. Qdrant — /healthz on both routes, /readyz, collection metadata, ws-* counts,
     then one vector search on roo_tasks, retried once later only when it fails.
  4. Mellum (seat model) — /models, one arithmetic generation, one no-key control.
  5. cadence — roo_tasks growth since the previous run, from a local state file.

Verdict (also the exit code)
  0 VERT   services answer, cadence >= --min-cadence (default 100 pts/h) when a
           previous point exists, no ws_total collapse.
  1 JAUNE  one route down while the other serves; warm LAN latency (median of calls
           3-5) > --max-latency-ms;
           cadence below floor; counter decreased; vector search slow (> --max-search-s)
           or failing; Mellum unreachable or wrong answer.
  2 ROUGE  both embeddings routes down; Qdrant healthz down on BOTH routes;
           ws_total collapse (> 50 % loss vs previous point).

Usage
  python vigie_po2026_probe.py
  python vigie_po2026_probe.py --skip-mellum --skip-ws          # fast pass
  python vigie_po2026_probe.py --state myia_vllm/.tmp/vigie_state.json

The state file is written on every run (default: .tmp of the repository root, gitignored).
This script is the po-2026 wrapper: the ai-01 production spec (vllm-surveillance) does
not apply here, and the embeddings skill paths translate to po-2023.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import json
import os
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.request

DEFAULT_ENV_EMB = r'C:\Production\Embeddings\.env'
DEFAULT_ENV_MELLUM = r'C:\Production\vllm-po2026\mellum.env'
LAN_EMB = 'http://192.168.0.46:8004'
PUB_EMB = 'https://embeddings.myia.io'
QDRANT_LAN = 'http://192.168.0.47:6333'
QDRANT_PUB = 'https://qdrant.myia.io'

NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SYSTEM = urllib.request.build_opener()


def load_env(path):
    out = {}
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError as exc:
        print(f'ENV-MISSING {path}: {exc}')
    return out


def req(method, url, headers=None, data=None, timeout=90, direct=True):
    opener = NOPROXY if direct else SYSTEM
    t0 = time.perf_counter()
    try:
        r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
        with opener.open(r, timeout=timeout) as resp:
            return resp.status, resp.read(), time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001 - a connection error is a measurement too
        return 0, repr(exc).encode(), time.perf_counter() - t0


def hit_count(body):
    try:
        return len(json.loads(body).get('result', {}).get('points', []))
    except Exception:  # noqa: BLE001 - an unparsable body reports no hit count
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env-emb', default=DEFAULT_ENV_EMB)
    ap.add_argument('--env-mellum', default=DEFAULT_ENV_MELLUM)
    ap.add_argument('--state', default=os.path.join(os.path.dirname(__file__), '..', '..', '.tmp', 'vigie_state.json'))
    ap.add_argument('--skip-mellum', action='store_true')
    ap.add_argument('--skip-ws', action='store_true')
    ap.add_argument('--skip-search', action='store_true')
    ap.add_argument('--min-cadence', type=float, default=100.0, help='pts/h below which the verdict is JAUNE')
    ap.add_argument('--max-latency-ms', type=float, default=300.0,
                    help='warm LAN latency ceiling: median of calls 3-5 (calls 1-2 are warm-up)')
    ap.add_argument('--max-search-s', type=float, default=20.0,
                    help='vector-search ceiling in seconds')
    ap.add_argument('--search-retry-wait', type=float, default=600.0,
                    help='seconds before the single retry of a failed vector search: the '
                         'abandoned scan of the failed request slows the collection for '
                         'about 10 minutes')
    args = ap.parse_args()

    emb = load_env(args.env_emb)
    vkey, qkey = emb.get('VLLM_API_KEY', ''), emb.get('QDRANT_API_KEY', '')
    mkey = '' if args.skip_mellum else load_env(args.env_mellum).get('VLLM_API_KEY', '')
    ts = datetime.datetime.now(datetime.timezone.utc)
    tss = ts.strftime('%Y-%m-%dT%H:%M:%SZ')
    print(f'# vigie po-2026 utc={tss} keys: emb={bool(vkey)} qdrant={bool(qkey)} mellum={bool(mkey)}')
    issues = []        # (severity, reason)
    hard = []          # ROUGE

    def emb_payload(tag):
        return json.dumps({'input': f'vigie {tss} {secrets.token_hex(6)} {tag}',
                           'model': 'qwen3-4b-awq-embedding'}).encode()

    # --- embeddings chain -------------------------------------------------
    # 5 calls per route: the first is cold by construction (~600 ms) and the second is
    # still warming up (measured 04/12 after 30 min idle: 550 / 306 / 78 ms). "warm" is
    # the median of calls 3-5; the whole series is printed.
    first, warm, status = {}, {}, {}
    for name, url, direct in (('public', PUB_EMB + '/v1/embeddings', False),
                              ('lan', LAN_EMB + '/v1/embeddings', True)):
        ok, ms = 0, []
        for i in range(5):
            s, b, dt = req('POST', url, {'Authorization': f'Bearer {vkey}', 'Content-Type': 'application/json'},
                           emb_payload(f'{name}{i}'), direct=direct)
            dims = None
            try:
                dims = len(json.loads(b)['data'][0]['embedding'])
            except Exception:  # noqa: BLE001
                pass
            if s == 200:
                ok += 1
                ms.append(dt * 1000)
                print(f'emb {name} {i}: HTTP 200 {dt * 1000:.0f} ms dims={dims}')
            else:
                print(f'emb {name} {i}: HTTP {s} {dt * 1000:.0f} ms body={b[:160]!r}')
        status[name] = ok == 5
        first[name] = ms[0] if ms else None
        warm[name] = statistics.median(ms[2:]) if len(ms) >= 3 else None
        print(f'emb {name} summary: first={round(first[name]) if ms else None} ms '
              f'warm={round(warm[name]) if warm[name] is not None else None} ms '
              f'series={[round(x) for x in ms]}')
        s, _, _ = req('POST', url, {'Content-Type': 'application/json'}, emb_payload('nokey'), direct=direct)
        print(f'emb {name} no-key control: HTTP {s}')
        if s != 401:
            issues.append(('JAUNE', f'{name}-no-key-control-{s}'))

    if not status.get('public') and not status.get('lan'):
        hard.append('embeddings-both-routes-down')
    elif not status.get('public') or not status.get('lan'):
        issues.append(('JAUNE', 'embeddings-one-route-down'))
    if warm.get('lan') is not None and warm['lan'] > args.max_latency_ms:
        issues.append(('JAUNE', f'lan-warm-latency-{warm["lan"]:.0f}ms'))

    # --- Qdrant -------------------------------------------------------------
    qh = {'api-key': qkey}
    q_ok = {}
    for name, base, direct in (('lan', QDRANT_LAN, True), ('proxy', QDRANT_PUB, False)):
        s, b, dt = req('GET', base + '/healthz', timeout=25, direct=direct)
        q_ok[name] = s == 200
        print(f'qdrant {name} /healthz: HTTP {s} {dt * 1000:.0f} ms {b[:30]!r}')
    if not q_ok['lan'] and not q_ok['proxy']:
        hard.append('qdrant-both-routes-down')
    elif not q_ok['lan'] or not q_ok['proxy']:
        issues.append(('JAUNE', 'qdrant-one-route-down'))

    s, b, _ = req('GET', QDRANT_LAN + '/readyz', timeout=25)
    print(f'qdrant lan /readyz: HTTP {s}')

    roo_tasks = ws_total = None
    s, b, dt = req('GET', QDRANT_LAN + '/collections/roo_tasks_semantic_index', qh, timeout=30)
    try:
        j = json.loads(b).get('result', {})
        vec = j.get('config', {}).get('params', {}).get('vectors', {})
        print(f"qdrant roo_tasks: HTTP {s} status={j.get('status')} points={j.get('points_count')} "
              f"indexed={j.get('indexed_vectors_count')} vdim={vec.get('size') if isinstance(vec, dict) else None}")
        roo_tasks = j.get('points_count')
    except Exception as exc:  # noqa: BLE001
        print(f'qdrant roo_tasks: HTTP {s} unparsable {exc} {b[:160]!r}')
        issues.append(('JAUNE', 'qdrant-roo-tasks-unreadable'))

    if not args.skip_ws:
        s, b, _ = req('GET', QDRANT_LAN + '/collections', qh, timeout=30)
        cols = json.loads(b).get('result', {}).get('collections', []) if s == 200 else []
        ws = sorted(c['name'] for c in cols if c['name'].startswith('ws-'))

        def count(name):
            s2, b2, _ = req('GET', f'{QDRANT_LAN}/collections/{name}', qh, timeout=30)
            try:
                return json.loads(b2).get('result', {}).get('points_count') or 0
            except Exception:  # noqa: BLE001
                return -1

        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(8) as ex:
            counts = list(ex.map(count, ws))
        unreadable = sum(1 for c in counts if c < 0)
        ws_total = sum(c for c in counts if c > 0)
        print(f'qdrant collections total={len(cols)} ws_count={len(ws)} '
              f'ws_total={ws_total} unreadable={unreadable} ({time.perf_counter() - t0:.1f} s)')
        if unreadable:
            issues.append(('JAUNE', f'ws-unreadable-{unreadable}'))
        if ws_total == 0:
            hard.append('ws-total-zero')

    # --- vector search (the semantic path itself) ---------------------------
    # One request per run. After hours without traffic it is the first one on the
    # collection, so it pays the cold cost, which is reported, never hidden. It is
    # retried once, later, only when it fails: a request sent right behind a failed
    # one is slowed by its abandoned scan and measures nothing (45.6 s on 2026-12-05).
    if not args.skip_search:
        _, b, _ = req('POST', LAN_EMB + '/v1/embeddings',
                      {'Authorization': f'Bearer {vkey}', 'Content-Type': 'application/json'},
                      emb_payload('vector-search'), timeout=60)
        try:
            vec = json.loads(b)['data'][0]['embedding']
        except Exception as exc:  # noqa: BLE001
            print(f'vector-search: embedding failed {exc} {b[:160]!r}')
            issues.append(('JAUNE', 'vector-search-embedding-failed'))
        else:
            body = json.dumps({'query': vec, 'limit': 3, 'with_payload': False}).encode()
            url = f'{QDRANT_LAN}/collections/roo_tasks_semantic_index/points/query'
            status, b, dt = req('POST', url, qh, body, timeout=150)
            print(f'qdrant vector-search roo_tasks: HTTP {status} {dt:.2f} s hits={hit_count(b)}')
            if status != 200:
                first = status
                time.sleep(args.search_retry_wait)
                status, b, dt = req('POST', url, qh, body, timeout=150)
                print(f'qdrant vector-search roo_tasks retry: HTTP {status} {dt:.2f} s '
                      f'hits={hit_count(b)}')
                issues.append(('JAUNE', f'vector-search-first-{first}'))
            if status != 200:
                issues.append(('JAUNE', f'vector-search-{status}'))
            elif dt > args.max_search_s:
                issues.append(('JAUNE', f'vector-search-slow-{dt:.1f}s'))

    # --- Mellum (seat model) ------------------------------------------------
    if not args.skip_mellum:
        a, c, d = secrets.randbelow(90) + 10, secrets.randbelow(90) + 10, secrets.randbelow(900) + 100
        expected = a * c + d
        for name, base in (('lan', 'http://192.168.0.51:5027/v1'), ('loopback', 'http://127.0.0.1:5027/v1')):
            s, b, dt = req('GET', base + '/models', {'Authorization': f'Bearer {mkey}'}, timeout=20)
            try:
                ids = [m['id'] for m in json.loads(b)['data']]
            except Exception:  # noqa: BLE001
                ids = None
            print(f'mellum {name} /models: HTTP {s} {dt * 1000:.0f} ms ids={ids}')
            payload = json.dumps({'model': 'mellum-12b',
                                  'messages': [{'role': 'user',
                                                'content': f'Reponds uniquement par le nombre, sans texte: {a}*{c}+{d}'}],
                                  'temperature': 0, 'max_tokens': 2048}).encode()
            s, b, dt = req('POST', base + '/chat/completions',
                           {'Authorization': f'Bearer {mkey}', 'Content-Type': 'application/json'}, payload, timeout=180)
            try:
                j = json.loads(b)
                msg = j['choices'][0]['message']
                content = (msg.get('content') or '').strip()
                u = j.get('usage', {})
                details = u.get('completion_tokens_details') or {}
                good = content == str(expected)
                print(f'mellum {name} generation: HTTP {s} {dt:.2f} s match={good} finish='
                      f"{j['choices'][0].get('finish_reason')} completion_tokens={u.get('completion_tokens')} "
                      f"reasoning_tokens={details.get('reasoning_tokens')}")
                if not good:
                    issues.append(('JAUNE', f'mellum-{name}-wrong-answer'))
            except Exception as exc:  # noqa: BLE001
                print(f'mellum {name} generation: HTTP {s} {dt:.2f} s unparsable {exc} {b[:200]!r}')
                issues.append(('JAUNE', f'mellum-{name}-unparsable'))
            nokey = json.dumps({'model': 'mellum-12b', 'messages': [{'role': 'user', 'content': 'hi'}],
                                'max_tokens': 5}).encode()
            s, _, _ = req('POST', base + '/chat/completions', {'Content-Type': 'application/json'}, nokey, timeout=20)
            print(f'mellum {name} no-key control: HTTP {s}')
            if s != 401:
                issues.append(('JAUNE', f'mellum-{name}-no-key-control-{s}'))

    # --- cadence from the previous run -------------------------------------
    prev = None
    try:
        with open(args.state, encoding='utf-8') as fh:
            prev = json.load(fh)
    except (OSError, ValueError):
        pass
    if prev and roo_tasks is not None:
        try:
            t_prev = datetime.datetime.fromisoformat(prev['ts_utc'].replace('Z', '+00:00'))
            hours = (ts - t_prev).total_seconds() / 3600.0
            if hours > 0.05 and isinstance(prev.get('roo_tasks'), int):
                delta = roo_tasks - prev['roo_tasks']
                rate = delta / hours
                print(f'cadence: roo_tasks {prev["roo_tasks"]} -> {roo_tasks} '
                      f'(delta {delta}) over {hours:.2f} h = {rate:.0f} pts/h')
                if delta < 0:
                    issues.append(('JAUNE', 'counter-decreased'))
                elif rate < args.min_cadence:
                    issues.append(('JAUNE', f'cadence-{rate:.0f}ptsph'))
                if (prev.get('ws_total') and ws_total is not None
                        and ws_total < prev['ws_total'] * 0.5):
                    hard.append(f'ws-total-collapse-{prev["ws_total"]}->{ws_total}')
        except (KeyError, ValueError, TypeError) as exc:
            print(f'cadence: previous state unusable ({exc!r})')
    else:
        print('cadence: no previous point (first run) - no rate, no verdict on it')

    try:
        os.makedirs(os.path.dirname(os.path.abspath(args.state)), exist_ok=True)
        with open(args.state, 'w', encoding='utf-8') as fh:
            json.dump({'ts_utc': tss, 'roo_tasks': roo_tasks, 'ws_total': ws_total,
                       'first_ms': first, 'warm_ms': warm}, fh, indent=1)
        print(f'state written: {os.path.abspath(args.state)}')
    except OSError as exc:
        print(f'state NOT written: {exc}')

    if hard:
        verdict, code = 'ROUGE', 2
    elif issues:
        verdict, code = 'JAUNE', 1
    else:
        verdict, code = 'VERT', 0
    reasons = [r for _, r in issues] + hard
    print(f'VERDICT={verdict} exit={code} reasons={reasons or ["none"]}')
    return code


if __name__ == '__main__':
    sys.exit(main())
