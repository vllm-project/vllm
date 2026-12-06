"""Prefill rate of a vLLM service, measured at the API.

Read-only. The bearer key is read from an env file and never printed. One request
per run: a fresh ~N-token prompt (seeded, so never cached), thinking off,
non-streaming, one output token. The latency of that request is the prefill plus
one decode step plus the HTTP round trip; the round trip is measured separately on
GET /v1/models and removed, and reported.
"""

import argparse
import json
import random
import statistics
import time
import urllib.request

DEFAULT_BASE = 'http://127.0.0.1:5027'
WORDS = ('reseau neurone poids gradient donnee modele langage contexte fenetre requete '
         'service moteur memoire carte noyau matrice vecteur produit somme couche seuil '
         'token phrase paragraphe document index collection mesure capteur').split()
NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_env(path):
    out = {}
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def prompt_for(seed, items):
    rng = random.Random(seed)
    return ' '.join(f'{word}{i % 10}' for i, word in enumerate(rng.choices(WORDS, k=items)))


def call(req):
    t0 = time.perf_counter()
    with NOPROXY.open(req, timeout=300) as resp:
        body = resp.read()
    return time.perf_counter() - t0, body


def one_run(base, key, model, seed, items):
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt_for(seed, items)}],
        'max_tokens': 1,
        'temperature': 0,
        'stream': False,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    req = urllib.request.Request(
        base + '/v1/chat/completions', data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key},
        method='POST')
    elapsed, body = call(req)
    usage = json.loads(body)['usage']
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
    return {'seed': seed, 'prompt_tokens': usage['prompt_tokens'], 'cached': cached,
            'latency_s': round(elapsed, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=DEFAULT_BASE)
    ap.add_argument('--env', required=True, help='env file carrying VLLM_API_KEY')
    ap.add_argument('--model', required=True)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--target-tokens', type=int, default=512)
    args = ap.parse_args()
    key = load_env(args.env).get('VLLM_API_KEY', '')
    if not key:
        raise SystemExit('no VLLM_API_KEY in env file')
    head = {'Authorization': 'Bearer ' + key}
    models = args.base + '/v1/models'
    round_trip = sorted(call(urllib.request.Request(models, headers=head))[0] for _ in range(7))[3]
    calib = one_run(args.base, key, args.model, 1, 300)
    fresh_calib = max(1, calib['prompt_tokens'] - calib['cached'])
    items = max(50, round(300 * args.target_tokens / fresh_calib))
    runs = []
    for i in range(args.runs):
        run = one_run(args.base, key, args.model, 1000 + i, items)
        runs.append(run)
        print(json.dumps(run))
        time.sleep(0.5)
    rates = [(r['prompt_tokens'] - r['cached']) / (r['latency_s'] - round_trip) for r in runs]
    fresh = [r['prompt_tokens'] - r['cached'] for r in runs]
    print('SUMMARY ' + json.dumps({
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': args.model,
        'round_trip_s_median': round(round_trip, 4),
        'items': items,
        'fresh_prompt_tokens_median': statistics.median(fresh),
        'latency_s_median': round(statistics.median(r['latency_s'] for r in runs), 4),
        'pp_tps_median': round(statistics.median(rates), 1),
        'pp_tps_min': round(min(rates), 1),
        'pp_tps_max': round(max(rates), 1),
    }))


if __name__ == '__main__':
    main()
