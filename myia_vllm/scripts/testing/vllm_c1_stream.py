"""Single-stream decode rate of a vLLM service, measured at the API.

Read-only. The bearer key is read from an env file and never printed. One request
per run: greedy, thinking off, streaming. The decode rate is
(tokens - 1) / (t_last - t_first), the first token belonging to the prefill.
decode_tps counts tokens (usage.completion_tokens) and step_tps counts SSE events
carrying text; they differ when the output processor merges two engine steps into
one chunk.
"""

import argparse
import json
import statistics
import time
import urllib.request

DEFAULT_BASE = 'http://127.0.0.1:5027'
PROMPT = ('Ecris un paragraphe continu d\'au moins 400 mots qui explique comment '
          'fonctionne un reseau de neurones, sans listes ni titres.')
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


def one_run(base, key, model, max_tokens):
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': PROMPT}],
        'max_tokens': max_tokens,
        'temperature': 0,
        'stream': True,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False},
    }
    req = urllib.request.Request(
        base + '/v1/chat/completions',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key},
        method='POST')
    t_req = time.perf_counter()
    steps, t_first, t_last, usage, finish, first_text = 0, None, None, None, None, ''
    with NOPROXY.open(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            body = line[5:].strip()
            if body == '[DONE]':
                break
            event = json.loads(body)
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices') or []:
                if choice.get('finish_reason'):
                    finish = choice['finish_reason']
                delta = choice.get('delta') or {}
                text = delta.get('content') or delta.get('reasoning_content') or delta.get('reasoning')
                if text:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        first_text = text[:40]
                    t_last = now
                    steps += 1
    span = t_last - t_first if t_first and t_last and t_last > t_first else 0
    return {
        'steps': steps,
        'completion_tokens': (usage or {}).get('completion_tokens'),
        'prompt_tokens': (usage or {}).get('prompt_tokens'),
        'finish_reason': finish,
        'ttft_s': round(t_first - t_req, 4) if t_first else None,
        'decode_s': round(span, 4) if span else None,
        'total_s': round(t_last - t_req, 4) if t_last else None,
        'decode_tps': round(((usage or {}).get('completion_tokens', 0) - 1) / span, 2) if span else None,
        'step_tps': round((steps - 1) / span, 2) if span else None,
        'first_text': first_text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=DEFAULT_BASE)
    ap.add_argument('--env', required=True, help='env file carrying VLLM_API_KEY')
    ap.add_argument('--model', required=True)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--max-tokens', type=int, default=256)
    ap.add_argument('--label', default='c1')
    args = ap.parse_args()
    key = load_env(args.env).get('VLLM_API_KEY', '')
    if not key:
        raise SystemExit('no VLLM_API_KEY in env file')
    runs = []
    for i in range(args.runs):
        run = one_run(args.base, key, args.model, args.max_tokens)
        run['run'] = i
        runs.append(run)
        print(json.dumps(run, ensure_ascii=False))
        time.sleep(1.0)
    tps = [r['decode_tps'] for r in runs if r['decode_tps']]
    ttft = [r['ttft_s'] for r in runs if r['ttft_s'] is not None]
    print('SUMMARY ' + json.dumps({
        'label': args.label,
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'base': args.base,
        'model': args.model,
        'max_tokens': args.max_tokens,
        'runs': len(runs),
        'decode_tps_median': round(statistics.median(tps), 2) if tps else None,
        'decode_tps_min': round(min(tps), 2) if tps else None,
        'decode_tps_max': round(max(tps), 2) if tps else None,
        'ttft_s_median': round(statistics.median(ttft), 4) if ttft else None,
    }))


if __name__ == '__main__':
    main()
