#!/usr/bin/env python3
"""Portable runner for the deterministic po-2025 quality corpus.

No service is started by this script. Results may contain model output: store
and share them only after reviewing their contents.
"""
import argparse
import hashlib
import json
import os
import platform
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import quality_bench_po2025 as corpus


def corpus_hash(tasks):
    data = json.dumps(tasks, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def run(base, model, tasks, key, max_tokens, timeout, thinking, probe):
    results = []
    for index, task in enumerate(tasks):
        payload = {'model': model, 'temperature': 0, 'max_tokens': max_tokens,
                   'messages': [{'role': 'user', 'content': task['prompt']}]}
        if thinking != 'default':
            payload['chat_template_kwargs'] = {'enable_thinking': thinking == 'on'}
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        if probe:
            headers['X-Voltron-Probe'] = '1'
        request = urllib.request.Request(base.rstrip('/') + '/v1/chat/completions',
                                         data=json.dumps(payload).encode('utf-8'), headers=headers)
        start = time.monotonic()
        result = {'id': index, 'category': task['cat'], 'ok': False}
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.load(response)
            choice = body['choices'][0]
            message = choice['message']
            content = message.get('content') or ''
            result.update(ok=corpus.score(task['cat'], content, task['oracle'])[0],
                          finish_reason=choice.get('finish_reason'),
                          usage=body.get('usage'), output=content,
                          reasoning_only=not content and bool(message.get('reasoning') or message.get('reasoning_content')))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            result['error'] = type(exc).__name__
        result['elapsed_s'] = round(time.monotonic() - start, 4)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='OpenAI base URL without /v1')
    parser.add_argument('--model', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--key-env', default='', help='environment variable containing API key')
    parser.add_argument('--limit', type=int, default=0, help='first N tasks; 0 means all')
    parser.add_argument('--max-tokens', type=int, default=320)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--thinking', choices=('default', 'on', 'off'), default='off')
    parser.add_argument('--voltron-probe', action='store_true')
    args = parser.parse_args()
    parsed = urllib.parse.urlsplit(args.url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        parser.error('URL must be http(s), without credentials, query or fragment')
    if args.limit < 0 or args.max_tokens <= 0 or args.timeout <= 0:
        parser.error('limit must be nonnegative; max-tokens and timeout must be positive')
    key = os.environ.get(args.key_env) if args.key_env else None
    if args.key_env and not key:
        parser.error('the named key environment variable is empty or missing')
    tasks = corpus.build_tasks()
    if args.limit:
        tasks = tasks[:args.limit]
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    results = run(args.url, args.model, tasks, key, args.max_tokens, args.timeout,
                  args.thinking, args.voltron_probe)
    report = {'schema_version': 1, 'label': args.label, 'model': args.model,
              'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'host': platform.node(), 'corpus_sha256': corpus_hash(tasks),
              'seed': corpus.SEED, 'max_tokens': args.max_tokens, 'temperature': 0,
              'thinking': args.thinking, 'timeout_s': args.timeout,
              'n': len(results), 'passed': sum(r['ok'] for r in results), 'results': results}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(f"{report['passed']}/{report['n']} passed; report: {args.output}")


if __name__ == '__main__':
    main()
