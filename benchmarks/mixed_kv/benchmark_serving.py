# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run matched, fixed-output concurrent requests against a vLLM endpoint."""

import argparse
import concurrent.futures
import csv
import json
import random
import statistics
import time
import urllib.request


def run_request(url, model, prompt, output_tokens):
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": output_tokens,
            "min_tokens": output_tokens,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
        }
    ).encode()
    request = urllib.request.Request(
        url + "/v1/completions", body, {"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    usage = None
    timestamps = []
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                ids = choice.get("token_ids")
                if ids:
                    timestamps.extend([time.perf_counter()] * len(ids))
    finished = time.perf_counter()
    if usage is None or usage["completion_tokens"] != output_tokens:
        raise RuntimeError(f"Unexpected usage {usage}")
    if len(timestamps) != output_tokens:
        raise RuntimeError(
            f"Expected {output_tokens} token times, got {len(timestamps)}"
        )
    return started, finished, timestamps


def percentile(values, p):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * p)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18752")
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases", nargs="+", required=True, help="input:output:batch")
    args = parser.parse_args()
    fields = [
        "model",
        "backend",
        "prompt_tokens",
        "output_tokens",
        "concurrency",
        "completed",
        "p50_ttft_ms",
        "p90_ttft_ms",
        "mean_tpot_ms",
        "p90_tpot_ms",
        "mean_itl_ms",
        "p90_itl_ms",
        "mean_e2e_ms",
        "output_tok_s",
        "total_tok_s",
    ]
    with open(args.output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for case in args.cases:
            context, output_tokens, batch = map(int, case.split(":"))
            prompts = []
            for idx in range(batch):
                rng = random.Random(idx + 42)
                prompts.append([rng.randrange(1000, 30000) for _ in range(context)])
            with concurrent.futures.ThreadPoolExecutor(batch) as pool:
                submitted = [
                    pool.submit(
                        run_request, args.url, args.model, prompt, output_tokens
                    )
                    for prompt in prompts
                ]
                results = [future.result() for future in submitted]
            ttft = [(ts[0] - started) * 1e3 for started, _, ts in results]
            tpot = [
                (ts[-1] - ts[0]) * 1e3 / max(1, len(ts) - 1) for _, _, ts in results
            ]
            itl = [(b - a) * 1e3 for _, _, ts in results for a, b in zip(ts, ts[1:])]
            e2e = [(finished - started) * 1e3 for started, finished, _ in results]
            wall = max(finished for _, finished, _ in results) - min(
                started for started, _, _ in results
            )
            rate = batch * output_tokens / wall
            writer.writerow(
                [
                    args.model,
                    args.backend,
                    context,
                    output_tokens,
                    batch,
                    len(results),
                    statistics.median(ttft),
                    percentile(ttft, 0.9),
                    statistics.mean(tpot),
                    percentile(tpot, 0.9),
                    statistics.mean(itl) if itl else 0,
                    percentile(itl, 0.9) if itl else 0,
                    statistics.mean(e2e),
                    rate,
                    batch * (context + output_tokens) / wall,
                ]
            )
            stream.flush()


if __name__ == "__main__":
    main()
