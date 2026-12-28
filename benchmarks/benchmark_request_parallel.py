# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure sustained mixed-prefill throughput with a closed loop of streaming clients.

Use a tokenizer with at least 18,000 token IDs. The requests contain deterministic
synthetic token IDs. Every stream returns logprobs so we can count delivered tokens
without retokenizing text. Rates refer to events within the measurement window.
"""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

clock = time.perf_counter


async def run(session, config, period, varied):
    rows = []
    start = clock()
    begin, end = start + config.warmup, start + config.warmup + config.seconds
    issued = 0

    async def lane(i):
        nonlocal issued
        while clock() < end:
            j = issued
            issued += 1
            n = 4096 if period and j % period == 0 else 64
            rng = random.Random(1337 + j)
            prompt = rng.choices(range(500, 18000), k=n)
            args = dict(
                model=config.model,
                prompt=prompt,
                max_tokens=32 + j * 37 % 65 if varied else 64,
                temperature=0,
                ignore_eos=True,
                stream=True,
                logprobs=1,
                return_tokens_as_token_ids=True,
            )
            events = []
            t = clock()
            async with session.post(config.url, json=args) as resp:
                if resp.status != 200:
                    raise RuntimeError(resp.status, (await resp.text())[:200])
                async for line in resp.content:
                    if not line.startswith(b"data:") or b"[DONE]" in line:
                        continue
                    item = json.loads(line[5:])
                    for choice in item["choices"]:
                        tokens = (choice.get("logprobs") or {}).get("tokens", [])
                        events.extend([clock()] * len(tokens))
            if len(events) != args["max_tokens"]:
                raise RuntimeError(j, len(events))
            rows.append(
                dict(
                    lane=i,
                    j=j,
                    n=n,
                    start=t - begin,
                    done=clock() - begin,
                    events=[x - begin for x in events],
                )
            )

    await asyncio.gather(*(lane(i) for i in range(config.concurrency)))
    suffix = "varied" if varied else "fixed"
    path = config.output / f"{suffix}-{period}.json"
    with path.open("w") as f:
        json.dump(rows, f)

    summary = dict(
        period=period,
        output_length=suffix,
        total=metrics(rows, 0, config.seconds),
        blocks=[
            metrics(rows, i, min(i + 20, config.seconds))
            for i in range(0, config.seconds, 20)
        ],
    )
    print(json.dumps(summary), flush=True)
    with path.with_suffix(".summary.json").open("w") as f:
        json.dump(summary, f, indent=2)


def metrics(rows, lo, hi):
    """Count prompts at first token, generated tokens on receipt, requests at EOF."""
    done = [r for r in rows if lo <= r["done"] < hi]
    first = [r for r in rows if lo <= r["events"][0] < hi]
    out = sum(lo <= t < hi for r in rows for t in r["events"])
    inp = sum(r["n"] for r in first)

    def pct(x, p):
        return round(sorted(x)[int((len(x) - 1) * p)] * 1000, 2) if x else None

    tt = [r["events"][0] - r["start"] for r in first if r["n"] == 4096]
    gaps = [
        b - a
        for r in rows
        for a, b in zip(r["events"], r["events"][1:])
        if lo <= b < hi
    ]
    return dict(
        window=lo,
        n=len(done),
        long=len(tt),
        rps=round(len(done) / (hi - lo), 3),
        input_tps=round(inp / (hi - lo), 1),
        output_tps=round(out / (hi - lo), 1),
        long_ttft_p50=pct(tt, 0.5),
        long_ttft_p95=pct(tt, 0.95),
        gap_p50=pct(gaps, 0.5),
        gap_p99=pct(gaps, 0.99),
    )


async def main(config):
    import aiohttp

    config.output.mkdir(parents=True, exist_ok=False)
    timeout = aiohttp.ClientTimeout(total=240)
    connector = aiohttp.TCPConnector(limit=config.concurrency)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for period in (0, 16, 4):
            await run(session, config, period, False)
        await run(session, config, 16, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New directory for raw timings and summaries"
    )
    parser.add_argument("--url", default="http://127.0.0.1:18543/v1/completions")
    parser.add_argument("--model", default="glm")
    parser.add_argument("--concurrency", type=int, default=72)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--seconds", type=int, default=60)
    config = parser.parse_args()
    if config.concurrency < 1 or config.warmup < 0 or config.seconds < 1:
        parser.error("Use positive concurrency and duration and nonnegative warmup")
    asyncio.run(main(config))
