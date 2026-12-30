"""Replay a UniBoost trace against a vLLM OpenAI server and report metrics.

Fires each request at its recorded arrival_s offset (relative to replay start),
streams responses so TTFT is measured at the first content chunk, and writes
per-request JSONL plus a summary line.

Usage: python uniboost_replay.py --base http://127.0.0.1:8000 --trace t.jsonl \
       --out out.jsonl --tag fcfs
"""

import argparse
import asyncio
import json
import time

import aiohttp


async def one(session, base, model, item, out, stats):
    # Wait until the recorded arrival offset.
    delay = item["arrival_s"] - (time.perf_counter() - stats["t0"])
    if delay > 0:
        await asyncio.sleep(delay)
    body = {
        "model": model,
        "prompt": item["prompt"],
        "max_tokens": item.get("max_tokens", 64),
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    t_start = time.perf_counter()
    ttft = None
    out_tokens = 0
    err = None
    try:
        async with session.post(f"{base}/v1/completions", json=body) as r:
            if r.status != 200:
                err = f"http {r.status}: {(await r.text())[:200]}"
            else:
                async for raw in r.content:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    js = json.loads(data)
                    ch = js.get("choices", [{}])[0]
                    if ttft is None and (
                        ch.get("text") or ch.get("delta", {}).get("content")
                    ):
                        ttft = time.perf_counter() - t_start
                    if ch.get("text") or ch.get("delta"):
                        out_tokens += 1
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:200]
    e2e = time.perf_counter() - t_start
    rec = {
        "id": item["id"],
        "kind": item.get("kind"),
        "arrival_s": item["arrival_s"],
        "ttft": ttft,
        "e2e": e2e,
        "out_tokens": out_tokens,
        "error": err,
    }
    out.append(rec)
    stats["completed"] += 1


async def run(args):
    with open(args.trace) as f:
        items = [json.loads(line) for line in f if line.strip()]
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    stats = {"t0": time.perf_counter(), "completed": 0}
    out = []
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Discover model name from /v1/models.
        async with session.get(f"{args.base}/v1/models") as r:
            model = (await r.json())["data"][0]["id"]
        print("model:", model, "requests:", len(items), flush=True)
        sem = asyncio.Semaphore(args.concurrency)

        async def worker(item):
            async with sem:
                await one(session, args.base, model, item, out, stats)

        tasks = [asyncio.create_task(worker(it)) for it in items]
        done = asyncio.gather(*tasks)

        # Progress heartbeat.
        async def hb():
            while True:
                await asyncio.sleep(60)
                print(
                    "  completed",
                    stats["completed"],
                    "/",
                    len(items),
                    "elapsed",
                    round(time.perf_counter() - stats["t0"], 1),
                    flush=True,
                )

        hb_task = asyncio.create_task(hb())
        await done
        hb_task.cancel()

    makespan = max((r["arrival_s"] + r["e2e"]) for r in out) if out else 0
    ok = [r for r in out if r["error"] is None and r["ttft"] is not None]
    errs = [r for r in out if r["error"] is not None]

    def pct(vals, p):
        if not vals:
            return None
        vals = sorted(vals)
        k = min(len(vals) - 1, max(0, int(round((p / 100.0) * (len(vals) - 1)))))
        return vals[k]

    ttfts = [r["ttft"] for r in ok]
    e2es = [r["e2e"] for r in ok]
    summary = {
        "tag": args.tag,
        "requests": len(items),
        "completed": len(out),
        "errors": len(errs),
        "makespan_s": round(makespan, 2),
        "req_per_s": round(len(ok) / makespan, 4) if makespan > 0 else 0,
        "out_tok_per_s": round(sum(r["out_tokens"] for r in ok) / makespan, 2)
        if makespan > 0
        else 0,
        "ttft_mean": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
        "ttft_p50": round(pct(ttfts, 50), 3) if ttfts else None,
        "ttft_p90": round(pct(ttfts, 90), 3) if ttfts else None,
        "ttft_p99": round(pct(ttfts, 99), 3) if ttfts else None,
        "e2e_mean": round(sum(e2es) / len(e2es), 3) if e2es else None,
        "e2e_p50": round(pct(e2es, 50), 3) if e2es else None,
        "e2e_p90": round(pct(e2es, 90), 3) if e2es else None,
        "e2e_p99": round(pct(e2es, 99), 3) if e2es else None,
        # goodput: requests with TTFT <= 60s per second
        "goodput_ttft_le_60s": round(
            sum(1 for r in ok if r["ttft"] <= 60) / makespan, 4
        )
        if makespan > 0
        else 0,
    }
    # Per-kind decomposition
    for kind in ("agent", "cold"):
        sub = [r for r in ok if r["kind"] == kind]
        if sub:
            t = [r["ttft"] for r in sub]
            e = [r["e2e"] for r in sub]
            summary[f"{kind}_n"] = len(sub)
            summary[f"{kind}_ttft_p50"] = round(pct(t, 50), 3)
            summary[f"{kind}_ttft_p90"] = round(pct(t, 90), 3)
            summary[f"{kind}_e2e_p90"] = round(pct(e, 90), 3)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps({"summary": summary}) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--concurrency", type=int, default=100000)
    a = ap.parse_args()
    asyncio.run(run(a))
