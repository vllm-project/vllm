"""
Quick comparison benchmark: direct vLLM vs batching proxy.
Tests concurrent single-input requests.
"""
import asyncio
import os
import aiohttp
import time
import statistics

API_KEY = os.environ.get("VLLM_API_KEY", "")
if not API_KEY:
    raise SystemExit("Set VLLM_API_KEY env var (see .env)")
MODEL = "qwen3-4b-awq-embedding"
TEXT = "Benchmark text for embedding throughput measurement " * 5

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}


async def single_request(session, url):
    payload = {"input": TEXT, "model": MODEL}
    t0 = time.perf_counter()
    async with session.post(f"{url}/v1/embeddings", json=payload, headers=HEADERS) as resp:
        body = await resp.json()
        if resp.status != 200 or not body.get("data"):
            return -1.0
    return time.perf_counter() - t0


async def bench(url, concurrency, rounds=3):
    connector = aiohttp.TCPConnector(limit=600, limit_per_host=600)
    timeout = aiohttp.ClientTimeout(total=120)
    all_lat = []
    total_emb = 0
    total_t = 0

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        for _ in range(rounds):
            t0 = time.perf_counter()
            tasks = [single_request(session, url) for _ in range(concurrency)]
            lats = await asyncio.gather(*tasks)
            elapsed = time.perf_counter() - t0
            valid = [l for l in lats if l > 0]
            all_lat.extend(valid)
            total_emb += len(valid)
            total_t += elapsed

    return {
        "emb_per_sec": round(total_emb / total_t, 1) if total_t > 0 else 0,
        "avg_ms": round(statistics.mean(all_lat) * 1000, 1) if all_lat else 0,
        "p50_ms": round(statistics.median(all_lat) * 1000, 1) if all_lat else 0,
        "p95_ms": round(sorted(all_lat)[int(len(all_lat) * 0.95)] * 1000, 1) if all_lat else 0,
    }


async def main():
    levels = [30, 75, 150, 300]
    print("=" * 75)
    print("COMPARISON: Direct vLLM (8005) vs Batching Proxy (8004)")
    print("=" * 75)
    print(f"{'Conc':>5} | {'Direct emb/s':>12} {'avg ms':>8} {'p95 ms':>8} | {'Proxy emb/s':>12} {'avg ms':>8} {'p95 ms':>8} | {'Speedup':>8}")
    print("-" * 75)

    for c in levels:
        d = await bench("http://localhost:8005", c)
        p = await bench("http://localhost:8004", c)
        speedup = round(p["emb_per_sec"] / d["emb_per_sec"], 2) if d["emb_per_sec"] > 0 else 0
        print(f"{c:>5} | {d['emb_per_sec']:>12.1f} {d['avg_ms']:>8.1f} {d['p95_ms']:>8.1f} | {p['emb_per_sec']:>12.1f} {p['avg_ms']:>8.1f} {p['p95_ms']:>8.1f} | {speedup:>7.2f}x")
        await asyncio.sleep(2)  # Cool down between levels

    # Also test batch requests through proxy
    print(f"\n--- Batch requests (68 inputs, 5 concurrent) through proxy ---")
    connector = aiohttp.TCPConnector(limit=600, limit_per_host=600)
    timeout = aiohttp.ClientTimeout(total=120)
    inputs = [TEXT + f" variant {i}" for i in range(68)]
    all_lat = []
    total_emb = 0
    total_t = 0

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        for _ in range(3):
            t0 = time.perf_counter()
            tasks = []
            for _ in range(5):
                payload = {"input": inputs, "model": MODEL}
                tasks.append(_batch_req(session, "http://localhost:8004", payload))
            lats = await asyncio.gather(*tasks)
            elapsed = time.perf_counter() - t0
            valid = [l for l in lats if l > 0]
            all_lat.extend(valid)
            total_emb += len(valid) * 68
            total_t += elapsed

    print(f"Batch 68x5: {round(total_emb/total_t,1)} emb/s, avg {round(statistics.mean(all_lat)*1000,1)}ms")


async def _batch_req(session, url, payload):
    t0 = time.perf_counter()
    async with session.post(f"{url}/v1/embeddings", json=payload, headers=HEADERS) as resp:
        await resp.json()
    return time.perf_counter() - t0


if __name__ == "__main__":
    asyncio.run(main())
