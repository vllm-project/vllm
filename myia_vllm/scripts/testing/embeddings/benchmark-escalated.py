"""
Escalated benchmark: measure vLLM throughput at increasing concurrency levels.
Tests single-input concurrent requests to find the true throughput ceiling.
"""
import asyncio
import os
import aiohttp
import time
import json
import statistics

URL = "http://localhost:8004/v1/embeddings"
API_KEY = os.environ.get("VLLM_API_KEY", "")
if not API_KEY:
    raise SystemExit("Set VLLM_API_KEY env var (see .env)")
MODEL = "qwen3-4b-awq-embedding"
TEXT = "Benchmark text for embedding throughput measurement " * 5  # ~200 chars

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

CONCURRENCY_LEVELS = [30, 50, 75, 100, 150, 200, 300, 512]
WARMUP = 3


async def single_request(session: aiohttp.ClientSession) -> float:
    """Send a single embedding request, return latency in seconds."""
    payload = {"input": TEXT, "model": MODEL}
    t0 = time.perf_counter()
    async with session.post(URL, json=payload, headers=HEADERS) as resp:
        body = await resp.json()
        if resp.status != 200:
            return -1.0
    return time.perf_counter() - t0


async def bench_level(session: aiohttp.ClientSession, concurrency: int, rounds: int = 3) -> dict:
    """Run benchmark at a given concurrency level, average over rounds."""
    all_latencies = []
    total_embeddings = 0
    total_time = 0

    for r in range(rounds):
        t0 = time.perf_counter()
        tasks = [single_request(session) for _ in range(concurrency)]
        latencies = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0

        valid = [l for l in latencies if l > 0]
        if not valid:
            return {"concurrency": concurrency, "error": "all requests failed"}

        all_latencies.extend(valid)
        total_embeddings += len(valid)
        total_time += elapsed

    emb_per_sec = total_embeddings / total_time
    return {
        "concurrency": concurrency,
        "rounds": rounds,
        "total_emb": total_embeddings,
        "total_time_s": round(total_time, 2),
        "emb_per_sec": round(emb_per_sec, 1),
        "avg_latency_ms": round(statistics.mean(all_latencies) * 1000, 1),
        "p50_ms": round(statistics.median(all_latencies) * 1000, 1),
        "p95_ms": round(sorted(all_latencies)[int(len(all_latencies) * 0.95)] * 1000, 1),
        "p99_ms": round(sorted(all_latencies)[int(len(all_latencies) * 0.99)] * 1000, 1),
        "min_ms": round(min(all_latencies) * 1000, 1),
        "max_ms": round(max(all_latencies) * 1000, 1),
    }


async def bench_batch_size(session: aiohttp.ClientSession, batch_size: int, concurrent_batches: int = 5, rounds: int = 3) -> dict:
    """Benchmark with batch requests (multiple inputs per request)."""
    inputs = [TEXT + f" variant {i}" for i in range(batch_size)]

    all_latencies = []
    total_embeddings = 0
    total_time = 0

    for r in range(rounds):
        t0 = time.perf_counter()
        tasks = []
        for _ in range(concurrent_batches):
            payload = {"input": inputs, "model": MODEL}
            tasks.append(_batch_request(session, payload))
        latencies = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0

        valid = [(l, batch_size) for l in latencies if l > 0]
        if not valid:
            return {"batch_size": batch_size, "error": "all failed"}

        all_latencies.extend([v[0] for v in valid])
        total_embeddings += sum(v[1] for v in valid)
        total_time += elapsed

    return {
        "batch_size": batch_size,
        "concurrent_batches": concurrent_batches,
        "emb_per_sec": round(total_embeddings / total_time, 1),
        "avg_latency_ms": round(statistics.mean(all_latencies) * 1000, 1),
    }


async def _batch_request(session: aiohttp.ClientSession, payload: dict) -> float:
    t0 = time.perf_counter()
    async with session.post(URL, json=payload, headers=HEADERS) as resp:
        await resp.json()
    return time.perf_counter() - t0


async def main():
    print("=" * 90)
    print("ESCALATED BENCHMARK — vLLM Qwen3-4B AWQ")
    print(f"Text length: {len(TEXT)} chars, Model: {MODEL}")
    print(f"Concurrency levels: {CONCURRENCY_LEVELS}")
    print("=" * 90)

    connector = aiohttp.TCPConnector(limit=600, limit_per_host=600)
    timeout = aiohttp.ClientTimeout(total=120)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # Warmup
        print(f"\nWarmup ({WARMUP} requests)...", end=" ", flush=True)
        for _ in range(WARMUP):
            await single_request(session)
        print("OK")

        # Phase 1: Single-input concurrency scaling
        print("\n--- PHASE 1: Single-input concurrency scaling ---")
        print(f"{'Conc':>5} | {'emb/s':>8} | {'avg ms':>8} | {'p50 ms':>8} | {'p95 ms':>8} | {'p99 ms':>8} | {'min ms':>7} | {'max ms':>8}")
        print("-" * 90)

        results = []
        for level in CONCURRENCY_LEVELS:
            r = await bench_level(session, level, rounds=3)
            if "error" in r:
                print(f"{level:>5} | ERROR: {r['error']}")
                continue
            results.append(r)
            print(f"{r['concurrency']:>5} | {r['emb_per_sec']:>8.1f} | {r['avg_latency_ms']:>8.1f} | {r['p50_ms']:>8.1f} | {r['p95_ms']:>8.1f} | {r['p99_ms']:>8.1f} | {r['min_ms']:>7.1f} | {r['max_ms']:>8.1f}")

        # Find peak
        if results:
            peak = max(results, key=lambda x: x["emb_per_sec"])
            print(f"\n>>> Peak throughput: {peak['emb_per_sec']} emb/s at concurrency {peak['concurrency']}")

        # Phase 2: Batch size scaling (5 concurrent batches)
        print("\n--- PHASE 2: Batch size scaling (5 concurrent batches) ---")
        batch_sizes = [10, 25, 50, 75, 100, 150, 200]
        print(f"{'Batch':>5} | {'emb/s':>8} | {'avg ms':>8}")
        print("-" * 40)

        batch_results = []
        for bs in batch_sizes:
            r = await bench_batch_size(session, bs, concurrent_batches=5, rounds=3)
            if "error" in r:
                print(f"{bs:>5} | ERROR: {r['error']}")
                continue
            batch_results.append(r)
            print(f"{r['batch_size']:>5} | {r['emb_per_sec']:>8.1f} | {r['avg_latency_ms']:>8.1f}")

        if batch_results:
            peak_batch = max(batch_results, key=lambda x: x["emb_per_sec"])
            print(f"\n>>> Peak batch throughput: {peak_batch['emb_per_sec']} emb/s at batch_size {peak_batch['batch_size']}")

        # Phase 3: Max throughput — peak concurrency + peak batch
        print("\n--- PHASE 3: Max throughput (peak concurrency + peak batch) ---")
        # Try various combos
        combos = [
            (50, 50),   # 2500 inputs total
            (75, 50),   # 3750
            (100, 50),  # 5000
            (50, 100),  # 5000
            (75, 100),  # 7500
            (100, 100), # 10000
        ]
        print(f"{'Batch':>5} x {'Conc':>4} | {'Total':>6} | {'emb/s':>8} | {'avg ms':>8}")
        print("-" * 55)

        combo_results = []
        for bs, conc in combos:
            inputs = [TEXT + f" variant {i}" for i in range(bs)]
            all_lat = []
            total_emb = 0
            total_t = 0
            for _ in range(2):
                t0 = time.perf_counter()
                tasks = []
                for _ in range(conc):
                    payload = {"input": inputs, "model": MODEL}
                    tasks.append(_batch_request(session, payload))
                lats = await asyncio.gather(*tasks)
                elapsed = time.perf_counter() - t0
                valid = [l for l in lats if l > 0]
                all_lat.extend(valid)
                total_emb += len(valid) * bs
                total_t += elapsed

            eps = round(total_emb / total_t, 1)
            avg = round(statistics.mean(all_lat) * 1000, 1) if all_lat else 0
            combo_results.append({"batch": bs, "conc": conc, "total": bs * conc, "emb_per_sec": eps, "avg_ms": avg})
            print(f"{bs:>5} x {conc:>4} | {bs*conc:>6} | {eps:>8.1f} | {avg:>8.1f}")

        if combo_results:
            peak_combo = max(combo_results, key=lambda x: x["emb_per_sec"])
            print(f"\n>>> ABSOLUTE PEAK: {peak_combo['emb_per_sec']} emb/s ({peak_combo['batch']}x{peak_combo['conc']} = {peak_combo['total']} inputs)")

        # Summary
        print("\n" + "=" * 90)
        print("SUMMARY")
        print("=" * 90)
        if results:
            print(f"Single-input peak: {peak['emb_per_sec']} emb/s @ concurrency {peak['concurrency']}")
        if batch_results:
            print(f"Batch peak:        {peak_batch['emb_per_sec']} emb/s @ batch_size {peak_batch['batch_size']}")
        if combo_results:
            print(f"Absolute peak:     {peak_combo['emb_per_sec']} emb/s @ {peak_combo['batch']}x{peak_combo['conc']}")


if __name__ == "__main__":
    asyncio.run(main())
