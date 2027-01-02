# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay prompt traces through the CPU offloading manager, without a GPU or a model.

Shows what a store policy does to the prefix hit rate. A prompt first hits the GPU
prefix cache, modeled as an LRU, then the CPU tier, which is vLLM's own
`CPUOffloadingManager`. The policies:

- `no offload`: GPU prefix cache only.
- `store all`: the default configuration.
- `store_threshold N`: store a block once N requests have offered it.
- `by label`: store only requests that bring a new block which a later request reuses,
  as if the others came with `max_offload_tokens: 0`. The label is an oracle: it reads
  the whole trace. `10% wrong` flips a tenth of the labels at random.

`Stored tokens reused` is the share of the stored tokens that a later request loads
before they are evicted. The others were written for nothing.

Download the public Mooncake traces and replay them:
    curl -LO "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/{toolagent,conversation,synthetic}_trace.jsonl"
    python benchmarks/kv_offload/benchmark_trace_replay.py *_trace.jsonl

The caches and the threshold's counts start empty, and a threshold fills the tier
several times slower than `store all`. `--window 1200 inf` takes the first 20 minutes as
a warm-up, replayed but not counted (the synthetic trace is shorter than that).

Any JSONL trace works if each request has a `timestamp`, an `input_length` and
`hash_ids`. The defaults fit the Mooncake traces. The four Qwen-Bailian ones (Git LFS
files in https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) need
`--chunk-hash-size 16 --sec-multiplier 1`, like the `--timed-trace-*` options of
`vllm bench serve`.

Not modeled: requests run one at a time, so none is preempted, transfers finish at once,
and generated tokens are left out. The hit rates are estimates, and there are no
latencies. To replay a trace against a server, use
`vllm bench serve --dataset-name timed_trace`.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    ReqContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager


def block_keys(
    req: dict[str, Any], block_size: int, chunk_hash_size: int
) -> list[OffloadKey]:
    """Return a key for each full block of the prompt; a partial one is never cached.

    A key covers the prefix before the block, because the hash IDs of some traces
    cover only their own tokens.
    """
    keys = []
    prefix = b""
    full_tokens = req["input_length"] // block_size * block_size
    for start in range(0, full_tokens, block_size):
        first, offset = divmod(start, chunk_hash_size)
        ids = req["hash_ids"][first : math.ceil((start + block_size) / chunk_hash_size)]
        prefix = hashlib.sha256(prefix + str((offset, ids)).encode()).digest()
        keys.append(make_offload_key(prefix, 0))
    return keys


def oracle_labels(keys_of_requests: Sequence[Sequence[OffloadKey]]) -> list[bool]:
    """Whether a later request reuses a block that the request is the first to hold."""
    last_use = {key: i for i, keys in enumerate(keys_of_requests) for key in keys}
    seen: set[OffloadKey] = set()
    labels: list[bool] = []
    for i, keys in enumerate(keys_of_requests):
        new_keys = set(keys) - seen
        labels.append(any(last_use[key] > i for key in new_keys))
        seen |= new_keys
    return labels


def finish_transfer(
    manager: OffloadingManager,
    keys: Sequence[OffloadKey],
    positions: Mapping[OffloadKey, int],
    ctx: ReqContext,
    trigger: StoreTrigger | None,
) -> None:
    transfer = CompletedTransfer(keys, [positions[k] for k in keys], ctx, trigger)
    manager.on_step_end(StepEndContext([transfer]))


def replay(
    requests: Sequence[dict[str, Any]],
    stores: Sequence[bool],
    manager: OffloadingManager,
    gpu_blocks: int,
    block_size: int,
    chunk_hash_size: int,
    start: float,
) -> Counter[str]:
    """Replay the requests; `stores` tells which of them offer their blocks.

    The requests before `start` are a warm-up: they fill the caches, uncounted.
    """
    gpu_cache: OrderedDict[OffloadKey, None] = OrderedDict()
    tokens: Counter[str] = Counter()
    # Blocks that were stored, counted, and not loaded yet.
    unused: set[OffloadKey] = set()
    for i, (req, store) in enumerate(zip(requests, stores)):
        ctx = ReqContext(req_id=str(i))
        manager.on_new_request(ctx)
        keys = block_keys(req, block_size, chunk_hash_size)
        positions = {key: (i + 1) * block_size for i, key in enumerate(keys)}

        # The last prompt token is always computed.
        max_hits = (req["input_length"] - 1) // block_size
        gpu_hits = 0
        while gpu_hits < max_hits and keys[gpu_hits] in gpu_cache:
            gpu_hits += 1
        found = manager.lookup(keys[gpu_hits:max_hits], ctx)
        misses = (n for n, result in enumerate(found) if result is not LookupResult.HIT)
        hits = gpu_hits + next(misses, len(found))

        loaded = keys[gpu_hits:hits]
        if loaded:
            load_positions = [positions[k] for k in loaded]
            manager.commit_hits(loaded, load_positions, ctx)
            manager.prepare_load(loaded, load_positions, ctx)
            finish_transfer(manager, loaded, positions, ctx, trigger=None)

        # Like the connector, offer the whole prompt, or what follows the loaded blocks.
        offered = keys[hits:] if loaded else keys
        stored: Sequence[OffloadKey] = []
        if store and offered:
            trigger = StoreTrigger.ON_COMPUTE
            output = manager.prepare_store(
                offered, [positions[k] for k in offered], ctx, trigger=trigger
            )
            assert output is not None, "no transfer is pending, so nothing is pinned"
            stored = output.keys_to_store
            finish_transfer(manager, stored, positions, ctx, trigger)
        manager.on_request_finished(ctx)

        # The GPU cache frees and evicts the end of a prompt first.
        for key in reversed(keys):
            gpu_cache[key] = None
            gpu_cache.move_to_end(key)
        while len(gpu_cache) > gpu_blocks:
            gpu_cache.popitem(last=False)

        if req["timestamp"] >= start:
            tokens["hit"] += hits * block_size
            tokens["loaded"] += len(loaded) * block_size
            tokens["stored"] += len(stored) * block_size
            tokens["reused"] += len(unused.intersection(loaded)) * block_size
            unused.difference_update(loaded)
            unused.update(stored)
    return tokens


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("traces", type=Path, nargs="+")
    add("--gpu-tokens", type=int, default=320_000, help="GPU prefix cache size")
    add("--cpu-tokens", type=int, default=1_280_000, help="CPU tier size")
    add(
        "--tracker-tokens",
        type=int,
        default=64_000 * 16,
        help="tokens whose offers store_threshold remembers (default: 64,000 blocks "
        "of 16 tokens, the default max_tracker_size)",
    )
    add("--store-threshold", type=int, default=2, help="N of store_threshold N")
    add("--eviction-policy", default="lru", help="lru or arc")
    add("--max-prompt-tokens", type=int, default=32_768, help="skip longer prompts")
    add(
        "--block-size",
        type=int,
        choices=[2**n for n in range(4, 10)],
        default=512,
        help="tokens per block; smaller blocks take longer to replay",
    )
    add("--chunk-hash-size", type=int, default=512, help="tokens per entry of hash_ids")
    add(
        "--sec-multiplier",
        type=float,
        default=0.001,
        help="a timestamp times this is in seconds",
    )
    add(
        "--window",
        type=float,
        nargs=2,
        default=(0, math.inf),
        metavar=("START", "END"),
        help="seconds of the trace to count; the requests before START are a warm-up "
        "that only fills the caches",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    start, end = (second / args.sec_multiplier for second in args.window)
    for path in args.traces:
        with path.open() as f:
            requests = [json.loads(line) for line in f]
        if any(
            len(r["hash_ids"]) != math.ceil(r["input_length"] / args.chunk_hash_size)
            for r in requests
        ):
            raise SystemExit(f"{path}: needs one hash ID per --chunk-hash-size tokens")
        requests = [r for r in requests if r["input_length"] <= args.max_prompt_tokens]
        requests.sort(key=lambda r: r["timestamp"])
        # The labels read the whole trace, even if only a part of it is replayed.
        labels = oracle_labels(
            [block_keys(r, args.block_size, args.chunk_hash_size) for r in requests]
        )
        requests = [r for r in requests if r["timestamp"] < end]
        counted = [r for r in requests if r["timestamp"] >= start]
        if not counted:
            raise SystemExit(f"{path}: no request to count")
        first, last = (counted[i]["timestamp"] * args.sec_multiplier for i in (0, -1))
        prompt_tokens = sum(r["input_length"] for r in counted)
        print(
            f"\n{path.stem}: {len(counted):,} requests from {first:,.0f} s to "
            f"{last:,.0f} s, {prompt_tokens:,} prompt tokens\n"
        )
        print(
            "| Policy | Prefix hit rate | Tokens loaded | Tokens stored "
            "| Stored tokens reused |"
        )
        print("| --- | --- | --- | --- | --- |")

        rng = random.Random(0)
        wrong_labels = [label != (rng.random() < 0.1) for label in labels]
        store_all = [True] * len(labels)
        threshold = args.store_threshold
        # Which requests offer their blocks, and the manager's store_threshold.
        policies = {
            "no offload": ([False] * len(labels), 0),
            "store all": (store_all, 0),
            f"store_threshold {threshold}": (store_all, threshold),
            "by label": (labels, 0),
            "by label, 10% wrong": (wrong_labels, 0),
        }
        for name, (stores, store_threshold) in policies.items():
            manager = CPUOffloadingManager(
                num_chunks=args.cpu_tokens // args.block_size,
                cache_policy=args.eviction_policy,
                store_threshold=store_threshold,
                max_tracker_size=args.tracker_tokens // args.block_size,
            )
            tokens = replay(
                requests,
                stores,
                manager,
                args.gpu_tokens // args.block_size,
                args.block_size,
                args.chunk_hash_size,
                start,
            )
            hit_rate = tokens["hit"] / prompt_tokens
            reused = tokens["reused"] / tokens["stored"] if tokens["stored"] else 0
            print(
                f"| {name} | {hit_rate:.1%} | {tokens['loaded']:,} "
                f"| {tokens['stored']:,} | {reused:.1%} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
