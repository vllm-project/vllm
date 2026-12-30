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

`--storage-tokens` puts a storage tier of that size behind the CPU tier, through vLLM's
own `TieringOffloadingManager`. Every block stored in the CPU tier also goes to storage,
which evicts the block that was written or loaded longest ago; `inf` never evicts.
`TieringOffloadingSpec` does not accept `store_threshold`, so that row shows what the
option would do there.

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
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    Medium,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

LOADABLE = (LookupResult.HIT, LookupResult.HIT_PENDING)
SCHEDULE_END = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


class StorageTier(SecondaryTierManager):
    """An LRU of blocks that finishes every transfer at once."""

    medium = Medium.STORAGE

    def __init__(self, parent_ctx: ParentContext, max_blocks: float) -> None:
        offloading_spec: Any = None  # only tiers that move bytes read it
        super().__init__(offloading_spec, parent_ctx, tier_type="storage")
        self.max_blocks = max_blocks
        self.keys: OrderedDict[OffloadKey, None] = OrderedDict()
        self.written = 0
        self.results: list[JobResult] = []

    def lookup(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> list[LookupResult]:
        return [
            LookupResult.HIT if key in self.keys else LookupResult.MISS for key in keys
        ]

    def submit_store(self, job_metadata: TransferJob) -> None:
        self.written += sum(key not in self.keys for key in job_metadata.keys)
        self.use(job_metadata.keys)
        while len(self.keys) > self.max_blocks:
            self.keys.popitem(last=False)
        self.results.append(JobResult(job_metadata.job_id, success=True))

    def submit_load(self, job_metadata: TransferJob) -> None:
        success = job_metadata.materialize()
        if success:
            self.use(job_metadata.keys)
        self.results.append(JobResult(job_metadata.job_id, success))

    def use(self, keys: Iterable[OffloadKey]) -> None:
        # Evict the end of a prompt first.
        for key in reversed(list(keys)):
            self.keys[key] = None
            self.keys.move_to_end(key)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results, self.results = self.results, []
        return results

    def drain_jobs(self) -> None:
        pass


class CPUTier(CPUPrimaryTierOffloadingManager):
    """Takes every block that storage returns. `store_threshold` admitted it once,
    and the tracker may have forgotten its offers since."""

    def prepare_write(self, *args: Any, **kwargs: Any) -> PrepareStoreOutput | None:
        store_threshold, self.store_threshold = self.store_threshold, 0
        try:
            return super().prepare_write(*args, **kwargs)
        finally:
            self.store_threshold = store_threshold


def make_manager(
    args: argparse.Namespace, store_threshold: int
) -> tuple[OffloadingManager, StorageTier | None]:
    options: dict[str, Any] = {
        "num_chunks": args.cpu_tokens // args.block_size,
        "cache_policy": args.eviction_policy,
        "store_threshold": store_threshold,
        "max_tracker_size": args.tracker_tokens // args.block_size,
    }
    if not args.storage_tokens:
        return CPUOffloadingManager(**options), None
    lock = threading.Lock()
    cpu_tier = CPUTier(mmap_region=None, **options)
    parent_ctx = ParentContext(lock, cpu_tier.get_kv_memoryview())
    storage = StorageTier(parent_ctx, args.storage_tokens / args.block_size)
    return TieringOffloadingManager(lock, cpu_tier, [storage]), storage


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
    storage: StorageTier | None,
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
        written = storage.written if storage else 0
        keys = block_keys(req, block_size, chunk_hash_size)
        positions = {key: (i + 1) * block_size for i, key in enumerate(keys)}

        # The last prompt token is always computed.
        max_hits = (req["input_length"] - 1) // block_size
        gpu_hits = 0
        while gpu_hits < max_hits and keys[gpu_hits] in gpu_cache:
            gpu_hits += 1
        found = manager.lookup(keys[gpu_hits:max_hits], ctx)
        misses = (n for n, result in enumerate(found) if result not in LOADABLE)
        hits = gpu_hits + next(misses, len(found))

        loaded = keys[gpu_hits:hits]
        load_positions = [positions[k] for k in loaded]
        committed = manager.commit_hits(loaded, load_positions, ctx)
        while committed is not None and not committed.readable:
            # The end of a step submits and collects the promotions from storage.
            manager.on_schedule_end(SCHEDULE_END)
            committed = manager.commit_hits(loaded, load_positions, ctx)
        if committed is None:
            # Nothing to load, or the CPU tier has no room for it.
            loaded, hits = [], gpu_hits
        else:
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
        manager.on_schedule_end(SCHEDULE_END)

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
            if committed is not None:
                sources = committed.sources.values()
                from_storage = sum(s is not CacheHitSource.HOST for s in sources)
                tokens["from_storage"] += from_storage * block_size
            if storage:
                tokens["to_storage"] += (storage.written - written) * block_size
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
    add(
        "--storage-tokens",
        type=float,
        default=0,
        help="size of a storage tier behind the CPU tier, `inf` for one that never "
        "evicts (default: no storage tier)",
    )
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
        columns = ["Policy", "Prefix hit rate", "Tokens loaded", "Tokens stored"]
        columns += ["Stored tokens reused"]
        storage_columns = ["Loaded from storage", "Written to storage"]
        columns += storage_columns if args.storage_tokens else []
        print(f"| {' | '.join(columns)} |")
        print("| --- " * len(columns) + "|")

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
            tokens = replay(
                requests,
                stores,
                *make_manager(args, store_threshold),
                args.gpu_tokens // args.block_size,
                args.block_size,
                args.chunk_hash_size,
                start,
            )
            hit_rate = tokens["hit"] / prompt_tokens
            reused = tokens["reused"] / tokens["stored"] if tokens["stored"] else 0
            row = [name, f"{hit_rate:.1%}"]
            row += [f"{tokens[count]:,}" for count in ("loaded", "stored")]
            row += [f"{reused:.1%}"]
            if args.storage_tokens:
                row += [f"{tokens['from_storage']:,}", f"{tokens['to_storage']:,}"]
            print(f"| {' | '.join(row)} |", flush=True)


if __name__ == "__main__":
    main()
