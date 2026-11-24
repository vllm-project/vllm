# UMBPStoreConnector Usage Guide

`UMBPStoreConnector` offloads KV cache blocks to host DRAM managed by UMBP,
the unified memory buffer pool of [MORI](https://github.com/ROCm/mori). It
restores them when a later request shares a prefix that has left GPU memory.

## Requirements

- MORI built with UMBP (`BUILD_UMBP=ON`), importable as `mori`.
- Prefix caching enabled.

For hybrid speculative models, UMBP retains each cache group's replay window
using that group's DCP sharding. An unsharded draft keeps its original token
block size even when the target uses DCP; its sliding-window pages are required
alongside the target checkpoint for a reusable prefix.
When fine-grained hybrid prefix hits are enabled, retention follows the hash
boundary used by the restore coordinator. A checkpoint inside a larger
scheduler block still needs the full sliding-window pages before its tail.

The automatic namespace ignores Mamba speculative-page reservations, allowing
engines with different reservation counts to share compatible checkpoints.
State shapes, dtypes, token boundaries, cache mode, model and draft settings,
and parallel layout still distinguish incompatible caches. Updating from a
version that included reservations in the namespace leaves its old entries
unmatched; no manual namespace override is needed.

GPU prefix hits do not read the DRAM pool. On admission, the connector sends
asynchronous recency hints for the GPU-resident objects selected by the hybrid
cache windows, when the runtime supports `batch_touch`. Advisory scheduling
estimates do not send these hints. Only one hint batch can be outstanding;
hints arriving while it is busy are dropped rather than delaying admission.
They do not pin objects, reserve capacity or guarantee a later cache hit.
With MORI's default local eviction policy, hints refresh local pool copies;
they do not propagate recency to copies held only on another pool node.

## Embedded mode

Embedded mode is the default. Each vLLM worker owns a private DRAM pool in its
own process. The engine that stored a prefix can restore it; independent
engines do not share these pools.

```bash
vllm serve <model> \
  --enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "UMBPStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "mode": "embedded",
      "total_capacity_bytes": 68719476736
    }
  }'
```

### Embedded options

Set these options in `kv_connector_extra_config`:

| Option | Default | Meaning |
| --- | --- | --- |
| `capacity_bytes` | 64 GiB | Pool size per worker. |
| `total_capacity_bytes` | | Pool size per engine, split evenly across its workers. Exclusive with `capacity_bytes`. |
| `lookup_instance` | | Distinguishes independent engines serving the same model on one host. Data-parallel ranks are already distinguished. |
| `lookup_dir` | `/tmp` | Directory of the per-worker lookup sockets. |
| `dram_high_watermark`, `dram_low_watermark` | `0.99`, `0.97` | Pool occupancy at which eviction starts and stops. MORI v1.2.3's defaults (`0.9`, `0.7`) keep the pool about 80% full; setting either option keeps MORI's default for the other. |
| `dram_use_hugepages`, `dram_hugepage_size`, `dram_numa_node`, `dram_prefault` | MORI defaults | Allocation of each worker's pool. |

## Standalone mode

In standalone mode, a node-local `umbp_standalone_server` owns one DRAM pool.
Engines and workers on the host attach to it, so cached prefixes can be shared
across engines and survive engine restarts. Workers register GPU allocations
through HIP IPC; transfers run in the server, and no KV bytes cross the socket.

### Start the server

Launch the server from your MORI installation before the engines and keep it
running independently. Its environment controls the DRAM pool size:

```bash
export UMBP_STANDALONE_ADDRESS=unix:///run/umbp/node.grpc.sock
export UMBP_DRAM_CAPACITY=$((512 * 1024**3))
umbp_standalone_server
```

The server needs the same GPU access as the engines (`/dev/kfd`, `/dev/dri`)
and must share their host IPC namespace. In containers, run it in the engine
container or with `--ipc=host` and the same device mounts. The server must see
every GPU that its clients use, so do not narrow it with
`HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`: a client on a GPU the server
cannot see crashes the server with a GPU memory fault, which takes the pool
down for every attached engine. `UMBP_DRAM_*`
variables control huge pages, NUMA placement, prefaulting, and eviction
watermarks; see the MORI UMBP documentation. Set `UMBP_DRAM_HIGH_WM=0.99` and
`UMBP_DRAM_LOW_WM=0.97` to match the embedded pool's defaults.

### Configure the connector

```bash
vllm serve <model> \
  --enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "UMBPStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "mode": "standalone",
      "endpoint": "/run/umbp/node.grpc.sock"
    }
  }'
```

| Option | Default | Meaning |
| --- | --- | --- |
| `endpoint` | required | Server socket path, or `unix://` address. TCP is rejected. |
| `startup_timeout_ms` | `30000` | How long a client waits for the server at startup. |
| `lookup_timeout_ms` | `1000` | Deadline for each lookup, enforced by vLLM. A lookup past it is a cache miss, and later lookups miss at once until the server answers it. Also passed to MORI bindings that expose this option. |
| `dedup_tp_replicated_kv` | `true` | Store KV that is identical on every TP rank once, written by TP rank 0 and loaded by every rank. It applies to cache groups whose layers all set `max_tp_shards=1`, such as MLA latents, when TP > 1 without context parallelism. |

The connector never launches the server. Since the server owns the pool, the
connector rejects `capacity_bytes`, `total_capacity_bytes`, and `dram_*`
options. Use the [shared options](#shared-options) for transfer settings.

### Sharing and failure behavior

Objects are keyed by the model, revision, effective model config (dtype,
quantization, and `hf_config` with `hf_overrides` applied), KV layout, cache
groups, TP/PCP/DCP topology, and block hash. Engines that combine UMBP with a
connector that may load KV vLLM did not write (in `MultiConnector`) use separate
keys, so that KV never reaches UMBP-only engines. In standalone mode, KV that is
identical on every TP rank is keyed without the TP rank, so the pool holds one
copy (see `dedup_tp_replicated_kv`). The data-parallel rank is
excluded, so DP ranks and engines serving the same model with the same layout
share objects. Different layouts use different keys. Use `key_namespace` to
separate weight versions that share a model path. There is no per-engine quota; engines can evict each
other's objects.

Mixed-connector engines must use the same canonical-KV classification when
sharing a pool. If an older version stored mixed-connector objects without this
classification, clear that pool or use a fresh `key_namespace` before sharing
it with updated engines. Old objects cannot be classified retroactively.

| Event | Behavior |
| --- | --- |
| Server not reachable at engine startup | Engine startup fails. |
| Server dies while engines run | Lookups report misses; loads and stores fail. With the `recompute` policy above, failed loads are recomputed. |
| Server stalls while engines run | Lookups past `lookup_timeout_ms` report misses. A load or store that outlives `timeout_ms` stays pending, with its blocks held, until the server answers; new loads and stores fail immediately meanwhile. A synchronous wait on a stalled transfer raises. Shutdown does not wait on a stalled server. |
| Server restarted at the same address | Engines attached before the restart lose their GPU registrations; restart them to resume offloading. |
| Engine restarts | Objects remain in the server and are restored by the new engine. |
| `POST /reset_prefix_cache?reset_external=true` | Clears the whole server pool, for every attached engine. |

## Shortest-prefill-first scheduling

With the cache-aware admission extension, use
`--scheduling-policy shortest_prefill_first --cache-aware-prefill-admission`.
The estimator reads local observations from completed all-rank stores and
normal lookups. It does not issue IPC/RPC queries, consume pending replies,
pin blocks, update cache LRU state, or create load plans. `VLLM_K3_SP_PREFILL`
controls K3 sequence-parallel kernels and is independent of this policy.

Up to 65,536 logical object observations are retained, oldest observation first.
Estimation does not refresh their recency. A fresh request can reuse observations
for the same content hashes. Failed stores and reported evictions invalidate
them; reset and namespace changes clear them. Partial-rank store completions
do not establish residency. Hybrid estimates use the normal hit-window rules.

These are advisory observations, not a synchronized inventory of a shared pool.
Remote-only objects that this scheduler has never observed remain unknown.
Backends without eviction notifications can leave stale positive observations.
Normal admission always rechecks residency and handles misses; estimates never
authorize a load. The same interface supports embedded and standalone pools.

After a load failure under `recompute`, that request's completed-lookup hint is
discarded and its external-hit estimate stays zero through preemption. Other
requests can still use the shared residency observations.

## Shared options

Set these options in `kv_connector_extra_config`:

| Option | Default | Meaning |
| --- | --- | --- |
| `load_async` | `true` | Load in the background while the request waits. Models with Mamba-style or sparse-attention indexer layers always load asynchronously, since those layers read restored state before a synchronous load could have landed. |
| `lookup_async` | `false` | Look up the pool off the scheduler thread; the request waits until the lookup completes. |
| `kv_event_max_objects` | `65536` | Maximum objects tracked for KV events. When full, new stored-object notifications are suppressed until tracked objects leave the pool. Storage and lookup continue normally. |
| `enable_lookup` | `true` | Restore from the pool. With `false` the connector only stores. |
| `save_decode_cache` | `false` | Also store blocks produced by decoding. Does not apply with `lazy_offload`. |
| `lazy_offload` | `false` | Store reusable blocks selected from the GPU free queue instead of storing them eagerly after each forward step. The scan runs when that queue changes, and blocks already known to be in the pool are not looked up again until a later recheck. Lazy stores follow the GPU prefix cache, so they include blocks produced by decoding. A lookup that cannot reach the pool, or a failed lazy store, backs off instead of storing the window again. |
| `lazy_offload_max_blocks` | derived | Maximum number of free-queue blocks examined by each lazy scan. |
| `enable_partial_hash_hits` | `false`; `true` for Mamba "align" hybrid models whose prefix-match unit is finer than the scheduler block | Allow hits that end inside a block, at core's prefix-match unit (`cache_config.prefix_match_unit`). A hybrid model's state checkpoints sit on prompt-tail hash boundaries, which block-granular lookups almost never reach. |
| `num_workers`, `timeout_ms` | `4`, `30000` | Transfer threads per worker, and the transfer timeout. A synchronous wait that times out fails the step rather than reusing its blocks. |
| `key_namespace` | derived | Overrides the namespace derived from the model, revision, KV layout, cache groups, parallel topology and draft model. The pool can then hold KV from a different layout, so attention backends that require KV written by their own cache layout fall back as with other connectors. |

Use `kv_load_failure_policy: "recompute"` in `kv_transfer_config`, as in the
examples above. An object can be evicted between lookup and load; the default
`fail` policy fails the request instead of recomputing it.

After a reported load failure under `recompute`, that request bypasses external
lookup until it finishes, including if it is preempted. Local GPU prefix-cache
reuse and stores remain available. Other requests still look up the pool
normally; this does not invalidate shared objects or prevent eviction races.

With `kv_role: "kv_consumer"` the connector only restores and never stores.

## Scheduling hints

The connector exposes `get_known_num_matched_tokens` for cache-aware request
ordering. This optional hook reads the usable prefix length from a previous
normal lookup; it performs no lookup, allocation, pinning, or KV transfer.
An unqueried request returns `None`, while a completed miss returns its local
prefix length (zero when there is no local hit).

With `lookup_async`, a returned runtime reply remains unknown to this hook until
the normal scheduler path has reduced it across cache groups. This includes
hybrid attention/state layouts. Reading the hint does not consume the reply or
run that reduction. Hints are discarded after allocation, request completion,
or reset, and rejected if the request identity or token/hash context changes.
They are advisory: the ordinary lookup/load path remains authoritative.

## Limitations

- Pipeline parallelism is rejected.
- Stores are submitted once per step after the forward pass.

With KV events enabled, the scheduler verifies residency on every rank before
publishing a stored-object event. It periodically rechecks tracked objects
during engine steps to report removals. These checks do not delay the release
of GPU source blocks after a completed transfer. With events disabled, no
historical object identities are retained for event reporting.
