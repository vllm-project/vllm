# UMBPStoreConnector Usage Guide

`UMBPStoreConnector` offloads KV cache blocks to host DRAM managed by UMBP,
the unified memory buffer pool of [MORI](https://github.com/ROCm/mori). It
restores them when a later request shares a prefix that has left GPU memory.

## Requirements

- MORI built with UMBP (`BUILD_UMBP=ON`), importable as `mori`.
- Prefix caching enabled.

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

| Event | Behavior |
| --- | --- |
| Server not reachable at engine startup | Engine startup fails. |
| Server dies while engines run | Lookups report misses; loads and stores fail. With the `recompute` policy above, failed loads are recomputed. |
| Server stalls while engines run | Lookups past `lookup_timeout_ms` report misses. A load or store that outlives `timeout_ms` stays pending, with its blocks held, until the server answers; new loads and stores fail immediately meanwhile. A synchronous wait on a stalled transfer raises. Shutdown does not wait on a stalled server. |
| Server restarted at the same address | Engines attached before the restart lose their GPU registrations; restart them to resume offloading. |
| Engine restarts | Objects remain in the server and are restored by the new engine. |
| `POST /reset_prefix_cache?reset_external=true` | Clears the whole server pool, for every attached engine. |

## Shared options

Set these options in `kv_connector_extra_config`:

| Option | Default | Meaning |
| --- | --- | --- |
| `load_async` | `true` | Load in the background while the request waits. Models with Mamba-style or sparse-attention indexer layers always load asynchronously, since those layers read restored state before a synchronous load could have landed. |
| `lookup_async` | `false` | Look up the pool off the scheduler thread; the request waits until the lookup completes. Whether the pool still holds a local prefix hit is looked up together with it. A hit whose answer is not back when the request is scheduled is stored whole. With `false`, the residency of every prefix hit admitted in a step is checked in one lookup on the scheduler thread. |
| `kv_event_max_objects` | `65536` | Maximum objects tracked for KV events. When full, new stored-object notifications are suppressed until tracked objects leave the pool. Storage and lookup continue normally. |
| `enable_lookup` | `true` | Restore from the pool, and store a prefix hit only where the pool no longer holds it. With `false` the connector never queries the pool: it only stores, and stores every block. |
| `save_decode_cache` | `false` | Also store blocks produced by decoding. Does not apply with `lazy_offload`. |
| `lazy_offload` | `false` | Store reusable blocks selected from the GPU free queue instead of storing them eagerly after each forward step. The scan runs when that queue changes, and blocks already known to be in the pool are not looked up again until a later recheck. Lazy stores follow the GPU prefix cache, so they include blocks produced by decoding. A lookup that cannot reach the pool, or a failed lazy store, backs off instead of storing the window again. |
| `lazy_offload_max_blocks` | derived | Maximum number of free-queue blocks examined by each lazy scan. |
| `rebuild_sliding_window` | `false` | For models with SWA bounded replay (DeepSeek-V4 on ROCm), store only the compressed KV and rebuild the sliding-window state by recomputing the hit's last window. The rebuilt window state is approximate. With `false` every cache group is stored. |
| `enable_partial_hash_hits` | `false`; `true` for Mamba hybrid models whose prefix-match unit is finer than the scheduler block | Allow hits that end inside a block, at core's prefix-match unit (`cache_config.prefix_match_unit`). A hybrid model's state checkpoints sit on prompt-tail hash boundaries, which block-granular lookups almost never reach. |
| `num_workers`, `timeout_ms` | `4`, `30000` | Transfer threads per worker, and the transfer timeout. A synchronous wait that times out fails the step rather than reusing its blocks. |
| `key_namespace` | derived | Overrides the namespace derived from the model, revision, KV layout, cache groups, parallel topology and draft model. The pool can then hold KV from a different layout, so attention backends that require KV written by their own cache layout fall back as with other connectors. |

Use `kv_load_failure_policy: "recompute"` in `kv_transfer_config`, as in the
examples above. An object can be evicted between lookup and load; the default
`fail` policy fails the request instead of recomputing it.

With `kv_role: "kv_consumer"` the connector only restores and never stores.

## DeepSeek-V4 on ROCm

By default DeepSeek-V4 stores every cache group, including the sliding-window
cache and the compressor states, and restores them exactly.

With `"rebuild_sliding_window": true` it stores only the compressed KV (the C4
and C128 latents and the C4 indexer). The sliding-window cache and the
compressor states, which would otherwise be thousands of tiny objects per
request, stay out of prefix caching: after a hit the scheduler recomputes the
hit's last `sliding_window` tokens (SWA bounded replay), which rebuilds them.
This also applies to GPU prefix-cache hits while the connector is configured.
Replayed tokens attend to the sliding window only from the replay start, so
their rebuilt window KV is an approximation; the compressed and sparse top-k
context stays exact. An exact rebuild on DeepSeek-V4 would need about
`sliding_window * num_layers` replayed tokens. Startup logs
`DeepSeek-V4 SWA bounded replay: enabled`, or `disabled (...)` with the reason.

DSpark speculative decoding (`"method": "dspark"`) works with the replay: its
draft layers derive their window KV from the target's hidden states, so the
recomputed window rebuilds the draft's cache too.

## Monitor UMBP transfers

The Python and Rust frontends expose these Prometheus counters at `/metrics`
for both embedded and standalone deployments. Each series has `model_name`,
`engine` and `operation` (`load` or `store`) labels. An operation first
appears when the connector reports statistics for it.

| Counter | What it counts |
| --- | --- |
| `vllm:umbp_transfer_submitted_total` | Objects submitted to the connector |
| `vllm:umbp_transfer_completed_total` | Objects transferred successfully |
| `vllm:umbp_transfer_failed_total` | Objects the connector reported as failed |
| `vllm:umbp_transfer_bytes_total` | Bytes in successfully completed transfer ranges |

A request can transfer multiple objects. In standalone mode, a load can
remain pending past its deadline while it still owns its buffers. During
that time, the connector can reject a new load before it reaches storage.
The rejected objects count as submitted and failed. The earlier load can
still succeed.

With `MultiConnector`, the engine combines statistics from all
`UMBPStoreConnector` children. The counters cannot identify which child
reported a failure.

To find engines with an increase in failed loads over five minutes, use
this PromQL query in Prometheus or Grafana.

```promql
increase(vllm:umbp_transfer_failed_total{operation="load"}[5m]) > 0
```

An empty result can also mean there are fewer than two samples in the
window. If the first sample already includes a failure and the counter
stays flat, the query misses that failure. Inspect the raw counter to
distinguish a missing series from a reported zero.

To see rates and raw counters together, import the
[UMBP transfers dashboard](https://github.com/vllm-project/vllm/blob/main/examples/observability/dashboards/grafana/umbp_transfers.json)
in Grafana. If you set `PROMETHEUS_MULTIPROC_DIR` yourself, use a fresh
directory for each independent server run. Reusing the directory can
expose failures from a previous run before the first transfer.

## Limitations

- Pipeline parallelism is supported in `standalone` mode when every stage
  holds layers of every prefix-cacheable, transferable cache group. Other modes
  and a stage missing a required group are rejected at startup. With an automatic
  `key_namespace`, workers combine all stages' layout fingerprints into one
  namespace; keys also include the pipeline rank. On multiple nodes the
  scheduler queries its local UMBP server, so objects stored only on a remote
  stage's server cannot produce a complete prefix hit; workers log a warning at
  startup when the stages span nodes.
- Stores are submitted once per step after the forward pass.

With KV events enabled, the scheduler verifies residency on every rank before
publishing a stored-object event. It periodically rechecks tracked objects
during engine steps to report removals. These checks do not delay the release
of GPU source blocks after a completed transfer. With events disabled, no
historical object identities are retained for event reporting.

## Monokernel compatibility

On ROCm, `UMBPStoreConnector` supports MiniMax M3 and M3.1-Flash
monokernels in both embedded and standalone modes because it restores
canonical KV blocks produced with the same cache layout.

Connectors that do not declare `only_restores_canonical_kv` remain
unsupported. A `MultiConnector` qualifies only when every child
declares this capability.

When using UMBP with monokernels, keep prefix caching and asynchronous
loading enabled. The hybrid KV cache manager requirements depend on
the monokernel execution path:

- **MiniMax M3:** Keep the hybrid KV cache manager enabled so attention
  and indexer state are restored together.
- **MiniMax M3.1-Flash:** Disable the hybrid KV cache manager
  (`--disable-hybrid-kv-cache-manager`) because whole-layer decode
  requires matching attention and indexer block IDs.

All other monokernel deployment requirements still apply.
See the monokernel documentation for supported checkpoints,
quantization, execution modes, and kernel selection.

## Model notes

### Qwen3.8-Flash-Next

`Qwen/Qwen3.8-Flash-Next-FP8` is validated with `UMBPStoreConnector` on ROCm
(4x MI350X, TP4) in embedded and standalone modes, with the default KV cache
dtype. Octave KV cache dtypes and MTP speculative decoding are not validated.

Like other hybrid models, its recurrent state is checkpointed on block
boundaries when prefix caching is enabled, so a prefix is reused in whole
blocks: 832 tokens in the validated configuration (see the
`Setting attention block size` startup log). With default options, a prompt
shorter than one block is not restored, and the tokens after a prompt's last
full block are recomputed.
