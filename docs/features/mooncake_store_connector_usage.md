# MooncakeStoreConnector Usage Guide

MooncakeStoreConnector is a KV cache connector that uses [MooncakeDistributedStore](https://github.com/kvcache-ai/Mooncake) as a shared KV cache pool. Unlike `MooncakeConnector` which does direct point-to-point KV transfer between prefiller and decoder, MooncakeStoreConnector enables KV cache offloading to an external distributed store, supporting:

- **CPU/disk offloading**: Extend effective KV cache capacity by offloading to CPU memory or disk via Mooncake's transfer engine.
- **Prefix caching across instances**: Hash-based deduplication allows multiple vLLM instances to share cached KV blocks through the store.
- **Single-node and multi-node deployment**: Works both as a standalone KV cache extension and in disaggregated prefill-decode setups.
- **EGM shared KV cache**: Opt in to an external Extended GPU Memory provider over NVLink; see [Standalone EGM over NVLink](#standalone-egm-over-nvlink).

## Prerequisites

### Install Mooncake

Install mooncake through pip:

```bash
uv pip install mooncake-transfer-engine
```

Refer to the [Mooncake official repository](https://github.com/kvcache-ai/Mooncake) for more installation instructions and building from source.

### Start the Mooncake Master Server

The Mooncake master manages metadata and coordinates the distributed store. Start it before launching vLLM:

```bash
mooncake_master --port 50051
```

Default ports:

- RPC: 50051

Multiple vLLM instances can share the same master server.

### Configure Mooncake

Create a JSON configuration file (e.g., `mooncake_config.json`):

```json
{
  "mode": "embedded",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "127.0.0.1:50051",
  "global_segment_size": "80GB",
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "",
  "enable_offload": false
}
```

- `mode`: Topology selection. `"embedded"` (default, PR-40900 baseline) has each
  vLLM rank contribute `global_segment_size` to the pool in-process.
  `"standalone-store"` makes ranks pure requesters — an external
  Store provider owns the memory pool and (optionally) the SSD tier.
- `protocol`: Use `"rdma"` for best performance. `"tcp"` works as a fallback.
  `"nvlink"` is used by the opt-in [EGM deployment](#standalone-egm-over-nvlink).
- `device_name_per_gpu`: Optional list of RDMA device names indexed by
  physical GPU ID, such as `["rdma0", "rdma1", ...]`. Each rank's store client
  uses only its own GPU's entry, which may list several devices separated by
  commas. Set it instead of `device_name` to give each GPU its local NIC.
- `global_segment_size`: CPU memory contributed to the distributed pool (per
  GPU). Must be `> 0` in `embedded` mode and `0` in `standalone-store` mode.
- `local_buffer_size`: Private buffer for this node's own operations (per GPU).
  Must be greater than zero in the vLLM config. The default is 4 GiB.
- `enable_offload`: When `true`, vLLM allocates a DirectIO staging buffer so
  large prefills do not exceed the owner's SSD-write budget. Set this together
  with the matching `--enable_offload=true` flag on `mooncake_master` and on
  the external `mooncake_client` (if any).
- `tenant_id`: Optional Mooncake tenant namespace. Producers and consumers
  that should share store data must use the same tenant id. Default:
  `"default"`.

Set the config path via environment variable:

```bash
export MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json
```

Optionally override individual JSON settings at launch:

```bash
export MOONCAKE_MASTER=10.0.0.1:50051
export MOONCAKE_GLOBAL_SEGMENT_SIZE=80GB
```

- `MOONCAKE_MASTER` overrides `master_server_address`.
- `MOONCAKE_GLOBAL_SEGMENT_SIZE` overrides `global_segment_size`. It accepts bytes
  (for example, `8589934592`) or `B`, `KB`, `MB`, and `GB` units, using powers of 1024.
  The effective value must remain positive in `embedded` mode and zero in
  `standalone-store` mode.

When an override is unset, the JSON value or its existing default is used. These
settings are read when loading the configuration. They also apply to the Store
client used by `ECMooncakeConnector` with
[`cross_encoder_cache`](disagg_encoder.md#cross-encoder-output-reuse) enabled.

## Usage

### Single-Node KV Cache Offloading

Use MooncakeStoreConnector to offload KV cache to CPU memory, extending the effective cache size:

```bash
MOONCAKE_CONFIG_PATH=mooncake_config.json \
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
```

### Disaggregated Prefill-Decode (XpYd)

In disaggregated prefill-decode mode, use `MultiConnector` to combine `MooncakeConnector` (point-to-point KV transfer) with `MooncakeStoreConnector` (shared KV cache pool). This enables both direct P2P transfer between prefiller and decoder, and cross-instance prefix cache sharing via the distributed store.
**Prefiller Node:**

```bash
MOONCAKE_CONFIG_PATH=mooncake_config.json \
VLLM_MOONCAKE_BOOTSTRAP_PORT=50052 \
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --port 8100 \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnector",
                    "kv_role": "kv_producer"
                },
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "reuse_pd_transfer_engine": true
                    }
                }
            ]
        }
    }'
```

**Decoder Node:**

```bash
MOONCAKE_CONFIG_PATH=mooncake_config.json \
VLLM_MOONCAKE_BOOTSTRAP_PORT=50053 \
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --port 8200 \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnector",
                    "kv_role": "kv_consumer"
                },
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "reuse_pd_transfer_engine": true
                    }
                }
            ]
        }
    }'
```

`reuse_pd_transfer_engine` makes the store share the TransferEngine that
`MooncakeConnector` initialized in the same worker, so each worker runs one
engine instead of two. `MooncakeConnector` must be listed first. The shared
engine keeps the PD connector's settings; the store JSON's `metadata_server`,
`protocol` and `device_name` are ignored, and the store registers no KV
buffers. Sleep mode is governed by `MooncakeConnector`'s checks. Leave
`MOONCAKE_GLOBAL_SEGMENT_SIZE` unset so only the store config mounts the CPU
segment.

To also offload newly completed decode KV blocks, add the following extra
configuration to the decoder's `MooncakeStoreConnector` entry.

When decode processing starts, the consumer checks the block-aligned prompt
prefix and fills any blocks missing from the Store. Subsequent saves append
newly completed decode blocks. This keeps a complete, reusable prefix in the
Store. It also covers prompt KV delivered directly by `MooncakeConnector`.

```json
{
    "kv_connector_extra_config": {
        "reuse_pd_transfer_engine": true,
        "save_decode_cache": true
    }
}
```

#### Sharing one Store across multiple Prefill TP sizes

Heterogeneous-TP sharing normally uses a fixed `store_tp_size`. When several
prefillers use different TP sizes, opt in to a common Store TP derived from
their least common multiple:

```json
{
    "kv_connector_extra_config": {
        "enable_store_tp_lcm": true,
        "prefill_tp_sizes": [4, 2]
    }
}
```

Every prefiller and decoder that shares these entries must use the same list.
The example selects Store TP 4: a TP4 endpoint maps each rank to one Store
shard, while TP2 endpoints map each rank to two Store shards. Runtime TP sizes
remain unchanged. A decoder configured with `"save_decode_cache": true` uses
the same Store TP for decode KV from every prefiller.

The list may contain positive integer TP sizes. Sharing requires a Store TP that
is at least the local TP and divisible by it. LBHNC, LBNHC, BLHNC, BLNHC, LHBNC,
and BHLNC local KV cache layouts are supported. The connector normalizes the
four head-major layouts to one Store value order and the two token-major
layouts to another. Physical layouts with the same value order can share
entries.

In hybrid models, local Attention block sizes can vary with TP size. Shared
Store chunks have the same size on every endpoint; a local block can contain
several chunks. Hybrid sharing requires the same explicit `--prefix-match-unit`
on every endpoint, which also sets the default Attention Store chunk size.
A larger `store_chunk_size` can reduce Store object and metadata overhead:

```json
{
    "kv_connector_extra_config": {
        "store_tp_size": 8,
        "store_chunk_size": 512
    }
}
```

The configured size applies to Attention Store objects. It must be a multiple
of `prefix_match_unit`, divide every local Attention page, and align with each
layer's stored states. Sharing endpoints must use the same Store chunk size.

Mamba and GDN entries contain complete state snapshots. Both `DS` and `SD`
convolution state layouts are supported; sharing endpoints use the same layout.
Incremental offloads save intervals aligned across all participating cache
groups. Partial-tail checkpoints use the core's state-block handoff and matching
Attention KV. Store jobs hold their source blocks until all workers finish.

Lookup reports a reusable prefix only when every required cache group is
present. For each Attention page, this includes every Store chunk covering its
reusable tokens, across all Store shards.

Attention groups are planned from their per-layer cache specs, including groups
that pack layers with different layouts. The Store TP and global head-slot count
must divide one another; MQA and replicated GQA use the smaller head-slot count
as the physical Store shard count. `MambaSpec` state segments map in complete
state units; a replicated local unit can serve multiple Store shards. All
endpoints use the same Store TP, and the same PP size unless `store_pp_size` is set;
PCP, DCP, and cross-layer blocks remain rank-local. Each group namespace records its Store value format and
normalized value schema. Incompatible configurations use an isolated rank-local
namespace.

Cache groups marked `prefix_cacheable=False` are excluded from shared-layout
validation, Store transfers, and prefix lookup. Unsupported layouts in participating
groups use the rank-local fallback.

Backends must pass `KVCacheViews` to preserve the memory registration ranges
in `KVCacheMemory.registration_tensors`. Converting the views to a plain
dictionary drops this metadata.

For backends that return multiple tensors per layer,
use rank-local Store with the same component order and layout on all ranks.
Leave `store_tp_size` unset and `enable_store_tp_lcm` disabled. Use a distinct
`cache_prefix` for deployments with incompatible layouts.

When `enable_store_tp_lcm` is absent or false, `prefill_tp_sizes` has no effect.

#### Sharing MLA cache across PCP and DCP layouts

With DCP enabled (`DCP > 1`), MLA endpoints can share Store entries across
different TP/PCP layouts when DCP and the stored cache layout match. For example,
prefill TP1/PCP8/DCP8
and decode TP8/PCP1/DCP8 use the same full-MLA key for each DCP shard.
DCP groups are formed in TP/PCP chunk order, then sorted by global rank.
Store keys use the resulting DCP group rank, matching the KV-cache shard.

Full MLA is keyed by its DCP shard. Replicated MLA groups, such as a
non-DCP-sharded sliding window, share one key across ranks. Ranks holding
identical bytes stripe writes by chunk, including boundary chunks, rather
than writing duplicate copies of the same Store object.

Sharing requires the same model, cache prefix, layer grouping, physical
cache layout, value schema, and allocation policy. Sharded groups also require
matching DCP size and `cp_kv_cache_interleave_size`; sliding-window policies
must agree on their window and retained-token settings. Configure the same
`cache_prefix` on every sharing endpoint. A different `store_tp_size` fallback
does not change these MLA keys when DCP is enabled.

Hybrid PCP is supported for full MLA and replicated sliding-window MLA.
Other hybrid cache kinds remain unsupported with PCP greater than one.

#### Sharing one Store across PP sizes

Keys name the global layer range of the KV each object holds
(`@layers:<start>-<end>`). By default, each PP stage stores one object per
block holding its own layers, so instances with different PP sizes or layer
partitions use different keys and do not reuse each other's entries.

To share entries, set `store_pp_size` to split the model's layers into the
layer ranges that Store objects hold. Every instance then stores one object per
layer range:

```json
{
    "kv_connector_extra_config": {
        "store_pp_size": 4
    }
}
```

An integer splits the layers like the default partition of that PP size. A
list gives the layer count of each range, for example `[38, 42]` for an
80-layer model whose PP = 2 instances run with
`VLLM_PP_LAYER_PARTITION=38,42`.

Set the same `store_pp_size` on every instance. Every PP stage boundary of an
instance must be a layer range boundary; an instance with another boundary
fails to start. For example, with `"store_pp_size": 4`, PP = 1, 2 and 4
instances of an 80-layer model share the Store. Default partitions of a model
whose layer count is not divisible by the PP sizes may not align: for 61
layers, PP = 2 splits at layer 31 and PP = 4 at layers 15, 30 and 46. Align
them with `VLLM_PP_LAYER_PARTITION=16,15,15,15` for PP = 4 and
`"store_pp_size": [16, 15, 15, 15]`.

A stage stores one object per layer range it holds: with `"store_pp_size": 4`,
a PP = 1 instance stores 4 objects per block, a PP = 2 stage 2, and a PP = 4
stage 1. Each object adds one Store operation per block to saves, loads, and
lookups, so use the fewest layer ranges that every instance aligns with. The
connector logs the number of objects it writes per block at startup.

`store_pp_size` supports the following configurations:

- Without Store TP sharing, it works with hybrid models. Each KV cache group
  stores one object per layer range that contains some of its layers.
- With Store TP sharing, it requires a single KV cache group whose attention
  layers all have the same KV cache spec. Instances can then differ in both TP
  and PP size, for example PP = 2, TP = 1 and PP = 1, TP = 2 with
  `"store_tp_size": 2`.

`store_pp_size` does not support Falcon-H1: an instance that stores more than
one object per block fails to start.

The connector logs a warning and ignores `store_pp_size` when Store TP sharing
is used with several KV cache groups, Mamba layers, or attention layers with
different KV cache specs.

An instance that ignores `store_pp_size` uses the default keys.

**Proxy:**

A disaggregation proxy routes requests between prefiller and decoder nodes.
When `MooncakeConnector` is also used for direct P2P transfer, refer to its
[usage guide](mooncake_connector_usage.md) for proxy setup details.

### Disk Offloading

Disk offloading is most commonly run in `standalone-store` mode: an external
`mooncake_client` process owns the CPU pool and the SSD tier, and each vLLM
rank is a pure requester. This avoids per-rank duplication of the SSD pool
and keeps DirectIO budget tracking on a single process.

Three things need to be aligned for end-to-end disk offloading:

1. **`mooncake_master`** is started with `--enable_offload=true`.
2. **`mooncake_client`** (the owner) is started with `--enable_offload=true`
   plus an SSD path via `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH`.
3. **vLLM-side** sets `"enable_offload": true` in the JSON config file (this is
   read by the connector and is **not** an environment variable).

Example `mooncake_config.json` for the vLLM side:

```json
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "127.0.0.1:50051",
  "global_segment_size": 0,
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "mlx5_0",
  "enable_offload": true
}
```

Steer this rank to the local owner segment with:

```bash
export MOONCAKE_PREFERRED_SEGMENT=127.0.0.1:50053
```

The owner's SSD directory, on-disk eviction policy, and the DirectIO staging
buffer size are controlled on the `mooncake_client` side via the standard
Mooncake environment variables (`MOONCAKE_OFFLOAD_FILE_STORAGE_PATH`,
`MOONCAKE_BUCKET_EVICTION_POLICY`, `MOONCAKE_USE_URING`,
`MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES`,
`MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES`, etc.). Those are independent of
the vLLM JSON config.

To free the pool's host memory while the engine sleeps, stop the external
`mooncake_client`; see
[Sleep Mode](sleep_mode.md#free-a-kv-connectors-host-memory).

### Tenant Isolation

Set `tenant_id` in the Mooncake JSON config when different vLLM deployments should use separate Mooncake tenant namespaces:

```json
{
  "mode": "embedded",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "127.0.0.1:50051",
  "global_segment_size": "80GB",
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "",
  "enable_offload": false,
  "tenant_id": "tenant-a"
}
```

Strict isolation requires a Mooncake master started with `--enable_multi_tenants=true` and a tenant quota policy that registers each tenant. Non-default `tenant_id` also requires a Mooncake version whose `MooncakeDistributedStore.setup()` accepts the `tenant_id` parameter. In `standalone-store` mode, start the external `mooncake_client` with the matching tenant id because that process owns the real store client.

## Environment Variables

| Variable | Description | Default |
| --- | --- | --- |
| `MOONCAKE_CONFIG_PATH` | Path to Mooncake JSON config file | (required) |
| `MOONCAKE_MASTER` | Override `master_server_address` in the JSON config | JSON value; empty string if absent |
| `MOONCAKE_GLOBAL_SEGMENT_SIZE` | Override `global_segment_size` in the JSON config; accepts bytes or `B`, `KB`, `MB`, `GB` units | JSON value; 4 GiB if absent |
| `VLLM_MOONCAKE_BOOTSTRAP_PORT` | Bootstrap port for MooncakeConnector P2P transfer (disagg mode only) | 8998 |
| `MOONCAKE_PREFERRED_SEGMENT` | Pin this rank's replicas to a specific owner segment (`host:port`); used in `standalone-store` mode | — |
| `MOONCAKE_REQUESTER_LOCAL_HOSTNAME` | Override the hostname the vLLM rank registers with Mooncake as a requester. Defaults to the rank's resolved IP. | — |
| `VLLM_MOONCAKE_STORE_TIER_LOG` | When `1`, logs a per-batch tier summary (memory vs disk hits) for observability | disabled |
| `VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO` | Fraction of the owner's DirectIO staging buffer that the requester will fill in a single `batch_get_into_multi_buffers` call. Lower → more conservative pre-split, more round trips. | 0.9 |

## KV Transfer Config

### Per-request offload limit

Set `kv_transfer_params.max_offload_tokens` to the integer `0` to disable all
Mooncake writes for that request, including prefill, decode, and finish-time
checkpoint saves. Store lookups and loads remain enabled.

```json
{
  "kv_transfer_params": {"max_offload_tokens": 0}
}
```

Positive integers cap writes at that token offset. For example,
`max_offload_tokens=100` stores only complete blocks and checkpoints within the
first 100 tokens. Partial-tail attention proofs must also fit within the cap.
Omit the option or set it to `null` for no cap. Invalid values, including
booleans, negatives, strings, and floats, are ignored with a warning.

### KV Role Options

- **kv_producer**: For instances that store KV caches to the pool.
- **kv_consumer**: For instances that load KV caches from the pool.
- **kv_both**: The instance both stores and loads KV caches. Use this for single-node CPU offloading or prefiller instances.

### Lookup timeout and circuit breaker

Prefix lookups (blocking, async, and arrival-time prefetch) wait at most
`lookup_timeout_s` (see below), including time queued on the lookup executor.
A timeout or lookup error returns a cache miss so the request computes locally.
Only lookups that reached the store count as failures; lookups that expire
while queued behind others do not. After 3 consecutive failures, lookups are
skipped for 30 seconds. After the cooldown, a single probe lookup either closes
the breaker or reopens it.

This bounds the scheduler's wait for prefix lookup. It does not cancel a master
RPC already running inside the worker or apply to KV loads and saves. Store
reset waits at most 60 seconds.

### kv_connector_extra_config

- `load_async` (bool): Enable asynchronous loading for better compute-I/O overlap. Default: `true`.
- `lookup_async` (bool): Run the external prefix-cache lookup on a background thread without waiting for its result. With a positive `lookup_prefetch_limit`, lookup starts as soon as the request is added to the scheduler, so it overlaps the time the request waits in the queue. GPU KV allocation and loading still happen through the scheduler. Default: `false`.
- `lookup_prefetch_limit` (int): Maximum number of arrival-time lookups in flight. Beyond it, a request is looked up when the scheduler first reaches it; scheduler lookups are not capped. Set to a positive value to enable arrival-time lookup. Default: `0` (disabled).
- `lookup_prefetch_ttl_s` (float): Maximum age of a completed async lookup result, measured from when its RPC returned. Older results are looked up again, as are lookups whose token/hash range changed. Pending lookups use the separate lookup timeout above. Default: `2.0` seconds.
- `lookup_timeout_s` (float): Maximum wait for a prefix lookup, including executor queue time. Default: `1.0` seconds.
- `lookup_rpc_port` (int): Custom port for the ZMQ lookup RPC socket. Default: `0`.
- `custom_mem_pool` (str): Optional Mooncake allocator for the GPU KV cache.
  `"NVLINK"` is used in the [EGM deployment example](#standalone-egm-over-nvlink);
  `"BAREX"` selects the BAR-exposed allocator. Unset by default. Both are
  incompatible with sleep mode and the CuMem allocator.
- `cache_prefix` (str): Namespace prepended to every store key. Different prefixes isolate cached blocks, even for identical prompts. Set to `"auto"` to derive a deployment fingerprint automatically (see below). Other strings remain literal custom prefixes. Default: `""` (no prefix; existing key format).
- `save_decode_cache` (bool): Enable offloading decode tokens' KV cache. A `kv_consumer` does not save during prefill; when decode starts, it fills any missing block-aligned prompt prefix before appending completed decode blocks. Default: `false`.
- `store_tp_size` (int): Common Store TP for divisible heterogeneous-TP
  sharing. See [Sharing one Store across multiple Prefill TP sizes](#sharing-one-store-across-multiple-prefill-tp-sizes).
- `store_pp_size` (int | list[int]): Layer ranges of Store objects for sharing
  one Store across PP sizes, as a PP size or per-range layer counts. See
  [Sharing one Store across PP sizes](#sharing-one-store-across-pp-sizes). Unset by default.

#### Automatic cache prefix

Set `"cache_prefix": "auto"` in `kv_connector_extra_config` to derive the prefix
from the deployment identity: `VLLM_IMAGE_TAG` (or `VLLM_BUILD_COMMIT`), the
model configuration (path, revision, dtype, quantization) and the KV cache
configuration (e.g. KV dtype, block size). Changing any of these isolates new
blocks from previously cached ones; identically configured replicas share the
prefix. Official release images set both build identity variables; custom builds
must pass `--build-arg VLLM_IMAGE_TAG=<immutable-tag>`, otherwise startup fails.
Environment flags and weight files are not hashed: use a custom prefix if they
change while the image and model configuration stay the same.

LBHNC/HND is strongly recommended for TP-sharded Store when supported. LBNHC/NHD
creates many transfer segments and may significantly reduce PUT/GET performance.

For example, with prefill TP 4, decode TP 2, and eight KV heads, set
`store_tp_size` to 4 on both instances. Each decode rank reads and writes two
of the four Store shards.

MQA with one total KV head uses one physical Store shard. For prefill TP 4 and
decode TP 2, every rank uses the same shard key. Prefill replicas stripe block
PUTs so each object is stored once, while both decode ranks GET every block into
their local KV replica.

Tensor-parallel collectives and low-precision arithmetic are not bitwise
invariant across TP sizes, so heterogeneous-TP reuse does not guarantee the
same greedy output as recomputing the prefix at the decode TP size.

## Standalone EGM over NVLink

Extended GPU Memory (EGM) lets a separate Mooncake provider contribute
Grace host memory to a shared KV Store over the NVLink fabric. This recipe
combines that provider with the existing `MooncakeStoreConnector` and NVLink
allocator. vLLM saves and loads KV blocks through the Store; attention still
uses the local GPU KV cache. Only the provider opts into EGM pool ownership.

This recipe uses a provider on one OS node and vLLM requesters on another node
in the same supported NVLink fabric and IMEX domain. A same-node run does not
validate the cross-node EGM path.

### Requirements and scope

- Use EGM-capable hardware, such as a supported GB200/GB300 NVLink deployment,
  with working CUDA fabric-handle import/export and IMEX on both nodes. Follow
  Mooncake's [NVLink prerequisites](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/getting_started/supported-protocols.md)
  and your platform's IMEX setup instructions before starting the Store.
- Install a Mooncake SDK built with Store support, `USE_CUDA=ON` and
  `USE_MNNVL=ON`, including the
  [EGM Store API](https://github.com/kvcache-ai/Mooncake/blob/8c19b728/docs/source/api-reference/python/mooncake-store.md)
  and `NVLinkAllocator`. Follow Mooncake's
  [build instructions](https://github.com/kvcache-ai/Mooncake/blob/8c19b728/docs/source/getting_started/build.md);
  installing an arbitrary wheel does not establish EGM support.
- This recipe uses Mooncake's classic C++ backend and manual NVLink transport
  selection. In every provider and requester shell, set:

    ```bash
    export MOONCAKE_STORE_BACKEND=cpp
    export MC_MS_AUTO_DISC=0
    export PYTHONHASHSEED=0
    unset MC_USE_TENT MC_USE_TEV1 MC_USE_NVLINK_IPC
    ```

- Keep `enable_offload: false` for this memory-only example. SSD/DFS tiering,
  cross-encoder caching and embedded EGM ownership inside vLLM are outside its
  scope. The example selects the existing `custom_mem_pool: "NVLINK"` option
  for GPU KV allocation; that option is incompatible with sleep mode and the
  CuMem allocator.
- Use the same model revision, tokenizer, dtype, cache layout, block size,
  hash algorithm, tensor-parallel configuration, tenant and `cache_prefix` on
  the instances sharing KV. Start with a dense model and TP=1. Validate other
  model and parallelism combinations separately.

### Start the external provider

On the provider node, start the Mooncake master as described above. Use its
reachable address, rather than loopback, in both nodes' configuration. For
example, replace `192.0.2.10` with the provider node's address:

Use a dedicated master containing only this EGM provider for the validation
below.

```bash
export PROVIDER_IP=192.0.2.10
CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
    examples/disaggregated/mooncake_store/egm_provider.py \
    --hostname "${PROVIDER_IP}" \
    --master "${PROVIDER_IP}:50051" \
    --size-gib 64 \
    --numa-nodes auto
```

The [provider example](../../examples/disaggregated/mooncake_store/egm_provider.py)
owns the EGM allocation and stays alive until SIGINT or SIGTERM. Its dictionary
`setup()` explicitly enables `enable_egm_store_pool`, contributes nonzero
`global_segment_size`, and selects `egm_numa_nodes="auto"`. The example uses
`local_buffer_size=0` because this storage-only provider does not need an SDK
client staging buffer. The separate requester retains its own local buffer.
Adjust `--size-gib` to the host-memory budget. It prints
`EGM provider ready` only after successful setup; this confirms initialization,
not successful transfers from a remote requester.

### Configure and start the requesters

On the requester node, create `mooncake_egm_requester.json`:

```json
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "192.0.2.10:50051",
  "global_segment_size": 0,
  "local_buffer_size": "4GB",
  "protocol": "nvlink",
  "device_name": "",
  "enable_offload": false
}
```

Replace the master address and export the file path in each requester shell:

```bash
export MOONCAKE_CONFIG_PATH="${PWD}/mooncake_egm_requester.json"
```

The requester uses the existing positional Store `setup()` API. Do not put
`enable_egm_store_pool` or `egm_numa_nodes` in the vLLM JSON: only the external
provider owns and configures EGM capacity. Keep the requester's ordinary
positive `local_buffer_size`: vLLM requires it, and it is independent of the
provider's EGM capacity and the GPU KV cache. The existing default is 4 GiB per
rank. Retaining this SDK client buffer does not add CPU staging to the
connector's registered GPU multi-buffer transfers to memory replicas.

Start instance A on requester GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-0.5B-Instruct \
    --port 8100 --max-model-len 4096 --enforce-eager \
    --enable-prompt-tokens-details \
    --kv-transfer-config '{
      "kv_connector": "MooncakeStoreConnector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "custom_mem_pool": "NVLINK",
        "cache_prefix": "egm-demo",
        "lookup_rpc_port": 51001
      }
    }'
```

Start instance B in another shell with the same command and environment,
changing `CUDA_VISIBLE_DEVICES` to `1`, `--port` to `8200`, and
`lookup_rpc_port` to `51002`. The lookup value distinguishes their local IPC
sockets; it must differ for instances on the same host. Keep `cache_prefix`
identical. Use an unused prefix for each validation run and do not send requests
to B before the sharing check.

### Verify cross-instance reuse and shut down

Keep the provider alive throughout this check. With `jq` installed, create a
prompt longer than one KV block and submit it to A:

```bash
jq -n '{
  model: "Qwen/Qwen2.5-0.5B-Instruct",
  prompt: (("Reusable EGM prefix. " * 256) + "Summarize the prefix."),
  temperature: 0,
  max_tokens: 32,
  logprobs: 1,
  return_token_ids: true
}' > egm-request.json
curl --fail-with-body http://127.0.0.1:8100/v1/completions \
    -H 'Content-Type: application/json' \
    --data-binary @egm-request.json > egm-a.json
curl --fail http://127.0.0.1:8100/metrics > egm-a-metrics.txt
```

Before using B, inspect A's metrics or connector logs for completed
`save_put` operations with `status="ok"`, positive transferred bytes and no
failed keys. Saves are asynchronous; an HTTP response alone does not confirm
the Store PUT has finished. Recheck metrics until those operations finish.
Then send the identical request as B's **first** request:

```bash
curl --fail-with-body http://127.0.0.1:8200/v1/completions \
    -H 'Content-Type: application/json' \
    --data-binary @egm-request.json > egm-b.json
curl --fail http://127.0.0.1:8200/metrics > egm-b-metrics.txt
jq '{usage, token_ids: .choices[0].token_ids}' egm-a.json egm-b.json
```

Require successful `load_get` operations on B as well as positive
`usage.prompt_tokens_details.cached_tokens`. The relevant metrics are
`vllm:mooncake_store_operation_bytes_total` and
`vllm:mooncake_store_operation_failed_keys_total`, labelled by `operation` and
`status`. A fresh B has no local prefix to reuse. Confirm that the provider is
on the other OS node and that SDK logs select NVLink; cache hits alone do not
identify the transport. Compare generated token IDs and log probabilities with
an otherwise identical cold run. Prefix reuse can change floating-point
rounding, so investigate output differences with the existing vLLM correctness
checks rather than treating every greedy-token difference as data corruption.

These steps describe a validation procedure, not hardware or throughput
results. Record the vLLM and Mooncake revisions, hardware, CUDA/driver/IMEX
configuration, output comparisons and PUT/GET evidence for the deployed setup.

For ordinary shutdown, stop sending requests, let outstanding requests and
Store transfers finish, and stop both vLLM instances before stopping the
provider. Send SIGINT or SIGTERM to the provider only after the requesters have
exited. The example calls Store `close()` once on exit and reports a nonzero
return as a cleanup error. Close is terminal: do not retry it on the same
handle after an error. Successful close releases the EGM pool; failed cleanup
requires a process restart. Restarting creates a new pool and requires cold
prefill. This example does not implement eviction-safe provider removal,
restart recovery or forced teardown during transfers.

## Notes

### Reproducible Block Hashes Across Processes

The `MooncakeStoreConnector` relies on consistent block hashes across all vLLM processes sharing the distributed store. Block hashes chain from `NONE_HASH`, which is derived from a fixed default seed, so identical prompts produce identical block hashes across processes by default — enabling cross-process prefix cache hits without extra configuration.

The exception is the non-cryptographic `xxhash`/`xxhash_cbor` values of `--prefix-caching-hash-algo`, which seed `NONE_HASH` randomly per process; sharing a store with those requires `PYTHONHASHSEED`.

To use a custom shared seed, set the same `PYTHONHASHSEED` on every instance that shares the store (DP ranks, separate prefiller/decoder nodes, and any other vLLM process pointed at the same Mooncake store):

```bash
PYTHONHASHSEED=<shared-value> vllm serve ...
```

Set `kv_load_failure_policy="recompute"` in the KV transfer configuration to
recompute failed remote loads locally. The existing `"fail"` policy terminates
affected requests. Transfer completion is reported after synchronous SDK return.

## Optional layerwise prefill transfers

The default remains asynchronous Bulk GET and ordinary Bulk PUT. For a
memory-backed Mooncake Store with the range Session APIs (for example,
Mooncake 0.3.14), a worker can start reading all relevant objects before
prefill and wait just before each KV dependency. Example for a read-only
consumer with a separate, already populated producer:

```bash
export PYTHONHASHSEED=1017
vllm serve "$MODEL" --enable-prefix-caching --enforce-eager \
  --kv-transfer-config '{
    "kv_connector": "MooncakeStoreConnector",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
      "use_layerwise": true,
      "layerwise_get": true,
      "layerwise_put": false,
      "cache_prefix": "example-shared-prefix"
    }
  }'
```

Use the same model, cache layout, TP, hash seed and prefix on the writer.
The Store keys and order of bytes are unchanged. The prefix should be unique
to compatible deployments. To enable both directions set `kv_role` to
`kv_both` and set both direction flags to true.

| Option | Default | Behavior |
| --- | --- | --- |
| `use_layerwise` | `false` | Opt in to Session transfers. |
| `layerwise_get` | `true` when enabled | Requires lookup. The connector requests same-step computation and transfers on a background reader. |
| `layerwise_put` | `true` when enabled | Applies to prefill producers. A consumer without decode saves never writes. |

A disabled direction retains its ordinary Bulk behavior. For a write-only
test use `kv_producer` with `enable_lookup=false`. Leave `load_async` at
its default. With only layerwise PUT enabled, GET still uses the scheduler's
asynchronous load path. With layerwise GET the scheduler can spend token
budget before remote data arrives. This can reduce latency on a cache hit
but also delay unrelated requests. Benchmark mixed traffic and tails.

The reader opens a step's sessions and proceeds in execution order. All
destinations for a point must be ready before it is consumed. On partial
physical pages the step waits before forward to prevent overwriting new
suffix KV. Shared sources can produce several dependent tensors. Hybrid
recurrent states must be loaded before the fused state copy. The sender
observes producer events and defers a replayed source until forward ends.
A synchronous GET that can affect a save requires approval across workers
before publication. A late or exceptional tail save can still use Bulk.

### Execution and restrictions

Use a direct connector with NVIDIA, rank-local device KV, and an in-memory
Store. The initial scope excludes composite connectors, PP, context
parallelism, microbatch splitting, speculative decoding, auxiliary output,
sleep mode, shared PD engines, selective leases, disk staging, HiSparse
and decode-cache writes. Unsupported layouts and incompatible TP plans
raise errors. Revert to the default by removing the layerwise options
and restarting all workers.

For shared KV, sparse MLA or recurrent checkpoints use eager execution or
Breakable CUDA Graphs. For the latter remove `--enforce-eager`, set
`VLLM_USE_BREAKABLE_CUDAGRAPH=1` and pass
`--compilation-config '{"mode":"NONE","cudagraph_mode":"PIECEWISE"}'`.
Sparse MLA requires `--additional-config '{"decode_backend":"stock"}'`.
Hybrid checkpoints require prefix caching. FULL graphs are unsupported.
Standard attention keeps its native callbacks. The stock DeepSeek V3.2
attention path already wraps sparse selection. DeepSeek V4.1 sources call
the same connector methods for both regular and KV-only forwards. The
GLM-5.3-Flash kpool indexer waits by index name before accessing its cache.
The worker resolves that name to the owner of both cache components.
Pre-copy waits run before the hybrid state copy. KDA reports writes inside
its existing eager region. No module forward hooks are registered.

For registered Qwen/OLMo/Kimi GDN, Kimi KDA and Mamba2 snapshot
operators the pre-copy deadline is shared. One logical GET covers their
pinned state ranges, keeping all original Store keys and offsets. They
share a final producer event after attention saves. A pure state model
has little opportunity for layerwise overlap. Kimi dense MLA uses its
existing callback. Kimi K3.1 DSA waits before both packed and regular
paths. MiniMax M3 pairs the registered index with its attention.
Step5 pairs the summary with its owner and excludes the local tail ring.
Use these paths only with disjoint prefix and suffix pages or the partial
page barrier. Keep KV-sharing fast prefill disabled for Gemma 4.

The specialized paths require the matching model code. Arbitrary sparse
indexers, other recurrent states, ReplaySSM and fast KV-sharing prefill
are not enabled by this option. Verify device and graph execution before
deployment. An attention callback alone cannot establish model compatibility.

A completed short read or missing key invalidates affected requests. The
worker initializes failed destinations to keep the ranks in the same
forward. The scheduler discards affected outputs and applies the configured
failure policy. A failed save does not advance its saved offset. A lost SDK
response, a stuck operation or an invalid dependency order can require
retiring the worker. A timeout cannot cancel a device transfer. Drain the
engine and reconcile session state before reusing memory or restarting.

With layerwise transfer enabled, use JSON booleans for lookup and save
options. String booleans are normalized before constructing either side.
Flint on the SM100 family with TP=1 must use Bulk. Its outer attention
can bypass the registered layer. Unknown or mismatched bindings fail
startup. DEBUG logging additionally checks for conflicting GET destinations
before opening the read session. This check sorts the local address ranges.

Only normally completed requests can register a finish-time save with
layerwise GET. A failed validation can suppress other saves in the same
step. An explicit reservation failure drops the job and revokes its
successful reservations. Ambiguous I/O may require retiring the worker.

For timing, use `load_get_range` and `save_put_range` for individual SDK
range calls, including reply validation. Bytes are requested bytes.
`save_session` includes producer and approval waits and can overlap
other jobs. Do not sum it with range times or interpret it as wire time.

A partial vote starts a 60-second deadline for that transaction. Later
scheduler activity checks the deadline and raises on expiry. This does not
poll an idle engine or detect a complete absence of worker replies.
