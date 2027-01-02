# MooncakeConnector Usage Guide

## About Mooncake

Mooncake aims to enhance the inference efficiency of large language models (LLMs), especially in slow object storage environments, by constructing a multi-level caching pool on high-speed interconnected DRAM/SSD resources. Compared to traditional caching systems, Mooncake utilizes (GPUDirect) RDMA technology to transfer data directly in a zero-copy manner, while maximizing the use of multi-NIC resources on a single machine.

For more details about Mooncake, please refer to [Mooncake project](https://github.com/kvcache-ai/Mooncake) and [Mooncake documents](https://kvcache-ai.github.io/Mooncake/).

## Prerequisites

### Installation

Install mooncake through pip: `uv pip install mooncake-transfer-engine-cuda13`.

vLLM defaults to CUDA 13. On a CUDA 12 environment install `mooncake-transfer-engine` instead — the two are the same release built against different CUDA majors, and the wrong one fails to import with `libcudart.so.<major>: cannot open shared object file`.

Refer to [Mooncake official repository](https://github.com/kvcache-ai/Mooncake) for more installation instructions

## Usage

Two connectors move KV over Mooncake, and both use the same proxy and the same
`kv_transfer_config` fields:

| Connector | Who moves the bytes | Metadata on the critical path |
| ------------- | ------------- | ------------- |
| `MooncakeConnector` | The prefiller writes into the decoder's registered memory | The decoder sends its KV layout to each prefiller worker once, then block ids and a layout id per request |
| `MooncakePullConnector` | The decoder reads from the prefiller's registered memory | The decoder fetches the prefiller's KV layout once per peer worker, then caches it, and asks for block ids per request |

Use the same connector name on **both** sides: the two protocols are not
interchangeable, and a mixed pair fails the request instead of transferring bytes
neither side can interpret.

See the [MooncakeConnector Compatibility Matrix](mooncake_connector_compatibility.md) for supported features and which settings must match between P and D.

### Prefiller Node (192.168.0.2)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8010 --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'
```

### Decoder Node (192.168.0.3)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8020 --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'
```

### Proxy

```bash
python examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py --prefill http://192.168.0.2:8010 --decode http://192.168.0.3:8020
```

Now you can send requests to the proxy server through port 8000.

## Transfer modes

`MooncakeConnector` uses `"transfer_mode": "request"` by default: P finishes prefill before transferring KV. Existing configurations keep this behavior.

To transfer KV as layers and prefill chunks become ready, set `"transfer_mode": "layerwise"` in `kv_connector_extra_config` on both P and D:

```bash
# P
vllm serve Qwen/Qwen2.5-7B-Instruct --enforce-eager --port 8010 \
    --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"transfer_mode":"layerwise"}}'
# D
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8020 \
    --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"transfer_mode":"layerwise"}}'
```

Set the same mode on P and D at startup.

For layerwise transfer, use a proxy that sends requests to P and D concurrently, such as the example proxy above. Configure P requests to generate one token.

### Mode comparison

| Behavior | `request` (default) | `layerwise` |
| --- | --- | --- |
| Transfer starts | After P finishes prefill and D provides destination buffers | As layers and prefill chunks become ready, once D provides destination buffers |
| Transfer scheduling | Groups the request's KV across layers | Sends ready KV during prefill, with more scheduling and synchronization work |
| Cached prefix | Transfers with the rest of the request's KV after prefill | Complete prefix blocks can transfer at step start |
| Latency tradeoff | KV transfer follows prefill | KV transfer can overlap prefill; the benefit depends on compute time, transfer time, and scheduling overhead |

In both modes, D starts decoding after all required KV transfers finish, and P keeps the source blocks until transfer completes.

At the start of each step, P can send complete cached-prefix blocks, including blocks from earlier prefill chunks, once D provides its destination buffers. This behavior is enabled by default for layers whose cache regions all use `FullAttentionManager` with one token per state, including ordinary MLA and indexer caches. Incomplete blocks wait for layer computation. Windowed and recurrent/ring states wait until their final state is ready.

### Prefill context parallelism (PCP)

Both `request` (the default) and `layerwise` transfer support
`--prefill-context-parallel-size` on P and D, including different PCP sizes.
Use a model and attention backend that support PCP with complete KV-cache
replicas, and set `--decode-context-parallel-size 1` on both sides.
This does not support sequence-sharded KV caches.

For each producer TP/PP position, only PCP rank 0 serves transfers. Each
consumer PCP rank receives its own KV replica, and P retains the source blocks
until all paired consumer workers finish. PCP does not change the existing
TP/PP mapping or cache-layout requirements. Configure P requests to generate
one token so the handoff uses the replicated prefill cache.

Request mode also supports `kv_both`: every PCP rank can receive KV, while
only PCP rank 0 serves outgoing transfers. Layerwise mode requires the fixed
`kv_producer` and `kv_consumer` roles.

### Layerwise limits

- Per-layer hooks in the AMD DeepSeek V3.2 and MiniMax M3 fused attention paths
  are deferred to follow-up work. Without these hooks, remaining KV becomes
  available at the final prefill forward through `wait_for_save()`, reducing
  opportunities for per-layer overlap.

- Use `MooncakeConnector` directly for layerwise transfer. Composition through
  `MultiConnector` is not supported: early completion accounting is not
  integrated with its multi-connector save barrier.
  MultiConnector composition and KV-cache pooling integration are planned for
  follow-up work.
- Layerwise cannot be combined with HiSparse. Use request mode for HiSparse.
- Layerwise P requires one output token.
- `wait_for_save()` and empty steps submit and poll without
  draining all sender Futures. Independent cache regions can be submitted
  while other sends are pending. Each request/destination/cache region has
  at most one in-flight range, and only completed ranges advance its progress.
  Once the final chunk is sealed and submitted ranges cover every required
  region, the sender loop sends the ACK when those Futures complete, without
  waiting for another model-thread poll. Normal delayed block release remains
  required, including while waiting for D to provide its destination buffers.
  Workers report completed sends once through the existing `finished_sending` output,
  without waiting for the scheduler's request-finished notification. The scheduler
  releases blocks only after the request finishes and all worker ranks report
  completion. Worker retirement does not report the same completion again.
- Normal handoffs rely on retaining source blocks until sending completes;
  no per-step block conflict scan is performed. Full-attention chunks send
  complete blocks, and Mamba/window state is sent only at the final chunk.
  If P cancels a request, the scheduler retains its source blocks. In
  `start_load_kv()`, the worker waits for batches containing that request before
  notifying D and reporting `finished_sending` to release the source blocks.
  Unrelated batches remain asynchronous; no new runner hook is required.
- Preemption recovery is unsupported and is rejected before dispatch to workers.
  A send failure also stops the worker rather than treating an error
  as proof of DMA drain. Use dedicated prefill with full-input admission and
  monitor preemption metrics; the default scheduler policy does not guarantee
  that preemption cannot happen. D cancellation keeps its existing protection:
  an active remote KV load retains its destination blocks until reception ends.
  Failure notifications still require separate DMA-drain guarantees;
  timeout/restart recovery and attempt isolation are not extended here.
- Use fixed `kv_producer` and `kv_consumer` roles.
- P supports eager or PIECEWISE execution; D also supports FULL decode graphs. Computation/transfer overlap requires per-layer save hooks after KV writes.
- Cache layers must be individually addressable, with stable storage and distinguishable writers. Opaque packed rows, sleep/wake, and replacing registered KV storage are unsupported.
- Set DCP to 1. PCP requires complete cache replicas.
- Match P/D logical and kernel block sizes, dtype, cache layouts, and cache semantics. Recurrent/ring states also require equal TP sizes. Chunked-local attention is unsupported.

For multimodal Encode-Prefill-Decode with encoder embeddings, see [ECMooncakeConnector Usage Guide](disagg_encoder.md#ecmooncakeconnector).

### Pull mode

Swap the connector name on both sides and keep the same proxy:

```bash
# Prefiller node
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8010 --kv-transfer-config '{"kv_connector":"MooncakePullConnector","kv_role":"kv_producer"}'
# Decoder node
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8020 --kv-transfer-config '{"kv_connector":"MooncakePullConnector","kv_role":"kv_consumer"}'
```

The decoder issues the reads at its own scheduling pace and releases the
prefiller's blocks as each read finishes, so the prefiller holds KV only until
its readers report in. A prefiller also releases the blocks of a request that no
reader takes within `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`.

The decoder validates the prefiller's registered layout before the first read:
region lengths, group layout and TP ratio must describe a cache this decoder can
address, and a pair that disagrees fails the request with the reason instead of
transferring bytes neither side can interpret.

## HiSparse decoding (experimental)

Keep the prefiller's `MooncakeConnector` configuration above. On the decoder,
set `--kv-transfer-config` to:

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "connectors": [
      {"kv_connector": "HiSparseConnector", "kv_role": "kv_both",
       "kv_connector_extra_config": {"host_pool_gib": 64}},
      {"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}
    ]
  }
}
```

Set `host_pool_gib` to the host-cache capacity in GiB per data-parallel replica.
The prefiller and decoder can use different TP sizes, such as TP2 and TP4.

## Environment Variables

- `VLLM_MOONCAKE_BOOTSTRAP_PORT`: Port for Mooncake bootstrap server
    - Default: 8998
    - Required only for prefiller instances
    - For headless instances, must be the same as the master instance
    - Each instance needs a unique port on its host; using the same port number across different hosts is fine

- `VLLM_MOONCAKE_CONNECTOR_TIMEOUT`: Per-request timeout (in seconds) for MooncakeConnector HTTP calls to the bootstrap server, including prefiller worker registration at startup and metadata queries. (Optional)
    - Default: 30.0
    - Global rank 0 hosts the bootstrap server in the same process that mounts the Mooncake transfer engine's host segment, so a large `MOONCAKE_GLOBAL_SEGMENT_SIZE` can delay responses for several seconds during startup
    - Raise this if bootstrap server timeout warnings appear on hosts with very large host-memory segments
    - Bootstrap registration uses up to 3 attempts internally, with exponential backoff capped at 10 seconds; connection errors and timeouts are both retried
    - Once registration attempts are exhausted the caller raises instead of blocking, so failures surface rather than hanging
    - Metadata queries reuse the same timeout and 3-attempt limit, with a fixed 100ms delay between attempts. If all attempts fail, the error is logged and waiting queries are notified

- `WITH_NVIDIA_PEERMEM`: Selects how mooncake registers GPU memory for RDMA. Read by mooncake, not vLLM.
    - Default: 1, which uses `ibv_reg_mr()` and requires the `nvidia-peermem` kernel module to be loaded
    - Set to 0 to use the DMA-BUF path, which does not need that module. Required on hosts where `nvidia-peermem` is not loaded, such as GB200
    - With the container image, pass it at run time: `docker run -e WITH_NVIDIA_PEERMEM=0 ...`
    - Symptom when left unset on such a host: `Failed to register memory <addr>: Bad address [14]` from `rdma_context.cpp`, and KV transfers fail

- `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`: Timeout (in seconds) for automatically releasing the prefiller’s KV cache for a particular request. (Optional)
    - Default: 480
    - If a request is aborted and the decoder has not yet notified the prefiller, the prefill instance will release its KV-cache blocks after this timeout to avoid holding them indefinitely.
    - When `kv_lease_duration` is set, the lease decides when those blocks are released instead. This timeout still bounds how long a pull waits for a prefill that has not finished.
    - A decoder does not wait out this timeout for a prefill worker that is gone. A pull fails as soon as its connection to the worker closes or is refused, as when the prefill process exits, or after the worker leaves ZMQ heartbeats unanswered for 10 seconds, as when it hangs or its host drops off the network. The failure is handled per `kv_load_failure_policy`.

Compression and `raw_aggregate` use a session helper process per TP rank. The
legacy `KVSERVE_SESSION_PROCESS=0` backend has been removed; unset this variable
to use the helper. Selecting the removed backend raises an error at worker
startup. Native raw Mooncake transport does not use this setting.

## KV Transfer Config

### KV Role Options

- **kv_producer**: For prefiller instances that generate KV caches
- **kv_consumer**: For decoder instances that consume KV caches from prefiller
- **kv_both**: Enables symmetric functionality where the connector can act as both producer and consumer. This provides flexibility for experimental setups and scenarios where the role distinction is not predetermined.

### kv_connector_extra_config

- **transfer_mode**: `"request"` (default) or `"layerwise"`. Set the same mode on P and D at startup.
- **layerwise_transfer_interval**: Positive integer, default `1`. In layerwise mode, P attempts a batch submission after this many distinct transformer-layer save hooks in each forward. For example, `"kv_connector_extra_config": {"transfer_mode": "layerwise", "layerwise_transfer_interval": 4}` batches every four layers. Set this on P; D does not need the same interval. Repeated hooks for the same layer do not count toward a new batch. A single readiness event fences each batch, and all ready descriptors for the same destination session (including multiple requests) share a WRITE call. In-flight sends or late D readiness may merge more layers into a later batch. Cached-prefix transfers can start immediately; `wait_for_save` flushes remaining layers, including a partial final batch. Larger intervals reduce event/submission overhead but delay transfer overlap; they do not reduce model compute operators or KV payload bytes. Ignored in request mode.
- **num_workers**: Size of the thread pool one worker uses to move KV caches: the prefiller's send pool with `MooncakeConnector`, the decoder's read pool with `MooncakePullConnector`. (default 10)
- **mooncake_protocol**: Mooncake connector protocol. (default "rdma")
- **device_name** restricts RDMA discovery to a comma-separated list of devices such as `"mlx5_0,mlx5_1"`. An empty name leaves the choice to Mooncake and any filters in `tent_config` or the environment.
- **transfer_engine**: `"te"` (default) or `"tent"`, the Mooncake transfer engine that moves the KV blocks. `"te"` is Mooncake's Transfer Engine; `"tent"` is Transfer Engine NEXT. Left unset, `MC_USE_TENT` or `MC_USE_TEV1` selects `"tent"`; setting `"te"` while either variable is set is an error rather than a silent override. Both sides of a transfer must run the same engine.
- **tent_config** adds native TENT settings and can replace generated defaults. Explicit protocol and device requirements must agree with the top-level fields.
- **config_report_dir** selects the absolute directory for [startup reports](#startup-reports). Omit it to use the vLLM cache or set it to `null` or `""` to disable file output.
- **transfer_timeout_s**: Seconds a `"tent"` transfer waits for the engine before giving up on it. (default 60) `0` waits forever, which leaves a sender pinned when a peer disappears mid-transfer. On expiry the engine drains in-flight work and either returns each range's terminal state or raises if descriptors remain pending.
- **kv_lease_duration**: Seconds the prefiller holds a finished request's KV blocks before the decoder must renew them. (default unset)
    - Unset keeps the fixed `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`.
    - In both request and layerwise modes, heartbeats renew only P's KV retention lease; they do not extend D's receive timeout.
    - When set, the decoder renews the lease every `kv_lease_duration / 6` seconds from the time the request arrives until its pull settles, and each renewal extends it to at least `kv_lease_duration * 2 / 3` seconds from then, as in [NixlConnector](../design/nixl_kv_cache_lease.md). Blocks of a decoder that crashed are freed within about `kv_lease_duration` seconds, while requests queued on a busy decoder keep their blocks.
    - Set the same value on prefill and decode instances. A decoder without it does not renew, so its requests that wait longer than the lease lose their prefilled KV; a prefiller without it rejects renewals, and the decoder logs a warning. Prefill instances from releases without this option log an error for each renewal they receive, so upgrade them before enabling it on decode instances.
- **bootstrap_server_address**: Optional `"host:port"` of an already running Mooncake bootstrap server. All prefiller ranks register with this endpoint instead of launching an embedded server. The caller owns the server lifetime and must configure the proxy to use the same endpoint. The example proxy assumes the bootstrap server is on the prefiller API host; a different host requires a proxy that supplies that address in `remote_bootstrap_addr`. Omit this option to use the embedded server and `VLLM_MOONCAKE_BOOTSTRAP_PORT`.
- **mamba_checkpoint_backoff**: For a prefix-cached Mamba (recurrent) model, stop the prefiller at the last Mamba prefix-cache checkpoint so the decoder caches that state. (default `false`)
    - Off, P stops at the plain backoff (`N - 1` for Mamba) and D's steps stay decode-only, but D holds no prefix-cached state for the prompt, so a follow-up turn routed straight to D (conditional P/D) recomputes the whole history.
    - On, D recomputes the tail past the checkpoint, up to one checkpoint stride, as a prefill chunk inside its decode steps. Turn it on when follow-up turns go straight to D.
    - P and D must use the same value.
    - Example: `--kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mamba_checkpoint_backoff":true}}'`
- **canonical_kv**: Set to `true` to declare that every pulled block is a canonical KV block (`only_restores_canonical_kv`), so attention backends may keep fast paths that assume no foreign bytes reach the KV cache, such as the AITER sparse MLA kernel and FP8 KV cache for DeepSeek-V4 on ROCm. (default `false`)
    - Only set it when prefill and decode instances run the same vLLM build, KV cache dtype, block size and attention configuration. Mooncake copies blocks byte for byte and cannot verify this.
    - The setting applies to every `kv_role`. Set it on prefill and decode instances alike so both select the same attention path.

!!! note
    `transfer_engine: "tent"` needs a `mooncake.tent` or `tent` Python module (from a Mooncake wheel that bundles TENT or a source build with `-DUSE_TENT=ON` at commit `98cf1a1` or later), so keep `te` unless the deployment ships one. Serving KV blocks that live in GPU memory also needs `-DUSE_CUDA=ON`; without it, registering a CUDA tensor crashes inside TENT instead of reporting an error.

### TENT transfer engine

With `transfer_engine: "tent"`, vLLM submits the KV ranges ready for a peer in one `transfer_sync_arrays` call:

- Ranges are passed as three `uint64` arrays so TENT constructs and submits the batch in C++ without per-range Python overhead.
- `transfer_timeout_s` is passed as `timeout_ms` (`0` waits without a limit). When a positive timeout expires, TENT cancels queued descriptors and drains in-flight work for one RDMA retry budget (600 ms): if every range reaches a terminal state, any non-completed range fails the batch with the first failing engine state name so the decoder reschedules the affected blocks; if descriptors remain pending after the drain, TENT raises an engine error so buffers are not reused while in flight.
- A failed transfer leaves that peer's segment open: `closeRemote` drops the segment for every concurrent transfer, so segments are closed only by `shutdown`.
- `shutdown` stops accepting transfers, waits up to 5 s for the in-flight ones to finish, and closes the peers' segments once drained (skipping segment teardown with a warning if transfers are still active at the deadline).
- The engine names its segment after the configured `rpc_server_hostname`; that name has to be the address peers reach this worker by.
- TENT metrics are off by default because the connector passes no metrics port; set `tent_config: {"metrics": {"enabled": true, "http_port": 9100 + rank}}` to enable the engine's own HTTP metrics without colliding with other ranks on the host.
- `mooncake_protocol` and `device_name` keep their meaning: the protocol (`rdma`, `tcp`, or `memfabric`) selects the TENT transport, and the whitelist becomes `topology/rdma_whitelist`. With `rdma`, NVLink stays enabled next to it so same-host peers use it; other protocols turn it off.

### Startup reports

Use the startup report to check which settings Mooncake applied on each rank and why they may differ from what you requested. After initializing the transfer engine and before registering KV memory, each worker compares its connector configuration with the settings returned by `get_config_report()` and writes a YAML file. Comparing reports across ranks can reveal different environment overrides or NIC limits.

Under `settings`, `vllm.*` records the connector inputs and `mooncake.*` records the engine settings. For a Mooncake setting, `source` identifies which input determined the `resolved` value, `history` lists the other inputs, and `effective` shows what the engine actually used.

!!! note "Configuration checks"
    The worker reports all conflicts with explicit functional requirements before failing startup. Changes to the default protocol or performance settings only trigger warnings. If `get_config_report()` is missing or fails, the worker skips native checks and YAML output.

| Setting type | Requested | Effective | Worker action |
| --- | --- | --- | --- |
| Functional | Explicit `mooncake_protocol=rdma` | `MC_FORCE_TCP=1` forces TCP | Fail startup |
| Functional | `device_name=mlx5_0` | RDMA is active with only `mlx5_1` on the whitelist | Fail startup |
| Performance | `MC_MAX_WR=65536` | The NIC limits `max_qp_wr` to `32768` | Warn and continue |

!!! tip "Find the full report"
    Search the worker log for `Mooncake configuration` to find each rank's YAML report. The default directory is `$VLLM_CACHE_ROOT/mooncake/config_reports/instance-<instance_id>/`. Set `config_report_dir` to `null` or `""` to disable file output while keeping checks and logs.

In this excerpt from a prefiller's report, `tent_config` requested a queue depth of 4096. The environment variable `MC_MAX_WR` overrode it with 65536, but the NIC limited it to 32768. The worker recorded both changes in one warning and continued startup.

```yaml
report_version: 1
worker:
  kv_role: kv_producer
  rank: 0
native:
  schema_version: 1
validation:
  result: no_conflict
  errors: []
  warnings:
    - key: mooncake.tent.transports.rdma.endpoint.max_qp_wr
      changes: [input_override, effective_change]
      inputs: {MC_MAX_WR: 65536, caller_config: 4096}
      evidence:
        - key: mooncake.tent.transports.rdma.endpoint.max_qp_wr
          effective: 32768
          reason: device_limit
settings:
  mooncake.tent.transports.rdma.endpoint.max_qp_wr:
    source: MC_MAX_WR
    resolved: 65536
    effective: 32768
    reason: device_limit
    history:
      - {source: native_default, value: 256}
      - {source: caller_config, value: 4096}
```

## Prometheus metrics

The following Prometheus metrics are exported when MooncakeConnector is active, each with the standard `model_name` and `engine` labels:

| Metric name | Type | Description |
| ------------- | ------ | ------------- |
| `vllm:mooncake_xfer_time_seconds` | Histogram | Per-transfer copy duration (seconds). |
| `vllm:mooncake_bytes_transferred` | Histogram | Bytes moved per transfer. |
| `vllm:mooncake_num_descriptors` | Histogram | Descriptor count per transfer. |
| `vllm:mooncake_num_failed_transfers` | Counter | Cumulative count of failed KV-block transfers. |
| `vllm:mooncake_num_failed_recvs` | Counter | Cumulative count of failed KV-block receives. |
| `vllm:mooncake_num_kv_expired_reqs` | Counter | Requests whose KV blocks expired on the prefiller before the decoder read them (tracked on the P instance). |

!!! note
    The side that issues the transfer records the three histograms: P with
    `MooncakeConnector` (push), D with `MooncakePullConnector` (pull). Both
    sides record the failures they observe.

!!! tip
    High `vllm:mooncake_num_kv_expired_reqs` indicates that the prefiller's
    lease duration is too short for your network or workload. Increase
    `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`, or set `kv_lease_duration` on both
    instances so that queued requests keep their blocks.

!!! note
    These metrics come from the connector. With `transfer_engine: "tent"` the
    engine exports its own set on a separate HTTP port; see the TENT section
    above.

## Example Scripts/Code

Refer to these example scripts in the vLLM repository:

- [run_mooncake_connector.sh](../../examples/disaggregated/mooncake_connector/run_mooncake_connector.sh)
- [mooncake_connector_proxy.py](../../examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py)

The single-host benchmark provides three profiles:

- `demo` (default) runs Qwen2.5-7B-Instruct with TP1 prefill and TP1 decode.
- `few-large-descriptors` runs Qwen3-32B with TP4 on both sides. Contiguous KV blocks can merge into larger descriptors.
- `many-small-descriptors` runs Qwen3-32B with TP4 prefill and TP2 decode. Each sender writes part of each destination block, typically producing more, smaller descriptors.

## Optional KV compression

Both P and D must run the compression-enabled connector and the same fixed
profile. Disabled compression uses the native Mooncake path and needs no
compression dependencies.

The current implementation supports dense BF16 FullAttention KV caches, including
FullAttention regions of hybrid models. Other regions use raw transfer,
including SWA layers sharing a group with FullAttention when the hybrid KV
cache manager is disabled.
Compressed P/D requires identical TP and PP sizes and a common logical
block size across FullAttention groups. `kv_both`, MLA, and FP16/FP8
compressed KV are unsupported and fail explicitly. No adaptive selection or
Mooncake Store compression is implemented here.
Sleep mode is unsupported when compression or raw aggregation is enabled;
disabled compression retains native Mooncake's RDMA sleep support.
`kv_lease_duration` is also unsupported with compression or raw aggregation;
leave it unset to retain the existing session timeout. Native Mooncake keeps
its lease-renewal support.
The compression pipeline requires the connector's `LBHNC` (`HND`) layout;
`LBNHC` (`NHD`) is unsupported and rejected before pipeline initialization.
Backend-specific K/V packing (such as B12x planes) and pooled token/state
layouts are rejected. Padding and strided layer views of dense K/V are supported.

The compression runtime, algorithms, Python/CUDA backends and kernel tests are
maintained in [KVServe](https://github.com/hpdss-group/KVServe), outside vLLM.
vLLM adapts cache geometry and retains Mooncake transfer and session ownership.
The adapter requires KVServe runtime API v2 with `resource_requirements` and
`ChunkIO`. Install the same revision on both endpoints in the vLLM environment.

```bash
# CUDA 13; use runtime-cu12 for CUDA 12. Keep the installed vLLM/Torch versions.
uv pip install 'kvserve_v1[runtime,runtime-cu13] @ https://github.com/hpdss-group/KVServe/archive/5efa848bef363a47d82fac0951ccddac409f74f7.tar.gz'
```

The P/D endpoints exchange a versioned descriptor and valid buffer lengths.
Both endpoints must use the same compression profile and transfer protocol
version. Disabled compression imports no KVServe code.

Use the same lossless profile on both workers. Set `kv_role=kv_producer` on P
and `kv_role=kv_consumer` on D.

```json
{
  "kv_connector": "MooncakeConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "compression": {
      "enable-compression-pipeline": true,
      "split_type": "layer",
      "pipeline": ["codec"],
      "slot_count": 2,
      "logical_blocks_per_chunk": 64
    }
  }
}
```

`logical_blocks_per_chunk` trades codec/IPC overhead against workspace size
and the quantization range. Its current default is 1; the example explicitly
uses 64. `slot_count` controls reusable in-flight buffers. Connector GPU memory
is reserved before automatic KV-cache sizing. With explicit
`kv_cache_memory_bytes`, that value continues to specify KV-cache bytes only;
the connector pool requires additional memory.

Head profiles use `split_type=head` and `score_path` pointing to a finite
layer-by-global-KV-head score matrix. Both workers need identical profile
contents. Channel, token, and tensor quantization axes are supported by Python.
The optional CUDA backend (`KVSERVE_COMPRESSION_BACKEND=cpp`) supports one
FullAttention group and channel/token axes. It needs a matching CUDA toolkit,
C++ compiler, and Ninja, and compiles during cache binding before requests.
It preserves the wire profile of compatible Python configurations.
Its startup probe does not invoke the Python Hadamard stage.

The helper emits a heartbeat; a stalled helper fails the worker rather than
publishing completed blocks. Shutdown waits for a bounded interval and retains
registered buffers if jobs cannot quiesce; vLLM's executor terminates that worker.
Native RDMA submissions are unchanged. TCP submissions use at most 1,024
descriptors and a 64 MiB aggregate target; a larger individual region stays intact.

The supported stage order is `transformer`, `quantizer`, `codec`; stages may
be omitted. ANS alone preserves the KV values exactly. Adding a quantizer is
lossy and can change model outputs. Omitting the pipeline selects a preset
that includes quantization. Evaluate quality with the intended profile.
Setting `enable-compression-pipeline=false` restores native raw transfer. The separate
`raw_aggregate` transport gathers and scatters raw KV without transformation,
quantization, or ANS. It uses the same helper and slot lifecycle.
