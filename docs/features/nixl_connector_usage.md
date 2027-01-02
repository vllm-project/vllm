# NixlConnector Usage Guide

NixlConnector is a high-performance KV cache transfer connector for vLLM's disaggregated prefilling feature. It provides fully asynchronous send/receive operations using the NIXL library for efficient cross-process KV cache transfer.

`NixlPullConnector` is the canonical name for the pull connector; `NixlConnector` remains an alias, including inside `MultiConnector`. Both names use the same configuration checks and defaults.

For feature compatibility details (supported model architectures, TP configurations, and feature interactions), see the [NixlConnector Compatibility Matrix](nixl_connector_compatibility.md).

## Prerequisites

### Installation

Install the NIXL library: `uv pip install nixl`, as a quick start on Nvidia platform.

- Refer to [NIXL official repository](https://github.com/ai-dynamo/nixl) for more installation instructions
- The specified required NIXL version can be found in [requirements/kv_connectors.txt](../../requirements/kv_connectors.txt) and other relevant config files

For ROCm, the [ROCm Dockerfile](../../docker/Dockerfile.rocm) builds NIXL and UCX with ROCm support from source.

For non-cuda platform, please install nixl with ucx build from source, instructed as below.

```bash
python tools/install_nixl_from_source_ubuntu.py
```

### Transport Configuration

NixlConnector uses NIXL library for underlying communication, which supports multiple transport backends. UCX (Unified Communication X) is the primary default transport library used by NIXL. Configure transport environment variables:

```bash
# Example UCX configuration, adjust according to your environment
export UCX_TLS=all  # or specify specific transports like "rc,ud,sm,^cuda_ipc" ..etc
export UCX_NET_DEVICES=all  # or specify network devices like "mlx5_0:1,mlx5_1:1"
```

!!! tip
    When using UCX as the transport backend, NCCL environment variables (like `NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`) are not applicable to NixlConnector, so configure UCX-specific environment variables instead of NCCL variables.

#### Selecting a NIXL transport backend (plugin)

NixlConnector can use different NIXL transport backends (plugins). By default, NixlConnector uses UCX as the transport backend.

To select a different backend, set `kv_connector_extra_config.backends` in `--kv-transfer-config`.

### Example: using LIBFABRIC backend

```bash
vllm serve <MODEL> \
  --kv-transfer-config '{
    "kv_connector":"NixlConnector",
    "kv_role":"kv_producer",
    "kv_connector_extra_config":{"backends":["LIBFABRIC"]}
  }'
```

You can also pass JSON keys individually using dotted arguments, and you can append list elements using `+`:

```bash
vllm serve <MODEL> \
  --kv-transfer-config.kv_connector NixlConnector \
  --kv-transfer-config.kv_role kv_producer \
  --kv-transfer-config.kv_connector_extra_config.backends+ LIBFABRIC
```

!!! note
    Backend availability depends on how NIXL was built and what plugins are present in your environment. Refer to the [NIXL repository](https://github.com/ai-dynamo/nixl) for available backends and build instructions.

#### UCX backend parameters

`kv_connector_extra_config.ucx_backend_params` passes extra init parameters to NIXL's UCX backend. Values are strings. For example, NIXL creates UCX with `ucx_error_handling_mode=peer` by default; UCX then uses only transports that can detect peer failure, which can exclude intra-node GPU transports such as `rocm_ipc`. To trade that error handling for those transports:

```bash
vllm serve <MODEL> \
  --kv-transfer-config '{
    "kv_connector":"NixlConnector",
    "kv_role":"kv_both",
    "kv_connector_extra_config":{"ucx_backend_params":{"ucx_error_handling_mode":"none"}}
  }'
```

#### Extensible KV cache

The extensible KV cache (`--enable-extensible-kv-cache`) maps the KV cache with the driver's virtual memory API. Within a host, UCX can only reach that memory over NVLink through a CUDA fabric handle, which takes an IMEX channel; without one it falls back to TCP. So with NIXL on device memory and no channel, vLLM leaves the extensible KV cache off.

To use both within a host, make a channel available to every prefill and decode process, for example:

```bash
major=$(awk '$2 == "nvidia-caps-imex-channels" {print $1}' /proc/devices)
mkdir -p /dev/nvidia-caps-imex-channels
mknod /dev/nvidia-caps-imex-channels/channel0 c "$major" 0
```

Check the transport with `UCX_PROTO_INFO=y`: KV reads should show `cuda_ipc`, not `tcp`. Transfers across hosts use RDMA and need no channel: pass `--enable-extensible-kv-cache` to keep the feature on.

#### Intel XPU

The XPU Docker image builds UCX with Level Zero support, so NIXL can move KV cache directly between XPU device memory:

- **Intra-node:** Level Zero IPC (`ze_ipc`), GPU-to-GPU.
- **Inter-node:** GPUDirect RDMA over InfiniBand/RoCE (e.g. `UCX_TLS=ib,rc,ze_copy`). Without an RDMA NIC, UCX falls back to host staging over TCP.

`ze_ipc` currently requires:

- **Same `ZE_AFFINITY_MASK` for P and D; pick cards with `--device-ids`** (e.g. both `ZE_AFFINITY_MASK=0,1`, P `--device-ids 0`, D `--device-ids 1`). With per-instance masks, D cannot see P's GPU and the copy fails with `0x70000003` (`GET_ZCOPY failed`).
- **`--cap-add SYS_PTRACE`** (or `--privileged`) in containers. Otherwise: `pidfd_getfd ... Operation not permitted`.
- **Separate containers on one node:** also `--pid=host` and all participating GPUs mounted. Otherwise: `pidfd_open(<pid>) failed: No such process`.

See [run_xpu_disagg_accuracy_test.sh](../../tests/v1/kv_connector/nixl_integration/run_xpu_disagg_accuracy_test.sh) for a full example.

If these can't be met, set `UCX_TLS=^ze_ipc`: intra-node transfers are then staged through host memory (`ze_copy` + `cma`), which is slower.

## Basic Usage (on the same host)

### Producer (Prefiller) Configuration

Start a prefiller instance that produces KV caches

```bash
# 1st GPU as prefiller
CUDA_VISIBLE_DEVICES=0 \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
vllm serve Qwen/Qwen3-0.6B \
  --port 8100 \
  --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'
```

### Consumer (Decoder) Configuration

Start a decoder instance that consumes KV caches:

```bash
# 2nd GPU as decoder
CUDA_VISIBLE_DEVICES=1 \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
vllm serve Qwen/Qwen3-0.6B \
  --port 8200 \
  --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'
```

### Proxy Server

Use a proxy server to route requests between prefiller and decoder:

```bash
python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port 8192 \
  --prefiller-hosts localhost \
  --prefiller-ports 8100 \
  --decoder-hosts localhost \
  --decoder-ports 8200
```

### Decode context parallelism

NIXL pull transfers with `--decode-context-parallel-size` greater than 1 require an MLA model. When `--cp-kv-cache-interleave-size` is omitted, vLLM resolves it from the global KV cache groups before profiling. Explicit values are preserved and must divide the cache block size without exceeding it. For a block size of 16, explicit values of 1 and 8 are valid; 3 and 32 are rejected under either connector name.

### KV cache checksums

Set `"enable_kv_checksum": true` in `--kv-transfer-config` on both the prefiller and the decoder to verify transferred KV blocks.
`NixlConnector` pull mode carries checksums through `kv_transfer_params`, and `NixlPushConnector` carries them on its completion notifications.
See [KV cache checksums](disagg_prefill.md#kv-cache-checksums) for configuration details and limits.

## Environment Variables

- `VLLM_NIXL_SIDE_CHANNEL_PORT`: Port for NIXL handshake communication
    - Default: 5600
    - **Required for both prefiller and decoder instances**
    - Each vLLM worker needs a unique port on its host; using the same port number across different hosts is fine
    - For TP/DP deployments, each worker's port on a node is computed as: base_port + dp_rank (e.g., with `--data-parallel-size=2` and base_port=5600, dp_rank 0..1 use port 5600, 5601 on that node).
    - Used for the initial NIXL handshake between the prefiller and the decoder

- `VLLM_NIXL_SIDE_CHANNEL_HOST`: Host for side channel communication
    - Default: "localhost"
    - Set when prefiller and decoder are on different machines
    - Connection info is passed via KVTransferParams from prefiller to decoder for handshake
    - After a [process checkpoint](../serving/online_serving/README.md#process-checkpoint-apis) restore, an interface address the restored pod lacks becomes its address on the same interface. Process checkpoints need `--checkpoint-prepare-on-startup` and pull mode, and a checkpoint taken after a restore cannot be restored.

- `kv_lease_duration` (via `kv_connector_extra_config`): Lease duration (in seconds) for the prefiller's KV cache blocks. (Optional)
    - Default: 30
    - When a prefill request finishes, its KV blocks are held for this duration waiting for the decoder to read them. While the request is queued on the decoder, periodic heartbeats automatically extend the lease. If neither a heartbeat nor a read notification arrives before the lease expires, the blocks are freed. The heartbeat interval and extension amount are derived automatically from this value.
    - Example: `--kv-transfer-config '{"kv_connector_extra_config": {"kv_lease_duration": 60}}'`

- `decoder_kv_blocks_ttl` (via `kv_connector_extra_config`): TTL (in seconds) for KV blocks cached on the decoder in bidirectional transfer mode. (Optional)
    - Default: 480
    - In bidirectional mode, the decoder caches KV blocks for multi-turn conversations. This TTL controls how long those blocks are held before being released. Unlike the prefiller lease, this TTL is not renewed via heartbeats.
    - Example: `--kv-transfer-config '{"kv_connector_extra_config": {"decoder_kv_blocks_ttl": 600}}'`

- `mamba_checkpoint_backoff` (via `kv_connector_extra_config`): For a prefix-cached Mamba (recurrent) model, stop the prefiller at the last Mamba prefix-cache checkpoint so the decoder caches that state. (Optional)
    - Default: `false`
    - Off, P stops at the plain backoff (N-1 for Mamba) and D's steps stay decode-only, but D holds no prefix-cached state for the prompt, so a follow-up turn routed straight to D (conditional P/D) recomputes the whole history.
    - On, D recomputes the tail past the checkpoint, up to one checkpoint stride, as a prefill chunk inside its decode steps. Turn it on when follow-up turns go straight to D.
    - P and D must use the same value; in push mode the handshake rejects a mismatch, unless `enforce_handshake_compat` is `false`.
    - Example: `--kv-transfer-config '{"kv_connector_extra_config": {"mamba_checkpoint_backoff": true}}'`

## Bidirectional KV Transfer (Multi-turn)

In standard disaggregated prefilling, KV cache flows in one direction: Prefill (P) computes the KV cache and Decode (D) reads from P. For multi-turn conversations this is wasteful — D already holds the KV cache corresponding to the generated tokens from prior turns, yet P must recompute it from scratch on every new turn. Bidirectional KV transfer lets P **pull** existing KV blocks from D via RDMA before computing only the new tokens, significantly reducing Time-To-First-Token (TTFT) for long-prefill such as **multi-turn heavy scenarios**.

### How it works

The feature relies on a **stateful proxy** that sits between the client and the P/D instances. The proxy tracks `kv_transfer_params` returned by D at the end of each turn, and attaches them to the next turn's request so P knows which blocks to pull from D.

```mermaid
sequenceDiagram
    participant Client
    participant Proxy
    participant P as Prefill (P)
    participant D as Decode (D)

    rect rgb(240, 240, 250)
    note right of Client: Turn 1 — Cache Miss
    Client->>Proxy: chat request + conversation_id
    Proxy->>P: request (no remote blocks)
    activate P
    note over P: full prefill
    P-->>Proxy: kv_transfer_params (P's blocks)
    deactivate P
    Proxy->>D: request + P's kv_transfer_params
    activate D
    D-->P: RDMA read (D pulls KV from P)
    note over D: decode
    D-->>Proxy: stream response + kv_transfer_params
    deactivate D
    note over Proxy: cache D's kv_transfer_params
    Proxy-->>Client: response
    end

    rect rgb(255, 245, 235)
    note right of Client: Turn 2+ — Cache Hit (Bidirectional)
    Client->>Proxy: chat request + conversation_id
    note over Proxy: lookup cached D blocks
    Proxy->>P: request + D's remote_block_ids
    activate P
    P-->D: RDMA read (P pulls KV from D)
    note over P: prefill new tokens only
    P-->>Proxy: kv_transfer_params (P's blocks)
    deactivate P
    Proxy->>D: request + P's kv_transfer_params
    activate D
    D-->P: RDMA read (D pulls new KV from P)
    note over D: decode
    D-->>Proxy: stream response + kv_transfer_params
    deactivate D
    note over Proxy: update cached kv_transfer_params
    Proxy-->>Client: response
    end
```

**Turn 1 (cache miss):**

1. Client sends a chat request with a `conversation_id` to the proxy.
2. Proxy forwards the request to P with no remote block info — P computes the full KV cache.
3. Proxy forwards the request to D along with P's `kv_transfer_params` (block IDs, engine ID, host/port).
4. D reads KV blocks from P via RDMA (peer-to-peer pull), then generates the response.
5. D streams the response back through the proxy. The final chunk includes D's own `kv_transfer_params`.
6. Proxy caches D's `kv_transfer_params` keyed by `conversation_id`, then returns the response to the client.

**Turn 2+ (cache hit — bidirectional):**

1. Client sends the next turn with the same `conversation_id`.
2. Proxy looks up cached `kv_transfer_params` from the previous turn and attaches D's `remote_block_ids` to the request sent to P.
3. P reads the existing KV cache from D via RDMA (D→P pull), then computes KV only for the new tokens.
4. Proxy forwards the request to D with P's updated `kv_transfer_params`.
5. D reads the new KV blocks from P, generates the response, and returns updated `kv_transfer_params` which the proxy caches for the next turn.

### Configuration

Bidirectional transfer requires `PP=1` on both P and D. A pipeline-parallel producer cannot receive KV from D on later turns, even with `kv_role="kv_producer"`. Keep `bidirectional_kv_xfer` disabled when P uses PP.

Enable bidirectional KV transfer by setting `bidirectional_kv_xfer` in `kv_connector_extra_config` on **both** P and D instances:

```bash
# Prefill instance
vllm serve <MODEL> \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
      "bidirectional_kv_xfer": true
    }
  }'

# Decode instance
vllm serve <MODEL> \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {
      "bidirectional_kv_xfer": true
    }
  }'
```

Additional configuration options in `kv_connector_extra_config`:

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `bidirectional_kv_xfer` | `false` | Enable bidirectional D→P KV transfer. |
| `kv_recompute_threshold` | `64` | Minimum number of remote tokens required to trigger a D→P pull. Below this threshold, P recomputes locally instead of pulling (to amortize transfer latency). |
| `decoder_kv_blocks_ttl` | `480` | TTL (seconds) for KV blocks cached on D for bidirectional reuse. Blocks are released after this duration. Not renewed via heartbeats. |

### Multi-turn proxy setup

Use the provided multi-turn proxy to manage `kv_transfer_params` caching across conversation turns:

```bash
python examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py \
  --host 0.0.0.0 --port 8000 \
  --prefiller-host <P_IP> --prefiller-port 8100 \
  --decoder-host <D_IP> --decoder-port 8200
```

The proxy supports multiple P and D instances via round-robin:

```bash
python examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py \
  --host 0.0.0.0 --port 8000 \
  --prefiller-hosts <P_IP1> <P_IP2> --prefiller-ports 8100 8100 \
  --decoder-hosts <D_IP1> <D_IP2> --decoder-ports 8200 8200
```

### Client usage

Include a `conversation_id` field in the request body to enable cross-turn KV reuse. Without it, the proxy cannot link turns and falls back to full recomputation.

```bash
# Turn 1
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "conversation_id": "session-42",
    "messages": [
      {"role": "user", "content": "What is vLLM?"}
    ]
  }'

# Turn 2 — same conversation_id triggers bidirectional KV pull
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "conversation_id": "session-42",
    "messages": [
      {"role": "user", "content": "What is vLLM?"},
      {"role": "assistant", "content": "vLLM is a high-throughput LLM serving engine..."},
      {"role": "user", "content": "How does disaggregated prefilling work?"}
    ]
  }'
```

!!! note
    The `conversation_id` field is a non-standard extension to the OpenAI API. It is consumed by the proxy and not forwarded to the vLLM engine.

### Benchmarking the multi-turn proxy

[`benchmarks/multi_turn/benchmark_serving_multi_turn.py`](../../benchmarks/multi_turn/benchmark_serving_multi_turn.py) supports targeting the disaggregated multi-turn proxy with the `--send-conversation-id` flag, which injects a per-conversation `conversation_id` into every request payload so the proxy can key cross-turn KV cache reuse.

The flag is **off by default** so the benchmark is compatible with strict OpenAI-compatible frontends that reject unknown top-level fields. When benchmarking the multi-turn proxy you must pass it explicitly — otherwise every turn lands as a cache MISS and the bidirectional KV transfer path is never exercised.

```bash
python benchmarks/multi_turn/benchmark_serving_multi_turn.py \
  --model <MODEL> --served-model-name <NAME> \
  --url http://<proxy_host>:8000 \
  --input-file benchmarks/multi_turn/generate_multi_turn.json \
  --num-clients 2 --max-active-conversations 6 \
  --send-conversation-id
```

### Limitations

- Requires a stateful proxy (or equivalent router) to track and forward `kv_transfer_params` between turns.
- Currently supported on CUDA with device-buffer KV cache. Host-buffer support (e.g., for Intel XPU) is planned for future work.

!!! warning "Reasoning models with stripped thinking traces"
    When using reasoning models (e.g. DeepSeek-R1) that produce thinking traces
    (`<think>...</think>`), D's KV blocks cover the full token sequence including
    thinking tokens. If the client strips thinking traces from the conversation
    history before sending the next turn, the prompt P receives will be missing
    tokens from the middle of what D generated. The block-alignment logic assumes
    P's prompt is a prefix of D's sequence, so pulling KV blocks from D in this
    case transfers cache computed for the wrong token positions, producing
    incorrect results.

    We currently assume the router is able to detect such mismatch across turns. See [#43094](https://github.com/vllm-project/vllm/issues/43094). 

## Multi-Instance Setup

### Multiple Prefiller Instances on Different Machines

```bash
# Prefiller 1 on Machine A (example IP: ${IP1})
VLLM_NIXL_SIDE_CHANNEL_HOST=${IP1} \
VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
UCX_NET_DEVICES=all \
vllm serve Qwen/Qwen3-0.6B --port 8000 \
  --tensor-parallel-size 8 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'

# Prefiller 2 on Machine B (example IP: ${IP2})
VLLM_NIXL_SIDE_CHANNEL_HOST=${IP2} \
VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
UCX_NET_DEVICES=all \
vllm serve Qwen/Qwen3-0.6B --port 8000 \
  --tensor-parallel-size 8 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'
```

### Multiple Decoder Instances on Different Machines

```bash
# Decoder 1 on Machine C (example IP: ${IP3})
VLLM_NIXL_SIDE_CHANNEL_HOST=${IP3} \
VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
UCX_NET_DEVICES=all \
vllm serve Qwen/Qwen3-0.6B --port 8000 \
  --tensor-parallel-size 8 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'

# Decoder 2 on Machine D (example IP: ${IP4})
VLLM_NIXL_SIDE_CHANNEL_HOST=${IP4} \
VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
UCX_NET_DEVICES=all \
vllm serve Qwen/Qwen3-0.6B --port 8000 \
  --tensor-parallel-size 8 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'
```

### Proxy for Multiple Instances

```bash
python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port 8192 \
  --prefiller-hosts ${IP1} ${IP2} \
  --prefiller-ports 8000 8000 \
  --decoder-hosts ${IP3} ${IP4} \
  --decoder-ports 8000 8000
```

For multi-host DP deployment, only need to provide the host/port of the head instances.

### KV Role Options

- **kv_producer**: For prefiller instances that generate KV caches
- **kv_consumer**: For decoder instances that consume KV caches from prefiller
- **kv_both** (deprecated): Previously used as a catch-all when the role was not predetermined. This value is now deprecated for NixlConnector and will be removed in a future release.

With `pipeline_parallel_size > 1`, both NIXL connectors require
`kv_role="kv_producer"` and reject `kv_consumer` and `kv_both`.
See the [pipeline-parallel support restrictions](nixl_connector_compatibility.md#pipeline-parallelism)
before selecting the cache layout and transfer mode.

!!! warning
    `kv_role="kv_both"` is deprecated for NixlConnector. Please set `kv_role="kv_producer"` for prefill instances and `kv_role="kv_consumer"` for decode instances. See [#33702](https://github.com/vllm-project/vllm/issues/33702) for details.

### KV Load Failure Policy

The `kv_load_failure_policy` setting controls how the system handles failures when the decoder instance loads KV cache blocks from the prefiller instance:

- **fail** (default): Immediately fail the request with an error when KV load fails. This prevents performance degradation by avoiding recomputation of prefill work on the decode instance.
- **recompute**: Recompute failed blocks locally on the decode instance. This may cause performance _jitter_ on decode instances as the scheduled prefill will delay and interfere with other decodes. Furthermore, decode instances are typically configured with low-latency optimizations.

!!! warning
    Using `kv_load_failure_policy="recompute"` can lead to performance degradation in production deployments. When KV loads fail, the decode instance will execute prefill work with decode-optimized configurations, which is inefficient and defeats the purpose of disaggregated prefilling. This also increases tail latency for other ongoing decode requests.

### For NVIDIA GB-series GPUs

GB-series GPUs support multi-node NVLink. NIXL supports this capability, but KVCache must be registered as VMM during KVCache registration. To enable this feature, you need to set the `--enable-cumem-allocator` flag, and set `UCX_CUDA_IPC_ENABLE_MNNVL: 'y'` env. Otherwise, NIXL can only use RDMA/TCP for cross-node KVCache transfers.

## Troubleshooting

### Incorrect output after successful KV transfers

A completed transfer and the expected byte count do not verify KV contents.
If disaggregated prefill/decode (P/D) produces incorrect or repetitive output
without transfer errors, compare the data as well as the transfer status.
`kv_load_failure_policy` handles reported load failures; it does not itself
detect incorrect bytes in a transfer reported as successful.

1. **Establish a local baseline.** Compare P/D with requests sent directly to
   the decode instance, keeping the model revision, tokenizer, prompt, sampling
   settings, dtype, and attention backend fixed. Also check the prefill
   instance alone. Avoid prefix-cache reuse when testing a new transfer.
   Output differences are a symptom, not proof of corruption: near-tied logits
   can change generated tokens even when the transferred KV is correct.
2. **Record the actual transport and environment.** Capture both engines'
   vLLM, NIXL, loaded UCX, CUDA, driver, kernel, and RDMA-stack versions, GPU
   and CPU architecture, NIC model and firmware, KV layout, block size, TP
   size, and UCX settings. Enable `UCX_LOG_LEVEL=info` and, for UCX protocols
   v2, `UCX_PROTO_INFO=y` during diagnosis to inspect protocol selection.
   A system `ucx_info` installation may differ from the UCX bundled with NIXL.
3. **Locate the first data mismatch.** In a diagnostic build, compare
   per-layer, per-block checksums of the transferred bytes on P after its GPU
   writes complete and on D after the NIXL READ completes, before decode
   consumes the data. Keep the source blocks live until the comparison is
   complete. Match logical blocks through the transfer's source/destination
   mapping, rather than assuming physical block IDs match. Compare equivalent
   layouts and valid byte ranges; exclude padding and unused tokens. Record
   the registered base address and region length on both sides, the first bad
   offset, and whether data is zero, stale, or repeated from another offset.
   Use byte comparisons to investigate checksum mismatches. This requires
   instrumentation; successful-transfer metrics are not a checksum facility.
4. **Change one factor per experiment.** Keep the workload and software fixed
   while comparing registration, transport, or staging choices separately.
   Restart both engines when changing startup settings, and record the new
   registered addresses and lengths for every run. Allocation addresses can
   change across restarts, so a clean restart alone does not establish that a
   setting fixed the problem. Use the upstream reproducer when a controlled
   registration experiment is needed.

See the [UCX FAQ](https://openucx.readthedocs.io/en/master/faq.html#protocol-selection)
for protocol logging and the
[closed NIXL investigation](https://github.com/ai-dynamo/nixl/issues/2512)
for diagnostic instrumentation and a NIXL-only reproducer.

### RDMA-core truncation with >= 4 GiB-aligned GPU registrations (reported on GH200)

In [vLLM #64048](https://github.com/vllm-project/vllm/issues/64048), the reporter
observed incorrect KV contents despite successful transfers on two nodes
described as "GH200 480GB", with aarch64 and mlx5 InfiniBand. NIC firmware
32.38.3056 and 32.43.1014 were both affected. The reported stack used vLLM
0.31.0, NIXL/nixl-cu13 1.5.0 with bundled UCX, PyTorch 2.13.0+cu130, CUDA
toolkit 13.2, driver 595.58.03, and `nvidia_peermem` loaded. The model was
Qwen3-8B with TP=1, block size 32, prefix caching, `kv_buffer_device="cuda"`,
and `UCX_TLS=rc,cuda_copy,self`.

The following results belong to the reporter, not an independent validation
by vLLM. In the forced-alignment runs, a request matched when its first five
generated tokens matched decode-only output.

| Control | Reported evidence | Scope |
| ------- | ----------------- | ----- |
| Decode KV base aligned to exactly 2^32 bytes, default dma-buf registration | 0/6 requests matched; layers 0–2 matched, while layers 3–35 were incorrect over 262 blocks. | The first bad layer started beyond 4 GiB in this allocation. |
| Same forced alignment, `UCX_CUDA_COPY_DMABUF=no` on both engines | 6/6 requests and all 36 layers matched. | A workaround on the reported stack, not a driver fix. |
| Unforced KV bases aligned to 2^29–2^31 bytes, default dma-buf or `UCX_CUDA_COPY_DMABUF=no` (two starts) | 6/6 requests matched in each start; all 262 blocks matched. | A clean control with smaller base alignment. |
| CPU staging, or GPU buffers with UCX TCP | Short-prompt P/D output matched decode-only. | Separate diagnostic controls; performance can differ. |

The reporter [identified the root cause](https://github.com/vllm-project/vllm/issues/64048#issuecomment-6506101537)
in the RDMA core DMA block iterator, below vLLM, NIXL, and UCX. For contiguous
DMA blocks of 4 GiB or more, 32-bit `block_offset` and `delta` values in
`__rdma_block_iter_next()` can truncate, producing incorrect DMA addresses
and a wrapping memory registration. The upstream Linux fix,
[15fe76e23615](https://github.com/torvalds/linux/commit/15fe76e23615)
("RDMA/umem: Fix truncation for block sizes >= 4G"), changes these values to
`dma_addr_t`, is included in Linux v7.1, and is marked for stable backporting.

The reported dma-buf failure requires the GPU registration's base to be
aligned to exactly 2^k bytes, with k >= 32, in both virtual and DMA addresses,
and the registration to be longer than 2^k bytes. With a contiguous DMA
mapping that permits blocks of that size, offsets at or beyond 2^k wrap to
offset modulo 2^k, even though the transfer reports success with the full
byte count. Alignment to 2^31 was clean in all reported runs.

The reported KV allocation was layer-major, with a stride of about 1.48 GiB
per layer. With the base aligned to 2^32, layers 0–2 matched over the checked
blocks, and layer 3 was the first bad layer, starting beyond the 4 GiB offset.
The failure was observed on the dma-buf registration path;
`UCX_CUDA_COPY_DMABUF=no` avoided it through the alternative `nvidia_peermem`
registration path on the reported hosts.

The [B300/x86 follow-up](https://github.com/ai-dynamo/nixl/issues/2512#issuecomment-6467855165)
did not reproduce corruption with the same forced virtual-address alignments
(2^31, 2^32, and 2^33). A base aligned to 2^32 or more is necessary for this
failure pattern, but virtual-address alignment alone is insufficient: the
DMA block size also depends on the DMA addresses in the exported scatterlist.
These reports do not establish all affected hardware or software versions,
or show that x86 systems are immune.

#### Upgrade the active RDMA stack

The affected GH200 hosts ran Linux 6.8.0-136-generic with DOCA-OFED
26.01-1.0.0 DKMS modules; their `ib_core` still contained the truncating
implementation. Those modules replace the kernel-provided RDMA modules, so
**upgrading the kernel alone may leave the bug in place**.

Use an RDMA stack containing the upstream fix or an equivalent backport:
a DOCA-OFED release that includes it, or a fixed kernel with its in-tree
RDMA drivers. Confirm that the `ib_core` and RDMA drivers actually loaded on
both hosts include the fix; the running kernel version alone is insufficient
when external DKMS modules are installed. For example, `modinfo -n ib_core`
locates the module file selected for the running kernel; an `updates/` path
usually indicates an external DKMS/OFED module. The path alone does not prove
that the fix is present or that an updated file is already loaded. Check the
module's package or backported source and reload the fixed modules or reboot
into the fixed stack. Then repeat the KV content comparisons before removing
the workaround.

Until the active RDMA stack is fixed, the reported workaround below remains
an option, subject to its alternative-registration prerequisites.

#### Test the reported workaround

Set this in **both engines' worker environments before starting them**:

```bash
export UCX_CUDA_COPY_DMABUF=no
```

Keep the GPU KV buffer and RDMA transport settings unchanged for this test.
Verify the effective configuration, compare KV contents and output with the
baseline, and record the registration addresses after restarting.

Disabling dma-buf requires a working alternative GPU-memory registration path
to retain GPUDirect RDMA, such as a loaded `nvidia_peermem` module and a
compatible driver/RDMA stack. The reporter observed continued `rc_mlx5`
zero-copy operation, but this is not a guarantee of availability or unchanged
performance on another system. Check the selected protocol and measure
performance in your deployment. See the
[UCX GPUDirect RDMA prerequisites](https://openucx.readthedocs.io/en/master/faq.html#does-ucx-support-zero-copy-for-gpu-memory-over-rdma).

For separate diagnostic controls, change `kv_buffer_device` to `"cpu"` on both
engines to test host staging, or keep GPU buffers and select TCP:

```bash
export UCX_TLS=tcp,cuda_copy,self
unset UCX_NET_DEVICES
```

Unsetting `UCX_NET_DEVICES` removes an RDMA-only restriction such as
`mlx5_0:1`; alternatively, select a reachable Ethernet interface. Test each
control independently and record the effective settings. Restore the
original settings between experiments. Neither host staging nor TCP should
be assumed to preserve RDMA performance.

The reporter also lists registrations of at most 2 GiB, or avoiding bases
aligned to 2^32 or more, as workarounds. These require lower-level
allocation or registration changes; they are not vLLM startup settings.

When reporting results, include the baseline and changed configurations,
registered addresses and lengths, affected layers/offsets, content comparison
results, and protocol logs. The
[closed NIXL investigation](https://github.com/ai-dynamo/nixl/issues/2512)
contains the diagnostic data and a NIXL-only reproducer.

## Experimental Feature

### Heterogeneous KV Layout support

Support use case: Prefill with `LBHNC` and decode with `LBNHC` with experimental configuration

```bash
--kv-transfer-config '{..., "enable_permute_local_kv":"True"}'
```

## Metrics Reference

vLLM periodically logs a `KV Transfer metrics` line summarising NIXL transfer
activity for the last reporting interval. Example output:

```text
KV Transfer metrics: Num successful transfers=4, Avg xfer time (ms)=1.381,
P90 xfer time (ms)=2.601, Avg post time (ms)=0.672, P90 post time (ms)=0.801,
Avg MB per transfer=2.25, Throughput (MB/s)=1629.549, Avg number of descriptors=72.0,
Avg prepare time (ms)=0.124, P90 prepare time (ms)=0.157, Num failed transfers=0,
Num KV expired reqs=0, Num notifs after expiry=0, Num declined expired reads=0
```

The table below describes each field. Xfer and post times cover only the
successful transfers recorded in the current interval. Failures are reported
as interval counts in the same line and via Prometheus (see
[Prometheus metrics](#prometheus-metrics) below).

| Metric | Unit | Description |
| -------- | ------ | ------------- |
| `Num successful transfers` | count | Number of completed transfers with NIXL telemetry in the interval. |
| `Avg prepare time (ms)` | ms | Mean time to build a NIXL transfer request from descriptor indices. |
| `P90 prepare time (ms)` | ms | 90th percentile of transfer request preparation time. |
| `Avg xfer time (ms)` | ms | Mean time from submission to observed completion (`xferDuration` in NIXL telemetry), excluding preparation. |
| `P90 xfer time (ms)` | ms | 90th-percentile transfer duration. Use this to identify tail latency: a large gap between average and P90 suggests occasional stragglers (e.g., network congestion or large KV blocks). |
| `Avg post time (ms)` | ms | Mean time to submit the transfer request to the RDMA backend (`postDuration` in NIXL telemetry). This is the synchronous cost of posting work to the NIC queue (descriptor setup, etc.) before the async data movement begins. |
| `P90 post time (ms)` | ms | 90th-percentile request-posting duration. Elevated P90 here (with low xfer P90) points to overhead in submitting requests rather than in the data transfer itself. |
| `Avg MB per transfer` | MB | Mean payload size per transfer, computed as `total bytes transferred / number of transfers`. Reflects the average KV cache footprint of a single request (sequence length × layers × head dimension × dtype bytes). |
| `Throughput (MB/s)` | MB/s | Effective bandwidth over the interval: `total MB transferred / total xfer time (s)` across all successful transfers. This is aggregate throughput, not per-request bandwidth. |
| `Avg number of descriptors` | count | Mean number of NIXL memory descriptors (scatter-gather segments) submitted per transfer. More descriptors indicate more fragmented or larger KV cache allocations; very high counts can increase descriptor-registration overhead. |
| `Num failed transfers` | count | Failed NIXL transfers, handshakes, and completion notifications (`send_notif`) in the interval, grouped because all are sporadic lower-transport-layer events. |
| `Num KV expired reqs` | count | Requests whose KV blocks expired before being read. Reported separately from the failure counts above because it is an autoscaler/lease-tuning signal rather than a transport issue. |

### Prometheus metrics

In addition to the periodic log line, the following Prometheus metrics are
exported when NixlConnector is active:

| Metric name | Type | Description |
| ------------- | ------ | ------------- |
| `vllm:nixl_prepare_time_seconds` | Histogram | Time spent in each successful `make_prepped_xfer` call (seconds). |
| `vllm:nixl_xfer_time_seconds` | Histogram | Time from submission to observed completion, including post time (seconds). |
| `vllm:nixl_post_time_seconds` | Histogram | Time to submit the transfer request to the RDMA backend (seconds). |
| `vllm:nixl_bytes_transferred` | Histogram | Bytes moved per transfer. |
| `vllm:nixl_num_descriptors` | Histogram | Descriptor count per transfer. |
| `vllm:nixl_num_failed_transfers` | Counter | Cumulative count of failed NIXL KV-block transfers, including handshake and notification (`send_notif`) failures. These are grouped because all are sporadic lower-transport-layer events. |
| `vllm:nixl_num_failed_notifications` | Counter | Cumulative count of failed notifications (`send_notif`), retained for compatibility. These failures are also included in `vllm:nixl_num_failed_transfers`; do not sum the two counters. |
| `vllm:nixl_num_kv_expired_reqs` | Counter | Requests whose KV blocks expired on the prefiller before the decoder read them (tracked on the P instance). Kept separate from the failure counters above: KV expiry is an autoscaler/lease-tuning signal, not a transport issue. |
| `vllm:nixl_num_notifications_after_expiry` | Counter | Completion notifications that arrive for a request that is no longer tracked, usually because its KV lease expired first. Pull connector: counted on P, where it means the decoder may have read blocks that were already reused; each matches a "Potentially invalid KV blocks" error log. Push connector: counted on whichever instance tracks the request as neither a send nor a receive (P after the lease expired, or D after the receive completed or was abandoned); each matches an "Unrecognized request" error log. Counted per notification, not per request: each remote rank notifies separately, so with TP > 1 or heterogeneous TP one late request counts several times, and the value is not comparable to `vllm:nixl_num_kv_expired_reqs`. |
| `vllm:nixl_num_declined_expired_reads` | Counter | Remote reads the consumer declined because the producer's lease had run out before the read reached it (the blocks may have been recycled); each one is a request that follows `kv_load_failure_policy`. Tracked on the reading instance; the producer-side view is `vllm:nixl_num_kv_expired_reqs`. |

!!! tip
    High `vllm:nixl_num_kv_expired_reqs` indicates that the prefiller's lease
    duration (`kv_lease_duration`) is too short for your network or workload.
    Increase it via `--kv-transfer-config '{"kv_connector_extra_config":
    {"kv_lease_duration": <seconds>}}'`.

## Example Scripts/Code

Refer to these example scripts in the vLLM repository:

- [run_accuracy_test.sh](../../tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh)
- [toy_proxy_server.py](../../tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)
- [test_accuracy.py](../../tests/v1/kv_connector/nixl_integration/test_accuracy.py)
