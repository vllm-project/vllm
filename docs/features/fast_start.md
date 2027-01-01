# Fast Start

vLLM speeds up engine startup along two complementary axes by reusing post-processed, sharded GPU weights instead of reloading and re-quantizing checkpoints from disk:

| Mechanism | Scope | Transport | Primary Use Case |
| --- | --- | --- | --- |
| **Same-Host IPC Restart (`WeightVault`)** | Same host | Local AF_UNIX + VMM/memfd FDs | Zero-copy warm restarts without reloading from disk |
| **Cross-Node Replication (`ModelShare`)** | Cross-node | TCP JSON control + Mooncake RDMA | Fast horizontal scale-out from live replicas |

![vLLM Fast Start Architecture](../assets/features/fast_start/architecture.svg)

## Same-Host IPC Restart (`WeightVault`)

`vllm preload` launches a single-process, **zero-CUDA** `WeightVault` server that holds exported CUDA/HIP VMM (GPU) and Linux memfd (pinned CPU) file descriptors across engine restarts.

- **One-time cold deposit**: on a cache miss, the engine loads and post-processes weights from disk, rebinds them into VMM/memfd storages in place, and sends the FDs to `WeightVault` once (`put`).
- **Repeatable zero-copy restarts**: on every subsequent restart (even after a crash), the engine validates `WeightCacheKey`, accounts for externally held weight memory in its GPU budget, and maps the resident FDs directly (`get`).
- **Zero-CUDA keepalive**: `WeightVault` holds only OS file descriptors (no CUDA context, no model code); stopping it releases all GPU memory immediately.

### Quick Start

```bash
# 1. Start the zero-CUDA WeightVault
vllm preload

# 2. Cold start deposits weights once; subsequent restarts map them zero-copy
vllm serve Qwen/Qwen4-35B-A3B \
    --tensor-parallel-size 4 \
    --load-format ipc_cache
```

### Key Options (`--model-loader-extra-config`)

| Option | Default | Description |
| --- | --- | --- |
| `socket_dir` | Per-user temp dir | Directory holding `vllm_weight_vault.sock` (match `--weight-cache-socket-dir`) |
| `socket_path` | Auto | Explicit Unix socket path for `WeightVault` |
| `fallback` | `true` | Fall back to disk on miss/mismatch; set `false` to require a vault hit |
| `connect_timeout_s` | `5.0` | Timeout in seconds for vault memory queries |
| `state_timeout_s` | `300.0` | Timeout in seconds for fetching or depositing weight FDs |

See [vllm preload](../cli/preload.md) for the full CLI reference.

### Restarts and Configuration Changes

What an engine does at startup depends on the vault:

| The vault | The engine |
| --- | --- |
| Holds matching weights | Maps them and logs `Mapped <N> tensors from the weight vault via zero-copy sharing`. |
| Is empty | Loads from disk, stores the weights and logs `Deposited <N> tensors into the weight vault`. |
| Holds weights of another model or configuration | Discards them, then loads from disk and stores its own. |
| Is not running | Loads from disk. The weights are only stored if the vault is up by the time loading finishes, so start the vault first. |

A different revision, dtype, quantization, parallel size, kernel backend or vLLM version counts as another configuration.

- The weights stay in GPU memory after the engine exits. Stop `vllm preload` to free them.
- A restarted vault is empty. Engines that are already running are not affected, and the next one to start loads from disk again.
- The vault keeps one set of weights per GPU, plus one for a cached draft model. Engines with different models or configurations on the same GPU replace each other's weights, so give each one its own vault with a separate `--weight-cache-socket-dir`.
- Leave `fallback` at `true` for engines that restart automatically. With `false`, an engine fails whenever the vault is empty, including on the first start.
- For multi-node deployments, run one `vllm preload` on each node.

### Containers

The vault can run in its own container. It needs no GPU and no shared IPC or PID namespace, only a directory for the socket that both containers mount. Run both from the same image and as the same user. See the [Docker](../deployment/docker.md#keep-model-weights-in-gpu-memory-across-engine-restarts) and [Kubernetes](../deployment/k8s.md#keep-model-weights-in-gpu-memory-across-engine-restarts) examples.

### Quantized Models

Not all quantized weights can be reused after a restart. The following combinations are supported, FP8 and MXFP8 only with dense models:

| Weights | Engine options | GPUs |
| --- | --- | --- |
| FP8 from ModelOpt or compressed-tensors, or online `fp8_per_tensor` and `fp8_per_channel` | `--linear-backend cutlass` | Ada or newer; Hopper or newer for block-wise scales |
| Online `fp8_per_block` | `--linear-backend cutlass` | Blackwell |
| Online `mxfp8` | `--linear-backend flashinfer_cutlass` | Blackwell |
| ModelOpt NVFP4, including MoE models | `--linear-backend cutlass --moe-backend cutlass` | Blackwell |
| Kimi K3 (MXFP4) | None | Data-center Blackwell |

Dense models with native `fp8` weights should also work without extra options, as should dense AWQ, GPTQ and compressed-tensors W4A16 models with `--linear-backend marlin`.

Check your model before you turn on automatic restarts:

1. Start the vault and the engine. If the engine logs `Could not deposit model into weight vault (...)`, the weights cannot be stored. The engine runs normally, but loads from disk on every start.
2. Restart the engine and send a request. If either fails, the stored weights cannot be reused, and later starts will fail too. Remove `--load-format ipc_cache` and stop the vault.

### Troubleshooting

| Message | Cause and fix |
| --- | --- |
| `Weight vault RPC ... failed on <path>`, ending in `No such file or directory` or `Connection refused` | No vault is running at that path. Start `vllm preload`, and check that its `--weight-cache-socket-dir` is the engine's `socket_dir`. Between containers, this directory has to be on a shared volume. |
| `Weight vault RPC 'put' failed on <path>`, while the vault logs `Weight vault client disconnected or timed out` | The vault probably ran out of file descriptors, which can happen with hundreds of GiB of weights. Raise its open file limit, with `ulimit -n 65536` or Docker's `--ulimit nofile=65536:65536`. |
| `Socket directory ... is not owned by the current user` | The vault and the engine run as different users, or the directory already belonged to someone else. Use the same user, and a directory that `vllm preload` creates itself. |
| `Vault locked: <path>` | Another `vllm preload` already uses this directory. One vault is enough for all GPUs of a host. |
| `pre-processed weights require ...` when an engine restarts | The stored weights cannot be reused with this kernel backend. See [Quantized Models](#quantized-models). |
| The engine loads from disk although the vault held its weights | Its configuration differs from that of the engine that stored them, so it replaced them. To find the difference, start the earlier configuration again, then the new one with `"fallback": false`. The new one fails with `WeightCacheKey mismatch: [...]`, which names the fields that differ. |

## Cross-Node Engine Replication (`ModelShare`)

`ModelShare` replicates post-processed GPU weights directly from a live donor engine to a starting receiver engine over RDMA, optionally syncing warmup caches (compiled artifacts and FlashInfer autotune tables).

- **Dual-role scale-out (`Receiver → Donor`)**: `export` defaults to `true`, so once a receiver finishes warmup it automatically starts serving downstream replicas (`Node A → Node B → Node C ...`).
- **Direct GPU-to-GPU RDMA**: peers authenticate over TCP JSON with a shared secret, verify `WeightCacheKey`, and transfer weights via Mooncake RDMA with async overlap during model initialization.
- **Warmup cache sync**: setting `warmup_cache_stores` (e.g. `["mooncake"]`) pushes and pulls compilation artifacts and FlashInfer autotune tables across nodes.
- **In-place weight reload**: engines running with `export=false` support in-place `reload_weights` (for example after level-2 sleep/wake) from a live peer while preserving tensor virtual addresses and captured CUDA graphs, falling back to disk when `fallback=true`.

### Quick Start (Chained Replication)

```bash
# Node A (Initial Donor)
vllm serve Qwen/Qwen4-35B-A3B \
    --tensor-parallel-size 4 \
    --model-share-config '{"export": true, "port": 29700, "token": "secret"}'

# Node B (Receiver from Node A, and Donor for downstream nodes via default export=true)
vllm serve Qwen/Qwen4-35B-A3B \
    --tensor-parallel-size 4 \
    --load-format model_share \
    --model-share-config '{"peers": ["<node-a>:29700"], "export": true, "port": 29700, "token": "secret"}'

# Node C (Can replicate from Node B or Node A; set export=false for leaf replicas)
vllm serve Qwen/Qwen4-35B-A3B \
    --tensor-parallel-size 4 \
    --load-format model_share \
    --model-share-config '{"peers": ["<node-b>:29700"], "export": false, "token": "secret"}'
```

### Key Options (`--model-share-config`)

| Option | Default | Description |
| --- | --- | --- |
| `peers` | `[]` | Donor `host:base_port` addresses (JSON list or CSV) |
| `export` | `true` | Serve this engine's post-processed weights to peers after warmup |
| `port` | `29700` | Base TCP port for this engine's control plane (per-rank offset) |
| `token` / `token_file` | `None` | Shared secret for peer authentication (`token_file` with mode `0600` recommended) |
| `fallback` | `true` | Fall back to disk if no peer is reachable or compatible |
| `ranks_per_node` | Auto | Ranks per donor node when mapping multi-node peers |
| `warmup_cache_stores` | `[]` | Shared warmup cache backends (e.g. `["mooncake"]`) |

## Combining `WeightVault` and `ModelShare`

Use both together so existing hosts get zero-copy local restarts **and** act as live RDMA donors for scaling-out hosts:

```bash
# Node A: local zero-copy restart via WeightVault + RDMA donor for new nodes
vllm preload
vllm serve Qwen/Qwen4-35B-A3B \
    --tensor-parallel-size 4 \
    --load-format ipc_cache \
    --model-share-config '{"export": true, "port": 29700, "token_file": "/path/to/token", "warmup_cache_stores": ["mooncake"]}'

# Node B: scale out from Node A over RDMA (and export for Node C)
vllm serve Qwen/Qwen4-35B-A3B \
    --tensor-parallel-size 4 \
    --load-format model_share \
    --model-share-config '{"peers": ["<node-a>:29700"], "export": true, "port": 29700, "token_file": "/path/to/token", "warmup_cache_stores": ["mooncake"]}'
```

## Requirements and Limitations

- **Platforms**: CUDA and ROCm on Linux (VMM and memfd support required).
- **Parallelism**: supports TP, PP, DP, and EP; speculative EAGLE draft models are supported as a separate `WeightVault` role (`draft`).
- **Fingerprint matching**: `WeightCacheKey` must match across checkpoint metadata, parallelism, dtype, quantization, kernel backends, and vLLM version.
- **Unsupported features**: EPLB, elastic EP, Engram `peer_group_size > 0`, quantization methods without `supports_pre_processed_weights`, and sleep mode (with `model_share` export).
- **Security**: `WeightVault` restricts its local Unix socket directory/file to the owning user (`0700`/`0600`, `SO_PEERCRED`); `ModelShare` authenticates cross-node JSON control messages with a shared secret (`token` / `token_file`).
