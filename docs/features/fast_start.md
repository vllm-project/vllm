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

## Cross-Node Engine Replication (`ModelShare`)

`ModelShare` replicates post-processed GPU weights directly from a live donor engine to a starting receiver engine over RDMA, optionally syncing warmup caches (compiled artifacts and FlashInfer autotune tables).

- **Dual-role scale-out (`Receiver → Donor`)**: `export` defaults to `true`, so once a receiver finishes warmup it automatically starts serving downstream replicas (`Node A → Node B → Node C ...`).
- **Direct GPU-to-GPU RDMA**: peers authenticate over TCP JSON with a shared secret, verify `WeightCacheKey`, and transfer weights via Mooncake RDMA with async overlap during model initialization.
- **Warmup cache sync**: setting `warmup_cache_stores` (e.g. `["mooncake"]`) pushes and pulls FlashInfer autotune tables and compiled cache bundles (`FLASHINFER_CUBIN_DIR`, `FLASHINFER_WORKSPACE_BASE`, and `TRITON_CACHE_DIR`, plus `DG_JIT_CACHE_DIR` and `TILELANG_CACHE_DIR` on CUDA, using the first (writable) directory when `os.pathsep`-delimited paths are configured) across nodes.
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
