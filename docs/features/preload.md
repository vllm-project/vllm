# Preload

vLLM's preload feature keeps model weights in GPU memory across engine restarts. A weight cache daemon per GPU loads and post-processes its shard once and serves it to engines over a Unix domain socket. An engine started with `--load-format ipc_cache` maps the daemon's GPU memory instead of loading the weights from disk. This cuts the weight-loading part of a restart from minutes to seconds and keeps a single copy of the weights on each GPU. If no daemon is reachable, or its weights do not match the engine's configuration, the engine loads from disk as usual.

The daemons can also run the FlashInfer autotune pass at preload time, share warmup caches with other daemons, and fill their shards from a replica that is already loaded.

## Requirements

- **Platform**: CUDA or ROCm. Other platforms raise `UnsupportedPlatformForIPCError`, even when fallback is enabled.
- **Same node and user**: the daemon serves over a Unix domain socket, and its sharing handles work only on the node that created them. The daemon and the engine must run as the same user.
- **Same version and arguments**: run the same vLLM version on both sides, and pass `vllm preload` the engine arguments you pass `vllm serve`. Otherwise the engine falls back to disk; [How it works](#how-it-works) lists what must match.
- **Quantization**: every quantization method in the model must support loading pre-processed weights. Unsupported methods raise `UnsupportedQuantForIPCError` when the daemon starts. See [Quantization support](#quantization-support).
- **Sleep mode**: do not use [sleep mode](sleep_mode.md) with the `ipc_cache` loader. The weights live in the daemon's allocations, so the engine cannot offload them.
- **Parallelism**: tensor, pipeline, expert and data parallelism are supported, including across nodes. Expert parallel load balancing (`--enable-eplb`) is not supported.

## Quick start

1. Start one daemon per GPU. Pass the engine arguments, such as model, dtype, quantization and parallelism, that you will pass to `vllm serve`:

    ```bash
    vllm preload --model meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 4
    ```

    Each daemon loads and post-processes its shard, runs the [FlashInfer autotune pass](#preloading-the-flashinfer-autotune-cache) where it applies, and only then binds its socket. `vllm preload` logs `Weight cache daemon READY` once every rank is serving.

2. Start the engine with the `ipc_cache` load format:

    ```bash
    vllm serve meta-llama/Llama-3.1-8B-Instruct \
        --tensor-parallel-size 4 \
        --load-format ipc_cache
    ```

    On success the engine logs `Mapped <N> tensors from the weight cache daemon via zero-copy sharing`. If the daemon is not ready, it logs `Weight cache unusable (...); falling back to disk loading` and loads from disk.

3. After an engine restart, run the same `vllm serve` command. The engine maps the weights from the daemon again.

The daemons must keep running for as long as engines use them. `SIGINT` or `SIGTERM` to `vllm preload` stops all ranks. The daemons themselves load from disk, or from a [peer replica](#seeding-a-replica-from-another), so passing `--load-format ipc_cache` to `vllm preload` is an error.

!!! tip "Start order"
    An engine that starts before the daemon is ready falls back to disk and keeps its own copy of the weights next to the daemon's. Wait for the [health endpoint](#health-endpoint) or the `READY` log line before you start the engine, or disable the fallback so that the engine waits for the daemon:

    ```bash
    vllm serve ... --load-format ipc_cache \
        --model-loader-extra-config '{"fallback": false}'
    ```

    With `fallback` disabled, the engine retries for up to `state_timeout_s`, 300 seconds by default, and fails if the daemon is still not ready. Set it above the daemon's load and tuning time.

## Local sharing backends

The daemon's `--weight-cache-backend` option selects how it holds and shares its GPU memory:

| Backend | Storage and sharing | Platforms |
| --- | --- | --- |
| `torch_ipc` (default) | PyTorch CUDA IPC handles sent over the Unix socket | CUDA and ROCm |
| `vmm_ipc` | CUDA/HIP VMM allocations exported as POSIX file descriptors and passed over the Unix socket | CUDA and ROCm on Linux |

```bash
vllm preload --model /path/to/model --weight-cache-backend vmm_ipc
vllm serve /path/to/model --load-format ipc_cache
```

The engine takes no backend option: it uses the backend the daemon names in its response. Both backends support zero-copy loading, [seeding a replica](#seeding-a-replica-from-another) and the [Qwen4Exp PLE offload](#qwen4exp-ple-offload).

After warmup, `vmm_ipc` copies the weights into exportable `cuMemCreate` or `hipMemCreate` allocations. It packs consecutive storages into allocations of up to 1 GiB, gives a larger storage an allocation of its own, and rounds every allocation up to the driver's granularity. The engine counts that padding once per allocation in its [memory budget](#gpu-memory-accounting). With either backend, pinned CPU storages are shared through Linux memfds, and other CPU tensors are sent by value.

## Preloading the FlashInfer autotune cache

FlashInfer has several implementations of each operation and picks one by benchmarking them. vLLM runs this pass during kernel warmup and stores the result per rank in the on-disk FlashInfer autotune cache, under `VLLM_CACHE_ROOT` or `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`, so a later engine with the same configuration loads the tuned configs instead of profiling again. Normally the first serving engine pays for the pass, and on a large MoE model it takes most of the startup time that remains once the weights come from the daemon.

`vllm preload` pays for it at preload time instead. After loading, each daemon runs the autotune pass in place, profiling dummy runs against the shard it holds, and writes the cache before it binds its socket. Each rank logs `tuned FlashInfer; the tuned configs are in the on-disk autotune cache` when it finishes.

The pass runs where the engine's own autotune runs: FlashInfer must be installed and the GPU must be Hopper (compute capability 9.0) or newer. Pass `--disable-flashinfer-autotune` to skip it. A failure in the pass is fatal: the daemon rank exits and `vllm preload` stops the other ranks.

An engine reuses the tuned configs only when its configuration matches the daemon's, so pass `vllm preload` and `vllm serve` the same arguments. `vllm preload` builds its configuration with the batch size defaults of `vllm serve`. An engine created through the offline `LLM` class uses other defaults and tunes again. The cache key leaves out the load format and other launch settings that don't change what FlashInfer tunes, such as `--enable-sleep-mode` and `--language-model-only`, and includes FlashInfer's own environment metadata (library versions and GPU name).

The daemon and the engine must read the same cache location. Set `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` to the same path for both to pin it, and in Docker put that path on a volume both containers mount, as shown in [Docker](#docker). Each process logs the location it uses, as `Using FlashInfer autotune cache file: <path>` or `Using FlashInfer managed autotune cache (root=<path>)`.

With MTP, EAGLE or EAGLE3 speculative decoding, both daemon groups skip the pass: the target cannot run the drafter's dummy passes, and a table tuned on the draft model would be keyed on the draft's configuration, which no engine looks up. The first engine tunes and fills the cache instead. Otherwise, tuning runs across the daemons' world group, including across nodes and DP ranks.

A single-rank deployment uses FlashInfer's managed autotune store when the installed FlashInfer provides it. That store is neither seeded between daemons nor published to shared stores, so each single-rank daemon tunes locally.

Autotuning cannot overlap the weight load: it picks a tactic by timing candidates, so tuning while weights are still being copied onto the same GPU would measure the wrong thing. To download FlashInfer's kernels once per machine rather than at each start, prefetch them with `python -m flashinfer download-cubin`. It fetches the whole cubin set, so run it when building an image, not on a serving node.

### Seeding warmup caches between daemons (D2D)

A new daemon replica, such as a node joining a fleet or a restarted preload group, would normally pay for the autotune pass itself. With a seed source configured, each daemon rank fetches its rank-matched warmup caches from the source replica over an authenticated TCP control plane before tuning, validates them and installs them into its own on-disk cache, so its warmup skips the profiling sweep. Any failure, such as an unreachable source, a missing cache or an incompatible table, falls back to local tuning.

Source replica:

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json \
vllm preload --model /path/to/model --tensor-parallel-size 4 \
    --seed-listen-host 0.0.0.0 --seed-listen-port 29600 \
    --seed-token "$TOKEN" --warmup-cache-stores mooncake
```

Mirror replica, possibly on another node:

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json \
vllm preload --model /path/to/model --tensor-parallel-size 4 \
    --seed-source-host <source-host> --seed-source-port 29600 \
    --seed-token "$TOKEN" --warmup-cache-stores mooncake
```

Each rank binds and dials `base_port + group offset + its global rank`, so one `host:base_port` pair covers a whole single-node replica, including the draft daemon group when speculative decoding is configured. The `MOONCAKE_CONFIG_PATH` and `--warmup-cache-stores` options in these examples enable compiled-cache reuse; seeding only the autotune tables does not need them.

Start the source with the listener flags from the beginning, because a running daemon cannot enable them later. Its listener starts only after its daemons have loaded and tuned, so wait for the source replica to report ready before you start a mirror. The mirror must use the same engine arguments as the source, because the source looks up the autotune table by configuration hash. `--seed-source-host` names one host, which covers a single-node source. For a source replica that spans nodes, point each node's launcher at the source node that serves the same global ranks. [Weight seeding](#seeding-a-replica-from-another) takes one address per source node and seeds the warmup caches from it as well.

For autotune tables, the exchange is keyed by the on-disk cache layout: a request names the cache by kind, configuration hash, DP rank and world rank, and the source resolves it to files under its cache root. Before installing, the target rejects a table whose FlashInfer environment metadata, such as the GPU or the CUDA and cuDNN versions, differs from its own: FlashInfer would refuse to load it, and the conflict would make every start tune again. Tables can be shared across vLLM versions as long as the configuration hash matches.

Compiled-cache reuse requires the same Store configuration on the source and the target. After warmup, a daemon that did not adopt a bundle publishes its own as `vllm-warmup-cache/compile_cache/<config-hash>/bundle.tar`. A target first looks up its own key in the Store, which needs no live source (see [Sharing warmup caches through Mooncake](#sharing-warmup-caches-through-mooncake-optional)). On a miss it asks the D2D source, whose authenticated response carries the bundle key, byte length and SHA256 digest rather than the bundle itself. The target fetches that bundle from the Store and verifies its length and digest. Either way, the bundle is installed before model loading. While the source is unreachable, the target retries once a second for up to 300 seconds before it loads the model. A Store miss or error, an invalid or incompatible bundle, or a D2D failure falls back to local compilation.

The bundle holds the cache roots set through `FLASHINFER_CUBIN_DIR` and `FLASHINFER_WORKSPACE_BASE`, plus `TRITON_CACHE_DIR` on ROCm, so set the same variables on the source and the target. A daemon bundles compiled caches only when a shared Store is configured and at least one of these variables is set. If collecting or publishing the bundle fails, for example because the cache exceeds the 8 GiB limit, the daemon logs a warning and keeps serving model weights. It then advertises no compiled bundle, so targets compile locally. Invalid Store configuration and Store initialization errors remain startup errors.

A mirror rank logs `Adopted remote flashinfer_autotune seed` when it installs an autotune table from the source and `Adopted remote compile cache before model loading` when it installs a compiled bundle. See [Troubleshooting](#troubleshooting) for the messages it logs when it falls back.

### Sharing warmup caches through Mooncake (optional)

Shared stores are an alternative to D2D seeding for autotune tables and compiled caches, and let a new node fetch them even when no source replica is online. `--warmup-cache-stores` takes a comma-separated list of store backends. The `mooncake` backend uses a [Mooncake](https://github.com/kvcache-ai/Mooncake) distributed store. Point `MOONCAKE_CONFIG_PATH` at the same JSON configuration used by [MooncakeStoreConnector](mooncake_store_connector_usage.md#configure-mooncake):

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json \
vllm preload --model /path/to/model --tensor-parallel-size 4 \
    --warmup-cache-stores mooncake
```

After tuning, each daemon publishes its per-rank autotune table to every configured store under keys of the form `vllm-warmup-cache/<kind>/<config-hash>/<filename>`, in addition to writing its local disk cache. The local disk is always the first tier, and the stores listed in `--warmup-cache-stores` follow it in list order: reads take the first tier that hits, and writes go to all of them. During warmup, a daemon pulls its table from the shared stores first, in list order. When no store has it, or none is configured, it falls back to D2D seeding from a live source daemon, and finally tunes in place. Stores come first because they are built for read fan-out, while a D2D fetch makes a busy peer serve the same bytes. For autotune tables, this covers a cold start with no live source daemon and nodes whose cache root is ephemeral. When serving peers, a daemon answers from the same chain: disk first, then the stores. Whatever it fetches is validated and installed to the local disk cache as usual. A misspelled store name or a store that cannot be configured fails daemon startup. At runtime, store operations are best-effort and never block warmup.

Compiled caches travel the same way. After warmup, a daemon bundles the cache roots that the deployment sets through `FLASHINFER_CUBIN_DIR` and `FLASHINFER_WORKSPACE_BASE`, plus `TRITON_CACHE_DIR` on ROCm. It publishes the bundle under a key derived from its configuration, cache roots, rank, device and PyTorch version, plus the Triton and AITER versions when the Triton root is set. A later daemon with the same key installs the bundle before model loading, with no source daemon online. A root whose variable is unset is not shared. The first bundle published under a key stays until the store drops it. Two daemons that publish the same key at once can both advertise their own bundle; a D2D target of the one that lost fails the checksum and compiles locally.

On ROCm, the daemon also runs the AITER GEMM warmup before bundling when `enable_rocm_aiter_gemm_warmup` (off by default) and `TRITON_CACHE_DIR` are set, so the Triton kernels AITER compiles are shared. Over an adopted bundle, the warmup finds them already compiled. Point `TRITON_CACHE_DIR` at the same directory for the daemon and its engines:

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json \
TRITON_CACHE_DIR=/path/to/triton_cache VLLM_ROCM_USE_AITER=1 \
vllm preload --model /path/to/model \
    --kernel-config '{"enable_rocm_aiter_gemm_warmup": true}' \
    --warmup-cache-stores mooncake
```

The bundle is a snapshot of the cache roots, so it holds whatever is in `TRITON_CACHE_DIR` when the daemon bundles: its own warmup's kernels, and any kernels that an engine sharing the directory compiled earlier. The daemon never compiles the kernels that only an engine runs, such as attention (it has no KV cache) and sampling, so a first bundle does not hold those. AITER's own JIT modules (`AITER_JIT_DIR`) are not shared either: an image that prebuilds them ships them with the installation, and a source install rebuilds them on each node.

Only dense models have been measured. The daemon sweeps the GEMM shapes as a profile pass, so its dummy tokens reach the experts, which an engine's own warmup does not do; the two can compile different kernels on a MoE model.

Prefer the `standalone-store` topology for this use case. In `embedded` mode every daemon contributes `global_segment_size` of host memory to the pool, which is hard to justify for kilobyte-sized JSON artifacts. Compiled bundles are far larger, tens of MiB for a Triton cache, so size the store for them when a cache root is set.

The store is a trust boundary: any writer in the Mooncake cluster can influence the autotune tables and compiled bundles that other nodes load. A bundle keyed on the configuration cannot be checked against a digest the way a source's descriptor is, so a daemon installs whatever the store holds under its key. Every bundled root can carry host code: Triton's `hip_utils` extension module in `TRITON_CACHE_DIR` and FlashInfer's JIT-compiled libraries in `FLASHINFER_WORKSPACE_BASE` load into the daemon and engine processes, so a store writer reaches those processes, not only their GPU kernels. Only point daemons at a trusted deployment.

## Seeding a replica from another

A second replica's daemons can fill their shards from a replica that is already loaded, instead of reading the checkpoint again. A mirror daemon is an ordinary weight cache daemon: it forms its own world group and rendezvous like any preload, with the same multi-node `--weight-cache-master-port` requirements, and builds the model itself, so the model's config files must be present locally. It never reads the safetensors: it pulls the post-processed, TP-sharded weights from its rank-matched source daemon.

With `--weight-cache-seed` set and no `--seed-source-*` flags, each mirror daemon also seeds its [warmup caches](#seeding-warmup-caches-between-daemons-d2d) from its weights source, so the new replica's first engine skips the autotune pass as well. If the source has no cache to send, for example because autotuning is disabled or it uses the single-rank managed store, the mirror tunes in place and fills its local cache like any other daemon.

The address form selects how the weights move. Unix socket paths copy through the source's local sharing handles on one host (`peer_ipc`):

```bash
# Source replica on GPUs 0-3, already serving
vllm preload --model /path/to/model --tensor-parallel-size 4 \
    --weight-cache-socket-dir /run/vllm-a

# Mirror replica, filled from the source (it lands on the free GPUs 4-7)
vllm preload --model /path/to/model --tensor-parallel-size 4 \
    --weight-cache-socket-dir /run/vllm-b \
    --weight-cache-seed /run/vllm-a/vllm_weight_cache_<hash0>.sock,/run/vllm-a/vllm_weight_cache_<hash1>.sock,/run/vllm-a/vllm_weight_cache_<hash2>.sock,/run/vllm-a/vllm_weight_cache_<hash3>.sock
```

`--weight-cache-seed` takes one source target socket per local GPU, in device order, and rank *i* of the mirror is filled from rank *i* of the source. The fingerprints are compared first, so a mismatched pairing is rejected rather than mirroring the wrong shard. With speculative decoding, pass the target sockets; each draft daemon uses the corresponding `*_draft.sock` path. The sockets are in the source's `--weight-cache-socket-dir`, one per GPU, named from a hash of the GPU's UUID. The mirror fetches each source rank's manifest over the same owner-verified Unix socket, so no token or network listener is involved. A mirror on a host without the checkpoint's safetensors cannot fingerprint them, so it matches the source by its `--model` path instead, as an engine without the files matches its daemon. Give both sides the same `--model` in that case.

A same-host mirror must see every GPU, because it opens the source's sharing handles on the source's GPUs. The launcher places the mirror's ranks on the GPUs the source does not use: it learns the source's GPU UUIDs from its sockets and takes the remaining indices in order, so no placement flag is needed, and any source placement works, not only a leading block of GPUs. Do not remap devices with `CUDA_VISIBLE_DEVICES`; the mirror refuses a handle that would land on the wrong physical GPU.

`rdma` pulls through the Mooncake TransferEngine and is the mover for a source on another host. The source has to expose its daemon-to-daemon listener, and both sides need the same shared token:

```bash
# Single-node source host
vllm preload --model /path/to/model --tensor-parallel-size 8 \
    --seed-listen-host 0.0.0.0 --seed-listen-port 29700 \
    --seed-token "$TOKEN"

# Single-node mirror host
vllm preload --model /path/to/model --tensor-parallel-size 8 \
    --weight-cache-seed 10.0.0.1:29700 --seed-token "$TOKEN"
```

For a multi-node source, pass one `host:base_port` per source node, comma separated in `node_rank` order, for example `10.0.0.1:29700,10.0.0.2:29700`. The source and the mirror must be homogeneous: the same node count, parallel layout and rank placement, so that every mirror rank has a rank-matched source. Each mirror node selects the address at its own `node_rank`, then each rank dials `base_port + group offset + its global rank`. The draft daemon group's listeners sit past the target group's port block on every source node, so the selected address seeds the draft group too. Write an IPv6 source as `[address]:base_port`. Do not mix remote addresses with Unix socket paths in one list. The remote form pulls over Mooncake RDMA and requires `--seed-token`.

`peer_ipc` cannot cross hosts, because local sharing handles are node-local, and `rdma` requires Mooncake on both sides. A mirror copies the weights into its own memory, so it does not depend on the source once it has loaded. Each outstanding copy holds a lease on the source until the mirror acknowledges it, and a source that shuts down gracefully waits for these acknowledgements before it frees its weight memory, up to the timeout under [Daemon lifecycle](#daemon-lifecycle).

!!! warning
    The remote control plane accepts JSON seed requests after authenticating the shared token; it never uses pickle. The connection is unencrypted, so use it only on a trusted network and keep the token secret. Exporting IPC handles remains a local operation over the owner-verified Unix socket.

## Copying weights from a running engine (`model_share`)

`--load-format model_share` copies a running `vllm serve` engine's post-processed weights over Mooncake RDMA, without a daemon. Setting `--model-share-config.peers` selects `model_share` automatically when `--load-format` is `auto`. After warmup, an engine exports its weights for later replicas on `port + device_index`, or `port + (rank % ranks_per_node)` when `ranks_per_node` is set.

```bash
# Source engine
vllm serve <model> --tensor-parallel-size 8 \
    --model-share-config.token_file /run/secrets/token

# Target engine: pulls over RDMA, then exports to later replicas
vllm serve <model> --tensor-parallel-size 8 \
    --model-share-config.peers <source-host>:29700 \
    --model-share-config.token_file /run/secrets/token
```

| Option | Default | Description |
| --- | ------- | ----------- |
| `peers` | none | Source `host:base_port` addresses, one per source node, as a list or comma separated. |
| `ranks_per_node` | the visible device count | Global ranks per source node. |
| `export` | `true` | Export the post-processed weights after loading for other engines to copy. |
| `port` | `29700` | Base TCP port of this engine's export listener. |
| `token_file` | none | File holding the shared secret, recommended mode `0600`. |
| `token` | none | The shared secret inline. Set `token_file` or `token`, not both. |
| `fallback` | `true` | Load from disk when no peer can serve the weights. |
| `warmup_cache_stores` | none | Shared warmup cache stores, such as `mooncake`, configured through `MOONCAKE_CONFIG_PATH`. The engine pulls the caches before loading and warmup and pushes them after warmup. See [Sharing warmup caches through Mooncake](#sharing-warmup-caches-through-mooncake-optional) for the store requirements and trust boundary. |

Exporting and pulling both require the shared secret. EPLB and elastic EP are not supported, an exporting engine cannot use sleep mode, and draft models load from disk. The control plane is unencrypted JSON authenticated by the shared secret, so use it only on a trusted network.

## How it works

1. Each daemon loads its shard with the regular loader and runs quantization post-processing and warmup, including the autotune pass where it applies. It then keeps only the storages of the final parameters and buffers, which it shares through the selected backend, and frees the rest of its startup memory. It binds a Unix socket named after its GPU's UUID. An engine worker connects to the socket of the GPU it runs on, so the order of `CUDA_VISIBLE_DEVICES` does not matter.
2. An engine started with `--load-format ipc_cache` builds its model on the meta device and asks the daemon for its weights. Before anything is sent, the daemon compares the engine's fingerprint of the weights with its own. The fingerprint covers:
    - the checkpoint content, hashed from the safetensors metadata so that identical weights in different directories still match, or the model path when the files are not local
    - the model architecture, revision and dtype, the quantization method and configuration, and the text RoPE parameters
    - the TP and PP size and rank, the DP size and rank for MoE models, expert parallelism and the expert placement strategy
    - the MoE and linear kernel backends, including per-quantization linear backends
    - the KV cache dtype and its skip layers, the sliding window cache dtype and the indexer KV cache dtype
    - the multimodal options that skip model components: `--language-model-only`, `--mm-encoder-only` and modalities limited to zero items with `--limit-mm-per-prompt`
    - the Engram CPU offload and DP sharing options
    - the vLLM version

    On a mismatch the daemon names the differing fields, and the engine falls back to disk loading, or fails if `fallback` is disabled. The engine also checks that the daemon's GPU UUID matches its own device.
3. The daemon sends a sharing handle for each storage, and the engine maps them and rebuilds every tensor view from the daemon's manifest. Tied weights, such as `lm_head.weight` sharing storage with `embed_tokens.weight`, keep their shared identity. The engine then runs post-processing without the tensor transforms, which only rebuilds Python-side state such as the MoE kernel selection.

### GPU memory accounting

The daemon allocates the weights. The engine asks the daemon how much GPU memory its exported weights occupy and counts it toward its own budget, so `--gpu-memory-utilization` keeps its usual meaning: a cap on the weights and the KV cache together, including the daemon's weights. On CUDA and ROCm the engine sizes the KV cache from the memory that is free after warmup and the cap defaults to 1.0, so it normally needs no tuning; see [GPU Memory Utilization](../configuration/optimization.md#gpu-memory-utilization). The engine logs the split as `Weights are held outside this process: ...`. If the daemon's weights alone exceed an explicit cap, startup fails with `Externally held weights ... exceed the desired GPU memory utilization`, and the fix is a higher `--gpu-memory-utilization`. The engine counts only the weights it maps, not the rest of the daemon's memory.

If IPC loading falls back to disk, the engine stops counting the daemon's weights, sizes the KV cache from the weights it loaded itself, and logs `Updated engine memory budget after disk fallback`. The resulting budget must still fit in the free GPU memory, and the daemon keeps its weights, so the GPU holds two copies.

The autotune pass needs transient activation memory on top of the weights. After loading and warmup, the daemon frees the transient allocations, tears down its process groups and, on CUDA, releases the cached cuBLAS workspaces, which would otherwise hold GPU memory for as long as the daemon runs. Each rank logs how much memory this returned as `released startup resources (<N> GiB freed)`.

## Health endpoint

`--weight-cache-health-port` makes `vllm preload` serve an HTTP endpoint for orchestrators:

```bash
vllm preload --model meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 4 \
    --weight-cache-health-port 8001
```

`GET /health` returns `200` once every local daemon that serves a model is serving, including the draft group with speculative decoding, and `503` before that. If a rank exits, `vllm preload` shuts down the other ranks and the endpoint and exits with a nonzero status. The endpoint binds to `0.0.0.0`, or to `--weight-cache-health-host` if set. Without a port, it is disabled.

## Docker

Run the daemon and the engine as separate containers. The daemon container is long-lived. The engine container can restart without losing the cached weights. With the default `torch_ipc` backend, the containers need the following:

| Requirement | Reason |
| --- | --- |
| `--ipc=host` on both containers | PyTorch keeps the reference counters of shared CUDA tensors in `/dev/shm`, which both containers must see. |
| `--pid=host` on both containers | CUDA IPC handles identify the exporting process by PID, so both processes must be in the same PID namespace. |
| A shared volume for the sockets and the autotune cache | The engine connects to the daemon's Unix sockets and reads the [FlashInfer autotune results](#preloading-the-flashinfer-autotune-cache) the daemon wrote. Pass a path on the volume as `--weight-cache-socket-dir` to the daemon and as `socket_dir` to the engine. Set `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` to another path on it in both containers, or the engine tunes again. |
| The same GPUs | Pass the same `--gpus` selection to both containers. |
| The same user | The socket directory and the sockets must be owned by the user that connects. Run both containers as root, the default, or with the same `--user`. |
| The same image tag | The fingerprint includes the vLLM version. |
| The same engine arguments | The engine falls back to disk, or fails if `fallback` is disabled, when its configuration does not match the daemon's. See [How it works](#how-it-works). |

The `vllm/vllm-openai` image uses `vllm serve` as its entrypoint. Start the daemon with `--entrypoint vllm` and pass `preload` as the first argument.

!!! note "Socket directory ownership"
    An explicitly configured socket directory must be owned by the user running the daemon. A named volume is created root-owned, and a bind mount is owned by whoever created it. Point the daemon at a subdirectory of the mount, such as `/run/vllm-weight-cache/sockets`, which it creates with the right owner. A non-root container also needs a mount that is writable by its UID.

### docker run

```bash
MODEL=meta-llama/Llama-3.1-8B-Instruct
SOCKET_DIR=/run/vllm-weight-cache/sockets
AUTOTUNE_DIR=/run/vllm-weight-cache/autotune

# 1. The daemon: long-lived, holds the weights.
docker run -d --name vllm-weight-cache \
    --gpus all --ipc=host --pid=host \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v vllm-weight-cache:/run/vllm-weight-cache \
    -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$AUTOTUNE_DIR \
    --health-cmd "curl -sf http://localhost:8001/health || exit 1" \
    --health-interval 10s --health-start-period 10m \
    --entrypoint vllm \
    vllm/vllm-openai:latest \
    preload --model $MODEL --tensor-parallel-size 4 \
        --weight-cache-socket-dir $SOCKET_DIR \
        --weight-cache-health-port 8001

# 2. The engine: restarted by Docker whenever it exits.
docker run -d --name vllm \
    --gpus all --ipc=host --pid=host \
    --restart always \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v vllm-weight-cache:/run/vllm-weight-cache \
    -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$AUTOTUNE_DIR \
    -p 8000:8000 \
    vllm/vllm-openai:latest \
    $MODEL --tensor-parallel-size 4 \
        --load-format ipc_cache \
        --model-loader-extra-config "{\"socket_dir\": \"$SOCKET_DIR\", \"fallback\": false}"
```

With `"fallback": false` the engine waits for the daemon on a cold start instead of loading from disk next to it. It gives up after `state_timeout_s`, 300 seconds by default, and `--restart always` then starts it again, so raise `state_timeout_s` above the daemon's load and tuning time to avoid the restarts. Without `"fallback": false`, start the engine only after `docker inspect` reports the daemon as `healthy`. Raise `--health-start-period` for models that take longer than 10 minutes to load and tune.

Restarting the engine container, by hand or through `--restart always`, reuses the cached weights. Do not restart the daemon container while an engine runs against it: the engine keeps serving from the weights it has mapped, and the new daemon loads a second copy next to them. For the same reason, only the engine has a restart policy in these examples.

To seed a new replica's warmup caches from a running one, start the source with the `--seed-listen-*` flags from the beginning and the new replica with the `--seed-source-*` flags, as described in [Seeding warmup caches between daemons](#seeding-warmup-caches-between-daemons-d2d). On the source, either use `--network host` or publish the ports the daemon ranks bind, such as `-p 29600-29603:29600-29603` for four ranks with `--seed-listen-port 29600`, and bind the listener to `0.0.0.0` so that the published ports reach it.

### Docker Compose

The same deployment as a Compose file. `condition: service_healthy` starts the engine only after the daemon reports ready. Raise `start_period` for models that take longer than 10 minutes to load and tune.

```yaml
services:
  weight-cache:
    image: vllm/vllm-openai:latest
    entrypoint: ["vllm", "preload"]
    command:
      - --model=meta-llama/Llama-3.1-8B-Instruct
      - --tensor-parallel-size=4
      - --weight-cache-socket-dir=/run/vllm-weight-cache/sockets
      - --weight-cache-health-port=8001
    ipc: host
    pid: host
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
      - weight-cache:/run/vllm-weight-cache
    environment:
      VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR: /run/vllm-weight-cache/autotune
    healthcheck:
      test: ["CMD-SHELL", "curl -sf http://localhost:8001/health || exit 1"]
      interval: 10s
      start_period: 10m
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

  vllm:
    image: vllm/vllm-openai:latest
    command:
      - meta-llama/Llama-3.1-8B-Instruct
      - --tensor-parallel-size=4
      - --load-format=ipc_cache
      - '--model-loader-extra-config={"socket_dir": "/run/vllm-weight-cache/sockets", "fallback": false}'
    ipc: host
    pid: host
    restart: always
    ports:
      - "8000:8000"
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
      - weight-cache:/run/vllm-weight-cache
    environment:
      VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR: /run/vllm-weight-cache/autotune
    depends_on:
      weight-cache:
        condition: service_healthy
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

volumes:
  weight-cache:
```

`docker compose restart vllm` restarts only the engine.

### Scoping the shared namespaces

To share the IPC and PID namespaces between the two containers only, not with the host, start the daemon with `--ipc=shareable` instead of `--ipc=host`, since Docker's default IPC mode is private, and without `--pid=host`. Start the engine with `--ipc=container:vllm-weight-cache --pid=container:vllm-weight-cache`. The engine then uses the daemon container's `/dev/shm`, so size the daemon's `--shm-size` for both.

## Kubernetes

With the standard GPU device plugins, a GPU is allocated to one container, so a daemon and an engine in separate containers cannot both request the same GPUs. Run both in one container: the daemon in the background and the engine in a restart loop, so that an engine crash restarts only the engine.

```yaml
spec:
  volumes:
    - name: shm
      emptyDir:
        medium: Memory
        sizeLimit: "2Gi"
  containers:
    - name: vllm
      image: vllm/vllm-openai:latest
      command: ["/bin/bash", "-c"]
      args:
        - |
          vllm preload --model meta-llama/Llama-3.1-8B-Instruct \
              --tensor-parallel-size 4 \
              --weight-cache-health-port 8001 &
          while true; do
            vllm serve meta-llama/Llama-3.1-8B-Instruct \
                --tensor-parallel-size 4 \
                --load-format ipc_cache \
                --model-loader-extra-config '{"fallback": false}'
            sleep 1
          done
      ports:
        - containerPort: 8000
        - containerPort: 8001
      resources:
        limits:
          nvidia.com/gpu: "4"
      volumeMounts:
        - name: shm
          mountPath: /dev/shm
      # Give the daemon up to 30 minutes to load and tune before liveness applies.
      startupProbe:
        httpGet:
          path: /health
          port: 8001
        periodSeconds: 10
        failureThreshold: 180
      # Restart the container only when the daemon is unhealthy.
      livenessProbe:
        httpGet:
          path: /health
          port: 8001
        periodSeconds: 10
      # Serve traffic only while the engine is up.
      readinessProbe:
        httpGet:
          path: /health
          port: 8000
        periodSeconds: 5
```

In this spec:

- The liveness probe targets the daemon. A liveness probe on the engine would restart the container, and the daemon with it, on every engine crash.
- Both processes share the container's IPC and PID namespaces, the default socket directory and the default autotune cache location, so no extra configuration is needed. To keep the tuned FlashInfer configs across container restarts, mount a volume and set `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` to a path on it.
- The engine waits for the daemon because `fallback` is disabled. If the daemon's load and tuning take longer than `state_timeout_s`, the engine exits and the loop restarts it. Raise the timeout to avoid this.

Running the daemon in a separate container or Pod requires a cluster setup that gives both containers the same GPUs, which the standard device plugins do not. The two containers also need a shared socket directory, the same user and the rest of the requirements that [Docker](#docker) lists for the default `torch_ipc` backend.

See [Using Kubernetes](../deployment/k8s.md) for a complete deployment manifest to add this container spec to.

## Loader configuration

The `ipc_cache` loader accepts these keys through `--model-loader-extra-config`, and rejects any other key:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --load-format ipc_cache \
    --model-loader-extra-config '{"fallback": false, "state_timeout_s": 900}'
```

| Key | Default | Description |
| --- | ------- | ----------- |
| `fallback` | `true` | Load from disk when the daemon is unavailable or the fingerprints mismatch. When `false`, the engine waits up to `state_timeout_s` for the daemon and fails if it never becomes usable. |
| `socket_dir` | per-user private directory under the temp dir | Directory containing the daemon sockets. Must match the daemon's `--weight-cache-socket-dir`. |
| `socket_path` | derived from the GPU UUID | Explicit socket path. Cannot be combined with a cached speculative draft (MTP, EAGLE or EAGLE3), which needs separate target and draft sockets. |
| `connect_timeout_s` | `5.0` | Socket connect timeout in seconds. |
| `state_timeout_s` | `300.0` | Timeout for the weight-transfer request in seconds. With `fallback` disabled, also the time to wait for the daemon. |

The loader only maps the daemon's weights into a new model instance. Reloading weights in place through it is not supported.

## Daemon configuration

`vllm preload` takes the full set of engine arguments plus:

| Flag | Default | Description |
| --- | ------- | ----------- |
| `--weight-cache-backend` | `torch_ipc` | Local sharing backend, `torch_ipc` or `vmm_ipc`. See [Local sharing backends](#local-sharing-backends). |
| `--weight-cache-socket-dir` | per-user private directory under the temp dir | Directory for the per-GPU Unix sockets. Must match the engine's `socket_dir`. |
| `--weight-cache-health-port` | disabled | Port for the [`/health` endpoint](#health-endpoint). |
| `--weight-cache-health-host` | `0.0.0.0` | Host for the `/health` endpoint. |
| `--weight-cache-master-port` | a free port | Rendezvous port for the daemons' own process group. Required, and identical on every node, when the daemons span nodes. Must differ from the engine's `--master-port`. |
| `--weight-cache-draft-master-port` | `--weight-cache-master-port + 1` across nodes, otherwise a free port | Rendezvous port for the draft daemon group with speculative decoding. |
| `--weight-cache-seed` | disabled | Fill the daemons from a loaded replica instead of the checkpoint: one Unix socket per local GPU, or one `host:base_port` per source node. See [Seeding a replica from another](#seeding-a-replica-from-another). |
| `--seed-listen-host` | disabled | Host that the daemons bind to serve their warmup caches and weights to other daemons. Requires `--seed-listen-port` and `--seed-token`. |
| `--seed-listen-port` | disabled | Base port of the listener. The daemon with global rank `r` binds `base + r`, and the draft group, if any, binds `base + world size + r`. |
| `--seed-source-host` | disabled | Host of a source replica to fetch warmup caches from. Requires `--seed-source-port` and `--seed-token`, and cannot be combined with `--weight-cache-seed`. See [Seeding warmup caches between daemons](#seeding-warmup-caches-between-daemons-d2d). |
| `--seed-source-port` | disabled | Base port of the source replica, with the same per-rank layout as `--seed-listen-port`. |
| `--seed-token` | none | Shared secret that authenticates daemon-to-daemon requests over TCP. Required with the listener, a seed source or a remote `--weight-cache-seed`, and an error without them. |
| `--warmup-cache-stores` | none | Comma-separated shared store backends for warmup caches, such as `mooncake`, configured through `MOONCAKE_CONFIG_PATH`. The local disk cache stays the first tier. See [Sharing warmup caches through Mooncake](#sharing-warmup-caches-through-mooncake-optional). |

The default socket directory is `vllm_weight_cache_<uid>` under the system temp directory (`$TMPDIR`, usually `/tmp`), created with mode `0700`. An explicit directory must be owned by the user running the daemon, but its permission bits are not enforced.

See [vllm preload](../cli/preload.md) for the full CLI reference.

## Quantization support

Every quantization method in the model must support loading pre-processed weights, because the daemon shares the weights after quantization post-processing. A method that does not raises `UnsupportedQuantForIPCError` when the daemon starts, and `vllm preload` exits.

| Quantization | Supported layers and conditions |
| --- | --- |
| Unquantized | Supported, except MoE layers on the MoonEP all2all backend. |
| `fp8` checkpoints | Linear and MoE layers. |
| MXFP4 checkpoints | MoE layers on the FlashInfer TRT-LLM backend with MXFP8 activations (`FLASHINFER_TRTLLM_MXFP4_MXFP8`), except GPT-OSS and packed (`weight_packed`) checkpoints, such as compressed-tensors MXFP4. Their linear layers are unquantized. |
| ModelOpt NVFP4 (W4A4 and W4A16) | Linear and embedding layers on any backend. MoE layers with `--moe-backend flashinfer_trtllm` or `--moe-backend cutlass`. |
| ModelOpt `FP8` and `FP8_PER_CHANNEL_PER_TOKEN` | Linear layers with `--linear-backend cutlass`. ModelOpt `W8A16_FP8` and the MoE layers of these checkpoints are not supported. |
| ModelOpt `FP8_PB_WO` | Linear layers with `--linear-backend cutlass`, on a GPU that the CUTLASS block-FP8 kernel supports. The block-FP8 MoE layers of mixed-precision checkpoints are supported too. |
| ModelOpt `MXFP8` | Linear layers on an MXFP8 kernel that supports pre-processed weights: FlashInfer CUTLASS or CuTe-DSL on Blackwell, or AITER or the native kernel on ROCm gfx950. Marlin, the default below Blackwell, and FlashInfer TRT-LLM do not. |
| ModelOpt `INT8_PB_WO` | Linear layers with `--linear-backend marlin` and an FP16 or BF16 model. |
| Online `fp8_per_tensor`, `fp8_per_channel` and `fp8_per_block` | Linear layers of an unquantized checkpoint with `--linear-backend cutlass`. The block variant needs a GPU that the CUTLASS block-FP8 kernel supports. |
| Online `mxfp8` | Linear layers of an unquantized checkpoint on an MXFP8 kernel that supports pre-processed weights, as for ModelOpt `MXFP8`. |
| AWQ and GPTQ | Linear layers with `--linear-backend marlin` and an FP16 or BF16 model. |
| compressed-tensors W8A8 FP8 | Linear layers with `--linear-backend cutlass`, including 128x128 block weights on the CUTLASS block-FP8 kernel. |
| compressed-tensors W8A8 INT8 | Linear layers with per-channel weights and dynamic, symmetric activations on the CUTLASS or Triton INT8 kernel. |
| compressed-tensors WNA16 | Linear layers with `--linear-backend marlin` and an FP16 or BF16 model. |
| AutoRound FP8 | Linear layers with block-quantized weights. |
| AutoRound MXFP8 | Linear layers on an MXFP8 kernel that supports pre-processed weights, as for ModelOpt `MXFP8`. |

KV cache scales are supported with every method. Other methods and schemes, such as Quark, TorchAO and FBGEMM FP8, and MoE layers that the table does not list, are not supported. The rows that need Marlin do not apply to ROCm, which has no Marlin kernel.

The support depends on the kernel that each layer actually selects, and automatic selection does not always pick a supported one: on Hopper it can pick Machete instead of Marlin, and on Blackwell FlashInfer instead of CUTLASS. Set the backend explicitly, as the table shows, on both the daemon and the engine, or per quantization scheme with `linear_backend_per_quant`; see [Kernel Backends](quantization/kernels.md#selecting-a-backend). The fingerprint compares the backend options as given, so `auto` on one side does not match `cutlass` on the other, even when both select CUTLASS.

The daemon checks every layer's method when it starts, but not the MoE backend that the MXFP4 and ModelOpt NVFP4 rows require. If the MoE layers select another backend, the daemon caches the weights as usual, and the engine then fails when it maps them, without falling back to disk.

The engine reuses the quantized weights and scales without quantizing again. Online quantization of MoE layers and online quantization of an already quantized checkpoint are not supported, so on a MoE model leave the MoE layers unquantized; see [Separate Schemes for Dense and MoE Layers](quantization/online.md#separate-schemes-for-dense-and-moe-layers).

## Multi-node and data parallelism

Local sharing handles are node-local, so each node serves only its local GPUs' shards. For multi-node tensor parallelism, run one `vllm preload` launcher per node with a shared rendezvous: reuse the `--nnodes`, `--node-rank` and `--master-addr` flags you pass the engine, plus a `--weight-cache-master-port` distinct from the engine's `--master-port`:

```bash
# node 0 (8 local GPUs)
vllm preload --model /path/to/model --tensor-parallel-size 16 \
    --nnodes 2 --node-rank 0 --master-addr 10.0.0.1 \
    --weight-cache-master-port 29600
# node 1 (8 local GPUs)
vllm preload --model /path/to/model --tensor-parallel-size 16 \
    --nnodes 2 --node-rank 1 --master-addr 10.0.0.1 \
    --weight-cache-master-port 29600
```

Pipeline parallelism needs no extra flags. There is still one daemon per local GPU, and the daemons' global ranks enumerate data parallel, then pipeline, then tensor ranks, matching the engine's placement.

For data parallelism, such as a TP1 x DP16 x EP decode fleet, run one launcher per node with the engine's DP placement flags. Local GPU `i` serves DP rank `start_rank + i // tp_size` and TP rank `i % tp_size`, and all `dp_size * tp_size` daemons form one world group on `--data-parallel-address` and `--weight-cache-master-port`, so the expert shards are laid out exactly as in the engine:

```bash
# node r (4 local GPUs)
vllm preload --model /path/to/model --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --data-parallel-size 16 --data-parallel-size-local 4 \
    --data-parallel-start-rank 4r --data-parallel-address 10.0.0.1 \
    --weight-cache-master-port 29600
```

Data parallelism also combines with multi-node tensor parallelism: pass both flag sets. Each node then serves a contiguous block of the `dp_size * tp_size` global ranks.

## Speculative decoding

Pass the same `--speculative-config` to `vllm preload` and `vllm serve`. With MTP, EAGLE or EAGLE3, `vllm preload` also starts a draft daemon group that caches the draft model under its own cache key, Unix sockets (`*_draft.sock`) and rendezvous port (`--weight-cache-draft-master-port`), so each daemon process serves exactly one model role. The engine loads the draft from that group automatically. Other draft types are not cached and load from disk in the engine. With pipeline parallelism, only the GPUs of the last stage serve the draft model, since the engine runs the draft model there; draft daemons on the other stages exit after startup. Both groups skip the [FlashInfer autotune pass](#preloading-the-flashinfer-autotune-cache).

## Qwen4Exp PLE offload

To preload pinned PLE tables, either private per rank or shared across co-located DP replicas (`dp_shared_memory=true`, the default for `DP > 1`), use the same Engram configuration for the daemon and the engine:

```bash
# Single DP replica (private pinned PLE table)
vllm preload --model Qwen/Qwen3.8-Flash-Next --tensor-parallel-size 4 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'

vllm serve Qwen/Qwen3.8-Flash-Next --tensor-parallel-size 4 --load-format ipc_cache \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'

# Multiple co-located DP replicas (one shared pinned PLE table per TP shard per node)
vllm preload --model Qwen/Qwen3.8-Flash-Next --tensor-parallel-size 2 \
    --data-parallel-size 2 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'

vllm serve Qwen/Qwen3.8-Flash-Next --tensor-parallel-size 2 \
    --data-parallel-size 2 --load-format ipc_cache \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
```

The worker receives the GPU handles and the pinned CPU storage descriptors in one response from the daemon. It maps and registers each descriptor locally, then binds the PLE accelerator views to the imported tables. When `dp_shared_memory=true`, co-located DP daemon ranks adopt the same shared backing file descriptor without copying, so all co-located DP daemons and serving DP workers map a single physical copy of each table per TP shard per node. Each worker's mapping stays registered until its last tensor view releases its storage, and restarting or stopping one DP worker does not affect sibling DP ranks. The loader's `fallback` setting applies to the whole model.

Private pinned PLE (CUDA and ROCm) and DP-shared pinned PLE (CUDA) work with either local sharing backend. Disk-backed tables (`disk_offload=true`), non-UVA host staging, Engram peer pools (`peer_group_size > 0`), Qwen4Exp HiSparse, and peer seeding of CPU-offloaded PLE tables are not supported.

## Security

The socket protocol uses pickle and is intended only for trusted local processes owned by the same user:

- Daemon sockets live in a per-user private directory (mode `0700`) and the socket files are restricted to the owner (`0600`).
- Both sides reject symlinked or non-owned socket paths; the auto-derived directory is additionally rejected if it is group or world accessible.
- On Linux the daemon verifies the connecting peer's UID via `SO_PEERCRED`.

The optional daemon-to-daemon listener (`--seed-listen-*`) is a separate TCP channel: requests are JSON-only and size-capped, authenticate with the shared `--seed-token` (constant-time comparison), and an unauthenticated peer that stops sending is cut off by a whole-message deadline instead of blocking the accept loop. The channel is unencrypted, so bind it to a trusted network.

The optional shared stores (`--warmup-cache-stores`) trust the store they are pointed at: a writer in the store's cluster can influence the autotune tables and compiled bundles a daemon installs, and every bundled root can carry host code that the daemon and engine processes load, so use them only with a trusted deployment.

The `--ipc=host` and `--pid=host` flags used in [Docker](#docker) let a container see host processes and shared memory. To limit this, share the namespaces between the two containers only, as described in [Scoping the shared namespaces](#scoping-the-shared-namespaces). See the [security documentation](../usage/security.md) for vLLM's general threat model.

## Daemon lifecycle

- Each GPU's socket path is guarded by an exclusive lock file, so a second daemon for the same GPU fails fast instead of clobbering the live socket.
- `vllm preload` reports readiness once every rank is serving. If any rank exits during startup or serving, the launcher terminates and reaps the remaining ranks, stops its health endpoint, and exits with a nonzero status. The failing rank's nonzero exit code is preserved. Signal failures use `128 + signal number` (for example, 137 for `SIGKILL`); an unexpected clean rank exit is reported as status 1. Restart the entire preload group before attaching new engines.
- `SIGINT` or `SIGTERM` to the `vllm preload` process terminates all daemon ranks and exits with status 130 or 143.
- During graceful shutdown, a daemon serving as a D2D weight source stops accepting new copy leases and waits up to five minutes for outstanding copies to acknowledge before it releases its weight memory. The launcher allows 30 seconds beyond this lease timeout before it kills and reaps ranks that have not stopped. When shutdown follows a rank failure, it allows ten seconds instead. A forcibly terminated rank may leave a stale socket; the next daemon replaces it after acquiring the per-GPU lock.
- If a daemon exits while an engine is using its weights, the engine keeps serving, because the GPU driver keeps the mapped weights alive until the engine exits, and it logs a warning. A restarted daemon loads a second copy of the weights onto the GPU, and engine restarts miss the cache until a daemon serves again. Stop the engine before you restart the preload group to avoid holding two copies.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Weight cache socket ... is unavailable` or `Cannot connect to weight cache daemon at ...` | No daemon is serving at that path. Check that the daemon logged `READY`, that both sides use the same socket directory, which in Docker means the same mounted volume, and that the engine runs on the same GPUs. |
| `Weight cache daemon did not become ready within ...` | `fallback` is disabled and the daemon was not ready within `state_timeout_s`. Check the daemon logs, or raise the timeout if loading and tuning are slow. |
| `Another weight cache daemon already owns ...` | A daemon for this GPU is already running. Stop it first. The lock is released when a daemon exits or crashes. |
| `WeightCacheKey mismatch on fields: [...]` | The engine's configuration differs from the daemon's in the listed fields, such as `dtype`, `quantization`, `kv_cache_dtype`, `tp_size`, `moe_backend` or `vllm_version`. Start the daemon with the same arguments and vLLM version as the engine. |
| `Socket directory ... is not owned by the current user` | The daemon and the engine run as different users, or someone else owns the directory. Point `--weight-cache-socket-dir` at a subdirectory the daemon can create, and run both as the same user. |
| `Daemon GPU ... != engine GPU ...` | The socket belongs to a daemon on another GPU, usually because of an explicit `socket_path`. Use `socket_dir` and let the path derive from the GPU UUID. |
| `Unexpected extra config keys for load format ipc_cache: [...]` | The loader accepts only the keys under [Loader configuration](#loader-configuration). |
| `Externally held weights ... exceed the desired GPU memory utilization` | The daemon's weights alone exceed the `--gpu-memory-utilization` budget, so nothing is left for the engine. Raise the utilization, or leave it unset on CUDA and ROCm. |
| `Free memory on device ... is less than the engine's budget after excluding external process's weights` | Only estimate-based KV cache sizing checks this, as with `--kv-cache-memory`, `--disable-extensible-kv-cache` and the other cases listed under [GPU Memory Utilization](../configuration/optimization.md#gpu-memory-utilization). The engine's budget is `--gpu-memory-utilization` of the GPU minus the weights held by the daemon, and that much memory must be free at startup. Something other than the daemon's weights, such as an unrelated process, holds more than `1 - --gpu-memory-utilization` of the GPU. Free that memory or lower `--gpu-memory-utilization`. |
| `UnsupportedQuantForIPCError` | The model uses a quantization method that cannot load pre-processed weights. See [Quantization support](#quantization-support). Load this model from disk. |
| `Weight cache daemon rank(s) exited during startup` or `during serving` | A daemon rank crashed while loading, tuning, connecting a shared store, binding its seeding port or serving, and `vllm preload` shut down the other ranks and exited. The traceback above the message names the cause. A rank killed by a signal leaves no traceback and shows a negative exit code in `exitcodes`, such as `-9` for `SIGKILL`. If the traceback comes from the FlashInfer autotune pass, add `--disable-flashinfer-autotune`; the first engine then tunes instead. Stop the engines that were using the group, restart the whole preload group, and wait for it to be ready before you start them again. |
| `Weight cache daemon at ... exited. This engine keeps serving` | The daemon behind this engine's mapped weights exited. The engine keeps serving, because the GPU driver keeps the mapped weights alive until the engine exits. A restarted daemon loads a second copy of the weights onto the GPU, and engine restarts miss the cache until a daemon serves again. To get back to one copy, stop the engine, restart the preload group and wait for it to be ready, then start the engine. |
| The engine tunes FlashInfer again although the daemon tuned | The engine did not find the daemon's results. Compare the cache locations the two processes log. They must be the same path on a shared filesystem, which in Docker means a shared volume with `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` set to a path on it in both containers. Also check that both use the same engine arguments and that the engine runs through `vllm serve` rather than the offline `LLM` class. |
| `Cannot fetch ... over D2D`, `No remote ... seed adopted`, `Rejected the remote ... seed`, or a compile cache message ending in `using local loading` | Without a seed source, every daemon that tunes logs `No remote flashinfer_autotune seed adopted ... from None`; that is expected. On a mirror, these messages mean it fell back to local tuning or compilation instead of adopting the source's cache. `Cannot fetch` means the source is unreachable: check the host and the published ports, and that the source already reported ready. With compiled-cache reuse, the mirror retries an unreachable source once a second for up to 300 seconds before it loads the model, and logs `Cannot fetch` on each attempt. `miss` means the source has no cache for this rank and configuration, so run the mirror with the same engine arguments as the source; single-rank deployments that use FlashInfer's managed autotune store always miss. An error status means the source refused the request, usually because the `--seed-token` values differ. `Rejected` is followed by the reason, such as a different GPU or CUDA stack. |
| `Seed daemon cache differs on fields [...]` | A mirror daemon's configuration differs from its source's in the listed fields. Start the mirror with the same engine arguments and vLLM version as the source. If only `checkpoint` differs and the mirror has no local safetensors, give it the same `--model` path as the source. |
| `The weight cache daemon does not support EPLB.` or `The weight cache loader does not support EPLB.` | Expert parallel load balancing is not supported. Remove `--enable-eplb` from the daemon and the engine. |
