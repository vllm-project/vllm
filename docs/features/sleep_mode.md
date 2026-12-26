# Sleep Mode

vLLM's Sleep Mode allows you to temporarily release most GPU memory used by a model, including model weights and KV cache, without stopping the server or unloading the Docker container. This is especially useful for RLHF, training, or cost-saving scenarios where GPU resources need to be freed between inference workloads.

Key benefits:

- **Frees GPU memory**: Offloads model weights to CPU RAM and discards KV cache, releasing up to 90%+ of GPU memory for other tasks.
- **Fast resume**: Quickly wake up the engine and resume inference without full model reload.
- **API endpoints**: Control sleep/wake_up state via HTTP endpoints or Python API.
- **Supports distributed workloads**: Works with tensor parallelism, pipeline parallelism, etc.
- **Fine-grained control**: Optionally wake up only model weights or KV cache to avoid OOM during weight updates.

!!! note
    This feature is now supported on CUDA, ROCm and XPU platforms.

!!! note
    For more information, see this [Blog Post](https://blog.vllm.ai/2025/10/26/sleep-mode.html).

## Sleep levels

Level 1 sleep will offload the model weights and discard the KV cache. The content of KV cache is forgotten. Level 1 sleep is good for sleeping and waking up the engine to run the same model again. The model weights are backed up in CPU memory. Please make sure there's enough CPU memory to store the model weights. Level 2 sleep will discard the model parameters and the KV cache, and back up the rest of what the model allocated on the GPU while loading, like rope scaling tensors, in CPU memory. The content of the parameters and KV cache is forgotten. Level 2 sleep is good for sleeping and waking up the engine to update the model's weights, where the previous weights are not needed, e.g. RLHF weight update. Level 2 sleep is also useful when there is not enough CPU memory to back up the model weights, e.g. when a colocated trainer already uses CPU memory for offloading its own state; since the parameters are not backed up, restore them after waking up with `collective_rpc("reload_weights")`. For experimental CRIU/CUDA EngineCore hibernation that releases host and GPU process state while keeping the API server running, see [Engine snapshots (level 3)](#engine-snapshots-level-3).

### What level 2 keeps

Level 2 discards only what is rebuilt on wake, which is what the weight update writes.

| State | After a level-2 wake, before the update |
| --- | --- |
| Parameters | Undefined, unless selected by `sleep_preserve_parameter_names` |
| Anything else allocated while the model loads: buffers, plain attributes, tensors held in closures, pointer tables | Kept, at the same address |
| Tensors derived from weights | Kept with their old values until post-load processing refreshes them |
| KV cache and workspace scratch | Contents undefined |

This is the same on CUDA, ROCm and XPU.

**If you send weights to a sleeping engine,** send every parameter that isn't selected by `sleep_preserve_parameter_names`, including the ones that didn't change. `collective_rpc("reload_weights")` does this from the checkpoint. With DeepSeek V4.1, send `engram.wkv`: only the Engram embedding table weights and scales can be left out.

**If you write a kernel,** state built during model loading needs nothing special, whether or not it is registered as a buffer. A tensor computed from weights must be recomputed in post-load processing (see `refill_derived`), or it goes stale after an update. Take per-step scratch from the workspace manager, so that it isn't backed up.

**Host memory** is what non-parameter state takes, plus any preserved parameters. For example, DeepSeek-V4.1-Flash at TP 4 frees 80 GiB per GPU and backs up 2.35 GiB per rank. An allocation that mixes parameters with other tensors is backed up whole.

## Usage

### Offline inference

Enable sleep mode by passing `enable_sleep_mode=True` to the `LLM` class.

```python
from vllm import LLM
llm = LLM("Qwen/Qwen3-0.6B", enable_sleep_mode=True)
```

#### Python API

```python
# Sleep level 1
# Put the engine to sleep (level=1: offload weights to CPU RAM, discard KV cache)
llm.sleep(level=1)

# Wake up the engine (restore weights)
llm.wake_up()
```

```python
# Sleep level 2
# Put the engine to sleep (level=2: discard parameters and KV cache)
llm.sleep(level=2)

# Reallocate weights memory only
llm.wake_up(tags=["weights"])

# Load weights in-place
llm.collective_rpc("reload_weights")

# Reallocate KV cache
llm.wake_up(tags=["kv_cache"])
```

#### RLHF weight updates

During RLHF training, vLLM allows you to selectively wake up only the model weights or the KV cache using the tags argument in wake_up(). This fine-grained control is especially useful when updating model weights: by waking up just the weights (e.g., llm.wake_up(tags=["weights"])), you avoid allocating memory for the KV cache until after the weight update is complete. This approach helps prevent GPU out-of-memory (OOM) errors, particularly with large models, by minimizing peak memory usage during weight synchronization and update operations.

Use `tags=["weights"]` or `tags=["kv_cache"]` to control which resources are restored, useful for RLHF and weight updates. **Note** that `is_sleeping` will report `true` until all components are awake.

```python
# Put engine to deep sleep (level=2)
llm.sleep(level=2)
# ... Get the new weights
# Wake up only weights to avoid OOM
llm.wake_up(tags=["weights"])
# ... Update the weights
# wake up KV cache after weights are updated
llm.wake_up(tags=["kv_cache"])
```

#### Retaining frozen weights during RLHF updates

Set `sleep_preserve_parameter_names` (CLI: `--sleep-preserve-parameter-names`)
to runtime parameter-name glob patterns for weights that stay frozen during
training. It covers two use cases:

- **Frozen Engram tables (original use case):** retain table weights and scales
  omitted by the trainer, without retransmitting them after every sleep.
- **Frozen draft weights:** retain draft-private parameters when the trainer
  updates only the target model.

Target patterns match
`model.named_parameters()`; checkpoint names and `requires_grad` are not used.

Level-2 sleep backs up selected GPU parameters to CPU memory; weights wake-up
restores them in place. CPU parameters need no copy. Allow enough host memory
for backups. Level-1 behavior is unchanged.

The trainer must omit these parameters from updates, and reload/post-processing
must preserve their values and storage (including avoiding replacement with meta
tensors). This option does not filter updates.

For frozen Engram tables omitted by the trainer, select the target table weights
and scales. For example, DeepSeek V4.1 uses these runtime parameter names:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve deepseek-ai/DeepSeek-V4.1-Flash --enable-sleep-mode \
    --sleep-preserve-parameter-names '*.engram.embed_tokens.weight*'
```

CPU-offloaded tables remain on CPU without an extra backup copy. Engram's
[inference-time CPU offload](engram.md#cpu-offload) is configured separately;
this option preserves the frozen tables across level-2 sleep and weight updates.

To retain a frozen drafter while updating only target weights, use `draft.*`:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3.8-27B --enable-sleep-mode \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --sleep-preserve-parameter-names 'draft.*'
```

vLLM selects all draft-private parameters internally; you do not need to list
them individually. Use `draft.<name>` to select specific draft parameters.
Parameters shared with the target are excluded from the draft selection, so
target updates remain authoritative. An empty `draft.*` selection is valid.
The Engram and draft patterns can be supplied together.

Without a draft pattern, level-2 sleep discards draft weights, and speculative
decoding accepts no tokens after `reload_weights`; vLLM logs a warning.

#### Release only KV cache memory

`LLM.release_kv_cache_memory()` discards KV cache physical memory while keeping model weights resident. It requires a completed pause and all executor memory to be resident: full sleep, partial wake-up, and repeated release without restoring memory are rejected. Requests retained with `mode="keep"` are recomputed after wake-up.

Use the default `cumem` backend with managed allocations: `enable_cumem_allocator=True` on CUDA/ROCm (also enabled by `enable_sleep_mode=True`), or `enable_sleep_mode=True` on XPU. Other backends must implement selective discard; CPU and unmanaged allocations are unsupported.

```python
llm.sleep(level=0, mode="keep")  # Wait for the pause to complete.
llm.release_kv_cache_memory()
llm.wake_up(tags=["kv_cache"])  # Reallocate KV cache and resume scheduling.
```

#### Keep the KV connector cache

Discarding the KV cache, by a sleep at level 1 or 2 or by `release_kv_cache_memory()`, also resets a configured KV connector's cache, such as blocks offloaded to CPU or kept in an external store. Pass `reset_connector=False` to keep it, so that requests after the wake-up load those blocks instead of recomputing them:

```python
llm.sleep(level=1, reset_connector=False)
llm.wake_up()
```

Block hashes do not cover the weights. If the weights may change before wake-up, keep the default reset. For [direct storage](kv_offloading_usage.md#direct-storage-setup), that reset still leaves files on disk. Use a separate `root_dir` or request `cache_salt` per weight version. Requests retained with `mode="keep"` keep their original salt. Finish or abort them before changing weights if you rely on per-version salts.

#### Free a KV connector's host memory

Resetting the connector's cache does not return its host memory. A connector
that keeps a CPU pool inside the vLLM process, such as `MooncakeStoreConnector`
in its default `embedded` mode, holds that pool for as long as the engine runs,
also while it sleeps. When a colocated trainer needs that memory, run the pool
in its own process with Mooncake's `standalone-store` mode, and stop that
process while the engine sleeps:

1. Put the engine to sleep.
2. Stop `mooncake_client`. vLLM keeps running.
3. Start `mooncake_client` again, at the same address, before serving resumes.

The KV cache held in the pool is lost, so later lookups miss and the prefixes
are computed again. Each vLLM rank still keeps its Mooncake `local_buffer_size`
buffer. See
[MooncakeStoreConnector](mooncake_store_connector_usage.md#disk-offloading)
for the `standalone-store` setup.

#### Releasing CUDA graph memory

A captured CUDA graph uses GPU memory in two places:

- Its memory pool: the buffers that the captured kernels read and write, such
  as activations and workspaces. PyTorch allocates them during capture. This
  is usually most of the graph memory.
- Its executable: the instantiated graph, with its kernel nodes and their
  parameters. The CUDA driver allocates it outside any PyTorch pool.

By default, both stay on the GPU while asleep. With
`sleep_mode_offload_cudagraph=True` (off by default), CUDA graphs are captured
into a cuMem pool, and sleep releases the pool's buffers at both levels. Any
wake maps them back at the same addresses, so graphs are replayed, not
recaptured. The buffers are not copied to CPU memory: between replays they
hold only scratch that every replay writes before it reads. An allocation that
still holds a live tensor is backed up and restored. The executables stay on
the GPU; freeing them would need a recapture on wake.

It needs the default `cumem` backend, CUDA or ROCm, and CUDA graphs; otherwise
it has no effect.

```python
llm = LLM("Qwen/Qwen3-8B", enable_sleep_mode=True, sleep_mode_offload_cudagraph=True)
```

or `vllm serve <model> --enable-sleep-mode --sleep-mode-offload-cudagraph`.

The cost is one extra copy per captured custom allreduce (about 3% decode
latency at batch size 1). `NCCL_GRAPH_REGISTER` defaults to `0`, since NCCL
graph registration would pin the pool; an explicit value is kept with a
warning.

#### Releasing NCCL communicator memory

By default, NCCL communicators keep their GPU buffers while asleep. With
`enable_nccl_comm_suspend=True` (off by default, experimental), sleep releases
them with `ncclCommSuspend` and wake restores them with `ncclCommResume`. The
communicators keep their topology, so they are not re-created. It needs NCCL
2.29.7 or newer; with an older library, a warning is logged and the memory stays
on the GPU.

```python
llm = LLM("Qwen/Qwen3-8B", enable_sleep_mode=True, enable_nccl_comm_suspend=True)
```

or `vllm serve <model> --enable-sleep-mode --enable-nccl-comm-suspend`.

#### Choosing a sleep-mode backend

`sleep_mode_backend` selects how GPU memory is freed and restored. The default
is the built-in `cumem` backend. Plugins can register other backends with
`SleepModeBackendFactory.register_backend` from a `vllm.general_plugins` entry
point, and you select one by name:

```python
llm = LLM("Qwen/Qwen3-8B", enable_sleep_mode=True, sleep_mode_backend="my_backend")
```

or `vllm serve <model> --enable-sleep-mode --sleep-mode-backend my_backend`.

An unregistered name is not caught at startup; it fails the first time the
backend is used, such as on the first sleep. CUDA graph offloading and
`release_kv_cache_memory()` have their own backend requirements, described
above.

### Online Serving

To enable sleep mode in a vLLM server you need to initialize it with the flag `VLLM_SERVER_DEV_MODE=1` and pass `--enable-sleep-mode` to the vLLM server.

#### Server in development mode

When using the flag `VLLM_SERVER_DEV_MODE=1` you enable development endpoints, and these endpoints should not be exposed to users.

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-0.6B \
  --enable-sleep-mode \
  --port 8000
```

Below is an example of how to sleep and wake up a model in level 1.

```bash
curl -X POST 'http://localhost:8000/sleep?level=1'
curl -X POST 'http://localhost:8000/wake_up'
```

And this is an example of how to sleep and wake up a model in level 2.

```bash
curl -X POST 'http://localhost:8000/sleep?level=2'
# Reallocate weights memory only
curl -X POST 'http://localhost:8000/wake_up?tags=weights'
# Load weights in-place
curl -X POST 'http://localhost:8000/collective_rpc' -H 'Content-Type: application/json' -d '{"method":"reload_weights"}'
# Reallocate KV cache
curl -X POST 'http://localhost:8000/wake_up?tags=kv_cache'
```

To release only KV cache memory, wait for the level 0 pause to complete before calling the release endpoint. The same resident-memory and backend requirements as the Python API apply.

```bash
curl -X POST 'http://localhost:8000/sleep?level=0&mode=keep'
curl -X POST 'http://localhost:8000/release_kv_cache_memory'
curl -X POST 'http://localhost:8000/wake_up?tags=kv_cache'
```

#### Engine snapshots (level 3)

Level 3 uses an in-process controller in the API server to checkpoint and
restore the EngineCore subprocess without a cold restart. Pass
`--engine-snapshot-dir` to `vllm serve` to enable it. This is an experimental,
development-only path (`VLLM_SERVER_DEV_MODE=1`) on Linux x86\_64 with
`pidfd_open`/`pidfd_send_signal` and CUDA, and requires:

- the Python frontend with one API server (no `--headless`, `--grpc`,
  `--data-parallel-size > 1`, or `--data-parallel-multi-port-external-lb`),
- `--enable-sleep-mode`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
  `VLLM_ENABLE_V1_MULTIPROCESSING=1`, a single-node `UniProcExecutor`, and all
  parallel sizes set to 1,
- none of `--checkpoint-prepare-on-startup`, `--kv-transfer-config`,
  `--kv-events-config`, `--otlp-traces-endpoint`, `--enable-fault-tolerance`,
  `--enable-elastic-ep`, `--data-parallel-backend=ray`, or
  `mm_tensor_ipc="torch_shm"`,
- `criu`, `cuda-checkpoint`, and `nvidia-smi` on `PATH`, `CRIU_CUDA_PLUGIN_DIR`
  containing `cuda_plugin.so`, and root or passwordless `sudo` permissions for
  CRIU,
- an empty, private (non-symlink) `--engine-snapshot-dir`, and pre-downloaded
  model weights (`HF_HUB_OFFLINE=1`) so the engine does not keep established
  HTTPS connections open during CRIU dump. `NCCL_IB_DISABLE=1` is defaulted in
  the EngineCore subprocess to avoid open InfiniBand devices.

```bash
VLLM_SERVER_DEV_MODE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
HF_HUB_OFFLINE=1 \
CRIU_CUDA_PLUGIN_DIR=/usr/lib/criu \
  vllm serve Qwen/Qwen3-0.6B \
  --enable-sleep-mode \
  --engine-snapshot-dir=/snapshots \
  --port 8000
```

Level 3 uses the checkpoint prepare/restore path to release weights, KV cache,
and communicator state before CRIU capture, and reloads weights and KV cache on
wake. Consumed snapshot directories are removed after wake or launcher
shutdown. Before capture the engine redirects stdout/stderr to `/dev/null` so
CRIU does not encounter external log sockets; post-wake EngineCore logs are not
reattached to the launcher.

Use `POST /sleep?level=3&mode=wait` (or `mode=abort`) on an idle engine to
hibernate the EngineCore (returns `409` if requests are active), and
`POST /wake_up` to restore it. `/health` stays `200` as a liveness probe while
hibernated and returns `503` if the snapshot enters `FAILED` (which also
signals engine death to the API server; set `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH=1`
to keep the HTTP server up to inspect `/snapshot/status`); use
`GET /snapshot/ready` for serving readiness and `GET /snapshot/status` to
inspect the snapshot state. Keep the snapshot directory on a local,
access-controlled filesystem and do not expose these development endpoints on a
production network.

#### HTTP endpoints

- `POST /sleep?level=1` — Put the model to sleep (`level=1`). `reset_connector=false` keeps the KV connector's cache.
- `POST /sleep?level=3&mode=wait` — Capture an EngineCore snapshot (experimental, requires `--engine-snapshot-dir`).
- `POST /release_kv_cache_memory` — Discard KV cache memory after a completed pause, while all executor memory is resident. `reset_connector=false` keeps the KV connector's cache.
- `POST /wake_up` — Wake up the model. Supports optional `tags` query parameters for partial wake-up (e.g., `?tags=weights`; not supported when waking from level 3).
- `POST /collective_rpc` — Perform a collective remote procedure call (RPC).
- `GET /is_sleeping` — Check if the model is sleeping.
- `GET /snapshot/status` — Report the EngineCore snapshot state (registered when `--engine-snapshot-dir` is set).
- `GET /snapshot/ready` — Serving readiness for the snapshot path: 200 only when accepting traffic, snapshot state is `READY`, and the engine is healthy; 503 otherwise (registered when `--engine-snapshot-dir` is set).

!!! note
    These endpoints are only available when passing `VLLM_SERVER_DEV_MODE=1`.

## Custom model loaders

A custom `BaseModelLoader` can react to sleep and wake-up by overriding three optional methods. All keep today's behavior by default, so existing loaders are unaffected. For example, a loader that serves weights to other processes over RDMA directly from GPU memory must stop serving before that memory is freed.

| Method | Called | Default |
| --- | --- | --- |
| `on_sleep(level)` | Before `Worker.sleep(level)` frees GPU memory. Pause anything that reads that memory. | No-op |
| `on_wake_up(tags)` | After `Worker.wake_up(tags)` returns. | No-op |
| `reload_model(vllm_config, model_config, model, *, is_checkpoint_format)` | From `reload_weights()`, when no weights are passed. | `get_all_weights()` + `model.load_weights()` |

What the weights contain when `on_wake_up` runs for a wake-up that includes them (`tags` is `None` or contains `"weights"`) depends on the sleep level:

| Sleep level | Weights in `on_wake_up` | When to resume |
| --- | --- | --- |
| 1 | Restored and valid | In `on_wake_up` |
| 2 | Discarded; memory is re-allocated but empty | After `reload_model` completes |

The hooks go to the loader instance that loaded the model, which records itself in `BaseModelLoader.load_model()`. A loader that overrides `load_model()` must call `bind_model_loader(model, self)` to receive them. When a loader overrides `reload_model`, `reload_weights()` reuses that same instance, so state kept across `on_sleep` and `on_wake_up` sees the reload. Loaders that keep the default get a fresh instance, as before.

See the docstrings on `BaseModelLoader` for the exact contract.

## Limitation

On ROCm, the virtual memory allocation on ROCm is done through chunked memory allocation. You can control the chunk size through `VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE` (in MB). The default value is set at 256MB. The larger the chunk size the faster the performance. However, setting it too large will cause OOM. So if you encounter OOM when using sleep mode. Try reducing the chunk size. It is recommended to define the chunk size as a power of 2.

## Experimental CUDA checkpoint executor

This capability is experimental and disabled by default. Selecting the executor
below checkpoints each CUDA worker after ordinary level-1 sleep,
then restores all workers before waking allocator-managed memory. This preserves
the remaining CUDA state, including captured graph executable objects, without
recapturing graphs. Ordinary level-1 semantics still apply: KV cache contents are
discarded. This is not a durable application checkpoint or model switching API.

For example:

```python
from vllm import LLM

llm = LLM(
    "Qwen/Qwen3-0.6B",
    enable_sleep_mode=True,
    distributed_executor_backend=(
        "vllm.v1.executor.cuda_checkpoint_executor.CUDACheckpointExecutor"
    ),
)
llm.sleep(level=1)
llm.wake_up()
```

This experimental implementation requires Linux, NVIDIA driver checkpoint APIs,
and dedicated worker processes. It uses an external helper to call
`cuCheckpointProcessLock`, `cuCheckpointProcessCheckpoint`,
`cuCheckpointProcessRestore`, and `cuCheckpointProcessUnlock`. CPU threads remain
alive, but worker CUDA calls cannot execute while checkpointed. The helper uses
the same process namespace and user as the executor. Driver permission and
resource restrictions still apply; see the
[CUDA checkpoint API documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__CHECKPOINT.html).

The initial validation used NVIDIA H20 with driver 580.126.09, NCCL 2.29.7,
and FlashInfer 0.6.18.post1. See [PR #58183](https://github.com/vllm-project/vllm/pull/58183)
for versioned test results and communication performance comparisons. Support
for other GPU, driver, and communication-library combinations is not established.

Only single-node tensor parallelism is accepted. Tensor parallel sizes 1, 2,
and 4 have been GPU-tested; other sizes remain unvalidated. Use the standard
GPU worker and the `cumem` sleep backend. Pipeline, data, context and expert parallelism, external cache or
weight transfer, custom worker classes, and sleep level 2 are rejected before
worker startup (sleep level 2 is rejected when requested). Worker extensions
that allocate additional CUDA IPC resources are outside the validated scope.
Level 0 remains
a scheduler pause and does not perform a CUDA checkpoint.

For tensor parallel sizes greater than 1, use NCCL 2.29.7 or later with memory
suspension support, set `enable_nccl_comm_suspend=True`, and pass
`disable_custom_all_reduce=True`. That setting also turns off the MiniMax-M3
fused MoE finalize, which holds an NVLink multicast mailbox. The following
explicit configuration retains
NCCL GPU peer-to-peer or legacy shared-memory communication, selected by NCCL.
`NCCL_P2P_DISABLE` and `NCCL_SHM_DISABLE` need not be set when communicator
suspension is enabled. NCCL CUDA host-memory allocation remains disabled; it
is not equivalent to legacy shared-memory transport. Before driver checkpoint,
ordinary worker
sleep suspends NCCL mappings; worker wake restores them at their reserved
addresses. The executor checks each rank's actual suspension state.

```bash
export NCCL_IB_DISABLE=1
export NCCL_CUMEM_ENABLE=1 NCCL_CUMEM_HOST_ENABLE=0 NCCL_NVLS_ENABLE=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_USE_NCCL_SYMM_MEM=0
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0
export VLLM_ALLREDUCE_USE_FLASHINFER=1
export VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm
```

FlashInfer must provide stable-address workspace `checkpoint_prepare` and
`checkpoint_restore` methods. The executor calls existing worker hooks around
the driver checkpoint. Disabling standalone FlashInfer all-reduce with
`VLLM_ALLREDUCE_USE_FLASHINFER=0` does not disable the compiler
`fuse_allreduce_rms` pass, which can allocate FlashInfer workspaces independently.
When that pass is enabled, the same backend restriction and workspace hooks
apply. A configuration using only NCCL must also disable that compiler pass.
The FlashInfer `mnnvl` backend is not accepted, and the NCCL suspend configuration
requires NVLS to be disabled. Live multicast
allocations can block the combined sleep/checkpoint flow even on newer
user-mode drivers. Keep these restrictions when upgrading the driver. The
helper must use the same user-mode driver as the workers; mixed versions are
unsupported. Performance costs of the restrictions must be measured against
the workload's default communication
configuration; retaining GPU peer-to-peer communication alone does not establish
unchanged inference performance.

A more restrictive Socket-only configuration is also accepted without
`enable_nccl_comm_suspend`: set `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`,
`NCCL_CUMEM_ENABLE=0`, and
`VLLM_ALLREDUCE_USE_FLASHINFER=0`, retaining the other communication restrictions
above. This configuration is primarily useful for compatibility comparisons.
Do not create additional CUDA IPC resources or fall back to an independently
created PyTorch NCCL process group while using the checkpoint executor.

Provide host memory for both the ordinary weight backup and the driver's
remaining CUDA state backup. Restore needs sufficient free GPU memory; release
any temporary GPU workload before waking. Checkpoint and restore add latency to
ordinary sleep/wake. The helper itself can retain a small driver allocation, so
worker offload does not imply a zero device-wide memory reading.

All ranks are locked before any is checkpointed. All ranks are restored before
any is unlocked. Operations within each stage run concurrently across workers.
The whole stage has a 30-second response deadline (each lock also has a
10-second driver timeout). Worker sleep/wake and FlashInfer workspace
hooks have a 120-second response deadline. Failure terminates the workers rather than
serving with a partially restored rank set; restart the engine after failure.
Shutdown terminates the dedicated worker and helper processes without restoring
their CUDA state or requiring free GPU memory for the model.

Repeated level-1 sleep is idempotent. A first partial wake, such as
`wake_up(tags=["weights"])`, restores the **whole CUDA process** before restoring
the selected allocator tags. It cannot selectively restore graph or driver
state. Ordinary worker RPCs are rejected while checkpointed. A checkpointed
worker cannot execute another model until restored.

Serialize sleep, wake, pause, and resume calls across all clients, including
while level-1 sleep is draining requests. Wait for each call to complete before
issuing the next. A partial wake does not automatically resume scheduling; wake
all allocator tags before explicitly resuming or submitting new inference.
Do not use an explicit resume call to bypass sleeping memory.

If EngineCore exits during a management call, the client may remain waiting even
after the workers terminate. Use an external timeout and restart the failed
engine; a timeout does not establish that the operation completed. Do not retry
control operations on an engine whose checkpoint outcome is unknown.

As with the ordinary executor, `sleep()` is a no-op while weights remain asleep.
For example, after `wake_up(tags=["kv_cache"])`, another `sleep()` does not
checkpoint the process again. Wake the remaining weights before starting a new
full sleep/checkpoint cycle.
