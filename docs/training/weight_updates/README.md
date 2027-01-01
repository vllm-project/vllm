# Weight Updates and Weight Transfer

vLLM provides a pluggable weight update system for synchronizing model weights from a training process to the inference engine during reinforcement learning (RL) workflows. This covers **transport** (moving tensors from trainer to workers), **reloading** (writing weights into the running model in place or layerwise with online quantization), and **verification**.

## Quick Routing Guide

| Topic | Document | Key Flags / Concepts |
| --- | --- | --- |
| **Updating a live server** | [Updating Weights While Serving](#updating-weights-while-serving) | Pause modes, cache invalidation, weight versions |
| **Trainer without importing vLLM (HTTP-only)** | [Trainer Without Importing vLLM](#trainer-without-importing-vllm-http-only) | `VLLM_SERVER_DEV_MODE=1`, [NCCL](engines/nccl.md#trainer-without-vllm-over-http) & [IPC](engines/ipc.md#trainer-without-vllm-over-http) wire contracts |
| **In-place reload (default)** | [Direct Weight Reload](direct_reload.md) | `VLLM_RELOAD_MODE=auto`, Known Limitations, online quantization |
| **Layerwise reload & QeRL** | [Layerwise (Re)loading](layerwise.md) | `VLLM_RELOAD_MODE=layerwise`, online quantization, CUDA graph preservation |
| **Correctness verification** | [Weight Checker](weight_checker.md) | SHA-256 parameter digest verification across ranks |
| **Replica crash recovery & group rebuild** | [Rollout Fault Tolerance](../fault_tolerance.md) | `--load-format modelexpress`, `/update_weight_version`, NCCL group re-init |
| **Custom transfer engines** | [Base Classes and Custom Engines](engines/base.md) | `WeightSource`, `VLLMWeightSyncClient`, `WeightTransferEngine` |
| **Online quantization** | [Online Quantization](../../features/quantization/online.md) | Quantizing full-precision trainer weights during reload |

## Architecture

Weight transfer has **two engines, one per process**, and they are symmetric:

| | Trainer process | Inference workers |
| --- | --- | --- |
| Class | `TrainerWeightTransferEngine` | `WeightTransferEngine` |
| Built by | `WeightTransferTrainerFactory.trainer_init(...)` | vLLM, from `WeightTransferConfig` |
| Driven by | `send_weights()` | the four-phase protocol below |
| Holds | communicators, transfer plans, wire params | communicators, the target model |

The trainer engine is stateful: it owns its communicators and wire params, pulls
weights from a [`WeightSource`](engines/base.md#weightsource), and drives the inference
side through a [`VLLMWeightSyncClient`](engines/base.md#vllmweightsyncclient). Trainer
code never has to know the transport, and never has to thread transfer state
back in on every round — one `send_weights()` call per sync.

Under the hood every round is the same **four-phase protocol**, which the trainer
engine drives on your behalf:

1. **Initialization** (`init_weight_transfer_engine`): establishes the communication channel between the trainer and inference workers. Called once, from `trainer_init`, before the training loop begins.
2. **Start** (`start_weight_update`): prepares the inference engine for a weight update.
3. **Weight Update** (`update_weights`): transfers updated weights. May be called one or more times (e.g. for chunked transfers).
4. **Finish** (`finish_weight_update`): finalizes the update (e.g. runs post-processing for checkpoint-format weights). Called once after all weights have been transferred.

Each round's start → finish runs between `pause_generation` and
`resume_generation`, which the trainer engine also drives. Backends that fetch
from slow sources can also [stage](engines/staging.md) the next version before the
pause, while the engine keeps serving.

Checkpoint-format backends reload in the mode set by the `VLLM_RELOAD_MODE`
environment variable: by default [direct reload](direct_reload.md) where it
applies, else [layerwise reload](layerwise.md).

## Available Backends

| Backend | When to use it | What moves during a sync |
| --- | --- | --- |
| [inproc](engines/inproc.md) | Trainer and worker share a process | The trainer passes tensor references directly to the worker. |
| [IPC](engines/ipc.md) | Separate processes share a GPU | Workers open CUDA IPC handles to the trainer's tensors. |
| [NCCL](engines/nccl.md) | Training and inference use separate GPUs | The trainer broadcasts weights to all workers. `packed=True` batches small tensors. |
| [sparse_nccl](engines/nccl.md#sparse-nccl) | Only some checkpoint coordinates change | The trainer broadcasts sparse patches over NCCL. |
| [sparse_disk](engines/sparse_disk.md) | Workers can share storage but cannot form an NCCL group | Workers read patch files, update their host copies and reload their full shards. |
| [sharded_rdt](engines/sharded.md#sharded_rdt) | Each Ray worker needs only its shard of a large model | Workers pull their slices over NIXL. Ray Direct Transport coordinates each pull. |
| [sharded_nixl](engines/sharded.md#sharded_nixl) | Workers need the same sharded transfer without Ray | Workers pull their slices over NIXL and coordinate each pull with NIXL notifications. |
| [nccl_m2n](engines/m2n.md) | Trainer and inference use different sharding layouts | NCCL M2N redistributes shards between the two GPU meshes. |
| [ModelExpress](engines/modelexpress.md) | Workers install immutable published versions by ID | Workers fetch checkpoints or deltas, including from object storage. |
| [Connex](engines/connex.md) | Engines can join or leave the rollout pool during updates | Workers pull a published version from the trainer or peers using one-sided RDMA reads. |

## Quickstart

### Inference Side

The inference side takes only a backend name. Everything else about the transfer
is decided by the trainer and shipped over at the init handshake.

```python
from vllm import LLM
from vllm.config import WeightTransferConfig

llm = LLM(
    model="my-model",
    # Other backends: "ipc", "inproc", "sparse_nccl", "sharded_rdt", "sharded_nixl", "nccl_m2n", "modelexpress".
    weight_transfer_config=WeightTransferConfig(backend="nccl"),
)
```

Or, for online serving (set `VLLM_SERVER_DEV_MODE=1` to expose the HTTP weight-transfer endpoints):

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve my-model \
    --weight-transfer-config '{"backend": "nccl"}'
```

### Trainer Side

Build the engine once, then call `send_weights()` once per sync:

```python
from vllm.distributed.weight_transfer import (
    ModuleSource,
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

# Once, before the training loop.
engine = WeightTransferTrainerFactory.trainer_init(
    init_info=NCCLTrainerInitInfo(
        master_address=master_address,
        master_port=master_port,
        world_size=world_size,   # trainer + all inference workers
        rank=0,                  # this trainer rank; rank 0 is the sender
        packed=True,
    ),
    client=HTTPVLLMWeightSyncClient("http://localhost:8000"),
    source=ModuleSource(model),
)

# Once per weight sync.
for step in range(num_steps):
    train_one_step(model)
    engine.send_weights()
```

`send_weights()` drives start → update → finish on the inference side *and* the
data-plane transfer, including any concurrency the backend needs (NCCL, for
example, must run the workers' `update_weights` at the same time as the
trainer's broadcast, since both rendezvous inside the same NCCL calls).

`send_weights()` also pauses generation, only around the inference-side apply
(start → finish), and resumes it afterward. Trainer-side work before the apply
keeps overlapping with serving. Set `pause_mode` on the init info to `"keep"`
(default), `"wait"` or `"abort"`. A failed update leaves generation paused until
a retry succeeds or the caller calls `client.resume_generation()`. If staging
failed, call `stage_weights` again before retrying.

There is no `backend=` argument on the trainer side: each `TrainerInitInfo`
subclass declares its own `backend`, and the factory dispatches on it.

### Trainer Without Importing vLLM (HTTP-Only)

If your trainer runs in a separate environment (different PyTorch/vLLM version,
or a non-PyTorch framework such as JAX), it does **not** need to install or
import `vllm`. Start the server with `VLLM_SERVER_DEV_MODE=1` (and
`VLLM_ALLOW_INSECURE_SERIALIZATION=1` for IPC) and speak the four-phase
[HTTP endpoints](#api-endpoints) directly alongside the data-plane wire contract:

- **NCCL (separate GPUs)**: [NCCL wire contract](engines/nccl.md#trainer-without-vllm-over-http) · example [`rlhf_http_nccl_no_vllm.py`](../../../examples/rl/rlhf_http_nccl_no_vllm.py)
- **IPC (colocated GPUs)**: [IPC wire contract](engines/ipc.md#trainer-without-vllm-over-http) · example [`rlhf_http_ipc_no_vllm.py`](../../../examples/rl/rlhf_http_ipc_no_vllm.py)

Key invariants when driving NCCL directly over HTTP:

- **Concurrency**: send `/init_weight_transfer_engine` and `/update_weights` in the background while the trainer joins/broadcasts on NCCL, otherwise both sides deadlock.
- **Warm-up**: immediately after init, issue a matching `all_reduce` (sum) of `torch.zeros(1)` (`float32`) before any weight broadcast.

### Reference Examples

- [HTTP with IPC](../../../examples/rl/rlhf_http_ipc.py) shares a GPU between the trainer and server.
- [HTTP with NCCL](../../../examples/rl/rlhf_http_nccl.py) runs the trainer and server on separate GPUs.
- [Async RLHF](../../../examples/rl/rlhf_async_new_apis.py) pauses a rollout mid-generation, updates the weights and inspects the output versions.

## Updating Weights While Serving

An in-place reload preserves the tensor addresses used by captured CUDA graphs.
You can reuse those graphs across weight updates. Account for both transport
and worker-side loading when estimating how long to pause serving.

With a trainer engine, `send_weights()` handles the pause and cache clear
for you. It defaults to `pause_mode="keep"` and `pause_clear_cache=True`. If you
already paused generation, the engine leaves it paused after a successful
update. To label the new weights before generation resumes, bind
`weight_version` to the client's `finish_weight_update` before calling
`send_weights()`, as described in the [async RL guide](../async_rl.md#weight-versions-in-outputs).

If you drive the update endpoints directly, coordinate the following steps
on each independent server behind an external load balancer. With internal
data parallel load balancing, a single pause and resume covers all ranks.

1. **Pause generation** with `pause_generation(mode="keep", clear_cache=True)` or
   `POST /pause?mode=keep`. Wait for the pause to complete. Use `keep` to continue in-flight
   requests after the update, `wait` to let running requests finish first, or
   `abort` (the default) to return partial results. See [pause modes](../async_rl.md#the-pause-and-resume-api).
2. **Invalidate old KV entries** as part of the pause. `clear_cache=True` also
   resets the KV connector cache. If you deliberately retain the connector cache,
   [clear the local caches](../async_rl.md#pause_generation) and use a different
   `cache_salt` for each weight version. Block hashes do not include the weights.
3. **Transfer and label the weights.** Call `/start_weight_update`, send the
   weights with `/update_weights`, then pass `weight_version` to
   `/finish_weight_update`. If the transfer fails, complete a
   [full retry](#api-endpoints) before resuming.
4. **Resume generation** with `resume_generation()` or `POST /resume`. A request
   kept across the pause can contain tokens from both versions. Inspect
   [`weight_versions`](../async_rl.md#weight-versions-in-outputs) to identify the spans.

## Where Each Setting Lives

The trainer is the single source of truth for anything the two sides must agree
on. This is the main rule to internalize:

| Setting | Lives on | Notes |
| ------- | -------- | ----- |
| Backend, inference side | `WeightTransferConfig(backend=...)` | A plain string selector — that is all this config holds |
| Backend, trainer side | `init_info.backend` | A `ClassVar` on each init info; never passed by hand |
| Wire params (`packed`, buffer sizes) | the backend's `TrainerInitInfo` | The trainer propagates them to the worker during `trainer_init`, so the two sides *cannot* disagree |
| Weights to send | a [`WeightSource`](engines/base.md#weightsource) | Usually written for your framework; `ModuleSource(model)` covers modules every rank holds whole (plain, FSDP, DTensor) |
| Per-round payload | the backend's update info | Built by the engine (from `source.metadata`, or from a delta backend's per-round payload); you never construct it |

!!! note
    Wire params are deliberately *not* on `WeightTransferConfig` and *not* on the
    per-round update info. Because the trainer ships them at init and the worker
    reads what it was told, a mismatched `packed` flag between the two sides is
    unrepresentable rather than merely discouraged.

## Multi-Rank Trainers

For sharded trainers (FSDP, TP/PP/EP), **every trainer rank builds an engine and
calls `send_weights()`**. Rank 0 is the sender: only it holds a communicator,
talks to the client, and puts bytes on the wire. Non-sender ranks still iterate
the `WeightSource` over the parameters they own, because materializing a
parameter is usually itself a collective among its owners (an FSDP
`full_tensor()` all-gather, a Megatron export) that would deadlock if some of
them skipped it. Which ranks own which parameter is declared in
[`ParamMeta.owners`](engines/base.md#parammeta-ownership-and-layout).
Only the [sharded engine](engines/sharded.md) and [NCCL](engines/nccl.md#broadcasting-ranks)
accept ranks that own different parameters, such as pipeline stages.
Pipeline-parallel support for IPC is in progress; until then it, like NCCL M2N,
needs every parameter owned by rank 0 or by every rank (see each backend's
Limitations).

Pass each process's own `rank` on the init info. It is explicit rather than read
from a global process group, which is ambiguous once several groups (FSDP / TP /
PP / EP) exist.

```python
engine = WeightTransferTrainerFactory.trainer_init(
    init_info=NCCLTrainerInitInfo(..., rank=torch.distributed.get_rank()),
    client=client,
    source=ModuleSource(model),
)
engine.send_weights()  # called on every rank
```

## Verifying a New Model Without a Trainer

To check that weight updates work for a new model before wiring up an RL
framework, the [checkpoint publisher and weight-update verifier](https://github.com/vllm-project/vllm/tree/vllm-state-transition-verifier/tools/state_transition_verifier) on the
`vllm-state-transition-verifier` branch pushes a local Hugging Face checkpoint
into a running `vllm serve` over NCCL, without a trainer, and compares
fixed-token outputs and GSM8K accuracy before and after the update. Get it with:

```bash
git fetch origin vllm-state-transition-verifier
git checkout FETCH_HEAD -- tools/state_transition_verifier
```

and start from `tools/state_transition_verifier/README.md`.

## API Endpoints

When running vLLM as an HTTP server, the following endpoints are available for weight transfer. `HTTPVLLMWeightSyncClient` speaks the first six, plus `/pause`, `/resume` and `/is_paused`, for you, or a trainer can drive them directly without importing vLLM (see [Trainer Without Importing vLLM](#trainer-without-importing-vllm-http-only)).

| Endpoint | Method | Description |
| -------- | ------ | ----------- |
| `/init_weight_transfer_engine` | POST | Initialize the weight transfer engine with backend-specific info |
| `/stage_weights` | POST | Prepare the next version while serving; returns when staging is done ([Staging](engines/staging.md)) |
| `/start_weight_update` | POST | Start a weight update (restarts if one is already active) |
| `/update_weights` | POST | Transfer a batch of weights with backend-specific metadata |
| `/finish_weight_update` | POST | Finish the update and optionally commit `weight_version` (idempotent on retry) |
| `/shutdown_weight_transfer_engine` | POST | Release the transfer channel without stopping inference |
| `/update_weight_version` | POST | Update `weight_version` without changing model weights |
| `/weight_info` | GET | Get the latest committed weight version and the weight update `state` |
| `/pause` | POST | Pause generation before weight sync to handle inflight requests |
| `/resume` | POST | Resume generation after weight sync |
| `/is_paused` | GET | Whether generation is paused |
| `/get_world_size` | GET | Get the number of inference workers (useful for NCCL world size calculation) |

!!! note
    The HTTP weight transfer endpoints require `VLLM_SERVER_DEV_MODE=1` to be set.

!!! warning
    If `/update_weights` fails, the model is left mid-reload while `/health`
    stays 200, `/finish_weight_update` is rejected, and `/weight_info` reports
    `state: "poisoned"`. Before generating again, resend a full
    `/start_weight_update` → `/update_weights` → `/finish_weight_update` (see
    [#57854](https://github.com/vllm-project/vllm/pull/57854)).

The Rust frontend's optional gRPC `Control` service exposes the same pause, sleep, weight-transfer, and weight-version lifecycle for trusted sidecars. The `ServerInfo.rl_capabilities` response reports whether weight transfer and sleep mode were configured. Backend-specific `init_info` and `update_info` remain JSON metadata; model tensors continue to move over the configured NCCL, IPC, sparse-NCCL, or sharded-RDT transport.

## Extending the System

Every piece of the system is replaceable: the weights you send (`WeightSource`),
the control-plane transport (`VLLMWeightSyncClient`), and the transports
themselves (both engine ABCs, each with its own factory registry). See
[Base Classes](engines/base.md).
