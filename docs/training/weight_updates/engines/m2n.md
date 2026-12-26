# NCCL M2N Engine

The `nccl_m2n` weight transfer engine uses [NCCL M2N](https://github.com/NVIDIA/nccl-extensions) to **reshard** weights between two disjoint meshes of GPUs — the trainer and the inference workers — in a single collective per parameter. Unlike the broadcast-based [NCCL engine](nccl.md), the trainer sends its local shard as-is: the transport does not require a trainer-side gather. A source may still gather internally when its declared layout requires it.

## When to Use NCCL M2N

- The trainer and the inference engine use **different parallelism layouts** (e.g. trainer FSDP/EP, inference TP) and gathering full tensors on the trainer is expensive
- Training and inference are on **separate GPUs**, possibly across nodes
- You want weight sync off the critical path of an async RL loop

## Requirements

This backend depends on the `nccl-extensions` Python package (and its `nccl4py` dependency), which vLLM does not install. Install both against a compatible NCCL 2.30.5 or newer runtime. The backend creates its data-plane communicators through `nccl4py` and passes them directly to `nccl.m2n`.

For multiple trainer source groups, set `NCCL_LAUNCH_ORDER_IMPLICIT=1` before starting every process. Each source group uses its own communicator and CUDA stream.

The backend imports the runtime lazily, so vLLM is unaffected unless you select it.

## How It Works

1. **Init:** trainers declare their source ownership and layouts. All ranks agree on the source plan, ordered route unique IDs and runtime readiness before creating the communicators. Each transfer route joins one ordered source group to all inference workers. Workers refuse inference pipeline parallelism, models that `check_plannable` rejects, and parameters with no destination layout within M2N limits. Init does not touch the model.
2. **First update:** workers plan destinations from the model's own loaders, and all ranks agree on one destination mesh and placement per parameter. Later updates reuse the plan.
3. **Updates:** `trainer_init` performs the first full update before returning. Every update streams weights in declaration order between `start_reload` and `finish_reload`.

The engine pauses generation around the NCCL rendezvous and around every update, including the initial sync in `trainer_init`.

- A failed init leaves the current weights serving.
- A failed update leaves the model incomplete until a full update succeeds; resend every parameter, since retrying finish alone is not supported.
- A failure before trainer dispatch preserves transport. If transfers complete but finalization fails, trainers retry the complete update once. An uncertain or incomplete transfer aborts every local route and requires transport reinitialization.
- If the initial placement agreement is rejected, both sides release their transport and `trainer_init` can be retried. Before reinitializing after a transfer failure, call `shutdown_weight_transfer_engine` on the workers; workers still inside an update refuse it until `finish_weight_update` ends that update.

### Receiver loading

The shared plan determines where checkpoint bytes belong, including fused parameters:

- **Direct:** receive into one contiguous destination in the wire dtype.
- **Staged:** receive a supported box into one reusable buffer per route, then copy into the planned views. Copies preserve loader casts and strides.
- **Fallback:** receive a full tensor and yield it to a single lazy `model.load_weights(...)` call.

All declared names keep their place in the collective sequence. A worker that needs nothing of a name receives into scratch storage without copying it into the model. Trainers consume all of `iter_local()`, including any owner-side collectives.

Routes transfer concurrently, each on its own stream, in one round-robin order shared by every worker. Only fallbacks wait for their transfer; they keep global declaration order within one lazy loader call.

`M2NTrainerInitInfo.dst_mesh_dims` fixes the destination mesh for sharded receives. Axis 0 replicates and axis 1 shards. The default is `(num_workers, 1)`. With that default, each TP rank receives the full tensor for a TP-sharded weight. To enable direct TP-sharded receives on a fixed mesh, pass `dst_mesh_dims=(dp, tp)`.

Set `auto_dst_mesh=True` on `M2NTrainerInitInfo` to select a mesh per parameter from the workers' load plans. Each mesh covers the same ordered workers. For example, on four workers a dense TP2 weight can use `(2, 2)` and an EP4 weight can use `(1, 4)` on the same transfer route. Replicated receives cover every worker. `auto_dst_mesh` and explicit `dst_mesh_dims` are mutually exclusive.

## Configuration

```python
from vllm import LLM
from vllm.config import WeightTransferConfig

llm = LLM(
    model="my-model",
    weight_transfer_config=WeightTransferConfig(backend="nccl_m2n"),
)
```

```bash
vllm serve my-model --weight-transfer-config '{"backend": "nccl_m2n"}'
```

## Trainer Side

The trainer uses the stateful trainer engine. m2n plans each reshard from the parameter's source layout, which a [`WeightSource`](base.md#parammeta-ownership-and-layout) declares on its `ParamMeta` (`owners`, `mesh_shape`, `placements`), and sends what `iter_local()` yields: each rank's **local tensor**. `ModuleSource` covers the common case: it reads each parameter's device mesh and placements.

```python
from vllm.distributed.weight_transfer import (
    ModuleSource,
    RayVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.m2n_trainer import M2NTrainerInitInfo

# Called on every trainer rank; rank 0 is the sender.
engine = WeightTransferTrainerFactory.trainer_init(
    init_info=M2NTrainerInitInfo(
        master_address=master_address,
        master_port=master_port,
        world_size=num_trainer_ranks + num_inference_workers,
        num_trainer_ranks=num_trainer_ranks,
        rank=my_rank,
    ),
    client=RayVLLMWeightSyncClient(llm_handle),
    source=ModuleSource(model),
)

# Each round, on every trainer rank:
engine.send_weights()
```

`send_weights()` drives the whole round — `start_weight_update`, `update_weights`, `finish_weight_update`. Every rank in the communicator must be inside the same reshard, so `update_weights` has to be in flight while the trainer sends; the engine runs it on a helper thread so the trainer loop does not have to open-code that.

Trainers with a custom producer (a Megatron export, MoE re-fusing) subclass
`WeightSource`, declare each layout on `ParamMeta` and implement `iter_local()`.
A 1-D mesh is described over m2n's 2-D mesh with a size-1 second axis. Each
yielded tensor must match its declared dtype and local shape, and is kept alive
in stream order until its reshard completes.

### Partitioned trainer source groups

For pipeline-parallel trainers, every trainer supplies the same global metadata, with each parameter's `ParamMeta.owners` naming its canonical source group in mesh order. For example, one stage can use `owners=(0, 1)` and another `owners=(2, 3)`. M2N derives the routes from these tuples; no separate topology API is needed.

- Source groups must be nonempty and pairwise disjoint. A trainer can be idle or belong to one group, and each parameter selects exactly one group. Rank 0 coordinates updates even when idle.
- Parameters in one group can use different `mesh_shape` and `placements` over that group's ordered ranks. Noncontiguous rank groups are supported.
- `iter_local()` yields exactly `owned_names(rank)`, in metadata order. It may run collectives among those owners. A rank holding another copy of a tied weight must omit it when a different group is the declared canonical source.
- `owners=None` retains the single group containing every trainer rank. All trainer ranks, including idle ranks, call `trainer_init()` and `send_weights()` together.
- The default bootstrap generates one NCCL unique ID per route. For pre-shared IDs, pass `nccl_unique_ids_b64` with one ID per route, in first-occurrence source-group order.

!!! note "M2N v4 migration"
    Replace `nccl_unique_id_b64=uid` with `nccl_unique_ids_b64=[uid]` when supplying a pre-shared UID for a single route. Custom clients sending worker init JSON must make the same field change.

!!! note "M2N v5 migration"
    Trainers and workers must use wire schema v5 together. Custom clients using automatic destination meshes send `auto_dst_mesh: true` and `dst_mesh_dims: [num_workers, 1]` in worker init JSON.

See [`examples/rl/rlhf_m2n.py`](../../../../examples/rl/rlhf_m2n.py) for a runnable FSDP → TP example.

## Limitations

- vLLM validates tensor rank and dtype support at init; the installed M2N
  runtime validates them again for each reshard.
- Trainer source meshes must be 1-D or 2-D. Overlapping source groups are rejected; inference pipeline parallelism remains unsupported.
- `Partial` placements cannot be sent as shards. `ModuleSource` declares such a parameter replicated and gathers it in `iter_local()`.
- Requires a model that reloads directly. Layerwise reload, online quantization, EPLB, draft updates and pipeline-parallel inference workers are refused.
- Each update must resend all declared weights.
- A model that `plan_loads` or `check_plannable` refuses cannot use `nccl_m2n`; there is no whole-model `load_weights` fallback.
- A reshard cannot be issued from inside a CUDA graph capture (weight updates run outside capture, so this only matters for custom callers).
- vLLM checks every parameter's shard overlap against conservative 16-source
  and 64-target capacities at init. The installed M2N
  runtime remains authoritative and validates each reshard again.
- Each communicator holds a cached staging pool (~256 MiB by default: 4 channels x 64 MiB).
