# Sharded Engine

The sharded weight transfer engine moves weights point-to-point over [NIXL](https://github.com/ai-dynamo/nixl). It is **pull-based**: each inference worker reads from the trainer only the parts of each checkpoint tensor it holds under tensor and expert parallelism. A large MoE model therefore moves roughly `total_bytes / num_workers` per worker instead of the `total_bytes` a broadcast costs.

The engine has two backends. They share everything on this page but the [transport](#transports): how the messages around a pull travel between a worker and the trainer.

| Backend | Transport |
| ------- | --------- |
| `sharded_rdt` | Ray Direct Transport (RDT), Ray's tensor transport between actors |
| `sharded_nixl` | NIXL notifications, between the NIXL agents that move the bytes |

## When to Use the Sharded Engine

- Very large models where broadcasting whole parameters is the bottleneck, typically an MoE served with expert parallelism, where each worker holds a small fraction of the experts
- Trainer and inference on **separate GPUs**, over a fabric NIXL supports (InfiniBand, RoCE, EFA)
- Trainers that are themselves sharded, including **pipeline-parallel** ones where a rank holds only part of the model

Requirements:

- [Direct reload](../direct_reload.md) on the inference server (`VLLM_RELOAD_MODE=auto`, the default, or `direct`); with `layerwise` the server refuses to start
- `nixl` installed in the environment shared by trainer and workers
- What the chosen [transport](#transports) requires

## How It Works

### The load plan says what each worker needs

At the first `start_weight_update`, each worker builds the load plan (`plan_loads`) for the trainer's metadata, on the tensors [direct reload](../direct_reload.md) has just viewed back to their checkpoint layout. For every checkpoint name, the plan gives the boxes of the tensor this worker needs (`get_boxes`) and the live tensors they are written to (`get_dest`). A name the loaders transform rather than copy is a *fallback*: the worker needs it in full, through `load_weights`. A name another worker owns (another expert, another pipeline stage) needs nothing.

Each box is a *piece*. The worker routes every piece to one trainer rank that owns the name. Every pull lands in a slot of the worker's *receive arena*, a buffer it registers with NIXL once at plan time; the worker then copies each piece into its `get_dest` tensors (the contiguous ones with one fused byte copy per pull; pieces are ordered by destination storage and offset, the same on every replica, so slices of one fused tensor, such as per-expert weights, merge into one copy) and passes fallbacks to `load_weights`. A piece larger than `buffer_bytes` is cut along its first dimension into segments of whole rows, no larger than the buckets the other pieces make (or one row, if that is larger), so every pull fits a slot and the slot does not grow. A fallback's pieces land in a staging tensor of the whole name, which is loaded once the last one is in and then freed. NIXL never writes into model memory, so the engine registers none of it. The copy lists are built once, at plan time.

The plan and the receive arena are reused by every later sync. Re-initializing the engine (a new trainer, new metadata) drops both, and the next `start_weight_update` plans again.

### Gather units and buckets

The trainer usually cannot serve its parameters as they sit: FSDP shards them, and an EP trainer holds only its experts. So each sync still gathers, a **gather unit** at a time. The metadata, in order, is cut into consecutive runs of at most `buffer_bytes` full-tensor bytes; a larger tensor is a unit of its own. Units are the same on every rank and every worker, so ranks that gather collectively reach the same collectives in the same order.

A worker cuts its pieces into **buckets** (one pull each) of at most `buffer_bytes`, per trainer rank and per unit, so a pull never needs two units at once. At plan time it sends each trainer rank the list of buckets it will pull from it, in order; afterwards a pull carries only the bucket's index.

### A sync

```text
trainer rank (each)                     inference worker (each)
-------------------                     -----------------------
begin_sync                              start_weight_update: start_reload
for unit in its units:                  update_weights:
    wait while > lookahead unreleased       keep num_buffers pulls in flight:
    gather (iter_full), publish                 bucket(i) -> NIXL read into
                                                  a receive-arena slot
bucket(i): wait for the unit,                   one fused copy into get_dest,
    pack the boxes, one fused copy,             load_weights for fallbacks
    into an arena block                         release -> block freed
release a unit once every bucket       finish_weight_update: finish_reload
    reading it is packed
end_sync
```

A trainer rank runs at most `gather_lookahead` units ahead of the units it is still packing; a packed bucket no longer needs its unit, only its arena block until its readers release it. Workers pull in unit order within each group of co-owning trainer ranks, and pull from independent groups (pipeline stages) side by side, so no rank waits on a unit its workers will pull later.

Each trainer rank has a **server** on the rank's GPU that packs and serves the rank's buckets. It serves out of one arena it registers with NIXL at startup, sized for `num_buffers` buckets for every worker of one deployment that may pull from it, plus one bucket of slack. Worker *j* of every deployment pulls the same buckets, so they share one block per bucket: the first pull packs it, the others read it, and the block is freed once each has. To serve a pull, the server packs the bucket's boxes, with one fused copy, into one byte tensor carved from the arena, so the transport only describes it. A server admits a pull only while a block for it fits next to the buckets it has served and that are not yet released, so a full arena slows pulls down rather than failing them.

**Every inference deployment must call `start_weight_update` before any calls `update_weights`.** The first `start_weight_update` registers the worker's buckets with every trainer rank, and a rank releases a unit only once every live worker has registered.

### Ownership

A trainer rank need not hold the whole model. The source declares each parameter's owners in [`ParamMeta.owners`](base.md#parammeta-ownership-and-layout), the same on every rank, so the engine builds the ownership table from metadata alone. Each rank gathers only the names it owns, and the workers route each piece to a rank that owns the name. Pipeline stages, expert parallelism, and combinations of the two are all the same declaration. Workers spread their pulls across a name's owners (rotating per unit), so no single trainer NIC becomes the bottleneck. The server-name all-gather at `trainer_init` also carries a digest of each rank's metadata and `buffer_bytes`, so a rank that disagrees fails at init.

### Inference re-transmit

With several identical deployments, worker *j* of every deployment pulls the same buckets, and all of them read the same blocks of the trainer at the same time. With `retransmit` set on the trainer, a sync sends some deployments to pull each bucket from worker *j* of another deployment instead, once the bucket has landed there. That worker serves it from the receive slot it landed in: nothing is packed and nothing is copied.

Each sync, every trainer rank builds the same **route** from the deployments whose workers are all live: per deployment, the trainer or the deployment to pull from. The sender puts the route in the sync's update info, and a trainer rank serves only the deployments that pull from the trainer. There are three shapes, here with four deployments:

| `retransmit` | D0 | D1 | D2 | D3 |
| ------------ | -- | -- | -- | -- |
| `two_waves` | trainer | trainer | D0 | D1 |
| `tree` | trainer | D0 | D0 | D1 |
| `ring` | trainer | D0 | D1 | D2 |

The workers meet at their first `start_weight_update`: a trainer server answers a worker's registration with the same worker of the deployments that registered before it, and the worker registers with each of them. One it cannot reach, because its deployment is gone, it leaves out with a warning. In a sync, a worker releases its own source as soon as a bucket has landed, and keeps the slot until every reader of that sync has read it. Every worker therefore keeps one more receive slot (`num_buffers + 1`).

Requirements:

- Two or more identical deployments, with `workers_per_replica` set on the trainer
- A client that sends `update_weights` to every deployment at the same time: a deployment pulls from another one while that one is pulling
- `sharded_rdt`: `num_buffers` of 8 or less, and Ray `>= 2.58.0` on the workers

A deployment shares the fate of its source. A failed pull fails the sync on every deployment, and so does a source that is silent, or a worker whose readers release no slot, for `stall_timeout_s`. With `ring` each deployment reads the one before it, so a slow deployment slows every one after it.

## Transports

The bytes of a pull always move with one NIXL read, from the server's arena into the worker's receive arena. A transport carries what is around the read:

| Moment | `sharded_rdt` | `sharded_nixl` |
| ------ | ------------- | -------------- |
| A worker registers its buckets | A Ray actor call | A NIXL notification |
| A pull starts | A Ray actor call | A NIXL notification |
| The bucket is packed | Ray reports that the call returned | A NIXL notification back, with the block's address and length |
| The bytes move and the block is freed | Ray's read, then Ray's report that the worker dropped the bucket | One NIXL read; NIXL sends the release when the read has completed |

### `sharded_rdt`

Requirements:

- `distributed_executor_backend="ray"`: the workers must be Ray actors
- Ray `>= 2.56.0` on both the trainer and the workers (`>= 2.58.0` on the workers with [re-transmit](#inference-re-transmit))

Each rank's server is a Ray actor, the *producer actor*, which the workers resolve by name in `trainer_actor_namespace`. A pull is a call to it. Ray hands the worker a description of the packed block and reads it into the slot the worker chose; when the worker drops the result, Ray frees it at the server, which frees the block. With re-transmit, a worker's actor takes the serving calls of other workers the same way, on a thread group apart from the executor's calls.

### `sharded_nixl`

Requirements:

- `nixl >= 1.5.0`

Each rank's server runs in the rank's process, on threads and a CUDA stream of its own, so packing does not queue behind the trainer's kernels; the rank hands it the gathered tensors directly. At `trainer_init` the server creates its NIXL agent and registers its arena with it. The ranks all-gather the servers' NIXL metadata, and the init handshake carries it to the workers. Each worker creates its own NIXL agent at `init_transfer_engine` and loads every server from that metadata. At the first `start_weight_update` it registers with every server: one message that holds its bucket list and its own NIXL metadata.

Each server has a thread that polls its agent for arriving messages, every 200 µs while a sync runs and every 10 ms between syncs; a worker polls only while it waits for an answer.

A pull the server cannot serve is answered with its error, and the worker's `update_weights` raises it. A worker also fails the sync when a pull is out and its server has been silent for `stall_timeout_s`. A sync that fails on one trainer rank fails on all of them: the rank's server tells every other server. A server stops with the trainer engine's `shutdown`. With re-transmit, a worker's agent takes the same `issue` and `release` messages from other workers. It has no polling thread for them: the worker reads them wherever it waits, and after its own last bucket it stays in the sync, polling, until the workers that pull from it have let go of every bucket, or for `stall_timeout_s` at most. A worker whose sync fails tells the workers it met: their pulls from it fail with its reason, and they serve that sync no further, so none of them waits for a reader that left.

## Inference Side

=== "sharded_rdt"

    ```bash
    VLLM_RELOAD_MODE=direct vllm serve my-model \
      --distributed-executor-backend ray \
      --weight-transfer-config '{"backend": "sharded_rdt"}'
    ```

=== "sharded_nixl"

    ```bash
    VLLM_RELOAD_MODE=direct vllm serve my-model \
      --weight-transfer-config '{"backend": "sharded_nixl"}'
    ```

Everything else (the servers, the metadata, the ownership table, `buffer_bytes` and `num_buffers`) arrives from the trainer at the init handshake.

!!! warning "Leave headroom for the receive arena"
    From the first `start_weight_update` on, each worker holds a receive arena on its GPU: `num_buffers` slots of at most `buffer_bytes` (one more with [re-transmit](#inference-re-transmit)), so at most 2 GiB at the defaults, or 3 GiB with re-transmit. A fallback larger than `buffer_bytes` (an embedding loaded in full, say) is staged as one full tensor while its segments land, and freed once it is loaded. Neither counts against `gpu_memory_utilization`, so leave room for them (see [GPU Memory Utilization](../../../configuration/optimization.md#gpu-memory-utilization)).

## Trainer Side

=== "sharded_rdt"

    ```python
    from vllm.distributed.weight_transfer import (
        ModuleSource,
        HTTPVLLMWeightSyncClient,
        WeightTransferTrainerFactory,
    )
    from vllm.distributed.weight_transfer.sharded_rdt_trainer import (
        ShardedRDTTrainerInitInfo,
    )

    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=ShardedRDTTrainerInitInfo(
            rank=rank,                                # rank 0 is the sender
            num_consumers=8,                          # inference workers, fleet-wide
            trainer_actor_namespace="my_namespace",   # must be visible to the workers
        ),
        client=HTTPVLLMWeightSyncClient("http://localhost:8000"),
        source=ModuleSource(model),
    )

    engine.send_weights()   # once per sync, on every trainer rank
    ```

=== "sharded_nixl"

    ```python
    from vllm.distributed.weight_transfer import (
        ModuleSource,
        HTTPVLLMWeightSyncClient,
        WeightTransferTrainerFactory,
    )
    from vllm.distributed.weight_transfer.sharded_nixl_trainer import (
        ShardedNIXLTrainerInitInfo,
    )

    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=ShardedNIXLTrainerInitInfo(
            rank=rank,                                # rank 0 is the sender
            num_consumers=8,                          # inference workers, fleet-wide
        ),
        client=HTTPVLLMWeightSyncClient("http://localhost:8000"),
        source=ModuleSource(model),
    )

    engine.send_weights()   # once per sync, on every trainer rank
    ```

`trainer_init` and `send_weights` run on **every** trainer rank: each one owns a server and takes part in the gathers, while only rank 0 drives the inference-side calls. Any [`VLLMWeightSyncClient`](base.md#vllmweightsyncclient) works.

To adapt a trainer that is not a plain `nn.Module` (a Megatron export, a raw sharded checkpoint), subclass [`WeightSource`](base.md#weightsource).

### Trainer init info

`ShardedRDTTrainerInitInfo` and `ShardedNIXLTrainerInitInfo` have the same fields, but for one.

| Field | Default | Description |
| ----- | ------- | ----------- |
| `rank` | — | Keyword-only. This trainer rank; **0 is the sender**. Must equal the default process group rank, since `owners` are matched against it |
| `num_consumers` | — | Inference workers across the whole fleet (TP × PP × DP) |
| `workers_per_replica` | 0 | Workers per inference deployment, when several independent deployments share the trainer; 0 means one |
| `trainer_actor_namespace` | `None` | `sharded_rdt` only. Ray namespace for the producer actors; the workers resolve them by name there |
| `buffer_bytes` | 1 GiB | Most bytes one pull moves, and the size of a gather unit. It must hold one row (first dimension) of every tensor a worker receives |
| `num_buffers` | 2 | Pulls each worker keeps in flight |
| `gather_lookahead` | 2 | Units the gather loop runs ahead of the workers; at most `gather_lookahead + 1` units are resident on a trainer rank |
| `stall_timeout_s` | 300.0 | Seconds without progress before the sync fails. A liveness backstop for a worker that dies mid-sync, not a latency target |
| `retransmit` | `""` | The route shape of [inference re-transmit](#inference-re-transmit): `"two_waves"`, `"tree"` or `"ring"`; empty for none. It needs `workers_per_replica` |

**Several deployments.** Set `workers_per_replica` on the trainer. Each deployment then sets `replica_rank` (its index, from 0) and `num_replicas` in the init info it forwards to its workers. Two deployments with the same `replica_rank` fail the sync at their first repeated pull. The deployments must be identical (model, parallelism, `buffer_bytes`); a worker whose buckets differ from the same worker of another deployment is refused when it registers. They share the trainer's arena, so a deployment that runs ahead may wait for a slower one.

Each trainer rank's GPU holds its server's arena, `(num_buffers × workers of one deployment pulling from it + 1) × buffer_bytes` bytes, and up to `gather_lookahead + 1` gathered units. With EP every worker of a deployment may pull from every rank, so the arena grows with the deployment's size, but not with the number of deployments.

For example, a 235B model with `pp=2` and one TP=2 deployment has two workers pulling from each rank. At the defaults (1 GiB, 2 buffers, lookahead 2), that is a 5 GiB arena plus up to three gathered units (≤ 3 GiB, unless a single tensor is larger than `buffer_bytes`) per trainer rank, and a receive arena of at most 2 GiB per worker.

## Limitations

- **Separate fleets only.** The trainer and the inference workers run on different GPUs; colocated setups need [IPC](ipc.md).
- **Direct reload only**, with its [refused configurations](../direct_reload.md#refused-configurations); the load plan also refuses EPLB and online quantization.
- **GPU staging only.** Pulls land in GPU memory.
- `sharded_rdt`: Ray's RDT APIs used here are alpha. With many trainer ranks, keep Ray's NIXL remote-agent cache (`RAY_NIXL_REMOTE_AGENT_CACHE_MAXSIZE`, default 1000) at least the number of trainer ranks.
- `sharded_nixl`: NIXL's UCX backend only.

## Examples

- [Small MoE on 4 GPUs, `sharded_rdt`](../../../../examples/rl/rlhf_sharded_rdt_small_ep.py): 2 FSDP2 trainer ranks to 2 vLLM DP ranks with expert parallelism, one node. It checks that the sync moved the weights and that a second sync leaves generation unchanged, so it runs unattended in CI. `RDT_BUFFER_BYTES` and `RDT_NUM_BUFFERS` set the transfer settings.
- [Small MoE on 2 GPUs, `sharded_nixl`](../../../../examples/rl/rlhf_http_sharded_nixl.py): one trainer process to one or more `vllm serve` (`NIXL_DEPLOYMENTS`), driven over HTTP, one node. It makes the same two checks, and that the deployments agree. `NIXL_BUFFER_BYTES` and `NIXL_NUM_BUFFERS` set the transfer settings, and `NIXL_RETRANSMIT` the route shape.
- [Two deployments on 4 GPUs, `sharded_rdt`](../../../../examples/rl/rlhf_sharded_rdt_deployments.py): 2 FSDP2 trainer ranks to two `vllm serve` of one worker each, one node. `RDT_RETRANSMIT` sets the route shape.

For a full RL trainer, SkyRL integrates `sharded_rdt` with Megatron and FSDP: [NovaSky-AI/SkyRL#1753](https://github.com/NovaSky-AI/SkyRL/pull/1753).
