# NCCL Engine

The NCCL weight transfer engine uses [NCCL](https://developer.nvidia.com/nccl) broadcast operations to transfer weights from the trainer to inference workers. It supports **multi-node** and **multi-GPU** setups where the trainer and inference engine run on separate GPUs.

## When to Use NCCL

- Training and inference on **separate GPUs** (possibly across nodes)
- **Tensor-parallel** inference with multiple workers that all need the updated weights
- You need high-bandwidth, low-latency weight transfer over NVLink or InfiniBand

## How It Works

1. The trainer's broadcasting ranks and all inference workers join a shared NCCL process group using `StatelessProcessGroup` (vLLM's torch.distributed-independent group abstraction). Trainer rank 0 is group rank 0; with [several broadcasters](#broadcasting-ranks) they take `[0, rank_offset)` and workers follow them (`rank_offset` is 1 otherwise).
2. The trainer broadcasts weights to all workers simultaneously. Each worker receives and loads the weights.
3. Optionally, **packed tensor broadcasting** batches multiple small tensors into larger buffers with double/triple buffering and CUDA stream overlap for higher throughput. This implementation is based on [NeMo-RL's packed tensor](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/utils/packed_tensor.py).

The workers' `update_weights` and the trainer's broadcast run at the same time —
both sides rendezvous inside the same NCCL calls. The trainer engine
owns that concurrency internally.

## Inference Side

The inference side takes a plain backend selector. The rendezvous parameters and
the packing wire params arrive from the trainer at the init handshake.

```python
from vllm import LLM
from vllm.config import WeightTransferConfig

llm = LLM(model="my-model", weight_transfer_config=WeightTransferConfig(backend="nccl"))
```

```bash
vllm serve my-model --weight-transfer-config '{"backend": "nccl"}'
```

Nothing else is required: `init_weight_transfer_engine`, `start_weight_update`,
`update_weights`, and `finish_weight_update` are all driven remotely by the
trainer engine.

A new `init_weight_transfer_engine` call, such as one from a trainer that
restarted without calling `shutdown_weight_transfer_engine`, first destroys the
worker's previous communicator. For recovering a crashed rollout replica from a
live peer (`--load-format modelexpress`) and rebuilding a multi-replica NCCL
group with disjoint `rank_offset` slices, see
[Rollout Fault Tolerance](../../fault_tolerance.md).

## Trainer Side

```python
from vllm.distributed.weight_transfer import (
    ModuleSource,
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

engine = WeightTransferTrainerFactory.trainer_init(
    init_info=NCCLTrainerInitInfo(
        master_address=master_address,
        master_port=master_port,
        world_size=world_size,   # broadcasting trainer ranks + all inference workers
        rank=0,                  # this trainer rank; rank 0 is the sender
        packed=True,
    ),
    client=HTTPVLLMWeightSyncClient("http://localhost:8000"),  # or RayVLLMWeightSyncClient(llm)
    source=ModuleSource(model),
)

engine.send_weights()   # once per sync
```

`trainer_init` drives the whole handshake: it kicks off the inference side's
`init_weight_transfer_engine` (through the client) on a side thread while opening
the trainer's own rank-0 endpoint, since both ends must rendezvous together. It
builds the worker's init info itself, with `rank_offset` set to the number of
broadcasting ranks (1 unless the source is partitioned) and the same packed
params, so the two sides cannot disagree.

`send_weights()` then drives `start_weight_update`, `update_weights` — run
concurrently with the broadcast — and `finish_weight_update`, and returns only
once every transfer has drained.

### `NCCLTrainerInitInfo`

| Field | Default | Description |
| ----- | ------- | ----------- |
| `master_address` | — | Rendezvous host |
| `master_port` | — | Rendezvous port |
| `world_size` | — | Transfer NCCL group size: the [broadcasting trainer ranks](#broadcasting-ranks) plus the inference workers (`1 + num_workers` for a single sender). Other trainer ranks are not counted |
| `rank` | — | Keyword-only. This trainer process's rank; **0 is the sender** |
| `packed` | `True` | Use packed broadcasting |
| `packed_buffer_size_bytes` | 1 GiB | Packed buffer size |
| `packed_num_buffers` | 2 | Number of rotating buffers (double/triple buffering) |
| `use_load_plan` | `False` | Use a pre-recorded load plan for direct reload (requires direct reload and refuses online quantization; see [Direct Weight Reload](../direct_reload.md#known-limitations)) |
| `stall_timeout_s` | 300 | Seconds without transfer progress before a send or receive raises; see [Stall detection](#stall-detection) |

`packed` defaults to `True` here. The worker-side default is `False`, but it only
applies when no trainer ships a value — which, on this path, never happens.

### Packed Tensor Broadcasting

When `packed=True`, weight tensors are packed into large contiguous buffers
before broadcasting. This cuts the number of NCCL operations and uses
double/triple buffering with dedicated CUDA streams to overlap packing,
broadcasting, and unpacking.

You set `packed`, `packed_buffer_size_bytes`, and `packed_num_buffers` **only on
`NCCLTrainerInitInfo`**. The trainer propagates them to the worker inside
`trainer_init`, the worker records them at the handshake, and `receive_weights`
decodes with exactly the values the trainer encoded with. They are not per-round
`update_weights` fields.

!!! note "Memory"
    Each side holds a buffer of up to `packed_buffer_size_bytes` per rotating
    buffer, so up to `packed_buffer_size_bytes * packed_num_buffers` (2 GiB at
    the defaults); it is smaller for small transfers. On the trainer, each
    buffer starts at 64 MiB (or its first bytes, if more) and doubles as
    needed; while growing, the old buffer is briefly held too and may stay
    reserved by PyTorch's caching allocator. The workers size each receive
    buffer to its chunk. Lower `packed_buffer_size_bytes` if that is too much
    headroom. CPU-resident sources work but are copied synchronously, which is
    slower. A non-contiguous tensor split across chunks also needs a contiguous
    copy of its full size on the trainer while it is sent.

### Stall detection

Every wait in a packed send or receive is bounded by the time since the last
buffer slot completed. If no slot completes for `stall_timeout_s`, the waiting
side raises `WeightTransferStallError`: `send_weights` on the trainer,
`update_weights` on the workers. A slot covers the trainer-side gather of its
bytes, the broadcast and the worker-side load, so the limit does not grow with
model size; lower it if you know your per-slot time (the longest wait between
slots is logged at debug level each round). On the sender, a failed
`update_weights` call ends the wait at once instead of after the limit.

`stall_timeout_s` is set on `NCCLTrainerInitInfo` and shipped to the workers at
`trainer_init`. Unpacked transfers only enqueue their broadcasts, so they get
one stall window for their final drain instead of one per slot.

A stall error does not cancel device work already enqueued for the transfer,
so the communicator is unusable afterwards. Restart the process, rebuild the
transfer group and resend a complete model before serving from it.

### Metadata and `iter_full()` must agree

Dense NCCL builds the per-round update info from
[`metadata`](base.md#weightsource) and ships it ahead of the bytes; the worker
sizes its receive buffers from that info, and in packed mode cuts its chunk
boundaries from it. The bytes themselves come from the source's `iter_full()`.

If `iter_full()` disagrees with what `metadata` declared — a reordered, omitted, or
re-dtyped parameter — the two sides split the same byte stream differently. The
transfer then either hangs in NCCL waiting for a length that never arrives, or
loads garbage into the model.

The sender therefore checks each pair against the declared metadata as it goes,
one comparison per parameter, and raises naming the first divergent parameter
rather than letting it reach the wire. `ModuleSource` satisfies this by
construction. If you write a custom source — a Megatron export, an MoE re-fusing
pass — this is the invariant to test first.

### Broadcasting ranks

Each parameter is broadcast by its first owner (rank 0 when `owners` is unset).
When that is rank 0 for every parameter, rank 0 is the only broadcaster. Other
owners (FSDP peers of rank 0) only drive `iter_full()` to take part in the
gathers.

A partitioned source, such as pipeline stages declaring `owners=(stage
ranks...)`, has several broadcasters. They join the transfer group at group
ranks `[0, rank_offset)` in trainer-rank order, rank 0 always included. Every
rank derives this plan from `metadata`, which is identical on every rank, so
the broadcasters need no extra coordination. In `send_weights()`, rank 0 sends
one `update_weights` per broadcaster, in order, each tagged with that
broadcaster's group rank as `src`. Each broadcaster sends its own parameters
during its turn and receives and discards the others' to stay in the
collective. Initialize and call `send_weights()` on every trainer rank
concurrently.

Every parameter a rank owns must share its first owner, since each broadcaster
gathers and sends in its own turn. So with several broadcasters every parameter
must declare `owners`. Rank 0 is always in the transfer group and only gathers
in its own turn, so if it owns a parameter it must be that parameter's first
owner. `trainer_init` raises on every rank otherwise.

A failure on any broadcaster during an update is fatal for the transfer. That
rank raises immediately, but the other trainer ranks and the inference workers
can stay blocked in that update's broadcasts, so tear down the trainer job and
restart or re-initialize the inference engine before transferring again.

[`rlhf_nccl_multi_source.py`](../../../../examples/rl/rlhf_nccl_multi_source.py)
shows two pipeline stages updating one tensor-parallel inference engine.

### Metadata is sent once, then reused

Every `update_weights` call needs the list of parameters it carries: `names`,
`dtype_names` and `shapes`. For a large model that list is long (about 19,000
entries for Qwen3-30B-A3B), yet an RL trainer sends the same parameters every
round. So the worker remembers the list:

| `update_info` you send | What the worker loads |
| ---------------------- | --------------------- |
| `names`, `dtype_names`, `shapes` filled in | Exactly these parameters. The worker also saves this list. |
| All three lists empty (or `{}`) | The list saved by the previous `update_weights` call on the same model from the same `src`. |
| All three lists empty, nothing saved yet | Nothing. |

Rules to remember:

- **The first round must send the full list.** After that, send empty lists
  whenever the parameters are the same as last round.
- **Send the full list again whenever anything changes**: a parameter added,
  removed, renamed, reordered, re-dtyped or reshaped. The worker does not check
  that empty-list rounds still match what the trainer sends; a mismatch hangs in
  NCCL or loads wrong values.
- **The target model and the draft model keep separate lists.** A
  `/start_draft_weight_update` round reuses only the draft's list.
- **`init_weight_transfer_engine` clears every saved list**, so the first round
  after a re-init must send the full list again.

`NCCLTrainerWeightTransferEngine.send_weights` follows these rules for you: it
compares `metadata` with what the last successful round sent, and sends empty
lists when they are equal. You only need to think about them if you build
`update_info` yourself, for example over HTTP without vLLM.

## Trainer Without vLLM over HTTP

A trainer can speak the [HTTP endpoints](../README.md#api-endpoints) directly, with
only PyTorch and an HTTP client. It mints the `ncclUniqueId` itself and is NCCL
rank 0. Reference: [`rlhf_http_nccl_no_vllm.py`](../../../../examples/rl/rlhf_http_nccl_no_vllm.py).

`POST /init_weight_transfer_engine` body `{"init_info": {...}}`:

| Field | Default | Meaning |
| ----- | ------- | ------- |
| `nccl_unique_id_b64` | — | Standard (not URL-safe) base64 of the 128-byte `ncclUniqueId`. Replaces `master_address` / `master_port` |
| `rank_offset` | — | First worker rank; `1` for one trainer rank |
| `world_size` | — | Trainer ranks + `GET /get_world_size` |
| `packed` | `false` | Packed broadcasting |
| `packed_buffer_size_bytes` | 1 GiB | Must match the trainer's chunking |
| `packed_num_buffers` | 2 | Worker-side receive buffers |
| `stall_timeout_s` | 300 | Seconds without progress before `update_weights` fails; see [Stall detection](#stall-detection) |

- Worker rank = `rank_offset + dp_index * (TP * PP) + rank`.
- `/init_weight_transfer_engine` returns only after all ranks join: send it in
  the background while the trainer calls `ncclCommInitRank(world_size, uid, 0)`.
  There is no timeout; if the trainer never joins, the workers wait forever.
- Right after init every worker issues a warm-up `all_reduce` (sum) of
  `torch.zeros(1)` (one float32 element). The trainer must issue the same one
  before any other collective.

Each sync: `POST /start_weight_update`, then `POST /update_weights` with
`{"update_info": {"names", "dtype_names", "shapes"}}` **in the background**
while rank 0 broadcasts in `names` order, then `POST /finish_weight_update`.
`dtype_names` are `torch` attribute names (`"bfloat16"`); `shapes` are full
checkpoint shapes. From the second sync on, send `{"update_info": {}}` if the
parameters did not change; see
[Metadata is sent once, then reused](#metadata-is-sent-once-then-reused).
An optional `src` (default `0`, below `rank_offset`) selects the trainer rank
that broadcasts that update, so one start/finish lifecycle can carry updates
from several trainer ranks.

- Unpacked: one broadcast per tensor.
- Packed: lay the tensors' `t.contiguous().view(-1).view(torch.uint8)` bytes
  out in `names` order as one stream, each tensor starting at a multiple of 16,
  and cut it every `packed_buffer_size_bytes` (rounded down to 16); a tensor
  crossing a cut is split there; an empty tensor adds no padding. Broadcast
  each chunk as soon as it is full (or only alignment padding would fit),
  ending at its last byte, then the rest; a chunk of no bytes is not sent.

Trainer-side communicators without vLLM:

| Communicator | Status |
| ------------ | ------ |
| `torch.distributed.ProcessGroupNCCL` on a private `TCPStore` + `eager_connect_single_device` | Works; the unique id is read from store key `"0"`, a torch implementation detail (used by the example) |
| `ctypes` against torch's bundled `libnccl.so.2` | Works |
| `torch.cuda.nccl.init_rank` | Fails on Python 3.10+ (`PY_SSIZE_T_CLEAN` `SystemError`) |

## Sparse NCCL

Sparse, flat-index weight patches use
`WeightTransferConfig(backend="sparse_nccl")`. Names, full shapes, and flat
indices are interpreted in **checkpoint/Hugging Face coordinates**. Every
inference rank receives the same checkpoint-global patch, then the model's native
`load_weights()` maps it to rank-local TP/EP and packed runtime parameters.

Tensor parallelism is supported and does not have to match the trainer's layout.
Pipeline-parallel behavior is not covered by the current sparse NCCL GPU test.

!!! warning
    Sparse patches are written into live weights and are only correct when each runtime weight still holds its checkpoint values at checkpoint positions. Most violations are not detected and silently corrupt weights.

    - **Repacked or quantized weights.** Layers whose post-load processing reorders, pads, repacks or quantizes weights (FlashInfer, AITER, CPU and XPU MoE backends, quantized checkpoints, online quantization) are not supported; use dense NCCL.
    - **Weight loaders.** Each patched parameter's loader must end in one same-shaped floating-point `Tensor.copy_` of the loaded values; loaders that transform the stored parameter, combine elements, or write by slice assignment corrupt unchanged elements.
    - **Patch format.** Indices are `int32`, so elements at flat index 2**31 or above cannot be patched; values must be floating point and not NaN.
    - **Density.** Above roughly 20% of elements changed, dense NCCL is faster.

Sparse is a **delta** backend: each call supplies replacement patches rather
than a stable stream of the model's parameters. The engine therefore takes no
`WeightSource`; patches go straight to `send_weights(patches)`, and an empty
patch list is a no-op.

```python
from vllm.distributed.weight_transfer import (
    RayVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseNCCLTrainerInitInfo,
    SparseWeightPatch,
)

client = RayVLLMWeightSyncClient(llm)
engine = WeightTransferTrainerFactory.trainer_init(
    init_info=SparseNCCLTrainerInitInfo(
        master_address=master_address,
        master_port=master_port,
        world_size=world_size,
        rank=0,
    ),
    client=client,
)

patches = [
    SparseWeightPatch(
        name="model.layers.0.mlp.down_proj.weight",
        indices=flat_indices,           # int32, 1-D
        values=new_values,              # same length as indices
        full_shape=tuple(param.shape),  # required when sending via the engine
    )
]
engine.send_weights(patches)
```

Each `send_weights(patches)` call owns a complete one-shot `start` / `update` / `finish` lifecycle.

RL infrastructure that owns the generic worker lifecycle can keep one logical update open across bounded chunks without adding trainer-side session state:

```python
client.start_weight_update()
for patches in patch_chunks:
    engine.send_weight_chunk(patches)
client.finish_weight_update()
```

Sparse NCCL sends only `O(nnz)` indices and values, in batches of at most 512 MiB (a larger patch travels alone). Workers validate and apply each batch before receiving the next, so an invalid batch fails after earlier ones landed. By default, checkpoint application uses `O(N)` NaN staging through the native loader; pass `use_load_plan=True` with checkpoint `metadata` on `SparseNCCLTrainerInitInfo` to build a `LoadPlan` once at the first update and scatter received entries directly into live rank-local storage (skipping foreign EP experts and other PP stages without staging full checkpoint tensors). It requires direct reload without EPLB and the constraints in the warning above. The caller owns export/diff state and restart or reseed after a partial failure.

[`rlhf_sparse_nccl.py`](../../../../examples/rl/rlhf_sparse_nccl.py) demonstrates per-expert checkpoint patches with a Qwen3 MoE TP2/EP2 engine.

## Limitations

- **A broadcaster failure is fatal.** See
  [Broadcasting ranks](#broadcasting-ranks).
- **Full tensors on the wire.** Each broadcaster materializes its parameters in full and
  every worker receives all of it, whatever its tensor-parallel shard. For
  large or expert-parallel models, see the [sharded engine](sharded.md) or
  [NCCL M2N](m2n.md).
- Sparse NCCL's pipeline-parallel behavior is untested.
- Sparse NCCL doesn't support quantized checkpoints.
- **Sparse updates need copy-based weight loaders.** Unchanged elements are
  staged as NaN and kept by the loader's final `Tensor.copy_`; a loader that
  writes another way stores the NaN markers. A loader that transforms the
  incoming weight first (`transformed_weight_loader`) must keep NaN as NaN.

## Examples

- [RLHF with NCCL weight syncing (`vllm serve`, HTTP)](../../../../examples/rl/rlhf_http_nccl.py) - **Start here.** Trainer on one GPU, 2x tensor-parallel fp8 server on two others; HTTP control plane, NCCL data plane. Launches and tears down its own server
- [Multi-source NCCL weight syncing](../../../../examples/rl/rlhf_nccl_multi_source.py) - Two pipeline stages each broadcast their own parameters to one TP2 inference engine within a single lifecycle
- [NCCL weight syncing from a trainer that does not import vLLM](../../../../examples/rl/rlhf_http_nccl_no_vllm.py) - `torch` + `requests` only, `nccl_unique_id_b64` rendezvous; see [Trainer Without vLLM over HTTP](#trainer-without-vllm-over-http)
- [RLHF with NCCL + FSDP2 and expert parallelism](../../../../examples/rl/rlhf_nccl_fsdp_ep.py) - Multi-rank trainer: every FSDP rank builds an engine and joins the `full_tensor()` gather while only rank 0 touches the wire
- [RLHF with sparse NCCL weight syncing (offline, Ray)](../../../../examples/rl/rlhf_sparse_nccl.py) - Qwen3 MoE per-expert checkpoint updates with one trainer GPU and two TP2/EP2 inference GPUs
- [RLHF with async weight syncing (offline, Ray)](../../../../examples/rl/rlhf_async_new_apis.py) - Async generation with mid-flight pause, weight sync, resume, and validation against a fresh model; uses an in-process `AsyncLLMEngine` with `RayVLLMWeightSyncClient`
- [Checkpoint publisher and weight-update verifier](https://github.com/vllm-project/vllm/tree/vllm-state-transition-verifier/tools/state_transition_verifier) - On the `vllm-state-transition-verifier` branch. Pushes a local Hugging Face checkpoint into a running `vllm serve` over NCCL without a trainer, with fixed-token and GSM8K checks before and after the update; use it to verify weight updates for a new model before wiring up an RL framework. Get it with `git fetch origin vllm-state-transition-verifier && git checkout FETCH_HEAD -- tools/state_transition_verifier`, then start from `tools/state_transition_verifier/README.md`
