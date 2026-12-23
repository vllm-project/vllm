# IPC Engine

The IPC weight transfer engine uses **CUDA IPC** (Inter-Process Communication) handles to share GPU memory directly between the trainer and inference workers on the **same GPU**. This avoids any data copying, making it the most efficient option when colocating training and inference. Multi-GPU setups are supported — weights are all gathered by each GPU and are extracted by the correct colocated process.

## When to Use IPC

- Training and inference share the **same GPU(s)** (colocated)

## How It Works

1. The trainer creates CUDA tensors for each weight and generates IPC handles using `torch.multiprocessing.reductions.reduce_tensor`. In multi-GPU setups (e.g. FSDP), each trainer rank materializes the full tensor for each parameter onto its own GPU before generating the handle — which `ModuleSource` does for you. With the built-in `IPCTrainerWeightTransferEngine` helper, every rank must own every parameter (partitioned sources are rejected at `trainer_init`); if workers need different parameter subsets (such as EP-local MoE experts without cross-rank all-gather), use the underlying `/update_weights` + `GPUWorker` protocol with [Rank-Local Updates](#rank-local-updates).
2. Every trainer rank contributes its handles to an all-gather; the sender merges them so each payload maps every GPU UUID to its args, and ships the merged handles to the inference engine through the client. Each worker reads only the handle for its own GPU.
3. The inference worker reconstructs the tensors from the handles using `rebuild_cuda_tensor`, reading directly from the trainer's GPU memory.

Unlike NCCL, IPC transfer is straight-line: `update_weights` *is* the transfer,
and it rides the client, so there is no concurrent broadcast to overlap with.

!!! note
    The handle all-gather in step 2 runs over the **default** process group, so it
    assumes that group is exactly the set of colocated trainer ranks and that the
    sender is a member. It is a no-op when no distributed group exists.

!!! warning
    IPC handles involve sending serialized Python objects. When using HTTP transport, you must set `VLLM_ALLOW_INSECURE_SERIALIZATION=1` on both the server and client. This is because IPC handles are pickled and base64-encoded for HTTP transmission.

## Inference Side

```python
from vllm import LLM
from vllm.config import WeightTransferConfig

llm = LLM(model="my-model", weight_transfer_config=WeightTransferConfig(backend="ipc"))
```

```bash
vllm serve my-model --weight-transfer-config '{"backend": "ipc"}'
```

IPC needs no data-plane rendezvous, so `init_transfer_engine` opens no channel —
it only records the `packed` flag the trainer ships at the handshake, which
`receive_weights` then reads. Whether a transfer is packed is therefore never
something you configure on the inference side.

## Trainer Side

```python
from vllm.distributed.weight_transfer import (
    ModuleSource,
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo

engine = WeightTransferTrainerFactory.trainer_init(
    init_info=IPCTrainerInitInfo(rank=0, packed=False),   # rank 0 is the sender
    client=HTTPVLLMWeightSyncClient("http://localhost:8000"),
    source=ModuleSource(model),
)

engine.send_weights()   # once per sync
```

`send_weights()` drives `start_weight_update`, the transfer itself, and
`finish_weight_update`, and holds strong references to the IPC-shared copies
until after the post-send barrier — the consumer's views would otherwise dangle.

Any [`VLLMWeightSyncClient`](base.md#vllmweightsyncclient) works here — the
built-in HTTP and Ray clients, or an adapter for your own stack. The engine is
identical either way.

### `IPCTrainerInitInfo`

| Field | Default | Description |
| ----- | ------- | ----------- |
| `rank` | — | Keyword-only. This trainer process's rank; **0 is the sender** |
| `packed` | `False` | Chunked, bounded-memory transfer (see below) |
| `packed_buffer_size_bytes` | 1 GiB | Chunk size when `packed=True`, rounded down to a multiple of 16 |

`packed` is a must-agree wire param: `trainer_init` ships it to the worker, which
records it and decodes accordingly. It is not a `WeightTransferConfig` field and
not a per-round `update_weights` field. `packed_buffer_size_bytes` is
producer-only — the producer sends the chunk size with the first chunk.

## Packed (Chunked) Transfer

By default, all weights are sent in a single `update_weights` call. For large
models, this requires the full model to reside in GPU memory on both sides
simultaneously. Setting `packed=True` enables **chunked transfer** with bounded
GPU memory:

- Weights are laid out as one byte stream, each starting 16-byte aligned, and cut into chunks of `packed_buffer_size_bytes`; a tensor larger than a chunk is split across chunks (the same layout as NCCL packed transfer).
- Each chunk is sent as a separate `update_weights` call within a single `start_weight_update` / `finish_weight_update` bracket, so the model is prepared for reloading once at the start and finalized once at the end regardless of chunk count.
- One buffer on the engine's CUDA device, reused for every chunk of a transfer, bounds its extra GPU memory: up to `packed_buffer_size_bytes`, smaller for a transfer that fits in one chunk (it starts at 64 MiB, or the first chunk's bytes if larger, and doubles as needed; while growing, the old buffer is briefly held too and may stay reserved by PyTorch's caching allocator). CPU-resident sources work too but are copied synchronously, which is slower. A non-contiguous tensor split across chunks also needs a contiguous copy of its full size on the trainer while it is sent.

```python
engine = WeightTransferTrainerFactory.trainer_init(
    init_info=IPCTrainerInitInfo(
        rank=0,
        packed=True,
        packed_buffer_size_bytes=256 * 1024 * 1024,  # 256 MB chunks
    ),
    client=client,
    source=ModuleSource(model),
)
```

On a multi-rank trainer the producer reuses one buffer across chunks, so packed
mode carries a per-chunk barrier across ranks: without it, a rank could overwrite
its buffer while its colocated worker is still reading the current chunk. This is
handled inside `send_weights()`.

## Trainer Without vLLM over HTTP

A colocated trainer can speak the [HTTP endpoints](../README.md#api-endpoints)
directly, with only PyTorch and an HTTP client. The server needs
`VLLM_ALLOW_INSECURE_SERIALIZATION=1`; without it, init and start return 200 and
the first `/update_weights` returns 500. Reference:
[`rlhf_http_ipc_no_vllm.py`](../../../../examples/rl/rlhf_http_ipc_no_vllm.py).

`POST /init_weight_transfer_engine` body: `{"init_info": {"packed": false}}`.

`POST /update_weights` body `{"update_info": {...}}`:

| Field | Meaning |
| ----- | ------- |
| `names`, `dtype_names`, `shapes` | Checkpoint names, `torch` dtype attribute names (`"bfloat16"`), full shapes. Packed: only the tensors whose first bytes are in this chunk |
| `ipc_handles_pickled` | `base64(pickle.dumps(handles))`. Unpacked: a list with one dict per name. Packed: one dict for the shared buffer in the first chunk, `{}` in the rest |
| `chunk_capacity` | Packed: the chunk size in bytes, a multiple of 16, on the first chunk only |
| `last` | Packed: `true` on the chunk that ends the transfer, else `false` (the default) |

- A handle dict is `{gpu_uuid: reduce_tensor(t)[1]}` with one entry per GPU the
  server uses (`torch.multiprocessing.reductions.reduce_tensor`).
  `gpu_uuid = str(torch.cuda.get_device_properties(i).uuid)`, **without** the
  `GPU-` prefix that `nvidia-smi` prints. The worker overwrites `args[6]`
  (device index) with its own.
- `ipc_handles` (unpickled) is not JSON-serializable; over HTTP use
  `ipc_handles_pickled`.
- Packed: export one `uint8` buffer once per transfer, large enough for its
  largest chunk; send
  its handle and `chunk_capacity` with the first chunk only, and reuse it for
  every chunk. Lay the tensors'
  `t.contiguous().view(-1).view(torch.uint8)` bytes out as one stream, each
  tensor starting at a multiple of 16, and send a chunk each time the buffer is
  full (or only alignment padding would fit), then the rest; a tensor crossing
  a cut continues at offset 0 of the next chunk. Mark the last chunk `last`:
  `/finish_weight_update` fails if a transfer did not reach it; a new full
  update repairs the model. Synchronize before each
  `/update_weights`; do not overwrite the buffer until the call returns.
- Keep every exported tensor alive until `/finish_weight_update` returns, then
  drop the references and call `torch.cuda.ipc_collect()`.
- Multi-rank trainers: each rank exports handles for its own GPU, the ranks
  gather the `{uuid: args}` dicts to rank 0 over their own `torch.distributed`
  group and merge them per index, and rank 0 sends all HTTP. In packed mode,
  barrier before and after each `/update_weights`.

## Rank-Local Updates

While `IPCTrainerWeightTransferEngine` merges handles for every parameter into a
single shared `update_info` dict, the underlying `/update_weights` endpoint and
`GPUWorker` protocol (as well as `HTTPVLLMWeightSyncClient`,
`RayVLLMWeightSyncClient`, and `LLMWeightSyncClient`) also accept `update_info`
as a `list[dict]` to send different parameter subsets to each worker (for
example, EP-local MoE experts without cross-rank all-gather). This form is
IPC-only because collective backends require every worker to participate in the
same sequence of broadcasts.

### Indexing Rule

Each worker selects its own entry from the list in
`GPUWorker._local_update_info`:

```python
update_info[parallel_config.data_parallel_index * parallel_config.world_size + worker.rank]
```

Here `world_size` is the per-DP-replica worker count (`tensor_parallel_size * pipeline_parallel_size`),
and `data_parallel_index` is preserved even when `data_parallel_rank` is reset
for independent DP ranks.

### HTTP JSON Payload Example

Over HTTP, `POST /update_weights` accepts `{"update_info": [...]}` with one
`IPCWeightTransferUpdateInfo` dict per worker:

```json
{
  "update_info": [
    {
      "names": ["model.layers.0.mlp.experts.0.gate_proj.weight"],
      "dtype_names": ["bfloat16"],
      "shapes": [[2048, 4096]],
      "ipc_handles_pickled": "<base64(pickle.dumps([{gpu0_uuid: args0}]))>"
    },
    {
      "names": [],
      "dtype_names": [],
      "shapes": [],
      "ipc_handles": []
    }
  ]
}
```

- **Empty entries and `packed` mode:** Every worker's entry is validated against
  `IPCWeightTransferUpdateInfo`, so a bare `{}` is rejected. In **unpacked**
  mode, pass empty lists (`{"names": [], "dtype_names": [], "shapes": [], "ipc_handles": []}`,
  or `ipc_handles_pickled` encoding `[]`) for a worker that has no parameters in
  that call. In **packed** mode (`init_info: {"packed": true}`), each worker
  runs its own `PackedIpcConsumer`: each entry carries that worker's packed
  chunk fields (`chunk_capacity` and the buffer handle dict in
  `ipc_handles_pickled` on its first chunk, pickled `{}` on subsequent chunks,
  and `"last": true` on its final chunk). In packed mode, an empty `names: []`
  is only valid on a continuation chunk of a split tensor, and every worker must
  reach `"last": true` before `/finish_weight_update`.
- **Trainer rank to physical GPU alignment:** `IPCWeightTransferEngine` matches
  each handle by physical GPU UUID (`str(torch.cuda.get_device_properties(i).uuid)`).
  Ensure the entry at `data_parallel_index * world_size + worker.rank` carries
  handles exported from the exact physical GPU assigned to that vLLM worker
  (especially when `CUDA_VISIBLE_DEVICES` or Ray placement remaps logical device
  indices).
- **Per-server slicing at scale:** When driving multiple independent vLLM
  servers, send each server only the slice of `update_info` entries for that
  server's own workers (indexed `0..local_workers - 1`) rather than broadcasting
  a cluster-wide list to every server, avoiding `O(N^2)` HTTP payload fan-out.

## Limitations

- **Colocated only.** Each trainer rank shares memory with the inference worker
  on its own GPU; trainer and inference on separate GPUs need another backend.
- **Partitioned sources in `IPCTrainerWeightTransferEngine` (work in progress).**
  The built-in `IPCTrainerWeightTransferEngine` helper requires every trainer
  rank to own every parameter and rejects partitioned sources (such as pipeline
  stages or rank-local MoE experts) at `trainer_init`. The underlying
  `/update_weights` + `GPUWorker` protocol supports per-worker parameter subsets
  via `update_info: list[dict]` — see [Rank-Local Updates](#rank-local-updates).
- **A full copy per GPU (with `IPCTrainerWeightTransferEngine`).** Each rank
  materializes every parameter in full on its GPU when using
  `IPCTrainerWeightTransferEngine`. Unpacked, the whole model stays resident
  until the round finishes; set `packed=True` to bound it to one chunk, or use
  [Rank-Local Updates](#rank-local-updates) directly to transfer only each
  worker's local subset.
- **Default process group (with `IPCTrainerWeightTransferEngine`).** Its handle
  all-gather runs over the default process group, which must be exactly the
  colocated trainer ranks.

## Examples

- [RLHF with IPC weight syncing (`vllm serve`, HTTP)](../../../../examples/rl/rlhf_http_ipc.py) - **Start here.** Server and training model share a single GPU; HTTP control plane, CUDA IPC data plane. Launches and tears down its own server
- [IPC weight syncing from a trainer that does not import vLLM](../../../../examples/rl/rlhf_http_ipc_no_vllm.py) - `torch` + `requests` only, `ipc_handles_pickled` over HTTP; see [Trainer Without vLLM over HTTP](#trainer-without-vllm-over-http)
- [RLHF with IPC + FSDP2 and expert parallelism](../../../../examples/rl/rlhf_ipc_fsdp_ep.py) - Multi-rank trainer colocated with a `--data-parallel-size 4` server on the same 4 GPUs: every FSDP rank builds an engine and joins the handle all-gather, with packed chunking and sleep/wake around the transfer
