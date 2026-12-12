# IPC Engine

The IPC weight transfer engine uses **CUDA IPC** (Inter-Process Communication) handles to share GPU memory directly between the trainer and inference workers on the **same GPU**. This avoids any data copying, making it the most efficient option when colocating training and inference. Multi-GPU setups are supported — weights are all gathered by each GPU and are extracted by the correct colocated process.

## When to Use IPC

- Training and inference share the **same GPU(s)** (colocated)

## How It Works

1. The trainer creates CUDA tensors for each weight and generates IPC handles using `torch.multiprocessing.reductions.reduce_tensor`. In multi-GPU setups (e.g. FSDP), each trainer rank materializes the full tensor for each parameter onto its own GPU before generating the handle — which `ModuleSource` does for you. Each rank serves its colocated worker, so every rank must own every parameter; a partitioned source is rejected.
2. Every trainer rank contributes its handles to an all-gather. The sender merges the handles by GPU UUID and sends them through the client. Each worker reads the handle for its own GPU.
3. The inference worker reconstructs the tensors from the handles using `rebuild_cuda_tensor`, reading directly from the trainer's GPU memory.

Unlike NCCL, IPC transfer is straight-line: `update_weights` *is* the transfer,
and it rides the client, so there is no concurrent broadcast to overlap with.

!!! note
    The handle all-gather in step 2 runs over the **default** process group, so it
    assumes that group is exactly the set of colocated trainer ranks and that the
    sender is a member. It is a no-op when no distributed group exists.

The built-in HTTP and Ray clients carry CUDA IPC handles as structured metadata.
For HTTP, the metadata is JSON with base64 strings for the binary handles. Use
the HTTP weight-transfer endpoints with trusted trainers as described in the
[security guide](../../../usage/security.md).

## Inference Side

```python
from vllm import LLM
from vllm.config import WeightTransferConfig

llm = LLM(model="my-model", weight_transfer_config=WeightTransferConfig(backend="ipc"))
```

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve my-model --weight-transfer-config '{"backend": "ipc"}'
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
directly, with only PyTorch and an HTTP client. Set `VLLM_SERVER_DEV_MODE=1` on
the server to expose the endpoints. See
[`rlhf_http_ipc_no_vllm.py`](../../../../examples/rl/rlhf_http_ipc_no_vllm.py).

`POST /init_weight_transfer_engine` body: `{"init_info": {"packed": false}}`.

`POST /update_weights` body `{"update_info": {...}}`:

| Field | Meaning |
| ----- | ------- |
| `names`, `dtype_names`, `shapes` | Checkpoint names, `torch` dtype attribute names (`"bfloat16"`), full shapes. Packed: only the tensors whose first bytes are in this chunk |
| `ipc_handles` | Unpacked: a list with one `{gpu_uuid: handle}` object per name. Packed: one `{gpu_uuid: handle}` object for the shared buffer in the first chunk, `{}` in later chunks |
| `chunk_capacity` | Packed: the chunk size in bytes, a multiple of 16, on the first chunk only |
| `last` | Packed: `true` on the chunk that ends the transfer, else `false` (the default) |

Each handle object encodes the metadata from
`torch.multiprocessing.reductions.reduce_tensor(t)[1]`. The tensor and storage
classes are supplied by the receiver. The handle map has one entry per GPU the
server uses. Use `str(torch.cuda.get_device_properties(i).uuid)` as the key,
omitting the `GPU-` prefix printed by `nvidia-smi`.

| Handle field | JSON type and meaning |
| ------------ | --------------------- |
| `tensor_size`, `tensor_stride` | Arrays of integer dimensions and strides |
| `tensor_offset` | Integer offset into the storage, measured in elements |
| `dtype` | PyTorch dtype name as a string, such as `"bfloat16"` |
| `storage_device` | Integer CUDA device index on the trainer. The worker uses its own index for the matching GPU UUID |
| `storage_handle`, `ref_counter_handle` | Base64 strings. For empty storage, use empty strings for absent handles |
| `storage_size_bytes`, `storage_offset_bytes` | Integer storage size and offset in bytes |
| `requires_grad`, `event_sync_required` | Booleans. Use `false` for the sync flag when the reducer returns `None` for empty storage |
| `ref_counter_offset` | Integer reference counter offset |
| `event_handle` | Base64 string, or `null` if absent |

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
  gather the `{uuid: handle}` dicts to rank 0 over their own `torch.distributed`
  group and merge them per index, and rank 0 sends all HTTP. In packed mode,
  barrier before and after each `/update_weights`.

## Rank-Local Updates

For different parameter subsets per worker, `update_info` may be a list indexed
by worker rank. This form is IPC-only because collective backends require every
worker to participate.

## Limitations

- **Colocated only.** Each trainer rank shares memory with the inference worker
  on its own GPU; trainer and inference on separate GPUs need another backend.
- **Pipeline-parallel trainers are not supported yet (work in progress).** Every
  trainer rank serves its colocated worker the whole model, so every rank must
  own every parameter. A source whose ranks own different parameters (pipeline
  stages, or experts held by only some ranks) is rejected at `trainer_init`.
- **A full copy per GPU.** Each rank materializes every parameter in full on its
  GPU. Unpacked, the whole model stays resident until the round finishes; set
  `packed=True` to bound it to one chunk.
- The handle all-gather runs over the default process group, which must be
  exactly the colocated trainer ranks.

## Examples

- [RLHF with IPC weight syncing (`vllm serve`, HTTP)](../../../../examples/rl/rlhf_http_ipc.py) - **Start here.** Server and training model share a single GPU; HTTP control plane, CUDA IPC data plane. Launches and tears down its own server
- [IPC weight syncing from a trainer that does not import vLLM](../../../../examples/rl/rlhf_http_ipc_no_vllm.py) - sends JSON `ipc_handles` over HTTP. See [Trainer Without vLLM over HTTP](#trainer-without-vllm-over-http)
- [RLHF with IPC + FSDP2 and expert parallelism](../../../../examples/rl/rlhf_ipc_fsdp_ep.py) - Multi-rank trainer colocated with a `--data-parallel-size 4` server on the same 4 GPUs: every FSDP rank builds an engine and joins the handle all-gather, with packed chunking and sleep/wake around the transfer
