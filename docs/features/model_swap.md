# Model Swapping

`vllm swap` serves several models from one OpenAI-compatible endpoint on GPUs
that cannot hold them all at once. Each model is loaded the first time it is
requested. When a request needs a model that does not fit next to the ones that
are awake, the least recently used of them are put to sleep with
[Sleep Mode](sleep_mode.md), and woken up again when they are next requested.
Waking a sleeping model is much faster than loading it.

```bash
vllm swap models.yaml --port 8000
```

```yaml
# models.yaml
models:
  - serve:
      model: Qwen/Qwen3-0.6B
  - serve:
      model: Qwen/Qwen3-1.7B
```

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Hi"}]}'
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-1.7B", "messages": [{"role": "user", "content": "Hi"}]}'
```

`GET /v1/models` lists every configured model, whether or not it is loaded.

## Configuration

Each entry of `models` describes one model:

| Key | Default | Description |
| --- | --- | --- |
| `serve` | required | Options of [`vllm serve`](../cli/serve.md) for this model, written as in a [`--config` file](../configuration/serve_args.md). |
| `sleep-level` | `1` | Sleep level used to free the model's GPU memory: `1` keeps the weights in CPU memory, `2` discards them and reloads them from disk on wake-up. `null` stops the model's server instead, which also frees its CPU memory; the model is then loaded from scratch when it is next requested. |
| `idle-timeout` | none | Seconds without requests after which the model is put to sleep, as above, even if no other model needs its memory. |

Each model runs as its own unmodified `vllm serve` process, so everything that
`serve` supports is configured the same way: tensor and pipeline parallelism,
multi-node serving, quantization, LoRA modules, tool and reasoning parsers, and
so on. A model is requested by the names that `vllm serve` would give it:
`served-model-name` if set, otherwise `model`, plus the names of its
`lora-modules`.

`vllm swap` itself takes `--host`, `--port`, `--api-key` (or `VLLM_API_KEY`) and
`--uvicorn-log-level`. `host`, `port`, `uds` and `api-key` under `serve` are not
needed: the model servers listen on private Unix sockets.

## Which models are awake together

Models stay awake together as long as they fit, which is decided from two
`serve` options, per GPU:

- [`device-ids`](../cli/serve.md) names the GPUs a model runs on. A model
  without it is assumed to use every GPU.
- `gpu-memory-utilization` is the share of each of those GPUs that the model
  claims. A model without it claims the whole GPU.

The shares of the awake models on a GPU add up to at most 1. So by default only
one model is awake at a time, models on different GPUs never swap, and models
that share a GPU stay awake together when their shares allow it:

```yaml
models:
  # These two fit together on GPU 0 and are both kept awake.
  - serve:
      model: Qwen/Qwen3-0.6B
      device-ids: "0"
      gpu-memory-utilization: 0.3
  - serve:
      model: Qwen/Qwen3-1.7B
      device-ids: "0"
      gpu-memory-utilization: 0.6
  # This one swaps with both of them.
  - serve:
      model: Qwen/Qwen3-4B
      device-ids: "0"
  # This one runs on its own GPUs and is never put to sleep for the others.
  - serve:
      model: Qwen/Qwen3-30B-A3B
      device-ids: "1,2"
      tensor-parallel-size: 2
    idle-timeout: 600
```

Write `device-ids` as a comma-separated string, and the same way for every
model: either as indices or as UUIDs.

## Scheduling

Requests for an awake model are forwarded immediately and batched by its
engine as usual. Requests for a model that is not awake wait until the models
in its way have finished their in-flight requests, including streaming ones;
no request is aborted to make room.

Once a model is waiting, new requests for the models in its way queue behind
it, so steady traffic for one model cannot starve another. Waiting models are
served in the order of their oldest request, and all requests that were waiting
for a model when it wakes up are served, as one batch, before it can be put to
sleep again.

## Memory

`vllm swap` reads the free memory of the host and, on NVIDIA GPUs, of each GPU
before it changes a model's state, and makes room first instead of letting the
change fail:

- **Before loading a model that sets `gpu-memory-utilization`**, each of its
  GPUs must have that share free. A model that does not set it takes what is
  free.
- **Before waking a model up**, its GPUs must have free what its sleep released.
  If that cannot be freed, for example because another program took the
  memory, the model is stopped and loaded again.
- **Host memory** is checked from a model's second load on, which needs what
  its last load took.

To make room, sleeping models are stopped, least recently used first, until
enough is free. A sleeping model still holds the part of its GPU memory that
Sleep Mode does not release, such as its CUDA context and captured CUDA graphs
(about 0.6 GiB for a 135M-parameter model), and with `sleep-level: 1` a copy
of its weights in host memory, which its first sleep makes and it keeps while
awake. Stopping it frees both, and it is loaded from scratch when it is next
requested.

Sleeping models are therefore kept for as long as their memory is not needed,
so that they wake up quickly, and no longer. To never keep a model asleep, set
`sleep-level: null`.

Notes on sizing:

- Leave room in `gpu-memory-utilization` for other programs using the GPU.
- For models that are awake together on a GPU, also set
  [`kv-cache-memory-bytes`](../cli/serve.md). A model that starts next to a
  running one can otherwise overestimate its own memory use and fail to start.
- The first request for a model pays for a full load. After that, waking it up
  takes a small fraction of that time at level 1, and the time to read its
  weights again at level 2.

If a model fails to load, for example because its share of the GPU is too small
for it, its waiting requests fail with status 503 and the error is in the log.
The next request tries again.

## Limitations

- Models are served by one `vllm swap` process on one host. A model can itself
  span hosts with `--nnodes`.
- Requests are routed by the `model` field of their JSON or multipart body.
  Endpoints without one, such as `/tokenizer_info`, `/metrics` and
  `/v1/load_lora_adapter`, and the `/v1/realtime` WebSocket are not served.
- `--grpc`, `--headless` and `--data-parallel-multi-port-external-lb` are not
  supported under `serve`.
- The model servers run with `VLLM_SERVER_DEV_MODE=1`, which the sleep endpoints
  need, and log its security warning. Their development endpoints are reachable
  only through their private sockets; `vllm swap` does not forward them unless
  it is started with `VLLM_SERVER_DEV_MODE=1` itself.
- Free GPU memory is read through NVML. On other GPUs, only the configured
  shares are accounted for, and sleeping models are not stopped to make room.
- The host memory that a model needs is not known before its first load, and
  the copy of its weights that its first level 1 sleep makes is not checked
  against the free host memory.
- One model at a time is loaded, woken up or put to sleep, also when the
  models are on different GPUs. Requests for models that are awake are not
  held up.
- `vllm swap` has no options for TLS or CORS.
