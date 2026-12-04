# vllm-frontend-rs

This is a Rust drop-in alternative frontend for vLLM. The current goal is to rebuild the northbound serving layer in Rust while still talking to the core Python vLLM engine process(es) via ZMQ over the existing engine boundary.

It should still be considered experimental, and is not feature-complete. We are working to add more functionality from the python front-end.

See <https://github.com/Inferact/vllm-frontend-rs> for the original commit history before it was moved into the main vllm repo.

## Architecture

The component is organized as a Cargo workspace with several crates, layered bottom-up:

```text
┌─────────────────────────────────┐
│  vllm-cmd / vllm-rs             │  CLI entrypoint:
│                                 │  Python vLLM frontend subprocess
│                                 │  Rust managed-engine serve mode
│                                 │  Engine-free render mode
├─────────────────────────────────┤
│  vllm-server                    │  OpenAI-compatible HTTP API (axum)
├─────────────────────────────────┤
│  vllm-chat                      │  Chat completions: template rendering,
│                                 │  structured assistant events,
│                                 │  reasoning & tool parsing
├─────────────────────────────────┤
│  vllm-text                      │  Tokenizer & incremental detokenizer
├─────────────────────────────────┤
│  vllm-llm                       │  Thin token-in/token-out facade over
│                                 │  the engine client
├─────────────────────────────────┤
│  vllm-engine-core-client        │  ZMQ transport + MessagePack protocol
│                                 │  for the headless vLLM engine
└─────────────────────────────────┘
```

`vllm-rs` integrates into Python `vllm` as a Rust frontend subprocess.
Python owns process startup and launches the Rust API server as a Python-supervised worker, while
passing the inherited listening socket and transport addresses into `vllm-rs`.

For example:

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve Qwen/Qwen3-0.6B
```

To also expose the Rust frontend's gRPC inference, control, KV event, and render
services, add `--grpc-port`. The HTTP listener remains on `--port`:

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 8000 --grpc-port 50051
```

The gRPC listener binds on `--host` like HTTP, or on `127.0.0.1` when HTTP uses
`--uds`. When HTTP uses TCP, its port and the gRPC port must differ unless
requesting an automatically assigned port with `0`.

This also works with Python-supervised hybrid data parallelism. It requires a
frontend process and cannot be combined with `--headless` or
`--data-parallel-multi-port-external-lb`.

The separate `vllm serve MODEL --grpc --port 50051` command launches the Python
SMG `VllmEngine` gRPC server in place of HTTP. The Rust listener exposes the
`vllm.Inference`, `vllm.Control`, `vllm.KvEvents`, and `vllm.Render` services alongside HTTP.
`vllm.KvEvents` streams the KV cache events of engines started with
`--kv-events-config`; see [the protocol notes](proto/README.md#kv-cache-events). These are different
gRPC APIs; `--grpc` and `--grpc-port` are mutually exclusive.

### gRPC health checks

The gRPC listener also serves `grpc.health.v1.Health`. Kubernetes probes should
use the `liveness` service for liveness and `readiness` for readiness; see
[Rust frontend gRPC health checks](../docs/deployment/k8s.md#rust-frontend-grpc-health-checks).

### RL weight synchronization

With `VLLM_SERVER_DEV_MODE=1`, the Rust frontend supports the HTTP weight-transfer
lifecycle used by `HTTPVLLMWeightSyncClient`: initialization, starting an update,
transferring weights, and finishing the update. It also supports draft-model
updates and `/update_weight_version` and `/weight_info` for version tracking.

For trainer-side usage, see the [IPC](../examples/rl/rlhf_http_ipc.py) and
[NCCL](../examples/rl/rlhf_http_nccl.py) examples. Configure the weight-transfer
backend on the server and pause generation during updates, as shown there.

### External Engine

`vllm-rs serve` can be run standalone with `--data-parallel-size-local 0` when the Python engines
are started elsewhere and this node should run only the Rust frontend. The frontend still uses
the global `--data-parallel-size` to determine how many engines it expects to join the shared handshake.

```bash
vllm serve Qwen/Qwen3-0.6B \
  --headless \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 62100 \
  --data-parallel-size 1 \
  --data-parallel-size-local 1
```

Then start the Rust frontend-only server:

```bash
vllm-rs serve Qwen/Qwen3-0.6B \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 62100 \
  --data-parallel-size 1 \
  --data-parallel-size-local 0
```

To build the `vllm-rs` in isolation:

```bash
# from the local checkout
./tools/build_rust.sh
```

### Hybrid and External DP Load Balancing

Like `vllm serve` (see [Data Parallel Deployment](../docs/serving/data_parallel_deployment.md)), `vllm-rs serve` can run one Rust frontend per node that serves only the node's data parallel ranks, with an upstream load balancer spreading requests across nodes. Every node passes the global `--data-parallel-size`, the address of the node that owns rank 0 as `--data-parallel-address`, and the same explicit `--data-parallel-rpc-port`, because all engines join the handshake of the rank-0 frontend. For MoE models, the rank-0 frontend also runs the DP coordinator.

```bash
# Node 0: ranks 0-1
vllm-rs serve <moe-model> \
  --data-parallel-size 4 --data-parallel-size-local 2 --data-parallel-hybrid-lb \
  --data-parallel-address 10.0.0.1 --data-parallel-rpc-port 13345
# Node 1: ranks 2-3
vllm-rs serve <moe-model> \
  --data-parallel-size 4 --data-parallel-size-local 2 --data-parallel-start-rank 2 \
  --data-parallel-address 10.0.0.1 --data-parallel-rpc-port 13345
```

For external load balancing, start one `vllm-rs serve` per rank with `--data-parallel-rank <rank>`. A request can be pinned to one of a frontend's ranks with the `X-data-parallel-rank` header, which takes the global rank. Unlike `vllm serve`, `--data-parallel-rpc-port` has no default here and ranks are not inferred from `--nnodes`/`--node-rank`.

### Engine-free renderer

`vllm-rs render` serves request preprocessing without starting or connecting
to a Python inference engine:

```bash
cargo run --manifest-path rust/Cargo.toml -p vllm-cmd --release -- \
  render Qwen/Qwen3-32B \
  --host 127.0.0.1 --max-model-len 32768
```

It exposes `/v1/chat/completions/render` and `/v1/completions/render`. Only
tokenizer, model and processor configuration files are loaded; model weights,
PyTorch, and vLLM kernels are not required.

For multimodal models, chat render fetches and preprocesses images, video and
audio, and returns them as the `features` object that `/inference/v1/generate`
accepts, in the format the Python render API uses. The tensors are produced in
`--dtype`, which must match the engine's: `auto` (the default) follows the
model config, running float32 checkpoints in bfloat16 like vLLM, but unlike
vLLM it does not look at the weights or the GPU, so pass the engine's dtype
when they decide it. Set `--max-model-len` to the engine's too: some image
processors size images to fit the context. Large images make `features` big;
the generate server may need `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` raised above
its 32 MiB default to accept them; the same limit applies to gRPC request
messages. Set
`"mm_payload": "none"` on a render request to get only item hashes and
placeholder ranges, for example for cache-aware routing; such a response cannot
be sent to generate. `"mm_payload": "metadata"` drops the processed tensors but
keeps each item's `keep_on_cpu` fields as `mm_metadata`, for prefill that loads
the embeddings through the EC connector, or decode that takes the prefill KV:
generate accepts such features only with `ec_transfer_params`, or with
`kv_transfer_params` that set `do_remote_prefill` on an engine that accepts
missing multimodal embeddings (then also with `--language-model-only`), and
render returns a 400 if a modality has no such field; `kwargs_refs` is not
supported. Pass `--language-model-only` to skip multimodal processing, and set
`--limit-mm-per-prompt` to the engine's limits so that render enforces the same
item counts. The `VLLM_MAX_MEDIA_PREPROCESSING_BYTES` setting applies to
supported Python processors.

Pass `--lora-modules name=path ...` to accept LoRA adapter names as the request
`model`; rendering does not load the adapter weights, and the adapter name is
passed through to generate.

To serve HTTPS, pass `--ssl-certfile`. If the certificate and private key are
in separate files, pass `--ssl-keyfile` for the key; otherwise the key is read from
the certificate file. For mTLS, pass `--ssl-ca-certs` with a CA
bundle and set `--ssl-cert-reqs` to `1` (optional) or `2` (required) to
verify client certificates. Use `--ssl-ciphers` to override the default
OpenSSL cipher list.

```bash
# Combined PEM (cert + key in one file):
vllm-rs \
  render Qwen/Qwen3-32B \
  --host 127.0.0.1 --max-model-len 32768 \
  --ssl-certfile /path/to/combined.pem

# Separate cert and key files:
vllm-rs \
  render Qwen/Qwen3-32B \
  --host 127.0.0.1 --max-model-len 32768 \
  --ssl-certfile /path/to/cert.pem --ssl-keyfile /path/to/key.pem
```

The render endpoints return the public token-in `GenerateRequest` consumed by
the Rust `/inference/v1/generate` endpoint. A chat render response, or one item
from a completion render response, can be submitted to that endpoint without
changing its fields.

The render and inference paths use the same `vllm-chat` and `vllm-text`
request-preparation logic; render mode stops before engine submission.
Tool-call and reasoning parsers use model-based auto-detection by default. Use
`--tool-call-parser` and `--reasoning-parser` to override either selection;
unified parsers require the same selection for both options.

```bash
curl http://127.0.0.1:8000/v1/chat/completions/render \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-32B",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_completion_tokens": 16
  }'
```

Pass `--grpc-port` to also serve the `vllm.Render` gRPC service on `--host`.
`Render.RenderChat` accepts a typed chat request; `Render.Render` accepts a raw
JSON body with `API_CHAT`. The raw RPC's `mm_payload` enum alone controls media
output: unspecified and `MM_PAYLOAD_TENSORS` include inline tensors;
`MM_PAYLOAD_NONE` retains hashes and placeholder ranges only. JSON
`mm_payload` and `return_mm_kwargs` do not select the gRPC output mode.

Both responses include prompt token IDs, the structured-output constraint,
reasoning gate, preprocessed media, and `render_fingerprint`: a versioned
`rf1:<inputs-sha256>:<renderer-tag>` identifier. The digest covers the
canonical renderer-input manifest, while the tag identifies the concrete
renderer and tokenizer implementation. A generation worker can use it to
reject token IDs from an incompatible renderer.

For multimodal deployments, the render server must use the same resolved
`--max-model-len` as the generation worker. Both processes must also resolve
the same model files: an offline or warm-cache process fingerprints the
snapshot it has locally, so a different cache contents intentionally produces
a different fingerprint.
When comparing a Rust fingerprint with the Python frontend, avoid floating-point
values in map-valued renderer options: the frontends can parse some JSON float
literals differently before canonicalization (for example, `3e23`).
`vllm-rs render` always attempts to compute the value; `vllm-rs serve` does so
when `--enable-scale-out` is set. A failure is logged and does not prevent
startup, but the response's `render_fingerprint` is then empty and cannot be
used for compatibility checking.
See [the renderer documentation](../docs/serving/online_serving/renderer.md#rust-raw-json-grpc-rendering)
and [`render.proto`](proto/render.proto) for the contract.

### Example Request

After either full-frontend startup path, you can use any OpenAI-compatible
client against the inference endpoints:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "stream": true
  }'
```
