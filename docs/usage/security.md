# Security

## Inter-Node Communication

All communications between nodes in a multi-node vLLM deployment are **insecure by default** and must be protected by placing the nodes on an isolated network. This includes:

1. PyTorch Distributed communications
2. KV cache transfer communications
3. Tensor, Pipeline, and Data parallel communications

### Configuration Options for Inter-Node Communications

The following options control internode communications in vLLM:

#### 1. **Environment Variables:**

- `VLLM_HOST_IP`: Sets the IP address for vLLM processes to communicate on

#### 2. **KV Cache Transfer Configuration:**

- `--kv-ip`: The IP address for KV cache transfer communications (default: 127.0.0.1)
- `--kv-port`: The port for KV cache transfer communications (default: 14579)

#### 3. **Data Parallel Configuration:**

- `data_parallel_master_ip`: IP of the data parallel master (default: 127.0.0.1)
- `data_parallel_master_port`: Port of the data parallel master (default: 29500)

### Notes on PyTorch Distributed

vLLM uses PyTorch's distributed features for some internode communication. For
detailed information about PyTorch Distributed security considerations, please
refer to the [PyTorch Security
Guide](https://github.com/pytorch/pytorch/security/policy#using-distributed-features).

Key points from the PyTorch security guide:

- PyTorch Distributed features are intended for internal communication only
- They are not built for use in untrusted environments or networks
- No authorization protocol is included for performance reasons
- Messages are sent unencrypted
- Connections are accepted from anywhere without checks

## Security Recommendations

### 1. **Network Isolation:**

- Deploy vLLM nodes on a dedicated, isolated network
- Use network segmentation to prevent unauthorized access
- Implement appropriate firewall rules

### 2. **Configuration Best Practices:**

- Always set `VLLM_HOST_IP` to a specific IP address rather than using defaults
- Configure firewalls to only allow necessary ports between nodes

### 3. **Access Control:**

- Restrict physical and network access to the deployment environment
- Implement proper authentication and authorization for management interfaces
- Follow the principle of least privilege for all system components

### 4. **Restrict Domains Access for Media URLs:**

Restrict domains that vLLM can access for media URLs by setting
`--allowed-media-domains` to prevent Server-Side Request Forgery (SSRF) attacks.
(e.g. `--allowed-media-domains upload.wikimedia.org github.com www.bogotobogo.com`)

This protection applies to both the online serving API (multimodal inputs) and
the **batch runner** (`vllm run-batch`), where `file_url` values in batch
transcription/translation requests are validated against the same allowlist.

Without domain restrictions, a malicious user could supply URLs that:

- **Target internal services**: Access internal network endpoints, cloud metadata
  services (e.g. `169.254.169.254`), or other services not intended to be
  publicly reachable (SSRF).
- **Consume excessive resources**: Point to extremely large files or slow
  endpoints, causing the server to download unbounded amounts of data and
  exhausting memory, disk, or network bandwidth.

By explicitly allowlisting only the domains you expect media to come from, you
significantly reduce the attack surface for these types of abuse.

Also, consider setting `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` to prevent HTTP
redirects from being followed to bypass domain restrictions.

### 5. **Restrict Media Download and Decode Sizes:**

Remote media responses and compressed media files can expand into gigabytes of
memory. vLLM enforces download and decode-size limits to prevent out-of-memory
denial of service:

| Environment Variable | Default | Description |
| --- | --- | --- |
| `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB` | `256` | Maximum size in MB for a single remote media response. Oversized responses are rejected while streaming before the full body is materialized in memory. |
| `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB` | `256` | Maximum total HTTP media bytes downloaded for one request, including concurrent downloads and retried attempts. Enforced while streaming. |
| `VLLM_MAX_IMAGE_PIXELS` | `178956970` (~179M pixels) | Maximum decoded image size in pixels. Images exceeding this are rejected before raster memory is allocated. Default matches PIL's built-in 2x decompression-bomb threshold (~680 MB for RGB). |
| `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | `715827880` (~683 MiB) | Maximum aggregate decoded image, video-frame, and audio bytes in one request. Images are charged at four bytes per pixel before decoding; audio is limited before decoding; video frames are charged at three bytes per pixel after frame sampling and before decoding, and a `video/jpeg` frame sequence is additionally charged for the stacked output array at three bytes per pixel per frame before that array is allocated. |
| `VLLM_MAX_MEDIA_PREPROCESSING_BYTES` | `715827880` (~683 MiB) | Maximum estimated preprocessing bytes per prompt in the supported Python processors below. This setting is independent of the request decode budget. |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | `25` | Maximum compressed filesize in MB for a single audio file. Enforced on all audio inputs (multimodal chat URLs, speech-to-text uploads, data: URLs, and local file paths) before decoding begins. |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | `600` | Maximum decoded audio duration in seconds. Prevents compressed audio from expanding into gigabytes of float32 PCM. |
| `VLLM_MAX_AUDIO_DECODE_BYTES` | `268435456` (256 MiB) | Maximum float32 PCM bytes that audio decoding may allocate. Guards against sample-rate forgery where an inflated header sample rate bypasses the duration guard while the actual frame count causes a multi-GiB allocation. |
| `VLLM_MAX_EMBED_DECODE_BYTES` | `2147483648` (2 GiB) | Maximum bytes a client-supplied embedding payload (`prompt_embeds`, `image_embeds`, `audio_embeds`, `video_embeds`) may allocate once densified. A sparse tensor carries its own declared shape, so a payload of a few hundred bytes can expand into hundreds of GiB, and a `torch.save` archive can deflate-compress its storages. The uncompressed archive size is checked before `torch.load` and the dense size before `to_dense()`, so the memory is never allocated. Set to `0` to disable. |

The request-wide media download and decode limits cover the entire batch in
online pooling, scoring, reranking, embedding, and batched chat requests.
When a synchronous HTTP media fetch follows a redirect, it closes the
intermediate response without reading its body.

Per-modality compressed file size limits can also be configured via
`--media-io-kwargs` (e.g. `{"image": {"max_filesize_mb": 256}}` — default `256`
MiB for images, or `{"audio": {"max_filesize_mb": ...}}` to override
`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`).

Setting any of these to `0` disables the corresponding limit. This is **not
recommended** for deployments exposed to untrusted users, as it removes the
protection against resource-exhaustion attacks.

### 6. Media preprocessing limit

The supported Python processors account for their allocations as follows.
The image and video tensor checks count items processed on the current
request. Cached items skip preprocessing, so a warm cache can admit a prompt
that a cold cache rejects. FunAudioChat's waveform item cap runs before cache
lookup.

- FunAudioChat derives a waveform item cap from peak buffers for padding, FFT,
  and log-Mel feature extraction. After decoding, it also counts waveform
  copies using each clip's sample count. The configured multimodal item limit
  applies to waveforms and `audio_embeds`.
- Qwen2-Audio and Qwen3-ASR estimate feature extraction memory for the entire
  prompt, including cached audio. The estimate accounts for padding and
  truncation settings. By default, Qwen2-Audio pads the batch to the configured
  maximum length, while Qwen3-ASR pads each clip independently.
- Nano Nemotron VL estimates host-side image preprocessing. The CPU resize
  path accounts for resized tiles, resize temporaries, and concatenation. It
  includes the largest full-resolution float32 source buffer when CPU
  normalization is enabled. The dynamic tiler charges the full-resolution
  `uint8` images staged for upload when resizing on the device.
- DeepSeek-VL2 and Molmo2 account for image tiles and temporary tensors before
  materializing them.
- DeepSeek-OCR and Unlimited-OCR account for all global views and local tiles
  in the document plus temporary buffers for one view. Size the limit for the
  page count and crop settings when serving long multi-page scans.
- Qwen3-VL and LLaVA-OneVision reserve video pixel tensor bytes before each
  clip is processed, then check the actual output bytes. Qwen3-VL also counts
  the concatenated output while the individual tensors are live. In the Python
  frontend, both processors accept up to 32 videos per prompt by default.
  The Qwen3-VL default also applies to processors that
  inherit from it: Qwen3.5, Qwen3-VL-MoE, Cosmos3, Cosmos3-Edge,
  InternS1-Pro, InternS2-Preview, InternS2-Mobius, LFM3-VL, LFM3-Omni,
  ColQwen3, ColQwen3.5, Alpamayo2-Super, and D3. Configure the count with
  `--limit-mm-per-prompt.video`. Frame, size, and embedding options alone do
  not change the default count.
- Gemma 4 and EmbeddingGemma2 reserve video patch tensor bytes before each
  clip is processed and account for the concatenated output while the
  individual tensors are live. EmbeddingGemma2 counts the frames the processor
  will keep when processor-side sampling is enabled.

## Security and Firewalls: Protecting Exposed vLLM Systems

While vLLM is designed to allow unsafe network services to be isolated to
private networks, there are components—such as dependencies and underlying
frameworks—that may open insecure services listening on all network interfaces,
sometimes outside of vLLM's direct control.

A major concern is the use of `torch.distributed`, which vLLM leverages for
distributed communication, including when using vLLM on a single host. When vLLM
uses TCP initialization (see [PyTorch TCP Initialization
documentation](https://docs.pytorch.org/docs/stable/distributed.html#tcp-initialization)),
PyTorch creates a `TCPStore` that, by default, listens on all network
interfaces. This means that unless additional protections are put in place,
these services may be accessible to any host that can reach your machine via any
network interface.

**From a PyTorch perspective, any use of `torch.distributed` should be
considered insecure by default.** This is a known and intentional behavior from
the PyTorch team.

### Firewall Configuration Guidance

The best way to protect your vLLM system is to carefully configure a firewall to
expose only the minimum network surface area necessary. In most cases, this
means:

- **Block all incoming connections except to the TCP port the API server is
listening on.**

- Ensure that ports used for internal communication (such as those for
`torch.distributed` and KV cache transfer) are only accessible from trusted
hosts or networks.

- Never expose these internal ports to the public internet or untrusted
networks.

Consult your operating system or application platform documentation for specific
firewall configuration instructions.

## API Key Authentication Limitations

### Overview

The `--api-key` flag (or `VLLM_API_KEY` environment variable) provides authentication for vLLM's HTTP server, but **only for endpoints under the `/v1`, `/v2`, `/inference`, and `/cohere` path prefixes**. Many other sensitive endpoints are exposed on the same HTTP server without any authentication enforcement.

**Important:** Do not rely exclusively on `--api-key` for securing access to vLLM. Additional security measures are required for production deployments.

### Protected Endpoints (Require API Key)

When `--api-key` is configured, the following endpoints require Bearer token authentication:

- `/v1/models` - List available models
- `/v1/chat/completions` - Chat completions
- `/v1/chat/completions/batch` - Batch chat completions
- `/v1/chat/completions/render` - Render chat completion requests (available on `vllm serve` only when `--enable-scale-out` is set, or on `vllm launch render`)
- `/v1/chat/completions/derender` - Derender chat completion requests (available on `vllm serve` only when `--enable-scale-out` is set, or on `vllm launch render`)
- `/v1/completions` - Text completions
- `/v1/completions/render` - Render completion requests (available on `vllm serve` only when `--enable-scale-out` is set, or on `vllm launch render`)
- `/v1/completions/derender` - Derender completion requests (available on `vllm serve` only when `--enable-scale-out` is set, or on `vllm launch render`)
- `/v1/embeddings` - Generate embeddings
- `/v1/audio/transcriptions` - Audio transcription
- `/v1/audio/translations` - Audio translation
- `/v1/messages` - Anthropic-compatible messages API
- `/v1/messages/render` - Render Anthropic-compatible messages (available on `vllm serve` only when `--enable-scale-out` is set, or on `vllm launch render`)
- `/v1/messages/count_tokens` - Count tokens for Anthropic messages
- `/v1/responses` - Create a response
- `/v1/responses/render` - Render a self-contained response request (available on `vllm serve` only when `--enable-scale-out` is set, or on `vllm launch render` unless explicitly disabled)
- `/v1/responses/{response_id}` - Retrieve a response
- `/v1/responses/{response_id}/cancel` - Cancel a response
- `/v1/decisions` - Text decisions API
- `/v1/score` - Scoring API
- `/v1/rerank` - Reranking API
- `/v1/systemone` - Structured decisions API
- `/v1/load_lora_adapter` - Load a LoRA adapter (can alter model behavior; only available when `--enable-lora` is set and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`)
- `/v1/unload_lora_adapter` - Unload a LoRA adapter (can alter model behavior; only available when `--enable-lora` is set and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`)
- `/inference/v1/generate` - Generate completions (available when `--enable-scale-out` is set, or with `--tokens-only`; otherwise returns HTTP 403 with instructions to enable it)
- `/cohere/v2/chat/render` - Render Cohere Chat v2 requests (requires `VLLM_ENABLE_COHERE_API=1` and either `--enable-scale-out` or `--tokens-only`)
- `/v2/embed` - Cohere Embed API
- `/v2/rerank` - Cohere Rerank API

### Unprotected Endpoints (No API Key Required)

The following endpoints **do not require authentication** even when `--api-key` is configured:

**Inference endpoints:**

- `/invocations` - SageMaker-compatible endpoint (routes to the same inference functions as `/v1` endpoints)
- `/generative_scoring` - Generative scoring API
- `/pooling` - Pooling API
- `/classify` - Classification API
- `/score` - Scoring API (non-`/v1` variant)
- `/rerank` - Reranking API (non-`/v1` variant)

**LoRA adapter endpoints (only when `--enable-lora` is set and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`):**

These SageMaker-compatible routes call the same handlers as the protected `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` endpoints, but `--api-key` does not cover them:

- `POST /adapters` - Load a LoRA adapter (can alter model behavior)
- `DELETE /adapters/{adapter_name}` - Unload a LoRA adapter

**Operational control endpoints (only when `"generate"` task is supported):**

- `/scale_elastic_ep` - Trigger scaling operations
- `/is_scaling_elastic_ep` - Check if scaling is in progress
- `/checkpoint/prepare` - Prepare for a process checkpoint (stops serving, needs `--enable-sleep-mode`)
- `/checkpoint/restore` - Restore after a process checkpoint (needs `--enable-sleep-mode`)
- `/checkpoint/status` - Check if the server is prepared for a checkpoint (needs `--enable-sleep-mode`)
- `/abort_requests` - Abort in-flight requests (causes loss of in-flight work; available with `--tokens-only`. Use the authenticated `/inference/v1/abort_requests` otherwise)
- `/fault_tolerance/apply` - Trigger fault-recovery operations across ranks (available when fault tolerance is enabled)
- `/fault_tolerance/status` - Query fault-recovery status (available when fault tolerance is enabled)

**Utility endpoints:**

- `/metrics` - Prometheus metrics, including model, throughput, queue, and KV-cache statistics
- `/kv_event_sources` - KV-event publisher configuration for each data-parallel rank, which may reveal internal transport endpoints (when KV events are configured)
- `/tokenize` - Tokenize text (not gated by `--enable-scale-out`)
- `/detokenize` - Detokenize tokens
- `/health` - Health check
- `/health_generate` - Generation readiness check (runs a GPU probe on idle engines)
- `/ping` - SageMaker health check
- `/version` - Version information
- `/load` - Server load metrics

**Tokenizer information endpoint (only when `--enable-tokenizer-info-endpoint` is set):**

This endpoint is **only available when the `--enable-tokenizer-info-endpoint` flag is set**. It may expose sensitive information such as chat templates and tokenizer configuration:

- `/tokenizer_info` - Get comprehensive tokenizer information including chat templates and configuration

**Development endpoints (only when `VLLM_SERVER_DEV_MODE=1`):**

These endpoints are **only available when the environment variable `VLLM_SERVER_DEV_MODE` is set to `1`**. They are intended for development and debugging purposes and should never be enabled in general production serving. The RL endpoints in this list (from `/pause` to `/get_world_size`) are registered only in this mode, so [RL training](../training/README.md) deployments must set it. See [Minimize Exposed Endpoints](#1-minimize-exposed-endpoints) for how to run those deployments:

- `/server_info` - Get detailed server configuration
- `/reset_prefix_cache` - Reset prefix cache (can disrupt service)
- `/reset_mm_cache` - Reset multimodal cache (can disrupt service)
- `/reset_encoder_cache` - Reset encoder cache (can disrupt service)
- `/sleep` - Put engine to sleep (causes denial of service)
- `/wake_up` - Wake engine from sleep
- `/is_sleeping` - Check if engine is sleeping
- `/collective_rpc` - Execute arbitrary RPC methods on the engine (extremely dangerous)
- `/pause` - Pause generation (causes denial of service)
- `/resume` - Resume generation
- `/is_paused` - Check if generation is paused
- `/abort_requests` - Abort in-flight requests; an empty `request_ids` aborts all of them (takes the place of the `--tokens-only` variant)
- `/init_weight_transfer_engine` - Initialize the weight transfer engine
- `/shutdown_weight_transfer_engine` - Shut down the weight transfer engine
- `/start_weight_update` - Start a weight update
- `/start_draft_weight_update` - Start a draft model weight update
- `/update_weights` - Update model weights (can alter model behavior)
- `/finish_weight_update` - Finish a weight update
- `/update_weight_version` - Set the reported weight version
- `/weight_info` - Get the current weight version
- `/weight_checker` - Checksum or compare model weights, or reset them to zero (can alter model behavior)
- `/get_world_size` - Get distributed world size

**Profiler endpoints (only when profiling is enabled via `--profiler-config`):**

These endpoints are only available when profiling is enabled and should only be used for local development:

- `/start_profile` - Start PyTorch profiler
- `/stop_profile` - Stop PyTorch profiler

**Note:** The `/invocations` endpoint is particularly concerning as it provides unauthenticated access to the same inference capabilities as the protected `/v1` endpoints.

### Security Implications

An attacker who can reach the vLLM HTTP server can:

1. **Bypass authentication** by using endpoints outside the protected path prefixes, such as `/invocations`, `/generative_scoring`, `/pooling`, `/classify`, `/score`, or `/rerank`, to run arbitrary inference without credentials
2. **Cause denial of service** by calling `/scale_elastic_ep`, or `/abort_requests` with `--tokens-only`, without a token
3. **Access operational controls** to manipulate server state (e.g., triggering scaling via `/scale_elastic_ep`)
4. **If `--enable-tokenizer-info-endpoint` is set:** Access sensitive tokenizer configuration including chat templates, which may reveal prompt engineering strategies or other implementation details
5. **If `VLLM_SERVER_DEV_MODE=1` is set:** Execute arbitrary RPC commands via `/collective_rpc`, reset caches, put the engine to sleep, pause generation, abort all in-flight requests, change model weights via the RL endpoints, and access detailed server configuration

### Recommended Security Practices

#### 1. Minimize Exposed Endpoints

**CRITICAL:** Never set `VLLM_SERVER_DEV_MODE=1` in production environments that serve general traffic. Development endpoints expose extremely dangerous functionality including:

- Arbitrary RPC execution via `/collective_rpc`
- Cache manipulation that can disrupt service
- Detailed server configuration disclosure

[RL training](../training/README.md) with a vLLM HTTP server is the exception: it requires `VLLM_SERVER_DEV_MODE=1`. In that case, do not expose the server port beyond the trainer and its trusted private network. Do not reuse the same server to serve untrusted clients.

Similarly, never enable profiler endpoints in production.

**Be cautious with `--enable-tokenizer-info-endpoint`:** Only enable the `/tokenizer_info` endpoint if you need to expose tokenizer configuration information. This endpoint reveals chat templates and tokenizer settings that may contain sensitive implementation details or prompt engineering strategies.

#### 2. Deploy Behind a Reverse Proxy

The most effective approach is to deploy vLLM behind a reverse proxy (such as nginx, Envoy, or a Kubernetes Gateway) that:

- Explicitly allowlists only the endpoints you want to expose to end users
- Blocks all other endpoints, including the unauthenticated inference and operational control endpoints
- Implements additional authentication, rate limiting, and logging at the proxy layer

## Request Parameter Resource Limits

Certain API request parameters can have a large impact on resource consumption and may be abused to exhaust server resources. The `n` parameter in the `/v1/completions` and `/v1/chat/completions` endpoints controls how many independent output sequences are generated per request. A very large value causes the engine to allocate memory, CPU, and GPU time proportional to `n`, which can lead to out-of-memory conditions on the host and block the server from processing other requests.

To mitigate this, vLLM enforces a configurable upper bound on the `n` parameter via the `VLLM_MAX_N_SEQUENCES` environment variable (default: **16384**). Requests exceeding this limit are rejected before reaching the engine.

On the Python frontend, `/v1/responses` and `/v1/responses/render` stop validating
the `input` list at the first invalid item and return HTTP 400. The error may
include several details for that item.

Generation requests also enforce `VLLM_MAX_STOP_STRINGS` (4),
`VLLM_MAX_STOP_TOKEN_IDS` (128), and `VLLM_MAX_NUM_BAD_WORDS` (128).
`VLLM_MAX_BAD_WORDS_TOTAL_TOKENS` (1024) bounds the combined length of the
tokenized bad-word sequences.

### Recommendations

- **Public-facing deployments:** Consider setting `VLLM_MAX_N_SEQUENCES` to a value appropriate for your workload (e.g., `64` or `128`) to limit the blast radius of a single request.
- **Reverse proxy layer:** In addition to vLLM's built-in limit, consider enforcing request body validation and rate limiting at your reverse proxy to further constrain abusive payloads.
- **Monitoring:** Monitor per-request resource consumption to detect anomalous patterns that may indicate abuse.

### Per-request multimodal arguments

API server endpoints reject non-empty per-request `mm_processor_kwargs` and
`media_io_kwargs` by default. These arguments can change image, video, or audio
loading, sizing, sampling, and preprocessing behavior, causing excessive CPU,
GPU, or memory use when controlled by an untrusted client. Server-level
`--mm-processor-kwargs` and `--media-io-kwargs` remain available for deployment
configuration.

Only deployments whose API clients are trusted should start the server with
`--trust-request-mm-kwargs` to restore per-request overrides. Do not enable
this option on an endpoint exposed to untrusted clients.

The Rust frontend's gRPC `GenerateRequest` accepts `media_io_kwargs` without
this option, because the [gRPC interface](#grpc-interface) serves only trusted
callers. It supports only `video.fps`, and the per-video frame cap still applies.

### P2P KV-Offload Peer Session Limits

Deployments that enable the P2P secondary tier (`OffloadingConnector` with `TieringOffloadingSpec` and a `p2p` secondary tier) accept peer addresses from `kv_transfer_params` in API requests. Without limits, an attacker with API access could submit many unique non-listening peer addresses, each consuming ZeroMQ sockets until the context quota is exhausted, crashing the EngineCore.

vLLM enforces several configurable limits to prevent this:

| Environment Variable | Default | Description |
| --- | --- | --- |
| `VLLM_P2P_MAX_PEERS` | `128` | Maximum concurrent P2P peer sessions. New peers (both outbound and inbound) are rejected when this limit is reached. |
| `VLLM_P2P_HANDSHAKE_TIMEOUT_S` | `30` | Seconds to wait for a newly connected peer to complete the P2P handshake. Sessions that remain connected but not ready after this deadline are torn down. |
| `VLLM_P2P_IDLE_TIMEOUT_S` | `300` | Seconds a P2P session may remain idle (no pending work, no messages) before it is eligible for eviction. Idle eviction runs only when remaining peer slots are within 8 of `VLLM_P2P_MAX_PEERS`. Set to `0` to disable idle eviction. |
| `VLLM_P2P_TRANSFER_STALL_TIMEOUT_S` | `20` | Seconds a P2P WRITE may stay in progress before its peer is treated as faulted: no new WRITEs to it, and the session is torn down. The stalled transfer's memory stays held until it stops. Set to `0` to disable. |

Connections that fail (ZMQ socket errors, handshake failures) are handled gracefully — the request falls back to local prefill instead of crashing the engine.

**Recommendations:**

- **Public-facing deployments with P2P enabled:** Lower `VLLM_P2P_MAX_PEERS` to the expected number of legitimate peers (e.g., `16` or `32`).
- **Sensitive deployments:** Consider deploying behind a reverse proxy that strips or validates `kv_transfer_params` from API requests to prevent client-supplied peer addresses entirely.

## Tool Server and MCP Security

vLLM supports connecting to external tool servers via the `--tool-server` argument. This enables models to call tools through the Responses API (`/v1/responses`). Tool server support works with all models — it is not limited to specific model architectures.

**Important:** No tool servers are enabled by default. They must be explicitly opted into via configuration.

For a remote SSE tool server, use an explicit HTTPS endpoint such as `--tool-server https://tools.example.com/sse`. A bare `host:port` uses HTTP at `/sse` for compatibility. Separate multiple endpoints with commas.

### Built-in Demo Tools (GPT-OSS)

Passing `--tool-server demo` enables built-in demo tools that work with any model that supports tool calling. The tool implementations are not part of vLLM — they are provided by the separately installed [`gpt-oss`](https://github.com/openai/gpt-oss) package. vLLM provides thin wrappers that delegate to `gpt-oss`.

- **Code interpreter** (`python`): Python execution via Docker (via `gpt_oss.tools.python_docker`)
- **Web browser** (`browser`): Search via Exa API, requires `EXA_API_KEY` (via `gpt_oss.tools.simple_browser`)

#### Code Interpreter (Python Tool) Security Risks

The code interpreter executes model-generated code inside a Docker container. However, the container is **not configured with network isolation by default**. It inherits the host's Docker networking configuration (e.g., default bridge network or `--network=host`), which means:

- The container may be able to access the host network and LAN.
- Internal services reachable from the container may be exploited via SSRF (Server-Side Request Forgery).
- Cloud metadata services (e.g., `169.254.169.254`) may be accessible.
- If vulnerable internal services (such as `torch.distributed` endpoints) are reachable from the container, this could be used to attack them.

This is particularly concerning because the code being executed is generated by the model, which may be influenced by adversarial inputs (prompt injection).

#### Controlling Built-in Tool Availability

Built-in demo tools are controlled by two settings:

1. **`--tool-server demo`**: Enables the built-in demo tools (browser and Python code interpreter).

2. **`VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS`**: When built-in tools are requested via the `mcp` tool type in the Responses API, this comma-separated allowlist controls which tool labels are permitted. Valid values are:
   - `container` - Container tool
   - `code_interpreter` - Python code execution tool
   - `web_search_preview` - Web search/browser tool

   If this variable is not set or is empty, no built-in tools requested via MCP tool type will be enabled.

To disable the Python code interpreter specifically, omit `code_interpreter` from `VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS`.

**Consider a custom implementation**: The GPT-OSS Python tool is a reference implementation. For production deployments, consider implementing a custom code execution sandbox with stricter isolation guarantees. See the [GPT-OSS documentation](https://github.com/openai/gpt-oss?tab=readme-ov-file#python) for guidance.

## Dynamic LoRA Loading

vLLM supports dynamically loading and unloading LoRA adapters at runtime via the `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` API endpoints. This functionality is **not enabled by default** — it requires both `--enable-lora` and the environment variable `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` to be set.

**Warning:** Dynamic LoRA loading is not a secure operation and should not be enabled in deployments exposed to untrusted clients. If you must enable dynamic LoRA loading, restrict access to the `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` endpoints, and to their SageMaker-compatible `/adapters` routes, to trusted administrators only, using a reverse proxy or network-level access controls. Do not expose these endpoints to end users. For details on configuring LoRA adapters, see the [LoRA Adapters documentation](../features/lora.md).

## Endpoint Plugins

vLLM supports loading out-of-tree HTTP routes via the `vllm.endpoint_plugins` entry point group (see [Endpoint Plugins](../design/endpoint_plugins.md) for how to write one). An endpoint plugin can register arbitrary FastAPI routes, including routes that reach the engine via `EngineClient.collective_rpc`, so it must be treated as part of the server's trusted code base and not as sandboxed or reviewed input.

**Endpoint plugins are not loaded by default.** Unlike other vLLM plugin groups (`vllm.general_plugins`, `vllm.platform_plugins`, etc.), which load every discovered plugin unless `VLLM_PLUGINS` narrows the set, endpoint plugins load **none** unless `VLLM_PLUGINS` is set and explicitly names them. This mirrors the "off by default in production" posture used for development endpoints gated behind `VLLM_SERVER_DEV_MODE`. Both surfaces are only present when an operator has explicitly opted in.

### Recommended Security Practices

1. **Only allowlist plugins you trust.** Set `VLLM_PLUGINS` to the exact plugin names you intend to run and never wildcard or copy an allowlist between deployments without reviewing what each named plugin does.
2. **Audit routes before deploying.** A plugin's `attach_router` can add routes under any path, including ones that duplicate existing `/v1/*` paths. There is currently no route conflict enforcement (tracked as a follow-up to RFC [#46565](https://github.com/vllm-project/vllm/issues/46565)), so a malicious or buggy plugin can **shadow a core route** and silently replace its behavior. Prefer plugins that namespace their routes under a distinct prefix (e.g. `/plugins/<plugin-name>/...`) instead of reusing `/v1/...` and review `app.routes` after startup if you need certainty about what is actually being served.
3. **Treat plugin routes like any other unauthenticated by default surface.** `--api-key` only protects the `/v1`, `/v2`, `/inference`, and `/cohere` path prefixes (see [API Key Authentication Limitations](#api-key-authentication-limitations)). A plugin route outside those prefixes is unauthenticated unless the plugin implements its own authentication. Deploy behind a reverse proxy that allowlists only the plugin routes you intend to expose externally.
4. **Remember the `vllm.general_plugins` pairing.** A plugin that also needs new engine side behavior ships that half separately via `vllm.general_plugins` which loads in every worker process under the default (load all unless restricted) posture. Allowlisting the endpoint plugin does not by itself restrict its paired engine side plugin. Need to review both.
5. **Authenticate plugin routes that request shutdown.** `--api-key` does not cover plugin routes such as `/plugins/<plugin-name>/...`. `state.request_shutdown()` requests process-local shutdown, so a plugin that calls it from a route handler must authenticate that route; otherwise any client that reaches the port can stop the server.

## gRPC Interface

The Rust frontend provides optional gRPC `Inference`, `Control`, and `KvEvents` services on a separate TCP port, enabled via `--grpc-port`. The gRPC listener binds to the same host address as the HTTP server and shares its TLS settings. The Python `--grpc` mode serves the separate `VllmEngine` API.

**Warning:** Both gRPC servers use plaintext by default. Keep the listener on a private interface and restrict access to trusted clients. Server-side TLS encrypts the connection and authenticates the server. Use mutual TLS if you also need to authenticate clients at the transport layer.

For Python gRPC, pass `--ssl-certfile` and `--ssl-keyfile` to enable TLS. A combined certificate and private key PEM can be supplied via `--ssl-certfile` alone. To require a client certificate, set `--ssl-cert-reqs 2` and provide `--ssl-ca-certs`. Python gRPC uses static `grpcio` credentials. Optional client certificates (`--ssl-cert-reqs 1`), `--ssl-ciphers`, and `--enable-ssl-refresh` are unsupported in this mode.

If the installed SMG servicer defaults to its Rust implementation, select the Python implementation with `SMG_VLLM_SERVICER_IMPL=python` when using these TLS flags.

### Security Implications

On the Rust frontend, an unauthorized client who can access the gRPC services can:

1. **Run arbitrary inference** via the `Generate` and `GenerateStream` RPCs without any credentials
2. **Mutate engine state** by pausing generation, sleeping the engine, resetting the prefix cache, starting the profiler when one is configured, or initiating configured RL weight updates through the `Control` service. Unlike the HTTP `/reset_prefix_cache` route, `ResetPrefixCache` does not require `VLLM_SERVER_DEV_MODE`
3. **Consume GPU and compute resources** by submitting unbounded generation requests
4. **Stop a managed engine** through `Control.Shutdown`, or cause denial of service by exploiting bugs in the gRPC interface.
5. **Read other users' prompt and output tokens** through `KvEvents.SubscribeKvEvents` when KV cache events are enabled, because the events carry the token IDs of every cached block

### Recommendations

- Only enable `--grpc-port` when you have a specific need for gRPC-based inference
- Ensure the gRPC port is only accessible from trusted hosts or services
- Use firewall rules to block external access to the gRPC port
- Consider deploying the gRPC interface on a dedicated internal network interface
- With KV cache events and `--grpc-port` both enabled, the Rust frontend also has each engine publish them on private addresses: IPC sockets when every engine it connects to runs on its node, and otherwise a TCP port on each engine's node IP (under `VLLM_USE_RUST_FRONTEND=1 vllm serve`, only for the engines on other nodes). Restrict those ports like the gRPC port; they carry the same token IDs

## Cache Directory Security

vLLM assumes that its cache directories are **private and trusted**. Cache contents are loaded without cryptographic integrity verification, including formats that support arbitrary code execution. If an untrusted user or process can write to vLLM's cache directories, they may be able to crash vLLM or cause it to execute arbitrary code.

**Do not share vLLM cache directories with untrusted users or mount them from untrusted storage.** Treat the cache directory with the same care as the vLLM installation itself.

Use [`ExampleConnector`](../features/disagg_prefill.md) only in a trusted test environment. It writes KV cache data to disk. Set `shared_storage_path` to a private directory shared by the vLLM processes running the test.

### Cache Directory Configuration

Most cache paths default to subdirectories under a single root. Changing `VLLM_CACHE_ROOT` changes the default location for all features that inherit from it. When `torch.compile` caching is enabled (the default), vLLM also redirects `TRITON_CACHE_DIR` into this tree. If compile caching is disabled, Triton falls back to its own default location (`~/.triton/cache`).

| Environment Variable | Default | Description |
| --- | --- | --- |
| `VLLM_CACHE_ROOT` | `~/.cache/vllm` | Base directory for vLLM-owned caches. Respects `XDG_CACHE_HOME` if set. |
| *(torch.compile)* | `$VLLM_CACHE_ROOT/torch_compile_cache/` | Compilation cache for AOT-compiled models, Inductor graphs, and Triton kernels. Controlled by `VLLM_DISABLE_COMPILE_CACHE` (set to `1` to disable). |
| `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` | Managed: `~/.cache/flashinfer/autotune/`; legacy: `$VLLM_CACHE_ROOT/flashinfer_autotune_cache/<flashinfer-version>/<arch>/<cache-hash>/` | Overrides cache placement for both FlashInfer autotune cache APIs. |
| `VLLM_ASSETS_CACHE` | `$VLLM_CACHE_ROOT/assets/` | Downloaded assets (e.g., tokenizer files). |
| `VLLM_XLA_CACHE_PATH` | `$VLLM_CACHE_ROOT/xla_cache/` | XLA/TPU compilation cache. |
| `VLLM_MEDIA_CACHE` | *(disabled)* | Optional cache for downloaded media (images, video, audio). Not enabled unless explicitly set. |

### Recommendations

- **Restrict file permissions** on `VLLM_CACHE_ROOT` (and any other cache directories used by dependencies, such as `~/.triton` if compile caching is disabled) so that only the vLLM process owner can read and write to them.
- **Do not copy cache contents from untrusted sources.** If you distribute cache artifacts between environments, ensure they originate from a trusted build pipeline.
- **Container deployments:** If mounting cache directories into containers, ensure the volume source is trusted.

## Post-quantum TLS

Deploy TLS 1.3 with a provider and clients that support a [hybrid key agreement group](https://www.rfc-editor.org/rfc/rfc10024.html) such as `X25519MLKEM768`. Configure the component that terminates TLS. When a gateway terminates TLS, verify the client-to-gateway connection and each upstream connection separately.

The Python HTTP frontend uses the OpenSSL linked to Python. The Rust HTTP and gRPC listeners use the OpenSSL linked to the Rust binary. For OpenSSL 3.5 or later, the following process-level configuration restricts OpenSSL TLS contexts to TLS 1.3 and the hybrid group. Set `OPENSSL_CONF` before starting the process. This can affect outbound OpenSSL connections in the same process, so check that their peers support the policy. `--ssl-ciphers` configures cipher suites for TLS 1.2 and earlier.

```ini
openssl_conf = initialization

[initialization]
ssl_conf = ssl_configuration

[ssl_configuration]
system_default = hybrid_tls

[hybrid_tls]
MinProtocol = TLSv1.3
Groups = X25519MLKEM768
```

Use a recent OpenSSL client to verify the hostname, certificate chain, and negotiated group against the deployed listener. If you require hybrid key agreement, repeat the probe with a classical-only group such as `P-256` and confirm that the handshake fails.

```bash
openssl s_client -connect inference.example.com:443 -servername inference.example.com \
  -verify_hostname inference.example.com -verify_return_error -CAfile ca.pem \
  -tls1_3 -groups X25519MLKEM768 -brief </dev/null
```

For gRPC, add `-alpn h2`. Python `--grpc` inherits the capabilities and policy of the `grpcio` build. Probe its listener independently of the Python HTTP frontend. Key agreement and certificate authentication are separate. If you require post-quantum authentication, also verify the peer's certificate chain and handshake signature algorithm.

To check an image's Python HTTP stack without a GPU or a model, run this from the repository root with the image already available to Docker. The test checks a verified TLS 1.3 connection, a hybrid-only connection, and rejection of a classical-only peer under strict policy. Without `--require-hybrid`, images with an older linked OpenSSL run the basic TLS check and report the unavailable hybrid check.

```bash
bash .buildkite/scripts/test-release-image-tls.sh IMAGE --require-hybrid
```

Cluster traffic follows its own [transport and network configuration](#inter-node-communication). Verify engine RPC, KV transfers, and any direct accelerator fabric that carries sensitive data.

## FIPS Compatibility

FIPS compliance depends on many factors, so a vLLM deployment is not automatically FIPS compliant. Recent changes have improved vLLM's *tolerance* of FIPS-enabled hosts — that is, avoiding crashes when non-approved algorithms are blocked — but tolerance is not the same as compliance. Whether a deployment satisfies FIPS requirements depends on the host operating system, the OpenSSL provider backing Python's `hashlib` and `ssl` modules, and which optional dependencies are installed.

### FIPS-relevant configuration

Operators running vLLM on FIPS-enabled hosts should select FIPS-approved algorithms via the following knobs:

- **Multimodal input hashing** — `--mm-hasher-algorithm` (config field `mm_hasher_algorithm`) defaults to `blake3`, which is not FIPS-approved. Set it to `sha256` or `sha512` in FIPS-enabled environments.
- **Prefix-cache hashing** — set `--prefix-caching-hash-algo` (config field `prefix_caching_hash_algo`) to `sha256` or `sha256_cbor`. The `xxhash` and `xxhash_cbor` options are not FIPS-approved.
- **TLS ciphers** — use `--ssl-ciphers` to restrict the API server's TLS handshake to FIPS-approved cipher suites that match your environment's policy.

### Automatic fallback for non-security MD5 use

vLLM uses MD5 in a few places to derive non-security cache keys (for example, configuration hashes). These call sites pass `usedforsecurity=False` and additionally fall back to SHA-256 when the underlying OpenSSL provider refuses MD5 outright (see `safe_hash()` in `vllm/utils/hashing.py`). No user action is required; this behavior is documented so that auditors and security reviewers can identify the MD5 references and understand their purpose.

### Dependencies that provide non-FIPS hash implementations

Some dependencies expose hash implementations that are not FIPS-approved. vLLM only invokes them when the corresponding algorithm is selected, but operators with strict cryptographic controls may want to ensure the code paths are not exercised — and, where policy requires, that the packages themselves are absent:

- `blake3` — currently listed in `requirements/common.txt`, so a standard
  install pulls it in. It is imported lazily and only used when
  `mm_hasher_algorithm=blake3` (the default). Setting
  `--mm-hasher-algorithm sha256` or `--mm-hasher-algorithm sha512` is sufficient
  to keep the non-FIPS code path dormant. If your policy additionally forbids
  the package being present, uninstall it after installation; vLLM will
  continue to function as long as a non-blake3 algorithm is selected.
- `xxhash` — a true optional dependency (not in `requirements/common.txt`). It is only imported when an `xxhash`-based prefix-cache algorithm is selected. Leave it uninstalled and select a `sha256`-based prefix-cache algorithm.

### Beyond hashing: other FIPS considerations

Hashing is the area where vLLM has explicit FIPS-aware code, but a FIPS-compliant deployment depends on several factors that sit outside vLLM itself. Operators should evaluate the following with their platform and security teams:

- **Host crypto provider.** Python's `hashlib` and `ssl` modules are FIPS-aware only when Python is linked against a FIPS-validated OpenSSL (or equivalent) provider supplied by the host OS. vLLM inherits whatever provider the host configures — it does not bundle one.
- **API server TLS.** TLS termination for the OpenAI-compatible API server uses the host's OpenSSL via Python's `ssl` module. Restrict the cipher suite with `--ssl-ciphers` to match your environment's FIPS policy, and ensure server certificates are issued with FIPS-approved algorithms and key sizes.
- **Outbound HTTPS.** Model and asset downloads (for example, via `huggingface_hub`) use the same host TLS stack. The same provider/cipher considerations apply.
- **Inter-node communication is unencrypted by default.** As described in [Inter-Node Communication](#inter-node-communication), PyTorch Distributed, KV-cache transfer, and data-parallel channels do not encrypt traffic. FIPS environments that require FIPS-approved cryptography for data in transit must provide that protection externally — for example, via an mTLS sidecar or IPsec terminated by a FIPS-validated module — since vLLM's internal channels cannot satisfy the requirement on their own. Network isolation alone is not cryptography and does not meet a "FIPS-approved cryptography for data in transit" requirement, though it remains a useful defense-in-depth measure.
- **Dependencies that bundle their own OpenSSL.** Some Python wheels statically link OpenSSL builds that fail the kernel FIPS self-test on FIPS-enabled hosts (`FATAL FIPS SELFTEST FAILURE`). `opencv-python-headless` is a known example; other manylinux wheels may behave similarly. Audit your installed wheels for bundled crypto libraries when troubleshooting FIPS startup failures.
- **Accelerator and ML libraries.** PyTorch, CUDA, cuDNN, NCCL, and similar components have their own crypto and FIPS posture independent of vLLM. NVIDIA publishes FIPS-validated builds for some libraries; vLLM does not pin to those builds, so selecting and validating them is the operator's responsibility.
- **What is *not* a FIPS concern in vLLM.** Random number generation used for token sampling (Python/NumPy/PyTorch RNGs) is not a cryptographic use and is out of scope for FIPS. Pickled cache artifacts are a separate security concern covered under [Cache Directory Security](#cache-directory-security).

In short: the configuration knobs above let vLLM avoid non-approved algorithms, and the automatic fallbacks let it run without crashing on FIPS-enabled hosts. End-to-end FIPS compliance, however, is a property of the full deployment — host OS, crypto provider, transitive dependencies, and network architecture — not of vLLM alone.

## Ray Cluster Trust Model and Environment Variable Propagation

### Trust Assumption

vLLM treats the entire Ray cluster as a single trust domain. Any principal
with the ability to execute code within the Ray cluster (e.g. submit actors
or tasks) is considered to have the same level of trust as the driver/API
server process. This means that vLLM does **not** attempt to isolate
driver-side credentials from worker-side processes within the same Ray
cluster.

This assumption is consistent with
[Ray's own security model](https://docs.ray.io/en/latest/ray-security/index.html),
which states that any user who can connect to a Ray cluster can run arbitrary
code on any node in that cluster. In other words, Ray cluster access already
implies full code execution on worker nodes, so restricting environment
variable propagation alone would not constitute a meaningful security
boundary.

### Driver-to-Worker Environment Variable Propagation

When using `RayExecutorV2` in multi-node deployments, vLLM propagates
environment variables from the driver process to remote Ray workers so that
workers have the configuration they need to function correctly (e.g. vLLM
settings, NCCL tuning, Hugging Face tokens for gated model downloads).

The propagation uses a **copy-all-except-denylist** policy via
`get_driver_env_vars()` in `vllm/v1/executor/ray_env_utils.py`: every
environment variable present in the driver's `os.environ` is sent to
workers, except for a small set of worker-specific variables and any
names the operator has explicitly excluded.

On the worker side, propagated variables are applied with `setdefault`
semantics — they fill in missing variables but never overwrite values
already present in the worker's environment.

### When This Matters

In deployments where operators intentionally scope credentials (such as
`HF_TOKEN`, cloud storage keys, registry tokens, or internal service
tokens) to the driver/API server alone — for example, when GPU workers
run in a different node, pod, or trust domain — the default propagation
behavior will copy those credentials into worker environments. A process
running on a worker node under the same OS user may then be able to read
those credentials (e.g. via `/proc/<pid>/environ` on Linux).

If your deployment treats Ray workers as less trusted than the driver, be
aware that environment-variable isolation is **not** enforced by default.

### Hardening Recommendations

Operators who want to limit which environment variables are propagated to
Ray workers can use the following mechanisms:

#### 1. Denylist via Configuration File

Create a JSON file at `$VLLM_CONFIG_ROOT/ray_non_carry_over_env_vars.json`
(default: `~/.config/vllm/ray_non_carry_over_env_vars.json`) containing an
array of environment variable names to exclude from propagation:

```json
[
  "HF_TOKEN",
  "AWS_SECRET_ACCESS_KEY",
  "AWS_SESSION_TOKEN",
  "GOOGLE_APPLICATION_CREDENTIALS",
  "AZURE_CLIENT_SECRET",
  "REGISTRY_TOKEN",
  "MY_INTERNAL_SERVICE_KEY"
]
```

Any variable listed here will **not** be copied from the driver to workers.

#### 2. Minimize Driver Environment

Rather than setting credentials in the driver's shell environment, inject
them through a secrets manager, a mounted file, or a short-lived
subprocess so that they are not present in `os.environ` when vLLM starts.

#### 3. Network and Process Isolation

- Restrict `procfs` visibility on worker nodes (e.g. mount `/proc` with
  `hidepid=2` or use a container runtime that isolates `/proc` between
  pods) so that same-UID processes cannot read each other's
  `/proc/<pid>/environ`.
- Run the driver and workers under different OS users or in separate
  containers with non-overlapping UIDs.

#### 4. Limit Ray Cluster Access

Because Ray cluster access is equivalent to arbitrary code execution,
ensure that only trusted principals can submit work to the cluster:

- Use Ray's TLS authentication to restrict cluster membership.
- Place the Ray cluster on an isolated network segment.
- Do not expose the Ray client port or dashboard to untrusted networks.

## Multi-Tenant Deployments

vLLM does not provide isolation between tenants that share the same server process. Requests from different callers are scheduled together and share the same caches. Options such as `cache_salt` reduce specific cross-tenant risks, but they are not an isolation boundary.

If tenants must be isolated from each other, enforce it in the deployment architecture:

- Run a dedicated vLLM instance per tenant.
- Place a gateway in front of vLLM that authenticates callers and scopes client-supplied cache identifiers, such as `cache_salt` and multimodal `uuid` values, per tenant.

## Prefix Cache Timing Side-Channel Mitigation (Cache Salting)

### Background

Prefix caching reuses KV cache blocks across requests that share a common prompt prefix. In multi-tenant deployments, that reuse is a timing side channel ([CVE-2025-46570](https://github.com/vllm-project/vllm/security/advisories/GHSA-4qjh-9fv9-r85r)).

An attacker sharing the same backend can measure differences in Time to First Token (TTFT) to infer whether a guessed prompt prefix matches another user's cached prompt: when the prefix is already cached, prefill is faster. Research has shown this signal is nearly perfectly distinguishable (ROC AUC of 0.99) at prefix lengths of just 8 tokens. See [Leaking Secrets from Prefix Caches](https://arxiv.org/html/2411.18191v1) for details.

### Cache Salting

vLLM accepts an optional `cache_salt` parameter on requests. The salt is mixed into the hash of the first KV cache block, so only requests carrying the same salt can share cached prefix blocks. See [Automatic Prefix Caching](../design/prefix_caching.md) for the implementation details.

`cache_salt` is accepted by the OpenAI-compatible chat completions, completions, responses, and pooling (embeddings, classification, scoring) endpoints, the Anthropic `/v1/messages` endpoint, the structured decisions `/v1/systemone` endpoint, and the generative scoring `/generative_scoring` endpoint.

#### Usage with the OpenAI Python client

```python
response = client.chat.completions.create(
    model=model,
    messages=messages,
    extra_body={
        "cache_salt": "per-user-or-per-tenant-secret",
    },
)
```

#### Usage with a raw request

```json
{
  "model": "meta-llama/Llama-3-8b",
  "messages": [
    {"role": "user", "content": "Hello"}
  ],
  "cache_salt": "per-user-or-per-tenant-secret"
}
```

### How to choose a salt value

Treat the salt as a secret. An attacker who can guess or obtain the salt used by another tenant can still mount the timing attack against that tenant, so use random values that are long enough to be unpredictable (e.g. 43 base64 characters, 256 bits) rather than predictable identifiers such as a user name or account ID.

Scope the salt to the isolation boundary you need:

- **Per-user isolation**: A unique random salt per user prevents any cross-user cache inference.
- **Per-group sharing**: A shared random salt for users who are allowed to benefit from each other's cached prefixes, such as users within the same organization.
- **No salt**: Omitting `cache_salt` preserves the default behavior where all requests can share cached prefixes. This is appropriate for single-tenant deployments or when prefix privacy is not a concern.

### Recommendations

- **Multi-tenant deployments**: Set `cache_salt` on every request, using a secret scoped to the tenant boundary you want to enforce.
- **Single-tenant deployments**: Cache salting is unnecessary and can be omitted to maximize cache hit rates.
- Salting reduces cache efficiency, since cached blocks are only reusable by requests with the same salt. Choose the granularity of your salt values to balance privacy against performance.

## Multimodal Media UUID Security

### Background

Multimodal content parts (`image_url`, `input_audio`, `video`, `image_embeds`, `audio_embeds`, `vision_chunk`) accept an optional `uuid` field. When provided, vLLM uses this value as the cache identity for the media item instead of hashing the raw media bytes. This avoids re-hashing large media payloads on repeated requests and is the primary mechanism for client-side cache control of multimodal inputs.

### Client Responsibility

**It is the client's responsibility to generate UUIDs that cannot be guessed by others.** Use cryptographically random values — for example, UUIDv4 via Python's `uuid.uuid4()` — rather than sequential counters, short strings, or predictable identifiers such as filenames or user IDs.

### Multi-Tenant Risk

In multi-tenant deployments where multiple callers share the same vLLM server, two callers who present the same `uuid` for different media will share a single cache entry. The media from whichever request arrives first is served to both, which means:

- **Integrity**: A later caller's media is silently discarded and replaced by the earlier caller's cached output.
- **Confidentiality**: A caller who deliberately reuses another caller's UUID receives output derived from that caller's media.

This applies to the multimodal processor cache, the encoder output cache, and the prefix cache block hashes. Clients must ensure UUID uniqueness across all callers on the same server.

### Extra Protection with `cache_salt`

For additional cross-tenant isolation, set `cache_salt` on each request (see [Prefix Cache Timing Side-Channel Mitigation](#prefix-cache-timing-side-channel-mitigation-cache-salting) above). The salt is mixed into the prefix cache block hashes, so requests with different salts cannot share cached prefix blocks even if UUIDs collide.

`cache_salt` is opt-in and not passed by default.

### Recommendations

- **Multi-tenant deployments**: Always generate cryptographically random UUIDs per media item. Additionally, set `cache_salt` to a per-tenant secret for defense in depth.
- **Single-tenant deployments**: Ensure UUIDs are unique per distinct media content. `cache_salt` is unnecessary when there is no cross-tenant threat.
- **Default behavior**: Omitting `uuid` uses a hash of the media bytes as the cache identity, which requires hashing the media on every request. This avoids accidental collisions between callers, but it does not isolate tenants from each other. See [Multi-Tenant Deployments](#multi-tenant-deployments).

## Reporting Security Vulnerabilities

If you believe you have found a security vulnerability in vLLM, please report it following the project's security policy. For more information on how to report security issues and the project's security policy, please see the [vLLM Security Policy](https://github.com/vllm-project/vllm/blob/main/SECURITY.md).
