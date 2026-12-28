# Disaggregated Encoder

A multimodal request needs **encoding (E)** to turn media into embeddings,
**prefill (P)** to process the prompt, and **decode (D)** to generate output
tokens. Disaggregating the encoder lets you scale media processing independently
of the language model. Text-only requests bypass E in the example proxy.

For questions about encoder disaggregation and EC connectors, join
[#feat-ec-connector](https://vllm-dev.slack.com/archives/C0CAPN6GGBV)
on [vLLM Slack](https://slack.vllm.ai/).

To configure an existing deployment, jump to [ECCPUConnector](#eccpuconnector),
[ECMooncakeConnector](#ecmooncakeconnector) or
[cross-encoder output reuse](#cross-encoder-output-reuse).

## Choose a topology

| Topology | Where the work runs | When to use it |
| --- | --- | --- |
| **E + PD** | E produces embeddings. One language model instance handles both prefill and decode. | Start here to scale encoding independently with a single transfer between stages. |
| **E + P + D** | P consumes embeddings and builds the KV cache. D uses that cache to continue generation. | Use [disaggregated prefilling](disagg_prefill.md) when prefill and decode also need different capacity. |

### Size each worker pool

Suppose the service receives more images per second. If requests queue at E
while P and D have spare capacity, add an encoder. With colocated replicas,
adding the same encoding capacity also replicates the language model.

![Colocated serving adds an entire replica. Independent pools add one encoder and keep three prefill workers and one decoder.](../assets/features/disagg_encoder/scale_encoder.svg)

Measure one worker at your target latency for each GPU type and parallelism
configuration. Use the same mix of requests you expect in production.

| Stage | What drives demand | What to measure |
| --- | --- | --- |
| Encode | Image resolution, images per request and sampled video frames | Images or frames per second at representative resolutions. Check whether the vision model and its batches fit on a smaller GPU. |
| Prefill | Uncached text tokens and expanded media tokens | Prompt tokens per second. Allow memory for language model weights and activations. |
| Decode | Active sequences, context lengths and generated tokens | Output tokens per second at the target inter-token latency. Check memory bandwidth and KV cache capacity. |

## Follow one request

Suppose a client sends two images in one chat request, asking the model to
identify which photo shows Hong Kong at night. With two encoders, the
example proxy can process both images in parallel.
The diagram shows E + P + D. In E + PD, P also generates the
response and the KV transfer disappears.

![The proxy sends photos A and B to separate encoders. Prefill places both embeddings in prompt order and passes the KV cache to Decode.](../assets/features/disagg_encoder/request_flow.svg)

The diagram shows the **pull** path. The encoders return metadata and transfer
handles to the proxy, which sends the prompt to P with references to A and B.
P pulls the embeddings. The proxy forwards P's KV transfer parameters to D.
With a **push** connector, the proxy
selects the destination before encoding so E can send embeddings directly
to that consumer. In both cases the proxy waits for the encoder responses
before submitting the prompt to P or PD. The embedding tensors bypass the proxy.

The proxy parses JSON to route the request and read transfer metadata.
Once D or PD starts streaming, the proxy forwards response bytes directly
to the client without decoding each chunk as text.

### Where do the embeddings go?

Suppose image B finishes first. Its embedding still belongs at offset 9.
Image A occupies three positions starting at offset 4. Offsets count from
zero in the expanded prompt and lengths count token positions.

```text
Token index     0–3     4   5   6     7–8     9   10    11+
Prompt         text    A1  A2  A3    text    B1   B2    text
                       └─ A (3) ─┘           └ B (2)┘
```

These counts are illustrative. The model and media processor determine the
actual spans. The EC connector delivers the tensors. The request tells P
where to place them.

| Handoff | What P receives | How P determines the spans |
| --- | --- | --- |
| Raw media (`--no-rewrite`) | Images and identifiers | On a processor cache miss, P preprocesses the images again to expand the placeholders. |
| [Chat completions](#chat-completions) with metadata | Media identifiers and model-specific metadata such as the image grid | P applies the model's placeholder expansion rules without decoding the images again. |
| [Token-level HTTP handoff](#token-level-http-handoff) | Expanded token IDs and `features.mm_placeholders` | P reads the `offset` and `length` of each span directly. |

## Choose an encoder cache connector

Set `--ec-transfer-config` on E (`ec_producer`) and P or PD (`ec_consumer`).
Use the same connector on both sides.

| Connector | How embeddings reach P or PD | Configuration |
| --- | --- | --- |
| `ECExampleConnector` | E writes files and the consumer reads them. | Use a shared directory visible to both processes. See the [example scripts](../../examples/disaggregated/disaggregated_encoder/README.md). |
| [ECCPUConnector](#eccpuconnector) | The consumer pulls from E's CPU cache into its own CPU cache. | Set `ec_enable_p2p` to `true` on both sides. Select `nixl` (default) or `moriio` (AMD MoRI-IO) with `ec_transport`. |
| [ECMooncakeConnector](#ecmooncakeconnector) | E pushes embeddings to the selected consumer using Mooncake TransferEngine over TCP or RDMA. | For static E + PD routing, align `--ec-consumer-zmq-addrs` with `--decode-servers-urls`. For E + P + D, register `ec_zmq_addrs` on P through [dynamic registration](../../examples/disaggregated/disaggregated_encoder/README.md#dynamic-registration). |

### How connectors reuse registered memory

A KV cache typically reuses blocks in memory allocated when the engine starts.
Encoder output tensors can have different sizes and addresses for each request.
Registering a memory region with the transport lets it access that region for
RDMA. Reusing the region avoids registering every new tensor separately.

For example, the Mooncake producer can copy outputs into a registered GPU
send buffer. The consumer reserves space independently in its GPU receive
buffer. The same embedding can occupy different offsets on the two workers.

```text
                 Eight illustrative slots per buffer
Encoder send     [ A1 ][ A2 ][ A3 ][    ][ B1 ][ B2 ][    ][    ]
Prefill receive  [ B1 ][ B2 ][    ][ A1 ][ A2 ][ A3 ][    ][    ]
```

The slots illustrate memory placement only. They do not determine prompt
order. With `ECCPUConnector` and NIXL, both workers register CPU cache
regions and the consumer initiates the read.

For reuse between encoders, see [Cross-encoder output reuse](#cross-encoder-output-reuse).

## Run E + PD with NIXL

The producer role automatically enables encoder-only mode on E.
On a cache miss, PD uses the handle in `ec_transfer_params` to pull
the embedding from E's CPU cache.

Use two CUDA GPUs on one Linux host with vLLM and the NIXL package installed.
Check the [connector requirements](../../requirements/kv_connectors.txt) for
the NIXL version. Run the commands from the repository root in separate
terminals. Keep the model revision, dtype and multimodal processing settings
consistent across workers.

Each instance below reserves 1 GiB in `/dev/shm` for its CPU cache. Check
`df -h /dev/shm` for space for both regions and other shared memory users.
The loopback addresses assume all processes share a network namespace.

### Start the encoder on GPU 0

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_EC_SIDE_CHANNEL_HOST=127.0.0.1 \
    vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --host 127.0.0.1 --port 8001 --max-model-len 8192 \
    --ec-transfer-config '{
        "ec_connector": "ECCPUConnector",
        "ec_role": "ec_producer",
        "ec_connector_extra_config": {
            "ec_enable_p2p": true,
            "ec_transport": "nixl",
            "ec_cpu_bytes": 1073741824
        }
    }'
```

### Start the combined prefill and decode worker on GPU 1

Enable debug logging on PD for the first request to verify the remote read.

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_EC_SIDE_CHANNEL_HOST=127.0.0.1 VLLM_LOGGING_LEVEL=DEBUG \
    vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --host 127.0.0.1 --port 8002 --max-model-len 8192 \
    --ec-transfer-config '{
        "ec_connector": "ECCPUConnector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {
            "ec_enable_p2p": true,
            "ec_transport": "nixl",
            "ec_cpu_bytes": 1073741824
        }
    }'
```

### Start the example proxy

Wait for both `/health` endpoints to return HTTP 200. Setting
`--prefill-servers-urls disable` routes the full prompt to the combined
worker listed under `--decode-servers-urls`.

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8002/health
python examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py \
    --host 127.0.0.1 --port 8000 \
    --encode-servers-urls http://127.0.0.1:8001 \
    --prefill-servers-urls disable \
    --decode-servers-urls http://127.0.0.1:8002
```

### Send a request and verify the transfer

Use the test image from the repository so the workers do not need access
to a media server or a local file path.

```bash
image=$(base64 < tests/v1/ec_connector/integration/hato.jpg | tr -d '\n')
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @- <<EOF
{
  "model": "Qwen/Qwen2.5-VL-3B-Instruct",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,$image"}},
    {"type": "text", "text": "Describe this image in one sentence."}
  ]}],
  "max_tokens": 64
}
EOF
```

On a cold cache, check both logs for the same request:

- **Proxy** logs `Rewrote 1 media item(s) as metadata references` when it
  replaces the image with a reference. If this is missing, check whether E
  returned the metadata required by the model and whether `--no-rewrite` is set.
- **PD** logs `EC consumer: NIXL READ completed` with the multimodal hash
  after a successful read. If the read fails, check the side-channel address,
  available shared memory and P2P settings on both workers.

A successful HTTP response alone cannot confirm a remote read. Repeating
the same image can hit a local cache. Use a new image to check another transfer.

For repeated requests, use the [consumer metrics](#monitoring)
to distinguish remote reads from local cache hits and
[diagnose failed reads](#troubleshooting).

## Split prefill and decode

Keep E's configuration and move the EC consumer configuration from PD to P.
Add `--kv-transfer-config` to P and D. For example, the
[three-worker script](../../examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh)
uses `ECExampleConnector` for embeddings and `NixlConnector` for KV:

| Worker | `--ec-transfer-config` role | `--kv-transfer-config` role | Proxy flag |
| --- | --- | --- | --- |
| E | `ec_producer` | — | `--encode-servers-urls` |
| P | `ec_consumer` | `kv_producer` | `--prefill-servers-urls` |
| D | — | `kv_consumer` | `--decode-servers-urls` |

When using `NixlConnector` on the same host, give P and D distinct
`VLLM_NIXL_SIDE_CHANNEL_PORT` values. These ports belong to KV transfer.
`ECCPUConnector` uses a separate EC side channel even when both connectors
use NIXL.

## Request formats

### Chat completions

For `/v1/chat/completions`, the proxy assigns media items to encoders in
round-robin order. It batches images assigned to the same E within a request.
Set `ENCODER_MAX_BATCH_SIZE` on the proxy to cap that batch size (`0` means
unlimited). Each audio clip or video is sent intact.

For supported models, the proxy replaces raw media with metadata-only
references in the original prompt order. P or PD uses the metadata to rebuild
placeholder spans and the multimodal hash to match each span to an embedding
from the EC connector. The exact fields depend on the model.

| Input and proxy reference | Example metadata from E | How P or PD uses it |
| --- | --- | --- |
| Image (`image_embeds`) | `image_grid_thw` | Uses the patch grid to expand the image placeholder and assign spatial positions. |
| Video (`video_embeds`) | `video_grid_thw`, `second_per_grid_ts` | Determines the visual token count and assigns positions across frames. |
| Audio (`audio_embeds`) | `audio_num_tokens`, `audio_feature_lengths` | Reserves the required number of placeholder tokens for each clip. |

Audio rewriting supports Qwen2-Audio, AudioFlamingo3, Ultravox, Qwen2.5-Omni
and Qwen3-Omni. The example proxy does not expose
`/v1/audio/transcriptions` or realtime endpoints.

**Video with embedded audio.** For Qwen2.5-Omni and Qwen3-Omni, set
`"mm_processor_kwargs": {"use_audio_in_video": true}` in the request.
For trusted clients only, enable `--trust-request-mm-kwargs` on workers
that process raw media.

The proxy keeps one `video_embeds` part per video and includes an
`audio_embeds` payload for its audio track. The two features share a source
UUID but have separate EC hashes and transfer handles. P or PD uses audio
lengths and video timing to reconstruct interleaved placeholders and M-RoPE
positions without decoding the media again.

If a request includes audio (standalone or extracted from video) and any
media item lacks the required metadata, the proxy forwards all media in
that request in raw form.

### Token-level HTTP handoff

Enable `--enable-scale-out` on every worker and restrict access to a [trusted network](../usage/security.md). Call the proxy's
`/inference/v1/generate` with unexpanded media markers in `token_ids` and
`content_parts` in marker order. A media part has a `type` such as `image_url`,
a `url`, and an optional `uuid`. For inline audio, use `type: "input_audio"`
with `input_audio: {"data": "...", "format": "wav"}`. Workers that handle raw
media accept `mm_processor_kwargs` (including supported `use_audio_in_video`)
and `media_io_kwargs` when started with `--trust-request-mm-kwargs`.

The proxy sets `return_prompt_features` on E. E returns the expanded tokens and layout-only
`features`. The proxy forwards them with EC parameters to P/PD and sends
P's KV parameters with the same layout to a KV-only D. With Mooncake EC
and separate P/D, advertise P's control address via dynamic registration.

Transferred KV must cover all media embedding positions. D recomputes at least
the last prompt token. Use E+PD for prompt logprobs or requests that skip
prefix-cache reads.

Opt a modality into fan-out with `--image-fanout-token-id`,
`--audio-fanout-token-id`, or `--video-fanout-token-id`. Use matching models
and settings on all E instances and verify that the modality expands
identically in isolation and in the full prompt. Examples are Qwen3-VL image
`151655` and Qwen2.5-Omni audio `151646` or video `151656`. The proxy batches
images per E, sends each audio clip or video intact, and reassembles results
in input order. Mixed media and per-item option lists use a single E.

The proxy falls back to raw media at P/PD when no E publishes a usable NIXL
encoding. It attempts to cancel known Mooncake reservations for discarded fragments.

`--decode-retries` can rerun the worker stages after a decode HTTP 500 before
streaming starts, using fresh transfer handles. It applies to requests without
externally prepared features or handles. `--no-rewrite` forwards raw media to
P/PD for debugging.

## ECCPUConnector

`ECCPUConnector` extends the GPU-based encoder cache with a CPU tier: it offloads encoder outputs (`encoder_cache[mm_hash]`) to a shared `/dev/shm` mmap region so later steps and later requests reuse them instead of recomputing.
GPU↔CPU copies run on pooled CUDA streams via `swap_blocks_batch`, asynchronously with model compute.

Setting `ec_enable_p2p: true` in `ec_connector_extra_config` additionally enables peer-to-peer (P2P) transfer: a consumer instance pulls an encoding directly out of a producer instance's CPU tier over RDMA instead of recomputing it locally — for E/PD disaggregation or encoder/decoder-instance sharing.

Two settings work together:

- `ec_enable_p2p` is the **P2P on/off switch for every transport**. Its former name, `ec_enable_nixl`, is still accepted and used when `ec_enable_p2p` is absent.
- `ec_transport` picks the **data plane** that moves the bytes: `"nixl"` (default) or `"moriio"` (AMD MoRI-IO). With `"moriio"` NIXL is neither needed nor loaded.

### Prerequisites

- Local CPU-tier offload (`ec_enable_p2p` unset or `false`) needs no extra packages — the gate-off code path (`cpu/connector.py`, `cpu/scheduler/`, `cpu/worker/`, `cpu/common.py`) imports neither `nixl` nor the P2P transport modules, enforced by a repo test (`tests/v1/ec_connector/unit/test_no_nixl_imports.py`).
- P2P with `ec_transport: "nixl"` (the default) requires the `nixl` package: `uv pip install nixl` (see the version in [connector requirements](../../requirements/kv_connectors.txt), shared with `NixlConnector`). Refer to the [NIXL repository](https://github.com/ai-dynamo/nixl) for platform-specific installation. If `nixl` isn't importable, the connector raises `RuntimeError: ec_transport='nixl' (the default) requires NIXL; install the nixl package or set ec_transport to another transport.`
- P2P with `ec_transport: "moriio"` requires the `amd-mori` package and RDMA devices in the container, and does not need `nixl`. If `mori` isn't importable, the connector raises `RuntimeError: ec_transport=moriio requires MoRI-IO; install amd-mori …`.

### Local CPU offloading {#basic-usage}

Use `ec_both` to offload and reload embeddings within a single instance.
This mode does not require a separate encoder or a P2P transport.

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --ec-transfer-config '{
  "ec_connector": "ECCPUConnector",
  "ec_role": "ec_both",
  "ec_connector_extra_config": {"ec_cpu_bytes": 1073741824}
}'
```

- `ec_role="ec_both"`: the same process offloads to and reloads from the CPU tier.
- The tier is one mmap region (`/dev/shm/vllm_ec_{instance_id}_dp{dp_rank}.mmap`) shared by every TP/PCP worker of the instance; only TP rank 0 / PCP rank 0 writes on save, since all ranks hold identical encoder output.
- Entries are keyed by `mm_hash`; `EmbeddingCache` evicts ready+unpinned entries FIFO when space is needed.
- The runner cache and CPU tier can evict independently. When a scheduled chunk uses a runner-cached output that is missing from the CPU tier, the producer saves the existing tensor again without rerunning the encoder. The scheduler pins the step's CPU loads before reserving blocks for these saves. If no blocks are available, the existing missing-entry behavior still applies.
- If the GPU evicts an embedding while its local CPU save is in flight, the scheduler can process tokens before the image. It retries the image on subsequent steps and reloads the embedding once the worker reports completion. A missing or invalidated CPU entry still allows local encoding.
- Each batched save/load runs on a pooled CUDA stream; completion is reported to the scheduler once the transfer's end event fires (`ECCPUWorker.build_connector_worker_meta` → `ECCPUScheduler.update_connector_output`), which marks saved entries ready and unpins loaded ones.
- The region is unlinked from `/dev/shm` in `shutdown()`.

### Usage With P2P NIXL

For the complete producer, consumer and proxy commands, follow
[Run E + PD with NIXL](disagg_encoder.md#run-e-pd-with-nixl).
The same EC configuration applies to a dedicated prefill worker in
[E + P + D](#split-prefill-and-decode).

### Usage With P2P MoRI-IO

On AMD GPUs, use the same producer and consumer roles as in the
[deployment guide](disagg_encoder.md#run-e-pd-with-nixl). Select the AMD devices
for each worker and set the following `ec_connector_extra_config` on both:

```json
{
  "ec_enable_p2p": true,
  "ec_transport": "moriio",
  "ec_cpu_bytes": 1073741824
}
```

MoRI-IO uses the same control protocol and fallback behavior as NIXL.
Its engine and completion socket bind to `VLLM_EC_SIDE_CHANNEL_HOST` or the
detected host IP on OS-assigned ports. Each peer must be able to reach the
other's advertised address.

### Orchestration flow

1. A request finishes on the producer. `ECCPUConnector.request_finished()` returns, for each `mm_hash` still resident in its CPU tier:

   ```python
   {mm_hash: {"metadata": {...}, "peer_host": str, "peer_port": int, "size_bytes": int}}
   ```

   surfaced to the caller as `ec_transfer_params` (`RequestOutput.ec_transfer_params` / `EngineCoreOutput.ec_transfer_params`). `metadata` carries the placeholder fields the model declares for the modality, for an orchestrator that rewrites the media into a metadata-only reference; the remaining keys are the connector's own handle on the published encoding.

   The two halves are published together or not at all. An `mm_hash` the producer cannot serve — never saved because the region was full, or evicted since — is reported with empty `metadata` and no address, so an orchestrator leaves the media on the request and the consumer encodes it locally.
2. The orchestrator issues a follow-up request with the same `mm_hash` to a consumer instance, passing the producer's `ec_transfer_params` through `SamplingParams.extra_args["ec_transfer_params"]`.
3. On the consumer, `ECCPUScheduler.ensure_cache_available()` checks `request.ec_transfer_params`. A ready CPU-tier entry or a runner encoder-cache entry with a matching embedding count avoids a remote transfer. For each announced `mm_hash` without either cache hit, it opens a ZMQ session to `(peer_host, peer_port)`, sends an `XferReq`, and on an `OK` `XferAck` issues a READ that pulls the blocks straight from the producer's mmap into its own. The request is deferred until the READ completes.
4. A `NACK_NOT_READY` means the producer announced the encoding but its GPU→mmap save has not landed yet. The consumer releases the in-flight entry without recording a failure and re-requests the read on a later step, so a save that lands a few steps late costs latency rather than a recompute.
5. On any other NACK (`NACK_MISSING`, `NACK_INCOMPAT`, `NACK_VERSION`, `NACK_INTERNAL`), ack timeout, read timeout, or peer disconnect, the consumer discards the in-flight entry and uses local input when available. A metadata-only request fails if the consumer has no usable local input.

Before starting READs, the consumer reserves space for a request's remaining
remote encodings, counting each shared encoding once. A request starts its
remote transfer timeout after its first reservation. If it later needs to
reacquire capacity, the consumer handles terminal READ failures and expired
transfer budgets before trying to reserve again. Ready encodings in a reservation
stay protected while the request needs them. If the required encodings exceed the
entire CPU region, the consumer falls back when local input is available or fails
the request when it only has placeholder metadata.

Capacity waiters keep their FIFO positions. A waiting request can pass an earlier
waiter when the scheduler's current LoRA slots prevent that waiter from running
or its external KV lookup is pending. If capacity is insufficient, an eligible
waiting request can reclaim reservations from non-running owners blocked for
either reason. Reclaimed owners rejoin the capacity queue and may need to
refetch an evicted encoding.

A running request that loses a GPU encoder-cache hit can reclaim reservations from
waiting requests. In-flight READs and H2D copies retain their blocks until their
existing completion paths release them.

#### Protocol

- **Control plane**: ZMQ. By default, each producer binds a `ROUTER` socket on the local IP returned by vLLM's `get_ip()` with an OS-assigned port and advertises the bound port through `ec_transfer_params.peer_port`. Optional host and port overrides are listed below. Each consumer opens one `DEALER` connection per producer peer, with ZMQ heartbeating (2s interval, 4s timeout, 8s TTL) to detect a dead peer. `XferReq`/`XferAck` are `msgspec` msgpack structs, versioned by `EC_CONNECTOR_VERSION` (currently `4`) — a version mismatch is NACKed.
- **Compatibility check**: every `XferReq` carries a SHA-256 hash over `(vllm_version, model, dtype, block_size_bytes)`; the producer NACKs (`NACK_INCOMPAT`) any peer whose hash differs.
- **Ack statuses**: `OK`, `NACK_MISSING` (the producer no longer holds the encoding), `NACK_NOT_READY` (held, but its save has not landed), `NACK_INCOMPAT`, `NACK_VERSION`, `NACK_INTERNAL`. Only `NACK_NOT_READY` is retryable — `RETRYABLE_NACKS` in `cpu/protocol.py` is what both ends consult, so the classification lives with the wire vocabulary rather than at each call site.
- **Data plane**: NIXL (`UCX` backend) or MoRI-IO (RDMA backend), chosen by `ec_transport`; consumer-initiated `READ` either way — the consumer pulls bytes directly out of the producer's registered mmap region; the producer never pushes. MoRI-IO has no per-transfer notification equivalent to NIXL's, so the MoRI-IO transport tells the producer a READ finished over a ZMQ `PUSH`→`PULL` pair; the producer's `PULL` endpoint travels in its agent metadata.
- **Producer restart recovery**: the `XferAck` carries the producer's NIXL agent metadata, so a consumer can recover a READ against a restarted producer without a fresh handshake round-trip.
- The consumer waits up to `consumer_ack_timeout_s` (default 30 seconds) for a grant. The NIXL read timeout is 20 seconds, bounded by the remaining 30-second pin lease.

A dedicated encoder-only `ECCPUConnector` P2P producer can reuse a ready CPU entry
when the same encoding has been evicted from its GPU cache. It publishes the
existing entry without running the encoder or copying the embedding back to the
GPU. The producer pins the entry through descriptor construction unless saving
another embedding needs the space. This includes saves from the GPU encoder
cache. If the entry is evicted, the producer leaves the original media available
for the consumer. Its row count still applies to UUID validation for outstanding
requests that reused the entry. A remote READ is protected by its own grant.

An encoder-cache reset invalidates existing CPU entries and releases publication
pins. In-flight transfers retain their blocks until completion. A fresh
encoding can be reused after its CPU save completes.

### Configuration

EC transfer is configured via `--ec-transfer-config` (CLI) or the `ec_transfer_config` field of `VllmConfig` (`ECTransferConfig`, `vllm/config/ec_transfer.py`):

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `ec_connector` | `str \| None` | `None` | Connector class name. Use `"ECCPUConnector"`. |
| `ec_role` | `"ec_producer" \| "ec_consumer" \| "ec_both" \| None` | `None` | Required whenever `ec_connector` is set. `ec_producer` offloads GPU→CPU only, `ec_consumer` reloads CPU→GPU only, `ec_both` does both in the same process. |
| `ec_connector_extra_config` | `dict[str, Any]` | `{}` | Connector-specific settings, including `ec_enable_p2p` — see [`ec_connector_extra_config` Reference](#ec_connector_extra_config-reference). |
| `engine_id` | `str \| None` | random UUID4 | Names this instance's P2P agent (the NIXL agent or the MoRI-IO engine) when `ec_enable_p2p=True`. |
| `ec_connector_module_path` | `str \| None` | `None` | Python module path to load an out-of-tree connector from, when `ec_connector` isn't in the built-in registry (`ECExampleConnector`, `ECCPUConnector`). |

#### `ec_connector_extra_config` Reference

| Key | Type | Required | Description |
| --- | --- | --- | --- |
| `ec_enable_p2p` | `bool` | No (default `false`) | Enables P2P transfer in addition to local CPU offload, whichever `ec_transport` is used. `ec_enable_nixl` is accepted as its former name and used when `ec_enable_p2p` is absent. Omitted or `false` imports no NIXL/MoRI-IO/ZMQ. Extra config is not type coerced, so a string value is parsed: `"true"`, `"1"`, `"yes"` enable it, anything else does not. |
| `ec_transport` | `"nixl" \| "moriio"` | No (default `"nixl"`) | P2P data plane, used only when `ec_enable_p2p` is true. `"nixl"` needs the `nixl` package; `"moriio"` needs the `mori` package (AMD MoRI-IO) and RDMA devices in the container, and does not use NIXL. Any other value raises `ValueError`. Use the same value on producer and consumer. |
| `consumer_ack_timeout_s` | `float` | No (default `30.0`, the producer's pin lease) | How long a consumer waits for an `XferAck` before giving up on a read. The producer answers `XferReq`s from its own scheduler step, so its reply latency scales with the encoder's `--max-num-batched-tokens`: a loaded encoder whose steps run longer than this makes consumers abandon reads the producer is about to grant. Raise it for large encoder batches. |
| `ec_cpu_bytes` | `int` | Yes | Total size, in bytes, of the shared CPU mmap region. `ECCPUConnector` raises `ValueError` if unset. `block_size_bytes = model_config.get_inputs_embeds_size() * element_size`, the bytes of one LLM input-embedding row, where `element_size` is the model dtype's element size. Block count = `ec_cpu_bytes // block_size_bytes`. Encoder output rows can be wider than the LLM width — DeepStack concatenates several layers on the last dimension — so entries allocate `ceil(num_positions * encoder_width * element_size / block_size_bytes)` blocks; more than one block per position is possible. |

The control address uses vLLM's standard IP discovery. Set `VLLM_HOST_IP` to select a specific network interface when automatic discovery is unsuitable.

| Environment variable | Default | Description |
| --- | --- | --- |
| `VLLM_EC_SIDE_CHANNEL_HOST` | Unset | Override the EC control host instead of using `get_ip()`. Must be reachable by consumers; wildcard addresses are rejected. |
| `VLLM_EC_SIDE_CHANNEL_PORT` | `0` | `0` selects an OS-assigned port per producer. A nonzero value binds `base_port + data_parallel_index`; an occupied port fails startup. |

For fixed ports, assign non-overlapping ranges to independent instances sharing a host. Consumers use the advertised address and do not need matching port configuration.

### Monitoring

Scrape `/metrics` on both the encoder and the consumer with stats logging enabled.
The `vllm:ec_cpu_encoder_forward_seconds` histogram measures GPU time for each
scheduled multimodal encoder batch on the save rank. Completed events are
reported on a subsequent poll without synchronizing the GPU. The save and
load byte counters measure copies between the GPU and the local CPU region.

On the consumer, use the following PromQL query to calculate the fraction
of terminal remote reads that succeeded over five minutes.

```promql
sum by (model_name) (rate(vllm:ec_cpu_remote_hits_total[5m]))
/
(
  sum by (model_name) (rate(vllm:ec_cpu_remote_hits_total[5m]))
  + sum by (model_name) (rate(vllm:ec_cpu_remote_failures_total[5m]))
)
```

A shared read counts once regardless of how many requests await it.
Connection and transfer startup failures count as terminal failures.
Local cache hits bypass the remote read. Retryable responses increment
`vllm:ec_cpu_remote_retries_total` separately. A window with no terminal
reads has no defined hit rate.

A failed read can still yield a successful response. Compare these counters
to distinguish the outcomes.

| Consumer metric | What increments it |
| --- | --- |
| `vllm:ec_cpu_local_fallbacks_total` | An unavailable remote item falls back to local input, including supplied embeddings. |
| `vllm:ec_cpu_local_recomputes_total` | The scheduler commits a local encode after fallback, excluding passthrough embeddings. |
| `vllm:ec_cpu_unavailable_requests_total` | A request has no usable local input after a remote item becomes unavailable. |

### Troubleshooting

Start with a new image and [verify the transfer](#send-a-request-and-verify-the-transfer).
Check the [consumer metrics](#monitoring) before interpreting a successful HTTP response.

| Symptom | What to check |
| --- | --- |
| No remote reads | Check for a local cache hit. Verify that both workers enable `ec_enable_p2p`, use the same `ec_transport` and receive the correct roles. |
| Connection fails | Check that the consumer can reach the advertised `VLLM_EC_SIDE_CHANNEL_HOST` and port. Loopback works only within one network namespace. |
| `NACK_INCOMPAT` | Compare the vLLM version, model, dtype and embedding block size on both workers. |
| `NACK_NOT_READY` | E is still saving the embedding. The consumer retries on a later step. Check the retry counter before treating this as a failed read. |
| `NACK_MISSING` | E no longer holds the embedding. Check the producer's CPU cache capacity and eviction rate. |
| Local fallback or a failed request | If the embedding is unavailable, the consumer needs usable local input. Metadata alone cannot reconstruct the embedding. Try `--no-rewrite` to debug with raw media. |

See the [protocol](#protocol) for timeout and retry behavior.

### Limitations

- A producer can evict an embedding before the consumer requests it. The consumer detects this through `NACK_MISSING`.
- At the moment, Mmap cleanup on process shutdown is best-effort: if the creating process is `SIGKILL`ed before `ECSharedRegion.cleanup()` runs, the `/dev/shm/vllm_ec_*.mmap` file leaks and must be removed manually.
- `NixlDataTransport` hardcodes the `UCX` backend.
- A retried read releases its destination blocks and re-allocates them on the next step, so a producer whose save is slow to land makes the consumer evict ready entries to win the same blocks back, once per engine step.
- If a remote encoding becomes unavailable after the orchestrator has replaced the media with metadata, the scheduler fails the affected request unless another local input is available.

## ECMooncakeConnector

`ECMooncakeConnector` pushes encoder embeddings to P or PD using
[Mooncake Transfer Engine](https://github.com/kvcache-ai/Mooncake).
For KV transfer between P and D, see [MooncakeConnector](mooncake_connector_usage.md).

!!! important
    Static proxy flags (`--ec-consumer-zmq-addrs`) support Mooncake EC only in
    **E + PD** mode (`--prefill-servers-urls disable`). For E + P + D,
    register `ec_zmq_addrs` on the **prefill** consumer through the proxy's
    dynamic registration API instead of the static CLI flag. See
    `examples/disaggregated/disaggregated_encoder/README.md`.

### Mooncake prerequisites

Install Mooncake Transfer Engine:

```bash
# CUDA 13 (vLLM default)
uv pip install mooncake-transfer-engine-cuda13

# CUDA 12
uv pip install mooncake-transfer-engine
```

The two wheels are the same release built against different CUDA majors.
Importing the wrong one fails with
`libcudart.so.<major>: cannot open shared object file`.

### 1E + 1PD

One encoder producer and one combined prefill/decode consumer. The consumer
listens on `ec_ip` + `ec_port` (ZMQ control). The proxy must advertise that
address with `--ec-consumer-zmq-addrs`.

#### Encoder (producer)

The producer must run with `tensor_parallel_size=1`,
`pipeline_parallel_size=1`, and `data_parallel_size=1`.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
  --port 19534 \
  --gpu-memory-utilization 0.35 \
  --enable-request-id-headers \
  --max-num-batched-tokens 16384 \
  --allowed-local-media-path /path/to/media \
  --ec-transfer-config '{
    "ec_connector": "ECMooncakeConnector",
    "ec_role": "ec_producer",
    "ec_connector_extra_config": {
      "mooncake_protocol": "rdma"
    }
  }'
```

#### Prefill+Decode (consumer)

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
  --port 19537 \
  --enable-request-id-headers \
  --allowed-local-media-path /path/to/media \
  --ec-transfer-config '{
    "ec_connector": "ECMooncakeConnector",
    "ec_role": "ec_consumer",
    "ec_ip": "127.0.0.1",
    "ec_port": 19019,
    "ec_connector_extra_config": {
      "mooncake_protocol": "rdma"
    }
  }'
```

The EC consumer accepts metadata-only references from the proxy automatically.

#### Proxy

```bash
python examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py \
  --host 0.0.0.0 \
  --port 10002 \
  --encode-servers-urls http://127.0.0.1:19534 \
  --prefill-servers-urls disable \
  --decode-servers-urls http://127.0.0.1:19537 \
  --ec-consumer-zmq-addrs tcp://127.0.0.1:19019
```

`--ec-consumer-zmq-addrs` must align with `--decode-servers-urls` (the
combined PD instances). For data-parallel consumers, list each replica
consecutively and set `--ec-consumer-dp-size`.

For each consumer replica, give the proxy the address of PCP rank 0, TP rank 0
on the first pipeline stage. This address uses
`ec_port + dp_index * pcp_size * tp_size`. The connector discovers the other
shards at the same host. The full range of ports assigned to the replica must
fit within 1–65535.

#### Correctness script

```bash
# TCP (no RDMA device required; CI default)
MOONCAKE_EC_PROTOCOL=tcp \
  bash tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh

# RDMA
MOONCAKE_EC_PROTOCOL=rdma \
  bash tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh
```

The script compares disaggregated outputs against a single-GPU baseline.
Use `GPU_E` and `GPU_PD` to select devices and `MODEL` to override the default
`Qwen/Qwen2.5-VL-3B-Instruct` model. The TCP path sets `MC_FORCE_TCP=1` so Transfer Engine does not auto-select
RDMA when an HCA is present.

### Mooncake configuration

Producer and consumer must use the same `mooncake_protocol`.

| Setting | Where | Default | Notes |
| --------- | ------- | --------- | ------- |
| `mooncake_protocol` | `ec_connector_extra_config` | `rdma` | Set `tcp` when no verbs device is available. With TCP, also export `MC_FORCE_TCP=1`. |
| `ec_ip` / `ec_port` | consumer `ECTransferConfig` | `127.0.0.1` / `14579` | ZMQ control host and base port. Each PCP/TP shard on the first pipeline stage listens on `ec_port + (dp_index * pcp_size + pcp_rank) * tp_size + tp_rank`. |
| `ec_buffer_size` | `ECTransferConfig` | `1e9` | Registered receive arena on the consumer, in bytes. On an `ec_consumer`, proactive eviction makes slots reusable after the requests using them finish, subject to outstanding pushes needed by waiting requests. |
| `control_timeout_s` | `ec_connector_extra_config` | `30` | Reservation RPC timeout. |
| `push_wait_timeout_s` | `ec_connector_extra_config` | `60` | How long the consumer waits for a matching encoder push. Requests without `ec_transfer_params` do not wait and are encoded locally. |
| `WITH_NVIDIA_PEERMEM` | process environment | `1` | Read by Mooncake. Set `0` on hosts without `nvidia-peermem` (DMA-BUF path). |
| `--ec-consumer-zmq-addrs` | proxy | empty | `tcp://<ec_ip>:<ec_port>` for each PD replica. Required for Mooncake EC. |

Caller-supplied `prompt_embeds` stay local. When sending `ec_items` without
`mm_hash`, list only media in prompt order. For example, a prompt embedding
followed by one image needs just one entry for the image. Token-level EPD
still uses the full feature index for `transfer_id_prefix` (index 1 here).

If the producer limits a modality to zero items, its embeddings still count
as media in `ec_items`, but the producer skips the push. Send these embeddings
directly to the consumer without `ec_transfer_params`. Otherwise, the consumer
waits for the missing push until `push_wait_timeout_s` expires.

### 1E + 1P + 1D

The filesystem example is `examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh`
(`ECExampleConnector` for encoder cache, `NixlConnector` for KV). P→D KV can
use `MooncakeConnector` instead; see
[MooncakeConnector Usage Guide](mooncake_connector_usage.md).

Do **not** pass `--ec-consumer-zmq-addrs` together with independent prefill
URLs: the static proxy flag is E+PD only. For Mooncake EC with a dedicated
prefill, use dynamic registration and set `ec_zmq_addrs` on the prefill
consumer as described in
`examples/disaggregated/disaggregated_encoder/README.md`.

### Troubleshoot Mooncake transfers

| Symptom | Likely cause |
| --------- | ---------------- |
| `Install mooncake-transfer-engine` / `libcudart.so.*` | Wrong or missing Mooncake wheel for this CUDA major. |
| `Failed to register memory ... Bad address [14]` | GPUDirect registration failed. Set `WITH_NVIDIA_PEERMEM=0`. |
| Proxy startup error about E+PD only | `--ec-consumer-zmq-addrs` used with a real `--prefill-servers-urls`. |
| Consumer waits then errors; encoder never finishes the push | `--ec-consumer-zmq-addrs` does not match consumer `ec_ip`/`ec_port`, or producer/consumer protocols differ. |
| TCP transfers stall on a host that also has RDMA | Export `MC_FORCE_TCP=1`. |
| Producer rejected at startup | Encoder used tensor, pipeline, or data parallelism. Keep the producer unsharded. |

## Cross-Encoder Output Reuse

If another request for image A reaches a different encoder, its scheduler can
check a shared Mooncake Store on a local cache miss. Encoders publish newly
computed image embeddings asynchronously. A hit skips vision model execution.

![Encoder 0 publishes the embedding for image A to Mooncake Store. Encoder 1 reuses it on a later hit. Both send the embedding to prefill via Mooncake P2P.](../assets/features/disagg_encoder/encoder_reuse.svg)

Both encoders still deliver embeddings to P or PD through the usual point-to-point path. A
prefix-cache hit at P alone does not prevent the proxy from dispatching media
to E.

### Requirements

- A working [ECMooncakeConnector deployment](#ecmooncakeconnector). See the [Mooncake integration example](../../tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh)
  for the base E/PD configuration.
- Encoder TP=1 and no dynamic LoRA.
- `--mm-processor-cache-gb` greater than zero to preserve content identifiers.
- Mooncake 0.3.12 or later with a running Store. RAM-only and SSD offloading
  (`enable_offload: true` in `MOONCAKE_CONFIG_PATH`) are supported.

Shared reuse supports images with contiguous 2D FP16, BF16 or FP32 encoder outputs.
Other modalities use normal encoding; non-contiguous outputs are not published.

### Usage

On each Encoder, add `cross_encoder_cache: true` to the existing producer
`--ec-transfer-config`, preserving its P2P settings:

```json
{
  "ec_connector": "ECMooncakeConnector",
  "ec_role": "ec_producer",
  "ec_connector_extra_config": {
    "cross_encoder_cache": true
  }
}
```

Prefill keeps its existing `ECMooncakeConnector` consumer configuration and does
not need a Store client.

Create a JSON file pointing to an existing Store. For an independently managed
RAM pool, use `standalone-store` with `global_segment_size` set to zero:

```json
{
  "metadata_server": "http://STORE_HOST:2379/metadata",
  "master_server_address": "STORE_HOST:50051",
  "protocol": "tcp",
  "device_name": "",
  "mode": "standalone-store",
  "global_segment_size": 0,
  "local_buffer_size": "4GB"
}
```

Replace the addresses with your Store endpoints and set the path on each Encoder
before starting vLLM:

```bash
export MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json
```

This connects to an existing Store. To use SSD offloading, set
`"enable_offload": true` in the Mooncake configuration file. For standalone
mode, also enable offloading on the Store service and provide a writable
storage directory.
For Store setup and tenant configuration, see the
[Mooncake Store guide](mooncake_store_connector_usage.md#prerequisites).

### Store configuration

These options belong in the producer's `ec_connector_extra_config`:

| Option | Default | Description |
| --- | --- | --- |
| `cross_encoder_cache` | `false` | Enable shared output reuse. |
| `embedding_cache_prefix` | `""` | Namespace prefix for shared embeddings. |
| `embedding_model_identity` | Configured model path | Override the model field in Store keys. Matching multimodal identifiers are still required. |
| `store_max_pending_items` | unset (`None`) | Optional positive limit on pending publications per Encoder. Omitted or `null` means no item-count limit; the byte budget still applies. |
| `store_max_pending_bytes` | `2147483648` (2 GiB) | Maximum retained tensor storage for pending publications per Encoder. Must be positive. |
| `store_read_buffer_bytes` | `134217728` (128 MiB) | Maximum reusable CPU staging buffer per Encoder; pinned for CUDA outputs. Must be positive. |
| `store_max_put_pool_bytes` | unset (`None`) | Optional positive byte limit on shared P2P send-pool regions retained by Store PUT per Encoder. Objects exceeding the limit use the original-tensor PUT path. |
| `preferred_segment` | unset (`None`) | Preferred Mooncake Store segment for embedding publication. |

Encoders sharing outputs must use the same immutable weights, compatible
preprocessing and matching multimodal identifiers. Use the same configured model
path for automatic identifiers: `embedding_model_identity` alone does not enable
reuse across different paths. Change `embedding_cache_prefix` when replacing
weights in place or changing output-affecting settings. Caller-provided UUIDs
must consistently identify the same input; see [cached inputs](multimodal_inputs.md#cached-inputs).

### Store limitations

- Store reads run in background threads. Reuse skips Encoder computation, but not
  preprocessing, P2P delivery or the scheduler's Encoder budget reservation.
- Hits are read through one lazily allocated, registered CPU staging buffer.
  Each image is copied to an independent output tensor before its staging range
  is reused. Concurrent reads share `store_read_buffer_bytes`; an individual object
  larger than this capacity (including its 24-byte header) falls back to encoding.
  Staging memory is additional to the Store's `local_buffer_size` and is released
  on healthy shutdown. The first load includes allocation and registration costs.
- Publication is best-effort. A request can finish before its outputs reach the
  Store, so concurrent cold requests may still encode the same image.
- Publication budgets count each retained backing storage once across pending
  views. Its charge is released after the last view is safely reclaimed.
  Exceeding a budget skips the write. Store client buffers and the P2P pool
  consume additional memory.
- Cache misses and recoverable read errors fall back to encoding. Recoverable
  publication errors skip the write. Unexpected native errors or unconfirmed
  I/O completion or buffer release can fail the worker.
- Incompatible objects are rejected without replacement; they can trigger
  repeated fallback until evicted.
- An independent Store can retain embeddings across Encoder restarts. Capacity,
  eviction and resilience to Store failures depend on the Store deployment.
- The `protocol:v3` namespace isolates the compact embedding format from older
  cache objects. Encoders using different format versions do not share hits.

## Encoder cache events

Encoder cache (EC) events mirror [KV cache events](kv_offloading_usage.md) so a
router or cache-aware orchestrator can tell which instances already hold the
encoder output for a given multimodal input. Events are keyed by the multimodal
hash (`mm_hash`) and use the same ZMQ publisher and replay buffer as KV events.

Enable them on the scheduler with `--ec-events-config`:

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
  --ec-events-config '{"enable_ec_cache_events": true, "publisher": "zmq", "topic": "ec-events"}'
```

The default endpoint is `tcp://*:6558`. Like KV events, the port is shifted up
by the data-parallel rank; the block starts 1000 ports above the 5557/5558 KV
events block, so both streams can be enabled at once on hosts with up to 1000
DP ranks without an explicit `endpoint`.

The event types are `ECStored(mm_hashes, medium)`, `ECRemoved(mm_hashes,
medium)` and `AllECCleared()`, delivered in an `ECEventBatch`. The GPUs of the
scheduler's own encoder cache report `medium="GPU"`; a connector that offloads
encoder outputs adds its own events through `ECConnectorBase.take_events()`.
Local GPU cache events are published even when no EC connector is configured.
`ECCPUConnector` reports its CPU region with `medium="CPU"`: `ECStored` once
an offloaded or fetched output can be loaded, and `ECRemoved` when it is
evicted. Resetting the encoder cache also clears this region, and the one
`AllECCleared` covers both tiers: CPU events queued before the reset are
dropped, and transfers still in flight at the reset report no `ECStored`.

Events are off by default and use the `null` publisher when disabled. Subscribe
the same way as for KV events, decoding `ECEventBatch` from
`vllm.distributed.ec_transfer.ec_events`; see
[kv_events_subscriber.py](../../examples/features/kv_events/kv_events_subscriber.py)
for the ZMQ client loop.

## Connector interfaces

[ECConnectorBase](../../vllm/distributed/ec_transfer/ec_connector/base.py)
defines the scheduler and worker interfaces. The scheduler calls
`ensure_cache_available` to check whether an output can be loaded.
The worker calls `start_load_caches` to load embeddings for the scheduled work.
See the [design document](https://docs.google.com/document/d/1aed8KtC6XkXtdoV87pWT0a8OJlZ-CpnuLLzmR8l9BAE)
and [EC connector tests](../../tests/v1/ec_connector).

### Optional asynchronous cache loading

Connectors can reuse `ECAsyncLoadScheduler` from
`vllm.distributed.ec_transfer.ec_connector.async_loading` without depending on
Mooncake or SSD storage. Override `ECConnectorBase.get_async_load_scheduler()`
to return the scheduler-side coordinator. The default `select_loads(identifiers)`
allows all candidates to be attempted without querying storage. Override it to
filter candidates before reservation, for example with a batched existence query.
Selection permits an attempt; it does not establish a cache hit. Input filtering,
output specifications and transport limits belong to the connector; a connector
may prepare private metadata before
calling the coordinator's `prepare()`. Unsupported inputs and misses continue
through local encoding. The common coordinator stores identifiers and task
lifecycle state, without requiring tensor specifications.

A connector may instead query storage, or directly attempt a read, in its worker
`load()` operation. Such attempts reserve capacity and defer the request until a
terminal result returns. A safe miss releases the reservation and permits local
encoding on a subsequent scheduling step; the request does not retry that load.
Scheduler-side rejection can continue with local encoding in the same pass.

The Base implementation stores the EncoderCacheManager's reservation callback.
Scheduler-side connectors can call `reserve_encoder_cache(request, input_ids)`
without using the shared async loader. It returns completion callbacks, or `None`
if reservations are unavailable or capacity is insufficient. Report `True` only
when the GPU output is usable, or `False` after a failed transfer safely stops.
The Base implementation binds the cache query and passes its reservation method
to the coordinator's `prepare(..., reserve=...)` for core-selected inputs.
The coordinator deduplicates loads, tracks shared waiters, and keeps failed loads
from being retried within the same request. A blocked input can join an existing
load, but cannot start one.

Use `take_loads()` to build backend worker metadata, or specialize dispatch when
staging space is limited. Feed terminal results to `complete()`: `True` means the
GPU output is ready for use; `False` means the transfer has safely stopped and
local encoding may proceed. Finishing a CPU read alone is not GPU completion.
Uncertain I/O must retain its resources rather than report a safe failure.

On the worker, subclass `ECAsyncLoadWorker` from the same module. It owns the
thread pool, deduplicates pending load IDs, and publishes only usable outputs.
Each connector owns its transfer stages; CPU staging and a separate device copy
are not required. Only `load(task, device)` is required:

- `load(task, device)` runs on a background thread. Return `(identifier, tensor)`
  when the tensor is safe for the model to use, or `False` for safe failure.
  It may instead return connector-owned progress data when overriding
  `poll_load()`. The connector owns device and stream context for its operations.
- Optionally override `prepare_load(spec, device)` to prepare task state on the
  calling thread, or return `None` for a safe rejection before dispatch. By
  default, it passes `spec` through unchanged.
- Optionally override `poll_load(task, result)` to advance unfinished transfers on
  the calling thread without waiting. Return `None` while pending, `False` for
  safe failure, or `(identifier, tensor)` when usable. By default, it returns the
  background result unchanged; a loader returning a final output pair needs no hook.
- Optionally override `drain_load(task, result)` when transfers may remain active
  after background work ends. Reset and shutdown wait for the background work
  first, then call this hook. Its default is a no-op. The hook must wait for
  already-issued transfers to stop before their task state can be released.

For example, a connector whose read function returns a usable tensor or `None`
for a safe miss needs only the loading operation:

```python
class ReadyTensorLoader(ECAsyncLoadWorker):
    def __init__(self, read_tensor):
        super().__init__()
        self._read_tensor = read_tensor

    def load(self, load, device):
        tensor = self._read_tensor(load, device)
        return False if tensor is None else (load, tensor)
```

Here `read_tensor` is supplied by the connector and must return only after its
transfers are complete. Native asynchronous transfers need custom polling and
draining instead.

Pass admitted load metadata to `submit()`, then call `progress()` on subsequent
worker steps with the local encoder cache and an optional output callback. It
returns a failure map and completed-load IDs for the connector's worker metadata;
all reported results are terminal. The device supplied to `submit()` is passed
to preparation and background loading, not supplied again during progress.
Uncertain I/O errors must
propagate while retaining affected resources. Reset requires paused dispatch;
the public worker waits for background work and then calls `drain_load()`.
The connector owns metadata transport and native client lifetime.

Mooncake's `StoreLoadWorker` reads into its registered CPU buffer in `load()`.
Its `poll_load()` initiates H2D once and returns a tensor only after event
completion. A connector reading directly into GPU memory can prepare that
destination before dispatch and return it after confirming transfer completion,
without implementing a separate copy hook.

Base also handles request completion, pending-work polling, and reset for this
optional coordinator. Connectors overriding those hooks must preserve that
handling. Reset requires paused dispatch and drained transfers. Capacity,
pending GPU reservations, references, and rollback remain owned by
`EncoderCacheManager`; backend staging buffers and transport remain connector
responsibilities. Existing synchronous connectors do not need to opt in.
