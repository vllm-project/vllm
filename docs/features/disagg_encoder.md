# Disaggregated Encoder

A multimodal request needs **encoding (E)** to turn media into embeddings,
**prefill (P)** to process the prompt, and **decode (D)** to generate output
tokens. Disaggregating the encoder lets you scale media processing independently
of the language model. Text-only requests bypass E in the example proxy.

For questions about encoder disaggregation and EC connectors, join
[#feat-ec-connector](https://vllm-dev.slack.com/archives/C0CAPN6GGBV)
on [vLLM Slack](https://slack.vllm.ai/).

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
| [ECCPUConnector](ec_cpu_connector.md) | The consumer pulls from E's CPU cache into its own CPU cache. | Set `ec_enable_p2p` to `true` on both sides. Select `nixl` (default) or `moriio` (AMD MoRI-IO) with `ec_transport`. |
| [ECMooncakeConnector](mooncake_ec_connector_usage.md) | E pushes embeddings to the selected consumer using Mooncake TransferEngine over TCP or RDMA. | For static E + PD routing, align `--ec-consumer-zmq-addrs` with `--decode-servers-urls`. For E + P + D, register `ec_zmq_addrs` on P through [dynamic registration](../../examples/disaggregated/disaggregated_encoder/README.md#dynamic-registration). |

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

### Reuse an image across encoders

If another request for image A reaches a different encoder, that worker can
check a shared [Mooncake Store](cross_encoder_cache.md) on a local cache miss.

![Encoder 0 publishes the embedding for image A to Mooncake Store. Encoder 1 reuses it on a later hit. Both send the embedding to prefill via Mooncake P2P.](../assets/features/disagg_encoder/encoder_reuse.svg)

Enable `cross_encoder_cache` on the Mooncake producers. Both encoders still
deliver embeddings to P or PD through the usual point-to-point path. A
prefix-cache hit at P alone does not prevent the proxy from dispatching media
to E.

## Run E + PD with NIXL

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

## Development and integration tests

[ECConnectorBase](../../vllm/distributed/ec_transfer/ec_connector/base.py)
defines the scheduler and worker interfaces. The scheduler calls
`ensure_cache_available` to check whether an output can be loaded.
The worker calls `start_load_caches` to load embeddings for the scheduled work.
See the [design document](https://docs.google.com/document/d/1aed8KtC6XkXtdoV87pWT0a8OJlZ-CpnuLLzmR8l9BAE)
and [EC connector tests](../../tests/v1/ec_connector).

For an end-to-end comparison against a single-GPU baseline, install Mooncake
and run the [Mooncake integration script](../../tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh)
from the repository root:

```bash
GPU_E=0 GPU_PD=1 MOONCAKE_EC_PROTOCOL=tcp \
    bash tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh
```

The script defaults to `Qwen/Qwen2.5-VL-3B-Instruct`. Set `MODEL` to change
the model or `MOONCAKE_EC_PROTOCOL=rdma` to use RDMA on supported hardware.
