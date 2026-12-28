# Disaggregated Encoder

A **disaggregated encoder** runs the vision-encoder stage of a multimodal LLM in a process that is separate from the pre-fill / decoder stage. Deploying these two stages in independent vLLM instances brings three practical benefits:

1. **Independent, fine-grained scaling**  
2. **Lower time-to-first-token (TTFT)**  
3. **Cross-process reuse and caching of encoder outputs**

Design doc: <https://docs.google.com/document/d/1aed8KtC6XkXtdoV87pWT0a8OJlZ-CpnuLLzmR8l9BAE>

---

## 1  Motivation

### 1. Independent, fine-grained scaling

* Vision encoders are lightweight, while language models are orders of magnitude larger.  
* The language model can be parallelised without affecting the encoder fleet.  
* Encoder nodes can be added or removed independently.

### 2. Lower time-to-first-token (TTFT)

* Language-only requests bypass the vision encoder entirely.  
* Encoder output is injected only at required attention layers, shortening the pre-fill critical path.

### 3. Cross-process reuse and caching

* In-process encoders confine reuse to a single worker.  
* A remote, shared cache lets any worker retrieve existing embeddings, eliminating redundant computation.

---

## 2  Usage Example

### ExampleConnector

The following scripts demonstrate the workflow with **ExampleConnector**:

1 Encoder instance + 1 PD instance:
`examples/disaggregated/disaggregated_encoder/disagg_1e1pd_example.sh`

1 Encoder instance + 1 Prefill instance + 1 Decode instance:
`examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh`

### ECMooncakeConnector

**ECMooncakeConnector** transfers encoder outputs using the Mooncake TransferEngine.
See the [ECMooncakeConnector Usage Guide](mooncake_ec_connector_usage.md) for
producer/consumer `--ec-transfer-config`, proxy `--ec-consumer-zmq-addrs`, and
transport options. The [Mooncake integration example](../../tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh)
is a complete 1 Encoder instance + 1 PD instance setup.

With vLLM and Mooncake installed, run the example from the repository root:

```bash
GPU_E=0 GPU_PD=1 MOONCAKE_EC_PROTOCOL=tcp \
    bash tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh
```

The script uses `Qwen/Qwen2.5-VL-3B-Instruct` by default, runs a single-GPU baseline,
and compares the disaggregated outputs against it. Set `MODEL` to use another model
or `MOONCAKE_EC_PROTOCOL=rdma` to use RDMA on supported hardware. See the script for
additional configuration options.

### Audio inputs

The Python EPD proxy also rewrites audio in `/v1/chat/completions` into
metadata-only references for Qwen2-Audio, AudioFlamingo3, Ultravox,
Qwen2.5-Omni, and Qwen3-Omni. The encoder publishes `audio_num_tokens`
(the placeholder token count of each audio) together with any feature
lengths the model needs; the consumer uses them to reconstruct the audio
placeholders and receives the embeddings through its EC connector without
repeating audio preprocessing.

Qwen2.5-Omni and Qwen3-Omni also support videos with an embedded audio track
using `mm_processor_kwargs={"use_audio_in_video": true}` in the request. Start
both instances with `--trust-request-mm-kwargs` only for trusted clients.
The proxy keeps one
`video_embeds` content part per video, with an additional `audio_embeds` payload
for its audio track. Both features share the source UUID but retain their own
EC hashes and transfer handles. Audio lengths and video timing reconstruct the
interleaved placeholders and M-RoPE positions without decoding the media again.
If any item lacks metadata, the entire audio/video request falls back to raw
media rather than mixing raw and metadata-only inputs.

This does not add `/v1/audio/transcriptions` or realtime routes to the example
proxy.

### Token-level HTTP handoff

Enable `--enable-scale-out` on every worker. Call the proxy's
`/inference/v1/generate` with unexpanded media markers in `token_ids` and
`content_parts` in marker order. A media part has a `type` such as `image_url`,
a `url`, and an optional `uuid`. For inline audio, use `type: "input_audio"`
with `input_audio: {"data": "...", "format": "wav"}`. Workers that handle raw
media accept `mm_processor_kwargs` (including supported `use_audio_in_video`)
and `media_io_kwargs` when started with `--trust-request-mm-kwargs`.

With `return_prompt_features`, E returns the expanded tokens and layout-only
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

---

## 3  Test Script

For optional cross-Encoder output reuse while retaining Mooncake P2P delivery,
see [Cross-encoder output reuse](cross_encoder_cache.md).

Please refer to the directories `tests/v1/ec_connector`

## 4  Encoder cache events

Encoder cache (EC) events mirror [KV cache events](kv_offloading_usage.md) so a
router or cache-aware orchestrator can tell which instances already hold the
encoder output for a given multimodal input. Events are keyed by the multimodal
hash (`mm_hash`) and use the same ZMQ publisher and replay buffer as KV events.

Enable them on the scheduler with `--ec-events-config`:

```bash
vllm serve <model> \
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

## 5  Development

Disaggregated encoding is implemented by running two parts:

* **Encoder instance** – a vLLM instance to performs vision encoding.  
* **Prefill/Decode (PD) instance(s)** – runs language pre-fill and decode.
    * PD can be in either a single normal instance with `disagg_encoder_example.sh` (E->PD) or in disaggregated instances with `disagg_epd_example.sh` (E->P->D)

A connector transfers encoder-cache (EC) embeddings from the encoder instance to the PD instance.  
All related code is under `vllm/distributed/ec_transfer`.

### Key abstractions

* **ECConnector** – interface for retrieving EC caches produced by the encoder.  
    * *Scheduler role* – checks cache existence and schedules loads.  
    * *Worker role* – loads the embeddings into memory.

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

The Base implementation binds the EncoderCacheManager's query and reservation
callbacks and prepares only core-selected inputs. The coordinator deduplicates
loads, tracks shared waiters, and keeps failed loads from being retried within
the same request. A blocked input can join an existing load, but cannot start one.

Use `take_loads()` to build backend worker metadata, or specialize dispatch when
staging space is limited. Feed terminal results to `complete()`: `True` means the
GPU output is ready for use; `False` means the transfer has safely stopped and
local encoding may proceed. Finishing a CPU read alone is not GPU completion.
Uncertain I/O must retain its resources rather than report a safe failure.

On the worker, subclass `ECAsyncLoadWorker` from the same module. It owns the
thread pool, deduplicates pending load IDs, and publishes only usable outputs.
Each connector owns its transfer stages; CPU staging and a separate device copy
are not required. Implement four hooks:

* `prepare_load(spec, device)` prepares connector-owned task state on the calling
  thread, such as a direct GPU destination or staging resources. Return `None`
  for a safe rejection before dispatch.
* `load(task)` runs on a background thread. Return `False` for a safely completed
  failure, or `True` to begin output polling. Returning `True` alone does not
  establish that device writes are complete.
* `get_output(task)` advances connector-specific stages on the calling thread
  without waiting. Return `None` while pending, `False` for safe failure, or
  `(identifier, tensor)` when the final tensor is safe for the model to use.
  This may check a direct device transfer or initiate and check a staged copy.
* `drain_load(task)` waits for already-issued transfers to stop before task state
  is released during reset or shutdown. It need not start unissued stages.

Pass admitted load metadata to `submit()`, then call `progress()` on subsequent
worker steps with the local encoder cache and an optional output callback. It
returns a failure map and completed-load IDs for the connector's worker metadata;
all reported results are terminal. The target device is captured by
`prepare_load()`, not supplied again during progress. Uncertain I/O errors must
propagate while retaining affected resources. Reset requires paused dispatch;
the public worker waits for background work and then calls `drain_load()`.
The connector owns metadata transport and native client lifetime.

Mooncake's `StoreLoadWorker` reads into its registered CPU buffer in `load()`.
Its `get_output()` initiates H2D once and returns a tensor only after event
completion. A connector reading directly into GPU memory can prepare that
destination before dispatch and return it after confirming transfer completion,
without implementing a separate copy hook.

Base also handles request completion, pending-work polling, and reset for this
optional coordinator. Connectors overriding those hooks must preserve that
handling. Reset requires paused dispatch and drained transfers. Capacity,
pending GPU reservations, references, and rollback remain owned by
`EncoderCacheManager`; backend staging buffers and transport remain connector
responsibilities. Existing synchronous connectors do not need to opt in.

Here is a figure illustrating disaggregate encoder flow:

![Disaggregated Encoder Flow](../assets/features/disagg_encoder/disagg_encoder_flow.png)

For the PD disaggregation part, the Prefill instance receives cache exactly the same as the disaggregated encoder flow above. Prefill instance executes 1 step (prefill -> 1 token output) and then transfers KV cache to the Decode instance for the remaining execution. The KV transfer part purely happens after the execution of the PD instance.

`docs/features/disagg_prefill.md` shows the brief idea about the disaggregated prefill (v0)

We create the example setup with the **NixlConnector** from `vllm/distributed/kv_transfer/kv_connector/v1/nixl/` and referred to the `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py` to facilitate the kv transfer between P and D;
