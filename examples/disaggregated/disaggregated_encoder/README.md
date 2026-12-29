# Disaggregated Encoder

Use [disagg_epd_proxy.py](disagg_epd_proxy.py) to route requests between
encoder (E), prefill (P) and decode (D) workers. See the
[deployment guide](../../../docs/features/disagg_encoder.md#run-e-pd-with-nixl) for a two-GPU
NIXL walkthrough and the differences between chat and token-level requests.

## Run the examples

Run either script from this directory. Both scripts start the workers and
proxy, run the VisionArena benchmark and send a local image request.
They use `ECExampleConnector` to share embeddings through a directory.

**Use a fresh directory for each run.** Both scripts delete the contents of
`EC_SHARED_STORAGE_PATH` at startup. Never point it at a shared data directory.

For one encoder and one combined prefill/decode worker, run:

```bash
cache=$(mktemp -d) && GPU_E=0 GPU_PD=1 EC_SHARED_STORAGE_PATH="$cache" \
    bash disagg_1e1pd_example.sh
```

For separate prefill and decode workers, the script also configures
`NixlConnector` to transfer KV from P to D. Assign each stage its own GPU:

```bash
cache=$(mktemp -d) && GPU_E=0 GPU_P=1 GPU_D=2 EC_SHARED_STORAGE_PATH="$cache" \
    bash disagg_1e1p1d_example.sh
```

Set `PROXY_PORT` to change the proxy port or `MODEL` to select a different
model. On Intel GPUs, set `DEVICE_PLATFORM=xpu` to select devices with
`ZE_AFFINITY_MASK` instead of `CUDA_VISIBLE_DEVICES`.

## Size an E+PD deployment

The sizing commands split GPUs between encoders (E) and workers that handle
both prefill and decode (PD). They do not recommend a three-way E/P/D split
with separate prefill and decode workers.

The sizing example assumes one GPU per worker, a fixed serving configuration,
and replicas with comparable service rates. For each split it estimates
saturation capacity as the smaller of the two pools' aggregate rates.

### Measure rates from vLLM workers

Run two benchmark passes through the E+PD proxy on an isolated deployment.
For the E pass, use one encoder and enough PD workers to keep up. For the PD
pass, use one PD worker and enough encoders to keep it supplied. Pass all worker
metrics URLs for the active topology. Use the same model, workload distribution,
batching, connector, and cache policy in both passes.

Start the proxy with `--decode-retries 0` for both passes. The measurement tool
uses one image per user request. The default `random-mm` replay supports mixed
image sizes through `--random-mm-bucket-config`. To replay real requests, pass
`--dataset-name custom_image --dataset-path workload.jsonl` after `--`. The
tool checks each JSONL record for exactly one image before sending requests.
Before accepting a probe, it also checks that the completion count from each
pool equals the benchmark's completed user requests. Run any warmup separately
before measuring.

Each concurrency level replays the same sample with one `--seed` (default
`117`). The tool passes `--ignore-eos` to generate the requested output lengths.
It rejects a probe if its ordered input or output lengths differ from the
first probe. Keep image files and URLs unchanged throughout the sweep.
To check seed sensitivity, repeat the entire sweep with a different `--seed`
before `--` and a separate output file. Each result records its seed.

Replaying images can warm the encoder cache. The tool counts completions,
including cache hits, and does not reset caches between levels. For a cold
measurement, disable prefix caching and isolate encoder caches for each
probe in your benchmark harness. Verify that repeated images within a probe
also trigger encoding before interpreting the rate as cold capacity.

From `examples/disaggregated/disaggregated_encoder/`, run the E pass. Adjust
the port numbers to match your deployment and pass representative work to
`vllm bench serve` after `--`. This example uses synthetic images.

```bash
python -m epd_capacity.measure --stage encoder --seed 117 --output encoder-rates.json \
    --target-metrics http://localhost:8101/metrics \
    --peer-metrics http://localhost:8102/metrics \
    --peer-metrics http://localhost:8103/metrics -- \
    --model Qwen/Qwen2.5-VL-3B-Instruct --port 8000 --num-prompts 1000
```

Run the PD pass with `--stage pd`, its single PD worker as `--target-metrics`,
the encoder endpoints as `--peer-metrics`, and `--output pd-rates.json`.
The tool controls offered traffic by increasing concurrent requests. It infers
the plateau from successful completion deltas across two consecutive levels
where the target is backlogged and peer queues stay short. It reports an error
if the request count produces too short a sampling window or the tested topology
does not expose an isolated plateau. Use a larger representative replay or add
peer headroom as appropriate.

```bash
python size_epd.py --num-gpus 4 --measured-rates encoder-rates.json pd-rates.json
```

### Predict rates for a new request distribution

Provide a frozen calibration for the target deployment and a representative
sample of completed requests with one image each. The workload JSON contains
an `encoder` list of objects with `visual_tokens` and a `pd` object with
`input_lens`, `output_lens`, and `failed`. Keep PD input/output lengths paired
per request. For a replay using one fixed image shape, pass the detailed
`vllm bench serve` result with
`--benchmark-result PATH MERGED_TOKENS` in place of `--workload`.

```bash
python size_epd.py --num-gpus 4 --frozen-model frozen.json --workload workload.json
```

The predictor evaluates each encoder resource curve at the sampled merged-token
counts and uses the largest mean normalized occupancy to estimate the encoder
rate upper bound. The PD model caps both KV capacity estimates using the
scheduler's token and sequence limits. For an uncached prompt and ordinary
decoding, each request consumes `input_len + output_len - 1` scheduled tokens
and occupies one sequence slot for `ceil(input_len / chunk_size) + output_len - 1`
steps. The last prefill step produces the first output token. Each limit is
divided by the corresponding mean demand and the calibrated step time. The
lower capped estimate drives the sizing calculation.

Set `pd.max_num_seqs` in the profiling input to the effective sequence limit
of one PD worker. Set `pd.max_num_scheduled_tokens` to its token budget per
step. This budget defaults to `pd.chunk_tokens` and caps the prefill chunk size.
For older frozen models, add `max_num_seqs` to the `pd` object using the
original deployment configuration. Without it, the predictor warns and
applies only the KV and token limits.

Reuse the encoder fit and PD parameters across request mixes within the
calibrated encoder range on the same deployment. The saturation estimates
depend on replica balance and shared resource contention.

To fit the encoder from collected timing summaries, run
`python -m epd_capacity.model --profiles profiles.json --output frozen.json`.
The input includes `measurements` with per-component serial and saturated timing
anchors and their effective parallelism, as well as calibrated `pd` settings.
Use at least three distinct token-count anchors. With exactly three, the tool
warns that leave-one-anchor-out validation of the quadratic components is
unavailable.
Before writing the model, the command checks that each fitted duration is finite
and nonnegative throughout the calibrated visual-token range.
For a worked model and held-out workload, use `frozen_predictor/frozen.json`
from the [reproducer archive][epd-reproducer] and
`results-783695/shift-workload.json` from the [results archive][epd-results].
In a copy of that archived model, set `pd.max_num_seqs` to `128`, the
sequence limit used by its PD workers.

You can also supply `--encoder-rps` and `--pd-rps` from an external estimator.
For equal predicted capacities, the example favors fewer encoder workers.

[epd-reproducer]: https://raw.githubusercontent.com/Kelvin-Al/vllm/271a17af0967c5bd5270a6fb5e893675b74478d4/epd-sizing-67204-reproducer.tar.gz
[epd-results]: https://raw.githubusercontent.com/Kelvin-Al/vllm/271a17af0967c5bd5270a6fb5e893675b74478d4/epd-sizing-783695-results.tar.gz

## Configure workers manually

- Set `ec_role` to `ec_producer` on E. vLLM enables encoder-only mode and
  disables prefix caching for this role. The example launchers use
  `--enforce-eager`. Size `--max-num-batched-tokens` for the encoder workload.
- Set `ec_role` to `ec_consumer` on P or PD. With `ECExampleConnector`,
  point `ec_connector_extra_config.shared_storage_path` at the same directory
  on both sides. For network transfers, see [ECCPUConnector](../../../docs/features/disagg_encoder.md#eccpuconnector)
  and [ECMooncakeConnector](../../../docs/features/disagg_encoder.md#ecmooncakeconnector).
- With separate P and D, configure `--kv-transfer-config` on both workers.
  See [disagg_1e1p1d_example.sh](disagg_1e1p1d_example.sh) for the producer
  and consumer settings.

For trusted local media, pass `--allowed-local-media-path "$MEDIA_PATH"`
to each worker that receives raw media. The proxy forwards `file://` URLs
unchanged, so the file must be accessible at that path on those workers.

## Proxy Instance Flags (`disagg_epd_proxy.py`)

| Flag | Description |
| ---- | ----------- |
| `--encode-servers-urls` | Comma-separated list of encoder endpoints. Chat assigns items round-robin. Token-level fan-out requires the corresponding `--image-fanout-token-id`, `--audio-fanout-token-id` or `--video-fanout-token-id`. |
| `--prefill-servers-urls` | Comma-separated list of prefill endpoints. Set to `disable`, `none`, or `""` to skip the dedicated prefill phase and run E+PD (encoder + combined prefill/decode). |
| `--decode-servers-urls` | Comma-separated list of decode endpoints. Static routing selects a random endpoint per request. |
| `--ec-consumer-zmq-addrs` | Mooncake EC consumer control addresses, aligned with `--decode-servers-urls`. Used for static Mooncake routing. Supported only in E+PD mode (`--prefill-servers-urls disable`). |
| `--ec-consumer-dp-size` | Data-parallel replicas per EC consumer (default 1). |
| `--enable-per-video-kwargs-slicing` | Enable processor-side partitioning of request-level per-video kwargs. Requires compatible encoder processors and EC consumer cache hashing. Defaults to off. |
| `--host`, `--port` | Bind address for the proxy itself (defaults: `0.0.0.0:8000`). |

When using `--enable-per-video-kwargs-slicing`, partitioning is applied only to
requests with non-empty `mm_processor_kwargs`. Processors declare the fields they
can partition. Other kwargs pass through, while explicit lists for known per-video
fields that a processor does not support are rejected. For audio extracted from
video, put per-video `fps` or `num_frames` lists inside
`mm_processor_kwargs.videos_kwargs` so the audio cache keys match across stages.

For streaming requests, encoder errors are returned as HTTP errors before the
proxy starts the SSE response.

### Dynamic registration

Alternatively, let the external launcher register ready instances over HTTP.
No vLLM configuration changes or worker registration threads are required.
Set `ADMIN_API_KEY` on the proxy and supply it as `X-API-Key` for registration
and removal. These are trusted control-plane APIs; do not expose them publicly.

```bash
export ADMIN_API_KEY="your-admin-key"
python disagg_epd_proxy.py --port 8000 --dynamic-registration
```

Omit the static server URL flags and register every stage. The roles determine
the topology: `encode` + `prefill_decode` gives E+PD; `encode` + `prefill` +
`decode` gives E+P+D. Standalone `decode` always requires an available `prefill`,
even when D registers first or all P instances go offline; otherwise requests
return `503`. The proxy rejects mixing combined PD with standalone P/D,
including unhealthy instances still in the registry. Explicitly remove the
old topology's P/D or PD registrations before switching topologies.

After each instance is ready, the launcher registers its reachable HTTP URL:

```bash
curl --fail-with-body http://proxy-host:8000/instances \
    -H "X-API-Key: $ADMIN_API_KEY" -H 'Content-Type: application/json' \
    -d '{"role":"encode","url":"http://e-host:8001"}'
curl --fail-with-body http://proxy-host:8000/instances \
    -H "X-API-Key: $ADMIN_API_KEY" -H 'Content-Type: application/json' \
    -d '{"role":"prefill_decode","url":"http://pd-host:8002"}'
```

For E+P+D, register P with `role: "prefill"` and D with `role: "decode"`.
`ECExampleConnector` and `ECCPUConnector` need no additional registration fields.
For Mooncake, register `ec_zmq_addrs` on the **EC consumer** (`prefill_decode`
or `prefill`), using its configured `ec_ip` and `ec_port`. Keep the fixed-port
layout. Supply the PCP-rank-0, TP-rank-0 address for each DP replica in DP-rank
order. Replica `r` uses
`ec_port + r * prefill_context_parallel_size * tensor_parallel_size`. The
connector discovers the other shards on the first pipeline stage. For example,
DP=2, PCP=1, TP=2, `ec_port=19019`:

```json
{
  "role": "prefill_decode",
  "url": "http://pd-host:8002",
  "dp_size": 2,
  "ec_zmq_addrs": ["tcp://pd-host:19019", "tcp://pd-host:19021"]
}
```

The proxy selects one consumer replica and uses it for both the encoder push
and the consumer HTTP request. Standalone D does not need EC control addresses.
Port allocation and avoiding collisions remain the launcher's responsibility.

Inspect or remove instances without restarting the proxy:

```bash
curl http://proxy-host:8000/instances
curl --fail-with-body -X DELETE \
    'http://proxy-host:8000/instances?url=http://e-host:8001' \
    -H "X-API-Key: $ADMIN_API_KEY"
```

Registration is idempotent. The proxy probes registered instances every
`--probe-interval` seconds (default 5), with `--probe-timeout` seconds per probe
(default 2). After `--fail-threshold` consecutive failures (default 3), it stops
sending new requests to that instance. Healthy instances rejoin automatically;
unreachable ones are forgotten after `--evicted-ttl` seconds (default 900;
`0` retains them indefinitely). Removal stops new routing; already routed
requests retain their selected endpoints, so drain requests before stopping
the instance. The launcher must re-register instances after a proxy restart.

The example launch scripts also support this flow: export `ADMIN_API_KEY` and
set `DYNAMIC_REGISTRATION=1` when running `disagg_1e1pd_example.sh` or
`disagg_1e1p1d_example.sh`. Their default remains static routing.

### Static configuration

The proxy batches images from the same user request assigned to the same encoder.
Set the proxy environment variable `ENCODER_MAX_BATCH_SIZE` to limit the number
of images per encoder subrequest. It defaults to `0` (unlimited); `1` sends each
image separately. Audio and video remain separate subrequests.

For encoders with a smaller `--limit-mm-per-prompt` image limit than P/PD, set
`ENCODER_MAX_BATCH_SIZE` no higher than the smallest encoder image limit.
For example, for encoders configured with `--limit-mm-per-prompt '{"image": 2}'`:

```bash
ENCODER_MAX_BATCH_SIZE=2 python disagg_epd_proxy.py \
    --encode-servers-urls "http://e1:8001,http://e2:8002" \
    --prefill-servers-urls disable \
    --decode-servers-urls "http://pd1:8003"
```
