# Production Metrics

vLLM exposes a number of metrics that can be used to monitor the health of the
system. These metrics are exposed via the `/metrics` endpoint on the vLLM
OpenAI compatible API server.

You can start the server using Python, or using [Docker](../deployment/docker.md):

```bash
vllm serve unsloth/Llama-3.2-1B-Instruct
```

Then query the endpoint to get the latest metrics from the server:

??? console "Output"

    ```console
    $ curl http://0.0.0.0:8000/metrics

    # HELP vllm:iteration_tokens_total Histogram of number of tokens per engine_step.
    # TYPE vllm:iteration_tokens_total histogram
    vllm:iteration_tokens_total_sum{model_name="unsloth/Llama-3.2-1B-Instruct"} 0.0
    vllm:iteration_tokens_total_bucket{le="1.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    vllm:iteration_tokens_total_bucket{le="8.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    vllm:iteration_tokens_total_bucket{le="16.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    vllm:iteration_tokens_total_bucket{le="32.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    vllm:iteration_tokens_total_bucket{le="64.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    vllm:iteration_tokens_total_bucket{le="128.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    vllm:iteration_tokens_total_bucket{le="256.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    vllm:iteration_tokens_total_bucket{le="512.0",model_name="unsloth/Llama-3.2-1B-Instruct"} 3.0
    ...
    ```

The following metrics are exposed:

## General Metrics

--8<-- "gen:metrics-general"

## Speculative Decoding Metrics

--8<-- "gen:metrics-spec-decode"

## NIXL KV Connector Metrics

--8<-- "gen:metrics-nixl"

## HiSparse KV Connector Metrics

These metrics are exposed when HiSparse is enabled, through
`hisparse_config.auto_total_host_mem_gib` or an explicit `HiSparseConnector`. The host-pool gauges are reported by the scheduler once per engine
step, for the host pool shared by all tensor-parallel ranks; evictable cached
blocks count as free. With `--kv-cache-metrics`, the
`vllm:hisparse_host_block_*_seconds` histograms sample host-pool block
residency, like the device `vllm:kv_block_*_seconds` histograms, which cover
only the GPU pool.

--8<-- "gen:metrics-hisparse"

## Simple CPU Offload Connector Metrics

These metrics are exposed when the `SimpleCPUOffloadConnector` KV connector
is configured (e.g. `--kv-transfer-config='{"kv_connector":
"SimpleCPUOffloadConnector", "kv_role": "kv_both", "kv_connector_extra_config":
{"kv_offload_backend": "disk", "disk_path": "/mnt/nvme/kv"}}'`). They are
updated once per engine step.

Caveats to keep in mind when interpreting them:

- A "completed" store means the write syscalls returned; it is **not**
  fsync-durable, and the disk backend's file is process-lifetime scratch,
  unlinked at startup and shutdown.
- `save_outcomes_total` classifies eager-mode boundary hand-off stores;
  lazy-mode stores are not classified.
- `used_blocks` counts blocks pinned by in-flight transfers or cache hits;
  warm cached blocks that are evictable are not counted. Use the
  `capacity_blocks` label of `simple_kv_offload_info` as the denominator.
- Counters and gauges are quantized to engine steps. They are reported by the
  scheduler process and reflect engine-wide logical block counts, not values
  pooled from individual tensor-parallel workers.

--8<-- "gen:metrics-simple-kv-offload"

## Offloading Connector Metrics

The `OffloadingConnector` metrics (`vllm:kv_offload_*`) are described in the KV
offloading guide:

- [transfers and lookups](../features/kv_offloading_usage.md#transfer-and-lookup-metrics)
- [CPU tier occupancy](../features/kv_offloading_usage.md#cpu-cache-occupancy-metrics)
- [CPU chunk evictions](../features/kv_offloading_usage.md#cpu-chunk-eviction-metrics)
- [KV hint actions](../features/kv_offloading_usage.md#kv-hint-action-metrics) and [keys](../features/kv_offloading_usage.md#kv-hint-key-metrics)
- [tiering](../features/kv_offloading_usage.md#tiering-metrics)
- [readiness](../features/kv_offloading_usage.md#readiness-metrics)
- [configuration](../features/kv_offloading_usage.md#info-metric-labels)

## Model Flops Utilization (MFU) Performance Metrics

These metrics are available via `--enable-mfu-metrics`:

--8<-- "gen:metrics-mfu"

## Custom Histogram Buckets

The core engine histograms ship with default bucket boundaries tuned for
typical serving workloads. The `--custom-histogram-buckets` option replaces
the boundaries of one or more *bucket families* — exactly the histograms
listed in the table below — with your own list; histograms owned by other
subsystems (for example, the NIXL connector metrics) are not affected. Use it,
for example, to track sub-300ms latency SLOs with the request-phase
histograms, whose smallest default boundary is 0.3s:

```bash
vllm serve Qwen/Qwen3-0.6B \
    --custom-histogram-buckets '{"request_latency": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0, 30.0]}'
```

Each family key overrides a group of related histograms:

| Family key | Histograms |
| --- | --- |
| `request_latency` | `vllm:e2e_request_latency_seconds`, `vllm:request_queue_time_seconds`, `vllm:request_inference_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds` |
| `time_to_first_token` | `vllm:time_to_first_token_seconds` |
| `inter_token_latency` | `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds` |
| `iteration_tokens` | `vllm:iteration_tokens_total`, `vllm:cudagraph_step_tokens` |
| `request_params_n` | `vllm:request_params_n` |
| `request_num_preemptions` | `vllm:request_num_preemptions` |
| `request_tokens` | `vllm:request_prompt_tokens`, `vllm:request_generation_tokens`, `vllm:request_max_num_generation_tokens`, `vllm:request_params_max_tokens`, `vllm:request_prefill_kv_computed_tokens` |
| `kv_cache_residency` | `vllm:kv_block_lifetime_seconds`, `vllm:kv_block_idle_before_evict_seconds`, `vllm:kv_block_reuse_gap_seconds` |

Bucket values must be positive, finite, and strictly increasing; unknown
family keys are rejected at startup. Families you do not list keep their
default boundaries. The `request_tokens` defaults normally scale with
`--max-model-len`; an override replaces that computed list. The
`kv_cache_residency` family only takes effect when `--kv-cache-metrics` is
enabled.

!!! warning "Bucket cardinality"
    Every bucket boundary creates one extra time series per metric and per
    label combination (model and engine index, multiplied under data-parallel
    deployments). Long bucket lists inflate Prometheus storage, scrape sizes,
    and query costs. Keep custom lists short, and only override the families
    you actively monitor.

## Metrics availability

In the Python frontend, `/metrics` is always served, including when stat
logging is disabled. With `--disable-log-stats` (and no custom stat logger) no
`PrometheusStatLogger` is built, so the core engine statistics it registers
(request/queue/token metrics, `vllm:cache_config_info`, ...) are never
registered. On a default server the response still answers `200` with the
process/Python collectors and the HTTP duration histograms, but the `vllm:*`
surface is empty, which is indistinguishable from an idle server.

`vllm:build_info` closes that gap: it is registered by the metrics endpoint
itself and is therefore always exposed (at minimum):

```console
$ curl -s http://0.0.0.0:8000/metrics | grep '^vllm:build_info'
vllm:build_info{version="<vllm version>"} 1.0
```

The `version` label carries the server's `vllm.__version__`. A `vllm:*` set
containing only `vllm:build_info` therefore means stat logging is disabled, not
that the engine is idle: `vllm:cache_config_info` is registered by
`PrometheusStatLogger` when the server starts. Other frontend-owned families can
appear without stat logging (for example
`vllm:request_render_duration_seconds`, recorded for each rendered request), so
key on `vllm:cache_config_info` rather than counting families. For a per-target
alert:

```promql
# vLLM targets that serve metrics but collect no engine stats.
vllm:build_info unless on (job, instance) vllm:cache_config_info
```

`unless on (job, instance)` drops the targets that also expose
`vllm:cache_config_info`, so a mixed fleet reports only the targets that
disabled stat logging. It relies on both families being scraped from the same
target with the same `job` and `instance` labels (the defaults); adjust the
`on (...)` labels if your scrape configuration rewrites them.
`absent(vllm:cache_config_info)` is evaluated across the whole scrape and cannot
identify individual targets.

!!! note
    The Rust frontend serves `/metrics` from its own registry, which does not
    expose `vllm:build_info` yet; the guarantee above applies to the Python
    frontend.

## Deprecation Policy

Note: when metrics are deprecated in version `X.Y`, they are hidden in version `X.Y+1`
but can be re-enabled using the `--show-hidden-metrics-for-version=X.Y` escape hatch,
and are then removed in version `X.Y+2`.

Currently deprecated:

- `vllm:kv_offload_tiering_lookup_sync_delay_seconds` (tiered KV offloading),
  deprecated in v0.36.0. For the mean blocking lookup time per key, divide
  `vllm:kv_offload_tiering_lookup_sync_time_seconds` by
  `vllm:kv_offload_tiering_lookup_keys_queried`, both labeled by tier.
- `vllm:kv_offload_tiering_promotion_allocation_failures` (tiered KV offloading),
  deprecated in v0.37.0. It misses the promotions that are refused before they
  start. `vllm:kv_offload_tiering_promotion_failed_requests` with `reason="no_space"`
  counts each request without space once.
