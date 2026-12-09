# Per-Request Metrics

vLLM can return per-request timing metrics directly in API responses.
This is useful for billing, SLA monitoring, and latency analysis at the
individual request level, as a complement to the server-aggregated Prometheus
metrics exposed at `/metrics`.

## Enabling

Start the server with `--enable-per-request-metrics`:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --enable-per-request-metrics
```

When this flag is set, supported API responses include metrics for each
attributable request.

!!! note
    At high concurrency, enabling per-request metrics computation may introduce
    non-negligible CPU overhead. Benchmark your specific workload to evaluate the
    impact before enabling in production.

## Response Format

When per-request metrics are enabled, the response includes a `metrics` object:

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "choices": [ ... ],
  "usage": {
    "prompt_tokens": 42,
    "completion_tokens": 128,
    "total_tokens": 170
  },
  "metrics": {
    "time_to_first_token_ms": 85.2,
    "time_to_first_content_token_ms": null,
    "generation_time_ms": 1240.5,
    "queue_time_ms": 12.3,
    "mean_itl_ms": 9.1,
    "tokens_per_second": 103.2
  }
}
```

| Field | Description |
| --- | --- |
| `time_to_first_token_ms` | Time from when the request was scheduled until the first output token was generated (TTFT). |
| `time_to_first_content_token_ms` | Streaming only: time from request scheduling to the engine output batch that first produces non-empty text content, excluding reasoning and tool-call output. It equals `time_to_first_token_ms` when the first output batch produces text. Non-streaming requests return `null`; otherwise, the value is unset when no text content is produced. |
| `generation_time_ms` | Decode time: time from the first output token to the last output token. Excludes both queue wait and prefill/TTFT. |
| `queue_time_ms` | Time the request spent waiting in the scheduler queue before processing began. |
| `mean_itl_ms` | Mean inter-token latency (average time between successive output tokens) during the decode phase. `null` for single-token responses. |
| `tokens_per_second` | Overall output token throughput: all generated tokens over the inference interval (scheduling to last output token). Unlike `generation_time_ms`, this includes the prefill phase, so it reflects end-to-end generation speed rather than pure decode speed. |

All fields are `null` if the underlying timing data is not available for that
request.

### Reasoning Models

For streaming requests with a response parser, the first generated token may be
reasoning output rather than text content. In that case,
`time_to_first_content_token_ms` can be greater than
`time_to_first_token_ms`.

For example, start Qwen3 with its reasoning parser:

```bash
vllm serve Qwen/Qwen3-0.6B \
  --reasoning-parser qwen3 \
  --enable-per-request-metrics
```

With `stream=True` and `stream_options={"include_usage": True}`, the final usage
chunk's metrics may look like:

```json
{
  "metrics": {
    "time_to_first_token_ms": 108.2,
    "time_to_first_content_token_ms": 268.2
  }
}
```

Here, the model began generating output after 108.2 ms, while text content
started after 268.2 ms. This measures the first text content, not the final
answer across a multi-turn tool workflow.

!!! note
    Timing metrics describe a single generation stream, so they are only
    returned when the request maps to exactly one. They are suppressed (the
    `metrics` object is `null`) for requests with `n > 1`, because the
    underlying timing data reflects only one of the `n` sequences and cannot be
    accurately attributed to the request as a whole. Token usage
    (`prompt_tokens`, `completion_tokens`) remains accurate in these cases.
    Per-request metrics also require server-side statistics logging, which is
    on by default. vLLM rejects `--enable-per-request-metrics` when
    `--disable-log-stats` is also set.

## Example Request

=== "Non-streaming"

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="token")

    response = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
    )

    print(response.usage)
    print(response.model_extra.get("metrics"))
    ```

=== "Streaming"

    In streaming responses, metrics are attached to the final usage chunk (the
    chunk sent after all content chunks). That chunk is only emitted when usage
    reporting is enabled with `stream_options.include_usage: true` or forced
    server-side with `--enable-force-include-usage`. Without forced usage, a
    streaming client must set `stream_options.include_usage: true` to receive
    metrics.

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="token")

    stream = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        stream=True,
        stream_options={"include_usage": True},
    )

    for chunk in stream:
        if chunk.usage:
            print("Usage:", chunk.usage)
            print("Metrics:", chunk.model_extra.get("metrics"))
    ```

## Completions API

Per-request metrics are also available on the `/v1/completions` endpoint using
the same `metrics` response field. As with `n > 1`, metrics are omitted for
requests with multiple prompts, because the timing data cannot be attributed to
a single prompt's generation.

## Responses API

Per-request metrics are available on the `/v1/responses` endpoint using the
common `metrics` object described above. Non-streaming responses include it at
the top level. Streaming responses include it in the final response carried by
the `response.completed` or `response.incomplete` event; intermediate events do
not include metrics.

Metrics are omitted for Responses requests that perform multiple
model-generation turns, such as built-in tool-call workflows, because the
response retains timing data for only one generation turn while token usage is
accumulated across all turns.

## Relationship to Prometheus Metrics

The `metrics` response field provides per-request values for a single request.
The `/metrics` Prometheus endpoint exposes server-level histograms (e.g.
`vllm:time_to_first_token_seconds`) that aggregate across all requests.

## Speculative Decoding Acceptance

When speculative decoding is enabled, per-request acceptance metrics
(mean acceptance length and the accepted-draft-length distribution) can be
returned via `--per-request-spec-decode-metrics`. They share this `metrics`
object as `metrics.speculative_decoding`, and — like the timing fields — are
reported only for single-sequence (`n == 1`) requests. See
[Per-Request Acceptance Metrics](speculative_decoding/acceptance_metrics.md).

## Per-Request Trace (Rust Frontend)

When the server is started with `--enable-per-request-metrics`, the Rust
frontend also supports opt-in per-request tracing on `/v1/chat/completions` and
`/v1/completions` via `X-Vllm-Trace: 1` (or `true`). An optional W3C
`traceparent` header correlates `trace_id` in the response but never enables
tracing on its own.

Requests that do not send `X-Vllm-Trace: 1`/`true` (or when the server flag is
disabled) omit `trace` completely. Like `metrics`, `trace` is emitted only for
single-sequence (`n == 1`, single-prompt) requests. In streaming responses,
`trace` is attached to the final chunk (the usage chunk when `include_usage` is
enabled, or the finish-reason chunk otherwise).

```json
{
  "trace": {
    "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
    "engine": 0,
    "latency_ms": {
      "frontend": 3.24,
      "queue": 0.02,
      "prefill": 74.22,
      "decode": 302.39,
      "ttft": 78.14,
      "e2e": 380.66
    },
    "prefill": {
      "prompt_tokens": 15,
      "computed_tokens": 15,
      "prefix_hit_tokens": 0,
      "cache_write_tokens": 0
    },
    "decode": {
      "output_tokens": 16,
      "itl_avg_ms": 20.16,
      "itl_p95_ms": 21.17,
      "itl_max_ms": 21.17
    },
    "preemptions": 0
  }
}
```

`trace_id` is included only when a valid W3C `traceparent` header is supplied.
Prefill cache-breakdown fields (`computed_tokens`, `prefix_hit_tokens`,
`external_hit_tokens`, `cache_write_tokens`) require
`--enable-prompt-tokens-details`; otherwise `prefill` reports only
`prompt_tokens`. `external_hit_tokens` is omitted when zero, and `decode.itl_*`
fields are omitted for single-token outputs.
