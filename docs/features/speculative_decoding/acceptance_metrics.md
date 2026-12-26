# Per-Request Acceptance Metrics

When speculative decoding is enabled, vLLM can report per-request acceptance
metrics in the response, under `metrics.speculative_decoding`. This lets a
client compute the mean acceptance length and the accepted-draft-length
distribution for an individual request, as a complement to the server-aggregated
spec-decode metrics exposed at `/metrics`.

!!! warning "Experimental"
    `metrics.speculative_decoding` is experimental and its shape may change in a
    future release. Pin to a vLLM version if you depend on it.

## Enabling

Start the server with `--per-request-spec-decode-metrics` set to `summary`,
`detailed`, or `replay` (default `none`):

```bash
vllm serve <target-model> \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_min": 1, "prompt_lookup_max": 3}' \
  --per-request-spec-decode-metrics summary
```

| Level | Behavior |
| --- | --- |
| `none` (default) | No collection; responses are unchanged. |
| `summary` | Acceptance metrics per request. |
| `detailed` | `summary` plus ordered per-step arrays. |
| `replay` | `detailed` plus absolute anchors and full draft token IDs. |

Collection is gated at the source: with `none`, nothing is accumulated.

## Response Format

Acceptance metrics share the top-level `metrics` object with the timing
[per-request metrics](../per_request_metrics.md) — `metrics.speculative_decoding`
sits alongside the timing fields. Like timing, they describe a single generation
stream, so they are reported only for single-sequence requests and are `null`
for `n > 1`.

A `summary` response's `metrics` looks like:

```json
{
  "choices": [ ... ],
  "usage": { ... },
  "metrics": {
    "speculative_decoding": {
      "mean_acceptance_length": 1.2325581395348837,
      "draft_acceptance_rate": 0.07751937984496124,
      "acceptance_histogram": [39, 1, 0, 3],
      "num_spec_steps": 43,
      "num_accepted_draft_tokens": 10,
      "num_draft_tokens": 129,
      "num_spec_tokens": 3,
      "num_verified_draft_tokens": 97
    }
  }
}
```

| Field | Description |
| --- | --- |
| `mean_acceptance_length` | Mean tokens emitted per verification step, including the bonus token: `1 + num_accepted_draft_tokens / num_spec_steps`. Ranges from `1.0` (nothing accepted) to `num_spec_tokens + 1`. |
| `draft_acceptance_rate` | Fraction of proposed draft tokens accepted: `num_accepted_draft_tokens / num_draft_tokens`. |
| `acceptance_histogram` | Dense list of length `num_spec_tokens + 1`; index `j` is the number of steps that accepted exactly `j` draft tokens. Excludes the always-accepted bonus token. |
| `num_spec_steps` | Number of verification steps for this request (the sum of the histogram). |
| `num_accepted_draft_tokens` | Total accepted draft tokens, excluding bonus tokens. |
| `num_draft_tokens` | Total draft tokens proposed by the draft model. Includes tokens rejected by structured-output grammars or skipped by adaptive verification. |
| `num_spec_tokens` | Configured `num_speculative_tokens` (`k`), i.e. the maximum draft length per step. |
| `num_verified_draft_tokens` | Total draft tokens the target model ran a forward pass on, excluding bonus tokens. Smaller than `num_draft_tokens` when adaptive verification skips draft tokens, or when synchronous scheduling drops grammar-invalid draft tokens before the forward pass. |

The counts always satisfy `num_draft_tokens >= num_verified_draft_tokens >= num_accepted_draft_tokens`, both in total and at each step.

With `detailed`, ordered arrays are added, one entry per verification step:

| Field | Description |
| --- | --- |
| `per_step_accepted` | Accepted draft count at each step. |
| `per_step_drafted` | Proposed draft count at each step. Records the effective proposal length per step, so variable-length drafting (e.g. adaptive speculation) is represented without a schema change. |
| `per_step_verified` | Verified draft count at each step. |

`metrics.speculative_decoding` is present whenever `--per-request-spec-decode-metrics`
is enabled, speculative decoding is active, and `n == 1` (with an
all-zero histogram if the request drafted nothing). It is `null` otherwise.

## Anchor replay

Use `replay` only on trusted autoregressive MRV2 endpoints. It exposes rejected
tokens and transfers up to one extra draft block per verification step. Offline,
set `LLM(..., per_request_spec_decode_metrics="replay")` and read
`result.outputs[0].spec_decode_metrics.to_dict()`.

For step `i`, `per_step_anchor[i]` indexes the last committed token in the
prompt plus generated IDs (zero-based). Score the full branch with
`trajectory[:anchor + 1] + per_step_draft_token_ids[i]` using original IDs.
The proposal excludes padding, corrections and bonus tokens. For example,
if two tokens of `[11, 12, 13, 14]` were accepted and three verified, `13`
was rejected and `14` was unverified. Counts precede stop or length truncation.

## Streaming

In streaming responses, `metrics` (including `speculative_decoding`) rides the
final usage chunk, which is only emitted when usage reporting is enabled — set
`stream_options.include_usage: true` or start the server with
`--enable-force-include-usage`.

## Relationship to Prometheus metrics

The per-request fields are the individual-request counterpart of the
server-aggregated spec-decode counters at `/metrics`. Summed across the
single-sequence requests that report them, they reconcile with the aggregate
counters (which also count `n > 1` requests, so the totals match only for
all-`n == 1` workloads):

| Per-request field (summed) | Prometheus counter |
| --- | --- |
| `num_spec_steps` | `vllm:spec_decode_num_drafts_total` |
| `num_draft_tokens` | `vllm:spec_decode_num_draft_tokens_total` |
| `num_accepted_draft_tokens` | `vllm:spec_decode_num_accepted_tokens_total` |
| `num_verified_draft_tokens` | `vllm:spec_decode_num_verified_tokens_total` |

The per-position counters `vllm:spec_decode_num_accepted_tokens_per_pos_total`
and `vllm:spec_decode_num_draft_tokens_per_pos_total` (label `position`) give
the per-position acceptance rate, accepted over drafted at each position. A
draft shorter than `num_speculative_tokens` (for example under dynamic
speculative decoding) does not count toward the positions it did not reach, so divide by the per-position draft counter rather than by
`vllm:spec_decode_num_drafts_total`.
