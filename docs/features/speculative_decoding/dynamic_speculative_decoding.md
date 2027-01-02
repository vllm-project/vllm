# Dynamic Speculative Decoding

## Why is Dynamic SD needed?

SD methods need to verify K tokens for each sequence during decoding. As BS increases, the effective BS becomes BS\*K which increases the compute requirement during verification. When this BS\*K goes beyond a critical BS then SD negatively impacts the decode speed (TPOT). DSD helps by tuning the K to an optimal value such that we continue to reap the benefits from SD.

## Use cases

* Variable concurrency workload using same deployment. K would decrease as concurrency increases.
* During RL rollout where we start off with high BS but then end up with small BS due to very few long tail request which end up generating a lot of tokens stalling the progress of the current rollout. Here K would go up during the end of rollout.

## `--speculative-config` schema

To use Dynamic SD, add `num_speculative_tokens_per_batch_size` to the config of an SD method which is a list of list. Here, an entry is `[start_bs, end_bs, optimal_K]` which means when the concurrency is within range `[start_bs, end_bs]` then `optimal_K` number of draft tokens are used. For e.g.,

```bash
--speculative-config '{
    "method": "eagle",
    "model": "yuhuili/EAGLE-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [
      [1, 64, 3],
      [65, 128, 1],
      [129, 512, 0]
    ]
  }'
```

implies that:

* K=3 will be used when the concurrency is in range [1, 64]
* K=1 will be used when the concurrency is in range [65, 128]
* K=0 will be used when the concurrency is in range [129, 512], i.e., no draft tokens will be produced.

## Online Examples

### Dynamic SD Eagle Drafter

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{
    "method": "eagle",
    "model": "yuhuili/EAGLE-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [
      [1, 64, 3],
      [65, 128, 1],
      [129, 512, 0]
    ]
  }'
```

### Dynamic SD Eagle3 Drafter

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{
    "method": "eagle3",
    "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [
      [1, 16, 5],
      [17, 32, 4],
      [33, 64, 3],
      [65, 128, 1],
      [129, 512, 0]
    ]
  }'

```

## Variable-length decode fallback

With the V2 GPU model runner, set `enable_dynamic_sd_varlen` in the
speculative config to try a FULL decode graph when a batch mixes query
lengths. For example, four requests verifying three drafts each can be
joined by a request with one prompt token left after a prefix cache hit.
The resulting query lengths are `[4, 4, 4, 4, 1]`, even if the next draft
step switches to one draft per request.

```json
{
  "method": "mtp",
  "num_speculative_tokens": 3,
  "num_speculative_tokens_per_batch_size": [[1, 4, 3], [5, 16, 1]],
  "enable_dynamic_sd_varlen": true
}
```

The same option works with DSpark, DFlash, DFly, EAGLE, EAGLE3, n-gram
(`ngram`) and suffix decoding. Keep your method-specific settings and add the schedule
and fallback flag shown above. The fallback only changes target verification
graph selection. It does not change the draft block size.

The option defaults to false.
It requires separate FULL decode graphs and variable-length support across
the target model. When adaptive verification is enabled, its existing
graph selection takes precedence over this fallback. Uniform graphs take
priority. For each query width whose batch limit is below the maximum,
the runner may capture one extra graph per LoRA case. It picks the largest
existing decode token size above the tier capacity and at most one more
request wide. In the example, a 20-token graph can serve the 17-token
batch. If no size fits, the usual fallback applies.

Extra graphs can increase startup time and memory use. Compare with the
option disabled on your workload, especially when new requests rarely
join a running decode batch.

## Limitations

* Tested with Eagle, Eagle-3, and DFlash. Other SD methods may or may not work out of the box
* Not compatible with data parallelism (`--data-parallel-size > 1`) for MoE models. Their DP ranks step together, but each schedules independently, so ranks can pick different K values, causing DP collective divergence and deadlocks. For MoE models with DP, vLLM automatically disables `num_speculative_tokens_per_batch_size` and falls back to the static `num_speculative_tokens` value. Dense models run each DP rank as an independent engine, so each rank uses its own schedule.
