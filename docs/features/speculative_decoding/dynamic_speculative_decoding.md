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

Use `num_speculative_tokens_per_kv_usage` to cap `K` by KV-cache occupancy.
Each entry is `[usage_start, usage_end, optimal_K]`, with occupancy fractions
in `[0.0, 1.0]`. At a shared boundary, the later range applies. In the example
below, 40% occupancy caps `K` at 7 and 70% disables drafting. If you also set
`num_speculative_tokens_per_batch_size`, the scheduler uses `min(k_batch, k_kv)`
at each step.

```bash
--speculative-config '{
    "method": "dflash",
    "model": "<draft_model>",
    "num_speculative_tokens": 15,
    "num_speculative_tokens_per_kv_usage": [
      [0.0, 0.4, 15],
      [0.4, 0.7, 7],
      [0.7, 1.0, 0]
    ]
  }'
```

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

## Limitations

* Tested with Eagle, Eagle-3, and DFlash. Other SD methods may or may not work out of the box
* For MoE models with data parallelism (`--data-parallel-size > 1`), vLLM
  disables both `num_speculative_tokens_per_batch_size` and
  `num_speculative_tokens_per_kv_usage` and uses the static
  `num_speculative_tokens` value. MoE ranks step together but schedule
  independently, so different K values can cause collective operations to
  diverge and deadlock. Dense models run each rank as an independent engine
  with its own schedule.
