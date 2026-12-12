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

### Skipping the draft sync forward at `K=0` (`skip_draft_when_k0`)

By default, even on steps where the dynamic schedule resolves `K=0`, vLLM still runs a draft-model forward pass to keep the drafter's KV state in sync for a later `K>0` resume. For single-module `mtp` and `dflash` drafters, you can opt in to skipping that sync forward on decode-only `K=0` steps by setting `"skip_draft_when_k0": true` in `--speculative-config` (default `false`):

```bash
--speculative-config '{
    "method": "mtp",
    "num_speculative_tokens": 2,
    "num_speculative_tokens_per_batch_size": [
      [1, 2, 2],
      [3, 16, 0]
    ],
    "skip_draft_when_k0": true
  }'
```

Steps that schedule prompt tokens are never skipped (the drafter still stores its KV for the prompt). Under data parallelism, the skip is suppressed if any rank schedules prompt tokens. The option is intended for use with a dynamic schedule; without one, a static K reaches the skip only on scheduler-resolved `K=0` steps, such as terminal decode steps. Full-attention EAGLE-family drafters (`eagle`, `eagle3`) and unvalidated methods (`dspark`, multi-module MTP, Gemma 4 MTP) are refused, as are the prefill/decode-disaggregation modes `prefill_skip_draft_verification` and `prefill_context_kv_only`. Skipped steps leave the drafter's state unsynced, so resume acceptance after a `K=0` phase is checkpoint-dependent and must be validated.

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
* Not compatible with data parallelism (`--data-parallel-size > 1`) for MoE models. Their DP ranks step together, but each schedules independently, so ranks can pick different K values, causing DP collective divergence and deadlocks. For MoE models with DP, vLLM automatically disables `num_speculative_tokens_per_batch_size` and falls back to the static `num_speculative_tokens` value. Dense models run each DP rank as an independent engine, so each rank uses its own schedule.
