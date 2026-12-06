# Decode starvation under long prefills — Swift-1.5-27B prod (2026-12-06)

## Trigger

open-webui (`machine-myia-ai-01`, 2026-12-06 12:28Z and 12:35Z) measured tutor latencies of 15-44 s instead of 6-10 s. Its reading of the engine log was that decode collapses to 0.2-3.9 tok/s while prompts of ~70 k tokens are prefilled. The in-stack watchdog stayed `OK health=200 decode=200` the whole time.

## Measurement

`stall_measure.py` reads the engine's 10 s logger lines from `docker logs --tail 5000 myia_vllm-medium-swift15-27b`, which is the whole live segment.

- Window: 2026-12-06 12:11:20Z → 15:33:54Z.
- 1,127 samples, 1,121 of them with at least one request running.

| | value |
|---|---|
| samples with decode < 5 tok/s and ≥ 1 running | **182 / 1,121 = 16.2 %** |
| … while a chunked prefill is in flight (KV +≥ 0.5 % in 10 s, or a completion burst ≥ 1 k tok/s) | **142 (78 %)** |
| … while a KV load from the offload tier is deferred (`Deferred > 0`) | 39 (21 %) |
| … neither | 1 |
| longest stall run | ~140 s, from 14:47:33Z |
| decode tok/s per stream while a prefill is in flight (n = 394) | p25 **0.20** · median 14.25 · p75 31.30 |
| peak GPU KV usage | 99.8 % of 793,516 tokens |

## Reading trap: when the logger counts prompt tokens

`Avg prompt throughput` adds a request's prompt tokens when its prefill **completes**, not while the prefill is being computed.

- A 90 k-token chunked prefill therefore shows as 0 tok/s for ~40 s, then as one burst. Example from 14:48Z: 9,166.9 tok/s in a single sample, i.e. ~91.7 k tokens.
- Bucketing stalls by the same sample's prompt throughput puts 168 of the 182 stalls under "no prefill". That reading is wrong.
- The reliable signal is the slope of `GPU KV cache usage`. In the 14:47→14:49Z run it climbs 51.7 → 55.1 → 56.2 → 58.0 → 59.7 % while decode sits at 0.4 tok/s with 3 requests running.

## Mechanism

With chunked prefill, each engine step packs the running decodes and up to `max_num_batched_tokens` (8,192) prefill tokens.

- At deep context a full 8,192-token chunk takes seconds. The measured median KV growth during an in-flight prefill is ~2 k tok/s, which puts one step at ~4 s.
- Each co-running decode gains one token per step, so it drops to 0.2-0.4 tok/s.
- When the in-flight prefill is still shallow, steps are short and decode holds 14-31 tok/s per stream. This is why the distribution is bimodal.

## Lever, not applied

`--long-prefill-token-threshold N` is present in the served image (`vllm-openai-v0340-fsadmit:v1`). Read in the image:

- In `v1/core/sched/scheduler.py`, it caps the tokens scheduled per step for **one** prefilling request.
- It is not applied when that request is the only one eligible.
- It is listed in `SchedulerConfig`'s `ignored_factors` for the compile hash, so changing it means a warm reboot that keeps the compile-cache volume.

Proposal: set it to 2048 and keep batch 8192. The expected effect is roughly 4× shorter steps while a long prefill shares the engine. **That effect is a supposition, not a measurement.**

Known limits:

- Several long prefills in flight at once can still fill a step's 8,192 tokens, at most 4 × 2048.
- A long prompt that shares the engine finishes later.
- The 4096 → 8192 batch raise of 2026-10-08 gained +35 % aggregate at N=32 (`swift15_batch8192_seqs48/NOTES.md`), so the post-change measurement must check that aggregate does not drop.

Prod is changed only on a user GO, registered as Q90 on `global` (2026-12-06 15:50Z). Re-run this script on the same 3 h grid after the change. Remove the flag if aggregate decode drops.

## Applied (user GO on Q90, 2026-12-06 18:11Z)

Profile `medium-swift15-27b-fstier.yml`: `--long-prefill-token-threshold ${LONG_PREFILL_THRESHOLD_SWIFT15:-2048}`. Rollback: `LONG_PREFILL_THRESHOLD_SWIFT15=0` and recreate the engine.

Baseline before the change, measured on the same grid (`stall_measure.py`, 5,000 engine log lines, 15:11→18:12Z):

| Metric | Value |
|---|---|
| Samples with running decodes | 506 |
| Starved samples (< 5 tok/s per stream) | **138 = 27.3 %** |
| … during an in-flight prefill | 86 |
| … during a deferred KV load | 44 |
| … neither | 8 |
| Longest starved run | ~80 s |
| Per-stream decode during a prefill (p25 / median / p75) | 0.20 / 6.46 / 23.47 tok/s |
| Max GPU KV usage | 99.8 % |

Correction to the estimate above. On this hybrid model, `scheduler.py` aligns chunk ends to the mamba `block_size` (1,472 tokens here). An uncapped prefill chunk is therefore 7,360 tokens (5 blocks within 8,192), and a capped one is 1,472, not 2,048. Steps during a long prefill should be about **5× shorter**, not 4×. This is still a supposition until the post-change measurement.

## Out of scope here

- The 21 % of stalls under `Deferred > 0` (async KV loads from the RAM/fs tier). `max_num_inflight_kv_loads` bounds those loads; it is not measured here.
- The watchdog does not see these stalls, because its decode probe still answers. po-2028's guard (2026-12-06 13:27Z) adds one real generation per cycle as a latency series. That idea is noted for our watchdog and not done.
