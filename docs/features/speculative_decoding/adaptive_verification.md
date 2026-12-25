# Adaptive Verification

Speculative decoding buys fewer decode steps with more compute. At batch size 1 that is a good trade: the GPU is memory-bound with spare compute, so the extra draft tokens are close to free. At batch size 256 it is a much more delicate one. Draft tokens now compete with real tokens for the same compute, and every rejected token is compute wasted; with enough of them, throughput drops.

That matters because per-position acceptance decays fast. While the GPU is memory-bound that slot is effectively free and worth the gamble; once it saturates the gamble has a real throughput cost. The crossover moves with load and with workload-dependent acceptance rates, so no static `num_speculative_tokens` is right across concurrencies.

Adaptive verification decides per step how much of the draft to verify instead. For linear drafts, every `(request, position)` slot is scored by its *survival probability*, the running product of that request's per-position acceptance estimates; for [compact Markov trees](tree_speculation.md#adaptive-tree-verification), each tree node is scored by its calibrated root-to-node path-cumulative survival probability (`IS_CUMULATIVE` mode) so trimmed budgets stay ancestor-closed. The highest-scoring slots are admitted until a global budget is spent, competing across requests so confident requests keep deeper drafts while doubtful ones are trimmed.

The budget itself comes from a 2D cost model profiled at startup and refined online during serving. Startup profiling separates active request count, active tokens within each captured CUDA graph (important for skip-padding MoE), and KV-cache context length (including sliding-window vs. full-attention splits and hybrid state-space models), then picks the token count that maximizes expected accepted tokens per second. Online non-blocking CUDA event timings track live drift between the startup profile and runtime serving.

For drafters whose draft pass can be skipped cleanly (`dflash`, `dspark`), adaptive verification can also bypass drafting altogether (`SKIP`) when verification-only decoding beats any positive draft budget, and automatically wakes up as batch composition or acceptance improves. For compact Markov tree DSpark drafters, the same 2D cost surface jointly selects among `{TREE, CHAIN, SKIP}`, falling back to lightweight ordinary linear chain verification (`CHAIN`) or `SKIP` at high concurrency or steep tree-verification cost regimes while keeping the shared draft backbone and lightweight head subgraphs in `FULL` CUDA graphs. Across `data_parallel_size > 1`, ranks coordinate `{TREE, CHAIN, SKIP}` transitions and bounded calibration probes in the single existing CPU DP metadata all-reduce using global `sum(Y) / max(W)` throughput maximization with hysteresis. Set `VLLM_SPEC_DECODE_MODE` to `""` / `"auto"` (default), `"tree"`, `"chain"`, or `"skip"` to inspect or pin the proposal mode.

The practical effect is that one configuration holds up across the whole load range, which removes most of the need to tune `num_speculative_tokens` per deployment.

## Support

Adaptive verification is supported for model-based drafters (EAGLE, MTP, DFlash, DSpark, etc.), [compact Markov tree speculation](tree_speculation.md#adaptive-tree-verification), and [suffix decoding](suffix.md#adaptive-verification). The per-position acceptance estimates come from one of three sources:

- **Confidence head**: Linear DSpark checkpoints that ship a trained confidence head use its predictions directly. Set `use_confidence_head: false` to use the online acceptance estimator instead. (In dual-mode compact Markov tree speculation, `CHAIN` proposals honor a trained confidence head when present and otherwise fall back to a two-bank online chain estimator, while `TREE` proposals always use the dedicated two-bank online tree acceptance estimator.)
- **Online acceptance estimator**: every other model-based drafter predicts acceptance from its draft logits with a small logistic model, recalibrated during serving against the target's verification results.
- **Suffix acceptance statistics**: suffix decoding has no draft logits, so it estimates acceptance from the observed acceptance rate of past drafts with the same source (own history or corpus), match length and position.

## Usage

It is off by default. Enable it in the speculative config with `enable_adaptive_verification`. For example, with DSpark:

```bash
vllm serve deepseek-ai/DeepSeek-V4-Flash-DSpark \
  --tokenizer-mode deepseek_v4 --trust-remote-code \
  --speculative-config '{
    "method": "dspark",
    "model": "deepseek-ai/DeepSeek-V4-Flash-DSpark",
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
    "enable_adaptive_verification": true
  }'
```

Or with DFlash on MiMo-V2.5-Pro, whose drafter ships in the checkpoint's `dflash/` subdirectory:

```bash
hf download XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash --local-dir MiMo-V2.5-Pro-FP4-DFlash

vllm serve MiMo-V2.5-Pro-FP4-DFlash \
  --tensor-parallel-size 4 --trust-remote-code --max-model-len auto \
  --speculative-config '{
    "method": "dflash",
    "model": "MiMo-V2.5-Pro-FP4-DFlash/dflash",
    "num_speculative_tokens": 8,
    "enable_adaptive_verification": true
  }'
```

Set `enable_adaptive_verification: false` to verify the full block for every request.

## Draft early exit

Adaptive verification limits how many draft tokens are verified, but the drafter still produces all `num_speculative_tokens`. With `draft_early_exit`, an autoregressive drafter (EAGLE, MTP) also stops drafting once the next position is not worth its cost. The decision is made on the GPU, once per step for the whole batch. It is off by default. To use it:

```bash
vllm serve deepseek-ai/DeepSeek-V4-Flash \
...
--speculative-config '{
  "method": "mtp",
  "num_speculative_tokens": 7,
  "enable_adaptive_verification": true,
  "draft_early_exit": true
}'
```

`num_speculative_tokens` is then the maximum draft length. At least one token is always drafted.

To see the effect, check `Mean draft length` in the periodic `SpecDecoding metrics` log line, or query it from `/metrics`:

```promql
rate(vllm:spec_decode_num_draft_tokens_total[1m]) / rate(vllm:spec_decode_num_drafts_total[1m])
```

Compared to adaptive verification alone, expect:

| Metric | Expected change |
| --- | --- |
| Mean draft length | Drops below `num_speculative_tokens` and varies with load and text. |
| Verified / drafted tokens | Rises, because fewer tokens are drafted and then left unverified. |
| Accepted / drafted tokens | Rises, because unlikely tokens are no longer drafted. The drafter itself is not more accurate. |
| Mean acceptance length | Drops slightly, because some skipped tokens would have been accepted. |

See [#63030](https://github.com/vllm-project/vllm/pull/63030) for the limitations.

## Requirements and limitations

- The attention backend must tolerate device-decided query lengths, since the CPU lengths only bound them from above. Backends that plan off the CPU lengths are excluded by the attention selector, and rejected at startup for models that hard-wire their backend.
- Full cudagraphs are required: step costs are profiled from captured graphs, so `--enforce-eager` is rejected at startup.
- Not supported with LoRA (the per-token LoRA mapping is built from CPU-side boundaries), pipeline parallelism (cost curves and confidences exist only on the last rank), prefill context parallelism (PCP), or dual-batch overlap (DBO).
- Cost-driven draft bypassing (`SKIP`) and `{TREE, CHAIN, SKIP}` mode selection are active across both `data_parallel_size == 1` and `data_parallel_size > 1` when the speculator opts in (`dflash`, `dspark`); under `data_parallel_size > 1`, ranks agree on a single proposal mode and optional bounded probe round inside the existing CPU DP metadata all-reduce so all ranks preserve uniform collective schedules.
- Without a confidence head, `use_local_argmax_reduction` is rejected. The estimator needs the full draft logits, which local argmax reduction never materializes.

## Tuning the cost profile

At startup (after the extensible KV cache finishes committing blocks), vLLM probes decode-reachable batch shapes across short and long synthetic KV contexts so the cost surface can separate per-request KV reads from per-token compute and graph padding. For mixed sliding-window and full-attention models, an intermediate anchor at the sliding-window boundary separates the two attention slopes automatically.

`VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` (default `8192`) sets the target long-context anchor (clamped to `max_model_len` and available KV capacity). Deployments serving much longer contexts can raise it so KV bandwidth is measured on larger reads:

```bash
export VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=131072
```

For dual-mode (`{TREE, CHAIN, SKIP}`) or `SKIP`-capable drafters, `VLLM_SPEC_DECODE_MODE` (`""` / `"auto"` (default), `"tree"`, `"chain"`, or `"skip"`) overrides automatic mode selection for benchmarking or ablation. Dual-mode startup profiling also probes matched short- and long-context `CHAIN` anchors so `CostSurface2D` fits an independent ordinary-chain context slope when available.
