# Adaptive Verification

Speculative decoding buys fewer decode steps with more compute. At batch size 1 that is a good trade: the GPU is memory-bound with spare compute, so the extra draft tokens are close to free. At batch size 256 it is a much more delicate one. Draft tokens now compete with real tokens for the same compute, and every rejected token is compute wasted; with enough of them, throughput drops.

That matters because per-position acceptance decays fast. While the GPU is memory-bound that slot is effectively free and worth the gamble; once it saturates the gamble has a real throughput cost. The crossover moves with load and with workload-dependent acceptance rates, so no static `num_speculative_tokens` is right across concurrencies.

Adaptive verification decides per step how much of the draft to verify instead. Every (request, position) draft slot is scored by its *survival probability*, the running product of that request's per-position acceptance estimates, and the highest-scoring slots are admitted until a global budget is spent. Slots compete across requests: position 5 of a confident request can outrank position 1 of a doubtful one, so one request keeps its full block while another could be trimmed after a token or two.

The budget itself comes from a cost model profiled at startup. It splits a step's cost into a part that grows with the step's token count and a part that grows with the KV cache the step reads, then picks the token count that maximizes expected accepted tokens per second. A request's KV is read once per step whatever its draft budget, so on long contexts extra drafts cost relatively little.

The practical effect is that one configuration holds up across the whole load range, which removes most of the need to tune `num_speculative_tokens` per deployment.

## Support

Adaptive verification is supported for model-based drafters (EAGLE, MTP, DFlash, DSpark, etc.) and for [suffix decoding](suffix.md#adaptive-verification). The per-position acceptance estimates come from one of three sources:

- **Confidence head**: DSpark checkpoints that ship a trained confidence head use its predictions directly. Set `use_confidence_head: false` to use the online acceptance estimator instead.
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
- Not supported with LoRA (the per-token LoRA mapping is built from CPU-side boundaries) or pipeline parallelism (cost curves and confidences exist only on the last rank).
- Without a confidence head, `use_local_argmax_reduction` is rejected. The estimator needs the full draft logits, which local argmax reduction never materializes.

## Tuning the cost profile

At startup, each step size is timed on the fewest requests that carry its tokens, at two synthetic KV contexts: `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` (8192 tokens by default) and one eighth of it. The difference between the two gives the cost per KV token read, and each served step is charged for the KV its requests actually read. Deployments serving contexts far beyond the default may want to raise it, so the KV cost is measured on reads of a similar size (this matters less for sparse attention models like DeepSeek-v4, since the cheap indexer is the main cost that scales with context length).

```bash
export VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=131072
```

The KV cost is one linear term over all KV tokens, so it is an approximation for models whose KV read stops growing with context, such as sliding-window attention, or that read KV only in some layers, such as hybrid attention/state-space models.

### Profiling repetitions

By default, vLLM times each token size five times at each of the two context
lengths. To shorten startup for a smoke test or a simulator, set a positive
integer before starting the engine. For example, to run one sample per size
and context, set the following environment variable.

```bash
export VLLM_ADAPTIVE_VERIFICATION_PROFILE_REPLAYS=1
```

This keeps both context lengths and all token sizes. Fewer samples make the
cost estimates more sensitive to timing noise and can change how many drafts
vLLM verifies. Use the same value on every worker. The profiling log reports
elapsed time, the sample count, distinct FULL and non-FULL token sizes,
requested context lengths, and repetitions per size and context. Actual
context lengths may be shorter if the model length limits them.
