# Speculative Decoding

This document shows how to use [Speculative Decoding](https://arxiv.org/pdf/2302.01318) with vLLM to reduce inter-token latency under medium-to-low QPS (queries per second), memory-bound workloads.

To train your own draft models for optimized speculative decoding, see [vllm-project/speculators](speculators.md) for seamless training and integration with vLLM.

## vLLM Speculation Methods

vLLM supports a variety of methods of speculative decoding. Model-based methods such as EAGLE, MTP and draft models provide the best latency reduction, while simpler methods such as n-gram and suffix decoding provide modest speedups without increasing workload during peak traffic.

- [EAGLE](eagle.md)
- [LiLiCorr](lilicorr.md)
- [DSpine](#dspine)
- [DSpine2](#dspine2)
- [Multi-Token Prediction (MTP)](mtp.md)
- [DFly](dfly.md)
- [Single- and Double-Forward Drafting](single_forward.md)
- [Hierarchical LM Head (Experimental)](hierarchical_lm_head.md)
- [Draft Model](draft_model.md)
- [N-Gram](n_gram.md)
- [Suffix Decoding](suffix.md)
- [Hidden State Extraction](extract_hidden_states.md)
- [Custom Speculators (Experimental)](#custom-speculators-experimental)
- [Dynamic Speculative Decoding](dynamic_speculative_decoding.md)
- [Adaptive Verification](adaptive_verification.md)
- [FLy Verification (Lossy)](fly.md)
- [Per-Request Acceptance Metrics](acceptance_metrics.md)

## Method Selection at a Glance

Use this qualitative table as a starting point for method selection. Real gains
depend on your model family, traffic pattern, hardware, and sampling settings.

| Method | Low QPS (latency focused) | High QPS (throughput focused) | Notes |
| --- | --- | --- | --- |
| EAGLE | High gain | Medium to high gain | Strong general-purpose model-based method. |
| MTP | High gain | Medium to high gain | Best when the target model has native MTP support. |
| Draft model | High gain | Medium gain | Needs a separate draft model. |
| N-gram | Low to medium gain | Medium gain | Lightweight and easy to enable. |
| Suffix decoding | Low to medium gain | Medium gain | No extra draft model; matches against prior responses too. |
| Dynamic Speculative Decoding | High gain | Higher than base SD method | Useful for RL or workload with fluctuating QPS |
| Adaptive Verification | High gain | Higher than base SD method | Sizes verification per request from estimated acceptance. |

For reproducible measurements in your environment, use
[`examples/features/speculative_decoding/spec_decode_offline.py`](../../../examples/features/speculative_decoding/spec_decode_offline.py)
or the [benchmark CLI guide](../../benchmarking/cli.md).

## Prefill-only instances

For a hybrid Mamba model, add `"prefill_skip_draft_verification": true` to the
prefill instance's `--speculative-config`. For example, keep
`"method": "mtp", "num_speculative_tokens": 3` on both instances. The prefill
instance maintains the drafter KV needed by decode, schedules a single
remaining prompt token without draft padding, and reserves zero Mamba draft
state blocks per request.

The connector must support different numbers of Mamba state blocks on P and D.
DFlash's `prefill_context_kv_only` can be enabled separately to save drafter memory.

## DSpine

DSpine drafts tokens in parallel with adjacent causal injection and
predecessor-conditioned refinement. DSpine checkpoints use the DFlash serving
path. Checkpoint metadata selects the DSpine model.

```bash
vllm serve Qwen/Qwen3.8-27B \
  --language-model-only \
  --speculative-config '{
    "method": "dflash",
    "model": "tencent/Qwen3.8-27B-DSpine-b16",
    "num_speculative_tokens": 15
  }'
```

Set `num_speculative_tokens` to the checkpoint's block size minus one.

## DSpine2

Use the same `dflash` method as DSpine. The checkpoint architecture selects
the experimental Qwen4 DSpine2 b8 drafter. It reads selected QSA rows and accepted
GDN states from the target. Each round uses one sampled anchor and proposes
seven tokens. The target retains ownership of its caches. Explicitly set
`model` and `num_speculative_tokens` as shown below.

```bash
vllm serve Qwen/Qwen4-35B-A3B \
  --language-model-only --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-async-scheduling --max-num-seqs 1 \
  --speculative-config '{
    "method": "dflash",
    "model": "tencent/Qwen4-35B-A3B-DSpine2-b8",
    "num_speculative_tokens": 7,
    "enable_adaptive_verification": false
  }'
```

Use Model Runner V2, text inputs, BF16 target KV on CUDA and matching target
and draft tensor parallel sizes. Keep pipeline, context and data parallel
sizes at one. Set the request temperature to zero for greedy comparisons.
The target can replay decode graphs while the drafter runs eagerly.
Use `--enforce-eager` to disable target graphs as well.
The drafter reconstructs the target embedding and output
matrices on each tensor parallel rank. Allow approximately 1.9 GiB per rank
for these two matrices when using sharded target weights.

For local DSpine2 serving, use `--enable-prefix-caching` to reuse target
blocks. The scheduler leaves at least three input tokens for GDN history
reconstruction before choosing a cached recurrent state. A block boundary
can require recomputing a longer suffix. Remote KV transfer keeps its own
replay policy.

## DFlash query layouts

DFlash and DFlash2 drafts default to the fill-in layout: the anchor is the
bonus token, followed by one mask query per draft token (`1 + K` queries per
request). Checkpoints whose `dflash_config` (or speculators config) sets
`sample_from_anchor: true` use the anchor-first layout instead: the anchor
query predicts the first draft token, so `K` drafts take `K` queries. vLLM
reads the layout from the checkpoint; no extra flag is needed.
Draft sampling defaults to `greedy`; set `draft_sample_method` to
`probabilistic` for probabilistic proposals.
Set `enable_adaptive_verification` to `true` in the speculative config to
enable [adaptive verification](adaptive_verification.md).

## Custom Speculators (Experimental)

You can plug in your own speculator by registering it as a speculative method
from a [vLLM plugin](../../design/plugin_system.md), and then using it with
`"method": "<name>"`.

A custom speculator consists of:

- The speculator itself: a subclass of
  `vllm.v1.worker.gpu.spec_decode.speculator.BaseSpeculator`, typically of
  `DraftModelSpeculator` (for a speculator that runs its own draft model, which
  the model runner then loads and allocates draft KV cache for) or
  `TargetDependentARSpeculator` (for EAGLE/MTP-style drafting from the target
  model's hidden states). It's constructed with `(vllm_config, device)`.
- Its config: a subclass of
  `vllm.v1.worker.gpu.spec_decode.speculator_config.SpeculatorConfig`, which
  names the speculator class and describes how it behaves (KV lookahead slots,
  whether it needs the target's hidden states, which features it supports,
  ...). It's used in every vLLM process, including those that never build the
  speculator, so its module shouldn't import the speculator. A speculator that
  behaves like a built-in one should subclass that speculator's config (e.g.
  `Eagle3SpeculatorConfig`), which also determines how its draft model is
  configured from `model`.

```python
# my_package/config.py
from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig


class MySpeculatorConfig(Eagle3SpeculatorConfig):
    speculator_class = "my_package.speculator.MySpeculator"
    # Accept options in `speculator_options` (validated in `apply_options`).
    supported_options = frozenset({"speculator_options"})

    @classmethod
    def apply_options(cls, spec):
        options = spec.speculator_options or {}
        if unknown := options.keys() - {"my_option"}:
            raise ValueError(f"Unknown speculator_options: {sorted(unknown)}")


# my_package/__init__.py, registered as a `vllm.general_plugins` entry point
def register():
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    register_speculative_method("my_spec", "my_package.config.MySpeculatorConfig")
```

```bash
vllm serve <target-model> \
  --speculative-config '{
    "method": "my_spec",
    "model": "<draft-model>",
    "num_speculative_tokens": 3,
    "speculator_options": {"my_option": 1}
  }'
```

The speculator reads its options from
`vllm_config.speculative_config.speculator_options`. Once set up,
`speculative_config.custom_method` is the registered name (`"my_spec"`), and
`speculative_config.method` is the built-in method its config is based on
(`"eagle3"`), so vLLM treats it like that built-in speculator.

A speculator that keeps per-request state can override `BaseSpeculator`'s
no-op request hooks, `add_request` and `on_requests_finished`, and `shutdown`.
An override of `shutdown` must call `super().shutdown()`, which releases the
draft model.
A preempted request's slot is freed without a hook, and the request is added
again when it resumes, so keep such state per slot and reset it in
`add_request`.

To draft trees instead of chains, subclass `DraftModelSpeculator`, set
`drafts_trees` on its `SpeculatorConfig`, allocate `spec_tree_parents` in
`__init__` and write it in `propose`: an int32
`[max_num_reqs, num_speculative_tokens + 1]` tensor holding, per
request-state slot, each verify row's parent (`-1` for the root). vLLM then:

- positions each verify row at its depth in the tree; KV slots stay in chain
  order;
- passes the parents, in batch order, to attention as
  `CommonAttentionMetadata.spec_tree_parents`, and refuses to start unless
  every target attention backend, recurrent ones included, sets
  `supports_spec_tree_verify`;
- samples the target at every verify row and, from the root, accepts the
  child whose draft token is its parent's sample. Each request's accepted
  rows are the first `num_sampled` entries of `InputBatch.spec_tree_path`;
- calls the speculator's `commit_spec_tree`, which must move every accepted
  row's KV and recurrent state into chain order before the target's state is
  post-processed (e.g. saved for prefix caching).

Requests with penalties, bad words, a thinking budget or structured outputs
verify their drafts as a chain, since these read each verify row's preceding
rows as its history; `SpecTreeInputs.chain_only` marks their request-state
slots so `propose` can draft chains for them. Startup is refused with
watermarking, adaptive verification, a non-`standard` rejection sampling
method, trace replay, sampling masks, batch-sharded sampling, microbatching,
pipeline or prefill context parallelism, custom logits processors or a
model-specific sampler.

## `--speculative-config` schema

Use `--speculative-config` to pass speculative decoding settings as a JSON
object on the CLI:

```bash
vllm serve <target-model> \
  --speculative-config '{
    "method": "draft_model",
    "model": "<draft-model>",
    "num_speculative_tokens": 5
  }'
```

The same keys are accepted from Python via `LLM(..., speculative_config={...})`.
The tables below highlight common user-facing keys accepted in this JSON
object; they are not an exhaustive schema reference.
For more details, see the generated [engine arguments reference](../../configuration/engine_args.md)
and the API docs for [vllm.config.SpeculativeConfig][].

### Common keys

These keys are commonly used across speculative decoding setups, though some
only apply to model-based methods such as `draft_model`, `mtp`, `eagle3`, and
`dflash`.

| Key | Type | Default | Allowed values / meaning |
| --- | --- | --- | --- |
| `method` | `string` | `None` | Speculation method. Common values include `draft_model`, `ngram`, `suffix`, `mtp`, `eagle3`, and `dflash`. If omitted, vLLM infers the method from the provided configuration when possible. |
| `model` | `string` | `None` | Draft model, EAGLE head, or auxiliary model identifier. For `ngram`, `ngram_gpu`, `suffix`, and `mtp`, this can often be omitted. |
| `num_speculative_tokens` | `integer > 0` | `None` | Number of speculative tokens to propose per step. Required for methods that do not infer it from model metadata. |
| `draft_tensor_parallel_size` | `integer >= 1` | `None` | Draft tensor parallel size. For DSpine, this must match the target. |
| `draft_decode_context_parallel_size` | `integer >= 1` | `None` | Decode context parallel size for the draft model: `1` or the target's `decode_context_parallel_size`. Defaults to the target's, except `dflash`/`dspark` drafts, which default to `1` unless they are full-attention MLA. |
| `draft_enable_eplb` | `boolean` | `true` | Enable EPLB for the draft when target EPLB is enabled. Set to `false` to disable EPLB for the draft. |
| `max_model_len` | `integer >= 1` | `None` | Maximum context length for the draft model. A draft limit below the target's may also lower the engine's `max_model_len`. |
| `parallel_drafting` | `boolean` | `null` | Deprecated and has no effect. `dflash` and `dspark` always draft in parallel, and no other method supports it. |
| `rejection_sample_method` | `string` | `standard` | `standard`, `synthetic`, `block`, or the lossy `fly` verifier. |
| `draft_sample_method` | `string` | `greedy` | `greedy` uses target-only acceptance for random requests; `probabilistic` retains the full draft distribution for probability-ratio acceptance. |
| `draft_temperature_scale` | `float >= 0` | `None` | Scale each request's target temperature for model-based draft proposals: `T_draft = scale * T_target`, with a minimum of `0.01` for positive draft temperatures. Positive scales require `draft_sample_method="probabilistic"`; zero selects greedy drafting. Unset preserves existing behavior. |
| `synthetic_acceptance_rates` | `list[float]` | `None` | Per-position unconditional acceptance rates for `synthetic` rejection sampling. Each entry in `[0, 1]`; length must equal `num_speculative_tokens`; must be non-increasing. |
| `synthetic_acceptance_length` | `float` | `None` | Target mean acceptance length for `synthetic`; in `[1, num_speculative_tokens + 1]`. Mutually exclusive with `synthetic_acceptance_rates`. |
| `fly_window_size` | `integer >= 1` | `min(6, num_speculative_tokens - 1)` | Number of subsequent native acceptance decisions checked by FLy. FLy requires at least two speculative tokens, and the window must be smaller than `num_speculative_tokens`. With `synthetic`, runs FLy's entropy computation without deferring rejections (see [FLy](fly.md#measuring-fly-cost-with-synthetic-acceptance)). |
| `fly_entropy_threshold` | `float >= 0` | `0.3` | Minimum normalized top-k entropy, in `[0, 1]`, required for FLy to defer a native rejection. |
| `fly_entropy_top_k` | `integer >= 1` | `3` | Number of largest processed target scores renormalized for FLy's entropy gate, capped at the vocabulary size. |

For an EPLB-backed MoE draft, set its redundant expert count with
`eplb_config.draft_num_redundant_experts` in addition to configuring
speculative decoding; the count setting is ignored without a speculative MoE
draft. See the
[EPLB deployment guide](../../serving/expert_parallel_deployment.md#multimodel-eplb-with-speculative-decoding).

!!! note
    Gemma 4 assistant checkpoints are handled as Gemma 4 MTP speculators, not
    as generic draft models. Use `"method": "mtp"` with the assistant
    checkpoint in `model`, as shown in the [MTP guide](mtp.md#gemma-4-assistant-models).

    If startup logs show `SpeculativeConfig(method='draft_model', ...)` for a
    Gemma 4 assistant checkpoint, the installed vLLM version does not include
    Gemma 4 MTP support for that path. Upgrade to a version that includes
    Gemma 4 MTP support instead of forcing the assistant checkpoint through
    generic draft-model speculative decoding.

### Method-specific keys

#### N-gram

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `prompt_lookup_max` | `integer >= 1` | `5` if both lookup bounds are omitted; otherwise mirrors `prompt_lookup_min` when omitted | Maximum n-gram window size. |
| `prompt_lookup_min` | `integer >= 1` | `5` if both lookup bounds are omitted; otherwise mirrors `prompt_lookup_max` when omitted | Minimum n-gram window size. |

Example:

```bash
vllm serve <target-model> \
  --speculative-config '{
    "method": "ngram",
    "num_speculative_tokens": 4,
    "prompt_lookup_min": 2,
    "prompt_lookup_max": 5
  }'
```

#### Suffix decoding

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `suffix_decoding_max_tree_depth` | `integer` | `24` | Maximum suffix match length. |
| `suffix_decoding_max_cached_requests` | `integer` | `10000` | Set `0` to disable the cross-request corpus of finished responses. |
| `suffix_decoding_corpus_tokens` | `integer` | `1048576` | Token capacity of the GPU corpus of finished responses. Set `0` to match only within each request. |
| `suffix_decoding_max_spec_factor` | `float` | `1.0` | Deprecated and has no effect. |
| `suffix_decoding_min_token_prob` | `float` | `0.1` | Deprecated and has no effect. |

Example:

```bash
vllm serve <target-model> \
  --speculative-config '{
    "method": "suffix",
    "num_speculative_tokens": 8,
    "suffix_decoding_max_tree_depth": 24,
    "suffix_decoding_corpus_tokens": 1048576
  }'
```

### Notes

To scale probabilistic draft temperatures relative to each request's target
sampling temperature, set `draft_temperature_scale` in the speculative config:

```bash
vllm serve YOUR_MODEL --speculative-config '{
  "method": "mtp",
  "num_speculative_tokens": 3,
  "draft_sample_method": "probabilistic",
  "draft_temperature_scale": 0.5
}'
```

This uses `T_draft = 0.5 * T_target`: target temperatures of `0.75` and `1.0`
produce draft temperatures of `0.375` and `0.5`, respectively. Requests with
different target temperatures can share a batch, and a greedy target (`T=0`)
always gets greedy drafts.

After scaling, positive draft temperatures are clamped to at least `0.01`,
matching regular temperature handling. A zero target temperature or scale still
selects greedy drafting.

The target continues to use each request's sampling parameters. With lossless
verification, changing the draft temperature affects acceptance and performance
while preserving the target output distribution. Verification uses the same
draft temperature as proposal sampling.

An unset scale preserves existing behavior: greedy drafting uses argmax, and
probabilistic drafting inherits the target temperature. A scale of `1` also
inherits the target temperature; `0` selects greedy drafting without allocating
a draft-logits cache. Positive scales require probabilistic drafting. Scaling is
supported by model-based speculators except XPress. Lookup methods such as n-gram
and suffix decoding do not support this option.

Benchmark both acceptance and throughput: retaining draft logits for
probabilistic drafting uses extra memory, and higher acceptance may not offset
its verification cost. The example scale illustrates configuration and is not
a tuned recommendation for every model.

- `--speculative-config` expects a JSON object on the CLI. In YAML config
  files, use a nested mapping instead of an escaped JSON string.
- `tensor_parallel_size` is not a valid key in `speculative_config`. Use
  `draft_tensor_parallel_size` instead.
- Keys such as `temperature` and `top_p` are sampling parameters, not
  `--speculative-config` fields.
- Internal fields such as `target_model_config`, `draft_model_config`,
  `target_parallel_config`, `draft_parallel_config`, and `draft_load_config`
  are populated by vLLM and are not intended to be set by users.

## Speculative Decoding with Pipeline Parallelism

With pipeline parallelism (`pipeline_parallel_size > 1`), the draft model runs as a whole model on the last pipeline stage, as it would at `pipeline_parallel_size=1`. A custom `VLLM_PP_LAYER_PARTITION` applies only to the target model. The last stage also holds the target's input embedding for draft models that share it, so a draft checkpoint without an input embedding of its own works as it does at `pipeline_parallel_size=1`.

## Lossless guarantees of Speculative Decoding

In vLLM, speculative decoding aims to enhance inference efficiency while maintaining accuracy. This section addresses the lossless guarantees of
speculative decoding, breaking down the guarantees into three key areas:

1. **Theoretical Losslessness**
   \- Speculative decoding sampling is theoretically lossless up to the precision limits of hardware numerics. Floating-point errors might
   cause slight variations in output distributions, as discussed
   in [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/pdf/2302.01318)

    !!! warning
        These guarantees apply to the standard rejection sampler. FLy
        deliberately relaxes verification and is not distribution preserving.

2. **Algorithmic Losslessness**
   \- vLLM’s implementation of speculative decoding is algorithmically validated to be lossless. Key validation tests include:

    > - **Rejection Sampler Convergence**: Ensures that samples from vLLM’s rejection sampler align with the target
    >   distribution. [View Test Code](https://github.com/vllm-project/vllm/blob/47b65a550866c7ffbd076ecb74106714838ce7da/tests/samplers/test_rejection_sampler.py#L252)
    > - **Greedy Sampling Equality**: Confirms that greedy sampling with speculative decoding matches greedy sampling
    >   without it. This verifies that vLLM's speculative decoding framework, when integrated with the vLLM forward pass and the vLLM rejection sampler,
    >   provides a lossless guarantee. Almost all of the tests in [tests/spec_decode/e2e](../../../tests/v1/spec_decode)
    >   verify this property using [this assertion implementation](https://github.com/vllm-project/vllm/blob/b67ae00cdbbe1a58ffc8ff170f0c8d79044a684a/tests/spec_decode/e2e/conftest.py#L291)

3. **vLLM Logprob Stability**
   \- vLLM does not currently guarantee stable token log probabilities (logprobs). This can result in different outputs for the
   same request across runs. For more details, see the FAQ section
   titled *Can the output of a prompt vary across runs in vLLM?* in the [FAQs](../../usage/faq.md).

While vLLM strives to ensure losslessness in speculative decoding, variations in generated outputs with and without speculative decoding
can occur due to following factors:

- **Floating-Point Precision**: Differences in hardware numerical precision may lead to slight discrepancies in the output distribution.
- **Batch Size and Numerical Stability**: Changes in batch size may cause variations in logprobs and output probabilities, potentially
  due to non-deterministic behavior in batched operations or numerical instability.

For mitigation strategies, please refer to the FAQ entry *Can the output of a prompt vary across runs in vLLM?* in the [FAQs](../../usage/faq.md).

## Known Feature Incompatibility

1. Pipeline parallelism is not composable with speculative decoding as of `vllm<=0.15.0`
2. Speculative decoding with draft models is not supported in `vllm<=0.10.0`

## Resources for vLLM contributors

- [[vLLM Office Hours #40] Intro to Speculators](https://www.youtube.com/watch?v=2ISAr_JVGLs)
- [A Hacker's Guide to Speculative Decoding in vLLM](https://www.youtube.com/watch?v=9wNAgpX6z_4)
- [What is Lookahead Scheduling in vLLM?](https://docs.google.com/document/d/1Z9TvqzzBPnh5WHcRwjvK2UEeFeq5zMZb5mFE8jR0HCs/edit#heading=h.1fjfb0donq5a)
- [Information on batch expansion](https://docs.google.com/document/d/1T-JaS2T1NRfdP51qzqpyakoCXxSXTtORppiwaj5asxA/edit#heading=h.kk7dq05lc6q8)
- [Dynamic speculative decoding](https://github.com/vllm-project/vllm/issues/4565)
