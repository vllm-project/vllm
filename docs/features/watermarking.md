# Text watermarking

Text watermarking embeds a statistical signal in generated token choices. A
detector that knows the generation parameters can test for this signal without
access to the model weights.

The design and scope are discussed in
[RFC #53916](https://github.com/vllm-project/vllm/issues/53916).

## Configuration

Enable watermarking by configuring an algorithm and secret key at engine
startup:

```bash
vllm serve MODEL \
  --watermark-config '{"algorithm":"gumbel","key":42}'
```

To keep the key off the command line, read it from a file instead, for example
a mounted Docker or Kubernetes secret:

```bash
vllm serve MODEL \
  --watermark-config '{"algorithm":"gumbel","key_file":"/secrets/watermark_key"}'
```

The file holds the key as a decimal integer; surrounding whitespace is ignored.
vLLM reads it once at startup. Set either `key` or `key_file`, not both.

Watermarking is disabled when `--watermark-config` is omitted. Gumbel-max (see
`gumbel`) is the default algorithm within an enabled `WatermarkConfig`.

The request-level `watermarking` option has two effective states:

- Omitted (`None` in Python) or `true` requests watermarking.
- `false` explicitly opts out unless `enforce` is enabled.

When a request asks for watermarking but the engine or generation mode cannot
apply it, vLLM emits a server-side warning once and runs the request without a
watermark.

Requests can opt out without changing the engine-level algorithm or key:

```python
from vllm import SamplingParams

sampling_params = SamplingParams(watermarking=False)
```

The Python OpenAI-compatible APIs and the Rust chat/completions APIs accept the
same optional `watermarking` request field. The Rust token API accepts it in
`sampling_params`, and the Rust gRPC `GenerateRequest` accepts it directly.
Omitting the field requests watermarking by default.

Deployments that require watermarking can enable `enforce` in `--watermark-config`
to override request-level opt-outs. Enforcement is disabled by default.

`context_width` controls how many prior tokens seed each watermark decision
and defaults to 4. Larger values make the watermark less robust to
edits because an insertion, deletion, or substitution changes more subsequent
contexts. Values above 16 are allowed but emit a warning.

Watermark contexts use generated tokens only. The first `context_width` tokens
use ordinary sampling, independently of context deduplication. Prompt tokens
are not needed for detection.

`allow_target_only_watermarking` defaults to false and only has an effect with
probabilistic speculative drafts. It permits probabilistic drafting with a
watermarking algorithm that does not support it natively, at the cost of
weaker detectability. Greedy drafts, the default, work with every algorithm and
do not need it. See [Speculative decoding](#speculative-decoding).

## Monitoring

When `watermark_config` is set, the Prometheus counter
`vllm:watermark_requests_total` counts finished requests by `status`:

- `watermarked`: watermarking was enabled for the request, including when
  enforcement overrides an opt-out.
- `skipped`: the request asked for the watermark (omitted or `true`) but could
  not use it, such as `temperature=0` Gumbel and trace replay requests. A
  Gumbel engine's beam search request that asks for the watermark runs without
  it and logs a warning. Its beam steps count as `not_watermarked`, not
  `skipped`, when enforcement is off.
- `not_watermarked`: all other finished requests. This includes explicit
  opt-outs, pooling requests, the internal requests of Gumbel beam search and
  unwatermarked beam search (one per beam step), generative scoring and
  language detection, unless enforced.

Each finished request has exactly one status, so the sum over `status` equals
`vllm:request_success_total` on the same instance. Requests that the client
aborts are in neither counter. The counter does not exist without
`watermark_config`. With `n > 1`, each sequence counts once. In a
disaggregated prefill/decode deployment, both instances count a request: sum
over decode instances only. For streaming input, the first input chunk sets
the status.

The status is per request, not per token. A `watermarked` request can contain
tokens without the watermark: accepted draft tokens with
`allow_target_only_watermarking`, tokens whose context repeats
(`deduplicate_contexts`), the first `context_width` generated tokens with
`deduplicate_contexts: "all"`, and tokens that a grammar forces.

## Architecture

`WatermarkConfig` selects an algorithm and PRF. Model Runner V2 constructs the
corresponding `Watermarker`, and `GPUWatermarkSampler` invokes it for the final
stochastic token selection after temperature, min-p, top-k, and top-p are
applied. A watermarker can either select a token directly or transform logits
and delegate to vLLM's random sampler.

Detection is separate from generation. vLLM provides detector primitives for
the reference algorithms. `WatermarkDetector` consumes token IDs, so callers
remain responsible for using the tokenizer and watermark profile that match
generation.

## Interactions with generation features

- Greedy decoding (`temperature=0`) cannot apply a Gumbel watermark. The first
  such request emits a server-side warning; it and subsequent greedy requests
  use ordinary greedy sampling without a watermark. This includes
  transcription, translation, and realtime transcription, which default to
  greedy decoding. Transcription and translation can use a nonzero temperature
  to apply the configured watermark.
- `top_k=1` cannot embed a watermark, even with enforcement and nonzero temperature.
- Beam search cannot apply a noise-based (Gumbel) watermark: the first such
  beam request emits a server-side warning and runs without watermarking.
  Logit-bias watermarking (`sbw`) can watermark beam search, but only when the
  engine starts with `logprobs_mode="processed_logprobs"` (or
  `"processed_logits"`), because beam expansion ranks candidates by the
  returned logprobs. On the raw default the beam request emits a server-side
  warning and runs without watermarking. Each beam step submits the original
  prompt plus the beam-so-far as its prompt; the watermark sampler marks the
  beam-so-far as generated history, so contexts slide over it exactly as in
  ordinary inference and the winning beam detects with the standard detector
  on its generated tokens. This support covers the Python frontend; the Rust
  frontend does not yet apply the watermark to beam search (see Limitations).
- Trace replay replaces the sampled token and therefore cannot apply a
  watermark. The first watermarked trace replay request emits a server-side
  warning and runs without watermarking.
- Parallel sampling (`n > 1`) is supported, but plain Gumbel candidates can be
  identical while their contexts remain identical.
- Structured outputs and tool grammars are applied before watermark sampling.
  Restrictive constraints can reduce the statistical evidence available to a
  detector.
- Automatic language detection and generative scoring use unwatermarked
  auxiliary generations unless enforced. Language-detection tokens are not part
  of the returned transcription, and generative scoring returns scores rather
  than generated text.
- Speculative decoding has additional requirements and partial-watermarking
  modes described in [Speculative decoding](#speculative-decoding).

## Speculative decoding

Watermarking requires speculative decoding to use standard rejection sampling
and a model-based method (`dflash`, `dspark`, `eagle`, `eagle3`, or `mtp`).
Parallel drafting is supported only by `dflash`, including DFlash2
(`DFlash2DraftModel`), and `dspark`. LiLiCorr (`LiLiCorrDraftModel`)
and DSpine (`DSpineDraftModel`) drafters are not supported.

With greedy drafts, which are the default, a draft is accepted only when it
equals the token that non-speculative watermarked decoding would sample. Every
output token is that sample, so the watermark is as strong as without
speculative decoding, for every algorithm. `temperature=0` and non-watermarked
requests use ordinary verification.

With `"draft_sample_method": "probabilistic"`, a watermarking algorithm without
native speculative-decoding support is rejected before model loading. Set
`"allow_target_only_watermarking": true` to allow it: accepted draft tokens are
not watermarked, while target-side rejection recovery and bonus sampling remain
watermarked. The watermark signal is diluted in proportion to the share of
output tokens supplied by accepted drafts; rejected drafts do not dilute it
because their recovery tokens are watermarked.

For `dual_key_gumbel` with probabilistic drafting, `alpha` has no effect. The
speculative protocol selects the key for each token instead.

## Context deduplication

When a token context is repeated, generation can use ordinary sampling for that
occurrence. Reusing the repeated context leads to a bias over the sequence, as
certain token choices would be correlated. Ordinary sampling at these positions
allows for single-sequence non-distortion (see section G.3 of the
[SynthID-Text supplementary materials](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-024-08025-4/MediaObjects/41586_2024_8025_MOESM1_ESM.pdf)).
This also applies to drafter watermarking during speculative decoding.
The detector independently deduplicates contexts so repeated keyed random
vectors are not treated as independent evidence, meaning that context
deduplication at generation time does not reduce the watermarking signal, unless
a user tampers with the output and removes the first occurrence while leaving an
unwatermarked repetition.

`deduplicate_contexts` controls which history is searched for a repeated
context:

- `"none"` disables context deduplication.
- `"single_turn"`, the default, searches the tokens generated for the current
  request. This gives single-turn non-distortion.
- `"all"` also searches the prompt, which extends non-distortion across the
  turns of a conversation. The first `context_width` generated tokens use
  ordinary sampling, and subsequent tokens whose context already occurs in the
  prompt are not watermarked. Previous turns of a session, or a prompt that
  already contains the structure of the answer such as a tool result the model
  extends, may therefore leave little of the answer watermarked. Given the
  impact of `"all"` on both performance (sampling steps must scan over a
  potentially large amount of previous context) and watermarking detectability
  (we may significantly reduce the amount of watermarked tokens), you should
  only use `"all"` when non-distortion across multiple turns is required.

`deduplicate_contexts_max_history` limits the search to the most recent
positions and defaults to 8,192. Each position is compared over the
`context_width` tokens before it, so the window of tokens read is that much
longer. A smaller value reduces scanning cost but only provides the guarantee
within that window. Set it to `null` to search back to the start of the
generation for `"single_turn"`, or of the request for `"all"`; an unbounded
search costs more as the sequence grows. The setting has no effect when
`deduplicate_contexts` is `"none"`. Values below 1,024 emit a warning because a
short window can miss repetition loops whose contexts recur farther apart.

For example, this checks prompt and completion history within the default
8,192-position window:

```bash
vllm serve MODEL \
  --watermark-config \
  '{"algorithm":"gumbel","key":42,"deduplicate_contexts":"all"}'
```

## Algorithms

### Gumbel-max

Gumbel-max derives a deterministic pseudorandom value from the key, prior token
context, and every candidate token, then uses the resulting Gumbel noise for
categorical sampling. See
[Aaronson's original presentation](https://simons.berkeley.edu/sites/default/files/2024-10/LLM24-2%20Slides%20-%20Scott%20Aaronson.pdf).

Gumbel-max requires stochastic sampling. Greedy requests (`temperature=0`)
bypass watermarking and emit a warning once per worker.

### Dual-key Gumbel-max

Dual-key Gumbel-max derives independent keys A and B from one configured master
key. During ordinary generation, each token uses key A with probability
`1 - alpha` and key B with probability `alpha`. The algorithm-specific `alpha`
parameter defaults to 0.1. Detection scores every token against both keys.

With greedy drafts, speculative decoding keeps this per-token selection.

The same two key streams also support probabilistic drafting without changing
its acceptance rate. In this mode, the speculative protocol selects the key
instead of `alpha`: draft tokens use key A, while rejection recovery and bonus
tokens use key B. The ordinary target-to-draft probability-ratio test remains
unchanged, implementing [SynthID-Text Supplementary Algorithm
6](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-024-08025-4/MediaObjects/41586_2024_8025_MOESM1_ESM.pdf).

To use `dual_key_gumbel` with probabilistic drafting:

```bash
vllm serve MODEL \
  --speculative-config \
  '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' \
  --watermark-config '{"algorithm":"dual_key_gumbel","key":42,"alpha":0.1}'
```

### SBW (Stateless Bernoulli Watermarking)

SBW biases the logit of each candidate token by `+delta` if it belongs to a
pseudorandomly chosen green list, then delegates token selection to the normal
sampler. Green-list membership for token `v` at step `t` is determined by a
single Philox 4x32-10 call: `CBRNG(v, seed_t) < gamma`, where `seed_t` is
derived from the recent token context and `gamma` is the green-list fraction.

Because SBW adds a logit bias rather than noise, greedy requests
(`temperature=0`) are watermarked: the bias shifts the argmax toward green
tokens.

Reference: Ceppi & Sanchez, "Flip, Don't Shuffle: Watermarking LLMs at the
Speed of Inference", EMNLP 2026. <https://aclanthology.org/2026.emnlp-main.2124/>

Two seeding schemes are available via `sbw_scheme`:

- `lefthash` (default): additive PRF. One seed per context row, independent
  of the candidate token. It had a narrower range of false-positive rates
  across the tested keys. Default `context_width` is 1, equivalent to SBW-1
  from the paper.
- `selfhash`: anchored minhash PRF. The seed depends on both the context
  tokens and the candidate token, which makes watermarked text more robust
  to substitution attacks - at the price of a per-key false-positive
  lottery (see Limitations). Default `context_width` is 4.

`sbw_gamma` sets the green-list fraction and defaults to 0.5. `sbw_delta`
sets the logit bias for green tokens and defaults to 2.0.

Example configuration:

```bash
vllm serve MODEL \
  --watermark-config '{"algorithm":"sbw","key":42}'
```

SBW does not support speculative decoding; the combination is rejected at
startup.

#### Delta and quality

`sbw_delta` trades detection strength against output quality: the bias
pushes token selection away from the model distribution, and larger
values push harder. The trade is task-dependent and not free even at the
default. Measured on Qwen3-8B English-to-Hindi translation (FLORES
devtest, last 756 sentences, greedy, thinking disabled, up to 512 new
tokens, 8 keys per cell; sentence chrF averaged over keys, stock
baseline 44.63):

| Scheme | `sbw_delta` | Sentence chrF | Keys below stock |
| --- | --- | --- | --- |
| `lefthash` (default) | 1.0 | 44.73 | 2/8 |
| `lefthash` (default) | 2.0 | 44.34 | 7/8 |
| `selfhash` | 1.0 | 44.54 | 5/8 |
| `selfhash` | 2.0 | 43.96 | 8/8 |

Lower delta recovers quality in both schemes, and the default
`lefthash` costs about a third of what `selfhash` costs at the same
delta. Quality loss concentrates on positions where the model is
uncertain - the same positions where the bias can flip the decision,
and therefore where the watermark signal lives. On sharply-peaked,
constrained decoding both effects are small: at delta 2.0 only 2-3% of
the watermarked translations detect at p <= 0.01 (mean z ~ +0.4,
against a 0.6% false-positive rate on stock text), while open-ended
generation embeds the same setting strongly (91-97% detection; see the
calibration notes in Limitations). Evaluate quality and detection on
the served task before choosing a delta.

### SynthID-Text

[SynthID-Text](https://www.nature.com/articles/s41586-024-08025-4) is planned but
not currently implemented.

## Pseudorandom functions

A watermark PRF turns the secret key, token context, and candidate token into
reproducible random values. Generation and detection must produce identical
values across devices and releases. The values should also be uniform and
independent enough for the sampling algorithm and detector statistics. PRF
selection is an advanced compatibility and performance setting; most users
should keep the default.

Watermarked generation currently supports the `philox` PRF:

- `philox` is based on the counter-based Philox4x32-10
  generator from the [Random123 paper](https://doi.org/10.1145/2063384.2063405).
  It is parallel, vectorizes on accelerators, and avoids CPU transfers, but is
  not a cryptographic PRF and does not provide key-recovery or forgery
  resistance. vLLM versions its input mapping and provides compatibility
  vectors so generation and detection remain interoperable.

## Detection

The detector primitives operate on token IDs and do not require model weights:

```python
from transformers import AutoTokenizer

from vllm.v1.watermarking import GumbelWatermarkDetector

tokenizer = AutoTokenizer.from_pretrained(MODEL)
token_ids = tokenizer.encode(text, add_special_tokens=False)
result = GumbelWatermarkDetector(key=42, prf="philox").detect(token_ids)
print(result.p_value, result.is_watermarked)
```

For SBW, use `SBWWatermarkDetector` with the same key, scheme, and gamma used
at generation time:

```python
from vllm.v1.watermarking import SBWWatermarkDetector

token_ids = tokenizer.encode(text, add_special_tokens=False)
result = SBWWatermarkDetector(key=42, scheme="selfhash", gamma=0.5).detect(token_ids)
print(result.p_value, result.is_watermarked)
```

The detector configuration must match generation exactly: `gamma` determines
which tokens count as green, so a mismatched gamma scores the text against a
different green list rather than merely rescaling the p-value.

The detection configuration must match the generation configuration, including
the tokenizer, PRF, watermarking algorithm, algorithm-specific watermarking
configuration, and key. In practice, this information is often unavailable
when checking a piece of text. Deployments should therefore retain the set of
candidate configurations they have served, test the text against each
candidate, and correct for multiple testing, for example with a Bonferroni
correction to the resulting p-values.

Gumbel-max detection scores repeated contexts once by default so identical PRF
random vectors are not treated as independent evidence. Keep
`deduplicate_contexts=True` unless the detector's calibration has been adjusted
for correlated scores. SBW detection additionally counts each
`(seed, target)` PRF evaluation once: distinct contexts can produce the same
seed (the selfhash minimum is a many-to-one map over the context), and one
evaluation replayed is one draw, not independent evidence.

The p-value calculation assumes that scored PRF inputs are independent.
For `alpha` values other than `0`, `0.5`, or `1`, the dual-key Gumbel null
score does not follow a Gamma distribution exactly. To estimate the p-value,
the detector uses a Gamma distribution with the same mean and variance as
the null score.

A deployment uses one fixed key, so repeated structures across documents reuse
the same PRF values and can make the empirical false-positive rate key-dependent
even when contexts are deduplicated within each document.
Measure the false-positive rate on representative unwatermarked traffic with the
deployed key before relying on `is_watermarked` for decisions. For the `selfhash`
scheme this calibration is mandatory rather than advisory: its anchor-minhash
seeding concentrates fixed per-key verdicts on frequent tokens, so some keys
over-flag unwatermarked text (see Limitations for the measured per-key spread).
The `lefthash` default stayed within 2.6% worst-key at the 1% level across the
reference measurement.

A minimal HTTP detector is available in
`examples/basic/online_serving/watermark_detection_server.py`:

```bash
python examples/basic/online_serving/watermark_detection_server.py \
  --tokenizer MODEL --key 42 --prf philox
```

```bash
curl http://localhost:8000/detect \
  -H 'Content-Type: application/json' \
  -d '{"text":"Text to inspect"}'
```

Scores and p-values expose information about the per-token watermark signal.
Repeated queries can use this information to construct text that imitates
watermarked output or to modify watermarked text so it is no longer detected.

## Limitations

- With probabilistic drafts, not all watermarking algorithms have native
  speculative-decoding support. Greedy drafts work with every algorithm.
- High `sbw_delta` values bias token selection away from the model distribution,
  which can reduce output quality; the measured trade-off against detection is in
  [Delta and quality](#delta-and-quality).
- Models that replace the vLLM sampler with a custom sampler cannot use
  configured watermarking.
- Global custom logits processors are not supported.
- SBW `selfhash` carries a per-key false-positive lottery: wherever the
  anchor term wins the minhash, a token's green/red verdict is one fixed
  value per key, and a key whose frequent-token verdicts skew green
  over-flags unwatermarked text (measured on Qwen3-4B CNN/DailyMail
  continuations: mean false-positive rate 1.1% over 32 keys after
  draw-level deduplication, but with a heavy per-key tail - the worst key
  flagged 40% of stock documents before deduplication, 2% after; lefthash
  stayed within 2.6% worst-key across the same measurement). Before using
  `selfhash` in a deployment, assess the key on held-out unwatermarked
  traffic and pick one whose false-positive rate is acceptable; the
  detection-power cost of the assessment is negligible (97% detection at
  the default delta on the same corpus). The `lefthash` default needs no
  such assessment but is less robust to substitution attacks and detects
  somewhat less at the same delta (91% vs 97% at delta 2.0 on the same
  corpus).
- The Rust frontend does not yet apply the watermark to beam search: its
  per-step requests force the watermark off, so a watermarked beam request
  emits a server-side warning and runs without the watermark. The Python
  frontend supports watermarked beam search.
