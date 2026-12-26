# Draft Models

The following code configures vLLM in an offline mode to use speculative decoding with a draft model, speculating 5 tokens at a time.

```python
from vllm import LLM, SamplingParams

prompts = ["The future of AI is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

llm = LLM(
    model="Qwen/Qwen3-8B",
    tensor_parallel_size=1,
    speculative_config={
        "model": "Qwen/Qwen3-0.6B",
        "num_speculative_tokens": 5,
        "method": "draft_model",
    },
)
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

To perform the equivalent launch in online mode, use the following server-side code:

```bash
vllm serve Qwen/Qwen3-4B-Thinking-2507 \
    --host 0.0.0.0 \
    --port 8000 \
    --seed 42 \
    -tp 1 \
    --max-model-len 2048 \
    --speculative-config '{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5, "method": "draft_model"}'
```

The code used to request completions as a client remains unchanged:

??? code

    ```python
    from openai import OpenAI

    # Modify OpenAI's API key and API base to use vLLM's API server.
    openai_api_key = "EMPTY"
    openai_api_base = "http://localhost:8000/v1"

    client = OpenAI(
        # defaults to os.environ.get("OPENAI_API_KEY")
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    models = client.models.list()
    model = models.data[0].id

    # Completion API
    stream = False
    completion = client.completions.create(
        model=model,
        prompt="The future of AI is",
        echo=False,
        n=1,
        stream=stream,
    )

    print("Completion results:")
    if stream:
        for c in completion:
            print(c)
    else:
        print(completion)
    ```

!!! warning
    Note: Please use `--speculative-config` to set all configurations related
    to speculative decoding. The previous method of specifying the model
    through `--speculative-model` and adding related parameters such as
    `--num-speculative-tokens` separately has been deprecated. For supported
    keys and examples, see the [`--speculative-config` schema](README.md#--speculative-config-schema).

## Choosing a draft model

A draft model is a separate, smaller model whose proposed tokens the target
model verifies. The examples above pair Qwen3 targets with the much smaller
`Qwen/Qwen3-0.6B`; starting with a smaller checkpoint from the same model
family as the target is a reasonable first candidate, but treat it as a
candidate to measure (see below), not a guarantee of a speedup. Budget GPU
memory for the second model in addition to the target.

Draft models are one of several speculation methods. In the
[method-selection table](README.md#method-selection-at-a-glance), the draft
model method is rated high gain at low QPS (latency focused) and medium gain
at high QPS (throughput focused), and it is the method that needs a separate
draft model. Speculative decoding in vLLM is aimed at reducing inter-token
latency under medium-to-low QPS, memory-bound workloads, so a configuration
that helps a single interactive user may not help at peak concurrency.

## Tuning `num_speculative_tokens`

`num_speculative_tokens` is the number of tokens proposed per step; the `5`
in the examples above is a starting point, not a recommended optimum for
every model pair. Each step emits at least one token and at most
`num_speculative_tokens + 1`, so raising the value only pays off if the
target actually accepts the additional drafted tokens — otherwise you are
paying to draft and verify tokens that get discarded.

A practical sweep is to try a few values (for example 1, 3, and 5) on
representative prompts and keep the smallest value whose measured
inter-token latency is best at the concurrency you actually serve.

Two related keys in `speculative_config` are worth knowing when the draft
model needs its own placement:

- `draft_tensor_parallel_size`: tensor parallel size for the draft model.
  Note that `tensor_parallel_size` is not a valid key inside
  `speculative_config`; use `draft_tensor_parallel_size` instead.
- `max_model_len`: maximum context length for the draft model.

## Measuring whether it helps

Do not judge a draft model by acceptance alone — compare inter-token
latency with and without speculative decoding on your own prompts and
traffic pattern. For reproducible measurements, the speculative decoding
overview points to `examples/features/speculative_decoding/spec_decode_offline.py`
and the benchmark CLI guide.

To see how often drafted tokens are being accepted, start the server with
`--per-request-spec-decode-metrics summary` (or `detailed`). Responses then
include `metrics.speculative_decoding` with, among other fields:

- `mean_acceptance_length`: mean tokens emitted per verification step,
  including the bonus token. It ranges from `1.0` (nothing accepted) to
  `num_speculative_tokens + 1`; a value close to `1.0` means the draft model
  is contributing almost nothing.
- `draft_acceptance_rate`: fraction of proposed draft tokens that were
  accepted.
- `acceptance_histogram`: how many steps accepted exactly `j` draft tokens,
  for each `j`. If most steps sit at `j = 0` or `j = 1`, try a smaller
  `num_speculative_tokens` or a different draft model before tuning further.

This per-request reporting is experimental, is only reported for
single-sequence requests (`n == 1`), and in streaming responses it rides the
final usage chunk, so enable usage reporting (`stream_options.include_usage`)
if you stream. See [Per-Request Acceptance Metrics](acceptance_metrics.md)
for the full field list. The server-aggregated equivalents are exposed at
`/metrics` as `vllm:spec_decode_num_drafts_total`,
`vllm:spec_decode_num_draft_tokens_total`, and
`vllm:spec_decode_num_accepted_tokens_total`.

Finally, speculative decoding is designed to preserve the target model's
output distribution; see
[Lossless guarantees of Speculative Decoding](README.md#lossless-guarantees-of-speculative-decoding)
for the theoretical and algorithmic guarantees and the numerical caveats.
