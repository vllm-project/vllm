# Trace Replay

Trace replay forces the engine to emit a predetermined token sequence during decoding while computing real logprobs from the model's unmodified logit distribution. The primary use case is comparing logprob distributions across different configurations:

- **Inference config diff**: compare logprobs between different quantization schemes, tensor parallelism layouts, or attention backends for the same model.
- **Train vs inference diff**: replay a training-time token sequence through the inference engine to detect logprob divergence caused by numerical differences between training and serving frameworks.

## Requirements

Trace replay reserves a per-request trace buffer, so it is off by default. Enable it with `--enable-trace-replay` (or `LLM(..., enable_trace_replay=True)`). Requests that ask for trace replay are rejected when it is not enabled.

## Usage

### Offline inference

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-0.6B", enable_trace_replay=True)

# Token sequence captured from a previous run or training log
trace_tokens = [15, 284, 1026, 374]

params = SamplingParams(
    trace_decode_token_ids=trace_tokens,
    logprobs=5,
)
outputs = llm.generate(["Once upon a time"], sampling_params=params)

for token, logprob in zip(
    outputs[0].outputs[0].token_ids,
    outputs[0].outputs[0].logprobs,
):
    print(f"token={token}  logprob={logprob[token].logprob:.4f}")
```

The output tokens will always be `[15, 284, 1026, 374]`. The logprobs reflect the model's true probability for each forced token under the current inference configuration.

To compare configurations, run the same trace against two engine setups and diff the per-token logprobs.

### HTTP

With either the Python or Rust frontend, pass the trace in `sampling_params` on the [Generate API](token_in_token_out.md).

```bash
vllm serve Qwen/Qwen3-0.6B --enable-scale-out --enable-trace-replay

curl http://localhost:8000/inference/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"token_ids": [9707, 11, 1879], "sampling_params": {"trace_decode_token_ids": [15, 284, 1026, 374], "logprobs": 5}}'
```

## Behavior

When `trace_decode_token_ids` is set:

- Replay stops at the end of the trace, the effective `max_tokens` limit, or the remaining context limit (`max_model_len - prompt_length`), whichever comes first.
- EOS, stop strings, and stop token IDs do not end replay early.
- With speculative decoding, a draft token is accepted only if it equals the trace token at its position, so a step emits the matching drafts plus one trace token, up to the end of the trace. The returned logprobs are those of the trace tokens, but each verification step scores several positions in one forward pass, so they are bitwise equal to the logprobs without speculative decoding only with batch invariance (`VLLM_BATCH_INVARIANT=1`).

## Limitations

The following options are incompatible with `trace_decode_token_ids`.

| Feature | Reason |
| --- | --- |
| `n > 1` | Trace replay produces a single deterministic sequence |
| `prompt_logprobs`, `prompt_logprob_token_ids` | Expanded logit layout conflicts with trace kernel indexing |
| Structured outputs | Grammar constraints conflict with forced token injection |
| `repetition_detection` | Would terminate the request on repeated patterns in the trace |
| `thinking_token_budget` | Logit masking corrupts logprobs for trace tokens |
| `bad_words` | Logit masking corrupts logprobs for trace tokens |
