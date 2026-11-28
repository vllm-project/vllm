# Activation monitors

An activation monitor runs a small trained probe on the model's residual stream
and returns a score vector for every generated token. vLLM computes the scores;
your application decides what they mean and what to do about them.

Each engine loads at most one probe. A probe can have several named outputs.

## Enable a monitor

Point `--activation-monitor-config` at a local probe directory or a Hugging Face
repository:

```bash
vllm serve MODEL_ID \
    --activation-monitor-config '{"model": "PROBE_ID", "revision": "PROBE_REVISION"}'
```

Offline:

```python
from vllm import LLM, SamplingParams

llm = LLM(model="MODEL_ID", activation_monitor_config={"model": "PROBE_ID"})
params = SamplingParams(max_tokens=16, return_activation_scores=True)
completion = llm.generate("Hello", params)[0].outputs[0]
print(completion.token_ids)
print(completion.activation_scores)  # numpy array, [num_tokens, num_outputs]
```

See [the offline example](../../examples/features/activation_monitor.py) for a
complete script.

## Request scores

Scores are opt-in per request, like logprobs, and the probe only runs on steps
where at least one request asked for them. Set `return_activation_scores` on
OpenAI-compatible completion and chat requests:

```bash
curl http://localhost:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model": "MODEL_ID", "prompt": "Hello", "max_tokens": 2,
         "return_token_ids": true, "return_activation_scores": true}'
```

Each choice then carries one row per generated token, with one column per probe
output:

```json
{"token_ids": [123, 456], "activation_scores": [[0.25], [0.75]]}
```

Responses without scores, and servers without a monitor, omit these fields, so
existing clients see the same response shape as before.

The column names and score types are listed once, on the base model in
`GET /v1/models`:

```json
{"id": "MODEL_ID", "activation_score_outputs": [{"name": "signal", "score_type": "logit"}]}
```

In Python they are available as `llm.llm_engine.vllm_config.activation_monitor_config.outputs`.

Streaming responses carry the rows for the tokens in each chunk. When a reasoning
parser is configured and a chat request hides reasoning
(`include_reasoning: false`), the response carries no scores at all, including
for the visible answer, so no row describes a hidden token. A tool parser alone
hides nothing, so scores are returned.

Row `i` scores the position that predicted token `i`, so the first row comes
from the last prompt position. Scores are the probe's raw outputs; logits are
not converted to probabilities.

## Probe format

A probe directory contains a `config.json` and a safetensors file:

```json
{
  "format_version": 1,
  "architecture": "linear",
  "weights": "probe.safetensors",
  "tap_ids": ["layer.12.input", "model.final_residual"],
  "outputs": [{"name": "signal", "score_type": "logit"}],
  "normalization": {"type": "rms_norm", "epsilon": 1e-6,
                    "input_dtype": "bfloat16", "output_dtype": "bfloat16"}
}
```

- `weights`: a relative path inside the probe directory.
- `weights_sha256` (optional): the SHA-256 of the weights file, checked at
  load time. Weights must be finite, also after casting to `compute_dtype`
  and folding normalization.
- `base_model.id` (optional): the model the probe was trained on. Startup fails
  if the served model is a different one.
- `base_model.revision` (optional): the commit of that model. Startup fails if
  the served model resolves to another commit, or if its commit cannot be
  determined (for example, a plain local directory). Set it to `null` to skip
  the check.
- `tap_ids`: `layer.N.input` is the residual entering decoder layer `N`, for `N`
  below the model's layer count (`layer.0.input` is the embeddings);
  `model.final_residual` is the residual before the final norm.
- `architecture: "linear"`: tensors `layers.N.weight` (`[num_outputs, hidden]`)
  per tap and an optional `bias`. `N` is the tap's layer, or the model's layer
  count for `model.final_residual`. Normalization may be `none`, `rms_norm`
  (`layers.N.gain`; `epsilon`, `input_dtype` and `output_dtype` are required) or `per_tap_standardization` (`layers.N.mean`,
  `layers.N.scale`). `null` means no normalization.
- `architecture: "mlp"`: a single tap with `feature.{weight,bias}`,
  `readout.{weight,bias}`, an optional `input_norm.weight`, and
  `hidden_size`, `feature_size` and `compute_dtype`.

## How it works

The probe reads the decoder's aux hidden states, the same per-layer residual
outputs that EAGLE-3 uses, so it works with CUDA graphs and `torch.compile` and
on any model that implements `EagleModelMixin`. After sampling, the model runner
gathers those residuals at the logits rows, which include speculative candidates
that may be rejected, and runs the probe on just those rows. The scores then
travel with the sampled tokens, following the same path
as logprobs, so speculative-decoding rejection and stop-string trimming apply to
them automatically.
If a step's scores for a request are missing, non-finite or the wrong width,
that step returns no tokens for the request and the request ends with an error.
Tokens from earlier steps may already have been streamed.

A Hugging Face `revision` is resolved to a commit at startup, and the
manifest and weights are both downloaded from that commit. Startup fails if the
revision cannot be resolved, for example offline with nothing cached.

## Limitations

Startup fails for:

- pipeline parallelism
- EAGLE-3 and other speculative methods that use aux hidden states, except
  fixed-width DFlash with adaptive verification disabled
- KV transfer (disaggregated prefill), since the prefill instance samples the
  first token. Local KV offloading through `--kv-offloading-size` is supported.
- `--kv-sharing-fast-prefill`, whose forward pass returns no aux hidden states
- models without the EAGLE-3 aux hidden state interface
- platforms other than CUDA and ROCm

Requests fail for `return_activation_scores` when the server has no
activation monitor, with beam search, for prompt-only completions
(`echo=true, max_tokens=0`), and on APIs that cannot return scores yet: the
token-in/token-out generate API, the Responses API, Anthropic Messages, and
Cohere Chat.

Tensor parallelism, chunked prefill, prefix caching, async scheduling, and
speculative methods without aux hidden states (such as MTP and n-gram) are
supported. Fixed-width DFlash includes Beam's DFlash2 drafter with
`method="dflash"`, a fixed `num_speculative_tokens`, and
`enable_adaptive_verification=false`.
