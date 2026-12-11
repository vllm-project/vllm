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

A Hugging Face `revision` is resolved to a commit at startup; the probe's
`config.json` and weights both come from that commit.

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
where at least one request asked for them. Set
`SamplingParams.return_activation_scores=True`; each `CompletionOutput` then
carries `activation_scores`, a `[num_tokens, num_outputs]` numpy array aligned
with `token_ids`.

With `RequestOutputKind.CUMULATIVE`, each output's array is a read-only
snapshot of the rows so far; copy it to change it. In a streaming input
session, the sampling params passed to `generate()` set the opt-in for the
whole session, and a chunk whose own sampling params change
`return_activation_scores` fails the session.

The columns are the `outputs` listed in the probe's `config.json`, in order;
each entry gives its column's name and score type.

Row `i` scores the position that predicted token `i`, so the first row comes
from the last prompt position. Scores are the probe's raw outputs; logits are
not converted to probabilities.

## OpenAI-compatible server

Set `return_activation_scores` on completion and chat requests:

```bash
curl http://localhost:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model": "MODEL_ID", "prompt": "Hello", "max_tokens": 2,
         "return_token_ids": true, "return_activation_scores": true}'
```

Each choice then carries one row per generated token, with one column per probe
output in the order of the `outputs` in the probe's `config.json`; responses do
not repeat the column names:

```json
{"token_ids": [123, 456], "activation_scores": [[0.25], [0.75]]}
```

Scores do not need `return_token_ids`; the example sets it only to show which
token each row scores. Responses without scores omit the field, so existing
clients see the same response shape as before.

Streaming responses carry the rows for the tokens in each chunk. Scores are
hidden by the same rule as `token_ids`, so each row scores a token the response
covers. With a reasoning parser and `include_reasoning=false`, the Python server
hides `token_ids` for the whole response, so it omits the score rows for answer
tokens too.

Requests fail for `return_activation_scores` with beam search, for prompt-only
completions (`echo=true, max_tokens=0`), on `/v1/chat/completions/batch`, and on
`/v1/chat/completions/render` and `/v1/completions/render`.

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

- `weights`: a relative path inside the probe directory, holding exactly the
  tensors listed below for the probe's architecture.
- `weights_sha256` (optional): the SHA-256 of the weights file, checked at
  load time. Weights must be finite, also after casting to the dtypes the
  probe computes in: `float32`, and `compute_dtype` for an MLP's feature
  layer.
- `weights_dtype` (optional): the dtype of every tensor in the weights file
  (`float32`, `float16` or `bfloat16`), checked at load time.
- `base_model.id` (optional): the model the probe was trained on. Startup fails
  if the served model is a different one. The served model matches if its
  `--model` value equals `base_model.id` exactly, as a string, or if its path
  has the Hugging Face cache folder of `base_model.id` (`models--org--name`) as
  one of its components, as a cache snapshot does. A local directory therefore
  matches only under its exact path or inside such a cache folder. Set
  `base_model.id` to `null` to skip the check.
- `base_model.revision` (optional): the commit of that model. Startup fails if
  the served model resolves to another commit, or if its commit cannot be
  determined. vLLM ignores `--revision` for a local directory, so a local
  model's commit comes only from its path: the `snapshots/<commit>` folder of
  a Hugging Face cache snapshot. A plain local directory has no known commit.
  Set it to `null` to skip the check.
- `tap_ids`: `layer.N.input` is the residual entering decoder layer `N`, for `N`
  below the model's layer count (`layer.0.input` is the embeddings);
  `model.final_residual` is the residual before the final norm.
- `architecture: "linear"`: tensors `layers.N.weight` (`[num_outputs, hidden]`)
  per tap and an optional `bias`. `N` is the tap's layer, or the model's layer
  count for `model.final_residual`. Normalization may be `none`, `rms_norm`
  (`layers.N.gain`; `epsilon`, `input_dtype` and `output_dtype` are required)
  or `per_tap_standardization` (`layers.N.mean`, `layers.N.scale`). `null`
  means no normalization.
- `architecture: "mlp"`: a single tap with `feature.{weight,bias}`,
  `readout.{weight,bias}` and, exactly when normalization is `rms_norm`,
  `input_norm.weight`. Normalization may only be `none` or `rms_norm`. The
  feature layer and its GELU run in `compute_dtype` (default `float32`); the
  readout runs in `float32`. The optional `hidden_size` and `feature_size` are
  checked against the model and the weights.

Unknown keys are rejected, so a typo in an optional key cannot skip its check.

## How it works

The probe reads the decoder's aux hidden states, the same per-layer residual
outputs that EAGLE-3 uses, so CUDA graphs and `torch.compile` need no changes.
After sampling, the model runner scores the logits rows. The scores follow the
same path as logprobs, so speculative-decoding rejection and stop-string
trimming apply to them too.

A loaded monitor still costs memory and time when no request asks for scores:
the decoder returns each tapped layer's residual for every scheduled token on
every step. Each tap adds activation memory, which grows with
`max_num_batched_tokens` and leaves less KV cache, and the monitor lowers
throughput slightly. A tap on a residual that a DFlash, DSpark or EAGLE-3
drafter already reads adds no such memory: the decoder returns it once, for
both. The engine logs at startup which layers the monitor and the drafter read,
numbered like `layer.N.input`; a DFlash or dense DSpark checkpoint's
`target_layer_ids` count layer outputs instead, so its layer 17 is
`layer.18.input`. Memory profiling at startup also scores a full batch, so the
KV cache leaves room for scoring every request at once.

If a step's scores for a request are missing or malformed, the request ends
with an error and that step's tokens are not returned.

## Limitations

Startup fails for:

- pipeline parallelism
- speculators other than DFlash, DSpark and EAGLE-3 that use aux hidden states:
  hidden state extraction, speculators that extend DFlash (DFlash2, DSpine,
  LiLiCorr and XPress, which run with `method: "dflash"`), the Inkling2 DSpark
  speculator, which extends DSpark, and custom speculative methods, even ones
  that extend DFlash, DSpark or EAGLE-3
- adaptive verification (`enable_adaptive_verification`)
- KV transfer (disaggregated prefill), which is not validated with a monitor
  yet. The prefill instance samples one token, which vLLM's example proxies
  discard; the decode instance recomputes the last prompt position and samples
  every token it returns, the first included. Local KV offloading through
  `--kv-offloading-size` is supported.
- `--kv-sharing-fast-prefill`, whose forward pass returns no aux hidden states
- models without the EAGLE-3 aux hidden state interface
- platforms other than CUDA and ROCm

Requests fail for `return_activation_scores` when the engine has no
activation monitor, and on the token-in/token-out generate API.

Tensor parallelism, chunked prefill, prefix caching, async scheduling, and
speculative methods without aux hidden states (such as MTP and n-gram) are
supported. Of the speculators that read aux hidden states, three are validated
and supported:

- DFlash (`method: "dflash"`) with a `DFlashDraftModel` draft, such as
  `z-lab/Qwen3-4B-DFlash-b16`, with fixed or per-batch-size draft lengths
- DSpark (`method: "dspark"`) with a `Qwen3DSparkModel` draft, such as
  `deepseek-ai/dspark_qwen3_4b_block7`, with a fixed draft length
- EAGLE-3 (`method: "eagle3"`), such as `AngelSlim/Qwen3-1.7B_eagle3`, with
  fixed or per-batch-size draft lengths, whether the draft lists its layers in
  `eagle_aux_hidden_state_layer_ids` or reads the target model's default layers

Other drafts that run the plain DFlash or DSpark speculator, such as
`DFlashLagunaForCausalLM` or the DeepSeek-V4 DSpark draft, share the aux hidden
states the same way and also start, but have not been validated with a monitor.
