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
- `architecture: "mingru"`: a stateful probe over a single tap with
  `input_norm.weight`, `feature.{weight,bias}`, `memory.input_norm.weight`,
  `memory.{gate,candidate}.{weight,bias}` and `readout.{weight,bias}`, and
  `hidden_size`, `feature_size`, `memory_size`, `input_dtype`,
  `compute_dtype`, `rms_epsilon` and `pool_window`. These probes run through
  the [sidecar scorer](#stateful-probes-and-the-sidecar-scorer).

## Stateful probes and the sidecar scorer

A `mingru` probe keeps a recurrent state across the whole sequence, prompt
included. vLLM runs its stateless part, `gelu(feature(norm(residual)))`, on the
GPU for every prompt and output position, and exports those features to a
separate scorer process that runs the recurrence on the CPU, owns each
request's state and serves the scores over HTTP, as paginated JSON or as an SSE
stream per request.

Start the scorer, then the engine with the same probe and the scorer's address
in `sidecar`:

```bash
python -m vllm.activation_monitors.scorer --name cyber \
    --probe PROBE_ID --revision PROBE_REVISION \
    --listen ipc:///tmp/monitor.sock --port 8001 --input-scores

vllm serve MODEL_ID --activation-monitor-config \
    '{"model": "PROBE_ID", "revision": "PROBE_REVISION", "sidecar": "ipc:///tmp/monitor.sock"}'
```

Every generation request is monitored; no per-request flag is needed. Fix the
request ID in advance with the `request_id` body field or the `X-Request-Id`
header, and read scores by the ID vLLM returns (for example
`chatcmpl-<request_id>`):

```bash
curl 'http://localhost:8001/v1/monitor_scores/chatcmpl-demo-7?since=0'
curl -N 'http://localhost:8001/v1/monitor_scores/chatcmpl-demo-7/stream?scope=input&since=0'
```

Pages carry `scores` and a `valid` mask per monitor, an opaque `cursor` to
pass as the next `since`, and `status` (`running`, `completed`, `partial` or
`unavailable`). Output row `k` scores the activation that predicts output token
`k`; with `--input-scores`, input row `k` scores prompt position `k`, so input
row `P-1` and output row `0` are the same activation. A request with several
sequences (`n > 1`, or several prompts) returns HTTP 409 for the shared ID.

Generation never waits for the scorer. An application that must not show a
token before its score clears has to hold it: see the
[reference gate](../../examples/online_serving/activation_monitor_gate.py),
which proxies streaming requests and aborts one at the first row over a
threshold. It matches text to rows by the token IDs on each chunk and blocks
text without them, as in a request that hides its reasoning
(`include_reasoning: false`). A row's deadline starts when its token arrives,
so a request that waits for admission does not use it up. If the scorer falls behind or is down, frames are queued up to a
bound and then dropped, and the request's pages report `partial` from the first
missing position. A request that starts while the queue is full is not
monitored: its scores return HTTP 404 and it reads the prefix cache as usual.
The scorer drops malformed frames and marks their request `partial`; if its
ingest loop stops, the scorer process exits instead of serving stale scores.

The engine and the scorer compare a digest of the probe weights and of every
`config.json` field that changes the scores, such as `pool_window`,
`compute_dtype` and `outputs`; requests from an engine with a different probe
are `unavailable`.

`output_length` is the number of output tokens the client received, also when
a stop string ended the request inside a step that generated more (with the
Python frontend; the Rust frontend reports the engine's count). A finished
request whose prompt and output positions did not all arrive is `partial`
from the first missing one.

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

With a sidecar scorer, startup also fails for prompt embeddings, and
streaming-input requests and `return_activation_scores` are rejected (read the
scores from the scorer instead). Monitored requests do not read the
prefix cache, so every prompt is recomputed; the scorer cannot yet restore its
state at a cache hit.

Tensor parallelism, chunked prefill, prefix caching, async scheduling, and
speculative methods without aux hidden states (such as MTP and n-gram) are
supported. Fixed-width DFlash includes Beam's DFlash2 drafter with
`method="dflash"`, a fixed `num_speculative_tokens`, and
`enable_adaptive_verification=false`.
