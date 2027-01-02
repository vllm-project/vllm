# Tokens In <> Tokens Out API

`POST /inference/v1/generate` is the token-in/token-out (TITO) HTTP endpoint: it takes prompt token IDs and returns generated token IDs, logprobs keyed by integer token ID, and `finish_reason`/`stop_reason`, with no detokenization. Use it when the caller does its own tokenization and chat templating, such as an RL rollout worker. It is also the generation step of the `render → generate → derender` pipeline used in disaggregated serving (see the [Renderer APIs](renderer.md) and [Derenderer APIs](derenderer.md)).

## Enabling the endpoint (`--enable-scale-out`, `--tokens-only`)

- `--enable-scale-out` registers it, with `/render`, `/derender` and `/inference/v1/abort_requests`.
- `--tokens-only` always registers it, skips loading the tokenizer and forces `detokenize=False`. Stop strings (`sampling_params.stop`) are then rejected with a 400; use `stop_token_ids`.
- `VLLM_SERVER_DEV_MODE=1` turns `--enable-scale-out` on unless `--disable-scale-out` is passed.
- With neither flag, it returns 403 `Scale-out endpoints are disabled. Restart vllm serve with --enable-scale-out to enable them.`

```bash
vllm serve Qwen/Qwen3-0.6B --enable-scale-out

curl -X POST http://localhost:8000/inference/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"token_ids": [151644, 872, 198], "sampling_params": {"max_tokens": 32, "logprobs": 1}}'
```

A full client is in [examples/scale_out/token_generation_client.py](../../../examples/scale_out/token_generation_client.py).

## Request fields

| Field | Notes |
| --- | --- |
| `token_ids` | Required `list[int]`: the already-templated prompt. Non-empty, no negative IDs. |
| `sampling_params` | Required. Any [SamplingParams](../../api/README.md#inference-parameters) field, e.g. `max_tokens`, `temperature`, `logprobs`, `stop_token_ids`. Without `max_tokens`, the server applies its own default (as on the OpenAI endpoints), not 16. `bad_words` needs a tokenizer: a server without one (`--tokens-only` or `--skip-tokenizer-init`) rejects it with a 400. |
| `output_mode` | `"tokens"` (default) or `"text"`, see [Output modes](#output-modes). |
| `stream`, `stream_options` | SSE chunks ending with `data: [DONE]`. |
| `return_token_ids` | Echo the final prompt IDs as `prompt_token_ids`. |
| `features` / `content_parts` | Multimodal input, mutually exclusive. |
| `request_id`, `model`, `cache_salt`, `priority`, `kv_transfer_params`, `ec_transfer_params` | Optional. |

## Response fields

| `choices[i]` field | Notes |
| --- | --- |
| `token_ids` | Generated token IDs. |
| `finish_reason` | `stop`, `length` or `abort`. |
| `stop_reason` | Stop token ID or string; `null` on EOS, length and abort. |
| `logprobs` | `{"content": [{"token_id", "logprob", "rank", "top_logprobs": [...]}]}`, one entry per token, sampled token first. `token_id` is an integer, not the older `"token_id:<id>"` string. Needs `sampling_params.logprobs`. |
| `weight_versions`, `routed_experts`, `sampling_mask` | Optional, see [Weight versions](#weight-versions); the last two need `--enable-return-routed-experts` / `--return-sampling-mask`. |

The top level adds `request_id`, `usage`, `prompt_token_ids` and `prompt_logprobs`. Stream chunks carry the same per-choice fields for the new tokens.

## Targeting a data-parallel rank (`X-data-parallel-rank`)

Send the header `X-data-parallel-rank: <int>` to pin a request to one data-parallel (DP) engine rank; there is no body field. Without the header, or with a non-integer value, the request is load balanced. A rank outside `[0, data_parallel_size)` is rejected.

## Request priority (`X-Vllm-Priority`)

Send the header `X-Vllm-Priority: <int>` to set the request's priority. It overrides the body `priority`; a non-integer value is ignored. A header value or body `priority` outside `[-2**31, 2**31 - 1]` is rejected. Non-zero priorities require the server to use priority scheduling (`--scheduling-policy priority`).

## Output modes

The request field `output_mode` selects how much of the postprocessing the server does for the caller.

| `output_mode` | Response adds | Server needs |
| --- | --- | --- |
| `tokens` (default) | nothing, token IDs only | nothing |
| `text` | `text` on every choice and decoded tokens with `bytes` in `logprobs` | a tokenizer |
| `derender` | the parsed assistant `message` (`content`, `reasoning`, `tool_calls`) on every choice, plus `logprobs` shaped like coupled chat's | a tokenizer and the parser flags you'd give `vllm serve` |

`text` returns text and token IDs in a single call, without a separate [derender](derenderer.md) hop per chunk. This suits latency sensitive streaming, where the derender hop lands on every output token.

Every response and every stream chunk echoes `output_mode`. Servers that predate the field ignore it and return token IDs only with a 200, so check that the `output_mode` in the response matches the one you sent. Older servers don't return it.

```python
import httpx

response = httpx.post(
    "http://localhost:8000/inference/v1/generate",
    json={
        "token_ids": [151644, 872, 198],
        "sampling_params": {"max_tokens": 32},
        "output_mode": "text",
    },
).json()

assert response["output_mode"] == "text"
print(response["choices"][0]["text"])
print(response["choices"][0]["token_ids"])
```

### Text

- `text` comes from the request's own detokenizer, so `skip_special_tokens`, `spaces_between_special_tokens`, `stop` and `include_stop_str_in_output` behave as they do on `/v1/completions`.
- A matched stop string is cut from `text` unless `include_stop_str_in_output` is set. `token_ids` keeps every generated token, so decoding `token_ids` yourself brings the stop string back.
- `/derender` only accepts `output_mode: "tokens"` responses and returns a 400 for text responses which are already detokenized.
- With `stream: true`, each choice's `text` is the delta since the previous chunk. A chunk is sent whenever the engine output carries new text or a `finish_reason`, even with no new token IDs. That covers text held back for stop string matching and the final output after an abort.

### Derender

`derender` returns the assistant `message` a coupled `/v1/chat/completions` would, without a separate [derender](derenderer.md) call. `/v1/chat/completions/render` and `/v1/messages/render` return `parse_context` on the `GenerateRequest`. Send it back with `output_mode: "derender"`. It carries the tools, `tool_choice`, `include_reasoning`, `return_tokens_as_token_ids`, resolved JSON only `chat_template_kwargs` and the history tool call count. A `parse_context` field this server doesn't know fails a `derender` request and is ignored at the other levels.

- The parser reads the engine's `text`, so it sees the stop string cut and the post `adjust_request` decode flags. That makes it match coupled chat for parsers whose `adjust_request` changes decoding which `/derender` can't.
- A server with a tool or reasoning parser needs `parse_context`. Without a parser, `message.content` is the plain text.
- `parse_context` is ignored at other levels, so a rendered request can go to a prefill leg unchanged.
- `logprobs` follow coupled chat. `top_logprobs` is cut to `sampling_params.logprobs`, `logprob_token_ids` is honored. When a parser hides the reasoning with `include_reasoning: false`, `logprobs`, `token_ids` and `sampling_mask` are dropped so they don't expose it.
- `finish_reason` follows coupled chat too. It's `tool_calls` when the message has tool calls except with a named `tool_choice` or a `length` cut.
- With a reasoning parser, `usage.completion_tokens_details.reasoning_tokens` is the reasoning parser's count summed over the choices, as on coupled chat, also with `include_reasoning: false`. In a stream it's on the final usage chunk, not on per-chunk `continuous_usage_stats` usage.
- With `stream: true`, each choice carries a chat `delta` (`role`, `content`, `reasoning`, `tool_calls`) instead of `text`, and `finish_reason` follows coupled chat. `role` is set on the first chunk of each choice, `n > 1` is supported, and `null` fields are left out of `delta`. A chunk is sent whenever the engine output carries a parsed delta, visible token IDs, logprobs or a `finish_reason`. Parsing runs on the API server event loop, so `--api-server-count` scales it.
- The message `role` is the generate server's `--response-role`. `parse_context` doesn't carry `messages`, `add_generation_prompt` or `echo`, so the last message's role and `echo` aren't applied. Use [`/derender`](derenderer.md) for those.
- Cohere grounding citations aren't returned. The parser strips the citation spans from `content`, and the document map can't go over JSON in `parse_context`.

A streamed tool call looks like this, with the usage chunk and `data: [DONE]` framed as at the other levels:

```text
data: {"request_id": "...", "output_mode": "derender", "choices": [{"index": 0, "token_ids": [151657], "delta": {"role": "assistant", "tool_calls": [{"index": 0, "id": "chatcmpl-tool-...", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}, "finish_reason": null, ...}]}

data: {"request_id": "...", "output_mode": "derender", "choices": [{"index": 0, "token_ids": [], "delta": {}, "finish_reason": "tool_calls", ...}]}
```

### Logprobs

With `output_mode: "tokens"`, logprobs are `GenerateLogProbs` with an integer `token_id` and `rank` per entry and no `token` or `bytes` (see [Generate Output Logprobs](renderer.md#generate-output-logprobs)). With `output_mode: "text"`, they are `ChatCompletionLogProbs` carrying the decoded token strings and their UTF-8 `bytes` for the sampled token and every entry in `top_logprobs`; a server started with `--return-tokens-as-token-ids` returns `token_id:N` placeholders there instead, as `/v1/completions` does.

With `output_mode: "derender"`, `parse_context.return_tokens_as_token_ids` overrides the generate server's `--return-tokens-as-token-ids` when it is not `null`: `true` returns `token_id:N` placeholders with `bytes: null`, and `false` returns decoded tokens and UTF-8 bytes even when the server flag is enabled. An omitted or `null` value uses the generate server's flag. `/render` preserves explicit `true` and `false` without applying the render server's flag, and omits the context field when the request value is omitted or `null`. This setting affects logprobs only; the assistant message is still parsed from text.

Upgrade generate nodes before using explicit request overrides: older generate nodes reject `parse_context.return_tokens_as_token_ids` with a 400 in derender mode. Requests with an omitted or `null` override remain compatible because `/render` leaves that field out. Unknown parse-context fields remain ignored in `tokens` and `text` modes.

### Errors

The server returns a 400 for:

- `output_mode: "text"` or `"derender"` on a server without a tokenizer (`--tokens-only` or `--skip-tokenizer-init`).
- `output_mode: "text"` or `"derender"` with `sampling_params.detokenize: false`.
- `output_mode: "derender"` without `parse_context` on a server with a tool or reasoning parser or with a named `tool_choice` in `parse_context` that matches none of its `tools`. This is checked before generating.
- An unsupported `output_mode` value.

For using `output_mode` with separate prefill and decode pools, see [Disaggregated Prefilling](../../features/disagg_prefill.md#generate-api-output-modes).

## Rust gRPC output modes

The Rust frontend's `vllm.Inference.Generate` and `GenerateStream` RPCs select
output with `ResponseOptions.output_mode` in
[`inference.proto`](../../../rust/proto/inference.proto). This gRPC contract
differs from the HTTP endpoint above:

| `output_mode` | gRPC behavior |
| --- | --- |
| Omitted or `OUTPUT_MODE_UNSPECIFIED` | Honor the legacy `output_text` flag, which defaults to `true`; tokenizer-less backends retain their token-only fallback. |
| `OUTPUT_MODE_TEXT` | Detokenize and return `SequenceOutput.text`. Requires a tokenizer; `output_text=false` or no tokenizer returns `INVALID_ARGUMENT`. |
| `OUTPUT_MODE_TOKENS` | Return an empty `text`. Decode internally only if stop strings are supplied (requiring a tokenizer). `output_text=true` returns `INVALID_ARGUMENT`. |
| `OUTPUT_MODE_DERENDER` | Return gRPC `UNIMPLEMENTED`; worker-side parsing is not supported yet. |
| Unknown numeric enum value | Return gRPC `INVALID_ARGUMENT`. |

`output_token_ids` independently selects whether `SequenceOutput.token_ids`
is populated; it defaults to `false` in both text and tokens modes. To receive
token IDs without decoding, set it to `true` together with
`OUTPUT_MODE_TOKENS`. Stop strings are supported in both explicit modes when
a tokenizer is available, matching HTTP. The legacy `output_text=false`
behavior with `OUTPUT_MODE_UNSPECIFIED` still requires empty stop strings;
use `stop_token_ids` instead. Finish information remains available in either mode.

For example, this protobuf JSON request selects text and token IDs together:

```json
{
  "tokenIds": {"ids": [151644, 872, 198]},
  "stopping": {"maxNewTokens": 32},
  "response": {
    "outputMode": "OUTPUT_MODE_TEXT",
    "outputTokenIds": true
  }
}
```

`Generate` collects the result in one response. `GenerateStream` returns text
and token deltas followed by finish information. These rules apply to both RPCs.

## Weight versions

The final output of every choice carries `weight_versions`, the label of the weights that sampled each range of its output tokens. Ranges are half-open over output-token indexes (prompt excluded), contiguous and in generation order, so a request that crossed one weight update gets two:

```json
"weight_versions": [
  {"version": "v7", "start": 0, "end": 57},
  {"version": "v8", "start": 57, "end": 128}
]
```

- With `stream: true`, only the last chunk of each choice carries the list, including the last chunk after an abort. Its offsets cover the whole output. Earlier chunks carry `null` or omit the field.
- An output with no tokens, such as a request aborted before its first token, gets `[]`.
- The labels are the ones you set with `/update_weight_version` or `/finish_weight_update`, see [Async Reinforcement Learning](../../training/async_rl.md#weight-versions-in-outputs). vLLM doesn't order or check them, and the label is `"default"` until you set one.

## Multimodal inputs

A request can carry media in two ways, and can use both at once:

- `content_parts`: raw media (`image_url`, `audio_url` or `video_url`, each with an optional `uuid`). `token_ids` holds one placeholder token per item, and the server expands it.
- `features`: items whose placeholders are already expanded in `token_ids`, at the ranges given in `mm_placeholders`. Pass the processed tensors in `kwargs_data`, or omit them to look the items up in the processor cache by `mm_hashes`. Each item in `mm_hashes` must have a nonempty string identifier.

When both are set, every `content_parts` placeholder must come after the last `features` range. Only the tokens after that range are processed, so the expanded runs before it are left as they are. Models that insert media at the start of the prompt (such as PaliGemma, BLIP-2 and Molmo) would place a new item right after that range without an error, so don't combine the two fields for them.

This fits multi-turn rollouts. Each turn resends the previous prompt with its images already expanded, adds the new turn with one placeholder per new image, and sends the earlier images as `features`:

```python
import httpx

url = "http://localhost:8000/inference/v1/generate"

# Turn 1: turn1_ids holds one <|image_pad|> for image A.
turn1 = httpx.post(url, json={
    "token_ids": turn1_ids,
    "content_parts": [{"type": "image_url", "url": url_a}],
    "sampling_params": {"max_tokens": 256},
    "return_token_ids": True,
}).json()

# Turn 2: image A is expanded in turn1["prompt_token_ids"];
# turn2_ids appends one <|image_pad|> for image B.
turn2 = httpx.post(url, json={
    "token_ids": (
        turn1["prompt_token_ids"] + turn1["choices"][0]["token_ids"] + turn2_ids
    ),
    "features": {
        "mm_hashes": turn1["mm_hashes"],
        "mm_placeholders": turn1["mm_placeholders"],
    },
    "content_parts": [{"type": "image_url", "url": url_b, "uuid": "img-b"}],
    "sampling_params": {"max_tokens": 256},
    "return_token_ids": True,
}).json()
```

With `return_token_ids`, the response carries `mm_hashes` next to `mm_placeholders`: the processor cache key of each item, in the same order. Pass them back unchanged rather than building keys yourself because the key format depends on the server's options and on whether the item was sent with a `uuid`. Send the item with `kwargs_data` instead in three cases:

- The item has been evicted from the cache, so a request by key fails.
- The processor cache is disabled (`--mm-processor-cache-gb 0`), so the returned keys can't be reused.
- The server runs the Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) which doesn't support omitting `kwargs_data` yet. It still returns `mm_hashes`.

### Processed tensors in object storage

A client that already has an item's processed tensors, such as an RL trainer on another node, can upload them to an S3-compatible store and send a reference in `features.kwargs_refs` instead of inlining them in `kwargs_data`. The tensors then skip the request body and any gateway in front of vLLM. The server downloads each object, checks its size and SHA-256 digest, and rebuilds the model's field metadata before it submits the request to the engine.

Each object holds one item, saved with `safetensors.torch.save`. Its tensors are the ones this server's multimodal processor produces for that item, under the same names and dtypes and with their batch dimension, so the same tensors that `/render` returns in `kwargs_data`. The client doesn't need vLLM, but the tensors can differ from what the model's Hugging Face processor returns. For example, Qwen3-VL with the default `mm_device_do_normalize` normalizes on the GPU, so its object holds a `uint8` `pixel_values` and an `image_grid_thw` of shape `[1, 3]`:

```python
import hashlib

import boto3
from safetensors.torch import save

payload = save({"pixel_values": pixel_values, "image_grid_thw": image_grid_thw})
key = f"rollouts/{request_id}/image-0"
boto3.client("s3").put_object(Bucket="mm-tensors", Key=key, Body=payload)

features = {
    "mm_hashes": {"image": [image_hash]},
    "mm_placeholders": {"image": [{"offset": 15, "length": 64}]},
    "kwargs_refs": {
        "image": [{
            "uri": f"s3://mm-tensors/{key}",
            "format": "safetensors-v1",
            "nbytes": len(payload),
            "digest": hashlib.sha256(payload).hexdigest(),
        }]
    },
}
```

Like `kwargs_data`, each `kwargs_refs` list is parallel to `mm_hashes`, and a `null` entry falls back to `kwargs_data` or the processor cache. An item can't set both. `mm_metadata` for a referenced item may only repeat fields of its object with the same values. The `mm_hashes` entry stays the cache key, so give different content different hashes.

`kwargs_refs` are off by default. Enable them at startup with `--mm-tensor-refs-config`; a server started without it rejects them with a 400:

```bash
vllm serve Qwen/Qwen3-VL-2B-Instruct --enable-scale-out \
    --mm-tensor-refs-config '{"s3_allowed_uri_prefix": "s3://mm-tensors/rollouts"}'
```

To load referenced tensors from Azure Blob Storage instead (or alongside S3), set `azure_allowed_uri_prefix` and pass `az://container/blob` URIs in `kwargs_refs`:

```bash
AZURE_STORAGE_ACCOUNT_NAME=myaccount \
vllm serve Qwen/Qwen3-VL-2B-Instruct --enable-scale-out \
    --mm-tensor-refs-config '{"azure_allowed_uri_prefix": "az://mm-tensors/rollouts"}'
```

The config's fields are:

- `s3_allowed_uri_prefix`: the `s3://bucket/prefix` that every S3 reference must be under.
- `azure_allowed_uri_prefix`: the `az://container/prefix` that every Azure Blob reference must be under. At least one of `s3_allowed_uri_prefix` or `azure_allowed_uri_prefix` is required.
- `max_object_bytes`: the largest object the server downloads. Default: 1 GiB.
- `max_request_bytes`: the largest total size of the objects one request references. A request over it fails with a 400 before anything is downloaded. Default: 1 GiB.
- `max_reserved_bytes`: the memory one API server reserves for referenced tensors. Each request reserves twice the declared size of its objects, for the downloaded bytes and the decoded tensors, and keeps the reservation until it finishes, even if the client disconnects. Requests wait in arrival order until their reservation fits. It must be at least twice `max_request_bytes`. Default: 8 GiB.
- `max_concurrent_reads`: how many requests per API server can download references at once. Default: 32.

The endpoint and credentials come from the server's environment, never from the request:

- **S3**: `S3_ENDPOINT_URL` if set, otherwise the standard boto3 configuration (for example `AWS_ENDPOINT_URL_S3`, or `addressing_style` in the AWS config file). Needs `boto3` installed.
- **Azure Blob Storage**: `AZURE_STORAGE_CONNECTION_STRING`, or `AZURE_STORAGE_ACCOUNT_NAME` (with optional `AZURE_STORAGE_ENDPOINT_SUFFIX`) paired with `AZURE_STORAGE_SAS_TOKEN`, `AZURE_STORAGE_ACCOUNT_KEY`, or `DefaultAzureCredential` (managed identity, workload identity, `az login`, or service principal env vars). Needs `azure-storage-blob` and `azure-identity` installed.

The server creates its object-storage client(s) at startup and never deletes objects, so expire them on the client side, for example with a bucket/container lifecycle rule. Only the Python frontend accepts `kwargs_refs`.

Like `kwargs_data`, `kwargs_refs` is meant for clients in one trust domain:

- The server reads objects with its own credentials, so every caller of the endpoint can reference every object the server can read under the allowed prefix. Don't share a prefix between callers that shouldn't see each other's objects.
- A missing, inaccessible or mismatched object (wrong size or digest) returns the same 422, so a caller can't probe objects it doesn't know. The details are in the server log.
- The server checks each object's size, digest and fields, but tensors with a shape the model doesn't expect, such as `pixel_values` rows of the wrong width, can still fail inside the engine.

## Aborting requests

`POST /inference/v1/abort_requests` aborts in-flight requests. It is registered wherever `/inference/v1/generate` is and requires the API key when `--api-key` is set, like `/inference/v1/generate`.

```bash
curl -X POST http://localhost:8000/inference/v1/abort_requests \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"request_ids": ["generate-tokens-42"]}'
```

The request ID is the `request_id` the server returned: the `X-Request-Id` header or body `request_id` you sent, prefixed with `generate-tokens-`. A missing `request_ids` returns a 400. The response is empty and the abort finishes in the background.

With `--tokens-only`, the same handler is also served at `POST /abort_requests` for existing deployments. That path doesn't require the API key, even when `--api-key` is set. See [Security](../../usage/security.md#unprotected-endpoints-no-api-key-required).

## Rust frontend with a remote generation worker

Set `--remote-generation-url` to the worker’s gRPC address. This requires `--max-model-len` to be the worker’s effective context limit in tokens. Use the same model on both sides. The frontend and worker can use different `--served-model-name` aliases for that model.

```bash
vllm-rs serve Qwen/Qwen3-0.6B --remote-generation-url http://worker:50051 --max-model-len 512
```

Chat requests can include images. The frontend fetches each image and works out how many tokens it takes from its size, and the worker preprocesses it, so use the same `--mm-processor-kwargs` on both sides. Video, audio, and images of a model whose image tokens depend on more than the image size return a 400.

The frontend passes [`X-data-parallel-rank`](#targeting-a-data-parallel-rank-x-data-parallel-rank) on to the worker, which routes by it and rejects a rank that none of its engines has.

The frontend sends stop strings to a worker that has a tokenizer, and the worker ends the request on a match. The worker matches stop strings with its own tokenizer and checks them against its own `VLLM_MAX_STOP_STRINGS`, so use the same tokenizer and the same `VLLM_MAX_STOP_STRINGS` on both sides. With a different tokenizer, the frontend may not find a match the worker stopped on, and the stop string stays in the text. With `--skip-tokenizer-init` or `--tokens-only` on the worker, the frontend matches stop strings itself and cancels the request. The frontend reads this from the worker's `vllm.Control` service whenever the worker turns serving, and matches stop strings itself if that read fails. Where that service is not reachable, for example behind a gateway that routes only `vllm.Inference`, the frontend assumes a tokenizer, so a worker without one returns an error for stop strings; route `vllm.Control` to such workers.

An error that the worker's engine reports reaches the client as it would from a local engine. Any other worker error reaches the client with the worker's own message: a request the worker rejects as invalid gets a 400 with the message it would get locally, a request it cannot take now gets a 503, and any other failure, such as a lost connection, gets a 500 whose message reads `remote error: <gRPC code>: <worker message>` after the frontend's context. As with local errors, the frontend strips memory addresses, traceback frames and file paths from the message it sends, the same as the Python server. The frontend's log keeps the original message: it always logs a failure mid-stream, and logs other errors with `--log-error-stack`.

For custom sampling arguments, send `vllm_xargs` in the OpenAI-compatible completion request, for example `"vllm_xargs": {"example_extension": "blue"}`. In a direct gRPC request, set `GenerateRequest.extra_args_json` to the JSON text `{"example_extension":"blue"}`.
