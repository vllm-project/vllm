# Renderer APIs

Our renderer API is designed to disaggregate the render phase(preprocessing) and enable a token-in / token-out API server.

- GPU-less deployment of frontend: Allow preprocessing (tokenization, MM input processing) and postprocessing (detokenization, tool call parsing, reasoning parsing) to run without GPU.
- Disaggregated tokenization: Support use cases such as llm-d, Dynamo, and custom frontends that need to leverage vLLM's preprocessing logic without running the full inference engine.
- Tokens-in / tokens-out engine: Make the engine a pure token-in / token-out service, decoupled from request preprocessing.

The dedicated `vllm launch render` server always exposes the `/render` and
`/derender` endpoints.

Scale-out endpoints, including `/render`, `/derender`, and
`/inference/v1/generate`, are disabled by default on a standard inference
server. To expose them with `vllm serve`, opt in explicitly:

```bash
vllm serve <model> --enable-scale-out
```

## API Reference

- [Completions Render API](renderer.md) (`/v1/completions/render`)
    - Render completion requests
- [Chat Completions Render API](renderer.md) (`/v1/chat/completions/render`)
    - Render chat completions
- [Responses Render API](renderer.md) (`/v1/responses/render`)
    - Render a self-contained Responses request

## Rust raw-JSON gRPC rendering

The experimental Rust frontend can render a raw OpenAI Chat Completions JSON
request without running inference. Start the Rust render server with
`vllm-rs render <model> --grpc-port 50051` to enable the `vllm.Render` gRPC
service alongside its HTTP render endpoints. The gRPC service is disabled
unless `--grpc-port` is set.

Call `Render.Render` with `api = API_CHAT` and the UTF-8 JSON request in the
`body` bytes field. Only Chat Completions are supported by this raw RPC;
Completions, Anthropic Messages, Responses, and an unspecified API are rejected.
For example, this protobuf text-format request supplies the raw body:

```protobuf
api: API_CHAT
body: "{\"model\":\"<model>\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"
mm_payload: MM_PAYLOAD_TENSORS
```

Choose returned multimodal data with the **proto `mm_payload` field**:

| Value | Returned media |
| --- | --- |
| `MM_PAYLOAD_UNSPECIFIED` (default) | Same as `MM_PAYLOAD_TENSORS`. |
| `MM_PAYLOAD_TENSORS` | Preprocessed inline tensors, hashes, and placeholder ranges. |
| `MM_PAYLOAD_NONE` | Hashes and placeholder ranges, without inline tensors. |

The JSON body's `mm_payload` and `return_mm_kwargs` fields do not select the
gRPC output mode. `MM_PAYLOAD_NONE` is useful for routing on the prompt layout;
its media cannot be forwarded directly to `Inference.Generate` without tensor
data. Metadata-only mode is currently available on the Python HTTP render routes
([#65018](https://github.com/vllm-project/vllm/pull/65018)). The Rust gRPC
service rejects unknown enum values. The existing typed `Render.RenderChat` RPC keeps its
`omit_media_kwargs` boolean unchanged.

The response returns prompt token IDs, an effective structured-output
constraint, a reasoning gate, and preprocessed media. **It does not yet return
lowered sampling or stopping parameters**, including temperature, max_tokens,
stop, bad_words, or n. To preserve the request's generation behavior, supply
equivalent generation parameters separately when constructing the
`Inference.Generate` request. Copying only the render response is insufficient;
for example, a temperature and multiple samples requested in JSON would not be
preserved by those fields alone. This remaining contract work is tracked in
[#65503](https://github.com/vllm-project/vllm/issues/65503).

### Turning generated tokens into the client response

`Render.DerenderStream` is the reverse step for a request rendered with
`Render.Render`: it turns the `Inference.GenerateStream` output into what the
client expects, with the server-side reasoning and tool-call parsers applied.
For `api = API_CHAT` with `n = 1` it returns serialized SSE events for a
`stream: true` body, or the final JSON body for a `stream: false` one, matching
`/v1/chat/completions` apart from `id` and `created`.

1. Send `start` first, with the same `RenderRequest` passed to `Render` and the
   `prompt_token_ids` it returned. `mm_payload` is ignored.
2. Send each `GenerateStream` response unchanged, up to and including the one
   with `finish_info`. To end early, send an output with
   `finish_info.finish_reason = ABORTED`.
3. Read the `events` (or the single `body`) from the responses. The server ends
   the stream with the response that carries the finished sequence in
   `finished` and reads no further messages, so stop sending then.

If the stream ends without `finished`, cancel `GenerateStream`. That happens on
a gRPC error status, and for a streaming client on an in-band error event
(`data: {"error": ...}` followed by `data: [DONE]`), which the gateway can
forward to the client as is.

Set `response.output_token_ids = true` on the `GenerateRequest`:
`DerenderStream` decodes `token_ids` and does not read `text`. When the body
sets `logprobs`, also set `response.output_logprobs`, and when it sets
`top_logprobs`, set `response.output_candidates`. With `response.output_text`
left true (the default), the `stop_strings` of the `GenerateRequest` must match
the body's `stop` because the stream applies the same stop matching as the
worker. It rejects a stop string the body does not list, and one that differs
from where its own decoding stops, since that means the two sides decoded
different text.

With `response.output_text = false`, leave `stop_strings` empty on the
`GenerateRequest`, as `inference.proto` requires. `DerenderStream` then matches
the body's `stop` itself, ends the output at the match, and reports
the `stop_string` in `finished`. The worker never sent it, so cancel
`GenerateStream` when you see it.

Not supported yet: `n > 1`, prompt logprobs, `return_prompt_text`,
`return_weight_versions`, and APIs other than `API_CHAT`. `DerenderStream`
rejects these at `start` with `UNIMPLEMENTED`, so a gateway can fall back to
HTTP. Send `start` before submitting `GenerateStream` and wait for the response
headers, which the server sends once it accepts `start`, so that a rejected
request generates nothing. A rejected `start` ends the stream with a status and
no headers. `DerenderStream` reports no per-request metrics.

A request the body itself makes invalid fails with `INVALID_ARGUMENT`, which a
gateway can return to the client as HTTP 400. `GenerateStream` output that
`DerenderStream` cannot use, such as a stream that closes before a finished
output, an output without the `token_ids` or logprobs it needs, or a stop string
the body does not list, fails with `INTERNAL`. As on
the HTTP route, the `x-request-id` metadata sets the response `id`
(`chatcmpl-<x-request-id>`).

`Render` and `DerenderStream` also read the `x-session-id`, `x-vllm-priority` and
`x-data-parallel-rank` metadata. A malformed value, such as a non-integer
`x-vllm-priority`, fails with `INVALID_ARGUMENT`. Valid values do not change the
response and are not forwarded to the worker.

The render server uses default response options, so the output can differ from
a `vllm serve` started with `--enable-prompt-tokens-details` or
`--enable-force-include-usage`: `usage.prompt_tokens_details` is not returned,
and usage is only streamed when the body asks for it. The render server has no
fingerprint, so `system_fingerprint` is `null`.

When the body omits `skip_special_tokens`, `DerenderStream` uses the default from
the model's `generation_config.json`. `vllm-rs render` has no
`--generation-config` or `--override-generation-config`, so if the worker uses
those flags to change this default, set `skip_special_tokens` in the body and on
the `GenerateRequest`. Otherwise the two sides decode different text, and a
`stop` on a special token such as `<|im_end|>` can fail with `INTERNAL`.

## Get Responses prompt token IDs

Use `/v1/responses/render` to get prompt token IDs before choosing a model
replica. Rendering applies prompt construction and preprocessing without running
inference.

The Responses render endpoint uses the same prompt construction as
`/v1/responses` and returns one token-in `GenerateRequest`. It is stateless:
inline history is supported, but `previous_response_id` is not. Callers must
resolve stored response state and include the resulting history in the request
before rendering.

Configure the renderer and generation workers with the same model, tokenizer,
chat template, and preprocessing options. Render the full request, including
instructions, history, tools, and any template or truncation options, so the
returned IDs reflect the prompt the model will receive.

For multimodal requests, the `GenerateRequest` contains the model-processed
multimodal payload, which can be substantially larger than the source image or
video. The caller must forward that payload unchanged to the generation service
and provision transport limits and memory accordingly.

For example, start a standard inference server with scale-out endpoints enabled:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --enable-scale-out
```

Send a Responses request and use `jq` to extract the `token_ids` field:

```bash
curl --fail --silent --show-error http://localhost:8000/v1/responses/render \
    -H "Content-Type: application/json" \
    -d '{
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "input": "Explain prefix caching in one sentence.",
        "max_output_tokens": 32
    }' | jq '.token_ids'
```

To count the rendered prompt tokens for this text request, replace the `jq`
filter with `'.token_ids | length'`. The endpoint returns the full
`GenerateRequest`; `jq` filters the response on the client. Keep the complete
response if you will forward it to `/inference/v1/generate`, including any
multimodal features.

If the server has `--api-key` or `VLLM_API_KEY` configured, add
`-H "Authorization: Bearer <api-key>"` to the request. See
[API key authentication limitations](../../usage/security.md#api-key-authentication-limitations)
for the existing authentication boundaries.

For the post processing counterpart that turns generated token IDs back into OpenAI compatible responses, see the [Derenderer APIs](derenderer.md).

## Generate Output Logprobs

`/inference/v1/generate` is a token in / token out API, so its output logprobs
identify tokens by integer ID rather than by the OpenAI string token. With
`sampling_params.logprobs` set and `output_mode: "tokens"` (the default), each
choice carries a `GenerateLogProbs`; `output_mode: "text"` returns decoded
`ChatCompletionLogProbs` instead (see [token in, token out](token_in_token_out.md)):

```json
{
  "logprobs": {
    "content": [
      {
        "token_id": 262,
        "logprob": -0.10,
        "rank": 1,
        "top_logprobs": [
          {"token_id": 262, "logprob": -0.10, "rank": 1},
          {"token_id": 257, "logprob": -1.20, "rank": 2}
        ]
      }
    ]
  }
}
```

- `content` has one entry per generated token, in generation order.
- `top_logprobs` is a list, not a dict: JSON turns dict keys into strings and
  the ordering would be implicit. It follows the engine's order: the sampled
  token first, then the remaining candidates in rank order. It holds every
  candidate the engine returned and is not cut to `logprobs`: k entries when
  the sampled token is in the top k, k + 1 when non-greedy sampling picked a
  token outside it (for example ranks `[5, 1, 2]` at `logprobs=2`). The OpenAI
  endpoints cut this differently (`/v1/chat/completions` keeps the first k,
  `/v1/completions` the first k + 1), so [derender](derenderer.md) applies the
  cut of the endpoint it renders for.
- `rank` is the token's rank in the vocabulary distribution (1 = most likely)
  on every entry, the sampled one included; a top-k candidate's rank is its
  top-k position. The list is not sorted by it, so sort by `rank` if you need
  rank order. It is `null` when the engine could not rank the token (a NaN
  logprob, which is sent as `-9999.0`).
- There is no `token` or `bytes` field. The generate server has no tokenizer;
  [derender](derenderer.md) fills those in when it converts the response to the
  OpenAI shapes.
- `prompt_logprobs` on the same response is unchanged
  (`list[dict[int, Logprob] | None]`).

!!! warning "Changed in this release"
    Output logprobs used to be `ChatCompletionLogProbs` with every token written
    as a `"token_id:N"` placeholder string, and `bytes` set to the UTF-8 bytes of
    that placeholder by the Rust frontend but left unset by the Python one.
    Clients that read only `content[i].logprob` are unaffected. Clients that
    parsed the placeholder should read `content[i].token_id` instead.
    `return_tokens_as_token_ids` on `/v1/chat/completions` and `/v1/completions`
    is unchanged: it is a user-facing OpenAI option and still uses the
    `token_id:N` format.
    `top_logprobs` is no longer cut to `max(logprobs, 1)` entries, in either
    `output_mode`: it now holds every candidate the engine returned, which is
    `logprobs + 1` entries when the sampled token is outside the top
    `logprobs`. Clients that assume `len(top_logprobs) == logprobs` should
    take the first `logprobs` entries after sorting by `rank`.
    Derender applies each endpoint's cut from the original request, so send
    `chat_request` / `completion_request` to derender whenever logprobs are
    requested: without it derender returns every candidate, which on chat is
    `top_logprobs + 1` entries where `/v1/chat/completions` returns
    `top_logprobs`.

## Multimodal Render Features

Multimodal render responses include a `features` object with per-modality
hashes, placeholder ranges, and serialized processor data. When the model
exposes placeholder-metadata or `keep_on_cpu` fields (for example
`image_grid_thw`), the response also includes `mm_metadata`. Each
`mm_metadata` entry is a base64-encoded `MultiModalKwargsItem` containing
only those fields, not encoder inputs such as `pixel_values`.

The arrays in `mm_hashes`, `mm_placeholders`, `kwargs_data`, and
`mm_metadata` use the same per-modality item order. Downstream workers
should split those fields:

- Encode requests keep `kwargs_data`.
- Prefill requests may omit `kwargs_data` and send `mm_metadata` only when
  `ec_transfer_params` is also set, so embeddings are loaded by the EC
  connector.
- A separate decode worker using Python Generate can receive the same
  `token_ids` and `mm_metadata` with the prefill response's
  `kv_transfer_params` (`do_remote_prefill: true`) instead. The worker must
  be a multimodal KV consumer. Do not forward EC parameters or media tensors
  to it for this handoff. If remote KV does not cover an item and its encoder
  input is missing, the request fails instead of attempting to encode metadata.
- Legacy clients that ignore `mm_metadata` and keep sending `kwargs_data`
  continue to work.

### `mm_payload` modes

`mm_payload` on the render request sets which fields the response carries:

| `mm_payload` | `mm_hashes`, `mm_placeholders` | `mm_metadata` | `kwargs_data` | Use it when |
| --- | --- | --- | --- | --- |
| `"tensors"` (default) | Yes | When available | Yes | The processed tensors should go to a worker. |
| `"metadata"` | Yes | Yes | Null | The encode worker gets the media another way, and prefill loads embeddings through the EC connector. |
| `"none"` | Yes | Null | Null | Only the token layout and item hashes are needed, such as in a cache-aware router. |

`"return_mm_kwargs": false` is a deprecated alias for `"mm_payload": "none"`
and is ignored when `mm_payload` is set.

Choose the mode by where the media goes after render: through the render
response to the workers (`"tensors"`), straight from the client to the encode
worker (`"metadata"`), or to whichever worker a router picks (`"none"`).

In the diagrams, `features` also carries `mm_hashes` and `mm_placeholders`.

#### `"tensors"`

Use case: render once and let the workers run without reprocessing the media,
for example a single worker at `/inference/v1/generate`, or an encode worker
that should not load or process the media itself. The cost is response size:
`kwargs_data` holds the processed tensors, about 12 MiB for one 1920x1080
image and 86 MiB for a 32-frame 1280x720 video on Qwen2-VL.

Render serializes the processed tensors, and the client forwards them to the
encode worker:

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant R as Render
    participant E as Encode worker
    participant P as Prefill worker

    Client->>R: POST /v1/chat/completions/render
    note over R: process media, serialize tensors
    R-->>Client: token_ids, features (kwargs_data, mm_metadata)
    Client->>E: POST /inference/v1/generate (kwargs_data)
    note over E: run encoder
    E-->>Client: ec_transfer_params
    Client->>P: POST /inference/v1/generate (mm_metadata, ec_transfer_params)
    P-->E: EC connector read (P pulls embeddings from E)
    note over P: prefill
    P-->>Client: generated output
```

A single worker can instead take the full response at
`/inference/v1/generate`.

#### `"metadata"`

Use case: encode/prefill disaggregation where the client sends the original
media to the encode worker and the embeddings reach prefill through the EC
connector. Prefill still needs the token layout and the per-item metadata (for
example `image_grid_thw` for M-RoPE positions), which is a few integers per
item, so the processed tensors never pass through the client.

Render does not serialize the tensors, so the encode worker needs the media from
the client:

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant R as Render
    participant E as Encode worker
    participant P as Prefill worker

    Client->>R: POST /v1/chat/completions/render
    note over R: process media
    R-->>Client: token_ids, features (mm_metadata)
    Client->>E: Request with media
    note over E: process media, run encoder
    E-->>Client: ec_transfer_params
    Client->>P: POST /inference/v1/generate (mm_metadata, ec_transfer_params)
    P-->E: EC connector read (P pulls embeddings from E)
    note over P: prefill
    P-->>Client: generated output
```

`mm_metadata` is always set in this response. Include the relevant EC or
remote prefill transfer parameters when forwarding it to a worker, as
described above.

#### `"none"`

Use case: routing. A cache-aware router reads `token_ids` and `mm_hashes` to
send the request to the worker that already holds its prefix or encoder cache,
then forwards the original request with its media. This is the smallest
response.

The response is for routing only:

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant R as Render
    participant W as Worker

    Client->>R: POST /v1/chat/completions/render
    note over R: process media
    R-->>Client: token_ids, features (no kwargs_data or mm_metadata)
    note over Client: choose a worker
    Client->>W: Original request with media
    W-->>Client: generated output
```

Do not forward this response to `/inference/v1/generate`, which reads a null
`kwargs_data` as every item being cached.

#### Null `mm_metadata`

`mm_metadata` is null if any modality in the request has no metadata fields,
for example an image and a video on LLaVA-OneVision, which has them only for
images. Do not use the prefill form for such a request.

With `"metadata"`, the response would then have both fields null, which
`/inference/v1/generate` reads as every item being cached. Render returns a
400 error instead, so render that request with `"tensors"`.

## Example

The example below shows how a disaggregated encode / prefill coordinator can
split a multimodal render response. The render step returns both
`kwargs_data` (encoder tensors plus metadata) and `mm_metadata` (metadata
only). Encode keeps the full payload; prefill drops `kwargs_data` after the
EC connector has published embeddings.

```python
import httpx

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
RENDER = "http://localhost:8100"  # vllm launch render ...
ENCODE = "http://localhost:8200"  # encode worker
PREFILL = "http://localhost:8300"  # prefill worker

chat_request = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "<data-url>"}},
                {"type": "text", "text": "Describe this image."},
            ],
        }
    ],
}

with httpx.Client(timeout=120.0) as client:
    # 1. Render: preprocess into token IDs and multimodal features.
    render_response = client.post(
        f"{RENDER}/v1/chat/completions/render", json=chat_request
    ).json()

    features = render_response["features"]
    # features["kwargs_data"]["image"][0]  -> pixel_values + image_grid_thw
    # features["mm_metadata"]["image"][0]  -> image_grid_thw only

    # 2. Encode: send full kwargs_data so the encoder can run vision towers.
    encode_response = client.post(
        f"{ENCODE}/inference/v1/generate",
        json={
            "token_ids": render_response["token_ids"],
            "features": {
                "mm_hashes": features["mm_hashes"],
                "mm_placeholders": features["mm_placeholders"],
                "kwargs_data": features["kwargs_data"],
            },
            "sampling_params": {"max_tokens": 1},
        },
    ).json()
    ec_transfer_params = encode_response["ec_transfer_params"]

    # 3. Prefill: omit kwargs_data; load embeddings via EC connector.
    prefill_response = client.post(
        f"{PREFILL}/inference/v1/generate",
        json={
            "token_ids": render_response["token_ids"],
            "features": {
                "mm_hashes": features["mm_hashes"],
                "mm_placeholders": features["mm_placeholders"],
                "mm_metadata": features["mm_metadata"],
            },
            "ec_transfer_params": ec_transfer_params,
            "sampling_params": {"max_tokens": 64},
        },
    ).json()

print(prefill_response["choices"][0]["token_ids"])
```

Single-process clients can keep passing the full render response to
`/inference/v1/generate` unchanged; `mm_metadata` is optional and ignored
when `kwargs_data` is present.

### Payload shape

#### Render response

`/v1/chat/completions/render` returns both `kwargs_data` and `mm_metadata`.
The arrays share the same per-modality item order. Base64 blobs are truncated
below for readability.

```json
{
  "token_ids": [151644, 872],
  "features": {
    "mm_hashes": {"image": ["abc123..."]},
    "mm_placeholders": {"image": [{"offset": 0, "length": 256}]},
    "kwargs_data": {
      "image": ["<base64 MultiModalKwargsItem: pixel_values + image_grid_thw>"]
    },
    "mm_metadata": {
      "image": ["<base64 MultiModalKwargsItem: image_grid_thw only>"]
    }
  }
}
```

Forward `kwargs_data` to the encode worker. Keep `mm_metadata` for prefill.

#### Prefill request

Prefill omits `kwargs_data` and sends `mm_metadata` with
`ec_transfer_params` from the encode response:

```json
{
  "token_ids": [151644, 872],
  "features": {
    "mm_hashes": {"image": ["abc123..."]},
    "mm_placeholders": {"image": [{"offset": 0, "length": 256}]},
    "mm_metadata": {
      "image": ["<base64 MultiModalKwargsItem: image_grid_thw only>"]
    }
  },
  "ec_transfer_params": {
    "ec_items": [{"mm_hash": "abc123...", "peer_host": "10.0.0.1"}]
  },
  "sampling_params": {"max_tokens": 64}
}
```
