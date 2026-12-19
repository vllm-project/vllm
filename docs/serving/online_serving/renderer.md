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
- [Messages Render API](renderer.md) (`/v1/messages/render`)
    - Render an Anthropic Messages request
- [Responses Render API](renderer.md) (`/v1/responses/render`)
    - Render a self-contained Responses request

## System-message tools in the Rust frontend

The Rust Chat Completions and Chat Completions render endpoints accept
message-local function declarations in `system.tools`. The renderer receives
the system role and declarations at their original conversation position. Tool
choice and output parsing use the combined request-level and message-local
tools; duplicate names are rejected across both sets.

For example, a Kimi K3 request can declare a tool without a request-level
`tools` array:

```json
{
  "model": "my-served-model",
  "messages": [
    {
      "role": "system",
      "tools": [{"type": "function", "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {}}
      }}]
    },
    {"role": "user", "content": "What is the weather?"}
  ],
  "tool_choice": "required"
}
```

Each declaration requires an explicit `type: "function"`, a `function` object,
and a name. A system message may omit `content` only when it declares a nonempty
tool list. Empty or null `tools` does not make missing content valid. User and
assistant messages cannot declare tools; empty or null `tools` remains a no-op.

The native Kimi K3 renderer requires empty content for system tool declarations
and names matching `[A-Za-z_][A-Za-z0-9_]*`, at most 256 ASCII bytes. Kimi K3.1
also permits instruction text with a declaration, rendering the declaration
before the text. Existing developer-message behavior is unchanged. Hugging Face
templates receive the original system role and its `tools` field; the template
must support that representation. Other native renderers reject nonempty system
tool declarations instead of discarding them. This is a Rust frontend extension;
it does not imply Python frontend parity.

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

The Python generate endpoint delegates validation of preprocessed features to
the active model's multimodal processor before sending them to the engine.
Forward the field layouts as returned by render.

The arrays in `mm_hashes`, `mm_placeholders`, `kwargs_data`, and
`mm_metadata` use the same per-modality item order. Downstream workers
should split those fields:

- Encode requests keep `kwargs_data`.
- Prefill requests may omit `kwargs_data` and send `mm_metadata` only when
  `ec_transfer_params` is also set, so embeddings are loaded by the EC
  connector.
- A separate decode worker can receive the same `token_ids` and
  `mm_metadata` with the prefill response's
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
`/inference/v1/generate` unchanged. If both payloads contain the same field,
`mm_metadata` supplies the effective value. For Qwen2-VL and Qwen2.5-VL images,
the Python frontend rejects malformed decoded tensors or grid and placeholder
mismatches with HTTP 400 before engine submission. Image grids must describe
exactly one frame. Both frontends return HTTP 400 for a reserved `self` field
in `kwargs_data` or `mm_metadata` for any model or modality.

### Return the handoff from the encoder

For tokenized prompts with unexpanded media markers, send `content_parts`
and `return_prompt_features: true` to E's non-streaming Generate endpoint.
Forward its `prompt_token_ids` as `token_ids`, layout-only `features`, and
`ec_transfer_params` to P/PD.
See [Token-level HTTP handoff](../../features/disagg_encoder.md#token-level-http-handoff).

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

## Render fingerprint

A worker that accepts token IDs from a separate render server must be
configured the same way, or it runs a prompt it would not have produced.
`GET /inference/v1/render_fingerprint` reports a digest of the server's render
inputs. Like the other `/inference` routes, `--api-key` protects it:

```json
{
  "render_fingerprint": "rf1:<sha256>:vllm-py/<version>;renderer=hf;tokenizer=tokenizers/<version>",
  "presence": "hub",
  "manifest": {"schema": 1, "files": {"tokenizer.json": "<sha256>"}, "flags": {"tokenizer_mode": "auto"}}
}
```

- The digest is the SHA-256 of the manifest, serialized as canonical JSON
  ([RFC 8785](https://www.rfc-editor.org/rfc/rfc8785)). `files` lists a fixed
  set of tokenizer, template and config files by the hash of their bytes
  (`null` when absent), and `flags` holds the flags that change rendering.
  Two servers with the same files and flags report the same digest.
- `reasoning_parser` is the parser the operator set. A parser a model selects
  by default (`openai_gptoss` for gpt-oss) is left out, so it is `null` there.
- The renderer tag after the digest names the implementation, the renderer
  that ran and the tokenizer library. It is outside the digest.
- `presence` is `hub` when the file list came from the Hugging Face Hub, and
  `local` for a local path or offline mode.

`vllm launch render` always serves the route. `vllm serve` serves it when the
scale-out endpoints are enabled. To find why two servers differ, compare
their manifests.

The route returns `501` when the server has no fingerprint:

- `VLLM_USE_MODELSCOPE` is set.
- The server has no tokenizer (`--skip-tokenizer-init`, `--tokens-only`).
- A source cannot be fetched, or a flag value has no canonical encoding (an
  integer above 2^53 in `--default-chat-template-kwargs`, for example). The
  server logs a warning and starts without a fingerprint.
