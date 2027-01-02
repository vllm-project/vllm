# OpenAI-Compatible Server

vLLM provides an HTTP server that implements OpenAI's [Completions API](https://platform.openai.com/docs/api-reference/completions), [Chat API](https://platform.openai.com/docs/api-reference/chat), and more! This functionality lets you serve models and interact with them using an HTTP client.

!!! warning "API key authentication does not protect every endpoint"
    The `--api-key` option (or `VLLM_API_KEY` environment variable) only
    authenticates requests to endpoints under the `/v1`, `/v2`, `/inference`, and
    `/cohere` path prefixes. Other endpoints on the same HTTP server are
    **not** authenticated — most notably `/invocations`, which exposes the same
    inference capabilities as the `/v1` endpoints. Do not rely on `--api-key`
    alone to secure vLLM. See
    [API Key Authentication Limitations](../../usage/security.md#api-key-authentication-limitations)
    for the full list of protected and unprotected endpoints and recommended
    hardening, such as deploying behind a reverse proxy.

## Frontend selection

`vllm serve` runs either the Rust frontend or the Python frontend, selected by `VLLM_USE_RUST_FRONTEND`:

- `auto` (the default): the Rust frontend when it can serve the configuration, otherwise the Python frontend. The startup log line `Frontend selection: frontend=... mode=... reason=...` names the choice and, when it falls back to Python, the reason.
- `1`: always the Rust frontend. A configuration it cannot serve fails at startup with that reason.
- `0`: always the Python frontend.

Set `VLLM_USE_RUST_FRONTEND=0` to keep an API the Rust frontend does not serve on a configuration it otherwise accepts, such as the derender routes of a scale-out deployment, or `/ping` and `/invocations` in a custom SageMaker image that runs `vllm serve`.

## Supported APIs

We currently support the following OpenAI APIs:

- [Completions API](#completions-api) (`/v1/completions`)
    - Only applicable to [text generation models](../../models/generative_models.md).
    - *Note: `suffix` parameter is only supported by models with fill-in-the-middle rendering, such as DeepSeek V4.*
- [Chat Completions API](#chat-api) (`/v1/chat/completions`)
    - Only applicable to [text generation models](../../models/generative_models.md) with a [chat template](../online_serving/README.md#chat-template).
    - *Note: `user` parameter is ignored.*
    - *Note:* Setting the `parallel_tool_calls` parameter to `false` ensures vLLM only returns zero or one tool call per request. Setting it to `true` (the default) allows returning more than one tool call per request. There is no guarantee more than one tool call will be returned if this is set to `true`, as that behavior is model dependent and not all models are designed to support parallel tool calls.
- [Chat Completions batch API](#chat-api) (`/v1/chat/completions/batch`)
- [Responses API](#responses-api) (`/v1/responses`, `/v1/responses/{response_id}`, `/v1/responses/{response_id}/cancel`)
    - Only applicable to [text generation models](../../models/generative_models.md).
- [Embeddings API](../../models/pooling_models/embed.md#openai-compatible-embeddings-api) (`/v1/embeddings`)
    - Only applicable to [embedding models](../../models/pooling_models/embed.md).
- [Transcriptions API](./speech_to_text.md#transcriptions-api) (`/v1/audio/transcriptions`)
    - Only applicable to [Automatic Speech Recognition (ASR) models](../../models/supported_models.md#transcription).
- [Translation API](./speech_to_text.md#translations-api) (`/v1/audio/translations`)
    - Only applicable to [Automatic Speech Recognition (ASR) models](../../models/supported_models.md#transcription).

## Model-not-found errors

The Completions, Chat Completions, and Responses APIs return HTTP 404 with a
`NotFoundError` for an unknown model. The error message includes at most the
first 256 characters of the requested model name, followed by `...` when
truncated, to bound its size in responses and error logs. Model lookup still
uses the complete name.

## Completions API

In your terminal, you can [install](../../getting_started/installation/README.md) vLLM, then start the server with the [`vllm serve`](../../configuration/serve_args.md) command. (You can also use our [Docker](../../deployment/docker.md) image.)

```bash
vllm serve NousResearch/Meta-Llama-3-8B-Instruct \
  --dtype auto \
  --api-key token-abc123
```

To call the server, in your preferred text editor, create a script that uses an HTTP client. Include any messages that you want to send to the model. Then run that script. Below is an example script using the [official OpenAI Python client](https://github.com/openai/openai-python).

??? code

    ```python
    from openai import OpenAI
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="token-abc123",
    )

    completion = client.chat.completions.create(
        model="NousResearch/Meta-Llama-3-8B-Instruct",
        messages=[
            {"role": "user", "content": "Hello!"},
        ],
    )

    print(completion.choices[0].message)
    ```

!!! tip
    vLLM supports some parameters that are not supported by OpenAI, `top_k` for example.
    You can pass these parameters to vLLM using the OpenAI client in the `extra_body` parameter of your requests, i.e. `extra_body={"top_k": 50}` for `top_k`.

!!! important
    By default, the server applies `generation_config.json` from the Hugging Face model repository if it exists. This means the default values of certain sampling parameters can be overridden by those recommended by the model creator.

    To disable this behavior, please pass `--generation-config vllm` when launching the server.

!!! note
    To limit the output of requests that do not set `max_tokens`, pass `--override-generation-config '{"default_max_new_tokens": N}'`. To cap every request, use `max_new_tokens` instead, or set both. The Completions API always defaults to 16.

## Extra Parameters

vLLM supports a set of parameters that are not part of the OpenAI API.
In order to use them, you can pass them as extra parameters in the OpenAI client.
Or directly merge them into the JSON payload if you are using HTTP call directly.

```python
completion = client.chat.completions.create(
    model="NousResearch/Meta-Llama-3-8B-Instruct",
    messages=[
        {"role": "user", "content": "Classify this sentiment: vLLM is wonderful!"},
    ],
    extra_body={
        "structured_outputs": {"choice": ["positive", "negative"]},
    },
)
```

## Extra HTTP Headers

The `X-Request-Id` HTTP request header can be enabled with
`--enable-request-id-headers`.

??? code

    ```python
    completion = client.chat.completions.create(
        model="NousResearch/Meta-Llama-3-8B-Instruct",
        messages=[
            {"role": "user", "content": "Classify this sentiment: vLLM is wonderful!"},
        ],
        extra_headers={
            "x-request-id": "sentiment-classification-00001",
        },
    )
    print(completion._request_id)

    completion = client.completions.create(
        model="NousResearch/Meta-Llama-3-8B-Instruct",
        prompt="A robot may not injure a human being",
        extra_headers={
            "x-request-id": "completion-test",
        },
    )
    print(completion._request_id)
    ```

The Completions, Chat Completions, Responses, Transcriptions, and Translations
APIs also support the `X-Vllm-Priority` request header. Its value must be an
integer and overrides the `priority` value in the request body. The header and
the body `priority` share the range `[-2**31, 2**31 - 1]`, and a header value or
body `priority` outside it is rejected.
Non-zero priorities require the server to use priority scheduling.

```python
completion = client.chat.completions.create(
    model="NousResearch/Meta-Llama-3-8B-Instruct",
    messages=[{"role": "user", "content": "Hello!"}],
    extra_headers={"X-Vllm-Priority": "-10"},
)
```

### Ingress priority headers

The Python Completions, Chat Completions, and Responses APIs also accept
`X-Priority: <integer>` and [RFC 9218](https://www.rfc-editor.org/rfc/rfc9218)
`Priority: u=<0..7>` headers. Lower numbers mean higher scheduling priority;
RFC urgency is multiplied by ten (`u=0` becomes `0`, `u=7` becomes `70`).
Negative `X-Priority` values remain valid and are passed through unchanged.
This is a vLLM scheduling extension, not OpenAI's `service_tier` parameter or
a guarantee about HTTP transport scheduling.

`--allow-header-priority` enables these two headers, and
`--no-allow-header-priority` explicitly disables them. When neither is set,
they are enabled only with `--scheduling-policy priority` (disabled with the
default `fcfs` policy). Explicitly enabling header parsing does not enable
priority scheduling or change the existing policy validation. For example:

```bash
vllm serve Qwen/Qwen3-0.6B --scheduling-policy priority
```

Resolution order is:

1. The legacy `X-Vllm-Priority` override, if present. This remains independent
   of `--allow-header-priority` and takes precedence over the body. A malformed
   legacy override still falls back directly to the body priority.
2. Explicit JSON body `priority`, **including zero**.
3. A single valid `X-Priority` signed decimal integer header.
4. A valid integer `u` member in the RFC 9218 `Priority` Dictionary, times ten.
5. The request's default priority (`0`).

`X-Priority` accepts signed 32-bit integers (`-2147483648` through
`2147483647`), the same range as body priority. Values outside this range
follow the same fallback as malformed `X-Priority` values.
Malformed `X-Priority` values, including comma-joined values, are ignored;
duplicate `X-Priority` field lines are also ignored, allowing fallback to
`Priority`. Surrounding spaces/tabs and a leading sign are accepted. Unlike
the new header, the legacy override retains Python integer parsing and its
existing first-field-line behavior.

`Priority` is parsed as an [RFC 8941](https://www.rfc-editor.org/rfc/rfc8941)
Structured Fields Dictionary, not by searching for `u=`. Multiple field lines
are combined with commas; the last duplicate Dictionary key wins. Unknown
valid members and item parameters are ignored. Invalid Dictionary syntax
causes the whole field to be ignored. Boolean, string, decimal, inner-list,
or out-of-range urgency values are ignored. Only an explicit valid integer
urgency injects a scheduling priority; otherwise the existing request default
is retained (not RFC 9218's transport urgency default of 3). `i` does not
change vLLM scheduling.

These headers do not authenticate callers or enforce tenant quotas. At an
untrusted ingress, strip or overwrite **all three** priority headers and
enforce authorization for body priorities. Disabling the new headers alone
does not disable the legacy override. The new headers apply only to the
three Python endpoints listed above.

```python
completion = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Hello!"}],
    extra_headers={"Priority": "u=1, i"},  # scheduling priority 10
)
```

## API Reference

### Completions API

Our Completions API is compatible with [OpenAI's Completions API](https://platform.openai.com/docs/api-reference/completions);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.

Code example: [examples/basic/online_serving/openai_completion_client.py](../../../examples/basic/online_serving/openai_completion_client.py)

#### Extra parameters

The following [sampling parameters](../../api/README.md#inference-parameters) are supported.

??? code

    ```python
    --8<-- "vllm/entrypoints/openai/completion/protocol.py:completion-sampling-params"
    ```

The following extra parameters are supported:

??? code

    ```python
    --8<-- "vllm/entrypoints/openai/completion/protocol.py:completion-extra-params"
    ```

#### Prompt truncation

`truncate_prompt_tokens` and `truncation_side` are vLLM extensions. With an explicit
`truncation_side`, special tokens that the tokenizer adds to a text prompt (such as
BOS) are kept and count toward `truncate_prompt_tokens`, unless there are more of
them than the limit. Only the text is truncated. Token-ID and multimodal prompts
are sliced without this exception.

In the Python Completions API, when `echo=true` and `truncate_prompt_tokens` shortens
a text prompt, with or without an explicit `truncation_side`, the echoed text is
rebuilt from the retained tokens.
When the tokenizer provides a special-tokens mask, tokenizer-added special tokens
are omitted from the text and echoed logprobs; otherwise the retained token IDs
are decoded as is. Special tokens typed into the prompt are truncated like the rest
of the text, so they appear in the echo only if they survive truncation. Model input
IDs, prompt-token usage and `return_token_ids` responses retain the full truncated
token sequence.

#### Echo with `return_token_ids`

With `echo=true` and `return_token_ids=true`, the prompt is returned as
`prompt_token_ids` and left out of `text`, so `token_ids` and `logprobs` cover
the generated tokens only. Non-streaming responses still return the prompt
logprobs in `prompt_logprobs`.

### Chat API

Our Chat API is compatible with [OpenAI's Chat Completions API](https://platform.openai.com/docs/api-reference/chat);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.

With the Python frontend's HF renderer, an assistant message with `content` set to
`null`, `""`, or `[]` and a non-empty top-level `refusal` string renders like an
explicit refusal content part. Non-empty `content` takes precedence.

`chat_template_kwargs` accepts template variables such as `enable_thinking`
where supported by the renderer. The Python frontend reserves `tokenize`,
`padding`, `max_length`, and `tokenizer_kwargs` for tokenizer configuration
with its HF, Mistral, DeepSeek V3.2/V4/V4.1, and Kimi K3 renderers. Requests
containing these keys in `chat_template_kwargs` receive HTTP 400 on these renderers.
The HF and Kimi K3 renderers also reserve `return_dict` and `return_tensors`.

We support both [Vision](https://platform.openai.com/docs/guides/vision)- and
[Audio](https://platform.openai.com/docs/guides/audio?audio-generation-quickstart-example=audio-in)-related parameters;
see our [Multimodal Inputs](../../features/multimodal_inputs.md) guide for more information.

- *Note: `image_url.detail` parameter is not supported.*

Code example: [examples/basic/online_serving/openai_chat_completion_client.py](../../../examples/basic/online_serving/openai_chat_completion_client.py)

`/v1/chat/completions/batch` uses the same `VLLM_MAX_COMPLETION_PROMPTS`
limit as `/v1/completions`. It accepts up to 1,024 conversations in the outer
`messages` list by default. Set the variable to a positive integer before
starting the server to change the limit. Larger batches receive HTTP 400
before any conversation is preprocessed.

With `--enable-prompt-tokens-details`, `/v1/chat/completions/batch` sums `cached_tokens`, `created_cache_tokens` and per-modality `multimodal_tokens` across conversations in `usage.prompt_tokens_details`; an unreported cache count makes that total `null`, and disabling the flag leaves the details `null`.

With `--reasoning-parser`, `/v1/chat/completions/batch` sums `reasoning_tokens` across conversations in `usage.completion_tokens_details`, as `/v1/chat/completions` does for one conversation, also when `include_reasoning` is `false`.

#### Extra parameters

The following [sampling parameters](../../api/README.md#inference-parameters) are supported.

??? code

    ```python
    --8<-- "vllm/entrypoints/openai/chat_completion/protocol.py:chat-completion-sampling-params"
    ```

The following extra parameters are supported:

??? code

    ```python
    --8<-- "vllm/entrypoints/openai/chat_completion/protocol.py:chat-completion-extra-params"
    ```

### Responses API

Our Responses API is compatible with [OpenAI's Responses API](https://platform.openai.com/docs/api-reference/responses);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.

Code example: [examples/tool_calling/openai_responses_client_with_tools.py](../../../examples/tool_calling/openai_responses_client_with_tools.py)

To get prompt token IDs before generation, use
[`/v1/responses/render`](renderer.md#get-responses-prompt-token-ids). It preprocesses
a self-contained Responses request without inference and returns the prompt
token IDs, so a separate `/tokenize` call is not needed.

#### Sampling parameters

In addition to the OpenAI request fields, the Responses API forwards vLLM
[sampling parameters](../../api/README.md#inference-parameters) such as `top_k`,
`min_p`, `min_tokens`, `repetition_penalty`, `seed`, `stop`, and `ignore_eos` to the engine.

#### Extra parameters

The following extra parameters in the request object are supported:

??? code

    ```python
    --8<-- "vllm/entrypoints/openai/responses/protocol.py:responses-extra-params"
    ```

The following extra parameters in the response object are supported:

??? code

    ```python
    --8<-- "vllm/entrypoints/openai/responses/protocol.py:responses-response-extra-params"
    ```
