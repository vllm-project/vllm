# Online Serving

vLLM provides an HTTP server that is compatible with many interfaces!

## OpenAI-Compatible Server

We currently support the following OpenAI APIs:

- [Completions API](./openai_compatible_server.md#completions-api) (`/v1/completions`)
    - Only applicable to [text generation models](../../models/generative_models.md).
    - *Note: `suffix` parameter is only supported by models with fill-in-the-middle rendering, such as DeepSeek V4.*
- [Chat Completions API](./openai_compatible_server.md#chat-api) (`/v1/chat/completions`)
    - Only applicable to [text generation models](../../models/generative_models.md) with a [chat template](#chat-template).
    - *Note: `user` parameter is ignored.*
    - *Note:* Setting the `parallel_tool_calls` parameter to `false` ensures vLLM only returns zero or one tool call per request. Setting it to `true` (the default) allows returning more than one tool call per request. There is no guarantee more than one tool call will be returned if this is set to `true`, as that behavior is model dependent and not all models are designed to support parallel tool calls.
- [Chat Completions batch API](./openai_compatible_server.md#chat-api) (`/v1/chat/completions/batch`)
- [Responses API](./openai_compatible_server.md#responses-api) (`/v1/responses`, `/v1/responses/{response_id}`, `/v1/responses/{response_id}/cancel`)
    - Only applicable to [text generation models](../../models/generative_models.md).
- [Decisions API](../../models/structured_decisions_models.md#openai-decisions-api) (`/v1/decisions`)
    - Supports text-only predicate, choice, and score questions on supported generation models.
- [Embeddings API](../../models/pooling_models/embed.md#openai-compatible-embeddings-api) (`/v1/embeddings`)
    - Only applicable to [embedding models](../../models/pooling_models/embed.md).
- [Transcriptions API](./speech_to_text.md#transcriptions-api) (`/v1/audio/transcriptions`)
    - Only applicable to [Automatic Speech Recognition (ASR) models](../../models/supported_models.md#transcription).
- [Translation API](./speech_to_text.md#translations-api) (`/v1/audio/translations`)
    - Only applicable to [Automatic Speech Recognition (ASR) models](../../models/supported_models.md#transcription).

## Anthropic APIs

- Anthropic messages API (`/v1/messages`, `/v1/messages/count_tokens`)
    - `max_tokens=0` (Anthropic's prompt-cache pre-warming request) is rejected
      with a 400. vLLM samples at least one token per request, so warm the cache
      with `max_tokens=1` instead.

## Cohere APIs

- [Cohere Embed API](../../models/pooling_models/embed.md#cohere-embed-api) (`/v2/embed`)
    - Compatible with [Cohere's Embed API](https://docs.cohere.com/reference/embed)
    - Works with any [embedding model](../../models/pooling_models/embed.md#supported-models), including multimodal models.
- [Cohere Rerank API](../../models/pooling_models/scoring.md#cohere-rerank-api) (`/rerank`, `/v1/rerank`, `/v2/rerank`)
    - Implements [Jina AI's v1 rerank API](https://jina.ai/reranker/)
    - compatible with [Cohere's v1 & v2 rerank APIs](https://docs.cohere.com/v2/reference/rerank)

## Pooling APIs

For further details on pooling models, please refer to [this page](../../models/pooling_models/README.md).

- [Classification Usages](../../models/pooling_models/classify.md)
    - [Classification API](../../models/pooling_models/classify.md#online-serving) (`/classify`)
    - Only applicable to [classification models](../../models/pooling_models/classify.md).
- [Embedding Usages](../../models/pooling_models/embed.md)
    - [Cohere Embed API](../../models/pooling_models/embed.md#cohere-embed-api) (`/v2/embed`)
    - [OpenAI-compatible Embeddings API](../../models/pooling_models/embed.md#openai-compatible-embeddings-api) (`/v1/embeddings`)
    - Only applicable to [embedding models](../../models/pooling_models/embed.md).
- [Scoring Usages](../../models/pooling_models/scoring.md)
    - [Score API](../../models/pooling_models/scoring.md#score-api) (`/score`, `/v1/score`)
    - [Cohere Rerank API](../../models/pooling_models/scoring.md#cohere-rerank-api) (`/rerank`, `/v1/rerank`, `/v2/rerank`)
    - Applicable to [score models](../../models/pooling_models/scoring.md) (cross-encoder, bi-encoder, late-interaction).
- [Pooling API](../../models/pooling_models/README.md#pooling-api) (`/pooling`)
    - Applicable to all [pooling models](../../models/pooling_models/README.md).

## Speech to Text APIs

For further details on speech to text, please refer to [this page](speech_to_text.md).

- [Transcriptions API](./speech_to_text.md#transcriptions-api) (`/v1/audio/transcriptions`)
    - Only applicable to [Automatic Speech Recognition (ASR) models](../../models/supported_models.md#transcription).
- [Translation API](./speech_to_text.md#translations-api) (`/v1/audio/translations`)
    - Only applicable to [Automatic Speech Recognition (ASR) models](../../models/supported_models.md#transcription).
- [Realtime API](./speech_to_text.md#realtime-api) (`/v1/realtime`)
    - Only applicable to [Automatic Speech Recognition (ASR) models](../../models/supported_models.md#realtime-transcription).

## Custom APIs

- [Classification API](../../models/pooling_models/classify.md#classification-api) (`/classify`)
    - Only applicable to [classification models](../../models/pooling_models/classify.md).
- [Score API](../../models/pooling_models/scoring.md#score-api) (`/score`, `/v1/score`)
    - Applicable to [score models](../../models/pooling_models/scoring.md) (cross-encoder, bi-encoder, late-interaction).
- [Pooling API](../../models/pooling_models/README.md#pooling-api) (`/pooling`)
    - Applicable to all [pooling models](../../models/pooling_models/README.md).
- [Generative Scoring API](generative_scoring.md) (`/generative_scoring`)
    - Applicable to [CausalLM models](../../models/generative_models.md) (task `"generate"`).
    - Computes next-token probabilities for specified `label_token_ids`.
- [Structured Decisions API](../../models/structured_decisions_models.md#typesafe-system-one-endpoint) (`/v1/systemone`)
    - Applicable to [text generation models](../../models/generative_models.md) with a [chat template](#chat-template).
    - Answers typed questions about a state with a probability for every allowed answer.

## Instrumentator APIs

### Basic APIs

- `/version` - Version information
- `/load` - Server load metrics
- `/v1/models` - List available models
- `/health` - Health check
- `/health_generate` - Generation readiness check, see [below](#generation-readiness-check)

### Generation readiness check

`/health` checks that the API server and engine processes are alive. `/health_generate` also checks that every engine rank can run the model right now. It returns 200 when the server can serve generation, and 503 with a JSON body otherwise:

```json
{"status": "not_ready", "reason": "probe_timeout", "message": "...", "engine_ranks": [1], "timeout_s": 20.0}
```

| Reason | Meaning |
| :---- | :---- |
| `engine_dead` | An engine process has died. |
| `sleeping` | An engine rank is sleeping or paused, e.g. during a weight sync. |
| `probe_timeout` | An engine rank did not answer in time. Its busy loop is blocked, e.g. in a hung collective, or a single step is taking longer than the timeout. |
| `probe_failed` | The GPU probe on an idle engine rank raised an error. |

A busy engine rank is reported ready without extra GPU work. An idle rank runs one dummy forward pass on every worker. For MoE models with data parallelism, idle ranks only check that the engine answers, because a dummy batch outside a DP wave could deadlock.

The `timeout_s` query parameter sets how long to wait for each engine rank before reporting `probe_timeout` (default 20 s), e.g. `/health_generate?timeout_s=10`.

Use `/health_generate` for readiness checks and keep `/health` for liveness checks, so that a sleeping or temporarily slow server is taken out of rotation instead of restarted. `/health_generate` is not authenticated with `--api-key`, like `/health`.

While elastic EP is scaling, the server answers every request, including `/health_generate`, with a 503 and an `{"error": ...}` body instead.

### Metrics APIs

For further details on metrics, please refer to [this page](../../design/metrics.md).

- `/metrics` - Prometheus-compatible metrics HTTP endpoint

### Offline API Documentation

The FastAPI `/docs` endpoint requires an internet connection by default. To enable offline access in air-gapped environments, use the `--enable-offline-docs` flag:

```bash
vllm serve NousResearch/Meta-Llama-3-8B-Instruct --enable-offline-docs
```

### LoRA dynamic loading

LoRA dynamic loading & unloading is enabled in the API server. This should ONLY be used for local development!

- `/v1/load_lora_adapter` - LoRA dynamic loading
- `/v1/unload_lora_adapter` - LoRA dynamic unloading

### Profiling APIs

For further details on profiling vLLM, please refer to [this page](../../contributing/profiling.md).

- `/start_profile` - Start PyTorch profiler (accepts an optional JSON body with `profiler_kwargs` to pass keyword arguments to the underlying profiler)
- `/stop_profile` - Stop PyTorch profiler

### SageMaker APIs

- `/ping` - SageMaker health check
- `/invocations` - SageMaker-compatible endpoint (routes to the same inference functions as `/v1` endpoints)

## Scale-Out APIs

Scale-out APIs are disabled by default on `vllm serve`. Set `--enable-scale-out` to register the endpoints below; `VLLM_SERVER_DEV_MODE=1` also turns it on unless `--disable-scale-out` is passed. The dedicated `vllm launch render` and `vllm serve --tokens-only` modes always register their required endpoints regardless of `--enable-scale-out`.

### Tokens IN <> Tokens OUT APIs

- [Generate API](token_in_token_out.md) (`/inference/v1/generate`)
    - Generate completions from token IDs, optionally with detokenized text (`output_mode`)
- `/inference/v1/abort_requests` - Abort in-flight requests (registered wherever `/inference/v1/generate` is)
- `/abort_requests` - Unauthenticated alias of `/inference/v1/abort_requests` (`--tokens-only` only)

### Renderer APIs

Renderer APIs preprocess completion, chat, and Responses requests without running
inference. They handle tokenization, model-specific prompt formatting, and
multimodal preprocessing, returning prompt token IDs, sampling parameters, and
any processed multimodal inputs for generation.

See the [renderer guide](renderer.md) for setup instructions and examples.

- [Completions Render API](renderer.md) (`/v1/completions/render`)
    - Render completion requests
- [Chat Completions Render API](renderer.md) (`/v1/chat/completions/render`)
    - Render chat completions
- [Responses Render API](renderer.md) (`/v1/responses/render`)
    - Render self-contained Responses requests

### Derenderer APIs

For further details on derenderer APIs, please refer to [this page](derenderer.md).

- [Chat Completions Derender API](derenderer.md) (`/v1/chat/completions/derender`)
    - Derender chat completion requests
- [Completions Derender API](derenderer.md) (`/v1/completions/derender`)
    - Derender completion requests

## Tokenize APIs

- `/tokenize` - Tokenize text
- `/detokenize` - Detokenize tokens
- `/tokenizer_info` - Get comprehensive tokenizer information including chat templates and configuration

## Elastic Expert Parallelism (EEP)

- `/scale_elastic_ep` - Trigger scaling operations
- `/is_scaling_elastic_ep` - Check if scaling is in progress

## Process Checkpoint APIs

For external checkpoint/restore orchestrators, available with `--enable-sleep-mode`. Preparing drains the engine and releases its KV cache and other external state, any number of times. Until `/checkpoint/restore`, new requests get a retryable error and `/health` still returns 200, as while asleep. `--checkpoint-prepare-on-startup` prepares each engine once it starts, so its state is `prepared`, never `running`, until `/checkpoint/restore`. Wait for `/checkpoint/status` to return 200 before capturing. With a KV connector, the engine prepares only if the connector supports it. `NixlConnector` needs `--checkpoint-prepare-on-startup` and does not support push mode. Each restore gives the startup KV engine id a new random suffix, so restored replicas get distinct `remote_engine_id` values and repeated restores do not lengthen it.

- `/checkpoint/prepare` - Start preparing, draining with `?mode=wait` (default), `abort` or `keep`; 200 once started or already preparing, 400 if the engine cannot prepare now
- `/checkpoint/status` - Return the state: 200 once prepared, 503 until then, 500 after a failure
- `/checkpoint/restore` - Bring back released state and serve; 200 if already restoring or serving, 400 while preparing or after a failure

## Server in development mode

When using the flag VLLM_SERVER_DEV_MODE=1, you enable development endpoints.

**SECURITY WARNING: These endpoints should NOT be used in production!**

### Cache Management APIs

- `/reset_prefix_cache` - Reset prefix cache (can disrupt service)
- `/reset_mm_cache` - Reset multimodal cache (can disrupt service)
- `/reset_encoder_cache` - Reset encoder cache (can disrupt service)

### Weight Transfer APIs (RL Training)

For further details on Weight Transfer, please refer to [this page](../../training/weight_updates/README.md).

- `/pause` - Pause generation (causes denial of service)
- `/resume` - Resume generation
- `/is_paused` - Check if generation is paused
- `/abort_requests` - Abort in-flight requests (all in-flight, or the given `request_ids`) without pausing the scheduler
- `/init_weight_transfer_engine` - Initialize weight transfer engine for RLHF
- `/start_weight_update` - Prepares the inference engine for a weight update.
- `/update_weights` - Update model weights (can alter model behavior)
- `/finish_weight_update` - Finalizes the weight update
- `/update_weight_version` - Set the weight version without updating model weights
- `/weight_info` - Get the latest committed weight version
- `/get_world_size` - Get distributed world size

### Collective RPC

- `/collective_rpc` - Execute arbitrary RPC methods on the engine (extremely dangerous)

### Server info

- `/server_info` - Get detailed server configuration

### Sleep Mode APIs

For further details on sleep mode, please refer to [this page](../../features/sleep_mode.md).

- `/sleep` - Put engine to sleep (causes denial of service)
- `/wake_up` - Wake engine from sleep
- `/is_sleeping` - Check if engine is sleeping

## Chat Template

In order for the language model to support chat protocol, vLLM requires the model to include
a chat template in its tokenizer configuration. The chat template is a Jinja2 template that
specifies how roles, messages, and other chat-specific tokens are encoded in the input.

An example chat template for `NousResearch/Meta-Llama-3-8B-Instruct` can be found [here](https://llama.com/docs/model-cards-and-prompt-formats/meta-llama-3/#prompt-template-for-meta-llama-3)

Some models do not provide a chat template even though they are instruction/chat fine-tuned. For those models,
you can manually specify their chat template in the `--chat-template` parameter with the file path to the chat
template, or the template in string form. Without a chat template, the server will not be able to process chat
and all chat requests will error.

```bash
vllm serve <model> --chat-template ./path-to-chat-template.jinja
```

With `--tokenizer-mode cohere`, configure custom templates with
`--chat-template`. This mode rejects template source in HTTP requests,
even when `--trust-request-chat-template` is enabled.

vLLM community provides a set of chat templates for popular models. You can find them under the [examples](../../../examples) directory.

In Hugging Face chat templates, the Rust frontend's `strftime_now` preserves
unknown directives such as `%Q` and a trailing `%` literally. Python's handling
of these formats depends on the platform. Use `%%` for a literal percent sign
on both frontends.

With the inclusion of multi-modal chat APIs, the OpenAI spec now accepts chat messages in a new format which specifies
both a `type` and a `text` field. An example is provided below:

```python
completion = client.chat.completions.create(
    model="NousResearch/Meta-Llama-3-8B-Instruct",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Classify this sentiment: vLLM is wonderful!"},
            ],
        },
    ],
)
```

Most chat templates for LLMs expect the `content` field to be a string, but there are some newer models like
`meta-llama/Llama-Guard-3-1B` that expect the content to be formatted according to the OpenAI schema in the
request. vLLM provides best-effort support to detect this automatically, which is logged as a string like
*"Detected the chat template content format to be..."*, and internally converts incoming requests to match
the detected format, which can be one of:

- `"string"`: A string.
    - Example: `"Hello world"`
- `"openai"`: A list of dictionaries, similar to OpenAI schema.
    - Example: `[{"type": "text", "text": "Hello world!"}]`

If the result is not what you expect, you can set the `--chat-template-content-format` CLI argument
to override which format to use.

### Chat template config

You can set default arguments for a chat template and override them for individual requests.

- **Online serving:** `vllm serve` accepts a JSON object through `--default-chat-template-kwargs`.
  For example, `--default-chat-template-kwargs '{"enable_thinking": false}'` disables thinking
  by default for Qwen3. See [server configuration examples](../../features/reasoning_outputs.md#server-level-default-chat-template-kwargs).
- **Offline inference:** Pass `default_chat_template_kwargs` to `ChatTemplateConfig` when
  creating an `LLM`. See [Chat template defaults](../../models/generative_models.md#chat-template-defaults).

For pooling defaults, see [Pooling models](../../models/pooling_models/README.md#chat-template-config).

#### Argument precedence

Chat template arguments are resolved in the following order, from highest to lowest priority:

1. An explicit top-level request field or `LLM.chat` argument, if its value is not `None`.
2. The same key in the request's `chat_template_kwargs`.
3. A startup default from `--default-chat-template-kwargs` or `ChatTemplateConfig.default_chat_template_kwargs`.
4. A default supplied by the model's configuration, if the renderer loads it.
5. The vLLM fallback for the argument and task.

For example, setting `add_generation_prompt=false` at the top level overrides
`true` in `chat_template_kwargs`. Omitting the field or setting it to `null`
keeps the value from `chat_template_kwargs`.

#### `add_generation_prompt`

`add_generation_prompt` adds a generation prompt to start a new assistant message.
For example, a ChatML template can append `<|im_start|>assistant` followed by a newline.

The default is `true` for generative models.
When `continue_final_message=true`, the default changes to `false`.

#### `continue_final_message`

Setting `continue_final_message=true` leaves the final message open without an
end-of-sequence (EOS) token, allowing the model to continue a prefilled response.
The default is `false`.
`add_generation_prompt` and `continue_final_message` cannot both be `true`.

For example, to continue a partial answer, pass these fields in the request:

```json
{
  "messages": [
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "The answer is "}
  ],
  "continue_final_message": true,
  "add_generation_prompt": false
}
```

Setting `add_generation_prompt` explicitly to `false` also overrides a server
setting of `true`. Omitting it in that case would cause a conflict.

The Responses API determines whether to continue the final message from the
input and sets `add_generation_prompt` to the inverse of `continue_final_message`.

## Ray Serve LLM

Ray Serve LLM enables scalable, production-grade serving of the vLLM engine. It integrates tightly with vLLM and extends it with features such as auto-scaling, load balancing, and back-pressure.

Key capabilities:

- Exposes an OpenAI-compatible HTTP API as well as a Pythonic API.
- Scales from a single GPU to a multi-node cluster without code changes.
- Provides observability and autoscaling policies through Ray dashboards and metrics.

The following example shows how to deploy a large model like DeepSeek R1 with Ray Serve LLM: [examples/ray_serving/ray_serve_deepseek.py](../../../examples/ray_serving/ray_serve_deepseek.py).

Learn more about Ray Serve LLM with the official [Ray Serve LLM documentation](https://docs.ray.io/en/latest/serve/llm/index.html).
