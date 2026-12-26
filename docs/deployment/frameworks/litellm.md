# LiteLLM

[LiteLLM](https://github.com/BerriAI/litellm) call all LLM APIs using the OpenAI format [Bedrock, Huggingface, VertexAI, TogetherAI, Azure, OpenAI, Groq etc.]

LiteLLM manages:

- Translate inputs to provider's `completion`, `embedding`, and `image_generation` endpoints
- [Consistent output](https://docs.litellm.ai/docs/completion/output), text responses will always be available at `['choices'][0]['message']['content']`
- Retry/fallback logic across multiple deployments (e.g. Azure/OpenAI) - [Router](https://docs.litellm.ai/docs/routing)
- Set Budgets & Rate limits per project, api key, model [LiteLLM Proxy Server (LLM Gateway)](https://docs.litellm.ai/docs/simple_proxy)

And LiteLLM supports all models on VLLM.

## Prerequisites

Set up the vLLM and litellm environment:

```bash
pip install vllm litellm
```

## Deploy

### Chat completion

1. Start the vLLM server with the supported chat completion model, e.g.

    ```bash
    vllm serve qwen/Qwen1.5-0.5B-Chat
    ```

1. Call it with litellm:

??? code

    ```python
    import litellm 

    messages = [{"content": "Hello, how are you?", "role": "user"}]

    # hosted_vllm is prefix key word and necessary
    response = litellm.completion(
        model="hosted_vllm/qwen/Qwen1.5-0.5B-Chat", # pass the vllm model name
        messages=messages,
        api_base="http://{your-vllm-server-host}:{your-vllm-server-port}/v1",
        temperature=0.2,
        max_tokens=80,
    )

    print(response)
    ```

### Embeddings

1. Start the vLLM server with the supported embedding model, e.g.

    ```bash
    vllm serve BAAI/bge-base-en-v1.5
    ```

1. Call it with litellm:

```python
from litellm import embedding   
import os

os.environ["HOSTED_VLLM_API_BASE"] = "http://{your-vllm-server-host}:{your-vllm-server-port}/v1"

# hosted_vllm is prefix key word and necessary
# pass the vllm model name
embedding = embedding(model="hosted_vllm/BAAI/bge-base-en-v1.5", input=["Hello world"])

print(embedding)
```

## Architecture

LiteLLM can sit in front of vLLM in two ways:

- **Python SDK** — your application imports `litellm` and calls `litellm.completion()` / `litellm.embedding()` directly, as in the examples below. LiteLLM translates the request and sends it to the vLLM server's OpenAI-compatible endpoint. There is no extra server to run.
- **LiteLLM Proxy Server (LLM gateway)** — a separate server (default port `4000`) that exposes one OpenAI-compatible endpoint to many clients and routes each request to a configured backend. Clients send the proxy's `model_name`; the proxy maps it to a deployment in its `config.yaml`.

In both cases vLLM does the inference and LiteLLM does not change vLLM engine behavior. The `hosted_vllm/` prefix tells LiteLLM to route to a hosted vLLM OpenAI-compatible server at `api_base`; the part after the prefix is the model name the vLLM server serves. (The older `vllm/` prefix, for in-process SDK usage, is deprecated in the LiteLLM docs.) LiteLLM lists `/chat/completions`, `/embeddings`, `/completions`, `/rerank`, and `/audio/transcriptions` as supported endpoints for this provider.

## When to choose LiteLLM

Choose LiteLLM when you need a layer above one or more model endpoints:

- One OpenAI-format client interface across vLLM and hosted providers (for example, fall back from a self-hosted model to a hosted API, or switch providers without changing application code).
- Load balancing, retries, and fallbacks across multiple vLLM replicas or deployments (see the proxy example below).
- Per-key / per-team budgets, rate limits, and spend tracking through the proxy's virtual keys. These proxy features need a database (`DATABASE_URL`) so LiteLLM can read spend; a plain SDK call does not provide them.

Stay with a plain vLLM endpoint when a single application talks to a single vLLM deployment: vLLM already serves an OpenAI-compatible API, so adding LiteLLM only adds a hop and another component to operate. Likewise, if you only need to spread traffic across identical vLLM replicas and already have a load balancer or Kubernetes Service in front of them, that may be enough; LiteLLM earns its place when routing decisions need to be model-aware (different models/providers, per-deployment `rpm`/`tpm`, fallbacks to a different model group) or when you need its keys, budgets, and spend logs.

## Example: LiteLLM Proxy in front of two vLLM replicas

This config exposes one client-facing model name, `my-model`, backed by two vLLM servers serving the same model. Giving both entries the same `model_name` makes them deployments of one model group, and the proxy's router load-balances across them (`simple-shuffle` by default; `least-busy`, `latency-based-routing`, and others are available under `router_settings.routing_strategy`). Set `rpm` per deployment if you want routing to respect a requests-per-minute budget for each replica.

```yaml
# config.yaml
model_list:
  - model_name: my-model
    litellm_params:
      model: hosted_vllm/qwen/Qwen1.5-0.5B-Chat  # hosted_vllm/ prefix + served model name
      api_base: http://vllm-replica-1:8000/v1
      # api_key: os.environ/HOSTED_VLLM_API_KEY  # only if the vLLM server requires a key
      rpm: 600
  - model_name: my-model
    litellm_params:
      model: hosted_vllm/qwen/Qwen1.5-0.5B-Chat
      api_base: http://vllm-replica-2:8000/v1
      rpm: 600

router_settings:
  routing_strategy: simple-shuffle
  num_retries: 2

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY  # admin key for the proxy

litellm_settings:
  callbacks: ["prometheus"]  # expose proxy metrics on /metrics
```

Start each vLLM replica first (for example `vllm serve qwen/Qwen1.5-0.5B-Chat --port 8000` on each host), then start the proxy:

```bash
litellm --config /path/to/config.yaml
```

Clients then call the proxy (default `http://localhost:4000`) with `model="my-model"` and the proxy key, using any OpenAI-compatible client; they never see the replica addresses or the `hosted_vllm/` prefix. To add a fallback to a different model group, or to mix in a hosted provider, add another `model_list` entry and configure `router_settings.fallbacks` — see the LiteLLM routing docs linked above.

## Verify and monitor

1. Check each vLLM replica directly first, so a proxy error is not confused with a backend error:

    ```bash
    curl http://vllm-replica-1:8000/v1/models
    ```

    The returned model `id` must match the name after `hosted_vllm/` in `config.yaml`.

2. Send a chat completion through the proxy and confirm the response content:

    ```bash
    curl http://localhost:4000/chat/completions \
      -H "Content-Type: application/json" \
      -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
      -d '{
        "model": "my-model",
        "messages": [{"role": "user", "content": "Hello, how are you?"}]
      }'
    ```

    Repeat the request and check the `model_id` in the response headers to confirm requests are being distributed across deployments.

3. Watch both layers' metrics. With the `prometheus` callback enabled above, the proxy exposes Prometheus metrics (request, token, spend, and budget series) on `http://localhost:4000/metrics`; with multiple proxy workers, set `PROMETHEUS_MULTIPROC_DIR` so workers report a combined view. That tells you about gateway traffic, keys, and spend — not GPU-side health. For the vLLM side (time to first token, inter-token latency, waiting requests, KV-cache usage), scrape each replica's own metrics as described in [Production Metrics](../../usage/metrics.md), and compare against a plain-vLLM baseline so you can see what the extra hop costs.

For details, see the tutorial [Using vLLM in LiteLLM](https://docs.litellm.ai/docs/providers/vllm).
