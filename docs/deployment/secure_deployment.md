# Deploy vLLM securely

Expose inference through an authenticated HTTPS gateway and keep vLLM on a private network. The gateway controls who can call each API and how much work each caller can submit. Network policy keeps callers away from the backend, worker, and management interfaces. Apply both controls even when the API is internal if clients cross a trust boundary.

This guide uses the Python HTTP server (`vllm serve`) and a text-only chat API as a starting point. Adapt the gateway policy to the endpoints and input types your application needs. For the project's deployment assumptions and interface-specific details, see the [security guide](../usage/security.md).

## 1. Isolate vLLM and its workers

```mermaid
flowchart TB
    Client[Inference clients] -->|HTTPS| Gateway[API gateway]
    Gateway -->|Private inference connection| Server[vLLM HTTP server]
    Server <-->|Isolated worker network| Workers[Workers and KV cache peers]
    Collector[Private monitoring collector] -->|Health and metrics| Server
```

- **Same host.** Bind the HTTP server to `127.0.0.1` when the gateway shares its network namespace. Run both services on a trusted host. Loopback is reachable by other processes in that namespace.
- **Separate hosts or containers.** Give the server a private listener reachable only by the gateway and approved operational clients. Use firewalls, security groups, or an enforced Kubernetes NetworkPolicy. In Kubernetes, pair an internal `ClusterIP` Service with policies that allow ingress only from the gateway, monitoring, and any approved probes. When the gateway and vLLM share a private Docker network, publish only the gateway's port. Encrypt traffic across hosts and verify the backend's identity with TLS. Use mutual TLS when the backend also needs to authenticate the gateway. See [Using Kubernetes](k8s.md) and [Using Docker](docker.md).
- **Workers and peers.** Restrict distributed, Ray, KV transfer, and gRPC listeners to the hosts and workloads that need them. HTTP binding and authentication apply to the HTTP server. Worker listeners can bind separately, including on a single host. Configure `VLLM_HOST_IP` for the private worker network where applicable, enforce isolation with network policy, and check listening addresses and reachability after deployment. See [Inter-Node Communication](../usage/security.md#inter-node-communication) and the [gRPC interface](../usage/security.md#grpc-interface).
- **Outbound traffic.** Allow only the destinations the deployment needs, such as artifact registries during provisioning, approved peers, and explicitly enabled media or tool services. Enforce egress rules that block cloud metadata endpoints and restrict access to private services to named dependencies. Account for both IPv4 and IPv6 where enabled.

## 2. Configure the gateway

Terminate TLS, authenticate callers, and authorize each request for its route and model. Issue credentials per caller or tenant so that you can revoke credentials and attribute usage. Match explicit HTTP methods and paths, apply the policy to the path you actually forward, and deny unmatched requests. This example exposes one inference route and optionally enables model discovery.

| Listener | Method and path | Who can use it |
| --- | --- | --- |
| Client-facing HTTPS | `POST /v1/chat/completions` | Authenticated callers authorized for the served model |
| Client-facing HTTPS | `GET /v1/models` | Authenticated callers, only if your clients need model discovery and can see the returned model list |
| Private operational access | `GET /health`, `GET /metrics` | Approved probes and monitoring systems, scoped to the routes they need |

Keep administrative operations, debug endpoints, and other inference routes off the client-facing listener. The built-in `--api-key` or `VLLM_API_KEY` setting is an additional shared bearer check on selected routes. See [API Key Authentication Limitations](../usage/security.md#api-key-authentication-limitations).

Network rules limit who can reach the HTTP listener. Give probes and collectors direct access only if you trust them with access to that listener. To restrict them to specific paths, route them through a private HTTP proxy with its own allowlist.

If you enable `VLLM_API_KEY`, inject a separate backend credential through your secret manager and configure the gateway to send it after authenticating the caller. Keep client and backend credentials out of logs and rotate them independently. Replace client-supplied identity and forwarding headers at the trust boundary. Accept forwarded identity or addresses only from trusted proxies. Generate request IDs at the gateway or validate their format and length before logging or forwarding them.

### Middleware and browser clients

Keep route authorization, request limits, and overload handling at the gateway so they take effect before requests reach vLLM. The Python server's `--middleware` option imports code into the server process. Use only reviewed middleware from pinned packages. Check the middleware order and confirm that early rejection, streaming, disconnects, and error handling preserve the gateway's policy. See the [`vllm serve` options](../cli/serve.md).

Keep cross-origin browser access disabled unless it is needed. For cross-origin clients, configure explicit CORS origins, methods, and headers at the gateway. Handle preflight `OPTIONS` requests there and continue to require authentication and authorization for the underlying API requests.

## 3. Start with a minimal server configuration

Run the service as a dedicated, unprivileged user. Use an approved vLLM release or image digest and a reviewed, pinned model snapshot. Keep weights and configuration read-only where possible, and keep writable cache directories private to the service. Prefer `safetensors` weights and leave `--trust-remote-code` disabled. If your model requires custom code, review and pin its code separately from the weights and tokenizer. See [Cache Directory Security](../usage/security.md#cache-directory-security).

The following example assumes a gateway in the same network namespace and a local snapshot of a text-only chat model with a chat template. Replace the model path and size limits for your workload.

```bash
VLLM_SERVER_DEV_MODE=0 VLLM_MAX_N_SEQUENCES=1 \
  vllm serve /srv/models/approved-chat-model \
    --served-model-name chat \
    --host 127.0.0.1 \
    --port 8000 \
    --load-format safetensors \
    --disable-fastapi-docs \
    --max-model-len 4096 \
    --override-generation-config '{"max_new_tokens":512}'
```

`--max-model-len` bounds the combined input and output context. The `max_new_tokens` override sets a server-side output cap for this chat deployment. `VLLM_MAX_N_SEQUENCES=1` caps `n` at one generated sequence per input on supported routes. `--disable-fastapi-docs` disables the API schema and documentation UI. See the [`vllm serve` options](../cli/serve.md) and [environment variables](../configuration/env_vars.md).

Keep development mode and profiling disabled in production. Leave scale-out routes and tokenizer introspection off unless needed. Keep `--trust-request-chat-template` and dynamic LoRA updates disabled for deployments exposed to untrusted clients. Restrict `VLLM_PLUGINS` to reviewed plugins required by the deployment. See [Dynamic LoRA Loading](../usage/security.md#dynamic-lora-loading) and [Endpoint Plugins](../usage/security.md#endpoint-plugins).

Leave tool servers off unless the deployment needs them. Review the permissions and egress of any tool executor separately from inference, and keep demo tools out of production. See [Tool Server and MCP Security](../usage/security.md#tool-server-and-mcp-security).

## 4. Limit the cost of each request

A request can use CPU before it reaches the GPU, and a single request can submit several inputs or generate several outputs. Use limits at each stage to reduce the risk of denial of service (DoS).

| Stage | Enforce at the gateway or application |
| --- | --- |
| Connection and upload | Accept only content types the route needs. Limit header and body sizes, concurrent connections, and header and body read times. Enforce the byte limit as data arrives, including for requests without a declared length. If you accept compressed bodies, bound the expanded size too. Reject oversized bodies with `413`. |
| Request validation | Bound message lengths, batch items, output sequences (`n`), and input and output tokens. Set a bounded default when clients omit the output cap. For endpoints that support them, limit media and costly optional work such as log probabilities or structured output. Validate cheap byte and item limits before expensive operations such as token counting. |
| Admission | Enforce burst and sustained request limits per authenticated caller or tenant, plus aggregate limits for the model pool. Account for input tokens and requested output tokens across the whole batch when possible. Cap in-flight requests and queue size or queue wait. Return `429` for caller quota limits and `503` when the service is temporarily at capacity. Coordinate limits across replicas when they share a budget. |
| Streaming and completion | Apply both an idle timeout and a total request deadline that includes queue time. Preserve server-sent events when streaming and cap concurrent streams. Propagate client disconnects and timeouts, and verify that upstream work and admission slots are released. Bound retries and avoid replaying a generation after streaming has begun. |

Choose limits with representative staging traffic and capacity measurements. `--max-num-seqs` and `--max-num-batched-tokens` control work in a scheduler iteration. Maintain independent admission limits for HTTP clients and queued work. For internet-facing gateways, use your provider's network-layer DDoS protection as well as the application limits above. See [Request Parameter Resource Limits](../usage/security.md#request-parameter-resource-limits).

### Multimodal inputs

For a text-only API, reject media, raw embeddings, and preprocessing overrides at the gateway. For untrusted callers, leave `--allowed-local-media-path` unset and keep `--enable-prompt-embeds`, `--enable-mm-embeds`, and `--trust-request-mm-kwargs` disabled.

If you accept remote media, use `--allowed-media-domains` with specific approved hosts, disable redirects with `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0`, and restrict egress independently. Use `--limit-mm-per-prompt` to cap media items for each modality and a request-wide cap for routes that accept batches. Set positive download and decode limits sized for your workload, including the request-wide byte budgets, and apply size and duration limits to direct uploads. See [media domain restrictions](../usage/security.md#4-restrict-domains-access-for-media-urls) and [media download and decode limits](../usage/security.md#5-restrict-media-download-and-decode-sizes).

### Tenant and cache isolation

Run dedicated vLLM instances for tenants that require isolation. A shared instance schedules work together and shares caches. For tenants that share an instance, have the gateway overwrite caller-supplied `cache_salt` values with a secret scoped to the authenticated tenant where the route supports salting. Strip client-supplied multimodal UUIDs or scope them to the tenant before forwarding. Prefix cache salting addresses prefix reuse. Apply media UUID policy separately for the multimodal caches. See [Multi-Tenant Deployments](../usage/security.md#multi-tenant-deployments) and [Multimodal Media UUID Security](../usage/security.md#multimodal-media-uuid-security).

## 5. Monitor and respond

Keep `/metrics` and health endpoints private. Scrape `/metrics` from an approved Prometheus collector, and use separate gateway metrics for rejected traffic. Establish a baseline under representative load and alert on sustained changes.

| Signal | What to watch |
| --- | --- |
| Gateway decisions | Spikes in authentication failures, oversized requests (`413`), quota rejections (`429`), and capacity errors (`503`). Compare with admitted volume and tenant usage. |
| Queues and latency | Growing `vllm:num_requests_waiting` or queue time (`vllm:request_queue_time_seconds`) alongside slower first tokens (`vllm:time_to_first_token_seconds` for generation) or higher end-to-end latency. |
| Resource pressure | High `vllm:kv_cache_usage_perc` with rising latency or queue time, host and GPU memory pressure, worker restarts, and out-of-memory events. |

Record the gateway request ID, authenticated caller or tenant as appropriate, route, status, timing, and quota decision. Keep authorization headers, secrets, prompt and response content, raw URLs and query strings, and media out of routine telemetry. Leave `--enable-log-requests`, `--enable-log-outputs`, and `VLLM_DEBUG_LOG_API_SERVER_RESPONSE` disabled. If the gateway provides your access logs, disable Uvicorn access logging with `--disable-uvicorn-access-log`.

Use bounded label values such as a known route or status class for metrics. Keep individual request IDs in access-controlled logs, restrict access to logs and traces, and set retention limits. See [Production Metrics](../usage/metrics.md).

Prepare to throttle a tenant, revoke credentials, or remove an affected replica from service. Review [vLLM security advisories](https://github.com/vllm-project/vllm/security/advisories), upgrade to patched releases, and repeat the checks below after changes to routes, proxies, model artifacts, or deployment topology. Report suspected vLLM vulnerabilities privately through the [project's reporting process](../usage/security.md#reporting-security-vulnerabilities).

## Verify before accepting traffic

Use a staging deployment and small, ordinary requests. Set low test limits to exercise the rejection paths.

For a gateway using bearer authentication, set `CLIENT_TOKEN` to a short-lived staging credential and replace the example URL with your gateway's URL. Send a chat request and verify that the response comes from the expected model. If you allow streaming, repeat with `"stream":true` and add `--no-buffer` to curl to check that events arrive incrementally.

```bash
printf 'Authorization: Bearer %s\n' "$CLIENT_TOKEN" | curl --fail-with-body \
  --header @- \
  --header 'Content-Type: application/json' \
  --data '{"model":"chat","messages":[{"role":"user","content":"Say hello."}],"max_completion_tokens":16}' \
  https://inference.example.com/v1/chat/completions
```

- From a client network, verify that missing or invalid credentials are rejected. With valid inference credentials, verify that a route outside the allowlist such as `/metrics` is denied.
- Check that direct HTTP and worker connections from client networks are blocked. Confirm that approved probes and collectors still work.
- Verify that the gateway rejects requests above its configured body, token, or caller limits, and responds predictably when its admission queue fills. Confirm that another caller within quota can still send a request while the first caller is throttled.
- Cancel an ordinary streaming request, then verify that upstream work stops, capacity returns, and a subsequent request succeeds.
- Check that the gateway and vLLM record the expected telemetry. Use a harmless test string in a prompt and verify that routine logs and traces omit it.
