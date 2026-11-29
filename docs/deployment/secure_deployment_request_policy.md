# Validate and budget inference requests

The [NGINX gateway](secure_deployment_gateway.md) limits connection and upload costs and authenticates the caller. Add the checks on this page to constrain the work an accepted request can ask vLLM to do. Apply the limits to the same route and model as the [worked server configuration](secure_deployment.md#run-vllm-with-least-privilege).

## Validate JSON before forwarding

Install the NGINX njs module compatible with your NGINX package. This example requires njs 0.9.9 or later for `js_access` and `readRequestJSON()`. On Debian or Ubuntu systems with the official NGINX package repository configured, use the following commands. If your package has already loaded the module, keep its existing load directive. See [Install njs](https://nginx.org/en/docs/njs/install.html).

```bash
sudo apt-get install nginx-module-njs
sudo install -d -o root -g root -m 0755 /etc/nginx/vllm
```

Add `load_module modules/ngx_http_js_module.so;` to the main context of `/etc/nginx/nginx.conf` if the package did not load it. Use the module path provided by your package.

Save the following as `/etc/nginx/vllm/chat-policy.js`. This example allows a single prompt, up to 16 text messages, and one output sequence. It supplies a 256-token output limit when the caller omits one. The server independently caps the output at 512 tokens and enforces a 4096-token context, including chat template overhead. Adjust the character limits and token limits separately. See the [njs request reference](https://nginx.org/en/docs/njs/reference.html).

```javascript
const chatKeys = ["model", "messages", "max_completion_tokens", "n", "stream"];
const messageKeys = ["role", "content"];
const roles = ["system", "user", "assistant"];

function hasOnly(object, keys) {
    return object !== null && typeof object === "object" && !Array.isArray(object)
        && Object.keys(object).every(key => keys.includes(key));
}

function validContent(content) {
    return typeof content === "string" && content.length <= 2048;
}

async function validate(r) {
    let request;
    try {
        request = await r.readRequestJSON();
    } catch (_) {
        r.return(400, "Invalid JSON\n");
        return;
    }

    if (!hasOnly(request, chatKeys) || request.model !== "chat"
        || !Array.isArray(request.messages)
        || request.messages.length < 1 || request.messages.length > 16
        || !request.messages.every(message => hasOnly(message, messageKeys)
            && roles.includes(message.role) && validContent(message.content))
        || (request.n !== undefined && request.n !== 1)
        || (request.stream !== undefined && typeof request.stream !== "boolean")) {
        r.return(400, "Unsupported chat request\n");
        return;
    }

    const maxTokens = request.max_completion_tokens === undefined
        ? 256 : request.max_completion_tokens;
    if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) {
        r.return(400, "Invalid max_completion_tokens\n");
        return;
    }

    request.max_completion_tokens = maxTokens;
    r.variables.vllm_validated_body = JSON.stringify(request);
}

export default { validate };
```

Place these directives in the same `http` context as the gateway configuration.

```nginx
js_import chat_policy from /etc/nginx/vllm/chat-policy.js;
js_var $vllm_validated_body;
```

Add these two directives inside the existing `location = /v1/chat/completions` block. Keep the gateway's existing headers, body limits, and upstream settings. The body-size limit applies before input reaches the JSON parser. The proxy sends the parsed and reserialized body that the policy checked.

```nginx
js_access chat_policy.validate;
proxy_set_body $vllm_validated_body;
```

```bash
sudo nginx -t && sudo systemctl reload nginx
```

This allowlist rejects batch input, raw embeddings, media, client templates and processor overrides, log probability requests, and structured-output schemas before they reach vLLM. If you add routes with batches, bound the total number of inputs and account for every input and output sequence in the request budget. Use separate route policies for capabilities that need more resources.

Check the policy with an enrolled staging certificate. The first command should return `200` once the model is ready. The others should return `400` without an upstream status in the gateway log.

```bash
chat_status() {
  curl --silent --show-error --output /dev/null --write-out '%{http_code}\n' \
    --cacert gateway-ca.pem --cert client.pem --key client-key.pem \
    --header 'Content-Type: application/json' --data "$1" \
    https://inference.example.com/v1/chat/completions
}

chat_status '{"model":"chat","messages":[{"role":"user","content":"Say hello."}]}'
chat_status '{"model":"chat","messages":[{"role":"user","content":"Say hello."}],"n":2}'
chat_status '{"model":"chat","messages":[{"role":"user","content":"Say hello."}],"max_completion_tokens":513}'
```

## Reserve capacity for the whole request

For this profile, charge each admitted request its worst-case 4096 input-plus-output tokens. The limit applies to one input and one output sequence. To budget 65,536 reserved tokens per minute per tenant with two extra requests allowed in a burst, reserve capacity for the first request and the two extra requests before calculating the sustained rate.

```bash
printf '%sr/m\n' "$((65536 / 4096 - 1 - 2))"
```

Replace the per-tenant rate in `limit_req_zone` with `rate=13r/m` and the chat route's limit with `limit_req zone=vllm_per_tenant burst=2 nodelay;`. Keep the gateway's pool-wide active request limit. This conservative bound works without a second tokenizer in the gateway. Recalculate it if the route gains batching, a larger context, or more output sequences.

To enforce a pool-wide rate as well, add this zone in the `http` context and add the second directive alongside the existing per-tenant `limit_req` in the chat location. Both rate limits return `429`. The separate pool-wide active request limit returns `503` when all slots are in use.

```nginx
# In http
limit_req_zone $server_name zone=vllm_pool_rate:1m rate=30r/m;

# In the chat location
limit_req zone=vllm_pool_rate burst=4 nodelay;
```

One NGINX instance shares its zones across workers. With two active gateways and independent counters, set each pool zone to `rate=15r/m`, each pool rate limiter to `burst=2`, and each `limit_conn vllm_pool` to `3`. Set each `limit_conn vllm_active_per_tenant` to `2` for four active requests across both gateways. Independent leaky buckets each allow an initial request. If you need an exact shared burst policy, apply it in one quota authority. See [NGINX request rate limits](https://nginx.org/en/docs/http/ngx_http_limit_req_module.html).

Run `sudo nginx -t && sudo systemctl reload nginx` after changing the zones or gates.

Bound the vLLM queue as a second line of defense. Append the following flags to the systemd unit's `ExecStart`. Tune the values with staging load. The queued request limit covers in-flight and waiting requests. The queued token limit estimates prefill backlog. Scheduler iteration settings such as `--max-num-seqs` control engine scheduling separately.

```text
--max-num-queued-reqs 12 --max-num-queued-tokens 16384
```

```bash
sudo systemd-analyze verify /etc/systemd/system/vllm.service
sudo systemctl daemon-reload
sudo systemctl restart vllm
```

If your installed release lacks these two arguments, keep the gateway's active request cap and consult that release's CLI reference. See [vLLM serve options](../cli/serve.md).

From the serving host in staging, measure a small representative backend workload before adjusting admission. Start below expected capacity and increase one limit at a time while watching queue time and throughput. The example uses the private listener for a backend measurement. Exercise the mTLS entry point separately to verify gateway limits.

```bash
/opt/vllm/venv/bin/vllm bench serve --backend openai-chat --model chat \
  --tokenizer /srv/models/approved-chat-model \
  --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --dataset-name random --random-input-len 512 --random-output-len 64 \
  --num-prompts 20 --request-rate 1 --max-concurrency 2
```

## Bound the total time spent serving a request

The NGINX read and send timeouts bound inactivity between operations. For a server-enforced deadline that also expires while a response keeps sending tokens, add an Envoy hop on loopback between NGINX and vLLM. The example allows 60 seconds from forwarding the buffered request, including time waiting in vLLM's queue. NGINX still handles upload limits and authentication. See [Envoy stream timeouts](https://www.envoyproxy.io/docs/envoy/latest/faq/configuration/timeouts).

Save this as `/etc/envoy/vllm-deadline.yaml` for an installed Envoy binary. Run Envoy under a dedicated unprivileged service account and keep port `8001` on loopback.

```yaml
static_resources:
  listeners:
    - name: private_chat
      address:
        socket_address: { address: 127.0.0.1, port_value: 8001 }
      filter_chains:
        - filters:
            - name: envoy.filters.network.http_connection_manager
              typed_config:
                "@type": type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager
                stat_prefix: vllm_deadline
                stream_idle_timeout: 30s
                route_config:
                  name: private_chat
                  virtual_hosts:
                    - name: vllm
                      domains: ["*"]
                      routes:
                        - match:
                            path: /v1/chat/completions
                            headers:
                              - name: ":method"
                                string_match: { exact: POST }
                          route:
                            cluster: vllm
                            timeout: 0s
                            max_stream_duration:
                              max_stream_duration: 60s
                http_filters:
                  - name: envoy.filters.http.router
                    typed_config:
                      "@type": type.googleapis.com/envoy.extensions.filters.http.router.v3.Router
  clusters:
    - name: vllm
      type: STATIC
      connect_timeout: 2s
      load_assignment:
        cluster_name: vllm
        endpoints:
          - lb_endpoints:
              - endpoint:
                  address:
                    socket_address: { address: 127.0.0.1, port_value: 8000 }
```

```bash
envoy --mode validate -c /etc/envoy/vllm-deadline.yaml
envoy -c /etc/envoy/vllm-deadline.yaml
```

Run the second command under the service manager for persistent use. Change only the chat route's `proxy_pass` target to `http://127.0.0.1:8001/v1/chat/completions`, then run `sudo nginx -t && sudo systemctl reload nginx`. Keep upstream retries disabled in NGINX and omit Envoy retry policy. For your own clients, use `curl --max-time 75` or the equivalent SDK deadline to bound the entire client operation, including upload and TLS.

In staging, lower Envoy's `max_stream_duration` and use a normal streaming request. Confirm that events stop when the deadline expires even as tokens arrive, and that running and waiting request counts return to their pre-test baseline. If Envoy already forwarded response headers, expiration terminates the stream. Connection teardown can take slightly longer. Treat an incomplete stream as a failed request. See [Verify streaming and cancellation](secure_deployment_monitoring.md#verify-streaming-and-cancellation).

## Scope cached inputs by tenant

Use [dedicated pools](secure_deployment_network.md) for tenants that require isolation. The baseline disables prefix caching. To enable it on a shared instance, create one secret per authenticated tenant and supply it at the gateway. The JSON allowlist above rejects client-supplied `cache_salt`.

Make a root-readable NGINX map include for the `tenant-a` tenant. Use `sudoedit` to add other entries and preserve existing salts during reloads.

```bash
sudo install -d -o root -g root -m 0755 /etc/nginx/vllm
sudo sh -c 'umask 077; set -C; salt=$(openssl rand -hex 32) &&
  printf "tenant-a %s;\n" "$salt" > /etc/nginx/vllm/tenant-salts.map'
```

Add the map in the `http` context.

```nginx
map $vllm_tenant $vllm_tenant_salt {
    default "";
    include /etc/nginx/vllm/tenant-salts.map;
}
```

In the JavaScript handler, add this check immediately before serializing `request`.

```javascript
const salt = r.variables.vllm_tenant_salt;
if (!salt) {
    r.return(503, "Tenant cache policy unavailable\n");
    return;
}
request.cache_salt = salt;
```

Run `sudo nginx -t && sudo systemctl reload nginx` before switching the server's `--disable-prefix-caching` to `--enable-prefix-caching`. Run `sudo systemctl daemon-reload && sudo systemctl restart vllm`. Keep salts out of logs. This only scopes the prefix cache. For a multimodal deployment, the worked validation below prevents callers from providing UUIDs by allowing only known content fields. See [Prefix Cache Salting](../usage/security.md#prefix-cache-timing-side-channel-mitigation-cache-salting) and [Multimodal Media UUID Security](../usage/security.md#multimodal-media-uuid-security).

## Allow remote images on a separate deployment

Use a reviewed vision model and a separate gateway host name with a tighter media policy. For example, run its backend on loopback port `8002` and set its chat location's target to `proxy_pass http://127.0.0.1:8002/v1/chat/completions;`. Retain the text-only validator on the original host name. In the vision gateway's copy of `chat-policy.js`, replace `validContent()` with the following predicate to allow a message with text and an image from a controlled HTTPS image service. Use your own controlled asset origin and path.

```javascript
function validContent(content) {
    if (typeof content === "string") {
        return content.length <= 2048;
    }
    if (!Array.isArray(content) || content.length !== 2) {
        return false;
    }
    const [textPart, imagePart] = content;
    return hasOnly(textPart, ["type", "text"]) && textPart.type === "text"
        && typeof textPart.text === "string" && textPart.text.length <= 2048
        && hasOnly(imagePart, ["type", "image_url"]) && imagePart.type === "image_url"
        && hasOnly(imagePart.image_url, ["url"])
        && typeof imagePart.image_url.url === "string"
        && /^https:\/\/media\.example\.com\/images\/[a-zA-Z0-9_-]{1,128}\.png$/.test(imagePart.image_url.url);
}
```

In the vision handler's `validate()`, add the following after the existing message validation and before serializing the request. This enforces the one-image limit across all messages at the gateway.

```javascript
if (request.messages.filter(message => Array.isArray(message.content)).length > 1) {
    r.return(400, "At most one image is allowed\n");
    return;
}
```

Use a dedicated vision model unit. Add these settings and flags to that unit, replacing the origin with the same one used by the gateway. Keep `--allowed-local-media-path` unset and omit the switches that enable prompt or multimodal embeddings and per-request processor overrides. The separate network egress policy should only allow the approved media destination. See [Isolate vLLM network traffic](secure_deployment_network.md), [Media domain restrictions](../usage/security.md#4-restrict-domains-access-for-media-urls), and [Media download and decode limits](../usage/security.md#5-restrict-media-download-and-decode-sizes).

```systemd
Environment=VLLM_MEDIA_URL_ALLOW_REDIRECTS=0
Environment=VLLM_IMAGE_FETCH_TIMEOUT=5
Environment=VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=4
Environment=VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB=4
Environment=VLLM_MAX_IMAGE_PIXELS=4194304
Environment=VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=16777216
```

```text
--allowed-media-domains media.example.com --limit-mm-per-prompt '{"image":1,"video":0,"audio":0}'
```

### Accept direct audio uploads on a separate route

Use a dedicated speech server, for example a separate vLLM unit with `--host 127.0.0.1 --port 8003 --served-model-name speech`. Add these lines to its service unit and reload it. The first cap applies to the uploaded audio file. The others bound decoding.

```systemd
Environment=VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=4
Environment=VLLM_MAX_AUDIO_DECODE_DURATION_S=30
Environment=VLLM_MAX_AUDIO_DECODE_BYTES=8388608
```

For that server only, copy the gateway's exact chat location as an exact `POST /v1/audio/transcriptions` location. Change both the `$request_uri` comparison and the upstream path to `/v1/audio/transcriptions`. Keep mTLS, the allowlist, admission limits, and request buffering. Omit the chat JSON media check, `js_access`, and `proxy_set_body` in the speech location. The following directives accept multipart form uploads and preserve the boundary parameter required to parse them.

```nginx
# In http
map $http_content_type $vllm_multipart {
    default 0;
    "~*^multipart/form-data;[ ]*boundary=.+" 1;
}

# In the transcription location, replacing the JSON content check and header
if ($vllm_multipart = 0) { return 415; }
client_max_body_size 5m;
proxy_set_header Content-Type $http_content_type;
proxy_pass http://127.0.0.1:8003/v1/audio/transcriptions;
```

Validate and reload NGINX with `sudo nginx -t && sudo systemctl reload nginx`. Use an enrolled test client, an approved short audio file, and the speech model alias to check the route. Lower the staging size or duration limit so you can verify rejections with small files. See [Speech to text](../serving/online_serving/speech_to_text.md).

```bash
curl --fail-with-body --cacert gateway-ca.pem --cert client.pem --key client-key.pem \
  --form 'file=@short.wav' --form 'model=speech' \
  https://speech.example.com/v1/audio/transcriptions
```
