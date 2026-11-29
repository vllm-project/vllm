# Validate and budget inference requests

The [NGINX gateway](gateway.md) limits connection and upload costs and authenticates the caller. Add the checks on this page to constrain the work an accepted request can ask vLLM to do. Apply the limits to the same route and model as the [worked server configuration](README.md#run-vllm-with-least-privilege).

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

One NGINX instance shares its zones across workers. With two active gateways and independent counters, divide both the tenant budget and the pool budget. Each gateway can admit an initial request plus its configured burst and the requests allowed by its sustained rate.

| Limit | Set on each gateway | Combined bound |
| --- | --- | --- |
| Tenant rate and burst | `rate=6r/m` and `burst=1 nodelay` | `2 × (6 + 1 + 1) = 16` requests per minute, reserving at most 65,536 tokens per tenant |
| Pool rate and burst | `rate=15r/m` and `burst=1 nodelay` | `2 × (15 + 1 + 1) = 34` requests per minute, within the single-gateway bound of 35 |
| Active requests per tenant | `limit_conn vllm_active_per_tenant 2;` | 4 active requests per tenant |
| Active requests across the pool | `limit_conn vllm_pool 3;` | 6 active requests across the pool |

Use a shared quota authority if either gateway needs to spend unused quota from the other. In staging, lower the rates on both gateways and check the combined request count using the same enrolled tenant on both. See [NGINX request rate limits](https://nginx.org/en/docs/http/ngx_http_limit_req_module.html).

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

If your installed release lacks these two arguments, keep the gateway's active request cap and consult that release's CLI reference. See [vLLM serve options](../../cli/serve.md).

From the serving host in staging, measure a small representative backend workload before adjusting admission. Start below expected capacity and increase one limit at a time while watching queue time and throughput. The example uses the private listener for a backend measurement. Exercise the mTLS entry point separately to verify gateway limits.

```bash
/opt/vllm/venv/bin/vllm bench serve --backend openai-chat --model chat \
  --tokenizer /srv/models/approved-chat-model \
  --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --dataset-name random --random-input-len 512 --random-output-len 64 \
  --num-prompts 20 --request-rate 1 --max-concurrency 2
```

## Bound the total time spent serving a request

### Bound client upload time at ingress

NGINX starts counting an active request after reading its headers, before buffering the body. Its `client_body_timeout` measures inactivity between reads. Require a server-enforced wall-clock upload limit at the first public ingress before admitting untrusted traffic. Check that it applies while bytes are arriving, that expiration closes the stream and releases the NGINX admission slot, and that clients can reach NGINX only through that ingress. Apply the same requirement to container and cluster deployments. See [NGINX client body timeout](https://nginx.org/en/docs/http/ngx_http_core_module.html#client_body_timeout).

For the same-host deployment, place an Envoy TCP proxy on the public HTTPS port. This example closes each client connection after 120 seconds from TCP acceptance, bounding the time spent in TLS, upload, queueing, generation, and response delivery together. NGINX still terminates mTLS and applies the certificate map, request policy, and quotas. Use one request per HTTP/1.1 connection so each request starts on a fresh connection. Choose a limit that accommodates your approved staging workloads. If you need a separate, shorter upload budget or HTTP connection reuse, use an ingress that enforces a per-request upload deadline.

Keep `listen 127.0.0.1:8443 ssl;` and `keepalive_timeout 0;` in the [NGINX server block](gateway.md#apply-the-gateway-configuration). Leave HTTP/2 and HTTP/3 disabled on this listener. Configure network access rules on the public side of the TCP proxy, where the client address is available. NGINX sees the proxy's loopback address and still authenticates the client's certificate inside TLS.

Save the following as `/etc/envoy/vllm-ingress.yaml`, replacing `192.0.2.10` with the ingress address assigned to the host. Publish only the Envoy listener and keep the NGINX and vLLM listeners on loopback. See [Envoy TCP connection duration](https://www.envoyproxy.io/docs/envoy/latest/api-v3/extensions/filters/network/tcp_proxy/v3/tcp_proxy.proto#envoy-v3-api-field-extensions-filters-network-tcp-proxy-v3-tcpproxy-max-downstream-connection-duration).

```yaml
static_resources:
  listeners:
    - name: public_tls
      address:
        socket_address: { address: 192.0.2.10, port_value: 443 }
      filter_chains:
        - filters:
            - name: envoy.filters.network.tcp_proxy
              typed_config:
                "@type": type.googleapis.com/envoy.extensions.filters.network.tcp_proxy.v3.TcpProxy
                stat_prefix: vllm_ingress
                cluster: nginx_tls
                max_downstream_connection_duration: 120s
  clusters:
    - name: nginx_tls
      type: STATIC
      connect_timeout: 2s
      load_assignment:
        cluster_name: nginx_tls
        endpoints:
          - lb_endpoints:
              - endpoint:
                  address:
                    socket_address: { address: 127.0.0.1, port_value: 8443 }
```

Validate with `envoy --mode validate -c /etc/envoy/vllm-ingress.yaml` and `sudo nginx -t`. Run `envoy --disable-hot-restart -c /etc/envoy/vllm-ingress.yaml` through your service manager under a dedicated unprivileged account. On Linux, grant that service `CAP_NET_BIND_SERVICE` if its account needs it to bind port `443`. Start or reload NGINX and verify that its TLS listener is on loopback before publishing Envoy. Repeat the [gateway staging checks](gateway.md#verify-in-staging) through the public listener. Verify that an ordinary upload that takes longer than a temporarily shortened ingress deadline is disconnected, that NGINX releases the admission slot without forwarding the incomplete body, and that a fresh request succeeds. Restore the production deadline after the check.

### Optionally bound backend queueing and generation separately

To give backend work its own deadline that expires even while a response keeps sending tokens, add a separate Envoy HTTP listener on loopback between NGINX and vLLM. The example allows 60 seconds from forwarding the buffered request, including time waiting in vLLM's queue. See [Envoy stream timeouts](https://www.envoyproxy.io/docs/envoy/latest/faq/configuration/timeouts).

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
envoy --disable-hot-restart -c /etc/envoy/vllm-deadline.yaml
```

Run the second command under the service manager for persistent use. Change only the chat route's `proxy_pass` target to `http://127.0.0.1:8001/v1/chat/completions`, then run `sudo nginx -t && sudo systemctl reload nginx`. Keep upstream retries disabled in NGINX and omit Envoy retry policy. For your own clients, use `curl --max-time 75` or the equivalent SDK deadline to bound the entire client operation, including upload and TLS.

In staging, lower Envoy's `max_stream_duration` and use a normal streaming request. Confirm that events stop when the deadline expires even as tokens arrive, and that running and waiting request counts return to their pre-test baseline. If Envoy already forwarded response headers, expiration terminates the stream. Connection teardown can take slightly longer. Treat an incomplete stream as a failed request. See [Verify streaming and cancellation](monitoring.md#verify-streaming-and-cancellation).

## Scope cached inputs by tenant

Use [dedicated pools](networking.md) for tenants that require isolation. The baseline disables prefix caching. To enable it on a shared instance, create one secret per authenticated tenant and supply it at the gateway. The JSON allowlist above rejects client-supplied `cache_salt`.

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

Run `sudo nginx -t && sudo systemctl reload nginx` before switching the server's `--disable-prefix-caching` to `--enable-prefix-caching`. Run `sudo systemctl daemon-reload && sudo systemctl restart vllm`. Keep salts out of logs. This only scopes the prefix cache. For a multimodal deployment, the worked validation below prevents callers from providing UUIDs by allowing only known content fields. See [Prefix Cache Salting](../../usage/security.md#prefix-cache-timing-side-channel-mitigation-cache-salting) and [Multimodal Media UUID Security](../../usage/security.md#multimodal-media-uuid-security).

## Allow remote images on a separate deployment

Use a reviewed vision model and a separate gateway host name. For example, run its backend on loopback port `8002` and set its chat location's target to `proxy_pass http://127.0.0.1:8002/v1/chat/completions;`. Retain the text-only validator on the original host name.

Serve the example's `/shared-inference-images/` path from a dedicated HTTPS origin. Every asset reachable under that path must be approved for every tenant enrolled on the vision gateway. Enforce this by publishing only approved shared assets to the origin. For private media, use a tenant-aware service that verifies the gateway's authenticated tenant and its authorization for the object before vLLM can fetch it.

In the vision gateway's copy of `chat-policy.js`, replace `validContent()` with the following predicate to allow a message with text and an image from the shared asset path. Use your own approved origin and path.

```javascript
function validContent(content) {
    if (typeof content === "string") {
        return content.length <= 2048;
    }
    if (!Array.isArray(content) || content.length !== 2) {
        return false;
    }
    const textPart = content[0];
    const imagePart = content[1];
    return hasOnly(textPart, ["type", "text"]) && textPart.type === "text"
        && typeof textPart.text === "string" && textPart.text.length <= 2048
        && hasOnly(imagePart, ["type", "image_url"]) && imagePart.type === "image_url"
        && hasOnly(imagePart.image_url, ["url"])
        && typeof imagePart.image_url.url === "string"
        && /^https:\/\/media\.example\.com\/shared-inference-images\/[a-zA-Z0-9_-]{1,128}\.png$/.test(imagePart.image_url.url);
}
```

In the vision handler's `validate()`, add the following after the existing message validation and before serializing the request. This enforces the one-image limit across all messages at the gateway.

```javascript
if (request.messages.filter(message => Array.isArray(message.content)).length > 1) {
    r.return(400, "At most one image is allowed\n");
    return;
}
```

Use a dedicated vision model unit with the [baseline server settings](README.md#run-vllm-with-least-privilege). Use an approved patched vLLM release that supports the limits below, which are available in 0.34.0. Start the unit with `--fail-on-environ-validation` so an unknown `VLLM_*` variable fails startup. Keep `--allowed-local-media-path` unset and omit the switches that enable prompt or multimodal embeddings and per-request processor overrides. Restrict outbound network access to the approved media service. See [Isolate vLLM network traffic](networking.md), [Media domain restrictions](../../usage/security.md#4-restrict-domains-access-for-media-urls), and [Media download and decode limits](../../usage/security.md#5-restrict-media-download-and-decode-sizes).

```systemd
Environment=VLLM_MEDIA_URL_ALLOW_REDIRECTS=0
Environment=VLLM_IMAGE_FETCH_TIMEOUT=5
Environment=VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=4
Environment=VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB=4
Environment=VLLM_MAX_IMAGE_PIXELS=4194304
Environment=VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=16777216
```

```text
--fail-on-environ-validation --disable-prefix-caching \
--allowed-media-domains media.example.com --limit-mm-per-prompt '{"image":1,"video":0,"audio":0}'
```

In staging, verify that an approved shared image works and that a reference outside the shared path is rejected before forwarding. Temporarily lower the download and pixel limits and confirm that ordinary test images over those limits are rejected. Check the origin's publishing policy so tenant-private assets cannot enter the shared path.

## Accept audio uploads from trusted services

Use a dedicated speech server and a private gateway listener reachable only by trusted services. Enroll those services under a dedicated client CA and use their client certificates only in service processes. Issue separate credentials for customer and browser traffic. This recipe relies on the enrolled services to submit a single file and the fixed `speech` model alias.

For customer uploads, put a validator between the authenticated gateway and the speech server. Use a maintained multipart parser with limits on body size, part count, field size, and file size. Require exactly one file, fix the model alias and response format, and bound the output tokens and total work based on the model's audio chunking. Forward a new multipart request containing only the validated fields and server-selected options. Reject client-controlled beam search and extension fields before forwarding. For browser clients, also enforce an approved origin and require an anti-CSRF token or a non-safelisted request header. Keep the speech server reachable only from the validator on that path.

Run the speech server on a separate vLLM unit with `--host 127.0.0.1 --port 8003 --served-model-name speech`. Use an approved patched vLLM release that supports the limits below, which are available in 0.34.0, and start it with `--fail-on-environ-validation`. Set these values and restart the unit. The first cap applies to the uploaded audio file. The next two bound decoding. Set `--max-logprobs 0` for this profile's plain JSON responses.

```systemd
Environment=VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=4
Environment=VLLM_MAX_AUDIO_DECODE_DURATION_S=30
Environment=VLLM_MAX_AUDIO_DECODE_BYTES=8388608
Environment=VLLM_MAX_N_SEQUENCES=1
```

Adapt the [mTLS gateway](gateway.md) for the private speech listener. Bind it to the private address, use the dedicated speech CA and a map of enrolled speech service certificates, and budget its rate and active request limits separately from chat. Copy the exact chat location as `location = /v1/audio/transcriptions`, and change its `$request_uri` comparison to `/v1/audio/transcriptions`. Preserve request buffering, the limit on content encoding, and the request ID header. If you added `js_access` and `proxy_set_body` to the chat configuration, omit them from this trusted-service location. The directives below preserve the multipart boundary and require a service header that browsers cannot send cross-origin without an approved preflight. Keep the `POST` method check and leave browser CORS disabled on this listener.

```nginx
# In http
map $http_content_type $vllm_multipart {
    default 0;
    "~*^multipart/form-data;[ ]*boundary=.+" 1;
}

# In the transcription location, replacing the JSON content check and header
if ($http_origin != "") { return 403; }
if ($http_x_vllm_speech_client != "service") { return 403; }
if ($vllm_multipart = 0) { return 415; }
client_max_body_size 5m;
proxy_set_header Content-Type $http_content_type;
proxy_pass http://127.0.0.1:8003/v1/audio/transcriptions;
```

Validate and reload NGINX with `sudo nginx -t && sudo systemctl reload nginx`. Use an enrolled test service certificate and an approved short audio file to check the route. Verify that a customer certificate, a request with an `Origin` header, or a request missing the service header is rejected before reaching vLLM. Lower the staging size or duration limit so you can verify rejections with small files. See [Speech to text](../../serving/online_serving/speech_to_text.md).

```bash
curl --fail-with-body --cacert speech-gateway-ca.pem \
  --cert speech-client.pem --key speech-client-key.pem \
  --header 'X-VLLM-Speech-Client: service' \
  --form 'file=@short.wav' --form 'model=speech' \
  https://speech.example.com/v1/audio/transcriptions
```
