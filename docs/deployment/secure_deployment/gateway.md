# Configure an NGINX gateway for vLLM

This example uses NGINX Open Source to expose one text chat endpoint over
HTTPS. NGINX authenticates clients with mutual TLS (mTLS), limits requests per
tenant, and forwards admitted requests to the Python vLLM server at
`127.0.0.1:8000`. Start vLLM with the `chat` model alias and the text-only model
settings in [Run vLLM with least privilege](README.md#run-vllm-with-least-privilege).

Run NGINX and vLLM in the same trusted network namespace. Publish only the
HTTPS ingress that enforces the [total upload deadline](request_policy.md#bound-client-upload-time-at-ingress).
Keep `/health` and `/metrics` on the private backend for
trusted, network-local probes and collectors. For a route-scoped private
listener, see [Give remote collectors access to metrics only](networking.md#give-remote-collectors-access-to-metrics-only).

## Configure TLS and tenant identity

Provision a server certificate for your gateway hostname and a separate,
dedicated client CA. In this example that CA issues leaf client certificates
directly, and each leaf certificate has a unique serial number under that
issuer. Put only that CA in the client trust file. Give each caller its own
client certificate and private key. Map multiple caller certificates to the
same tenant ID when those callers should share a rate budget.

Use `openssl x509 -in client.pem -noout -serial` to obtain a certificate's
serial number. Add the value after `serial=` to the map, including any leading
zeros. Remove a certificate's entry to revoke its gateway access, and reload
the configuration. If you trust multiple client issuers, scope the map key to
the issuer as well as the serial number and verify that the issuing CAs have
distinct identities. Manage the certificate lifecycle and keep private keys
restricted to their owners. See the [NGINX SSL module reference](https://nginx.org/en/docs/http/ngx_http_ssl_module.html).

## Apply the gateway configuration

Place the following in a file included by the NGINX `http` block, such as
`/etc/nginx/conf.d/vllm.conf` on distributions that load that directory.
Replace the hostname, certificate paths, and example serial numbers. Use a
dedicated listener for this policy, and keep the backend out of other virtual
hosts. The size, time, and rate settings are starting values to measure in
staging.

```nginx
map "$ssl_client_verify:$ssl_client_serial" $vllm_tenant {
    default "";
    "SUCCESS:01A2" tenant-a;
    "SUCCESS:01B3" tenant-b;
}

map $http_content_type $vllm_json {
    default 0;
    application/json 1;
    "application/json; charset=utf-8" 1;
}

map $http_content_encoding $vllm_identity_encoding {
    default 0;
    "" 1;
    identity 1;
}

map $uri $vllm_log_route {
    default other;
    /v1/chat/completions chat;
}

limit_req_zone $vllm_tenant zone=vllm_per_tenant:1m rate=2r/s;
limit_conn_zone $vllm_tenant zone=vllm_active_per_tenant:1m;
limit_conn_zone $server_name zone=vllm_pool:1m;

log_format vllm escape=json
    '{"time":"$time_iso8601","request_id":"$request_id",'
    '"tenant":"$vllm_tenant","route":"$vllm_log_route",'
    '"status":"$status","request_time":"$request_time",'
    '"upstream_status":"$upstream_status",'
    '"upstream_response_time":"$upstream_response_time",'
    '"limit_req_status":"$limit_req_status",'
    '"limit_conn_status":"$limit_conn_status"}';

server {
    listen 127.0.0.1:8443 ssl;
    server_name inference.example.com;

    ssl_certificate /etc/nginx/tls/gateway-chain.pem;
    ssl_certificate_key /etc/nginx/tls/gateway-key.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_client_certificate /etc/nginx/tls/client-ca.pem;
    ssl_verify_client on;
    ssl_verify_depth 0;
    ssl_session_cache off;
    ssl_session_tickets off;

    client_header_buffer_size 1k;
    large_client_header_buffers 4 8k;
    client_header_timeout 10s;
    client_max_body_size 64k;
    client_body_buffer_size 64k;
    client_body_timeout 10s;
    keepalive_timeout 0;
    send_timeout 30s;

    access_log /var/log/nginx/vllm_access.log vllm;
    error_log /var/log/nginx/vllm_error.log error;

    add_header X-Request-Id $request_id always;

    location = /v1/chat/completions {
        if ($vllm_tenant = "") { return 403; }
        if ($request_uri != "/v1/chat/completions") { return 404; }
        if ($request_method != POST) {
            add_header Allow POST always;
            add_header X-Request-Id $request_id always;
            return 405;
        }
        if ($vllm_json = 0) { return 415; }
        if ($vllm_identity_encoding = 0) { return 415; }

        limit_req zone=vllm_per_tenant burst=4 nodelay;
        limit_req_status 429;
        limit_conn vllm_active_per_tenant 4;
        limit_conn vllm_pool 6;
        limit_conn_status 503;

        proxy_http_version 1.1;
        proxy_pass_request_headers off;
        proxy_set_header Connection "";
        proxy_set_header Content-Type application/json;
        proxy_set_header X-Request-Id $request_id;
        proxy_hide_header X-Request-Id;

        proxy_request_buffering on;
        proxy_buffering off;
        proxy_cache off;
        gzip off;
        proxy_connect_timeout 2s;
        proxy_send_timeout 10s;
        proxy_read_timeout 90s;
        proxy_ignore_client_abort off;
        proxy_next_upstream off;

        proxy_pass http://127.0.0.1:8000/v1/chat/completions;
    }

    location / {
        return 404;
    }
}
```

- **Route and identity.** Only the canonical `POST /v1/chat/completions` URL
  without a query string can reach vLLM. TLS verifies the certificate chain
  and the serial map authorizes a tenant. NGINX drops client-supplied headers,
  including credentials, forwarding headers, and request IDs. It sends its
  own request ID and the validated JSON media type alongside the upstream
  protocol headers it generates. See the [NGINX proxy module reference](https://nginx.org/en/docs/http/ngx_http_proxy_module.html).
- **Upload and streaming.** NGINX buffers the full request body and rejects
  bodies above 64 KiB, including uploads with chunked transfer encoding. The
  route accepts JSON and identity content encoding. Response buffering and
  caching are disabled for server-sent events. Keep any request-body
  temporary storage private. The header read has a 10-second limit. The
  client body, upstream read/write, and downstream write settings limit the
  time between operations. Before admitting untrusted traffic, enforce a
  wall-clock upload deadline at public ingress so an upload cannot hold an
  admission slot indefinitely. Apply the deadline to every exposed inference
  route, including separate media routes.
  See the [NGINX HTTP core reference](https://nginx.org/en/docs/http/ngx_http_core_module.html)
  and [Bound the total time spent serving a request](request_policy.md#bound-the-total-time-spent-serving-a-request).
- **Admission.** The sustained rate is two requests per second per tenant,
  with up to four excess requests admitted immediately. NGINX returns
  `429` for a rate-limit rejection and `503` when either active limit is
  reached. The example permits up to four active requests per tenant and
  six across the pool. The active count starts after headers have been read
  and includes requests uploading or streaming. Tune `worker_connections`
  in the global `events` block alongside the process file descriptor limit
  to bound the gateway's client and upstream connections. These admission
  settings apply per NGINX instance, with state shared across its workers. Coordinate limits
  externally if multiple gateway instances share one backend capacity budget.
  See [NGINX request rate limits](https://nginx.org/en/docs/http/ngx_http_limit_req_module.html)
  and [connection limits](https://nginx.org/en/docs/http/ngx_http_limit_conn_module.html).
  Apply network controls to protect the listener before it reads request
  headers. See [Protect a public gateway from network floods](networking.md#protect-a-public-gateway-from-network-floods).
- **JSON policy.** Checking `Content-Type` selects the body format.
  Enforce allowed model and request fields, content types within messages,
  and token budgets with JSON-aware validation before you expose the service
  to untrusted clients. See [Validate JSON before forwarding](request_policy.md#validate-json-before-forwarding).
- **Logs.** The access log uses the gateway-generated ID and a static route
  label without recording request targets, headers, or bodies. Protect the
  access and error logs and set retention limits. NGINX diagnostic error
  messages can include request lines. Keep credentials and prompts out
  of URLs. See the [NGINX logging reference](https://nginx.org/en/docs/http/ngx_http_log_module.html)
  and [Inspect and retain gateway logs](monitoring.md#inspect-and-retain-gateway-logs).

Run `nginx -t` before reloading NGINX. For incident response, removing a serial
blocks inference on new connections once the new configuration is active. Account for
connections still served by old workers during a graceful reload. Use your
deployment's connection termination controls if immediate revocation is
required.

### Optional backend bearer credential

For the loopback example, leave `VLLM_API_KEY` unset. If you enable a
backend key, provision the same random, URL-safe value in the vLLM service's
secret environment and an NGINX include, separate from client credentials.
Place this line beside the other `proxy_set_header` directives in the exact
chat location.

```nginx
include /etc/nginx/secrets/vllm-backend-auth.conf;
```

Have your secret manager write the following directive to the include,
substituting the backend key for the placeholder.

```nginx
proxy_set_header Authorization "Bearer BACKEND_KEY_FROM_SECRET_MANAGER";
```

Allow only the NGINX master process and authorized administrators to read
the include. For a root master use root ownership and mode `0600`. Restrict
configuration dumps such as `nginx -T` because they print the included file.

### Optional cross-origin browser access

Keep the base configuration for command-line or same-origin clients. If a
browser application at `https://app.example.com` needs cross-origin
access, add these maps in the `http` block.

```nginx
map $http_origin $vllm_cors_origin {
    default "";
    "https://app.example.com" "https://app.example.com";
}

map "$vllm_cors_origin:$request_method:$http_access_control_request_method" $vllm_preflight {
    default 0;
    "https://app.example.com:OPTIONS:POST" 1;
}
```

Add the following inside the exact chat location. Put the `if` after the
tenant and canonical URL checks and before the method check. The existing
method check handles all other preflight requests at the gateway.

```nginx
add_header X-Request-Id $request_id always;
add_header Vary Origin always;
add_header Access-Control-Allow-Origin $vllm_cors_origin always;
add_header Access-Control-Allow-Credentials true always;
add_header Access-Control-Allow-Methods POST always;
add_header Access-Control-Allow-Headers Content-Type always;
add_header Access-Control-Expose-Headers X-Request-Id always;

if ($vllm_preflight = 1) { return 204; }
```

Enrolled clients still authenticate at TLS, including for preflight.
Use `credentials: "include"` for cross-origin Fetch requests that use
client certificates. Test the preflight and the actual request with your
supported browsers.
Browser handling of client certificates on cross-origin preflight can
vary. Use a same-origin gateway if your browsers cannot authenticate the
preflight. Keep the origin exact and allow only the headers the browser app
needs. See the [Fetch Standard CORS protocol](https://fetch.spec.whatwg.org/#http-cors-protocol).

## Verify in staging

Start the [deadline-enforcing HTTPS ingress](request_policy.md#bound-client-upload-time-at-ingress)
before checking the gateway at its external hostname.

Use an enrolled staging client certificate and short, ordinary requests.
Replace the example hostname and file paths. `--cacert` selects the CA
bundle that the client trusts for the server certificate. It is separate
from the gateway's client CA.

```bash
curl --fail-with-body \
  --cacert gateway-ca.pem \
  --cert client.pem --key client-key.pem \
  --header 'Content-Type: application/json' \
  --data '{"model":"chat","messages":[{"role":"user","content":"Say hello."}],"max_completion_tokens":16}' \
  https://inference.example.com/v1/chat/completions
```

- Add `"stream":true` to the JSON and `--include --no-buffer` to curl. Verify
  incremental events and an `X-Request-Id` response header. Cancel an
  ordinary streaming request and verify that upstream work and the
  admission slot are released.
- Repeat without a client certificate and confirm the request never reaches
  vLLM. Use a valid certificate issued by the client CA but absent from the
  tenant map and expect `403`. Make a separate request with an incorrect
  server CA bundle and confirm curl rejects the gateway certificate.
- With an enrolled certificate, confirm `GET /metrics` returns `404`,
  `GET /v1/chat/completions` returns `405`, and a chat request with a
  `text/plain` content type or a non-identity content encoding returns
  `415`. Confirm a trusted private collector can still scrape metrics.
- Temporarily set `rate=1r/m` in the staging tenant zone and change the chat
  limit to `limit_req zone=vllm_per_tenant;`. Reload NGINX and use the smoke
  command twice within one minute. The second request should return `429`.
  Use another enrolled tenant to confirm its request still passes.
- Restore the rate limit and temporarily set `limit_conn vllm_pool 1;`.
  With an ordinary stream already open, send the smoke request from the
  second tenant and expect `503`. Close the stream and repeat the request.
  Check the access log for the expected limit decisions.

To check upload limits without large test files, set `client_max_body_size 1k;`
in the staging gateway and run `sudo nginx -t && sudo systemctl reload nginx`.
The following requests should both return `413` with no upstream status in
the gateway log. Restore the original limit after testing.

```bash
upload_status() {
  curl --silent --show-error --output /dev/null --write-out '%{http_code}\n' \
    --http1.1 --cacert gateway-ca.pem --cert client.pem --key client-key.pem \
    --header 'Content-Type: application/json' "$@" \
    https://inference.example.com/v1/chat/completions
}

body=$(printf '{"model":"chat","messages":[{"role":"user","content":"%1536s"}]}' '')
upload_status --data "$body"
printf '%s' "$body" | upload_status --header 'Transfer-Encoding: chunked' --data-binary @-
```
