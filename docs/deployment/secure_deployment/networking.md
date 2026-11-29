# Isolate vLLM network traffic

Give inference clients a single HTTPS entry point through an ingress that enforces a wall-clock deadline. Restrict access to the gateway, backend listener, monitoring routes, and worker ports independently. Use these examples with the authentication, route allowlist, and request limits in [Deploy vLLM securely](README.md).

## Linux with a gateway on the same host

Run Envoy, NGINX, and vLLM in the same trusted network namespace. Bind vLLM to `127.0.0.1:8000` and NGINX to `127.0.0.1:8443`. Put the [deadline-enforcing Envoy listener](request_policy.md#bound-client-upload-time-at-ingress) on the client-facing address on port `443`. Give the vLLM process a dedicated local user. Stage model artifacts and runtime assets before restricting egress.

Check the HTTP bind and inspect all the other sockets after vLLM has loaded the model. Look for listeners owned by vLLM, its workers, and its dependencies. Some worker listeners bind separately even on a single host.

```bash
sudo ss -lntp 'sport = :8000'
sudo ss -lntp 'sport = :8443'
sudo ss -lntup
curl --fail --max-time 5 http://127.0.0.1:8000/health
```

Expect vLLM and NGINX to listen only on loopback and Envoy to own the public listener. Local processes in the same network namespace can reach the loopback listeners. Keep untrusted users and workloads off the host or give them separate network and process isolation.

### Add host firewall rules

On a dedicated staging host managed with `nftables`, save the following as `vllm-guard.nft`. This example assumes a dedicated service user named `vllm` and a local model with no required external runtime traffic. The input rule drops packets to the backend and NGINX ports from interfaces other than loopback. Extend the same rule to cover any local-only worker ports you identified. The output rules allow replies to established connections and local loopback traffic for the vLLM user, then drop the user's other outbound traffic. The `inet` table covers both IPv4 and IPv6. [nftables documentation](https://wiki.nftables.org/wiki-nftables/index.php/Matching_connection_tracking_stateful_metainformation)

```nftables
table inet vllm_guard {
    chain backend_ingress {
        type filter hook input priority filter; policy accept;
        iifname != "lo" tcp dport { 8000, 8443 } counter drop
    }

    chain service_egress {
        type filter hook output priority filter; policy accept;
        meta skuid "vllm" ct state established,related accept
        meta skuid "vllm" oifname "lo" accept
        meta skuid "vllm" counter drop
    }
}
```

These rules leave other ports, including public ingress and SSH, to your existing host firewall. Keep console access available while testing. Use the host's existing firewall manager for persistent policy so the rules take effect before vLLM starts. Allow client traffic only to Envoy on TCP `443` and restrict administration and peer traffic to approved sources. The output example allows local services to be reached over loopback. Keep local forwarding and proxy services access-controlled. Apply separate policies to container or VM traffic, which may traverse forwarding chains instead of these host input and output chains.

Validate and inspect the staging rules.

```bash
sudo nft -c -f vllm-guard.nft
sudo nft -f vllm-guard.nft
sudo nft list table inet vllm_guard
```

To roll back, run `sudo nft delete table inet vllm_guard` after confirming that vLLM and NGINX are still bound to loopback and that existing firewall rules restrict all worker listeners. Restart vLLM after applying egress restrictions if the process already has outbound connections.

From an authorized test machine on the client network, check the backend and private gateway ports on the serving host's real address. Expect a refusal or timeout before the TCP connection is established in every enabled address family. Check that the authenticated HTTPS route through Envoy still works and [enforces the deadline](request_policy.md#bound-client-upload-time-at-ingress).

```bash
curl -4 --noproxy '*' --connect-timeout 3 --max-time 5 \
  http://inference.example.com:8000/health
curl -6 --noproxy '*' --connect-timeout 3 --max-time 5 \
  http://inference.example.com:8000/health
curl -4 --noproxy '*' --connect-timeout 3 --max-time 5 \
  https://inference.example.com:8443/
curl -6 --noproxy '*' --connect-timeout 3 --max-time 5 \
  https://inference.example.com:8443/
```

## Docker with an internal backend network

Run Envoy and NGINX in a shared network namespace connected to two networks. Run vLLM only on an internal bridge. Set `VLLM_IMAGE`, `NGINX_IMAGE`, and `ENVOY_IMAGE` to approved images pinned by digest. This example assumes Docker Engine on Linux with the NVIDIA container runtime, support for multiple networks with `gw-priority` and the `isolated` bridge gateway mode, a readable local model at `/srv/models/approved-chat-model`, and `/srv/vllm-cache` writable by the vLLM user in the container. [Docker networking](https://docs.docker.com/engine/network/), [port publishing and gateway modes](https://docs.docker.com/engine/network/port-publishing/), [running vLLM as a non-root user](../docker.md#run-as-a-non-root-user)

```bash
docker network create vllm-edge
docker network create --internal \
  --opt com.docker.network.bridge.gateway_mode_ipv4=isolated \
  vllm-backend

docker run -d --name vllm-backend --network vllm-backend \
  --gpus all --user 2000:0 --shm-size 1g \
  --mount type=bind,src=/srv/models/approved-chat-model,dst=/model,readonly \
  --mount type=bind,src=/srv/vllm-cache,dst=/home/vllm/.cache \
  --env VLLM_SERVER_DEV_MODE=0 --env VLLM_MAX_N_SEQUENCES=1 \
  "$VLLM_IMAGE" /model \
    --served-model-name chat --host 0.0.0.0 --port 8000 \
    --disable-fastapi-docs --load-format safetensors --max-model-len 4096 \
    --disable-prefix-caching --override-generation-config '{"max_new_tokens":512}'
```

Use the [NGINX gateway configuration](gateway.md) with its loopback listener on port `8443`. Change its vLLM upstream address from `127.0.0.1:8000` to `vllm-backend:8000` while preserving the chat route. Save the `http`-context directives in an absolute path set in `NGINX_CONFIG`. Set `TLS_DIR` to the absolute path containing the gateway's certificate, key, and client CA. Point the config's TLS directives to the matching mounted files under `/etc/nginx/tls`.

Install the [JSON request policy](request_policy.md#validate-json-before-forwarding) before publishing the gateway. Use an NGINX image with a compatible njs module already loaded. Save the policy in `/srv/nginx/vllm` on the Docker host. Keep prefix caching disabled for shared backends until you [scope cached inputs by tenant](request_policy.md#scope-cached-inputs-by-tenant).

Save the [Envoy ingress configuration](request_policy.md#bound-client-upload-time-at-ingress) in the absolute path `ENVOY_CONFIG`, setting the listener to `0.0.0.0:10443` in the container and keeping the upstream at `127.0.0.1:8443`. Ensure the Envoy container user can read the file. Set `GATEWAY_BIND_IP` to the intended IPv4 address of the Docker host. Publish only host TCP `443` to Envoy's port on the shared network namespace.

```bash
docker run -d --name vllm-gateway \
  --network name=vllm-edge,gw-priority=1 --network vllm-backend \
  --publish "${GATEWAY_BIND_IP}:443:10443" \
  --mount "type=bind,src=${NGINX_CONFIG},dst=/etc/nginx/conf.d/default.conf,readonly" \
  --mount "type=bind,src=${TLS_DIR},dst=/etc/nginx/tls,readonly" \
  --mount type=bind,src=/srv/nginx/vllm,dst=/etc/nginx/vllm,readonly \
  "$NGINX_IMAGE"

docker exec vllm-gateway nginx -t

docker run --rm --network none \
  --mount "type=bind,src=${ENVOY_CONFIG},dst=/etc/envoy/vllm-ingress.yaml,readonly" \
  "$ENVOY_IMAGE" --mode validate -c /etc/envoy/vllm-ingress.yaml
docker run -d --name vllm-ingress --network container:vllm-gateway \
  --mount "type=bind,src=${ENVOY_CONFIG},dst=/etc/envoy/vllm-ingress.yaml,readonly" \
  "$ENVOY_IMAGE" --disable-hot-restart -c /etc/envoy/vllm-ingress.yaml

docker port vllm-gateway
docker network inspect vllm-backend
docker inspect vllm-backend --format '{{json .HostConfig.PortBindings}}'
```

The backend should have no port bindings and should belong only to `vllm-backend`. Recreate the Envoy container when replacing the NGINX container that owns their shared network namespace. Keep the host and Docker daemon trusted. Add only the gateway and explicitly trusted operational workloads to the backend network. For the pre-staged local model shown here, keep the backend on this internal network to restrict outbound connections. If the deployment needs egress, attach an approved forward proxy to both a restricted outbound network and the backend network, and verify the enabled vLLM features use it. Keep the backend off the edge network. Restrict proxy destinations and block access to the host, private services outside the allowlist, and cloud metadata endpoints.

For dual-stack ingress, publish port `443` on a specific IPv6 address to container port `10443` and add an IPv6 Envoy listener with the same TCP proxy and deadline settings. If enabling IPv6 on the backend bridge, apply the same internal restriction and `com.docker.network.bridge.gateway_mode_ipv6=isolated`, then check that the backend listens on the intended address families. Review the Docker daemon's firewall and direct-routing settings. From outside Docker, verify that the authenticated HTTPS route enforces the ingress deadline and that TCP connections to ports `8000` and `8443` fail in each enabled address family. [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/)

## Kubernetes with an internal Service

Use a CNI plugin that enforces `NetworkPolicy`. The example assumes the following pod labels in trusted namespaces. Set these labels on each controller's pod template and restrict who can create or relabel pods in those namespaces.

| Namespace | Pod label | Purpose |
| --- | --- | --- |
| `inference` | `app: llm-backend` | vLLM on pod port `8000`, with a metrics proxy sidecar on port `9443` |
| `edge` | `app: inference-gateway` | Envoy on pod port `10443` and NGINX on loopback port `8443` |
| `observability` | `app: prometheus` | Approved metrics scraper |

Run Envoy and NGINX in the same gateway pod. In the [Envoy ingress configuration](request_policy.md#bound-client-upload-time-at-ingress), bind Envoy to `0.0.0.0:10443` for IPv4. Keep NGINX on `127.0.0.1:8443` and map the public Service port `443` to Envoy's `targetPort: 10443`. If using a managed ingress instead, require the equivalent deadline and verify that client traffic always passes through it.

Run vLLM with pre-staged artifacts and bind it to the pod's wildcard address so it can serve traffic on the pod interface and on loopback. Add an NGINX sidecar to the backend pod using the [authenticated metrics listener](#give-remote-collectors-access-to-metrics-only). Set it to `listen 9443 ssl;` and use `llm-metrics.inference.svc` as the server name and a DNS name on the certificate. Mount the metrics server certificate and key and the collector CA in the sidecar. If vLLM serves HTTPS, use `https://127.0.0.1:8000/metrics` as the upstream and apply the [upstream TLS settings](#encrypt-a-cross-host-gateway-connection), including a client certificate when vLLM requires one. Configure Prometheus to scrape `https://llm-metrics.inference.svc:9443/metrics` with the metrics server CA and its collector certificate and key.

Save the following as `inference-network.yaml` and apply it after creating the namespaces and before publishing the gateway. Use TLS between gateway and backend when traffic crosses nodes. Publish only the gateway's inference listener. If the gateway or scraper has an egress policy, allow the gateway to reach the labeled backend pods on TCP `8000` and the scraper to reach them on TCP `9443`.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: llm-backend
  namespace: inference
spec:
  type: ClusterIP
  selector:
    app: llm-backend
  ports:
    - name: api
      port: 8000
      targetPort: 8000
---
apiVersion: v1
kind: Service
metadata:
  name: llm-metrics
  namespace: inference
spec:
  type: ClusterIP
  selector:
    app: llm-backend
  ports:
    - name: metrics
      port: 9443
      targetPort: 9443
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: llm-backend-isolation
  namespace: inference
spec:
  podSelector:
    matchLabels:
      app: llm-backend
  policyTypes: [Ingress, Egress]
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: edge
          podSelector:
            matchLabels:
              app: inference-gateway
      ports:
        - protocol: TCP
          port: 8000
    - from:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: observability
          podSelector:
            matchLabels:
              app: prometheus
      ports:
        - protocol: TCP
          port: 9443
  egress: []
```

Each ingress peer combines a namespace selector with a pod selector. The network policy grants the scraper access to the sidecar port, where NGINX requires a collector certificate and allows only `GET /metrics`. Reply traffic to allowed connections is permitted with `egress: []`. Other policies selecting these pods can add access, and the node hosting a pod can reach it. Keep untrusted `hostNetwork` workloads off the serving nodes and verify the effective policy with your CNI and service mesh. [Kubernetes NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/)

If the backend needs outbound HTTPS to a controlled service at fixed addresses outside the pod network, save the following as `inference-egress.yaml`. Replace both documentation addresses with your service's actual addresses and omit unused families. Apply the file with `kubectl apply -f inference-egress.yaml`.

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: llm-backend-allow-https-egress
  namespace: inference
spec:
  podSelector:
    matchLabels:
      app: llm-backend
  policyTypes: [Egress]
  egress:
    - to:
        - ipBlock:
            cidr: 192.0.2.40/32
        - ipBlock:
            cidr: 2001:db8:20::40/128
      ports:
        - protocol: TCP
          port: 443
```

For an in-cluster dependency, use namespace and pod selectors. If the workload needs DNS, add a rule to the cluster's resolver on UDP and TCP `53` using the selectors or addresses your CNI requires. Check the resolver path when NodeLocal DNSCache is in use. For a destination with changing IP addresses, use a controlled egress proxy and enforce destination policy there. Confirm that cloud metadata and other services remain blocked on both IP families. Node-local traffic and the point where a CNI enforces Service address translation can affect IP-based rules. [Kubernetes NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/)

Apply the policies in staging and inspect the Service and its selected endpoints.

```bash
kubectl apply -f inference-network.yaml
kubectl -n inference get service llm-backend llm-metrics
kubectl -n inference get endpointslice -l kubernetes.io/service-name=llm-backend
kubectl -n inference describe networkpolicy llm-backend-isolation
```

In a staging deployment using HTTP inside the cluster, check `/health` from an authorized gateway pod with curl installed. Replace `GATEWAY_POD` with the pod's name. Then use an approved curl image (`CHECK_IMAGE`) in a separate, untrusted staging namespace to verify that it cannot connect to the same Service. For a TLS backend, use `https` and pass its CA to curl. Verify that the Service name resolves from both pods. A DNS failure or HTTP error response does not demonstrate that the network policy blocked the connection.

```bash
kubectl -n edge exec "$GATEWAY_POD" -- \
  curl --fail --noproxy '*' --max-time 5 http://llm-backend.inference.svc:8000/health

kubectl -n test-clients run vllm-deny-check --image="$CHECK_IMAGE" \
  --restart=Never --rm -i --command -- \
  curl --fail --noproxy '*' --connect-timeout 3 --max-time 5 \
    http://llm-backend.inference.svc:8000/health
```

From the scraper pod, verify that the metrics Service returns `200` for `GET /metrics` with the approved certificate and `404` for `GET /health` with the same certificate. Verify that the metrics scrape fails without the certificate and that direct connections from the scraper to `llm-backend` on port `8000` fail. Confirm kubelet readiness probes still pass. Exercise the Services and direct Pod IPs in each enabled IP family, including from another node. Use an approved diagnostic in the backend pod's network namespace to confirm egress policy, including node-local destinations. [Kubernetes Services](https://kubernetes.io/docs/concepts/services-networking/service/), [Kubernetes probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/)

## Protect a public gateway from network floods

For example, on Google Cloud, use a regional external passthrough Network Load Balancer with a `TCP` forwarding rule for port `443`. Target the instances that run the [deadline-enforcing Envoy listener](request_policy.md#bound-client-upload-time-at-ingress) and keep those instances off direct public addresses. Bind Envoy to `0.0.0.0:443` in this IPv4 example so it can receive packets addressed to the forwarding rule's IP. Limit the VPC firewall to the gateway instances, the client traffic you intend to serve on port `443`, and the documented health check sources. Keep NGINX on loopback behind Envoy so NGINX can authenticate the original client certificate inside the forwarded TLS connection. Google Cloud Armor Standard provides automatic basic network DDoS protection for this type of load balancer. [Load balancer address and port requirements](https://docs.cloud.google.com/load-balancing/docs/network/networklb-backend-service#tcp-udp-request-return), [load balancer setup](https://docs.cloud.google.com/load-balancing/docs/network/setting-up-network-backend-service), [Cloud Armor network DDoS protection](https://docs.cloud.google.com/armor/docs/advanced-network-ddos)

Once the regional TCP backend service and firewall are ready, use the Cloud CLI in the staging project to reserve an external IPv4 address, attach the forwarding rule, and check backend health. Replace the variables with your resource names and region.

```bash
gcloud compute addresses create "$EXTERNAL_IP_NAME" --region "$REGION"
gcloud compute forwarding-rules create "$FORWARDING_RULE" \
  --load-balancing-scheme EXTERNAL --region "$REGION" --ip-protocol TCP \
  --ports 443 --address "$EXTERNAL_IP_NAME" --backend-service "$BACKEND_SERVICE"
gcloud compute forwarding-rules describe "$FORWARDING_RULE" --region "$REGION" \
  --format='yaml(IPAddress,IPProtocol,ports,backendService)'
gcloud compute backend-services get-health "$BACKEND_SERVICE" --region "$REGION"
```

Expect TCP port `443`, the intended gateway backend service, and healthy gateway instances. Point the public inference hostname at the load balancer address. Repeat the [gateway's TLS checks](gateway.md#verify-in-staging) and the [ingress deadline check](request_policy.md#bound-client-upload-time-at-ingress) through that hostname. Keep the per-tenant and aggregate admission controls at the gateway.

## Encrypt a cross-host gateway connection

The HTTP server can terminate TLS. If the HTTPS gateway and vLLM run on separate hosts or nodes, bind vLLM to its private address and add the backend's certificate and key to the `vllm serve` command. Use a certificate that covers the name NGINX verifies, `llm-backend.internal.example.com` in this example. Keep the backend listener restricted to the gateway and authorized operational clients.

```text
--ssl-certfile /etc/vllm/tls/backend.crt
--ssl-keyfile /etc/vllm/tls/backend.key
```

In the NGINX chat location, use the backend's private address or internal Service name, keep the exact chat path, and enable upstream certificate verification.

```nginx
proxy_pass https://llm-backend.internal.example.com:8000/v1/chat/completions;
proxy_ssl_server_name on;
proxy_ssl_name llm-backend.internal.example.com;
proxy_ssl_trusted_certificate /etc/nginx/tls/backend-ca.pem;
proxy_ssl_verify on;
```

For mutual TLS, also add `--ssl-ca-certs /etc/vllm/tls/gateway-client-ca.pem --ssl-cert-reqs 2` to `vllm serve`. The value `2` requires a trusted client certificate. Use a CA that issues client certificates only to approved gateway and operational identities. Configure NGINX to present its client certificate and protect its private key.

```nginx
proxy_ssl_certificate /etc/nginx/tls/gateway-client.crt;
proxy_ssl_certificate_key /etc/nginx/tls/gateway-client.key;
```

Verify that NGINX reaches the backend with the intended certificates. For mutual TLS, verify that a connection without an approved client certificate fails. Configure the collector to use its own approved identity or a private proxy that exposes the permitted operational paths. See the [`vllm serve` options](../../cli/serve.md) and [NGINX upstream TLS directives](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_ssl_verify).

### Give remote collectors access to metrics only

For a same-host backend and a remote collector, add a separate NGINX listener on a private address. Allow TCP `9443` from the collector network only. Use a dedicated client CA for approved collectors and a server certificate for `metrics.internal.example.com`. Keep the original vLLM listener on loopback.

```nginx
server {
    listen 10.42.20.10:9443 ssl;
    server_name metrics.internal.example.com;
    ssl_certificate /etc/nginx/tls/metrics-chain.pem;
    ssl_certificate_key /etc/nginx/tls/metrics-key.pem;
    ssl_client_certificate /etc/nginx/tls/collector-ca.pem;
    ssl_verify_client on;
    ssl_protocols TLSv1.2 TLSv1.3;

    location = /metrics {
        if ($request_uri != "/metrics") { return 404; }
        if ($request_method != GET) { return 405; }
        proxy_pass_request_headers off;
        proxy_pass_request_body off;
        proxy_set_header Content-Length "";
        proxy_pass http://127.0.0.1:8000/metrics;
    }

    location / { return 404; }
}
```

Run `sudo nginx -t && sudo systemctl reload nginx`. From the collector host, verify that the authenticated request works and that swapping the path for `/health` or the port for `8000` fails.

```bash
curl --fail --max-time 5 --cacert metrics-server-ca.pem \
  --cert collector.pem --key collector-key.pem \
  https://metrics.internal.example.com:9443/metrics
```

## Restrict worker and operational traffic

Place all distributed workers and KV cache peers on a dedicated private network or security group. Use a separate peer allowlist for each pool. Where your backend uses TCP sockets, select the worker interface on each node before launching vLLM. The following example uses node address `10.42.10.11` on interface `ens7`. Set `VLLM_HOST_IP` to each node's own address.

```bash
ip -brief address show dev ens7
export VLLM_HOST_IP=10.42.10.11
export GLOO_SOCKET_IFNAME=ens7
export NCCL_SOCKET_IFNAME='=ens7'
```

Configure the cluster's rendezvous address and connector endpoints on that network. For example, set `--master-addr` to the head node's private address for multiprocessing, or set `--data-parallel-address` and `--data-parallel-rpc-port` for the topology in the data parallel guide. Configure switch, fabric, or cloud network controls separately for transports such as RDMA. HTTP TLS and the vLLM HTTP API key apply to the HTTP connection. Protect PyTorch Distributed, Ray, optional gRPC, and KV cache traffic through the private network and peer policies. [vLLM security guide](../../usage/security.md#inter-node-communication), [parallelism and scaling](../../serving/parallelism_scaling.md), [data parallel deployment](../../serving/data_parallel_deployment.md), [PyTorch distributed backends](https://docs.pytorch.org/docs/stable/distributed.html#choosing-the-network-interface-to-use), [NCCL interface selection](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-socket-ifname)

Run `sudo ss -lntup` on each worker after startup and verify expected peer reachability from the worker network. From a client network, confirm that those configured listeners cannot be reached. Some backends allocate additional ports dynamically. If a deployment needs a port range, allow it only between the known peers and retest after changing the backend or cluster size.

Keep administrator access on a private network or behind a bastion. Restrict access to the host, container daemon, Kubernetes exec and port-forward permissions, and any administrative HTTP proxy. In Kubernetes, check both `create` and `get` on the port-forward subresource. On clusters without `AuthorizePodWebsocketUpgradeCreatePermission`, the WebSocket API can authorize forwarding with `get` alone. Replace the example service account with the application identity and expect `no` from both commands. These checks require permission to impersonate that service account. [Kubernetes feature gates](https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/#AuthorizePodWebsocketUpgradeCreatePermission)

```bash
kubectl auth can-i create pods --subresource=portforward -n inference \
  --as=system:serviceaccount:test-clients:default
kubectl auth can-i get pods --subresource=portforward -n inference \
  --as=system:serviceaccount:test-clients:default
```

## Give isolated tenants dedicated pools

For tenants that require isolation, deploy a separate vLLM pool and cache directories per tenant. Give each pool its own worker and gateway-to-backend rules. In Docker, create one internal network per tenant using the [internal backend network recipe](#docker-with-an-internal-backend-network). Run the two backend containers as `vllm-tenant-a` and `vllm-tenant-b` with distinct cache mounts. Attach the trusted gateway only to the networks it serves.

```bash
for tenant in tenant-a tenant-b; do
  docker network create --internal \
    --opt com.docker.network.bridge.gateway_mode_ipv4=isolated "vllm-$tenant"
  docker network connect "vllm-$tenant" vllm-gateway
done
```

Add the following upstreams and map to NGINX's `http` context. This example uses the registered identities from the gateway certificate map.

```nginx
upstream tenant_a_backend {
    server vllm-tenant-a:8000;
}
upstream tenant_b_backend {
    server vllm-tenant-b:8000;
}
map $vllm_tenant $vllm_backend {
    default "";
    tenant-a tenant_a_backend;
    tenant-b tenant_b_backend;
}
```

In the exact chat location, add `if ($vllm_backend = "") { return 403; }` before the request limits and replace the original upstream with `proxy_pass http://$vllm_backend/v1/chat/completions;`. Run `docker exec vllm-gateway nginx -t` before reloading. Use each tenant's test certificate and verify that only its backend records the resulting request. For Kubernetes, use separate namespaces and scope each network policy to the authorized gateway pods. See [Multi-Tenant Deployments](../../usage/security.md#multi-tenant-deployments).
