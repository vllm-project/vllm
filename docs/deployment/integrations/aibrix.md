# AIBrix

[AIBrix](https://github.com/vllm-project/aibrix) is a cloud-native control plane that integrates with vLLM to simplify Kubernetes deployment, scaling, routing, and LoRA adapter management for large language model inference.

For installation and usage instructions, please refer to the [AIBrix documentation](https://aibrix.readthedocs.io/).

## Architecture

AIBrix does not replace vLLM; vLLM still runs the model in each engine pod. AIBrix adds the Kubernetes layer around a fleet of those pods, split into a control plane and a data plane (see the [AIBrix architecture guide](https://aibrix.readthedocs.io/latest/designs/architecture.html)):

- **Control plane** decides what runs and where. Most of it runs as `aibrix-controller-manager` in the `aibrix-system` namespace. Its controllers create the Gateway API `HTTPRoute` for each served model, register LoRA adapters on matching pods (enabling multi-LoRA-per-pod deployments), autoscale Deployments and other workloads on inference-aware engine metrics, and manage multi-role services such as prefill/decode disaggregation.
- **Data plane** carries the traffic. The AIBrix gateway, built on Envoy Gateway with the AIBrix gateway plugin attached as an external-processing (`ext_proc`) extension, is the single entry point for inference requests. The plugin selects a ready pod using a routing strategy and Envoy forwards the request directly to that engine pod, so inference traffic does not pass through the controllers.
- **AI Engine Runtime** is an optional lightweight sidecar next to each engine. It standardizes engine metrics, downloads model weights, and loads and unloads LoRA adapters. It does not proxy inference traffic.

Routing strategies include load balancing (`random`, `least-request`), KV-cache-aware routing (`prefix-cache`), fairness (`vtc-basic`), SLO-aware routing (`slo`), session affinity, and prefill/decode disaggregation (`pd`). Clients can request a strategy per request with the `routing-strategy` header, or a model can set a default strategy in its `model.aibrix.ai/config` annotation (see [Production Model Deployments](https://aibrix.readthedocs.io/latest/production/model-deployment.html)).

## When to choose AIBrix

AIBrix earns its operational cost when you run multiple vLLM replicas on Kubernetes and one of these problems shows up:

| Symptom | What AIBrix adds |
| --- | --- |
| Requests share long prefixes (system prompts, multi-turn history) but land on replicas that do not hold the KV cache | `prefix-cache` routing to pods that already hold the prefix |
| Replicas are unevenly loaded, or latency varies widely between pods | `least-request` or `least-latency` routing based on engine metrics |
| Many LoRA adapters need to be served without a dedicated pod per adapter | ModelAdapter registration and multi-LoRA-per-pod serving |
| Replica count needs to follow inference load rather than a fixed count | PodAutoscaler scaling on inference-aware engine metrics |
| Prefill work disturbs decode latency on long prompts | Prefill/decode disaggregation managed as a multi-role service |

Stay with plain vLLM behind your existing load balancer when a single replica, or a small pool with no shared prefixes and no adapter fleet, already meets your latency goals, or when you are not running on Kubernetes. In that case the gateway, controllers, and custom resources add machinery with nothing to optimize.

## Deploying vLLM with AIBrix

Install AIBrix following the [installation guide](https://aibrix.readthedocs.io/latest/getting_started/installation/installation.html), which covers version compatibility and Helm as well as manifest installs. The stable manifest bundle is installed with:

```bash
kubectl apply -f https://github.com/vllm-project/aibrix/releases/download/v0.8.0/aibrix-dependency-v0.8.0.yaml --server-side
kubectl apply -f https://github.com/vllm-project/aibrix/releases/download/v0.8.0/aibrix-core-crds-v0.8.0.yaml --server-side
kubectl apply -f https://github.com/vllm-project/aibrix/releases/download/v0.8.0/aibrix-core-v0.8.0.yaml
kubectl get pods -n aibrix-system
```

Then deploy vLLM as a normal Kubernetes `Deployment`. The two labels below are what let the gateway discover and route to the pod: `model.aibrix.ai/name` is the model identifier clients send in the `model` field, and `model.aibrix.ai/port` is the port vLLM listens on. Keep the label value, the Deployment name, and `--served-model-name` consistent. This example is condensed from the [AIBrix quickstart sample](https://github.com/vllm-project/aibrix/blob/main/samples/quickstart/model.yaml):

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: deepseek-r1-distill-llama-8b
  namespace: default
  labels:
    model.aibrix.ai/name: deepseek-r1-distill-llama-8b
    model.aibrix.ai/port: "8000"
spec:
  replicas: 1
  selector:
    matchLabels:
      model.aibrix.ai/name: deepseek-r1-distill-llama-8b
      model.aibrix.ai/port: "8000"
  template:
    metadata:
      labels:
        model.aibrix.ai/name: deepseek-r1-distill-llama-8b
        model.aibrix.ai/port: "8000"
    spec:
      containers:
        - name: vllm-openai
          image: vllm/vllm-openai:v0.11.0
          command:
            - vllm
            - serve
            - --host
            - "0.0.0.0"
            - --port
            - "8000"
            - --model
            - deepseek-ai/DeepSeek-R1-Distill-Llama-8B
            - --served-model-name
            - deepseek-r1-distill-llama-8b
            - --max-model-len
            - "12288"
          ports:
            - containerPort: 8000
          resources:
            limits:
              nvidia.com/gpu: "1"
            requests:
              nvidia.com/gpu: "1"
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 5
            failureThreshold: 5
          startupProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 5
            failureThreshold: 30
```

```bash
kubectl apply -f model.yaml
kubectl rollout status deployment/deepseek-r1-distill-llama-8b
```

The gateway only routes to pods Kubernetes considers Ready, so the readiness probe must wait until vLLM has finished loading the model. Query the model through the Envoy gateway service in the `envoy-gateway-system` namespace (use its LoadBalancer address if available, or port-forward it for development), selecting a routing strategy per request:

```bash
curl http://${ENDPOINT}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "routing-strategy: prefix-cache" \
  -d '{
    "model": "deepseek-r1-distill-llama-8b",
    "messages": [{"role": "user", "content": "What is the capital of California?"}]
  }'
```

Use `prefix-cache` for multi-turn chat with shared prefixes and `least-request` for independent requests such as batch or summarization work.

## Verifying it helped

First confirm the basics: the `aibrix-system` pods are Running, the model Deployment is Ready, and `GET /v1/models` through the gateway lists your model. Then compare the same workload, model, and replica count before and after enabling a routing strategy or autoscaling, rather than trusting a single run:

| Question | Signal |
| --- | --- |
| Is traffic reaching the gateway and the right model? | `aibrix_gateway_requests_total`, broken down by `model` label |
| Is prefix reuse actually happening? | `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total` per replica |
| Did users feel it? | p50/p95 `vllm:time_to_first_token_seconds`; `vllm:inter_token_latency_seconds` for decode smoothness |
| Is the pool balanced or saturated? | `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc` per replica |
| Are pods stable? | Pod readiness churn (pods flipping between Ready and NotReady) |

AIBrix ships Grafana dashboards for the control plane, Envoy gateway, and model services, scraped via Prometheus `ServiceMonitor` resources; see the observability guide in the [AIBrix documentation](https://aibrix.readthedocs.io/). If the prefix-cache hit rate does not rise after enabling `prefix-cache` routing, check that requests actually share prefixes before tuning further.
