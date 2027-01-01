# KubeRay

[KubeRay](https://github.com/ray-project/kuberay) provides a Kubernetes-native way to run vLLM workloads on Ray clusters.
A Ray cluster can be declared in YAML, and the operator then handles pod scheduling, networking configuration, restarts, and blue-green deployments — all while preserving the familiar Kubernetes experience.

## Why KubeRay instead of manual scripts?

| Feature | Manual scripts | KubeRay |
| ------- | --------------------------------------------------------- | ------- |
| Cluster bootstrap | Manually SSH into every node and run a script | One command to create or update the whole cluster: `kubectl apply -f cluster.yaml` |
| Autoscaling | Manual | Automatically patches CRDs for adjusting cluster size |
| Upgrades | Tear down & re-create manually | Blue/green deployment updates supported |
| Declarative config | Bash flags & environment variables | Git-ops-friendly YAML CRDs (RayCluster/RayService) |

Using KubeRay reduces the operational burden and simplifies integration of Ray + vLLM with existing Kubernetes workflows (CI/CD, secrets, storage classes, etc.).

## Architecture

KubeRay is a Kubernetes operator: it watches Ray custom resources and reconciles them into pods and services. It provides three custom resource definitions (CRDs):

| CRD | Use it for |
| --- | --- |
| `RayCluster` | A long-lived Ray cluster you manage yourself: one head pod plus one or more worker groups (for example, a GPU worker group for vLLM engine replicas). KubeRay manages cluster creation/deletion, autoscaling, and fault tolerance. |
| `RayJob` | A batch job: KubeRay creates a `RayCluster`, submits the job when the cluster is ready, and can delete the cluster when the job finishes. |
| `RayService` | Online serving: a `RayCluster` plus a Ray Serve deployment graph. This is the usual choice for serving vLLM, because it adds high availability and zero-downtime cluster upgrades on top of the cluster. |

For LLM serving the pieces fit together as follows:

- The **KubeRay operator** (installed once per cluster, typically via Helm) reconciles the `RayService` resource.
- KubeRay creates the underlying **RayCluster** from `spec.rayClusterConfig`: a head pod (Ray control plane and dashboard, usually CPU-only) and GPU worker pods that run the Ray Serve replicas.
- Once the head pod is ready, KubeRay submits the Ray Serve application defined in `spec.serveConfigV2`. With Ray Serve LLM, that application (`ray.serve.llm:build_openai_app`) runs vLLM as the inference engine and exposes an OpenAI-compatible API.
- When the Serve application is healthy, KubeRay creates a Kubernetes Service for it (named `<rayservice-name>-serve-svc`, port 8000) that routes traffic to the healthy cluster.

Updates behave differently depending on what you change:

- Changing only `serveConfigV2` (for example, the model or replica count) updates the Serve application **in place** on the existing cluster.
- Changing `spec.rayClusterConfig` (for example, the Ray version or worker shape) triggers a **zero-downtime upgrade**: KubeRay starts a new cluster, waits for it to become ready, switches traffic to it, and terminates the old one. Budget spare GPU capacity for both clusters during the switch.

## When to choose KubeRay vs. plain vLLM on Kubernetes

Choose KubeRay with Ray Serve when:

- You already run Ray workloads (training, batch inference, data processing) and want one Kubernetes-native way to run them alongside serving.
- A single model replica spans multiple nodes, or you need Ray's placement and autoscaling to pack engine replicas onto heterogeneous GPU worker groups.
- You want Serve-level replica autoscaling (scale engine replicas with ongoing-request load) and zero-downtime cluster upgrades managed by the operator.
- You compose vLLM with other Ray Serve deployments (for example, preprocessing or routing logic) in one application graph.

Stay with plain vLLM on Kubernetes (see [Using Kubernetes](../k8s.md)) when:

- One `vllm serve` deployment behind a Kubernetes Service covers your model and traffic; there is no Ray workload to share the cluster with.
- You want the smallest operational surface: no operator, no head pod, and vLLM's own OpenAI-compatible server and `/metrics` endpoint directly.
- Your platform team already standardizes scaling, rollouts, and observability on native Kubernetes primitives or another serving layer.

KubeRay does not change vLLM's engine behavior; it changes how the cluster around vLLM is declared, scaled, and upgraded. If plain vLLM already meets your latency and availability targets, adding Ray is extra machinery, not extra throughput.

## Example: serve vLLM with Ray Serve LLM on KubeRay

The Ray documentation has an end-to-end example, ["Serve a Large Language Model using Ray Serve LLM on Kubernetes"](https://docs.ray.io/en/master/cluster/kubernetes/examples/rayserve-llm-example.html), which deploys `Qwen/Qwen2.5-7B-Instruct` with KubeRay, Ray Serve, and vLLM. In outline:

1. Create a Kubernetes cluster with GPU nodes.
2. Install the KubeRay operator from its Helm repository.
3. Create a Kubernetes Secret with your Hugging Face token (used to download model weights).
4. Apply a `RayService` whose `serveConfigV2` declares the Ray Serve LLM application. The vLLM-specific part is `engine_kwargs`, which is passed to the vLLM engine:

    ```yaml
    serveConfigV2: |
      applications:
      - name: llms
        import_path: ray.serve.llm:build_openai_app
        route_prefix: "/"
        args:
          llm_configs:
          - model_loading_config:
              model_id: qwen2.5-7b-instruct
              model_source: Qwen/Qwen2.5-7B-Instruct
            engine_kwargs:
              dtype: bfloat16
              max_model_len: 1024
              gpu_memory_utilization: 0.75
            deployment_config:
              autoscaling_config:
                min_replicas: 1
                max_replicas: 4
                target_ongoing_requests: 64
              max_ongoing_requests: 128
    ```

    The full manifest also sets `spec.rayClusterConfig` (head pod spec plus a GPU `workerGroupSpecs` entry, with the Hugging Face token injected from the Secret). Start from the maintained sample instead of writing it from scratch:

    ```bash
    curl -o ray-service.llm-serve.yaml https://raw.githubusercontent.com/ray-project/kuberay/master/ray-operator/config/samples/ray-service.llm-serve.yaml
    # Edit the Secret value and resource requests for your cluster, then:
    kubectl apply -f ray-service.llm-serve.yaml
    ```

    By default each engine replica requires one GPU; size the worker group (replicas and `nvidia.com/gpu` limits) for the replica count and tensor-parallel degree you plan to run.

## Verify the deployment

Check that the `RayService`, its cluster, and its pods are up:

```bash
kubectl get rayservice ray-serve-llm
kubectl get raycluster
kubectl get pods -l=ray.io/is-ray-node=yes
```

In `kubectl get rayservice ray-serve-llm -o yaml`, look for the application status `RUNNING` with the `LLMDeployment` and `LLMRouter` deployments `HEALTHY`. Model download and engine startup take a few minutes, so `HEALTHY` is the signal that vLLM is actually serving, not just that pods exist.

Then send a request through the Serve service (created only after the application is ready):

```bash
kubectl port-forward svc/ray-serve-llm-serve-svc 8000

curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-7b-instruct",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

For ongoing observability:

- **Ray dashboard**: `kubectl port-forward svc/ray-serve-llm-head-svc 8265`, then open the Serve tab to inspect application status, deployments, routers, and logs.
- **Latency and saturation**: track time to first token, inter-token latency, requests waiting, and KV-cache usage for the engine replicas, and compare them against your plain-vLLM baseline at the same load before attributing any change to the platform layer. See [Production Metrics](../../usage/metrics.md) for the vLLM metric definitions.
- **Scaling behavior**: under load, confirm Serve adds replicas up to `max_replicas` (and that the worker group has GPU capacity for them); a replica stuck pending usually means the cluster, not vLLM, is out of GPUs.
- **Upgrades**: after changing `rayClusterConfig`, watch `kubectl get raycluster` until the new cluster is ready and the old one terminates, and confirm requests keep succeeding through the same `-serve-svc` name throughout.

## Learn more

* ["Serve a Large Language Model using Ray Serve LLM on Kubernetes"](https://docs.ray.io/en/master/cluster/kubernetes/examples/rayserve-llm-example.html) - An end-to-end example of how to serve a model using vLLM, KubeRay, and Ray Serve.
* [KubeRay documentation](https://docs.ray.io/en/latest/cluster/kubernetes/index.html)
