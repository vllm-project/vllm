# KAITO

[KAITO](https://kaito-project.github.io/kaito/docs/) is a Kubernetes operator that supports deploying and serving LLMs with vLLM. It offers managing large models via container images with built-in OpenAI-compatible inference, auto-provisioning GPU nodes and curated model presets.

Please refer to [quick start](https://kaito-project.github.io/kaito/docs/quick-start) for more details.

## How it works

KAITO follows the Kubernetes CRD/controller pattern. A `Workspace` (`kaito.sh/v1beta1`) is the low-level building block: it provisions GPU capacity and runs **one** inference replica. You supply a GPU instance type and a model name; the controller estimates GPU memory from the instance type and model metadata, triggers node auto-provisioning, configures the inference engine (tensor/pipeline/data parallelism, max model length) for the GPU topology, and creates the workload (a `StatefulSet` since KAITO v0.8.0) plus a `ClusterIP` `Service` on port 80. For preset inference the engine is vLLM, and LoRA adapters are supported.

For production, KAITO recommends `InferenceSet`: it manages multiple `Workspace` replicas of the same model behind one specification (`spec.replicas`, default `1`; `0` scales to zero) and enables autoscaling, rolling base-image upgrades, and Gateway API Inference Extension routing. It was promoted to beta and enabled by default in KAITO v0.11.0.

```yaml
apiVersion: kaito.sh/v1beta1
kind: Workspace
metadata:
  name: workspace-phi-4-mini
resource:
  instanceType: "Standard_NC24ads_A100_v4"  # GPU SKU to auto-provision
  labelSelector:
    matchLabels:
      apps: phi-4-mini
inference:
  preset:
    name: microsoft/Phi-4-mini-instruct
```

## Preset, generic Hugging Face, or custom model?

- **Curated presets** have first-class KAITO support: validated configurations and optimized inference settings. Prefer these when your model is covered — parallelism, context length, and memory settings are chosen for you.
- **Generic Hugging Face models** (KAITO v0.9.0+) are best-effort: set `inference.preset.name` to any Hugging Face model card ID (e.g. `Qwen/Qwen3-0.6B`) whose architecture vLLM supports. KAITO reads the model metadata, generates a preset configuration, and downloads weights from Hugging Face at pod startup; use `inference.preset.presetOptions.modelAccessSecret` for gated models. Validate context length, throughput, and output quality yourself before production use.
- **Custom pod template / base image** is the escape hatch for arbitrary models, but it runs the Hugging Face runtime, not vLLM: no multi-node inference, no vLLM-metrics autoscaling, and parameters are edited manually in the template. For vLLM serving, use a preset or generic Hugging Face model ID instead.

## GPU provisioning, cost, and cold start

On Azure (AKS), KAITO auto-provisions GPU nodes through Azure Karpenter (`karpenter-provider-azure`, `nodeProvisioner=karpenter`); the older Azure GPU Provisioner is deprecated for new clusters. Capacity is on-demand by default; a `kaito.sh/capacity-type: spot` annotation opts a `Workspace` into Spot, trading lower price for eviction risk. KAITO requires NVIDIA GPUs with CUDA compute capability >= 8.0 (Ampere and newer, e.g. A10, A100, H100, H200); T4, V100, and M60 SKUs are not supported. You can also bring your own GPU nodes (device plugin installed, matching labels) and skip auto-provisioning.

Budget for two things. **Cost:** an auto-provisioned replica keeps its GPU node(s) allocated — and billed — while it exists, even when idle; scale replicas to `0` when idle to release the nodes rather than stopping the whole AKS cluster. **Cold start:** a new replica is not instant — node provisioning, image pull, weight download (an init container fetches weights into a shared volume, on local NVMe when available), vLLM model loading, and KAITO's post-load throughput benchmark all precede `Ready` (disable the benchmark with `kaito.sh/disable-benchmark: "true"` if you prefer). Measure this end to end for your model and SKU before relying on scale-from-zero or reactive autoscaling for latency-sensitive traffic.

## Scaling: replicas vs. continuous batching and KV cache

Each replica is an independent vLLM server with its own weights and KV cache; replicas do not share KV cache (Gateway API Inference Extension routing can still send a request to a replica already holding a matching prefix). Within one replica, vLLM's continuous batching already packs many concurrent requests onto the GPU, bounded by the KV-cache memory left after weights and activations. So:

- Add **replicas** when one GPU's KV cache/compute is saturated and requests queue (`vllm:num_requests_waiting` stays elevated), or for availability. Each replica adds whole GPU node(s), their cost, and a cold start — it does not raise per-request context length.
- Tune **one replica** first when traffic is long-context or low-concurrency: a larger GPU, a right-sized `max-model-len`, or tensor parallelism across GPUs may serve the load without a second copy of the weights.

`InferenceSet` exposes the Kubernetes `scale` subresource, so HPA or a KEDA `ScaledObject` can drive `spec.replicas`. KAITO's KEDA scaler scrapes vLLM metrics directly (default `vllm:num_requests_waiting`, configurable threshold and max replicas); KEDA cron triggers support schedule-based scaling for predictable peaks. Because scale-up includes node provisioning and model loading, set thresholds and minimum replicas so capacity arrives before queues breach your latency budget.

## Sizing guidance

Start from weights plus KV cache, not parameter count alone. Weights cost roughly 2 bytes per parameter in bf16/fp16 (an 8B model is ~16 GB before KV cache, activations, and overhead). Pick the smallest GPU SKU that fits the weights with enough memory left for the KV cache your target context length and concurrency need: leftover GPU memory becomes KV-cache capacity, so an oversized GPU mainly buys more concurrent sequences or longer contexts, while an undersized one caps concurrency or fails to load. Do not default `max-model-len` to the model's maximum context if your traffic is shorter — it inflates per-request KV reservations and reduces effective concurrency. Override vLLM parameters (`gpu-memory-utilization`, `tensor-parallel-size`, `max-model-len`, …) via a ConfigMap holding `inference_config.yaml`, referenced from `inference.config`; every `InferenceSet` replica shares the same parameters.

## When KAITO fits — and when it does not

KAITO fits when you run Kubernetes (especially AKS) and want GPU provisioning, engine configuration, and replica management handled by an operator instead of hand-written node pools, Deployments, and vLLM flags. It is a weaker fit when you need:

- fine-grained control over every vLLM flag, image, or scheduling decision (deploy vLLM directly instead);
- many small models sharing one GPU — KAITO's unit is one model per replica, with its own weights and KV cache;
- non-Hugging Face model sources for custom models, or GPUs older than Ampere (compute capability < 8.0);
- instant scale-from-zero: node provisioning plus weight download and model loading make cold starts a measured budget item, not a rounding error.

## Verify the endpoint

Wait for readiness, then confirm the served model before sending traffic:

```bash
kubectl get workspace workspace-phi-4-mini   # WORKSPACESUCCEEDED=True
export CLUSTERIP=$(kubectl get svc workspace-phi-4-mini -o jsonpath="{.spec.clusterIPs[0]}")
kubectl run -it --rm --restart=Never curl --image=curlimages/curl -- curl -s http://$CLUSTERIP/v1/models | jq
```

The response lists the model `id` (e.g. `phi-4-mini-instruct`), `owned_by: vllm`, and `max_model_len`. Use that exact `id` as the `model` field in OpenAI-compatible calls to `/v1/chat/completions` or `/v1/completions` on the same service (port 80). If `/v1/models` does not answer, check the workspace status conditions (`ResourceReady`, `InferenceReady`, `WorkspaceSucceeded`) to see whether provisioning or inference startup is still in progress.
