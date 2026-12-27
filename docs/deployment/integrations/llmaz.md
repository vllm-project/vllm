# llmaz

[llmaz](https://github.com/InftyAI/llmaz) is an easy-to-use and advanced inference platform for large language models on Kubernetes, aimed for production use. It uses vLLM as the default model serving backend.

Please refer to the [Quick Start](https://github.com/InftyAI/llmaz?tab=readme-ov-file#quick-start) for more details.

!!! note
    llmaz is alpha software, so its APIs may change before beta. Pin the llmaz
    chart and vLLM image versions, and re-check upstream examples on upgrade.

## Architecture

llmaz is a Kubernetes control plane above the engine: vLLM's scheduler,
continuous batching, and KV-cache management still run inside each serving
pod. It defines four custom resources:

| Resource | Scope | Role |
| --- | --- | --- |
| `OpenModel` (`llmaz.io/v1alpha1`) | Cluster | Model source (Hugging Face/ModelScope ID, object storage), metadata, and inference "flavors" such as GPU type/count. |
| `Playground` (`inference.llmaz.io/v1alpha1`) | Namespace | The simple facade most users apply: model claim, replicas, elastic scaling, backend overrides. |
| `Service` (`inference.llmaz.io/v1alpha1`) | Namespace | Full workload config (multi-model claims, workload template, rollout strategy); a `Playground` creates one automatically. |
| `BackendRuntime` (`inference.llmaz.io/v1alpha1`) | Namespace | Operator-owned engine definition: image/version, boot command, probes, resources, named preset configs. vLLM is the default backend. |

Users name a model and replica count; operators encode engine best practices
once in the preset. llmaz handles model loading; multi-host uses LeaderWorkerSet.

## Configuring vLLM

Extra vLLM flags append to the preset's arguments via
`spec.backendRuntimeConfig.args` on the `Playground`. GPU requests belong in
the `OpenModel` flavor, not `backendRuntimeConfig.resources` (CPU/memory
only, and it overwrites the preset's resources):

```yaml
apiVersion: inference.llmaz.io/v1alpha1
kind: Playground
metadata:
  name: opt-125m
spec:
  replicas: 1
  modelClaim:
    modelName: opt-125m
  backendRuntimeConfig:
    backendName: vllm  # the default; shown for clarity
    args: [--max-model-len=8192, --gpu-memory-utilization=0.90,
           --max-num-seqs=128, --enable-prefix-caching]
  elasticConfig:
    minReplicas: 1
    maxReplicas: 3
```

Tune these per replica, against the GPU flavor the model claims:

- `--max-model-len`: cap context to what you serve; smaller leaves more KV-cache room for concurrency.
- `--gpu-memory-utilization`: GPU fraction for weights/activations/KV cache; lower for shared GPUs or startup OOMs.
- `--max-num-seqs`: sequences scheduled together; higher raises throughput, latency, and KV pressure.
- `--enable-prefix-caching`: reuse KV blocks for shared prefixes within a replica; check your vLLM version's default.

## Autoscaling

`elasticConfig` bounds replicas between `minReplicas` and `maxReplicas` and
scales via a Kubernetes HorizontalPodAutoscaler trigger, inherited from the
backend preset or overridden in `elasticConfig.scaleTrigger`.
`minReplicas` currently cannot be 0 — there is no scale-to-zero, so keep at
least one warm replica.

Autoscaling and continuous batching differ: batching packs requests into one
engine step, bounded by one replica's KV cache; autoscaling adds whole
replicas, each with its own engine/KV cache (prefix hits don't carry across
replicas). Scale on queueing/latency (e.g. waiting requests), not raw GPU
utilization. New replicas must pull the image and load weights, so this
absorbs sustained load, not spikes — size `minReplicas` for baseline.

## When to choose llmaz

- **Plain vLLM**: one model, one node, one endpoint; you own probes, download, and scaling manifests.
- **llmaz**: small model-first API, multiple backends, operator presets, heterogeneous GPU flavors, HPA scaling.
- **llm-d**: large-scale distributed serving — KV-cache-aware routing, prefill/decode disaggregation.
- **KServe**: governed platform for many models/teams incl. classic ML, revisions, rollout policy; bigger control plane.

## Verify the endpoint

llmaz creates a ClusterIP `<service>-lb` by default; its `/v1/models` `id`
is the served name for OpenAI-compatible requests:

```bash
kubectl port-forward svc/opt-125m-lb 8080:8080
curl http://localhost:8080/v1/models
curl http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "opt-125m", "prompt": "San Francisco is a", "max_tokens": 10, "temperature": 0}'
```

If `/v1/models` is empty, check pod status: download/startup precede readiness.
