# KubeAI

[KubeAI](https://github.com/substratusai/kubeai) is a Kubernetes operator that enables you to deploy and manage AI models on Kubernetes. It provides a simple and scalable way to deploy vLLM in production. Functionality such as scale-from-zero, load based autoscaling, model caching, and much more is provided out of the box with zero external dependencies.

Please see the Installation Guides for environment specific instructions:

- [Any Kubernetes Cluster](https://www.kubeai.org/installation/any/)
- [AKS](https://www.kubeai.org/installation/aks/)
- [EKS](https://www.kubeai.org/installation/eks/)
- [GKE](https://www.kubeai.org/installation/gke/)

Once you have KubeAI installed, you can
[configure text generation models](https://www.kubeai.org/how-to/configure-text-generation-models/)
using vLLM.

## Defining a vLLM model

A text generation model is a `Model` custom resource with `engine: VLLM`. The example below adapts KubeAI's L4 example; the replica and `targetRequests` values are illustrative, not defaults:

```yaml
apiVersion: kubeai.org/v1
kind: Model
metadata:
  name: llama-3.1-8b-instruct-fp8-l4
spec:
  features: [TextGeneration]
  url: hf://neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8
  engine: VLLM
  args:
    - --max-model-len=16384
    - --gpu-memory-utilization=0.9
    - --max-num-seqs=64
    - --enable-prefix-caching
  resourceProfile: nvidia-gpu-l4:1
  minReplicas: 0
  maxReplicas: 3
  targetRequests: 32
  loadBalancing:
    strategy: PrefixHash
```

- `args` and `env` (a map of environment variables) are passed to the vLLM server process, so ordinary vLLM flags go in `args`.
- `resourceProfile` uses the format `<profile-name>:<count>` (for example, `nvidia-gpu-l4:1`) and must name a profile defined in the KubeAI system configuration; it is how a `Model` requests GPUs.
- `cacheProfile` is optional and must likewise name a profile defined in the system configuration. It is immutable, and is supported with `hf://`, `s3://`, `gs://`, and `oss://` model URLs (the object-store schemes require one). Add it only if your installation defines one.

## Autoscaling and continuous batching are different layers

vLLM's continuous batching packs concurrent requests into one replica; KubeAI's autoscaler decides how many replicas exist. Tune both:

- `targetRequests` is the average number of active requests per pod the autoscaler tries to maintain (default `100`), bounded by `minReplicas` and `maxReplicas` (unset `maxReplicas` means no upper bound). `minReplicas: 0` enables scale-to-zero.
- Set `targetRequests` from the concurrency one replica sustains at your latency target, not from `--max-num-seqs` alone. If `targetRequests` is far above what a replica can run, requests queue inside vLLM before KubeAI adds a replica. If it is too low, replicas churn, each new one starts with a cold KV cache, and you pay for GPUs that continuous batching could have filled. Long prompts saturate a replica at far fewer concurrent requests than short ones.

## Scale-from-zero, model caching, and cold KV caches

With `minReplicas: 0`, the first inference request triggers model startup and the KubeAI proxy queues the request while the system scales from zero. That cold start includes pod scheduling, mounting or downloading weights, and vLLM loading the model, so set client and ingress timeouts accordingly. For latency-sensitive traffic, keep `minReplicas: 1` (or more) so a warm replica is always available.

Model caching and KV caching solve different problems. A `cacheProfile` automates downloading and mounting model weights (for example, on a shared filesystem), which shortens startup; it does not warm any replica's KV cache. Prefix/KV cache state lives inside a single vLLM replica: a newly scaled replica starts cold and its first requests pay full prefill, and cached prefixes are not shared across replicas. For workloads with shared system prompts or multi-turn conversations, `--enable-prefix-caching` plus KubeAI's prefix-aware `PrefixHash` load balancing helps requests with a common prefix reach a replica that already holds it, instead of spreading them randomly.

## Sizing vLLM flags per replica

| Flag | Guidance |
| --- | --- |
| `--max-model-len` | Cap it near the longest prompt plus output your application actually sends. Advertising the model's full context lets a few very long requests consume KV cache that could serve many shorter ones. |
| `--gpu-memory-utilization` | Fraction of GPU memory vLLM may use; KubeAI's catalog examples use `0.9`. Lower it if the GPU is shared or the pod OOMs under peak load; raising it leaves less headroom for activation spikes. |
| `--max-num-seqs` | Cap on sequences running concurrently in one replica. Higher favors throughput, lower protects per-request latency and KV cache. Keep it in the same range as `targetRequests` so the autoscaler and the scheduler agree on replica capacity. |
| `--enable-prefix-caching` | Reuse KV blocks for shared prefixes within a replica. Pass it explicitly rather than relying on the bundled image's default, and pair it with `PrefixHash` routing (above). |

Expect changes to `args`, `env`, or `resourceProfile` to replace pods, which discards warm KV/prefix caches.

## Verifying a deployment

```bash
kubectl port-forward svc/kubeai 8000:80
curl http://localhost:8000/openai/v1/models
```

Within the cluster, the KubeAI service is at `http://kubeai/openai/v1`. The models listing includes `Model` objects scaled to zero, so it confirms registration, not readiness. Verify serving with a chat completion using the `Model`'s `metadata.name` as the `model` field; the first request may take a while if it triggers scale-from-zero.

## Troubleshooting

| Symptom | Lever |
| --- | --- |
| First request is very slow or times out | Raise `minReplicas` to `1`, add a `cacheProfile` if defined, and increase client/ingress timeouts for cold starts. |
| Latency rises while replica count stays flat | Lower `targetRequests`, raise `maxReplicas`, and check that GPU capacity is available for new pods. |
| Many replicas with low utilization, or constant churn | Raise `targetRequests`; check whether `--max-num-seqs` lets one replica batch more before scaling out. |
| Pod OOMs at startup or under peak load | Lower `--gpu-memory-utilization`, `--max-model-len`, or `--max-num-seqs`, or move to a larger `resourceProfile`. |
| High time-to-first-token on shared prompts that improves once warm | Enable `--enable-prefix-caching`, use `PrefixHash` routing, and avoid churn with a higher `minReplicas`. |
| Model is listed but inference hangs | It may be scaled to zero or its pod may not be ready; check the `Model` and pod status while sending a request. |
