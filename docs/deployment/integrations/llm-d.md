# llm-d

[llm-d](https://llm-d.ai/) is a Kubernetes-native distributed inference framework for serving large language models at scale, with vLLM as its primary inference engine. llm-d coordinates a fleet of vLLM instances across a cluster so that performance holds up under real production traffic, achieving the fastest "time to state-of-the-art (SOTA) performance" for key OSS models across most hardware accelerators.

It is a [CNCF Sandbox project](https://www.cncf.io/blog/2026/03/24/welcome-llm-d-to-the-cncf-evolving-kubernetes-into-sota-ai-infrastructure/) founded by Red Hat, Google Cloud, IBM Research, CoreWeave, and NVIDIA.

## What llm-d adds to vLLM

A single vLLM server is fast, but at scale the picture changes: across many replicas, cache locality breaks under round-robin load balancing, long prompts inflate time-to-first-token, and accelerators sit underused. llm-d adds the cluster-level layer that vLLM does not aim to provide on its own:

- **[Prefix-aware routing](https://llm-d.ai/docs/well-lit-paths/foundations/precise-prefix-cache-routing).** Instead of round-robin, llm-d reads vLLM's KV-cache events and routes each request to the replica that already holds its prefix, reusing cache instead of recomputing it.
- **[Distributed KV-cache management](https://llm-d.ai/docs/architecture/kv-management).** A global index tracks which token blocks live on which replica, and [tiered offloading](https://llm-d.ai/docs/well-lit-paths/foundations/tiered-prefix-cache) spills cache to CPU memory or local SSD, extending the working set beyond accelerator HBM.
- **[Prefill/decode disaggregation](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation).** Prompt processing and token generation run on separate vLLM workers, with KV-cache moved over the vLLM [NIXL connector](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/), lowering TTFT and steadying per-token latency on long prompts.
- **[Wide expert-parallelism](https://llm-d.ai/docs/well-lit-paths/foundations/wide-expert-parallelism).** Serve large Mixture-of-Experts models such as DeepSeek-R1 and GPT-OSS across nodes with combined data and expert parallelism, for more KV-cache capacity and throughput.
- **SLO-aware [autoscaling](https://llm-d.ai/docs/operations/autoscaling) and [flow control](https://llm-d.ai/docs/operations/traffic/flow-control).** Scale vLLM pools on real inference signals (queue depth, true demand) rather than raw GPU utilization, with multi-tenant fairness and priority dispatch.

These are composable. Most teams start by adding prefix-aware routing over an existing vLLM pool, then layer in the rest as specific bottlenecks appear.

## Performance

Representative benchmarked results across accelerators:

- **3x higher output throughput** and **2x faster TTFT** from prefix-aware routing vs round-robin (Llama 3.1 70B, AMD MI300X)
- **Up to 70% higher tokens/sec** from prefill/decode disaggregation (GPT-OSS, NVIDIA B200)
- **13.9x throughput** from hierarchical KV offloading at high concurrency vs GPU-only (NVIDIA H100)

See the [full list](https://github.com/llm-d/llm-d#performance-highlights) and reproducible benchmarks on [Prism](https://prism.llm-d.ai/).

## When to adopt llm-d

llm-d is a cluster layer, not a replacement for a single vLLM server. It earns its operational cost when you run **multiple vLLM replicas on Kubernetes** and one of these symptoms shows up in production:

| Symptom | Capability to add first |
| --- | --- |
| Requests share long prefixes (system prompts, RAG context, multi-turn history) but prefix-cache hit rate stays low under round-robin balancing | Prefix-aware routing |
| KV cache evictions / preemptions at concurrency you need, while CPU RAM or local SSD sits idle | Distributed KV-cache management with tiered offloading |
| Long prompts inflate TTFT and disturb decode latency for in-flight requests | Prefill/decode disaggregation |
| A large MoE model does not fit, or fits with too little KV-cache room, on one node | Wide expert-parallelism |
| GPU utilization looks fine while requests queue, or tenants interfere with each other | SLO-aware autoscaling and flow control |

Stay with plain vLLM (behind your existing load balancer) when a single replica — or a small pool with no shared prefixes — already meets your latency SLO. In that case llm-d adds a router, a KV-cache index, and Kubernetes machinery with nothing to optimize. Adopt one capability at a time, starting from the Optimized Baseline, and keep it only if the metrics below move.

## Metrics to verify

Benchmark numbers above are workload- and hardware-specific; verify on your own traffic before and after each capability, holding model, replica count, and load constant. Both vLLM and the llm-d router (Endpoint Picker, EPP) expose Prometheus metrics:

| Question | Metric | Healthy direction |
| --- | --- | --- |
| Is prefix reuse actually happening? | `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total` per replica; `llm_d_epp_request_cached_tokens` at the router | Hit rate and cached tokens rise vs. round-robin baseline |
| Did users feel it? | p50/p95 `vllm:time_to_first_token_seconds` and `llm_d_epp_request_ttft_seconds`; `vllm:inter_token_latency_seconds` for decode smoothness | TTFT percentiles fall; inter-token latency does not regress |
| Is the pool balanced or saturated? | `vllm:num_requests_running` / `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc` per replica | Waiting stays near zero; no replica pinned near 1.0 KV usage while others idle |
| Is disaggregation transferring, not recomputing? | NIXL KV-transfer metrics on the vLLM pods (transfer duration, bytes, failed/expired transfers) | Transfers succeed; failures/expired requests stay at zero |
| Is the router itself healthy? | `llm_d_epp_request_total` vs. `llm_d_epp_request_error_total`; `llm_d_epp_request_duration_seconds` | Error rate flat or falling as capabilities are added |

Two PromQL starting points:

```promql
# Prefix-cache hit rate across the pool
sum(rate(vllm:prefix_cache_hits_total[5m]))
  / sum(rate(vllm:prefix_cache_queries_total[5m]))

# p95 time to first token
histogram_quantile(0.95,
  sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
```

See llm-d's [model-server metrics](https://llm-d.ai/docs/operations/observability/model-server-metrics) and [router metrics](https://llm-d.ai/docs/operations/observability/router-metrics) references for the full lists and scrape setup. If hit rate does not rise after enabling prefix-aware routing, check that requests actually share prefixes and that the router's view of the KV cache is current before tuning further.


## Get started

1. Deploy the [Optimized Baseline](https://llm-d.ai/docs/well-lit-paths/foundations/optimized-baseline) with the [Quickstart](https://llm-d.ai/docs/getting-started/quickstart). It stands up an intelligent router over a vLLM pool on Kubernetes in a tested configuration.
2. Browse the [well-lit path guides](https://llm-d.ai/docs/well-lit-paths), each a tested recipe for one of the capabilities above, and add the optimization that fits your workload.
3. Read the [Introduction](https://llm-d.ai/docs) and [Architecture overview](https://llm-d.ai/docs/architecture) to see how the pieces wrap your vLLM deployment.

You can also deploy vLLM with llm-d via [KServe's LLMInferenceService](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview).

Questions and contributions are welcome on [GitHub](https://github.com/llm-d/llm-d) and [Slack](https://llm-d.ai/slack).
