# DeepSeek-V4.1-Flash Long-Context & High-Concurrency Deployment Guide

This guide documents empirically validated production deployment recipes for serving **DeepSeek-V4.1-Flash** (`256K` to `512K` context length, up to `200+` concurrent sessions) on multi-switch PCIe GPU clusters without NVLink (for example, `4 x (8 x 72 GiB Blackwell SM120 PCIe Gen5)` nodes interconnected via dual-port RoCEv2 RDMA).

---

## 1. Hardware & Workload Bottleneck Analysis

On 8-GPU PCIe Gen5 servers arranged across 4 PCIe switches and dual CPU NUMA sockets (no NVLink):

1. **Intra-Node PCIe Collectives on Long Prefills**: Under standard `TP8`, chunked prefill activations (`56 MiB` to `112 MiB` BF16) traverse cross-NUMA host shared memory (`SHM`), capping 8-GPU `AllReduce` bus bandwidth at `~22.7 GB/s` (`42%-48%` of cold `256K` prefill latency).
2. **KV Cache Replication & Mixed-Workload Head-of-Line Blocking**: Replicating attention KV states across `TP8` limits per-node FP8 KV capacity (`~4.8M` tokens/node) and stalls incoming `4K` interactive requests behind in-flight `256K` chunked prefills.
3. **`200 x 256K` Concurrent Shared-Context Sessions**: Supporting `200` concurrent `256K` sessions (`> 52M` logical context tokens) without Decode HBM exhaustion or multi-minute queuing requires:
   - **Dual-Ended Automatic Prefix Caching (`--enable-prefix-caching`)** across both NIXL `kv_producer` (Prefill) and `kv_consumer` (Decode). `HybridKVCacheCoordinator` natively skips 1-block `CircularBufferSpec` compressor scratch buffers while caching `4:1` compressed MLA KV, Sliding Window Attention (`SWA`) KV, and DSA Indexer K blocks. On Decode, `NixlPullConnectorScheduler` pulls **only uncached delta blocks** (`count = actual - num_computed_tokens`) and deduplicates shared `256K` prefix blocks in Decode HBM (`~338K` physical tokens for `200` concurrent `256K` users = `16.4%` of a `2.06M`-token Decode KV pool).
   - Raising `--max-num-seqs` from `64` to `256`.
   - **Prefix-Affinity Disaggregated Routing** with zero-downtime config hot-reload (`examples/disaggregated/disaggregated_serving/prefix_affinity_pd_router.py`).

---

## 2. Recommended Engine Configuration & Empirical Pitfalls

| Subsystem | Recommended Configuration | Empirical Rationale |
| :--- | :--- | :--- |
| **Parallelism Layout (Prefill / Standalone)** | `--tensor-parallel-size 4 --data-parallel-size 2 --data-parallel-size-local 2 --enable-expert-parallel` | Confines `TP4` Sequence-Parallel Attention within a single CPU NUMA socket while scaling MoE routed experts across all 8 GPUs (`EP8`). Increases cold `256K` cluster throughput by **`+68.3%`**, expands per-node FP8 KV capacity **`2.1x`** (`~10.79M` tokens/node at `gpu_memory_utilization=0.92`), and accelerates mixed `256K + 4K` short-request TTFT by **`18.6x`**. |
| **Parallelism Layout (Decode)** | `--tensor-parallel-size 8 --enable-expert-parallel` + `FULL_DECODE_ONLY` CUDA Graphs | Provides a single unified `2.06M`-token deduplicated FP8 KV pool across all 8 GPUs with low-latency CUDA-graphed decode (`[1, 6, 24, 48, 96, 192, 384, 768, 1200, 1536]`, where `6 = 1 + 5` `DSpark` draft tokens/request). |
| **Conditional Memory (`Engram`)** | `--engram-config '{"cpu_offload": true, "embedding_across_dp": false}'` | Offloads deterministic $O(1)$ $N$-gram `Engram` tables to pinned host memory via PCIe Gen5 UVA, freeing `> 10 GiB/GPU` of HBM for long-context KV blocks. |
| **Speculative Decoding (`DSpark`)** | `{"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic", "enable_adaptive_verification": false}` | Achieves `~5.50` accepted tokens/step (`90%` draft acceptance rate) in production. Keep `enable_adaptive_verification: false` whenever `--enforce-eager` is set (`VllmConfig` rejects adaptive verification when `cudagraph_mode=none`). |
| **PCIe Collective Stack** | Default NCCL protocol; optional `VLLM_PCIE_BUTTERFLY_ENABLE=1` (`>= 8 MiB`) | Keep default NCCL protocol in production (see Pitfall 1 below). Optional `PcieButterflyCommunicator` reduces `56 MiB` 8-GPU BF16 `AllReduce` latency by `4.5%` via 3-stage `[1, 2, 4]` hierarchical pairwise reduction. |
| **DP Coordinator Startup Timeout** | `--data-parallel-coordinator-startup-timeout-seconds 600` | Prevents `DPCoordinator` ZMQ handshake timeouts (`default 120s`) when spawning `DP >= 2` worker trees over shared network filesystems (NFS) or co-located hosts. |

### Production Pitfalls Verified Empirically

> **Warning -- Do NOT force `NCCL_PROTO=^LL` or `Simple` with `NCCL_SHM_USE_CUDA_MEMCPY=1` on 8-GPU dual-NUMA `TP4+EP8` engines:**
> 1. Forcing `NCCL_PROTO=^LL` (or `NCCL_PROTO=Simple`) together with `NCCL_SHM_USE_CUDA_MEMCPY=1` deadlocks vLLM 8-GPU multi-communicator (`TP4` + `DP2` + `EP8`) engine startup warmup on dual-NUMA PCIe topologies without NVLink.
> 2. Combining `NCCL_SHM_USE_CUDA_MEMCPY=1` with `VLLM_PCIE_BUTTERFLY_ENABLE=1` causes DMA Copy Engine contention against Triton FP32 accumulation kernels, regressing `112 MiB` 8-GPU `AllReduce` bus bandwidth by `-21.3%` (`22.69 GB/s -> 17.83 GB/s`). Always use the default NCCL protocol settings.

> **Note -- `DP=2` + Sliding Window Attention (`SWA`) Prefix-Cache Seeding:**
> 1. Each `TP4 x DP2` Prefill node runs two independent `EngineCore` processes (`DP0` and `DP1`).
> 2. Because `DeepSeek-V4.1-Flash` interleaves `SWA` layers with compressed `MLA` layers and `CacheConfig.prefix_cache_retention_interval` defaults to `0` (retaining `SWA` blocks only at the end replay boundary of completed prompts), shared `256K` documents serving `200` concurrent users with distinct trailing queries should either:
>    - Pre-warm the pure shared document prefix twice (`c=2`, `max_tokens=1`) so both `DP0` and `DP1` on the affinity-selected Prefill node (plus the Decode node) cache the exact document boundary; or
>    - Set `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` to a positive multiple of `block_size` (e.g. `16384`) when sibling requests share un-seeded prefixes of arbitrary lengths; and
>    - Supply `X-Session-Id` on multi-turn chat sessions so prefix-affinity routing pins follow-up turns consistently.

---

## 3. Production Topology Recipes (`4 x 8-GPU 72 GiB` Nodes)

### Recipe A: Full-Stack Prefix-Cached PD-Disaggregated (`3P1D` via NIXL/UCX)

#### 1. Prefill Nodes (`node0..node2`, `kv_producer`, `TP4 x DP2 + EP8 + Dual-End APC + Seq256`)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=10.0.0.11
export VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.11
export VLLM_NIXL_SIDE_CHANNEL_PORT=19000
export UCX_TLS=rc,cuda_copy,cuda_ipc,sm,self
export UCX_IB_GPU_DIRECT_RDMA=yes

vllm serve deepseek-ai/DeepSeek-V4.1-Flash \\
  --served-model-name DeepSeek-V4.1-Flash \\
  --host 10.0.0.11 --port 8100 \\
  --tokenizer-mode deepseek_v41 \\
  --reasoning-parser deepseek_v41 \\
  --tool-call-parser deepseek_v41 \\
  --enable-auto-tool-choice \\
  --mm-encoder-tp-mode data \\
  --tensor-parallel-size 4 \\
  --data-parallel-size 2 \\
  --data-parallel-size-local 2 \\
  --data-parallel-coordinator-startup-timeout-seconds 600 \\
  --enable-expert-parallel \\
  --disable-custom-all-reduce \\
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false}' \\
  --kv-cache-dtype fp8 \\
  --block-size 128 \\
  --max-model-len 524288 \\
  --enable-prefix-caching \\
  --max-num-seqs 256 \\
  --max-num-batched-tokens 4096 \\
  --gpu-memory-utilization 0.92 \\
  --speculative-config '{"method": "dspark", "model": "deepseek-ai/DeepSeek-V4.1-Flash", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic", "enable_adaptive_verification": false}' \\
  --kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_producer", "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"backends": ["UCX"], "kv_lease_duration": 120}}' \\
  --enforce-eager
```

#### 2. Decode Node (`node3`, `kv_consumer`, `TP8 + EP8 + Unified Prefix Cache + CUDA Graphs`)

```bash
export VLLM_HOST_IP=10.0.0.14
export VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.14
export VLLM_NIXL_SIDE_CHANNEL_PORT=19000
export UCX_TLS=rc,cuda_copy,cuda_ipc,sm,self
export UCX_IB_GPU_DIRECT_RDMA=yes

vllm serve deepseek-ai/DeepSeek-V4.1-Flash \\
  --served-model-name DeepSeek-V4.1-Flash \\
  --host 10.0.0.14 --port 8100 \\
  --tokenizer-mode deepseek_v41 \\
  --reasoning-parser deepseek_v41 \\
  --tool-call-parser deepseek_v41 \\
  --enable-auto-tool-choice \\
  --mm-encoder-tp-mode data \\
  --tensor-parallel-size 8 \\
  --enable-expert-parallel \\
  --disable-custom-all-reduce \\
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false}' \\
  --kv-cache-dtype fp8 \\
  --block-size 128 \\
  --max-model-len 524288 \\
  --enable-prefix-caching \\
  --max-num-seqs 256 \\
  --max-num-batched-tokens 8192 \\
  --gpu-memory-utilization 0.88 \\
  --speculative-config '{"method": "dspark", "model": "deepseek-ai/DeepSeek-V4.1-Flash", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic", "enable_adaptive_verification": false}' \\
  --kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_consumer", "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"backends": ["UCX"], "kv_lease_duration": 120}}' \\
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 6, 24, 48, 96, 192, 384, 768, 1200, 1536]}'
```

#### 3. Prefix-Affinity & Zero-Downtime Hot-Reload Gateway (`prefix_affinity_pd_router.py`)

Create `router_config.json`:

```json
{
  "model": "DeepSeek-V4.1-Flash",
  "mode": "pd",
  "prefix_affinity": true,
  "max_affinity_skew": 220,
  "affinity_cache_size": 4096,
  "request_timeout_s": 600,
  "prefill_backends": [
    {"id": "prefill-0", "base_url": "http://10.0.0.11:8100/v1"},
    {"id": "prefill-1", "base_url": "http://10.0.0.12:8100/v1"},
    {"id": "prefill-2", "base_url": "http://10.0.0.13:8100/v1"}
  ],
  "decode_backends": [
    {"id": "decode-0", "base_url": "http://10.0.0.14:8100/v1"}
  ]
}
```

Start the gateway (modifying `router_config.json` atomically hot-reloads active backend pools in memory without restarting the gateway or dropping in-flight streams):

```bash
python examples/disaggregated/disaggregated_serving/prefix_affinity_pd_router.py \\
  --config router_config.json --host 0.0.0.0 --port 8000
```

---

### Recipe B: Co-Located Multi-Instance (`4 x (TP4 x DP2 + EP8)`) with Prefix-Affinity Routing

When maximizing total cluster resident KV cache (`~43.1M` FP8 KV tokens across 4 nodes = `~165` distinct `256K` documents simultaneously in HBM) and eliminating inter-node KV transfer altogether:

- Launch each node using the Prefill command above **without** `--kv-transfer-config` or `VLLM_NIXL_SIDE_CHANNEL_*`.
- Set `"mode": "standalone"` and `"standalone_backends": [...]` in `router_config.json`.

---

## 4. Empirical Benchmark Summary (`4 x 8-GPU 72 GiB SM120 PCIe Gen5` Cluster)

### A. Uncached (100% Cold) & Mixed Long/Short Workloads (`3P1D`: `TP4 x DP2 + EP8` vs Baseline `TP8`)

| Workload | Baseline `3P1D` (`TP8`, No EP) | Optimized `3P1D` (`TP4 x DP2 + EP8 + Engram`) | Improvement |
| :--- | :---: | :---: | :---: |
| **`256K` Cold Concurrent Throughput (`c=6`)** | `18,808.6 tok/s` | **`31,654.1 tok/s`** | **`+68.3%`** |
| **`256K` Cold Concurrent TTFT P95 (`c=6`)** | `83.03 s` | **`48.93 s`** | **`-41.1%`** |
| **`32K` Cold Concurrent Throughput (`c=12`)** | `21,985.9 tok/s` | **`34,774.2 tok/s`** | **`+58.2%`** |
| **Mixed `3 x 256K + 3 x 4K` Short `4K` TTFT P50** | `39.31 s` | **`2.11 s`** | **`18.6x` faster** |

### B. Shared `255K` Prefix + Unique `256`-Token Query (`261,376` Tokens/Session, Dual-End APC + `Seq256`)

| Concurrency (`261,376` Tokens/Req) | Decode KV Pull + 1st-Token P50 | Prefill Engine P50 | End-to-End Streaming HTTP TTFT P50 | Effective Context Throughput | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cold `256K` Baseline (`APC` Off)** | `~360 ms` | `~41,200 ms` | `41,630 ms` | `6,206 tok/s` (`c=1`) | Decode KV pool saturates above `c=8` |
| **`c=1` Exact `255K` Repeat** | **`30.8 ms`** (`min 27.8 ms`) | **`296.0 ms`** | **`722.3 ms`** | **`522,240 tok/s`** | `57.6x` end-to-end TTFT speedup |
| **`c=1` Shared `255K` + New Query** | **`35.4 ms`** (`min 34.7 ms`) | **`314.1 ms`** | **`748.6 ms`** | **`236,964 tok/s`** | `55.6x` end-to-end TTFT speedup |
| **`c=8` Concurrent `256K` Sessions** | **`70.4 ms`** | **`882.0 ms`** | **`1,677.5 ms`** | **`804,583 tok/s`** | `2.60 s` total wall time for 8 sessions |
| **`c=50` Concurrent `256K` Sessions** | **`258.3 ms`** | **`2,427.3 ms`** | **`6,131.3 ms`** | **`1,240,817 tok/s`** | `10.32 s` total wall time for 50 sessions |
| **`c=200` Concurrent `256K` Sessions** | **`926.8 ms`** (`min 30.6 ms`) | **`5,845.3 ms`** (`min 280.6 ms`) | **`19,876.6 ms`** | **`1,629,622 tok/s`** | `52.3M` context tokens in `31.8 s` (`16.4%` Decode KV usage, `86.6x` baseline throughput) |

---

## 5. Public-Network WAN Call Optimization (`Content-Encoding: gzip` + `msgspec` Gateway)

For `256K`-context requests, uncompressed JSON request bodies reach `0.9 MiB` to `1.53 MiB`, adding `250-600+ ms` of upload latency on `20-50 Mbps` external WAN uplinks (plus `~20 ms` of Python `stdlib json` GIL serialization per request inside the gateway).

`examples/disaggregated/disaggregated_serving/prefix_affinity_pd_router.py` eliminates both bottlenecks without changing the OpenAI API schema:

1. **`Content-Encoding: gzip` / `deflate` Request Decompression (with `32 MiB` Bomb Guard)**:
   - Compressing `256K` natural-language chat JSON with `gzip (level=1)` reduces wire payload size by **`10x-140x`** (`918 KiB -> 6.4-80 KiB`), and token-ID arrays by **`6.8x`** (`1,532 KiB -> 224 KiB`), dropping public upload time to **`5.6 ms`** on Keep-Alive connections.
   - Standard uncompressed HTTP clients continue to work identically.
2. **Binary `msgspec.json` / `orjson` Fast-Path & `75s` Keep-Alive**:
   - Bypasses `aiohttp`'s default `stdlib json.dumps` on both Prefill and Decode hops, cutting `1.57 MiB` gateway parse + dual-encode CPU overhead by **`2.1x`** and preventing event-loop queuing during `200`-user bursts.

---

## 6. Interactive Agentic Workloads (`tools` Prefix Affinity, Default-Off Thinking, Streaming Usage)

Agentic tool-calling clients frequently send `20K-30K` tokens of static `tools` schemas and workspace instructions even on short `1-2` word user turns, and upstream observability proxies often omit `stream_options.include_usage`:

1. **Prompt-Order `tools`-Aware Prefix Affinity**:
   - In `DeepSeek-V4.1` chat templates, `system`/`developer` messages and `tools` definitions render at the beginning of the token sequence before the first `user` message.
   - `prefix_affinity_pd_router.py` computes an O(1) structural fingerprint over `(leading system/developer text + tools schema signature)` whenever `tools` is present, ensuring brand-new sessions sharing the same toolset pin to a warmed Prefill engine (`~300-475 ms` TTFT instead of `3.2-3.8 s` cold prefill).
2. **Hot-Reloadable Thinking Policy (`"thinking_policy": "default_off"`)**:
   - `vllm/tokenizers/deepseek_v41.py` defaults unspecified `/v1/chat/completions` requests to `thinking=True` with `effort="high"`. Setting `"thinking_policy": "default_off"` in the router config disables `<think>` chains by default for sub-second interactive responses while honoring explicit `reasoning_effort` (`"low"` / `"high"` / `"xhigh"` / `"max"`) or `X-Enable-Thinking: 1` requests.
3. **Hot-Reloadable Streaming Usage Policy (`"stream_usage_policy": "default_on"`)**:
   - Automatically injects `stream_options: {"include_usage": true}` on `"stream": true` requests when omitted by upstream proxies (and strips `stream_options` on internal `stream=False` Prefill KV-producer hops), ensuring observability dashboards always record accurate `prompt_tokens` and `completion_tokens`.
