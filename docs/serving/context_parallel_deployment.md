# Context Parallel Deployment

vLLM supports context parallelism for long-context serving by distributing sequence work across GPUs. Because long-context prefill is compute-bound while long-context decode is memory- and bandwidth-bound, vLLM exposes them as two separate parallel dimensions:

- **Prefill context parallelism (PCP)** splits long prompts across GPUs during prefill, with its clearest gains on indexer-based sparse-attention models such as DeepSeek Sparse Attention (DSA) and sparse MLA architectures: compared to DP it lowers time to first token (TTFT), and compared to TP it delivers both lower TTFT and higher throughput.
- **Decode context parallelism (DCP)** shards the KV cache across existing GPUs. During prefill, it primarily increases KV cache capacity; during decode, it also increases KV capacity while introducing a sequence-length tradeoff for time per output token (TPOT)—short sequences can experience TPOT degradation from extra cross-GPU communication overhead, whereas long sequences achieve lower TPOT by spreading KV cache memory reads across GPUs.

This guide covers mode selection, GPU sizing, `vllm serve` examples, CLI options, compatibility, and troubleshooting. For architecture details and algorithm design, see [Context Parallelism Architecture](../design/context_parallel.md).

## Parallelism modes

PCP and DCP can be enabled independently, or combined on supported sparse MLA models:

| Mode | Primary goal | How it works | Extra GPUs | Supported models |
| --- | --- | --- | --- | --- |
| **PCP** | Lower TTFT vs. DP; lower TTFT and higher throughput vs. TP (strongest on indexer-based sparse attention) | Splits prompt processing across `PCP` GPUs; each PCP GPU still stores a complete copy of the KV cache. | Yes (`× PCP`) | MLA models (for example, DeepSeek-V4.1, GLM-5.2) and Mistral Large 4 (text) |
| **DCP** | Larger KV capacity in prefill and decode; lower decode TPOT on long contexts | Shards cached tokens across existing TP GPUs that would otherwise hold duplicate copies of the same KV heads, increasing KV capacity across both phases and spreading decode KV reads across GPUs (extra communication can degrade TPOT on short sequences). | None (reuses TP GPUs) | MLA models and GQA/MQA models with duplicated KV heads |
| **Combined PCP + DCP** | Lower TTFT, larger KV capacity, and lower decode TPOT on long contexts | Splits prompt processing across PCP GPUs and shards the KV cache across existing GPUs. | Yes (`× PCP`) | Compatible sparse MLA models (for example, DeepSeek-V3.2, GLM-5.2) and Mistral Large 4 (text) |

Start by picking a `--tensor-parallel-size` (`-tp`) that fits the model weights and meets your baseline latency target. Enable DCP or PCP afterward and benchmark on your real prompt lengths and concurrency: larger context-parallel groups add inter-GPU communication, which can hurt latency on short requests.

## Sizing GPUs and parallel dimensions

In the rules below, `TP` denotes `--tensor-parallel-size`, `PCP` denotes `--prefill-context-parallel-size`, and `DCP` denotes `--decode-context-parallel-size`. All three default to `1`.

### GPU count

Each [pipeline parallel](parallelism_scaling.md) (PP) stage uses `PCP × TP` GPUs. One model replica uses `PP × PCP × TP` GPUs. With [data parallelism](data_parallel_deployment.md) (DP), the entire deployment uses `DP × PP × PCP × TP` GPUs.

For example, with `TP = 2` and `PCP = 2`, each stage uses 4 GPUs. Two stages (`PP = 2`) require 8 GPUs per replica, and two replicas (`DP = 2`) require 16 GPUs in total.

Adding DCP does not change the GPU count. DCP always runs over GPUs already allocated to the replica to eliminate duplicate KV cache storage.

### DCP size constraints

Whenever `TP` exceeds a model's number of KV heads, multiple GPUs store identical copies of the same KV cache. DCP partitions cached tokens across those duplicate copies so each GPU holds only a fraction of each sequence.

With **standalone DCP (`PCP = 1`)**, `DCP` must divide `TP` evenly and cannot exceed `TP / num_kv_heads`:

- **MLA models** (such as DeepSeek-R1) share a single latent KV representation, which counts as 1 KV head, so `DCP` can scale all the way up to `TP`. On multi-node deployments, keeping `DCP` equal to the number of GPUs per node (for example, `DCP = 8` on 8-GPU nodes) keeps DCP communication inside each node.
- **GQA and MQA models** (such as Qwen3-235B-A22B with 4 KV heads) replicate each KV head `TP / num_kv_heads` times. At `TP = 8`, each of the 4 KV heads is stored twice, so `DCP = 2` removes the duplication. The number of query heads per KV head must also be divisible by `DCP`.

With **combined PCP + DCP (`PCP > 1` and `DCP > 1`)**, vLLM supports two values:

- `DCP = PCP` shards the KV cache across PCP ranks while keeping communication groups smaller.
- `DCP = TP × PCP` shards the KV cache across every GPU in the stage, removing all remaining KV duplication at higher communication cost.

### Common layouts

| Model | Target | `TP` | `PCP` | `DCP` | Total GPUs | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash (Sparse MLA) | Lower TTFT on long prompts | 2 | 2 | 1 | 4 | Splits long prefills across 2 PCP ranks (`2 × 2 = 4` GPUs) with EP across all 4 GPUs. |
| DeepSeek-R1 (Dense MLA, 1 KV head) | Remove 8× KV duplication and lower long-context decode TPOT | 8 | 1 | 8 | 8 | Each GPU stores and reads 1/8 of the KV cache instead of a full copy. |
| Qwen3-235B-A22B (GQA, 4 KV heads) | Remove 2× KV duplication on 1 node | 8 | 1 | 2 | 8 | `TP = 8` duplicates each of the 4 KV heads twice; `DCP = 2` shards across those replicas. |
| GLM-5.2-FP8 (Sparse MLA) | Lower TTFT, larger KV capacity, and lower long-context decode TPOT | 4 | 2 | 2 | 8 | Shards KV across the 2 PCP groups (`DCP = PCP`) with `TP = 4` per group and EP across all 8 GPUs. |

## Deployment examples

The examples below target single-node deployments (4 to 8 GPUs) and assume enough GPU memory for weights and KV cache.

### Prefill context parallelism (PCP)

Use PCP when long input prompts dominate TTFT—its advantages are most pronounced on sparse-attention MLA models with an indexer, such as DSA-based architectures. Compared to scaling with DP, PCP lowers TTFT; compared to scaling with TP, it lowers TTFT while increasing throughput. Start with `--enforce-eager` to validate outputs before enabling CUDA graphs.

!!! note
    Without DCP, every PCP GPU still stores a full copy of the KV cache. Use standalone PCP to accelerate prefill; enable DCP or combined mode when KV cache capacity or long-context decode memory bandwidth (TPOT) is the bottleneck.

Run `DeepSeek-V4.1-Flash` on 4 GPUs (`TP = 2, PCP = 2`) with expert parallelism enabled across all 4 GPUs:

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
    --tensor-parallel-size 2 \
    --prefill-context-parallel-size 2 \
    --enable-expert-parallel \
    --enforce-eager
```

For DeepSeek-V4.1, PCP requires `DCP = 1` and cannot be combined with microbatching or MegaMoE. Speculative decoding is limited to fixed-length DSpark with `PP = 1`, and disaggregated KV transfer requires the built-in NIXL pull connector with CUDA buffers and `PP = 1`.

### Decode context parallelism (DCP)

Use DCP when KV cache capacity limits concurrency or when reading long KV caches during decode bottlenecks time per output token (TPOT). Without adding GPUs, DCP works for both MLA and compatible GQA/MQA models with distinct effects by phase: during prefill it primarily increases KV cache capacity, while during decode it likewise expands KV capacity and introduces a sequence-length latency tradeoff—extra cross-GPU communication overhead can degrade TPOT on short sequences, whereas spreading KV cache reads across GPUs lowers TPOT on long sequences. Benchmark DCP at your target sequence lengths before enabling it in production.

=== "MLA (`DeepSeek-R1`, 8 GPUs)"

    Removes 8× KV cache duplication on a single 8-GPU node:

    ```bash
    vllm serve deepseek-ai/DeepSeek-R1 \
        --tensor-parallel-size 8 \
        --decode-context-parallel-size 8
    ```

=== "GQA (`Qwen3-235B-A22B`, 8 GPUs)"

    With 4 KV heads across `TP = 8`, `DCP = 2` removes the 2× KV duplication:

    ```bash
    vllm serve Qwen/Qwen3-235B-A22B \
        --tensor-parallel-size 8 \
        --decode-context-parallel-size 2
    ```

### Combined PCP and DCP

Use combined mode on a supported sparse MLA model when you need faster long-prompt prefill alongside larger KV cache capacity and lower long-context decode TPOT. The commands below run `GLM-5.2-FP8` on an 8-GPU node (`TP = 4`, `PCP = 2`, `DCP = 2`) with expert parallelism across all 8 GPUs.

=== "NVIDIA CUDA"

    ```bash
    vllm serve zai-org/GLM-5.2-FP8 \
        --tensor-parallel-size 4 \
        --prefill-context-parallel-size 2 \
        --decode-context-parallel-size 2 \
        --enable-expert-parallel \
        --dcp-comm-backend ag_rs \
        --max-model-len 131072 \
        --attention-backend FLASHMLA_SPARSE \
        --kv-cache-dtype fp8_ds_mla \
        --enforce-eager
    ```

=== "AMD ROCm"

    On ROCm, combined mode uses `ROCM_AITER_MLA_SPARSE` with plain `fp8` KV cache (`fp8_ds_mla` and `bfloat16` are not supported on this path) and still requires `--dcp-comm-backend ag_rs`:

    ```bash
    vllm serve zai-org/GLM-5.2-FP8 \
        --tensor-parallel-size 4 \
        --prefill-context-parallel-size 2 \
        --decode-context-parallel-size 2 \
        --enable-expert-parallel \
        --dcp-comm-backend ag_rs \
        --max-model-len 131072 \
        --attention-backend ROCM_AITER_MLA_SPARSE \
        --kv-cache-dtype fp8 \
        --enforce-eager
    ```

!!! warning "Required overrides for GLM-5.2 in combined mode"
    - Always pass `--dcp-comm-backend ag_rs`. GLM-5.2 defaults to `a2a`, which startup rejects in combined PCP + DCP mode.
    - Always set `--kv-cache-dtype` explicitly for your backend (`fp8_ds_mla` for CUDA `FLASHMLA_SPARSE`, `fp8` for ROCm `ROCM_AITER_MLA_SPARSE`). Automatic dtype selection can pick an incompatible FP8 layout on newer NVIDIA GPUs.

### Parallelism groups

Parallelism groups let layers split work differently on the same GPUs. A flag such as `-dcp 4` sets the model-wide size. Append a group's short name, as in `-dcp.indexer 1`, to override that size for the group.

```text
model
├── embed_tokens
├── lm_head
├── q_proj
└── attention
    └── indexer
```

Each group inherits the settings it shares with its parent. An explicit size on the child takes precedence. For example, the indexer inherits attention's KV cache sharding unless you set `-dcp.indexer`. Draft models use their own settings.

`-pcp.attention` splits the model's TP ranks, so `tp.attention × pcp.attention = tp`. Setting either one also sets the other.

Support for group overrides depends on the model and attention backend. Startup fails if no layer uses an override, or logs a warning with pipeline parallelism. A backend that cannot split a step by token, or gains nothing from it, ignores `-pcp.attention`.

| Example | Effect |
| ------- | ------ |
| `-tp 4 -dcp.indexer 4` | Shard only the indexer's KV cache across four ranks. |
| `-tp 4 -dcp 4 -dcp.indexer 1` | Shard the main KV cache and replicate the indexer's cache. |
| `-tp 4 -dcp 2 -tp.q_proj 2` | Replicate query heads across each pair of DCP ranks. |
| `-tp 4 -pcp.attention 2` | Split prefill tokens across pairs of ranks during attention. |
| `-tp 8 -tp.attention 2 -pcp.attention 4` | Run attention as TP 2 × PCP 4 on the model's eight TP ranks. |
| `-tp 4 -pcp.q_proj 4` | Split prefill tokens across four ranks starting at the query projection. |

## CLI options

The flags below control context-parallel sizing, KV interleaving, and DCP communication:

| Option | Short | Default | Description |
| --- | --- | --- | --- |
| `--prefill-context-parallel-size` | `-pcp` | `1` | Number of GPUs that split long prompts during prefill. Multiplies total GPU count by `PCP`. |
| `--decode-context-parallel-size` | `-dcp` | `1` | Number of existing GPUs that shard each request's KV cache during decode. Adds no GPUs. |
| `--cp-kv-cache-interleave-size` | — | `1` (auto for NIXL pull / MoRIIO when omitted) | Number of consecutive tokens assigned to one DCP GPU before moving to the next. Must evenly divide the KV block size. Use `1` for even load on short sequences; larger values up to the block size can simplify KV transfers. |
| `--dcp-comm-backend` | — | Model default (`ag_rs` for most models) | Backend used to merge partial DCP attention outputs: `ag_rs` (general default; **required** for combined PCP + DCP), `a2a` (DCP-only alternative worth benchmarking), or `flashinfer_a2a_fused` (fused option for DCP-only MLA on CUDA with FlashInfer >= 0.7.6 within one NVLink domain). |
| `-tp.<group>`, `-pcp.<group>`, `-dcp.<group>` | — | Inherited | Override a group's parallelism size. See [Parallelism groups](#parallelism-groups) for examples. |

!!! warning "Deprecated `--dcp-kv-cache-interleave-size` flag"
    Use `--cp-kv-cache-interleave-size` instead. The legacy `--dcp-kv-cache-interleave-size` option is deprecated and has **no effect** in standard serving without a KV connector. Remove it from launch scripts before setting `--cp-kv-cache-interleave-size`.

    For disaggregated serving with NIXL pull or MoRIIO, omit `--cp-kv-cache-interleave-size` so vLLM selects a compatible value automatically. Passing any explicit value—including `1`—disables automatic selection.

!!! tip
    Check the `GPU KV cache size` and `Maximum concurrency` lines in the `vllm serve` startup logs (see [Parallelism and Scaling](parallelism_scaling.md)) against a `DCP = 1` baseline to confirm that KV cache capacity increased as expected.

## Vocabulary parallelism

Use `-tp.<group> N` (or `--tensor-parallel-size.<group> N`) to set the
**total number of weight shards** for selected layers. These groups reuse
workers in the existing topology. Unspecified groups inherit the model TP
size. Check the resolved sizes and any warnings about unused groups in the
startup log.

| Group | Layers | Example |
| ----- | ------ | ------- |
| `embed_tokens` | The token embedding. Its TP size can span the PCP ranks and then a divisor of the DP ranks, which exchange their tokens' IDs and partial embeddings. | `-tp 1 -pcp 4 -dp 2 -tp.embed_tokens 8` holds an eighth of the embedding per rank instead of all of it. |
| `lm_head` | The LM head. Its TP size can span the PCP ranks and then a divisor of the DP ranks. | `-tp 2 -pcp 2 -dp 2 -tp.lm_head 8` holds an eighth of the LM head per rank instead of half. |

Both sizes must equal `tp_size` or `tp_size * pcp_size * d`, where `d`
divides `dp_size`. Tied input and output weights require matching sizes.
With pipeline parallelism, each group stays within its PP stage. The first
stage shards the input embedding and the last stage shards the LM head.
The PP size does not count toward either vocabulary group size.

For example, this eight-worker deployment splits both matrices eight ways.

```bash
vllm serve Qwen/Qwen3-30B-A3B -tp 2 -pcp 2 -dp 2 \
    --enable-expert-parallel -tp.embed_tokens 8 -tp.lm_head 8
```

Embedding gathers token IDs across the participating PCP and DP ranks.
Its eager padding uses the largest token count in the participating DP
subgroup. The LM head gathers hidden states across its DP subgroup. It sizes
the exchange from the largest number of sampling rows in that subgroup,
including scheduled draft verification rows. The existing DP synchronization
carries these counts before PCP partitions the requests. Idle replicas
participate in the same collectives and discard their padding. Graph replay
uses the agreed capture bucket for operations inside the graph.

When the return would require two collectives, each rank uses the same
inclusive byte limits across all vocabulary group sizes. The input gather
is separate.

| Layer | Single collective | Bytes measured per rank | Eager limit | Graph limit |
| --- | --- | --- | --- | --- |
| Embedding | All-reduce | Padded input | 48 MiB | 2 MiB |
| LM head | All-gather | Full gathered output including all padded DP replicas | 64 MiB | 15 MiB |

Above these limits, embedding uses reduce-scatter followed by TP all-reduce.
The LM head uses DP all-to-all followed by PCP × TP all-gather.
With TP size one, embedding only needs reduce-scatter. The LM head only
needs all-gather within a single DP replica or all-to-all when sharded
across DP alone.

For large two-stage logits exchanges in eager mode, align each destination
block of at least 8 MiB to 128 bytes before the DP all-to-all. The second
collective can keep that alignment on full replicas. Short replicas
discard unused rows before gathering within PCP × TP.

Greedy and top-k selection account for all vocabulary shards. An LM head
spanning multiple DP ranks supports pipeline parallelism with asynchronous
scheduling. Sharding the LM head across DP disables prompt logprobs.
Sharding only the embedding preserves them. This implementation targets
non-speculative inference. Draft model compatibility is not established.
DSpine and draft head quantization require a TP-local LM head.
LiLiCorr requires a TP-local embedding.

Groups that span DP require an MoE model whose replicas step together.
Per-layer sharding is incompatible with LoRA, batch-sharded sampling,
microbatching, elastic EP and fault tolerance.

Load the original checkpoint when layer groups span PCP or DP.
The `sharded_state` and `runai_streamer_sharded` formats identify shards
only by PP and TP rank. Saving sharded state is also unsupported.

ZAYA's `single_forward` and `double_forward` drafting methods add rows
after DP synchronization. Keep the embedding within a single DP replica
when using these methods.

When reloading weights with online quantization, reload all members of a
sharding group together. A scale reduction can block if only a subset of
the DP replicas enters the reload.

## Compatibility and limitations

Support depends on the combination of model architecture, attention backend, hardware platform, and KV cache dtype. Verify all four before deploying.

### Models

| Model family | PCP | DCP | Combined PCP + DCP | Notes |
| --- | --- | --- | --- | --- |
| **Dense MLA** (e.g., DeepSeek-R1) | Supported | Supported | Not supported | Run PCP or DCP separately. |
| **Sparse MLA** (e.g., DeepSeek-V3.2, GLM-5.2) | Supported | Supported | Supported | Combined mode requires `--dcp-comm-backend ag_rs` and the backend's supported FP8 KV dtype. |
| **Mistral Large 4** | Supported (text) | Supported | Supported (text) | Multimodal inputs carry separate PCP restrictions. |
| **DeepSeek-V4.1** | Limited | Limited | Not supported | PCP requires `DCP = 1`; see [Prefill context parallelism (PCP)](#prefill-context-parallelism-pcp) for constraints. |
| **GQA / MQA** (e.g., Llama, Qwen3) | Not supported | Supported | Not supported | Requires `TP > num_kv_heads` with divisible head counts. |
| **Hybrid** (Full attention + Sliding Window / Linear / Mamba) | Limited | Limited | Not supported | Full attention and reference sliding-window layers can shard with DCP; ordinary sliding windows, linear attention, and Mamba state stay unsharded. |

### Serving features

Unless noted otherwise, constraints in the **PCP** column also apply to combined PCP + DCP.

| Feature | PCP | DCP | Notes |
| --- | --- | --- | --- |
| [Data parallelism](data_parallel_deployment.md) & [Pipeline parallelism](parallelism_scaling.md) | Supported | Supported | Each PP stage within a DP replica uses `PCP × TP` GPUs. Check model-specific limits (for example, DeepSeek-V4.1 on ROCm requires `DP = PP = 1`). |
| [Expert parallelism](expert_parallel_deployment.md) | Supported | Supported | Expert groups span `DP × PCP × TP` per pipeline stage; DCP adds no expert ranks. |
| [Chunked prefill](../configuration/optimization.md#chunked-prefill) | Supported | Supported | Works with both modes; PCP splits each scheduled chunk across ranks. |
| [Automatic prefix caching (APC)](../features/automatic_prefix_caching.md) | Supported | Supported | With DCP, prefix reuse aligns to the combined block size (`block_size × DCP`). See [Hybrid KV Cache Manager](../design/hybrid_kv_cache_manager.md) for hybrid models. |
| [CUDA graphs](../design/cuda_graphs.md) | Limited | Supported | Start with `--enforce-eager`. PCP rejects single-routine `FULL` graphs; use `FULL_DECODE_ONLY` or `FULL_AND_PIECEWISE` on compatible CUDA backends. On ROCm, full graph modes fall back to `PIECEWISE` when PCP is enabled. |
| [Speculative decoding](../features/speculative_decoding/README.md) | Limited | Limited | Standard MTP supports PCP; multi-module MTP and EAGLE/EAGLE3 do not. Using `--cp-kv-cache-interleave-size > 1` with speculative decoding requires explicit backend support. |
| [Multimodal inputs](../features/multimodal_inputs.md) | Limited | Limited | Multimodal PCP is limited to CUDA for DeepSeek-V4.1, Kimi-VL, and Kimi-K2.5/K2.6 (bidirectional PrefixLM is not supported). |
| [LoRA](../features/lora.md) | Not supported | Limited | Rejected with PCP; verify adapter and model support for DCP alone. |
| [Dual batch overlap / microbatching](../design/dbo.md) | Not supported | Limited | Incompatible with PCP; standalone DCP still requires standard DBO prerequisites. |
| [KV offloading](../features/kv_offloading_usage.md) | Limited | Limited | Shared single-copy CPU offloading for MLA requires `PCP = DCP = 1`. Verify offload and reload on your target topology. |
| [Routed expert capture](../training/rollout_artifacts/routed_experts.md) | Not supported | Limited | Requires `PCP = 1`, `PP = 1`, prefix caching enabled, and no adaptive speculative verification. |
| [Disaggregated P/D (NIXL)](../features/nixl_connector_usage.md) | Limited | Limited | PCP is limited to unidirectional prefill producers (a combined producer requires `TP = 1, DCP = PCP`). Pull with `PCP = 1, DCP > 1` requires MLA and divisible peer DCP sizes; [push](../design/nixl_kv_push_connector.md) requires equal DCP sizes. See [layout compatibility](../features/nixl_connector_compatibility.md). |
| [Disaggregated P/D (MoRIIO)](../features/moriio_connector_usage.md) | Limited | Limited | Matching `DCP > 1` requires matching TP and interleave sizes. Writing from `DCP = 1` to `DCP > 1` requires MLA on sharded layers. |
| [Disaggregated P/D (Mooncake)](../features/mooncake_connector_usage.md) | Supported (request mode) | Not supported (layerwise) | Request-level transfer allows different PCP sizes across peers when `DCP = 1`. Layerwise transfer does not support DCP. |
| [KV cache checksums](../features/disagg_prefill.md#kv-cache-checksums) | Supported | Supported | Enable on both producer and consumer; loads must start on a producer block boundary. |

??? note "Attention backend constraints (when setting `--attention-backend`)"
    See [Attention Backend Feature Support](../design/attention_backends.md) for the full hardware and dtype matrix. Context-parallel constraints by backend:

    - **`FLASH_ATTN` / `FLASHINFER`**: DCP for compatible non-MLA models. FlashAttention 4 with FP8 KV dequantization on Hopper (SM90) does not support DCP.
    - **`FLASH_ATTN_DIFFKV`**: DCP for models with unequal Q/K and V head dimensions (FlashAttention 3 or 4).
    - **`FLASHMLA` / `FLASHINFER_MLA` / `ROCM_AITER_MLA`**: Dense MLA supports PCP or DCP separately. `FLASHINFER_MLA` DCP requires `--cp-kv-cache-interleave-size 1`.
    - **`FLASHMLA_SPARSE`**: Combined PCP + DCP on CUDA with `--kv-cache-dtype fp8_ds_mla`.
    - **`FLASHINFER_MLA_SPARSE`**: DCP on Blackwell (SM100); does not support combined PCP + DCP.
    - **`ROCM_AITER_MLA_SPARSE`**: Combined PCP + DCP on ROCm with plain `--kv-cache-dtype fp8` (`fp8_ds_mla` and `bfloat16` are not supported).

## Verification and troubleshooting

Before benchmarking throughput or latency, validate the deployment against a `PCP = DCP = 1` baseline at the same `TP` and `--max-model-len`:

1. Check the startup logs to confirm that the active context-parallel sizes, `--dcp-comm-backend`, `--kv-cache-dtype`, and attention backend match your configuration.
2. Compare `GPU KV cache size` and `Maximum concurrency` in the startup logs against the baseline.
3. Compare generated outputs with identical sampling parameters across a short prompt, a long multi-chunk prompt, a mixed prefill/decode batch, and a repeated prefix.

| Startup error or symptom | Resolution |
| --- | --- |
| `TP` must be divisible by `DCP` | With `PCP = 1`, set `--decode-context-parallel-size` to a divisor of `--tensor-parallel-size`. |
| `DCP` exceeds the supported maximum | For GQA/MQA models, reduce `--decode-context-parallel-size` to at most `TP / num_kv_heads` and confirm `(num_query_heads / num_kv_heads)` is divisible by `DCP`. |
| PCP requires an MLA model | Omit `--prefill-context-parallel-size` (or set it to `1`). For GQA/MQA models, use DCP to increase KV cache capacity. |
| Combined PCP + DCP rejected (sparse MLA or `ag_rs` required) | Confirm the model uses a supported sparse MLA architecture, pass `--dcp-comm-backend ag_rs`, and set `--kv-cache-dtype` to `fp8_ds_mla` (CUDA) or `fp8` (ROCm). Dense MLA models must run PCP or DCP separately. |
| Selected attention backend does not support DCP | Pick a DCP-capable `--attention-backend` for your GPU and KV cache dtype, or set `--decode-context-parallel-size 1`. |
| CUDA graph capture rejected with PCP | Start with `--enforce-eager`. Where your model and backend support decode graphs, use `FULL_DECODE_ONLY` or `FULL_AND_PIECEWISE`. |
| Changing `--dcp-kv-cache-interleave-size` has no effect | Replace it with `--cp-kv-cache-interleave-size`. In disaggregated serving, verify the resolved interleave size on both peers. |

For general multi-GPU and multi-node debugging, see [Troubleshooting Distributed Deployments](distributed_troubleshooting.md).

## Related resources

- **Architecture design**: [Context Parallelism Architecture](../design/context_parallel.md)
- **Community discussions**: `#sig-context-parallel` on [vLLM Slack](https://slack.vllm.ai/)
