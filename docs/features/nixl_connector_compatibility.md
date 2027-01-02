# NixlConnector Compatibility Matrix

This page documents the feature compatibility of **disaggregated prefilling with the NixlConnector**. For general usage instructions, see the [NixlConnector Usage Guide](nixl_connector_usage.md). For an overview of disaggregated prefilling, see [Disaggregated Prefilling](disagg_prefill.md).

!!! note
    This page reflects the current state of the codebase and is subject to change as features evolve. Entries marked 🟠 or ❌ may link to tracking issues. See the [NIXL connector roadmap](https://github.com/vllm-project/vllm/issues/33702) for upcoming feature development.

**Legend:**

- ✅ = Fully supported
- 🟠 = Partial support (see footnotes)
- ❌ = Not supported
- ❔ = Unknown / not yet validated
- 🚧 = Work in progress

!!! info "Universally supported features"
    The following features work with **all** model architectures when using NixlConnector PD disaggregated serving:

    [Chunked Prefill](../configuration/optimization.md#chunked-prefill) |
    [APC (Prefix Caching)](automatic_prefix_caching.md) |
    [Data Parallel](../serving/data_parallel_deployment.md) |
    CUDA graph |
    Logprobs |
    Prompt Logprobs |
    [Prompt Embeds](prompt_embeds.md) |
    Multiple NIXL backends (UCX, GDS, LIBFABRIC, etc.)

## Model Architecture x Capability

<style>
td:not(:first-child) {
  text-align: center !important;
}
td {
  padding: 0.5rem !important;
  white-space: nowrap;
}

th {
  padding: 0.5rem !important;
  min-width: 0 !important;
}

th:not(:first-child) {
  writing-mode: vertical-lr;
  transform: rotate(180deg)
}
</style>

| Model type | <abbr title="Basic Prefill/Decode disaggregation">Basic PD</abbr> | <abbr title="Speculative Decoding">Spec Decode</abbr> | <abbr title="Heterogeneous Tensor Parallelism (P TP != D TP)">Hetero TP</abbr> | <abbr title="Cross-layer blocks optimization">Cross-layer blocks</abbr> | <abbr title="Sliding Window Attention">SWA</abbr> | <abbr title="CPU host buffer offload (e.g. TPU)">Host buffer</abbr> | <abbr title="Different block sizes on P and D">Hetero block size</abbr> |
| - | - | - | - | - | - | - | - |
| Dense Transformers | ✅ | ✅<sup>1</sup> | ✅ | ✅<sup>2</sup> | ✅ | ✅ | 🟠<sup>3</sup> |
| MLA (e.g. DeepSeek-V2/V3) | ✅ | ✅<sup>1</sup> | 🟠<sup>4</sup> | ✅<sup>2</sup> | ✅ | ✅ | 🟠<sup>3</sup> |
| Sparse MLA (e.g. DeepSeek-V3.2) | ✅ | ✅<sup>1</sup> | 🟠<sup>4</sup> | ✅<sup>2</sup> | ✅ | ✅ | 🟠<sup>3</sup> |
| Hybrid SSM / Mamba | ✅ | ❔ | 🟠<sup>5</sup> | ❌ | ✅ | ✅ | ❌<sup>6</sup> |
| MoE | ✅ | ✅<sup>1</sup> | ✅ | ✅<sup>2</sup> | ✅ | ✅ | 🟠<sup>3</sup> |
| Multimodal | ❔ | ❔ | ❔ | ❔ | ❔ | ❔ | ❔ |
| Encoder-Decoder | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |

<sup>1</sup> P and D instances must use compatible speculation configurations.
See [Configuration Notes](#configuration-notes) below for what must match and
what may differ.

<sup>2</sup> Cross-layer contiguity is achieved by using a `BLHNC` layout (set via `VLLM_KV_CACHE_LAYOUT=BLHNC`).

<sup>3</sup> Supported only when HMA is **not** required (i.e., non-hybrid models). Block IDs are remapped automatically. Only P block size < D block size is supported.

<sup>4</sup> MLA KV cache is replicated across TP workers, so heterogeneous TP works but there is no head-splitting. When P TP > D TP, only a single read is executed (redundant ranks are skipped). D TP > P TP also works.

<sup>5</sup> Hybrid SSM/Mamba models (including GDN) support heterogeneous TP in both directions, provided one TP size is an integer multiple of the other and the conv state uses the DS layout (set `VLLM_SSM_CONV_STATE_LAYOUT=DS`). Mamba2 additionally requires both TP sizes to divide `n_groups`; otherwise the handshake fails.

<sup>6</sup> HMA (required by hybrid models) does not support different remote block sizes.

For CSA-linear models such as Qwen3.8-Flash-Next, `NixlConnector` (pull)
accepts different P and D TP sizes even when one rank holds several KV heads
on one side and only one on the other. `NixlPushConnector` requires a decode TP
no greater than the prefill TP for these models, unless they use MLA: TP1 P →
TP2 D is rejected, while TP2 P → TP1 D is accepted.

Models with circular buffers require matching P/D block sizes
and ring capacities. If the defaults differ, set the same `--block-size` on
both instances. For Qwen3.8-Flash-Next, Ling (Bailing V3), GLM5Next, HY V4 Flash
and DeepSeek V4.1, the ring capacity also depends on `num_speculative_tokens`.
For Step5, it also depends on `--tensor-parallel-size`, so P and D may need the
same TP size.

## Configuration Notes

### What must match between P and D

By default, a **compatibility hash** is checked during handshake. P and D instances must agree on:

- vLLM version and NIXL connector version
- Model (architecture, dtype, number of KV heads, head size, number of hidden layers)
- Model revision when pinned with `--revision` (compared by resolved commit;
  two unpinned instances ignore Hub commits, while a pinned and an unpinned
  instance do not match)
- Attention backend of the attention KV caches (Mamba/SSM and sparse-MLA indexer
  backends do not count, since a pipeline-parallel stage may start on, or hold
  none of, those layers)
- KV cache dtype (`cache_dtype`)
- EAGLE/MTP-style speculative method and draft-model configuration
- NIXL transfer mode (push vs pull) — a push (WRITE) connector and a pull (READ)
  connector use incompatible transfer protocols and must never be paired

!!! warning
    Disable the hash check with `--kv-transfer-config '{"kv_connector_extra_config": {"enforce_handshake_compat": false}}'` at your own risk.

### What can safely differ between P and D

- `tensor-parallel-size` (heterogeneous TP, subject to model restrictions above)
- `block-size` (heterogeneous block size, subject to restrictions above)
- Number of KV cache blocks (determined by available memory on each instance)
- `num_speculative_tokens` (draft depths may differ only if the resulting
  cache layouts, including ring capacities, are compatible, and both sides
  recompute the same number of prompt tokens; for multi-module MTP models that
  number depends on the depth, so use the same depth on P and D)
- Draft-model `attention_backend` (each instance auto-selects independently; the
  resulting KV block layout is validated at handshake time rather than via the
  compatibility hash)
- `prefill_context_kv_only` in the speculative config, set on the prefill instance
  only (DFlash-based drafters such as DSpark, Model Runner V2): its drafter only
  writes the context K/V the decode instance reads, so it drafts nothing,
  reserves no lookahead KV slots and, for draft models that support it, frees
  the draft weights only drafting reads

### KV cache layout

- NixlConnector defaults to **`LBHNC`** (head-major, formerly `HND`) layout for optimal transfer performance (non-MLA models).
- Splitting heads across TP ranks with a token-major layout (e.g. `LBNHC`, formerly `NHD`) can require a separate transfer descriptor per token and head shard. Prefer a head-major layout (`LBHNC` or `BLHNC`) where every attention backend supports it. Qwen3.8-Flash-Next sparse attention (QSA) supports `BLNHC` and `BLHNC`, but P/D transfers with `BLHNC` have not been benchmarked. If you override `VLLM_KV_CACHE_LAYOUT`, use the same value on both P and D. vLLM warns at startup if the connector's preferred layout is not supported.
- Experimental `LBHNC` ↔ `LBNHC` permute: enable via `--kv-transfer-config '{"enable_permute_local_kv": true}'`. Not supported with HMA.

### Pipeline parallelism

P can use pipeline parallelism (PP) while D runs with `PP=1`. Each P stage
holds only some of the layers, so KV moves layer by layer: with the pull
`NixlConnector`, D reads each layer from the P stage that holds it; with the
push `NixlPushConnector`, each P stage writes its layers to D. See
[NIXL push-mode KV transfer](../design/nixl_kv_push_connector.md).

For both connectors, `PP>1` requires `kv_role="kv_producer"` and
`bidirectional_kv_xfer=false`. Decode-side PP, including `kv_both`, is unsupported: completion notifications count consumer TP ranks, not PP stages. Bidirectional transfer would also make the PP producer receive KV on later turns. Every stage of a hybrid SSM/Mamba model must hold an attention layer.

Current pull PP limitations:

- Only P can use PP; D must run with `PP=1`.
- DCP and mixed-memory KV caches are not supported.
- Hybrid cache groups of attention layers, alone or with SSM/Mamba layers, are supported. MLA and CSA-linear combinations that require HMA are currently rejected; other MLA/CSA combinations have not been validated for pull PP. The HMA setting alone does not determine the physical cache layout or whether hybrid allocation is required.
- Block-outermost packed layouts (`BLHNC` / `BHLNC`) on either endpoint are unsupported, whether HMA is enabled or disabled. A packed PP producer is rejected at initialization; a PP1 consumer can only reject a packed PP peer once its metadata is known. Use a non-packed layout supported by the attention backend, or check the separate push restrictions below. Sharing an allocation between HMA cache groups does not by itself make a layout packed.
- P and D must put each layer in the same KV cache group.

Current push PP + HMA limitations:

- Only the prefiller (producer) may be PP-sharded; decode-side PP is not supported.
- DCP requires the same DCP size on P and D.
- HMA requires the same block size on P and D.
- Non-MLA attention under HMA requires decode TP to be no greater than prefill TP.
- Packed layouts under PP require MLA caches. Local and remote packed block strides may differ; layer pages must have equal sizes. MLA supports decode TP greater than prefill TP because its KV is replicated.

### Quantized KV cache

[Quantized KV cache](quantization/quantized_kvcache.md) (e.g., FP8) requires both P and D instances to use the **same** `cache_dtype`. Mismatched cache dtypes will fail the compatibility hash check during handshake.

- **Static quantization** (scales loaded from checkpoint): ✅ Supported. Scales are loaded independently by each instance from the model checkpoint.
- **Dynamic quantization** (scales computed at runtime): ❌ Not supported. Per-block scales are not transferred alongside KV cache data.
- **Packed-layout scales** (scales stored inline with weights): ✅ Supported. Scales are transferred together with the KV cache blocks.
