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
- `num_speculative_tokens` (prefill and decode may use different draft depths)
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
- `LBNHC` (token-major, formerly `NHD`) layout is supported but does **not** allow heterogeneous TP head splitting.
- Experimental `LBHNC` ↔ `LBNHC` permute: enable via `--kv-transfer-config '{"enable_permute_local_kv": true}'`. Not supported with HMA.

### Pipeline parallelism

P can use pipeline parallelism (PP) while D runs with `PP=1`. Each P stage
holds only some of the layers, so KV moves layer by layer: with the pull
`NixlConnector`, D reads each layer from the P stage that holds it; with the
push `NixlPushConnector`, each P stage writes its layers to D. See
[NIXL push-mode KV transfer](../design/nixl_kv_push_connector.md).

With `NixlPushConnector`, D can also use PP when P runs the same PP size and
splits the layers alike (e.g. the same `VLLM_PP_LAYER_PARTITION`): each P stage
then writes its layers to the D stage of the same rank only.

`PP>1` requires `bidirectional_kv_xfer=false` and `kv_role="kv_producer"`, or
`kv_role="kv_consumer"` with `NixlPushConnector`. Pull decode-side PP and
`kv_both` are unsupported: pull completion notifications count consumer TP
ranks, not PP stages. Bidirectional transfer would also make the PP producer
receive KV on later turns. Under PP, a hybrid SSM/Mamba model needs
`NixlPushConnector`, and every stage must hold an attention layer.

Current pull PP limitations:

- Only P can use PP; D must run with `PP=1`.
- DCP and mixed-memory KV caches are not supported.
- Hybrid cache groups of attention layers are supported; SSM/Mamba hybrids need `NixlPushConnector`. MLA and CSA-linear combinations that require HMA are currently rejected; other MLA/CSA combinations have not been validated for pull PP. The HMA setting alone does not determine the physical cache layout or whether hybrid allocation is required.
- Block-outermost packed layouts (`BLHNC` / `BHLNC`) on either endpoint are unsupported, whether HMA is enabled or disabled. A packed PP producer is rejected at initialization; a PP1 consumer can only reject a packed PP peer once its metadata is known. Use a non-packed layout supported by the attention backend, or check the separate push restrictions below. Sharing an allocation between HMA cache groups does not by itself make a layout packed.
- P and D must put each layer in the same KV cache group.

Current push PP + HMA limitations:

- A PP decode (consumer) needs a prefiller with the same PP size and layer
  split; a PP=1 decode takes KV from a prefiller of any PP size.
- DCP requires the same DCP size on P and D.
- Every stage of a hybrid SSM/Mamba model must hold an attention layer.
- HMA requires the same block size on P and D.
- Non-MLA attention under HMA requires decode TP to be no greater than prefill TP.
- Packed layouts under PP require MLA caches. Local and remote packed block strides may differ; layer pages must have equal sizes. MLA supports decode TP greater than prefill TP because its KV is replicated.

### Quantized KV cache

[Quantized KV cache](quantization/quantized_kvcache.md) (e.g., FP8) requires both P and D instances to use the **same** `cache_dtype`. Mismatched cache dtypes will fail the compatibility hash check during handshake.

- **Static quantization** (scales loaded from checkpoint): ✅ Supported. Scales are loaded independently by each instance from the model checkpoint.
- **Dynamic quantization** (scales computed at runtime): ❌ Not supported. Per-block scales are not transferred alongside KV cache data.
- **Packed-layout scales** (scales stored inline with weights): ✅ Supported. Scales are transferred together with the KV cache blocks.

## Kimi K3.1 DCP8 pair exchange on GB300

A decode with `dcp_pair_exchange` may pull from a prefill with
`pipeline_parallel_size` > 1. Set `"producer_pipeline_parallel": true` in the
decode's NIXL `kv_connector_extra_config` in that case, so that it groups the
draft's KV cache layers the way the prefill stages do. Otherwise requests fail
with a KV cache group count mismatch.

With `dcp_pair_exchange` enabled and `dcp_pair_exchange_transport` omitted,
the decode workers can gather rows directly from peers across two four-GPU
hosts. This requires CUDA IMEX, four units per chunk, and a packed layout
with 24 index and 24 latent pages. The 1,280-row and 1,408-row layouts need
about 166 MiB and 183 MiB of scratch space per GPU, respectively. Each GPU
also needs 1 GiB of free headroom.

All eight ranks verify the mappings at registration. Look for
`DCP FABRIC gather ready` in the worker logs. Unsupported groups use NCCL,
as do mixed transfers and transfers from prefill groups with DCP greater
than one. Set `dcp_pair_exchange_transport` to `nccl` to pin the existing
path. Explicit transport settings take precedence.
