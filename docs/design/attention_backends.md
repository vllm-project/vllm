# Attention Backend Feature Support

The priority and feature tables on this page are auto-generated from the
attention backend registry by
`docs/mkdocs/gen_files/generate_attention_backends.py`, based on the checks in
`AttentionBackend.validate_configuration()`.

## Setting the Attention Backend

### Command Line

There are two ways to specify the backend from the command line:

**Option 1: Using `--attention-backend` (simple)**

```bash
vllm serve <model> --attention-backend FLASH_ATTN
```

**Option 2: Using `--attention-config.backend` / `-ac.backend` (structured config)**

```bash
# Dot notation
vllm serve <model> --attention-config.backend FLASH_ATTN
vllm serve <model> -ac.backend FLASH_ATTN

# JSON format
vllm serve <model> --attention-config '{"backend": "FLASH_ATTN"}'
vllm serve <model> -ac '{"backend": "FLASH_ATTN"}'
```

> **Note:** `--attention-backend` and `--attention-config.backend` are mutually
> exclusive. Use one or the other, not both.

### Python API

Use `AttentionConfig` with the `LLM` class:

```python
from vllm import LLM
from vllm.config import AttentionConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum

# Method 1: Using AttentionConfig with enum
llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_config=AttentionConfig(backend=AttentionBackendEnum.FLASH_ATTN),
)

# Method 2: Using attention_backend parameter with string
llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_backend="FLASH_ATTN",
)
```

## Backend Selection Behavior

### Triton/FlashAttention Composite

On Hopper, `TRITON_FLASH_ATTN` is preferred for compatible multimodal-prefix
configurations. It uses Triton when the current queries need bidirectional
image attention and FlashAttention for causal text prefills and decode, with a
shared KV cache. The causal child must resolve to FA4. This happens
automatically for FA4-only shapes such as head size 512 and models whose
version policy promotes all layers to FA4, including Gemma 4. A standalone
head-size-256 configuration whose version policy selects FA3 falls back to
Triton for the whole layer.

No attention override is needed for supported multimodal models:

```bash
vllm serve google/gemma-4-31B-it
```

### Triton/FlashInfer Composite

On Blackwell, `TRITON_FLASHINFER` is preferred for compatible
multimodal-prefix configurations, including Gemma 4 with BF16 or FP8 KV cache. It uses
Triton when a batch's current queries require bidirectional image attention,
and FlashInfer for causal text prefills and decode. Historical image tokens
alone do not select Triton.

This instantiates `create_composite_attention_backend` from
`vllm/v1/attention/backends/composite.py` with Triton,
FlashInfer, and `MMPrefixAttentionRouting`. The reusable factory owns child
implementations, metadata dispatch, compatible cache requirements, and workspace
sharing. The routing policy selects the child and defines graph-capture safety.
Other combinations can reuse the same machinery.

The backend supports head dimensions 256/512, FP16/BF16 and FP8 KV cache,
and 64-token kernel pages with a head-major cache layout. TRTLLM handles causal
attention at both head dimensions; its hdim512 kernels do not support 128-token
pages.
For Gemma 4, full CUDA graphs cover single-token batches; multi-token batches
use the non-full-graph execution path. Models whose image masks extend beyond
the sliding window cannot use full attention graphs with this composite.
Context parallelism, R-SWA, attention sinks,
and adaptive verification are not supported by this composite.

It can also be selected explicitly:

```bash
vllm serve google/gemma-4-31B-it \
    --attention-backend TRITON_FLASHINFER
```

### Manual Selection

When you explicitly set a backend via `--attention-backend` or `AttentionConfig`:

1. The backend is **validated** against your configuration (model dtype, head
   size, compute capability, etc.)
2. If the backend **doesn't support** your configuration, an error is raised
   with the specific reason
3. If valid, the backend is used

Example error when selecting an incompatible backend:

```text
ValueError: Selected backend FLASHMLA is not valid for this configuration.
Reason: ['compute capability not supported']
```

### Automatic Selection

When no backend is specified (the default):

1. vLLM iterates through backends in **priority order** (see tables below)
2. Each backend is validated against your configuration
3. The **first compatible backend** is selected
4. If no backend is compatible, an error is raised listing all backends and
   their incompatibility reasons

## Backend Priority (CUDA)

When no backend is explicitly selected, vLLM chooses the first
compatible backend from these priority-ordered lists.

Priority is **1 = highest** (tried first).

### Standard Attention (MHA, MQA, GQA)

--8<-- "gen:priority-standard"

### MLA Attention (DeepSeek-style)

--8<-- "gen:priority-mla"

> **\*** For sparse MLA, FP8 KV cache always prefers `FLASHINFER_MLA_SPARSE`. With BF16 KV cache, `FLASH_ATTN_MLA_SPARSE_FA4` (then `FLASHINFER_MLA_SPARSE`) is preferred for low query-head counts (<= 16) on SM 10.x, while `FLASHMLA_SPARSE` is preferred otherwise.
>
> **Note:** ROCm and CPU platforms have their own selection logic. See the platform-specific documentation for details.

## Legend

| Column | Description |
| ------ | ----------- |
| **Dtypes** | Supported model data types (fp16, bf16, fp32) |
| **KV Dtypes** | Supported KV cache data types (`auto`, `fp8`, `fp8_e4m3`, etc.) |
| **Block Sizes** | Supported KV cache block sizes (%N means multiples of N) |
| **Head Sizes** | Supported attention head sizes |
| **Sink** | Attention sink support (for StreamingLLM) |
| **Non-Causal** | Non-causal (bidirectional) attention support for decoder models |
| **Sparse** | Sparse attention support (MLA only) |
| **MM Prefix** | Multimodal prefix full attention support |
| **DCP** | Decode Context Parallelism support (`--decode-context-parallel-size`) |
| **Attention Types** | Supported attention patterns (Decoder, Encoder, Enc-Dec) |
| **Compute Cap.** | Required CUDA compute capability (N/A for non-CUDA backends) |

**Symbols:** ✅ = Supported, ❌ = Not supported

## Standard Attention (MHA, MQA, GQA) Backends

--8<-- "gen:table-standard"

> **†** FlashInfer Native is the regular FlashInfer path. XQA is the SM90 decode path exposed through FlashInfer's TRTLLM decode API. trtllm-gen is used on SM100 and supports sinks. Disable XQA/trtllm-gen via `--attention-config.use_trtllm_attention=0`.
>
> **\*** Specify the FlashAttention version via `--attention-config.flash_attn_version=2`, `3`, or `4`. Default is FA4 on SM100+ (Blackwell), FA3 on SM90 (Hopper), FA2 otherwise.

### b12x

The b12x backend supports causal decoder attention on NVIDIA SM120 and SM121
GPUs. b12x ships with FlashInfer (`flashinfer-python>=0.7.2`). Select it with:

```bash
vllm serve <model> --attention-backend b12x
```

### ROCM_AITER_FA GQA decode kernel

On ROCm gfx950 (MI355X), `ROCM_AITER_FA` runs decode and speculative-decode verify
with a dedicated FlyDSL kernel (full-attention and sliding-window layers) instead of
AITER paged or unified attention when all of these hold:

- FP8 KV cache (`--kv-cache-dtype fp8`) in the default (unshuffled) layout;
- an attention layer with head size 64, 8 query heads per KV head, at most 16 KV
  heads on each rank and no attention sinks, logit soft cap or ALiBi;
- a decode batch in which every request has the same number of query tokens, 1 to 8
  (plain decode, or 1 to 7 draft tokens; for full-attention layers, fewer than two
  requests per compute unit).

The kernel is enabled automatically and needs FlyDSL (`flydsl`, installed with
recent `aiter`). It reads the KV cache in the backend's 16- or 32-token kernel
blocks. Other layers and
batches use the AITER kernels. Muse Spark (128 / 16 heads of 64) is one model with
this shape. The entry point is `vllm/v1/attention/ops/rocm_gqa_verify.py`.

### FlashInfer Cake

`CAKE` is the `FLASHINFER` backend with its paged decode and prefill calls on
FlashInfer's Cake FMHA kernels (`backend="cake"`) instead of trtllm-gen, on
NVIDIA SM100 and SM103 GPUs. FlashInfer picks the Cake route for each call;
shapes outside Cake's optimized routes run on its slow reference kernel.

## MiniMax M3 Sparse Attention Backends

Block-sparse GQA backend used by MiniMax M3 sparse ("lightning indexer")
layers. It is wired in directly by the model and is not part of the
automatic priority lists above. A lightning indexer scores KV blocks, the
top-k blocks (plus fixed init/local blocks) are selected, and attention
attends only to those blocks; index keys live in a separate side cache.

--8<-- "gen:table-minimax"

## MLA (Multi-head Latent Attention) Backends

MLA uses separate backends for prefill and decode phases.

### Prefill Backends

To explicitly select a prefill backend, use
`-ac.mla_prefill_backend=<BACKEND>` (e.g., `FLASH_ATTN`, `FLASHINFER`).
Otherwise, the prefill backend is selected automatically at runtime based on
hardware and configuration.

--8<-- "gen:table-mla-prefill"

> **‡** Automatic selection tries FlashAttention first. On Blackwell
> (SM100), the fallback order is TRT-LLM Ragged, FlashInfer, then
> TokenSpeed MLA; for (qk_nope_head_dim=192, qk_rope_head_dim=64,
> v_head_dim=256) TRT-LLM Ragged is tried before FlashAttention. On other
> GPUs, only FlashAttention is considered.

### Shard-Q Q8KV8 Sparse Prefill

`--dsa-prefill-backend flashmla_sparse_q8` enables Q8KV8 for eligible target
prefills on eight SM90 GPUs. It uses a sparse MLA kernel adapted from SGLang.
Build vLLM from source with SM90 enabled and CUDA 12.9 or newer to include
`vllm._q8_sparse_mla`. An upstream precompiled wheel may lack this extension.

Use the FlashMLA sparse backend, a BF16 model with 64 query heads, 512 latent
dimensions, 64 RoPE dimensions, and an index top-k divisible by 128. Q8KV8
requires TP8, DP1, PCP1, DCP1 and the default Shard-Q mode. It is incompatible
with HiSparse and `sparse_mla_shard_q_mode=fuse_sp`, which can include decode
tokens in the sequence shards and skip the query exchange.

```bash
vllm serve "$MODEL_PATH" \
  --dtype bfloat16 \
  --tensor-parallel-size 8 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --attention-backend FLASHMLA_SPARSE \
  --kv-cache-dtype fp8_ds_mla \
  --attention-config '{"sparse_mla_shard_q":true}' \
  --dsa-prefill-backend flashmla_sparse_q8
```

The Shard-Q exchange assembles all 64 heads for each query in BF16. The
prefill path casts Q to FP8 and requantizes each chunk's context into temporary
FP8 storage. Both use E4M3 with scale 1. The persistent `fp8_ds_mla` cache
keeps its original 656-byte rows. Each query retains its own top-k indices.
Decode, MTP verification and MTP draft layers keep their existing paths.

To verify activation, send an uncached prompt long enough for a step to
include at least `sparse_mla_shard_q_min_tokens` prefill tokens (default 1024)
and a context longer than the model's index top-k. The first Q8 launch logs
`Q8KV8_PREFILL_EXEC scope=post_exchange_target_prefill_only`. Short steps
continue to use the standard attention path.

You can also set `--attention-config.dsa_prefill_backend`. Supplying both
forms raises an error. To restore the baseline, omit the option and
restart the engine. Compare accuracy and end-to-end
latency with the same sampling and prefix-cache settings, including the
cost of the Q cast and KV preparation.

### Decode Backends

MLA decode backends are selected using the standard
`-ac.backend=<BACKEND>` argument (e.g., `FLASHMLA`, `TRITON_MLA`).

--8<-- "gen:table-mla-decode"

> **Note:** `nvfp4` on `FLASHINFER_MLA` also needs BF16 activations, head size 576, SM100/SM103, FlashInfer 0.7.4 or newer with its experimental kernel sources (its Cake NVFP4 MLA decode) and a CUDA 13.4+ toolkit; see [NVFP4 KV Cache for Dense MLA](../features/quantization/quantized_kvcache.md#nvfp4-kv-cache-for-dense-mla).

### DeepSeek V4 Decode Backends

DeepSeek V4 sparse MLA uses its own decode backends, selected via
`--attention-backend=<BACKEND>` (e.g., `FLASHMLA_SPARSE_DSV4`,
`FLASHINFER_MLA_SPARSE_DSV4`). They share the V4 sparse-index
pipeline (compressor + SWA + indexer, 256-token blocks, head 512);
default on NVIDIA is `FLASHINFER_MLA_SPARSE_DSV4` on SM12x and
`FLASHMLA_SPARSE_DSV4` on other supported CUDA architectures.

--8<-- "gen:table-mla-v4-decode"
