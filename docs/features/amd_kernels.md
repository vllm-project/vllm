# amd_kernels routes on ROCm (DeepSeek-V4.1-Flash)

[amd-kernels](https://github.com/Inferact/amd-kernels) is a library of FlyDSL
kernels for AMD Instinct gfx950 GPUs (MI350X / MI355X), each tuned for one
model's shapes. vLLM calls it through *routes*: one route replaces one stock
kernel or chain of kernels, at the token counts where it measured faster, and
the stock kernel runs everywhere else. The routes are configured with
`--kernel-config '{"amd_kernels": {...}}'` (`KernelConfig.amd_kernels`).

This page covers DeepSeek-V4.1-Flash served with data and expert parallelism on
8 GPUs (DEP8: `--data-parallel-size 8 --tensor-parallel-size 1
--enable-expert-parallel --moe-backend aiter_mega_moe`). Each model that uses
amd-kernels declares its own routes; a model reads only its own.
[Amazon Ergo](#ergo-tp8--ep8) served with TP8 + EP8 has its own routes,
listed at the end.

## Requirements and defaults

- ROCm on gfx950, `VLLM_ROCM_USE_AITER=1`, and the `amd-kernels` package
  importable. `docker/Dockerfile.rocm` installs the revision this vLLM version
  was validated with (`AMD_KERNELS_TAG`).
- AITER 0.1.29.post1 or newer with FlyDSL 0.5.0.
- With those in place every route is **on by default** (`enabled: true`).
  Elsewhere (other GPUs, other models, `amd-kernels` not installed) nothing
  changes. The server log lists the active routes at startup
  (`amd_kernels routes (deepseek_v41): ...`) and warns once for a route that is taken out
  (`amd_kernels route X disabled: <reason>`).

```bash
# all routes (the default once amd-kernels is installed)
--kernel-config '{"amd_kernels": {"enabled": true}}'
# all routes except the fused EP8 MoE
--kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep8"]}}'
# stock kernels only
--kernel-config '{"amd_kernels": {"enabled": false}}'
```

## Routes

A route serves a call when it is on, the call's token count `m` (the static,
padded row count, so a captured CUDA graph takes one branch) is in the route's
rows below (at most 1024 for most routes), and the amd-kernels entry's blocker
accepts the call; the entries hold the row counts where each kernel measured
faster than the stock path (the column below, for the pinned
`AMD_KERNELS_TAG`). `fused_ep8` decides on the maximum `m` over the DP group,
so all EP ranks take the same branch. Where a route declines a call (rows,
shape, cache layout, feature such as prefill context parallelism), the stock
path runs and the reason is logged once. The route declarations are in
`vllm/models/deepseek_v41/amd/akr_routes.py`; every call site names its route
and amd-kernels entry.

| Route | Replaces | Rows `m` | Needs |
| --- | --- | --- | --- |
| `rope_insert` | q RoPE + fp8 cast, KV RoPE + fp8 sliding-window insert | 1-1024 | |
| `norm_dual` | q and kv RMSNorm, q as MXFP8 for both `wq_b` linears | 1-1024 | |
| `compressor` | compressor pool, norm, RoPE, cache insert, indexer key store | 1-1024 | |
| `kv_score` | compressor `kv_score` + indexer `weights_proj` in one GEMM | 1-1024 | |
| `dense_gemm` | fused `wq_a` + `wkv`, indexer `wq_b` (MXFP8) | 1-768 | |
| `wq_b` | attention `wq_b` on `norm_dual`'s MXFP8 rows | 769-1024 | `norm_dual` |
| `indexer` | decode rows of the MXFP4 top-512 indexer | 1-768 | |
| `sparse_mla` | decode rows of the AITER sparse MLA, MXFP8 epilogue | 1-768 | |
| `wo_a` | grouped `wo_a` GEMM with an MXFP8 epilogue | 1-1024 | |
| `wo_b` | `wo_b` on `wo_a`'s bf16 output | 769-1024 | `wo_a` |
| `router` | backbone router (384 experts, top 6) | 1-1024 | |
| `shared_expert` | shared expert `gate_up` + clamped SiLU-mul for `mhc_ffn` | 1-192 | |
| `fused_ep8` | MegaMoE's routed experts (backbone and DSpark draft layers): dispatch, both GEMMs, combine in one launch | 1-1024 per rank | |
| `fused_ep8_shared` | the target layers' FP8 shared expert (`gate_up`, clamped SwiGLU, `down`) and its add, inside the `fused_ep8` launch; also skips `mhc_ffn` | 1-512 per rank (`ExpertParallel.runs_shared_expert`), MXFP8 input | `fused_ep8` |
| `mhc_seam` | AITER mHC seam (post-mix, pre-mix, Sinkhorn, RMSNorm), MXFP8 output | 1-384, 513-720 (1-4096 when it also emits DSpark's auxiliary state) | |
| `mhc_tail` | last post-mix, collapse and final RMSNorm | 1-1024 | |
| `mhc_wo_b` | `wo_b` with the attention post-mix as epilogue | 1-64 | `mhc_seam`, `wo_a` |
| `mhc_ffn` | shared-expert down + routed add with the FFN post-mix as epilogue | 1-192 | `mhc_seam`, `shared_expert` |
| `lm_head` | bf16 `lm_head` GEMM | 113-128, 496-512 | |
| `main_proj` | DSpark draft input projection (MXFP8) | 640-1024 | |
| `draft_router` | DSpark draft router (128 experts, top 3) | 1-1024 | |
| `markov` | DSpark's sequential Markov draft steps in one launch | 1-160 requests | |

`fused_ep8` needs EP size 8, the unfused shared expert and MXFP8 activations
(it is off with `--quantization-config.moe.activation mxfp4`); above 1024 rows
per rank MegaMoE runs. While the MoE-block routes are on, MegaMoE layers run the
shared expert after the routed experts on one stream.

`fused_ep8_shared` decides on the DP-group maximum like `fused_ep8`; where it
serves, the MoE block runs no shared expert of its own and the next layer
takes the plain `mhc_seam`. Elsewhere (more rows, the DSpark draft layers) the
launch runs the routed experts alone and the stock shared expert path runs.
The kernel takes no bf16 rows with the shared expert, so the route fails at
load unless every target layer's MoE input is MXFP8 codes on every call.
It keeps a copy of the shared expert in the kernel's layout (about 36 MB per
layer); weight updates refresh it in place.

## Configuration keys

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Use the routes where `amd-kernels` is installed and the shapes fit. |
| `serving_transient_gib` | `null` | Torch memory growth (GiB) the KV cache sizing keeps free for serving transients while routes are on, when the extensible KV cache is off (e.g. with a KV connector such as UMBP); the extensible KV cache measures this growth after warmup instead. `null` takes the largest a model with routes on declares (DeepSeek-V4.1: 20). |
| `disabled_routes` | `[]` | Routes that keep the stock kernels. A route whose prerequisite is disabled is off too. |
| `fused_ep8_fp8_return` | `false` | DeepSeek-V4.1 `fused_ep8` (experimental, target layers): calls the kernel sizes for 511 or more rows per rank (its 128-row tier and the top of its 64-row tier) return the routed rows as MXFP8 instead of BF16 (about half the xGMI bytes). |
| `fused_ep8_fp4_dispatch` | `false` | DeepSeek-V4.1 `fused_ep8` (experimental, target layers): calls whose DP-group maximum is above the kernel's bound (160 rows per rank) send the routed rows as MXFP4 and run the experts' first GEMM as FP4 x FP4. |
| `fused_ep8_fp4_gemm2` | `false` | DeepSeek-V4.1 `fused_ep8` (experimental, with `fused_ep8_fp4_dispatch`): those calls also quantize the routed experts' activations to MXFP4 on their rank and run the second GEMM as FP4 x FP4. |
| `indexer_max_ctx` | `0` | Longest indexer row (compressed entries) the `indexer` kernel is sized for; 0 derives it from `--max-model-len` and each layer's compress ratio. A layer whose bound exceeds the kernel's limit stays on the stock indexer. |
| `ergo_replicated_vocab_table` | `false` | Ergo: keep the whole fp32 vocabulary table on every rank (+7.5 GiB per GPU at TP8) for `ergo_vocab_embed`. |
| `ergo_attn_proj_dual_weights` | `false` | Ergo: keep the row-major `wqkv` / `wo` next to the packed copies of `attn_qkv_fused` / `attn_wo_skinny` (+2.4 GiB per GPU at TP8). Off: weights are packed in place; `wo` rows above the skinny kernel's range run AITER's preshuffled-weight GEMM on them, `wqkv` rows above 512 unpack into a shared scratch. |
| `ergo_ffn_packed_weights` | `false` | Ergo: a copy of the shared-expert and layer-0 dense FFN weights for `shared_ffn` / `dense_ffn`, in the linears' own format: BF16 (+2.1 GiB per GPU), or the shared expert's online MXFP8 weights under `--quantization-config` targets. The route and the `--monokernel` decode kernel run them W8A16; the stock online MXFP8 linears are W8A8. |
| `prefill_warmup` | `true` | Before CUDA graph capture, run every linear at each AITER GEMM bucket above the captured sizes and a few prefill-sized dummy steps, so FlyDSL does not trace kernel variants while serving (adds about 90 s to startup). |

## Ergo (TP8 + EP8)

Amazon-FMR/Ergo on 8 x MI355X with `--tensor-parallel-size 8
--enable-expert-parallel` and DSpark speculative decoding. The routes serve
decode, verify and prefill steps of every size up to the bounds below, where
their amd-kernels entry accepts the call. With `--monokernel`, the mono decode
kernel runs the target layers of the steps it serves; the routes serve
everything else, including the attention of those steps and the drafter.
Every route checks its amd-kernels entry's blocker and runs the stock path
(logging the reason once) where it declines. The routes are declared in
`vllm/models/ergo/amd/akr_attention.py`, `akr_glue.py`, `akr_spec.py` and
`ops/moe.py`.

| Route | Replaces | Rows | Needs |
| --- | --- | --- | --- |
| `attn_qkv_fused` | `wqkv` GEMM, q/k RMSNorm, RoPE and KV insert in one launch | 1-512 | |
| `attn_wo_skinny` | `wo` GEMM where the skinny kernel measured faster | 1-768 (1-288 with `ergo_attn_proj_dual_weights`) | |
| `attn_verify_fp8kv` | verify attention of the global (FP8 KV) layers | causal | |
| `attn_swa_verify` | verify attention of the sliding-window (BF16 KV) layers | causal | |
| `attn_prefill_fp8kv` | global-layer prefill / extend attention | <= 4096 new tokens per sequence | |
| `moe_experts` | AITER ReLU² MXFP4 stages + per-expert norm + weighted top-k sum | all | |
| `moe_router` | gate GEMM, sigmoid top-8 and MXFP8 rows in one launch (no expert sort: the experts sort) | 1-448 | `moe_experts` |
| `shared_ffn` / `dense_ffn` | shared expert / layer-0 dense ReLU² MLP | 1-72 | `ergo_ffn_packed_weights` |
| `shared_overlap` | shared expert GEMMs on the aux stream beside the routed experts | | `moe_experts` |
| `ergo_boundary_attn` / `ergo_boundary_ffn` | TP all-reduce + residual / sandwich norms (+ next input norm) in one launch | 1-32768 (without a shared-expert term: 4-112, 4096-32768) | |
| `ergo_vocab_embed` | vocab-parallel embedding + all-reduce + layer-0 input norm | all | `ergo_replicated_vocab_table` |
| `ergo_aux_staging` | concatenation of DSpark aux hidden states and DBO micro-batch outputs | all | |
| `ergo_lm_head` | TP8 `lm_head` shard GEMM (weight permuted in place at load, so every caller uses it) | all | |
| `ergo_draft_markov` | the k sequential DSpark Markov steps in one launch | all | |
| `ergo_draft_markov_sharded` | FP32 draft head: draft `lm_head` + Markov chain over the vocab shards (Triton), writing the draft-logits cache (replicated, or the verifying rank's rows under batch-sharded sampling) | all draft steps | |
| `ergo_draft_attention` | drafter sliding-window draft-block attention (TRITON_ATTN) | all | |
| `ergo_draft_context_store` | drafter context K norm, RoPE and the K/V inserts of all draft layers | any | |

```bash
# Ergo with every route except the sharded draft Markov chain
--kernel-config '{"amd_kernels": {"disabled_routes": ["ergo_draft_markov_sharded"]}}'
```
