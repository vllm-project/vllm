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
padded row count, so a captured CUDA graph takes one branch) is at most 1024,
and the amd-kernels entry's blocker accepts the call; the entries hold the row
counts where each kernel measured faster than the stock path (the column below,
for the pinned `AMD_KERNELS_TAG`). `fused_ep8` decides on the maximum `m` over
the DP group, so all EP ranks take the same branch. Where a route declines a
call (rows, shape, cache layout, feature such as prefill context parallelism),
the stock path runs and the reason is logged once. The route declarations are
in `vllm/models/deepseek_v41/amd/akr_routes.py`; every call site names its
route and amd-kernels entry.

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
| `mhc_seam` | AITER mHC seam (post-mix, pre-mix, Sinkhorn, RMSNorm), MXFP8 output | 1-288, 513-720 | |
| `mhc_tail` | last post-mix, collapse and final RMSNorm | 1-1024 | |
| `mhc_wo_b` | `wo_b` with the attention post-mix as epilogue | 1-64 | `mhc_seam`, `wo_a` |
| `mhc_ffn` | shared-expert down + routed add with the FFN post-mix as epilogue | 1-192 | `mhc_seam`, `shared_expert` |
| `lm_head` | bf16 `lm_head` GEMM | 113-128, 496-512 | |
| `main_proj` | DSpark draft input projection (MXFP8) | 640-1024 | |
| `draft_router` | DSpark draft router (128 experts, top 3) | 1-1024 | |
| `markov` | DSpark's sequential Markov draft steps in one launch | 1-160 requests | |

`fused_ep8` needs EP size 8 and the unfused shared expert; above 1024 rows per
rank MegaMoE runs. While the MoE-block routes are on, MegaMoE layers run the
shared expert after the routed experts on one stream.

## Configuration keys

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Use the routes where `amd-kernels` is installed and the shapes fit. |
| `serving_transient_gib` | `null` | Torch memory growth (GiB) the KV cache sizing keeps free for serving transients while routes are on, when the extensible KV cache is off (e.g. with a KV connector such as UMBP); the extensible KV cache measures this growth after warmup instead. `null` takes the largest a model with routes on declares (DeepSeek-V4.1: 20). |
| `disabled_routes` | `[]` | Routes that keep the stock kernels. A route whose prerequisite is disabled is off too. |
| `indexer_max_ctx` | `0` | Longest indexer row (compressed entries) the `indexer` kernel is sized for; 0 derives it from `--max-model-len` and each layer's compress ratio. A layer whose bound exceeds the kernel's limit stays on the stock indexer. |
| `ergo_replicated_vocab_table` | `false` | Ergo: keep the whole fp32 vocabulary table on every rank (+7.5 GiB per GPU at TP8) for `ergo_vocab_embed`. |
| `ergo_attn_proj_dual_weights` | `false` | Ergo: keep the row-major `wqkv` / `wo` next to the packed copies of `attn_qkv_fused` / `attn_wo_skinny` (+2.4 GiB per GPU at TP8). Off: weights are packed in place; `wo` rows above the skinny kernel's range run AITER's preshuffled-weight GEMM on them, `wqkv` rows above 512 unpack into a shared scratch. |
| `ergo_ffn_packed_weights` | `false` | Ergo: a copy of the shared-expert and layer-0 dense FFN weights for `shared_ffn` / `dense_ffn`, in the linears' own format: BF16 (+2.1 GiB per GPU), or the shared expert's online MXFP8 weights under `--quantization-config` targets. The route and the `--monokernel` decode kernel run them W8A16; the stock online MXFP8 linears are W8A8. |
| `ergo_relu2_row_skip` | `false` | Ergo: re-lay the routed experts' down projection in place at load (no extra memory) so that decode steps skip the rows ReLU² zeroes for a whole block of tokens. Needs expert parallelism; refuses EPLB, weight transfer, `ergo_fused_ep_prefill` and `--monokernel`, which serves the smallest decode steps faster. |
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

Without `--enable-expert-parallel` the routed experts are TP-sharded (w1 by
intermediate rows, w2 by hidden rows) and run AITER's MXFP4 stages, with the
MXFP8 intermediate and the routed rows all-gathered on the SDMA engines on
eager steps of 3072+ tokens. The shared expert's down projection is split by
hidden rows too, and rides the routed experts' chain. `moe_experts` (and with
it `moe_router` and `shared_overlap`) and `shared_ffn` then take the stock
path; the other routes, and `--monokernel` on the same weights, apply as above.
TP-sharded experts decode faster at one or two requests, and prefill runs at
about expert parallelism's speed.

| Route | Replaces | Rows | Needs |
| --- | --- | --- | --- |
| `attn_qkv_fused` | `wqkv` GEMM, q/k RMSNorm, RoPE and KV insert in one launch | 1-512 | |
| `attn_wo_skinny` | `wo` GEMM where the skinny kernel measured faster | 1-768 (1-288 with `ergo_attn_proj_dual_weights`) | |
| `attn_verify_fp8kv` | verify attention of the global (FP8 KV) layers | causal | |
| `attn_swa_verify` | verify attention of the sliding-window (BF16 KV) layers | causal | |
| `attn_prefill_fp8kv` | global-layer prefill / extend attention | <= 4096 new tokens per sequence | |
| `moe_experts` | AITER ReLU² MXFP4 stages + per-expert norm + weighted top-k sum | all | |
| `moe_router` | gate GEMM, sigmoid top-8, expert sort and MXFP8 rows in one launch | 1-288 | `moe_experts` |
| `shared_ffn` / `dense_ffn` | shared expert / layer-0 dense ReLU² MLP | 1-72 | `ergo_ffn_packed_weights` |
| `shared_overlap` | shared expert GEMMs on the aux stream beside the routed experts | | `moe_experts` |
| `tp_stage1` | the TP-sharded experts' BF16-activation stage 1 + intermediate quant on copy-engine steps, on MXFP8 hidden rows | 1024-16384 a chunk | TP-sharded experts, MXFP8 activations, copy-engine gathers |
| `tp_stage2` | the TP-sharded experts' intermediate gather into rows, sorts and stage 2 on copy-engine steps: stage 2 reads every rank's intermediate where it landed | 1024-16384 a chunk | TP-sharded experts, MXFP8 activations, copy-engine gathers |
| `tp_fused` | the TP-sharded experts' chain (stage 1, intermediate exchange, stage 2, combine with the shared expert's normed rows) in one cross-rank launch after a sort launch, on the no-sort router's MXFP8 rows and its own gate copy (+4 MiB per layer) | TP8 1-56, TP4 21-56 (the entry's rows) | TP-sharded experts, MXFP8 activations, a TP4 / TP8 group on one node |
| `ergo_boundary_attn` / `ergo_boundary_ffn` | TP all-reduce + residual / sandwich norms (+ next input norm) in one launch | 1-16384, larger steps in 16384-row slices (without a shared-expert term: 4-112, 4096-16384 a slice) | |
| `ergo_vocab_embed` | vocab-parallel embedding + all-reduce + layer-0 input norm | all | `ergo_replicated_vocab_table` |
| `ergo_aux_staging` | concatenation of DSpark aux hidden states and DBO micro-batch outputs | all | |
| `ergo_lm_head` | TP8 `lm_head` shard GEMM (weight permuted in place at load, so every caller uses it) | all | |
| `ergo_draft_markov` | the k sequential DSpark Markov steps in one launch | all | |
| `ergo_draft_markov_sharded` | FP32 draft head: draft `lm_head` + Markov chain over the vocab shards (Triton), writing the replicated cache | all draft steps | |
| `ergo_draft_attention` | drafter sliding-window draft-block attention (TRITON_ATTN) | all | |
| `ergo_draft_context_store` | drafter context K norm, RoPE and the K/V inserts of all draft layers | any | |

```bash
# Ergo with every route except the sharded draft Markov chain
--kernel-config '{"amd_kernels": {"disabled_routes": ["ergo_draft_markov_sharded"]}}'
```
