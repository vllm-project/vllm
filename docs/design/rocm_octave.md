# Octave KV: a 3-bit KV cache for ROCm

`ROCM_OCTAVE` is an attention backend for AMD GPUs that keeps the KV cache of
full-attention layers at 3-4 bits per value, with native HIP kernels on RDNA3,
CDNA3, and RDNA4. Select it with `--kv-cache-dtype octave_k3v3_compact`,
`octave_k3v3` or
`octave_k3v4` (the backend is picked from the cache dtype;
`--attention-backend ROCM_OCTAVE` also works). The name comes from the 3-bit
codes: each one indexes an eight-level codebook.

## Why it exists

Long-context serving on AMD GPUs is bounded by KV-cache memory long before it
is bounded by compute. The existing options on ROCm were:

- fp16/bf16 KV (`TRITON_ATTN`, `ROCM_ATTN`): 16 bits per value.
- fp8 / int8 per-token-head: 8 bits per value.
- `TURBOQUANT`: 3-4 bits per value, but its kernels are Triton (store and
  decode) and its prefill goes through FlashAttention; it does not support the
  fused multi-step MTP draft.

Octave KV targets the same bit budget as TurboQuant with HIP kernels written for
the AMD matrix instructions (WMMA on RDNA3 and RDNA4, MFMA on CDNA3),
reading the packed cache directly in decode, and with
multi-token verification (MTP / speculative decoding) as a first-class case.

## Supported models

The format exploits *partial rotary embeddings*: models whose attention heads
apply RoPE to a fraction of the head dims. The native kernels are built for
head size 256 with 64 rotary dims (`partial_rotary_factor = 0.25`), the
attention shape of the Qwen3-Next / Qwen3.5 / Qwen3.6 / Qwen3.8 family (dense
and MoE, e.g. Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B). Like the MLA
backends, which serve only models with multi-head latent attention, Octave KV is
tied to an attention shape, not to a model.

Models with full RoPE (Llama, Qwen3, Mistral, ...) or other head sizes are
rejected with an explicit error. Sliding window, ALiBi, attention
sinks, soft-capping and encoder attention are not supported.

RDNA3 and CDNA3 decode support GQA groups of 1, 2, 4, 6, or 8 query heads per
KV head. RDNA4 dense decode also supports these groups and has a generic
kernel for other positive integer ratios. The ratio is computed per GPU.
For example, Qwen3.5-122B-A10B has 32 query heads and 2 KV heads. TP=2 gives
a local ratio of 16, which RDNA4 can handle. TP=4 gives a local ratio of 8,
which all three tiers support.

## Format

One slot per (token, KV head). V is always rotated as one 256-dim block
(random signs, then a Walsh-Hadamard transform) and gets 3 or 4 bits per dim.
K has two layouts:

- **Block K** (`octave_k3v3`, `octave_k3v4`): four 64-dim blocks, each rotated
  on its own. The first block holds exactly the 64 rotary dims and gets 4 bits
  per dim, the three NoPE blocks 3 bits; each block has its own scale.
- **Compact K** (`octave_k3v3_compact`): rotated over all 256 dims like V,
  3 bits per dim, one scale. The rotation spreads the rotary dims over the
  whole head, so they need no extra bits; slots pad to 4 bytes instead of 8.

| Bytes (block K) | Content |
| --- | --- |
| `[0, 32)` | K RoPE block, 4-bit codes |
| `[32, 104)` | K NoPE blocks, 3-bit codes |
| next `256·v/8` | V, `v`-bit codes |
| next 10 | fp16 scales (K blocks 0-3, V) |

| Bytes (compact K) | Content |
| --- | --- |
| `[0, 96)` | K, 3-bit codes |
| `[96, 192)` | V, 3-bit codes |
| `[192, 196)` | fp16 scales (K, V) |

| Cache dtype | Slot bytes | Bits per value |
| --- | --- | --- |
| `octave_k3v3_compact` | 196 | 3.06 |
| `octave_k3v3` | 216 | 3.38 |
| `octave_k3v4` | 248 | 3.88 |

For reference, `turboquant_3bit_nc` uses 198 bytes and `turboquant_k3v4_nc`
230.

After the rotation the coordinates are close to Gaussian, so each code
indexes the Lloyd-Max codebook of N(0, 1) for its width, stored as int8
(`LUT` in the reference): a code `c` of a block with scale `s` stands for
`LUT[c] · s / 64`. The scale is chosen so that `x · x̂ = |x|²`. A
least-squares fit minimizes the reconstruction error but shrinks every
reconstructed vector (by about 3% at 3 bits), which flattens the softmax and
scales down the attention output; at 380k tokens it cost 2-3× more NLL than
this scale, at the same size. The quantizer is dynamic: no calibration, no per-model
dictionaries. The kernels map four codes to their int8 values with one
`v_perm_b32` (two for 4-bit codes), so the codebook costs nothing in
bandwidth and the dot products stay integer. The byte layout's source of
truth is the PyTorch reference in `vllm/v1/attention/ops/rocm_octave.py`.

Why these layouts: measured on real Q/K/V of Qwen3.8-27B (32k tokens, every
full-attention layer, attention-output error), both K layouts sit on the same
bytes-versus-error curve, about 25-30% below TurboQuant at equal size; block
K reaches the 4-bit rotary block, compact K the smallest slot. Rotating the
rotary block alone at 3 bits does not work (one layer reaches 32% error);
rotating it with the rest of the head does. Moving bits between K and V or
weighting K channels by query energy did not help at a fixed size. The int8
codebook loses nothing against the floating-point one.

Attention runs in the rotated space: the query is rotated like K and the
output is rotated back once per query. The rotations are orthogonal, so the
scores are those of the unrotated vectors.

## Kernels and data flow

| Step | Kernel | File |
| --- | --- | --- |
| Cache write | `octave_cache_store`: one wave per slot, rotate + quantize + pack | `csrc/attention/octave_attn.cu` |
| Decode / MTP verify (≤128 query tokens per request) | `octave_decode`: split-KV; WMMA tier on gfx11, portable dot4 tier elsewhere; consecutive query tokens of a request share each K/V read | `octave_decode_wmma_rdna3.cu`, `octave_attn.cu` |
| Split reduce + inverse V rotation | `reduce_kernel` | `octave_attn.cu` |
| Prefill | `octave_prefill`: phase 1 reads the cached prefix from the packed cache (int8 WMMA for QK with per-segment scales, fp16 WMMA for PV), phase 2 attends to the chunk's own unquantized K/V and merges | `octave_prefill_rdna3.cu` |
| Q/K/V chunk rotation for prefill | `octave_rotate` | `octave_attn.cu` |
| Codebooks (`v_perm_b32` tables) and byte layout | — | `octave_format.cuh` |

The metadata builder builds, on the device and without host syncs, the
per-query request and causal-length maps the kernels index by. They are what
makes MTP verification batches (several query tokens per request, each with
its own causal length) work without special cases, and they give cudagraph
padding queries a K length of 0.

## Architecture contract

Kernels are native: HIP or FlyDSL, never Triton. There is no fallback: an
architecture without a required kernel is rejected at startup with an error
naming what is missing. The kernels in this tree are HIP; a FlyDSL kernel
(for example a CDNA prefill) must keep the same signature and semantics, pass
the same tests, and report a clear error when `flydsl` is not installed.

`ROCM_OCTAVE` selects the native implementation for RDNA3, CDNA3, or RDNA4.
Runtime testing covers `gfx1100`, `gfx942` (MI300), `gfx1201` (ROCm 10), and
`gfx1200`. CMake builds the RDNA3/CDNA3 sources and registers
their ops when the target list includes `gfx1100` or `gfx942`. For other
targets in the same build, those architecture-specific kernels compile as
empty stubs. Kernel dispatch identifies other RDNA3 targets as unvalidated.

| Piece | gfx1100 (RDNA3) | gfx942 (CDNA3 / MI300) | gfx1201/gfx1200 (RDNA4) |
| --- | --- | --- | --- |
| int8 dot4 | `v_dot4_i32_iu8` | `v_dot4_i32_i8` | Signed `sudot4` |
| Cache store, reduce, rotate | portable | portable (decode reduce: gfx942 kernel) | Native HIP |
| Decode | WMMA | MFMA (`v_mfma_i32_16x16x32_i8`) | WMMA and scalar kernels |
| Prefill | WMMA | MFMA | Streamed WMMA, FP16-expanded WMMA, and packed HIP |

For RDNA4 targets, CMake compiles the kernels in `csrc/attention/octave_rdna4/`
into the same `_C_stable_libtorch` extension. The kernels use the same Octave
cache formats and causal metadata. Dense prefill selects a path based on the chunk size,
prefix length, query/head tiling, and available workspace. Streamed prefill
reads the packed prefix directly. Expanded prefill unpacks the prefix for reuse
across query positions. The packed path can run with one split and no split
scratch. The metadata builder reserves shared workspace before graph capture.
RDNA4 also provides packed sparse attention for QSA.

gfx1151 and gfx1150 run the gfx1100 WMMA kernels. gfx1151 matches gfx1100's
register file (1536 VGPRs per SIMD) and compiles them unchanged; gfx1150 has
1024 VGPRs per SIMD (160 per wave for a 24-wave prefill block), so block-K
`prefix_attn` narrows its PV LDS lookahead (`DEPV = 2`) on `gfx1150` to keep
zero scratch spills across all prefill formats. gfx1152 and gfx1153 are not
enabled.

The portable dot4 decode stays as the reference tier the tests compare the
native tiers against.

To add an architecture:

1. Implement `octave_prefill` for it, in HIP or FlyDSL (same signature and semantics as
   `octave_prefill_rdna3.cu`: phase-1 partials over the packed prefix, phase-2
   chunk attention and merge, rotated space in and out).
2. Add a decode tier, or validate the portable dot4 kernel there.
3. Add the architecture to the CMake guard, to `_kernel_tier` and
   `supports_compute_capability` in
   `vllm/v1/attention/backends/rocm_octave_attn.py`, and to the test gate.
4. Run `tests/kernels/attention/test_rocm_octave.py`: every kernel is checked
   against the PyTorch reference, and `test_decode_matches_reference` runs
   both the fast and the portable decode tier.

## Sparse MLA latents: `octave3_mla`

`--kv-cache-dtype octave3_mla` applies the same idea to the latent KV cache of
sparse multi-head latent attention (DeepSeek-V3.2-style sparse MLA with a
top-k indexer), served by `ROCM_AITER_MLA_SPARSE`. It is used for GLM-5.3 and
Kimi-K3.1; the stock comparison is `fp8_ds_mla`.

Row per token (head of 512 latent + 64 rope dims, 276 bytes vs 656 for
`fp8_ds_mla`):

| Part | Bytes | Encoding |
| ------ | ------- | ---------- |
| Latent codes | 192 | 512 dims after random signs + Walsh-Hadamard, nearest 3-bit Lloyd-Max code of N(0, 1) |
| Latent scales | 16 | one fp16 per 64 dims, chosen so that x . x_hat = \|x\|^2 |
| Rope dims | 64 | 64 unrotated rope dims in fp8 e4m3 |
| Rope scale | 4 | one fp32 (amax / 448) |

The rotation is folded into `W_UK` / `W_UV` at load time, so decode never
applies an inverse rotation. The DSA indexer cache stays in its stock format.

- Store: a Triton kernel rotates, quantizes and packs each new token's row in
  place in the paged cache.
- Prefill: the prefill requests' rows, including the step's own tokens as
  stored in the packed cache, are expanded once to BF16 and the stock
  sparse-MLA prefill runs on them.
- Decode: the sparse-MLA Triton decode reads packed rows directly.

With decode context parallelism (`--decode-context-parallel-size`), each rank
stores and attends its own interleaved shard of every request's tokens and the
partial outputs are merged by log-sum-exp; GLM-5.3 needs
`--cp-kv-cache-interleave-size 4` because its indexer cache is whole-block.

Accuracy matches `fp8_ds_mla` on GLM-5.3 and Kimi-K3.1 (GSM8K within run-to-run
spread; RULER-style needle retrieval 100% at 8k-967k tokens), with 2.2x (GLM-5.3)
and 1.8x (Kimi-K3.1) the KV tokens on the same memory. Throughput gains appear
once `fp8_ds_mla` runs out of KV (long context, many concurrent requests); at
short context or low concurrency the two are within a few percent.

## Results

### Capacity

**RDNA3 (gfx1100).** 4× RX 7900 XTX, Qwen3.8-27B W4A16, tensor
parallel 4, MTP k=3, 8 GB of KV cache per GPU.

| KV cache | Tokens that fit |
| --- | --- |
| fp16 | TBD |
| `turboquant_k3v4_nc` | 1,790,625 |
| `octave_k4v4` | 1,402k |
| `octave_k3v3` | 1,679k |

**RDNA4 (gfx1201).** 2× Radeon AI PRO R9700, Qwen3.8-27B-FP8 with BF16
activations, tensor parallel 2, and a fixed KV-cache budget of 8,393,906,176
bytes per GPU. The server used a 65,536-token model limit, a batch limit of
8,192 tokens, and a limit of 256 sequences. Token capacity is the engine's
startup estimate for the model's attention and recurrent-state cache.

| KV cache | Engine KV capacity (tokens) |
| --- | ---: |
| BF16 (Triton attention) | 228,631 |
| FP8 (segmented attention) | 419,430 |
| `octave_k3v4` | 707,788 |
| `octave_k3v3` | 793,713 |
| `octave_k3v3_compact` | 854,589 |

### Speed

TBD: `vllm bench serve` (random prompts, no prefix reuse) TTFT and TPOT at
8k / 32k / 100k / 380k input, and per-layer kernel times from
`benchmarks/attention_benchmarks`.

### Quality

TBD: GSM8K (`tests/evals/gsm8k/gsm8k_eval.py`, 1319 questions, 5-shot,
temperature 0.6) and next-token NLL over a 380k-token document.

## Reproducing

```bash
vllm serve Qwen/Qwen3.8-27B --kv-cache-dtype octave_k3v4 ...
pytest tests/kernels/attention/test_rocm_octave.py
python benchmarks/attention_benchmarks/benchmark.py \
    --backends ROCM_OCTAVE --kv-cache-dtype octave_k3v4 \
    --model Qwen/Qwen3.8-27B --head-dim 256 --num-q-heads 6 --num-kv-heads 1 \
    --batch-specs q1s100k q4s100k q2ks100k
```
