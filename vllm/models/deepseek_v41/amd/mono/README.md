# DeepSeek-V4.1-Flash mono decode layer (gfx950, FlyDSL)

One fused decoder layer for vLLM's decode steps on MI355X: the attention seam,
the attention, the attention all-reduce, the FFN seam, the MoE and the MoE
all-reduce, in two persistent launches a layer. A layer outside the whole-layer
kernels keeps vLLM's attention and runs the rest -- the attention all-reduce,
the FFN seam, the MoE and its all-reduce -- as one launch (the FFN launch).
ATOM's V4.1 mono decode
(ROCm/ATOM `atom/models/deepseek_v41/mono`) is the reference design: the seam
and MoE stages (`stages/`) and the framework under them (`common/`) are adapted
from it, each file naming its origin; the attention stages (`attention/`) are
new, reading vLLM's KV records and weights as loaded.

## Scope

- Layers: the whole layer on all 40 backbone layers. K1 takes the residual
  settled, without folding the previous output in, on layer 0 (the embedding
  broadcast to the four streams) and after an Engram write (layers 1 and 14,
  vLLM's Engram running before K1). On the index sources (2, 8, 14, 20 with
  their compressor; 24, 28, 32, 36) K1 also hands out its normed input and bf16
  qr, vLLM's compressor and indexer run between K1 and K2, and K2 builds the
  key table from that top-k. The FFN launch serves a layer outside these (an
  MXFP8 KV cache, another indexer). The DSpark draft's three layers run the same
  K1 / K2 on a runner of their own (128 experts / top-3, window-only attention over
  the block's non-causal SWA rows).
  The paths interleave freely (same tensors at the layer boundary).
- Steps: decode only (FULL graph or eager), M <= 48 rows (8 requests x 6
  DSpark tokens), TP2 / TP4 / TP8 (gfx950), `fp8_ds_mla` KV records (ROCm) or,
  on gfx950, plain fp8 rows (`--kv-cache-dtype fp8_e4m3`, `MonoBuild.plain_fp8_kv`),
  text tokens (the routing bias is `e_score_correction_bias`).
- Tuned builds (`MonoBuild.tuned`): the target's whole layers at TP2 on gfx950,
  of every compress ratio, compile paths tuned for those step widths, bit-exact
  against the generic code that every other build (the FFN launch's too)
  compiles unchanged; they have a scratch layout of their own. At TP4 and TP8
  every layer's K1 (the DSpark draft's too) takes its tuned paths
  (`MonoBuild.tuned_front`), and so does the FFN seam of K2 and of the FFN
  launch (`MonoBuild.tuned_seam`, on the generic layout). `MonoBuild.generic`
  builds the generic code for them too: the numerics test's bit-for-bit
  reference.
- Contract: a drop-in for `DeepseekV4DecoderLayer.forward`:
  in  `x` (the previous FFN output, reduced, bf16 [M, 5120]), `residual`
      (bf16 [M, 4, 5120]), `post_mix` [M, 4, 1], `res_mix` [M, 4, 4],
      `pre_mix` [M, 4] (f32, the previous seam's)
  out the MoE output (reduced), the residual after the FFN seam, and that
      seam's post / comb / pre mixes.

## Launches

    K1  seam (stages/seam.py): slice (160 x 32 columns): fold x into the
        residual (post x + sum comb r), the collapsed input (pre . R'), partial
        mixes (fn . R') and sums of squares -> gate (S): 24 mixes -> pre / post
        / comb (Sinkhorn 20) -> norm (S): attn_norm -> vLLM MXFP8 -> X8
        attention front (attention/front.py): wqkv, q / kv norms + KV insert,
        wq_b + RoPE -> Q
    K2  attention back (attention/back.py): split attention, combine + inverse
        RoPE, wo_a, wo_b; the bf16 wo_b partial pushed to every rank
        FFN seam: reduce (the ranks' partials summed in rank order, fp32 ->
        bf16: the attention output), slice, gate, norm -> the MoE input (a
        tuned seam: reduce fused into the slice, then norm, then gate)
        MoE (stages/moe.py): xq, router (bf16 GEMV, f32 logits), route
        (sqrtsoftplus + bias, top-6, renormalized x 1.5), shared expert (MXFP8
        GEMVs, clamped SiLU), ug (MXFP4 x MXFP8 per expert of the step's
        union), down (+ routing weight, top-k order; + shared) -> push, rank-order
        sum -> out
    FFN K2 without the attention back: push (160 x 32 columns) of vLLM's
        unreduced wo_b output, as its bits, to every rank's attention region,
        then K2's FFN seam and MoE (the same code, `layer.run_ffn`)

## Execution model and hand-offs

- Grid = 256 CTAs (one a CU, all resident), 512 threads a CTA, LDS a per-stage
  union. A stage is a task table: CTA `b` runs tasks `b, b + 256, ...`, stages
  in order; a consumer only waits on earlier stages, so no deadlock while the
  grid is resident. A GEMV task issues its weight loads before it polls its
  activations.
- In a launch: tagged pairs (value + tag in one 8 B store) or plain data +
  flags, at device scope. The tag is the launch pair's epoch (K1 `2e + 1`,
  K2 or the FFN launch `2e + 2`), a device word their CTA 0 moves on once every
  CTA has marked the launch done: no clearing between steps, no host step hook, every argument
  a fixed device pointer (graph-safe).
- Across ranks: one symmetric uncached buffer a rank (aiter `UncachedIpcHeap`),
  every rank holding every peer's address; pushes are system-scope stores of
  (value, tag) pairs. Every rank runs the same launches, so the epochs agree;
  peer regions alternate by epoch parity, and a rank cannot run two steps ahead
  of a peer (each step's reduce waits on every rank's push).

## Numerics (the vLLM path each stage reproduces)

- Seams: aiter `mhc_fused_post_pre_delayed_rmsnorm` (post fold order, fn as
  bf16 hi + lo, products summed in order, Triton sigmoid / exp / rcp).
- Attention: vLLM's ROCm chain. `mxfp8(x)`: one E8M0 per 32 values,
  `code = clamp(ceil(log2(amax / 448)) + 127, 0, 254)`; weights in vLLM's
  row-major e4m3 [N, K] with [N/32, K/32] E8M0 scales (one shared copy); KV
  records as vLLM's insert writes them (dims 0..447 e4m3 with a UE8M0 per 64,
  RoPE dims bf16, 584 B); keys = the sliding window plus the top-k compressed
  rows, softmax in base 2 with the attention sink folded in.
- Attention over plain fp8 rows: rows and q as vLLM's full-cache insert writes
  them (all 512 dims e4m3 under the per-tensor KV / q scales, RoPE in fp32 with
  no bf16 rounding before the quant); the split runs fp8 MFMAs throughout like
  aiter's Gluon `sparse_mla_fp8` (e4m3 q x keys, P scaled by 2^log2(448) to
  e4m3, P x values), each 128-key step one 16x16x128 scaled MFMA. A split
  knows its chunk's exact max before the exponent, so P has no lazy-rescale
  headroom to leave.
- MoE: vLLM's router (bf16 gate GEMV, f32 logits, `topk_hash_softplus_sqrt`)
  and AITER a8w4 `fused_moe` (interleaved gate / up, swiglu limit 10, weights
  in aiter's (16, 16) shuffle and `shuffle_scale` order); the shared expert as
  vLLM's MXFP8 block-32 linears with `silu_and_mul_with_clamp`.
- All-reduces: exact, fp32 in rank order -> bf16. vLLM's decode all-reduces at
  M <= 48 are below its INT4 quick-reduce threshold, so vLLM runs them exact too.

## Validation

- Per layer against vLLM's own modules in a TP process group (`DeepseekV4MoE`,
  the mHC seams, the attention chain, the all-reduce), real checkpoint weights.
- Bench: layers of one type back to back in one HIP graph, cold weights,
  us per layer, M = 1..48, TP2 / TP4; then e2e (AgentX, InferenceX#3690
  recipe).
