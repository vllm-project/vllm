# Muse Spark decode monokernel (MI355X, FlyDSL)

`--monokernel` for `MuseSparkForCausalLM` on MI355X: decoder layers 1-60 of
a speculative verify step run as persistent FlyDSL launches, from one layer's
attention output to the next layer's q, o-gate and KV insert. vLLM's own
attention op runs between the launches, except where a launch runs the
attention itself (below); layer 0, layer 61 and every step the kernels do not
cover run vLLM's stock path.

## Scope

- Deployment (checked at startup; a deployment that cannot run the kernels
  raises): gfx950 with 256 CUs, tensor parallel size 8 with
  `--enable-expert-parallel` (linear placement, 32 experts a rank, no EPLB),
  no PP / DP / DCP / PCP, Quark OCP-MXFP4 W4A4 experts on `AITER_MXFP4_MXFP4`
  (shuffled weights and scales), the fused QK-norm / RoPE / KV insert,
  `ROCM_AITER_FA` with a bf16 or fp8 (`--kv-cache-dtype fp8` / `fp8_e4m3`)
  KV cache in the LBHNC layout (block size 16: the default under
  `--monokernel`; another `--block-size` raises), DSpark with 7 draft tokens,
  no LoRA, sleep mode or weight transfer. KV connectors only without per-layer
  hooks: `OffloadingConnector` (`--kv-offloading-size`),
  `SimpleCPUOffloadConnector`, `UMBPStoreConnector`, or a `MultiConnector` of
  them. The kernels read KV only through the block table and below each
  request's length, so blocks a connector loads are read like any other.
- Steps (checked every forward; anything else runs stock): uniform decode
  verify batches of 1-16 requests x 8 tokens, FULL CUDA graph or eager.
  8 / 16 rows run K3 (S = 8 / 16); 24-128 rows run HA + HM + HB with the rows
  padded up to S = 32 / 64 / 96 / 128 (`nrows` = the real rows).
  `--additional-config '{"monokernel_requests": [1, 2]}'` limits the kernels
  to steps of those request counts (and their builds); the others run stock.
  `--additional-config '{"monokernel_ep_ring1": true}'`: at load every rank
  receives a copy of rank r + 1's routed experts (w13, w2 and their scales,
  about 48 GiB a rank, so the KV cache shrinks by as much). Each K3 launch then
  computes one placement from the step's routing, identical on every rank:
  rank r runs the highest-indexed used experts of rank r + 1 that minimize the
  largest per-rank expert count. A weight refresh re-sends the copies. With
  `--expert-replica-config '{"placement": "ring1"}'` the regular path already
  holds those copies: the kernels view them (no extra memory) and the option
  defaults to on.

## Launches (layer i, 1 <= i <= 60)

    K3  o-norm x gate, o_proj, all-reduce, attention boundary (post-attn norm,
        gated residual, pre-FFN norm), router + pre-expert projection, top-8,
        pre-expert norm, the local experts (gate-up, SwiGLU, down, post-expert
        norm, weighted sum), EP all-reduce, post-expert projection, FFN
        boundary (post-FFN norm, gated residual, layer i+1's input norm),
        layer i+1's QKV + O-gate GEMV, QK-norm, RoPE, KV insert
    HA  K3 up to the pre-expert norm; the residual stream token-sharded
    HM  the local experts; the partials pushed to their owner ranks
    HB  EP reduce, post-expert projection, FFN boundary, QKV, KV insert; the
        stream all-gathered only where a full copy is read (DSpark aux layers,
        layer 61)

Fused attention: at 8, 16 and 24-32 rows every layer from layer 2 runs its
verify attention at the head of K3_i / HA_i (`kernels/attn_frag.py`) instead
of vLLM's op: split over all 256 CTAs by
(request, kv head, key range), then merged before o_proj. It reads layer i's
q from the previous launch, layer i's KV cache through its KV cache
group's `block_table` (int32) and `seq_lens` (int32), the softmax scale of the
layer's attention impl, and for sliding-window layers vLLM's window (2047, 0)
(only blocks inside the window are read). The builds stage block ids for up
to 1M keys a request; with a larger `max_model_len` every layer runs vLLM's
op. 40-128 rows keep vLLM's op.

## Contract with vLLM

- Weights: read in place from vLLM's parameters (`kernels/` builds take
  vLLM's layouts): QKV + O-gate rows `[q | k | v | o_gate]` per rank,
  `o_proj`, the fp32 router with the output multiplier folded in (rows
  `[32 r, 32 r + 32)`), `pooler` / `unpooler` row slices, the experts after
  `shuffle_weight(layout=(16, 16))` and the scales after `e8m0_shuffle`. The
  norm multipliers are small bf16 copies (`weight + gain_center`).
- FP8 dense: with the online `fp8_per_channel` QKV + O-gate, `pooler` and
  `unpooler` (all three, every layer) the K3 and HA / HB builds (`fp8=True`)
  read their e4m3 `[N, K]` weights and fp32 row scales in place, widen the
  weights to bf16 exactly and scale each tile's partial sums by its rows'
  scales (W8A16; the activations stay bf16). Only the builds up to 32 rows are
  made; 40+ rows run the stock FP8 layers.
- KV: layer i+1's `kv_cache` `[block][kv head][16 tokens][K 64 | V 64]` bf16
  and its group's `slot_mapping` (`slot < 0` = graph padding, skipped); the
  block stride is a launch argument.
- fp8 KV (e4m3): the insert stores `bf16(x) * (1 / k_scale)` (or `v_scale`)
  saturated to +-448 and rounded to nearest even, as vLLM's fused insert. The
  fused attention widens e4m3 to bf16 (exact), multiplies the softmax scale
  by `k_scale` and the output by `v_scale`. Both read the layer's
  `_k_scale` / `_v_scale` (fp32, one element) by address.
- Fused attention: one descriptor table a build and step shape (12 words a
  layer: q, KV cache and block stride, block table and row stride, seq_lens,
  output, scratch, request count, scale, K / V scale pointers, the next SWA layer of the KV cache
  group). Tables are keyed by their contents
  and written once (a pinned-buffer copy when first seen during graph capture).
- Geometry records (K3): an SWA launch leaves seq_len and the page ids behind the descriptor rows
  for the attention split of the group's next SWA layer (`kernels/attn_frag.py`).
- 8-row SWA launches hand the attention split's partials to the merge as 16 B units that carry
  the launch's tag. A 16 B load must then see an aligned 16 B store whole: gfx950 does, as far as
  we have observed, but its ISA does not promise it.
- q leaves without the QK scale: vLLM's attention applies
  `0.125 * qk_scale_factor` as its softmax scale.
- Peers: one `cudaMalloc` buffer a rank and build, opened by every rank through
  IPC handles exchanged on the TP CPU group (plain device memory, not the
  uncached custom all-reduce buffers). Buffers are allocated at load time and
  every launch argument is a fixed pointer, so the launches are captured in
  vLLM's FULL graphs.
- Health: a wait on a peer rank times out instead of hanging and leaves a
  record in the build's health words; `compute_logits` copies them back
  asynchronously every step and raises on a timeout (the first time, and the
  first time after a graph capture, it waits for the copy).

## Numerics

The kernels keep the MoE activations in bf16 (MXFP4 weights x bf16
activations). The stock W4A4 path quantizes the expert inputs and the SwiGLU
output to MXFP4, so `--monokernel` outputs differ from the stock path (and
prefill, which runs stock, uses W4A4). Other differences are reduction order
(router, GEMVs, all-reduces in rank order) and the bf16 norm multipliers.
