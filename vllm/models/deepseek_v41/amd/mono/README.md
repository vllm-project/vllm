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
  key table from that top-k. At TP8 on plain fp8 rows K1 also runs the index
  source's kv_score and weights_proj GEMVs on its normed input (`stages/ixp.py`,
  between the q / kv norms and wq_b), and the compressor and the indexer's query
  chain take those outputs. The FFN launch serves a layer outside these (an
  MXFP8 KV cache, another indexer). The DSpark draft's three layers run the same
  K1 / K2 on a runner of their own (128 experts / top-3, window-only attention over
  the block's non-causal SWA rows).
  The paths interleave freely (same tensors at the layer boundary).
- Steps: decode only (FULL graph or eager), M <= 48 rows (8 requests x 6
  DSpark tokens), TP2 / TP4 / TP8 (gfx950), `fp8_ds_mla` KV records (ROCm) or,
  on gfx950, plain fp8 rows (`--kv-cache-dtype fp8_e4m3`, `MonoBuild.plain_fp8_kv`),
  text tokens (the routing bias is `e_score_correction_bias`). On gfx942 the
  replay batch of an eager prefill step also runs here, as decode-only steps of
  32 rows, once the JIT warmup that follows the capture of the decode graphs
  has compiled that step width (so not without graphs or without the warmup),
  when the batch has no replay graph, serving is text-only with fixed
  verification, and only its last request keeps more rows than a decode holds
  (`DeepseekV41RocmModelState._replay_parts`).
- Tuned builds (`MonoBuild.tuned`): on gfx950, the target's whole layers at
  TP2 and the target's and DSpark draft's whole layers at TP4 and TP8, of every
  compress ratio, compile paths tuned for those step widths, bit-exact against
  the generic code that every other build (the FFN launch's too) compiles
  unchanged; they have a scratch layout of their own. At TP4 and TP8 every
  layer's K1 (the DSpark draft's too) takes its tuned paths
  (`MonoBuild.tuned_front`), and so does the FFN seam of K2 and of the FFN
  launch (`MonoBuild.tuned_seam`, on the generic layout). `MonoBuild.generic`
  builds the generic code for them too: the numerics test's bit-for-bit
  reference. A TP4 / TP8 ratio-2 target layer at up to 24 rows
  (`MonoBuild.tp4_tuned`) also moves tag-free peer words and runs a shorter
  chain in front of the MoE; the FFN seam's tag-free words
  (`MonoBuild.dense_seam`) serve every TP4 / TP8 layer at up to 24 rows.
- gfx942's fast build (`MonoBuild.fast`): at TP8 on an MI300X (304 compute
  units), K2 runs one CTA a CU (`arch.k2_ctas`) and the whole
  layers take paths built for that grid: the attention all-reduce as a
  reduce-scatter and an all-gather on the CTAs past 256, a split K1 seam and
  front, the MoE's up / gate GEMVs on a fold-encoded copy of w13
  (`weights942.fold_copy`), at steps of up to 18 rows as tasks of one FP4
  group whose waves run one w13 tile each (`runner.ug_groups_at`,
  `RouteShape.ug_wave_tiles`). At a step of exactly 6 rows (one request's),
  where K1 is on its split plan, a layer's K2 and the next layer's K1 run as
  one launch on K2's grid (`DSV41MonoLayer.merges`). At every step width an
  index source's K2 lists the layer's keys in its split units
  (`back.kt_word`); the other gfx942 builds take them from a launch of
  `keylist.py` between vLLM's indexer and K2. They give the other paths'
  values bit for bit.
  The FFN launch beside it (`MonoBuild.k2`) keeps its 256 CTAs and a plain
  copy of w13: a target layer's is unchanged, a DSpark draft layer's takes
  the tuned seam (`MonoBuild.tuned_seam`) and, at every step width, ug tasks
  of one group at a tile a wave; at one token tile also K2's sq seam and
  route (`layer._ffn_sq`). Under
  `VLLM_BATCH_INVARIANT`, on another GPU (an MI325X among them), in a TP
  group that mixes MI300X with another GPU, and at TP4, gfx942 compiles its
  256-CTA kernels unchanged.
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
        RoPE (a window-only layer on TP4 / TP8 finishes in the split unit:
        `fuse_finish`), wo_a, wo_b; the bf16 wo_b partial pushed to every rank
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

A layer's K2 and the next layer's K1 run as one launch (`layer.build_mono_k2k1`)
at every step width of 1..8 requests (6 rows a request, 5 for the draft's
layers; `mono_decode.MERGE_WIDTHS`, TP4 and TP8; at TP2 the target's layers at
1..4 requests; gfx942's fast build at one request): the K2 body without its
reduce stage, then the K1 body, whose seam slice takes the MoE's partials
straight from the peers. The FP4 groups an ug task takes are per TP size and
step width (`runner.ug_groups_at`). The MoE's down stage runs by queue units
(`moe.run_down_y`, `moe_plan.down_y` by TP size and width).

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
  a fixed device pointer (graph-safe). K2 issues its first split loads
  (`split_head` / `split_rows`) before it reads the epoch, and marks the launch
  done after the attention back stage.
- Across ranks: one symmetric uncached buffer a rank (aiter `UncachedIpcHeap`),
  every rank holding every peer's address; pushes are system-scope stores of
  (value, tag) pairs. Every rank runs the same launches, so the epochs agree;
  peer regions alternate by epoch parity, and a rank cannot run two steps ahead
  of a peer (each step's reduce waits on every rank's push).
  The TP4 / TP8 tuned builds' two all-gathers (FFN seam, MoE) push tag-free
  words instead (`common/sync.py`, `dense_put`), in regions past the tagged
  ones. A tag-free wait gives up after `DENSE_SPIN_LIMIT` (2^31 - 1)
  back-to-back re-polls, minutes, and sets a sticky error word in the rank's
  peer buffer; K1's index projections (`stages/ixp.py`) flag the same word
  when a part wait gives up. Each runner (the target's, and the DSpark draft's
  with its own peer buffer) asserts its word is 0 once a step, at the first
  layer it launches.
  gfx942's fast build keeps its reduce-scatter and all-gather regions there
  (`layer.rsag_shift`) and no tag-free words, in K2 or in the FFN launch
  beside it (`MonoBuild.dense_seam`).

## DSpark draft head and glue (gfx950; outside the layer launches)

- `draft_head.py`: with greedy drafts, the 5 Markov positions run vocab-sharded
  in one Triton launch (each rank's lm_head shard, the bias of the previous
  token, a cross-rank argmax by tagged words in peer memory). Probabilistic
  drafts at TP8 run the same way in `draft_head_sampled.py` (vLLM's keyed
  Gumbel noise, tagged 64-bit words, the full-vocabulary draft logits staged
  from the peers' shards); other TP sizes keep `ops/fused_markov.py`.
- `draft_embed.py`: the block's embedding as one launch that reads each token's
  row from the owner rank's vocab shard in peer memory, writing the rows and
  the hc_mult streams. Where it does not apply, the draft takes the target's
  lookup (`glue.fused_embedding`).
- `draft_ctx.py`: `main_norm` and the MXFP8 quantization of `main_x` in one
  kernel (the FULL graph's context step), the three layers' kv columns as one
  GEMM on stacked weights, kv_norm + RoPE + insert of the three layers in one
  launch on fp8_e4m3 caches, and mHC post + collapse + final norm as one
  kernel.

## Numerics (the vLLM path each stage reproduces)

- Seams: aiter `mhc_fused_post_pre_delayed_rmsnorm` (post fold order, fn as
  bf16 hi + lo, products summed in order, Triton sigmoid / exp / rcp).
- Attention: vLLM's ROCm chain. `mxfp8(x)`: one E8M0 per 32 values,
  `code = clamp(ceil(log2(amax / 448)) + 127, 0, 254)`; weights in vLLM's
  row-major e4m3 [N, K] with [N/32, K/32] E8M0 scales (one shared copy); KV
  records as vLLM's insert writes them (dims 0..447 e4m3 with a UE8M0 per 64,
  RoPE dims bf16, 584 B), or plain fp8 rows (below); keys = the sliding window
  plus the top-k compressed rows, softmax in base 2 with the attention sink
  folded in.
- Attention over plain fp8 rows: rows and q as vLLM's full-cache insert writes
  them (all 512 dims e4m3 under the per-tensor KV / q scales, RoPE in fp32 with
  no bf16 rounding before the quant); the split runs fp8 MFMAs throughout like
  aiter's Gluon `sparse_mla_fp8` (e4m3 q x keys, P scaled by 2^log2(448) to
  e4m3, P x values), each 128-key step one 16x16x128 scaled MFMA. A split
  knows its chunk's exact max before the exponent, so P has no lazy-rescale
  headroom to leave. The merged launch, the tuned builds, `fuse_finish` and
  `split_head` / `split_rows` take plain rows too.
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

### gfx942 at TP8: the cases that need eight MI300X

CI's MI300 nodes have 1, 2 and 4 GPUs, so its gfx942 steps
(`.buildkite/test_areas/monokernels.yaml`) skip every TP8 case, and with them
what the ranks of the fast build (`MonoBuild.fast`) exchange. Run the two
files on eight MI300X before changing this directory:

```bash
pytest -v -s tests/models/test_dsv41_mono_numerics.py
pytest -v -s tests/models/test_dsv41_mono_layers.py
```

They give `11 passed, 11 skipped` and `14 passed, 12 skipped` there (the skips
are gfx950's cases), in about 28 minutes and about an hour with a cold JIT
cache. A node of fewer GPUs skips these twelve as "needs 8 GPUs":

- `test_mono_fast_build_matches_main_942`: the fast build against the
  256-CTA kernels on the same steps, digest by digest on every rank: every
  output of the whole layer and of the FFN launches, the window cache and
  the scratch before its roundings, so also the attention all-reduce over
  the eight ranks. It is skipped, not passed, where the GPUs are not MI300X.
  `DSV41_MONO_EXACT_INPUTS=300` runs 300 inputs a step shape in place of 4
  (about 21 minutes).
- `test_mono_decode_942_replays[8]`: K2 and two FFN launches at three step
  widths alternating in one graph on one peer buffer, the hand-offs between
  the ranks.
- `test_largestep_hook_matches_moe[*-TP8-inter288]` (four cases): the
  large-step MoE on the layer's weight copies against vLLM's MoE.
- `test_mono_decode_matches_the_model[auto-8-8]`, `[auto-8-42]`, `[auto-8-48]`
  and `[auto-8-96]`: a five-layer model's decode steps of 8, 42, 48 and 96
  rows with `--monokernel` on and off.
- `test_largestep_in_padded_cuda_graphs[TP8-45req-padded-to-48]`: the
  large-step block in padded CUDA graphs against eager steps.
- `test_mono_replay_batch_runs_by_parts[8]`: a prefill's replay batch as
  decode-only steps on the mono path against vLLM's path, row by row.

## Step glue (gfx942, gfx950) and fused LM head (gfx950) (`amd/model_state.py`, `glue.py`, `lm_head/`)

`DeepseekV41RocmModelState` (the model's own `get_model_state_cls`) attaches
these to the model state's methods. Without `--monokernel`, or on another
GPU, each of them defers to the parent; the fused LM head runs on gfx950
only.

- `_build_attn_metadata` writes the decode SWA metadata of every SWA group in
  one launch (`swa_group_meta.py`) in place of the builders' own launches.
- `custom_sampler` / `compute_sample_logits`: the fused LM head. On a decode
  step it runs vLLM's local-shard GEMM, `lm_head/kernels.local_pick` (greedy
  pick, vLLM's keyed Gumbel draw, or R draws for the top-p rejection test), one
  all-gather of the per-row words and `kernels.verify` (cross-rank pick and
  draft verification). A step that has logprobs, penalties, logit bias, bad
  words, grammar, a per-request seed, top-k, min-p, masked token ids or more
  than 48 rows takes vLLM's own sampler, and so does every step of an engine
  with batch-sharded sampling, trace replay, sampling masks, fp64 Gumbel noise,
  NaN counting, adaptive verification or FLy. Greedy ids equal vLLM's sampler;
  temperature rows reproduce `gumbel_sample`'s noise.
  Without top-p rows the tail after the GEMM is `lm_head/merged.py` instead: one
  launch picks and pushes each row's best candidate into every rank's mailbox,
  a second polls it, verifies the drafts, counts them and does the runner's
  `post_update` (the model runner skips its own). Steps with top-p rows, TP > 8
  or no peer mapping use the all-gather path above. When every token is a logits
  row, `select_sample_hidden_states` returns a view in place of the gather.
- `glue.py`: the Engram masks, the aux-layer hidden-state means and the
  embedding gather as fewer launches (`amd/model.py`); an aux state that an
  amd_kernels mHC seam already emitted as a mean is kept as it is.
- `update_draft_decode_metadata` / `prepare_draft_inputs`: the DSpark draft's
  SWA metadata refresh of all its SWA groups (`draft_swa_meta.py`; the draft
  records it in its FULL graph instead of rebuilding the metadata before every
  replay) and its `prepare_dflash_inputs` of all its KV cache groups
  (`draft_prepare.py`), one launch each.
- `_upload_replay_start` skips the upload while no request replays,
  `full_graph_returns_outputs` keeps a FULL graph's own output tensors, and
  the draft's Markov sampling takes its rows as a slice where they are
  consecutive (`draft_head.sampled_rows`).
