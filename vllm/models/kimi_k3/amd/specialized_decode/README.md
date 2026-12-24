# Kimi-K3 specialized decode (MI355X)

An opt-in decode path for Kimi-K3 at TP8 on MI355X (gfx950), following RFC #60904.
A pure spec-verify step of at most 16 rows runs each MoE decoder layer as persistent
FlyDSL MonoKernels (256 CTAs, all resident), in "layer mode", inside the stock
layer loop. The TP all-reduces run in-kernel over peer memory.

- **Whole layers** (KDA): K1 (AttnRes, in_proj, f_b, spec conv, KDA recurrence,
  gated RMSNorm), then K2.
- **FFN layers** (MLA, DCP1 or DCP8): M1a (AttnRes, qkv_a and g_proj, q / kv
  RMSNorm, the fp8 KV write of this rank's tokens, q_b, MXFP4 W_UK, the fp8 query
  gathered to every rank's peer memory), AITER's MLA decode on this rank's KV
  shard, then K2, which runs M1b first (the LSE combine of every rank's partials,
  MXFP4 W_UV, the sigmoid gate). At DCP1 every rank holds the whole KV and an MLA
  layer is two launches: M1a writes its 12 heads' bf16 query, then K2 runs the
  decode attention itself (M1c, FlyDSL) and M1b merges M1c's KV splits. No gather
  and no AITER decode.
- **FFN layers M1 cannot serve** (DCP8 only: another MLA backend, a KV cache that
  is not fp8 E4M3, `VLLM_ROCM_USE_AITER_FP4BMM` unset, or MLA weights M1 does not
  read): vLLM's AttnRes and MLA attention ops write o_proj's input, then K2.
- **K2**: o_proj + all-reduce + MLP AttnRes, then the latent MoE (router,
  top-16, MXFP4 experts, shared experts, latent all-reduce + RMSNorm, up_proj,
  final all-reduce).

The kernels read vLLM's loaded weights, KDA states and MLA KV cache in place.
Nothing is copied or re-quantized. The kernels tile up to 64 rows (`MAX_TOKENS`),
but at 32 and 64 rows they lose to vLLM's decode, so a served step is capped at 16
(`MAX_ROWS`).

Kimi-K3.1 DSA layers run vLLM's prologue and indexer, then K2 runs the sparse
MLA itself (`VLLM_KIMI_SD_DSA`, default `auto`): split-K attention over the
indexer's top-k (`VLLM_KIMI_SD_DSA_SPLITS` slices per row, 16 by default,
fewer once rows x slices exceed the grid) on
K2's top CTAs, with the logical-to-physical index conversion folded in
(`VLLM_KIMI_SD_DSA_FOLD`), then the split combine, the bf16 W_UV and the gate,
then o_proj and the latent MoE. `split` runs the attention as its own launch
before K2, `off` keeps vLLM's sparse MLA (K2 then takes the gated attention
output). `auto` runs `fused` at DCP1 with the `fp8_ds_mla` cache, a top-k of 2048,
a bf16 W_UV (no AITER FP4 / FP8 MLA bmms) and whole requests a step whose
slices fit the grid (the fold reads each token's request's block-table row),
else falls back to `off` and logs why. At DCP8 `auto` runs vLLM's prologue (the
indexer scores the rank's key shard), query gather and sparse attention of the
96 gathered heads over the rank's KV shard, then K2, whose M1b combines the
ranks' partials by LSE over peer memory, then W_UV, the gate, o_proj and the MoE;
with `VLLM_KIMI_SD_DSA_FRONT=1` the front scores the rank's key shard (every row
with local keys, the selected keys' scores into the indexer's `dcp_scores`),
and with `VLLM_KIMI_SD_DSA_DCP_ATTN=k2` K2 attends the merged stream itself (a
CTA a token and group of 12 heads, up to 32 rows). With the front up to 32 rows,
its own query gather replaces vLLM's (the rank's 12 heads pushed to every rank's
peer memory as tagged bf16 pairs, the 96 read back in the same launch;
`VLLM_KIMI_SD_DSA_DCP_QG=0`: vLLM's) and, with K2's stage, its score gather
replaces the all-gather the merge reads (`VLLM_KIMI_SD_DSA_DCP_SG=0`: the
all-gather).
`VLLM_KIMI_SD_DSA_FRONT=1` (default 0) runs the
prologue, the MXFP4 indexer's scoring and the exact top-k as one launch
(`dsa_front`) where it serves the layer and the step; elsewhere the layer runs
D1a (`VLLM_KIMI_SD_DSA_PROLOGUE=1`) or vLLM's prologue. With both, D1a runs up
to its 16 rows (with the indexer's scoring and top-k it beats the front there:
~69 / 82 vs 137 / 167 us at 8 / 16 rows, 128K) and the front past them. DSA layers never
run M1. Eligible KDA layers retain K1/K2. Prefill and unsupported decode batches
use the standard layer path.

**Wide steps** (Kimi-K3.1 spec verify at 5, 6 or 8 rows a request, any
`--max-num-seqs`, 16 < rows <= 64: 2 .. 8 requests of q rows, up to max_num_seqs
of them, e.g. 24, 32, .. 64 at DSpark k = 7, 20, 25, .. 40 at k = 4; under FULL decode
graphs the captured request counts only; the GEMMs take the smallest 16, 32 or
64-row tile that holds the rows): each KDA layer is
one persistent launch from sgl-project/sgl-amd-mono's K3.1 wide path
(`mono/wide/`, `runtime/wide.py`): the previous KDA layer's MoE tail (latent
all-reduce + RMSNorm + up_proj + shared partials), AttnRes, in_proj, KDA (a
task a request and head; vLLM's spec-decode states, or with `--use-replayssm`
the request's one state slot read and the layer's ring written, as K1's ring
mode), o_proj + reduce-scatter,
the MLP AttnRes and the MoE front (router top-16, latent down, shared experts),
then vLLM's routed experts (AITER) on the launch's latent. Inside a run of KDA
layers the stream is column-sharded; a run's last launch also gathers the
stream's columns of every rank in-kernel (pushed to each peer at the
reduce-scatter + residual, copied out at the launch's end), its MoE tail runs as
vLLM ops, and vLLM's tensors go to the next layer. A run's entry is one Triton
kernel (the stream's columns, the bank's new blocks; the step's first also bumps
the launches' epoch). An AttnRes
block-write KDA layer (12, 24, .. 84) starts a run and writes its block
in-kernel (the host writes the same block, the stream entering the layer, into
vLLM's bank). Each KDA layer reads the state slots of its KV cache group; the
next launch reads the routed experts' output in place. The launch reads the
router, latent down and shared gate_up weights as one tensor: when the
deployment serves wide steps, `KimiMoE` creates the three parameters as row
views of one tensor before the weights load (`wide.lay_out_front`), so vLLM's
ops, K2 and the launch read the same storage. Layer 0 runs vLLM's ops at these
widths; the DSA layers too, except at the `VLLM_KIMI_SD_WIDE_DSA` widths (`k2` or
`aiter`: every wide width, `0`: none, `32:aiter,64:k2`: per width; default
`32:aiter`). `k2` runs each DSA layer between the runs as at <= 16 rows (the
prologue: `dsa_front` with `VLLM_KIMI_SD_DSA_FRONT=1`, else vLLM's ops; then K2
with the sparse attention, M1b, o_proj and the latent MoE) on the tensors a
run's exit hands over (the full prefix_sum and prefix_delta,
vLLM's bank); the next run's entry reads K2's prefix_sum and MoE output
(`dsa.WideDsaLayer`). `=aiter` ends that K2 launch with the MoE front (route,
latent down, shared experts) and runs the routed experts as vLLM's AITER MoE, as
the KDA layers do; `VLLM_KIMI_SD_WIDE_DSA_FRONT=0` keeps vLLM's prologue before
K2. At 64 rows none of these beats vLLM's DSA layers (MI350X and MI355X); at 32
rows on MI355X `aiter` does (~2.5% decode tok/s; at DCP8 +1.5%), hence the
default, at DCP1 and DCP8. With `VLLM_KIMI_SD_DSA_PROLOGUE=1` the prologue of a
wide DSA layer up to `VLLM_KIMI_SD_WIDE_DSA_PRE` rows (default 32, 0: off) is
D1a, 16 rows a launch (each launch past the first on a mailbox slot below K2's
no DSA layer takes); wider, each launch reads every projection weight again and
vLLM's prologue is faster. At DCP1 and 128K-token requests `dsa_front` costs
225 / 286 / 315 / 353 us at 32 / 48 / 56 / 64 rows, more than vLLM's prologue,
scoring and top-k. The MXFP4 indexer scores and selects a wide step's rows (up
to 64) as one tile (`fp4_indexer.MIN_DECODE_TILE`).
`VLLM_KIMI_SD_WIDE=0` turns the wide steps off (they run vLLM's decode);
`VLLM_KIMI_SD_WIDE_LAYERS=1,2,..` (debugging) serves only those KDA layers wide.

## Enabling

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FP4BMM=1 \
  vllm serve <Kimi-K3> -tp 8 --max-num-seqs 1 \
  [--decode-context-parallel-size 8 --dcp-comm-backend a2a] --kv-cache-dtype fp8 \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 7, ...}' \
  --additional-config '{"decode_backend": "latency_specialized"}'
```

There are no other required options. `decode_backend=auto` (the default) runs
vLLM's decode. On Kimi-K3.1 the fused DSA attention (`VLLM_KIMI_SD_DSA=auto`)
needs a bf16 W_UV, so leave `VLLM_ROCM_USE_AITER_FP4BMM` unset (or 0) there;
with it set, the DSA layers run vLLM's sparse MLA, then K2.

`latency_specialized` also turns on the c1 / c4 levers in `levers/`, each an env
flag that defaults to 1 and is ignored without it: `VLLM_K31_BEAT_MARKOV`,
`VLLM_K31_BEAT_DRAFTMETA`, `VLLM_K31_BEAT_K2SYNC`, `VLLM_K31_BEAT_EAGERPREP`,
`VLLM_K31_BEAT_KDAK1`, `VLLM_K31_BEAT_DRAFTFC`, `VLLM_K31_BEAT_LOGITSAG`,
`VLLM_K31_BEAT_MARKOVTP`, `VLLM_K31_BEAT_CTXKV`,
`VLLM_K3_INDEXER_SAMPLED_TOPK`, `VLLM_K3_INDEXER_LOGITS` (the MXFP4 indexer's
decode logits from `ops/fp4_indexer_logits.py`: AITER's
`pa_mqa_logits_fp4_rowgroup` scores bit for bit, at most 8 rows a request and 4
requests) and `VLLM_KIMI_SD_DSA_PROLOGUE_INDEXER` (the last only with `VLLM_KIMI_SD_DSA_PROLOGUE=1`,
which defaults to 0, and `VLLM_K3_FUSED_INDEXER_PREP=1`). Set one to 0 to turn
that lever off.

Kernel build options, the build without them one value away:
`VLLM_KIMI_SD_K2_OPT_BITS` (K2's `K2Build.opt` bits past 512: -1 all of
`layer.K2_OPT`, 0 none, else the bits given), `VLLM_KIMI_SD_DSA_PROLOGUE_OPT`
(D1a's `DsaPreBuild.opt`: -1 `dsa_pre.DSA_PRE_OPT`, 0 none) and
`VLLM_KIMI_SD_COMPILED_LAUNCH` (0: the attention launchers as JIT function
calls). Off by default, bit-exact: `VLLM_KIMI_SD_K1_AR=1` (K1's AttnRes with a
token's row on one XCD's CTAs up to 8 rows, its slice loads issued first, and
in_proj's last chunks issued inside row group 0's pass),
`VLLM_KIMI_SD_DSA_IBATCH=3` (the K2 DSA stage's index loads a group at a time,
none for look-ahead tiles a one-tile slice never reads) and bit 524288 of
`VLLM_KIMI_SD_K2_OPT_BITS` (`layer.OPT_SD_NODRAIN`: no drain behind a
shared-down task the up stage does not wait on).

Defaults of the conc 1 deployment. With one request a step (`max_num_seqs` 1)
and 7 speculative tokens (8 rows a request, the one width the kernels then
run) six switches that are not set take the values of the stack that was
measured there as a whole (`levers.CONC1_SWITCHES`; one log line a worker,
`conc 1 stack defaults on: ...`). Any other deployment keeps each switch's own
default, and a switch that is set is its value everywhere; the value in the
last column turns that piece off.

| switch | unset, conc 1 | unset, elsewhere | off |
| --- | --- | --- | --- |
| `VLLM_KIMI_SD_K2_OPT_BITS` | 403274752: the six `layer.K2_OPT_NEW` bits, no-drain (524288), `layer.OPT_LEAN` (134217728), `layer.OPT_WAITS` (268435456) | -1 (the six bits) | -1 or 97280 (the six bits), 0 (none) |
| `VLLM_KIMI_SD_K1_AR` | 1 | 0 | 0 |
| `VLLM_KIMI_SD_DSA_IBATCH` | 3 | 0 | 0 |
| `VLLM_KIMI_SD_RUN` | 3 (KDA runs of up to 3 layers a launch, `runtime/runs.py`) | 0 | 0 |
| `VLLM_K31_DRAFT_MONO` | 1 | 0 | 0 |
| `VLLM_K31_DRAFT_MONO_EMBED` | 0 (vLLM's embedding lookup) | 1 | 1 |

## Experimental Kimi K3.1 latency tuning

To benchmark a single request with TP8, DCP1, seven DSpark draft tokens
and eight MI355X GPUs, set the following before starting the server.

```sh
export VLLM_KIMI_SD_DSA_PROLOGUE=1
export VLLM_KIMI_SD_DSA_PROLOGUE_OPT=253
export VLLM_KIMI_SD_RUN_BUILD=kfast=3,ugp=6,handoff=1
export VLLM_KIMI_SD_K2_OPT_BITS=403667972
export K31_TILE_BF16=dsa
export K31_INDEX_TP8=1
export K31_INDEX_DIRECT=1
```

The run build uses one gate input poll and assigns each convolution
position to a wave. The `ugp=6` option reuses four MXFP4 latent tiles and
their scales in each lane across routed expert tasks. With `handoff=1` the first
KDA layer after an eligible DSA layer consumes its final partials in rank
order. Layers at auxiliary capture boundaries retain the full reduction.
The K2 mask adds a three-slot pipeline for the down
projection, wave shuffles for gate/up packing and bounded top-16 routing
to the concurrency-one defaults. The down pipeline adapts
[sgl-amd-mono PR 283](https://github.com/sgl-project/sgl-amd-mono/pull/283).

Option 253 assigns residual work by token, preloads the norm weights
and publishes the normalized query before the KV writes finish. The
cache consumers run in later launches. Set the option to 29 for the
original schedule.

`K31_TILE_BF16=dsa` packs six BF16 projections in the lane order used by the
matrix instructions at model load time. It retains about 1.66 GiB per GPU
and preserves the original weights for prefill. The indexer switch
assigns one causal query to each TP rank, then gathers selected indices.
The collective costs more than it saves on short prompts. Disable this
switch to benchmark short contexts. Top-k order may differ even when
the set of selected indices is identical.

With `K31_INDEX_TP8=1`, also set `K31_INDEX_DIRECT=1` to gather straight
into the top-k buffer. This requires the AITER sampled top-k path and
its registered or staged IPC all-gather. The ordinary gather followed by
a copy remains the fallback.

Unset the tuning options after the prologue setting to restore the
previous behavior. See the [AgentX C1 recipe](c1_mi355x.md) for the
matching draft, sampler and benchmark settings.

## Drafters

### DSpark at concurrency one

When using the Kimi K3.1 DSpark checkpoint with seven draft positions
and TP8 on gfx950, the following switches are opt-in.

- `K31_LOCAL_MARKOV=1` keeps each rank's 20,480 base logits local during
  Markov sampling. The final biased logits and token maxima are gathered.
- `K31_FUSED_TOPP=1` enables the AMD top-p mask on up to eight rows for
  vocabulary size 163,840, independently of the other AKR switches.
- `K31_DRAFT_FP8_MONO=1` enables per-tensor E4M3FN cache writes in the
  fused draft projection. `K31_DRAFT_FP8_CTX=1` enables scaled FP8 writes
  for the draft's context tokens. To use these two options, set
  `"kv_cache_dtype":"fp8"` **in the DSpark speculative configuration**.
  The target's KV cache setting is independent. Both paths use each
  draft layer's K and V scales.

With these switches unset, the existing paths apply. These options leave
draft token count and the rejection method under the caller's control.
Use real block rejection for quality checks. Synthetic acceptance is
only for benchmarks that specify a calibrated acceptance length.

The specialized decode serves the target model's layers. The draft runs vLLM's
DSpark speculator either way, with its own KV cache group(s). Both Kimi-K3.1
DSpark drafts are served:

- **Preview** (`Inferact/Kimi-K3.1-Pro-DSpark-preview`, `K3DSparkForCausalLM`):
  5 dense MLA layers (kv_lora 512) with their own fp8 cache on `ROCM_AITER_MLA`.
- **Release** (`Inferact/Kimi-K3.1-Pro-DSpark`, a speculators checkpoint served
  as `Qwen3DSparkForCausalLM`): 5 GQA layers (96 query / 16 KV heads, head dim
  64, 12 / 2 a TP rank) with a 2048-token sliding window, their own bf16
  sliding-window cache on `KIMI_K3_FLYDSL_SWA_GQA` (below), and a confidence
  head (read only by adaptive verification, which is refused).

`configure_dense_draft` (`kimi_k3/nvidia/dense_draft.py`) picks the draft's
backend and cache dtype unless `--speculative-config` sets
`attention_backend` / `kv_cache_dtype`. On ROCm a GQA draft gets
`KIMI_K3_FLYDSL_SWA_GQA` (`kimi_k3/amd/flydsl_swa_gqa_attn.py`): `TRITON_ATTN`
whose forward runs a FlyDSL split-K kernel (`ops/flydsl_swa_gqa*.py`, gfx950,
up to 16 query rows a request) for the draft's decode/verify calls; any other
call, or a layer it cannot serve, falls back to Triton and logs why.
`VLLM_K31_DRAFT_FLYDSL_ATTN=0` keeps plain `TRITON_ATTN`. `FLASH_ATTN` (the
default elsewhere) needs vllm_flash_attn, and `ROCM_ATTN`, `ROCM_AITER_FA` and
`ROCM_AITER_UNIFIED_ATTN` exclude the block-outermost (BLHNC) layout the DSA
indexer pins the worker to. Do not pick the draft's backend with the global
`--attention-backend`: that applies to the target's DSA layers too.

The levers by drafter:

- `VLLM_K31_BEAT_MARKOV`: both drafts (their `DSparkMarkovHead`, the target
  vocabulary, no draft-to-target map), greedy or probabilistic drafts, one
  request a rank (`ops/markov_sample.MAX_ROWS`). A confidence head the
  speculator uses is computed from the drafted tokens' Markov embeddings, as in
  vLLM's loop. Other drafts keep vLLM's loop and startup logs why.
- `VLLM_K31_BEAT_DRAFTMETA`: the target step skips the draft-only attention
  groups for both. The bs1 MLA planner replaces AITER's MLA schedule, which only
  the preview's MLA draft builds. The release's GQA backend (Triton or FlyDSL)
  plans none, so the planner is not used. Startup logs the draft's backend and
  which applies.
- `VLLM_K31_BEAT_DRAFTFC`: the release draft's `fc` (a replicated 5 x 7168 ->
  7168 bf16 `ReplicatedLinear`, ~0.5 GB read by every rank each step) keeps
  each rank's 1 / TP of the output columns, all-gathered along the last dim
  (`levers/tpgather.py`). The preview has no such fc; startup logs why not.
- `VLLM_K31_BEAT_LOGITSAG`: both drafts and the target; `LogitsProcessor`'s
  vocab-parallel all-gather runs over the TP group's AITER IPC all-gather
  instead of RCCL. Both gathers fall back to RCCL for payloads larger than the
  AITER buffer (prefill).
- `VLLM_K31_BEAT_MARKOVTP`: both drafts, one request, TP a power of 2 that
  divides the vocabulary in Markov blocks. Each rank's fused Markov launches
  read only its 1 / TP of `markov_w2` (168 MB) and its vocabulary slice; the
  step maxima (one packed key a sub-slot) are all-gathered between the
  launches and the draft logits once after them (AITER IPC all-gather). Same
  tokens and cached logits as the whole-vocabulary launches.
- `VLLM_K31_BEAT_CTXKV`: the release draft (any DFlash-family `Qwen3` draft
  with bf16 `TRITON_ATTN`-layout caches); `precompute_and_store_context_kv`'s
  K norm, RoPE and per-layer cache writes run as one launch
  (`ops/ctx_kv_store.py`) after the stock K/V projection. Others run stock and
  log why.
- `VLLM_K31_BEAT_K2SYNC`, `_EAGERPREP`, `_KDAK1`, `VLLM_K3_INDEXER_SAMPLED_TOPK`
  and the DSA prologue indexer touch only the target.

`VLLM_K31_DRAFT_MONO=1` (default 0; 1 in the conc 1 deployment, see
"Enabling"): the release draft's decoder layers run as
persistent FlyDSL launches (`draft/`), for draft forwards of at most 16 rows
(two requests' 7-row blocks; wider ones run the stock forward; past 8 rows
gate_up's normed rows are in LDS a K half at a time). A first launch (layer 0's head from the
embeddings: input_layernorm, the qkv GEMV, q / k RMSNorm, neox RoPE, the bf16
K / V insert), then per layer the FlyDSL SWA attention and one launch from its
output to the next layer's head (o_proj, its all-reduce over peer memory, the
residual add + post_attention_layernorm, gate_up, SiLU x up, down, its
all-reduce, the residual add + the next input_layernorm, the next head); the
last layer's ends in the final norm. 224 worker CTAs stream the weights, 32
reducer CTAs sum the all-reduces. `VLLM_K31_DRAFT_MONO_HEAD=0` keeps vLLM's
heads (qkv_proj .. the cache write) and runs only the tails. BF16 weights read
in place, the stock ops' bf16 rounding points; not bit-equal (GEMV order).
With the heads, the first launch also gathers the embedding rows (EMBEDREP's
replicated table; `VLLM_K31_DRAFT_MONO_EMBED=0`: vLLM's lookup), and the 7
Markov sampling steps of a one-request draft run as one persistent Triton
launch (`draft/markov.py`): this rank's lm_head shard is its vocabulary slice
(no logits all-gather), each step's rank maxima are exchanged over the draft's
peer memory; the stock lever's (MARKOV + MARKOVTP) arithmetic, noise draws and
tokens, bit-equal. It is opt-in (`VLLM_K31_DRAFT_MONO_MARKOV=1`; default the
stock lever): a served GSM8K run stalled in it.

The release draft's sliding-window cache group turns off fine-grained
(`--prefix-match-unit`) prefix-cache hits: vLLM's sliding-window manager needs
block-aligned lookups.

## Supported deployments

TP8 on MI355X with all 256 CUs, decode context parallel 1 or 8, speculative
decoding, Model Runner V2, AITER (`VLLM_ROCM_USE_AITER=1`: K2's MoE is AITER's
SiTU MXFP4 MoE), BF16 conv / FP32 recurrent KDA states. `--max-num-seqs` is 1, 2, 4 or 8, with
max_num_seqs x (num_speculative_tokens + 1) <= 16 (a full step is one launch).
DCP1 runs M1c only: 3 or 7 speculative tokens, max_num_seqs 1 or 2. M1 assumes
no KV cache interleave (it writes the slots vLLM maps), but at DCP8 vLLM's AITER
MLA backend serves DSpark at interleave 1 only. A DSA model (Kimi-K3.1) runs no
M1, so none of the DCP1 limits apply to it; at any other max_num_seqs it serves
steps up to 8 rows (`FALLBACK_ROWS`) and runs wider steps with vLLM's decode.
Kimi-K3.1 at 4, 5 or 7 speculative tokens and any max_num_seqs serves steps up
to 64 rows (the wide steps of 2 .. 8 requests, at most max_num_seqs; pass their
widths, e.g. 24, 32, 40, 48, 56 and 64, in `--cudagraph-capture-sizes`; a step
of an uncaptured request count is padded), its narrow steps up to 16; steps of
more requests run vLLM's decode.

M1 also needs the `ROCM_AITER_MLA` attention backend (it reads AITER MLA's decode
metadata), an fp8 E4M3 KV cache (`fp8` or `fp8_e4m3`) and MLA's W_UK / W_UV as
AITER MXFP4 bmms (`VLLM_ROCM_USE_AITER_FP4BMM=1`). Without them the MLA layers
run vLLM's attention ops, then K2, and startup logs why; DCP1 runs only with M1
and is refused. The KDA layers run K1 and K2 either way.

KV transfer support is limited to built-in MoRIIO READ and WRITE consumers and
the built-in Mooncake consumer.
Keep the producer on `decode_backend=auto` and use matching cache layouts.

If you request the specialized decode for anything else, startup fails with one
`ValueError` that lists every unsupported setting:

- **Config, in the model's `__init__`:** pipeline, data, expert or prefill
  context parallelism, EPLB, DBO, LoRA, AITER off, unsupported KV connectors,
  routed-expert capture, sleep mode, CPU weight offload, weight updates,
  no speculative decoding, an unserved max_num_seqs / speculative tokens / DCP,
  adaptive verification, dynamic speculative decoding, ReplaySSM without
  speculative decoding, RecoverSSM records (`VLLM_ROCM_KDA_REPLAYSSM=recoverssm`),
  the V1 model runner, `STOCK_TORCH_COMPILE`, another model's shapes, another GPU.
  With speculative decoding, `--use-replayssm` runs K1 (and the wide launches)
  in ring mode: it reads
  each request's single state slot and records the verified positions in the
  KDA layer's ring, which the commit after sampling folds into the state
  (`ops/kda_replayssm.py`: one launch for every KDA layer of every KV cache
  group; `kda_metadata.kda_replayssm_mode` picks the ring under this backend,
  K3's RecoverSSM records elsewhere).
- **Loaded weights, when the model state builds the executor:** each kernel
  layer's weight shapes and dtypes and the MoE backend (`AITER_MXFP4_BF16`, K3
  SiTU). Each MLA layer's attention backend, shapes, gate, DCP setup, fp8 E4M3
  cache and bmm weights decide M1 or vLLM's ops (not a refusal at DCP8).
- **KV caches, at every bind:** the KDA state dtypes and layout, and with M1 the
  MLA cache's fp8 dense rows.

Every TP rank agrees on each verdict before anything collective runs.

## Steps

`plan()` runs once per step. It picks the kernels for a pure spec-verify step of
whole uniform requests whose width is one of the built widths: every multiple of
`num_speculative_tokens + 1` up to `max_num_seqs` requests (at most 16 rows).
With M1 the MLA layers' metadata must agree (pure decode, the same width, AITER's
non-Gluon decode). Every other step runs vLLM's layers: prefill, mixed, wider and
PIECEWISE steps.

Under FULL graphs the plan is baked in at capture. vLLM's capture sizes are not
changed. A replay with fewer requests than its graph pads whole requests. Those
requests get the reserved null state slot and one accepted token, and the kernels
serve them like real ones. To capture every width exactly, pass them in
`--cudagraph-capture-sizes`.

Every launch's mailbox tag is the step epoch and a slot: K1, M1a and `dsa_front`
use the layer index, K2 (and the M1b it runs) 128 + the layer index. The peer
buffer holds K2's regions, then M1a's gathered query (M1 at DCP8 only; without
M1 at DCP8 `dsa_front`'s bf16 QG of up to 32 rows, the same bytes), then M1b's
partials (at DCP8: M1's or the DSA layers'); `dsa_front`'s gathered scores (SG)
sit past K2's sentinel and RLOGP regions. A
region is reused by the next layer only after K2's all-reduce, which every rank
reaches past its M1b.

## Fail-stop

Every in-kernel wait gives up after 10 s. The rank records the wait in its health
words (sticky: its later waits exit at once) and stops waiting, so a stalled peer
fails every rank instead of hanging them.

Each step, `compute_logits` queues a non-blocking copy of the rank's `FAILED`
word. Every 16 steps the TP ranks agree on what has landed over the TP CPU group,
and then every rank raises at the same step, so the engine stops. They must stop
together: a rank that raised alone would leave the others waiting in the next
collective (the drafter's) for ever.

Detection takes up to about 16 steps, so tokens of the failed steps can reach the
client before the engine stops. A zero-delay check needs a core hook and is left to
a follow-up.

`tests/models/kimi_k3/amd_specialized_decode/test_engine_fault.py` stalls a rank in
a served model and checks that the engine stops.

## Layout

Everything lives in this folder. The model files only call in: `linear.py`
(the config check in `__init__`, `plan_specialized_decode` in `forward`,
`step.layer(i)` in the layer loop, `after_specialized_decode_step` in
`compute_logits`), `model.py` (`get_model_state_cls`) and `mla.py`
(`skip_o_proj`). Nothing outside the model changes: M1a writes the query
AITER's cprr decode pads to (e.g. 96 -> 128 heads), and `runtime/mla.py` hands
it to `forward_mqa` in place of the backend's padding copy. The levers that
touch vLLM's v1 engine (the DSpark speculator, the AITER MLA builders, the GPU
model runner's sample) patch it at runtime from `levers/`, only once
`latency_specialized` is set.

```text
hooks.py         SpecializedDecodeMixin: the model-side hooks
model_state.py   KimiK3ModelState: builds the executor after load, binds KV caches
levers/          the c1 / c4 levers: the gate (lever_on), the v1 patches
    dspark.py    DSpark fused Markov sampling, the draft layers for DRAFTMETA,
                 the draft's attention backends (MLA or not) at startup
    mla.py       the bs1 MLA planner hook, the sparse MLA fused indptr
    mla_bs1_meta.py  the closed-form bs=1 MLA planner
    runner.py    the identity logits rows slice
    tpgather.py  the draft fc's TP sharding, the logits all-gather over AITER
runtime/
    __init__.py  DecodeConfig, specialized_decode_config(), unsupported(),
                 m1_reasons()
    decode.py    SpecializedDecode: plan() -> Step, Step.layer(i), prepare_kv(),
                 after_step()
    guards.py    weight and KV cache refusals, the fail-stop watch
    layers.py    the layer kernels: vLLM tensors -> launches
    mla.py       the MLA layers' decode as vLLM ops: the step's context,
                 AITER's decode (the M1a / M1b reference)
    dsa.py       the DSA layers: dsa_reasons(), DsaM1Layer (vLLM's prologue
                 and indexer, then K2 with the split-K sparse MLA)
    runner.py    per-rank launch state: scratch, step epoch, health, peers
    peer.py      peer memory and TP agreement (adapted from ROCm/ATOM, MIT)
    wide.py      Kimi-K3.1's wide steps: the KDA layers' launches, the routed
                 experts between them, a run's exit
mono/            kernel source
    layer.py     K2
    attention/   kda.py (K1), mla.py (M1a), mla_back.py (M1b),
                 mla_attn.py + mla_attn_geom.py (M1c), dsa_attn.py (DSA
                 split-K sparse MLA) + dsa_fold.py (its top-k fold's block
                 division), dsa_front.py (the DSA prologue, indexer scoring
                 and top-k in one launch), back.py
    stages/      moe.py, gemv.py
    common/      device ops, mailbox sync, MX helpers, plan / build keys
                 (adapted from ROCm/ATOM atom/mono, MIT)
    abi.py       the error-word layout
    wide/        the wide KDA layer launch (adapted from sgl-amd-mono, Apache-2.0)
```
