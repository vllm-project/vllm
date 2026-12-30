# Qwen4Exp specialized decode (`--monokernel`)

Two implementations, chosen by `runtime.serves_wide`:

- **wide**: Qwen3.8-Flash-Next at TP1 (MI355X and MI350P); also built and
  tested for TP2, which `--monokernel` refuses at startup for now
  (`runtime.SERVED_TPS`);
- **mono**: Qwen4-35B-A3B at TP1 (`runtime/mono.py`), steps of up to 16 rows with MTP
  and up to 8 without it; without MTP, its steps of 9 to 128 rows run the wide kernels
  as one launch a layer (`runtime/one.py`, "Wide steps" below).

## Qwen3.8-Flash-Next specialized decode (wide)

`--monokernel` on gfx950 runs each pure decode step of 1 to 64 rows at TP1 on
MI355X, and of 1 to 128 rows at TP1 on MI350P (the TP2 kernels, refused at
startup for now, take 1 to 192 rows), of Qwen3.8-Flash-Next
(`amd/Qwen3.8-Flash-Next-Quark-MXFP4`) as one persistent FlyDSL launch per
decoder layer (`runtime/decode.py`, `wide/layer.py`):

| layer | launches | phases |
| --- | --- | --- |
| GDN (36) | `gdn` | [stats] attn mix, GDN projection + conv, gated delta rule + gated norm, out_proj + all-reduce + combine, MLP mix, router, routing + MXFP4 quantization, experts, MoE combine + all-reduce + combine |
| QSA (12) | `qsa_front`, indexer, attention, `qsa_back` (TP1: vLLM's QSA between the two, below) | attn mix → x, qkv_proj + index_qk_proj; vLLM's fused prepare, the indexer scores and the top-k select (`wide/indexer.py`, `wide/select.py`); sparse attention on the paged KV (`wide/attention.py`); gated o_proj + all-reduce + combine and the MLP half |

The embedding, the PLE layer, the final mixer, the head and sampling stay
vLLM's. Steps of a width without a build, prefill and mixed steps run vLLM's
forward. The kernels are built for each of the deployment's CUDA graph capture
sizes in 1-192 (TP2) or 1-64 (TP1; MI350P: 1-128); a decode step runs the smallest captured
width that holds it (vLLM's graph padding), so capture sizes 1, 2, 4, 8, 16
serve 3 rows at width 4 and 12 at 16.

To serve decode steps above 128 rows on these kernels at TP2, include capture
sizes up to 192 (for example 136, 144, 152, 160, 168, 176, 184, 192). Every
added size builds four layer kernels, increasing cold-start compilation time.
Steps above 192 rows (TP1: 64; MI350P: 128) run vLLM's forward; include graph capture sizes
up to `--max-num-seqs` to avoid uncaptured decode steps on that path.

At TP1 a QSA layer's indexer and attention run vLLM's own, between `qsa_front`
and `qsa_back` (`runtime/layers.py`, `_wide_qsa`): the wide kernels need one KV
head a rank and TP1 has two. `qsa_front`'s `index_qk_proj` units still run
and their output goes unused, because vLLM's indexer projects its own. The TP
exchange stays a round trip through the rank's own mailbox, to keep one kernel
structure.

The kernels are built from an expert-major fused W4A4 MoE, batch-tiled
MFMA GEMMs with split-K folded by the last arriver, a line-based in-kernel TP
exchange and a striped grid barrier, in vLLM's execution model: one launch
per layer on vLLM's buffers, weights and caches in place, no multi-step
device loop. Up to 16 rows (`tiled.RESIDENT_MAX`) a GEMM unit stages its whole
K slice once, and a mix, and the GDN projection through the attention combine,
each run as one phase whose CTAs hand data over as tagged pairs
(`wide/stages/tagged.py`) rather than through grid barriers. Up to 12 rows
(`moe.SMALL_MAX`) the MoE takes a small-batch path: every CTA computes whole
router logits for its gate rows, each routed or shared expert's gate/up runs
as pieces of 32 intermediate rows spread over the grid, and 160 CTAs own the
down projection's output rows and push the exchange lines.

### MoE schedule

A unit is one expert and up to 16 of its rows; its time is one CU's stream
of the expert's weights (~1.3 MB a rank at TP2, ~2.6 MB at TP1), whatever
its row count. Real routing is far from uniform (128 rows of natural text:
~300 distinct experts a layer, up to ~80 rows on one; uniform: ~470), so the
schedule (`wide/stages/moe.py`, `experts`) adapts to the step's distribution:

- units of one expert are consecutive and run on one XCD (runs of 8 rotate
  over the XCDs), so a hot expert's weights come through one L2;
- a last round at most half full (for example 300 units on 256 CTAs) runs
  as two intermediate halves a unit (half the gate/up rows and the down
  projection's K each, the second half's partial in its own buffer, marked
  for the combine), so the round ends after about half a unit instead of a
  whole one.

### Supported

- TP1 on dedicated, unpartitioned MI355X GPUs (256 CUs) or MI350P (128 CUs)
  (TP2 on MI355X: built and tested, refused at startup), one CTA per CU, Model
  Runner V2, FULL CUDA graphs for decode (PIECEWISE steps run vLLM's forward);
- pure decode of 1-192 rows at TP2, 1-64 at TP1 (MI350P: 1-128) (graph padding rows are inert:
  their GDN state slot is the null block);
- HC sequence parallelism (`--enable-hc-sp`): stock steps keep their sharded
  layout; specialized steps run every row, including the PLE, on every rank;
- the checkpoint's shapes (`wide/layout.py`, `MODELS`) and formats: online
  MXFP4 GDN projections (`--quantization-config.targets` for
  `linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj`) on either AITER FP4
  GEMM layout (ASM: shuffled; Triton: row-major, transposed scales),
  `AITER_MXFP4_MXFP4` experts with `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`
  (the shared expert is routed expert 512; gate and up padded to any multiple
  of 128 rows), a BF16 conv state and an FP32 recurrent state;
- GDN prefix caching (`--enable-prefix-caching`):
  the step's state indices are the slots of each request's current block,
  and vLLM copies the states to a new block's slot before the forward, so
  the kernels update one slot a request in place as without it.

### Refusals

Default-deny, in three stages, each reporting every reason in one error
(`runtime/__init__.py`, `runtime/guards.py`): the config (TP other than 1, PP, DP, EP, EPLB, DCP, PCP, DBO, MoE sequence parallelism, LoRA, KV
connectors, routed-expert capture, speculative decoding, sleep mode, CPU
weight offload, weight updates, other GDN cache dtypes,
an unfused shared expert, `STOCK_TORCH_COMPILE`, batch-invariant mode
(`VLLM_BATCH_INVARIANT=1`), other model shapes, no capture size in 1-192
(TP1: 1-64; MI350P: 1-128), TP2 on MI350P, a platform other than unpartitioned
MI355X or MI350P); the loaded model (every layer's modules, quantization methods,
weight layouts and shapes); the GDN caches at every bind (dtypes, shapes,
dense slots). The TP ranks agree on every stage.

### Numerics

The stock path's rounding points are mostly kept (bf16 multi-stream state,
bf16 gated-residual GEMM outputs, bf16 router logits, bf16 GDN projection
outputs and core output, and MXFP4 MoE activations with AITER's scale rule),
with the following intentional differences vs stock `main`:

- **Dense MXFP4 projections (W4A16 vs stock W4A4):** `in_proj_qkvz` and
  `out_proj` decode MXFP4 weights to `bf16` in registers and run W4A16
  (`bf16` activations), whereas stock quantizes activations to MXFP4 too.
- **MoE SwiGLU intermediate:** `h` is quantized directly from `f32` to
  MXFP4 (with AITER's scale rule) rather than rounding through `bf16` first.
- **Transcendentals (`hw_exp2` / `hw_rcp`):** `ops.py` and `attention.py`
  use hardware `exp2`/`rcp` approximations for sigmoid, SiLU, softplus, and
  softmax.
- **Radix top-k tie-breaking (`select.py`):** deterministic lower-block-index
  tie-breaking when candidate scores are equal.
- **TP1 exchange:** exact `bf16` whatever the QuickReduce setting; the lines
  only round-trip through the rank's own mailbox.
- **TP2 all-reduce:** TP2 exchange defaults to exact `bf16` lines (rank-order
  sums, matching stock vLLM's sub-1MB `CustomAllreduce` threshold at `1..192`
  rows) and only switches to `int4` lines (16-column groups, signed extremum
  mapped to -8 with a `bf16` scale, 3.2x fewer bytes) at widths meeting
  QuickReduce's `INT4` byte-size thresholds (for example,
  `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4` with
  `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=0`, respecting
  `VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB`,
  `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB`, and
  `VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16`). Every rank decodes every
  rank's copy, its own included, so the ranks agree. The lines are one-shot:
  each rank quantizes its partial once, where QuickReduce's two-shot
  all-reduce quantizes twice (the scattered partials, then the reduced shard);
  at TP2 two-shot would move the same bytes and add a round trip.
- **Width regimes:** `1-12` (small-batch MoE + resident-K GEMMs + tagged
  handoffs), `13-16` (resident-K GEMMs + tagged handoffs, regular MoE),
  `17-192` (batch-tiled GEMMs + regular MoE), and `>192` (TP1: `>64`, MI350P `>128`; falls
  back to stock vLLM forward).

### Failure

Every in-kernel wait (grid barrier, TP exchange line, split-K fold) gives up
after 10 s: the CTA records it in the rank's health words (site, value seen
and waited for, layer, launch kind and width, a grid barrier's stripes still
behind, clock; `wide/abi.py`), raises the rank's flag on the output rank and
sets FAILED, so the launch runs to its end. `runtime/guards.FailStop` reads
FAILED after every step and the ranks raise together every 16 steps; the
error names the earliest records of the rank's CTAs.

### Code

- `runtime/`: config refusals and widths (`__init__`), step routing
  (`routing`), model and cache refusals and `FailStop` (`guards`), the per-rank
  launch state and the layer launches (`layers`), the executor (`decode`), peer
  memory (`peer`, as the Kimi-K3 decode's); Qwen4-35B-A3B's wide steps (`one`).
- `wide/`: the build key, ABI and scratch layout (`layer`), the shapes
  (`layout`), the health words (`abi`), Qwen4-35B-A3B's kernels (`one`,
  `squares`); `common/`: device primitives (`ops`),
  the grid barrier and fold counters (`grid`), build keys (`plan`);
  `stages/`: the batch-tiled GEMM (`tiled`), the gated residual (`hc`), the
  gated delta net (`gdn`), the MoE (`moe`), MXFP4 activations (`mx`), the TP
  exchange (`exchange`); `one`'s own phases (`direct`, `gdn_ring`, `moe_ring`).

For profiling, `runtime.layers.TRACE = True` (set in the worker before the
model is built, for example by a `--worker-extension-cls` module) builds
every launch with per-phase clock stamps (`Launcher.trace`,
`wide.layer.phase_names`).

### Toolchain

FlyDSL comes in through AITER; measured with FlyDSL 0.4.0 at TP2 and 0.4.2 at
TP1.
`tests/models/qwen4_exp/amd_specialized_decode/` checks each stage against a
float64 reference with the stock rounding points.

## Qwen4-35B-A3B specialized decode (MI355X, `--monokernel`)

An opt-in decode path for Qwen4-35B-A3B (Qwen4Exp) at TP1 on MI355X (gfx950). A step that is a
pure uniform MTP verify (R requests x num_speculative_tokens + 1 rows, at most 16) or a pure
decode step (R x 1, at most 8), eager or replayed from a FULL CUDA graph, runs its decoder layers
as persistent FlyDSL launches. Each launch is 256 CTAs x 512 threads, one per CU.
Each run of consecutive GDN layers is one launch. A launch also takes the halves of the QSA
layers around its run that touch no KV cache: it opens with the previous QSA layer's output
gate, o_proj, combine, MLP mix, router and MoE, and closes with the next QSA layer's attention
mix. There are 12 launches a step:
`[0] [1, 2 | 3] [3 | 4, 5, 6 | 7] ... [35 | 36, 37, 38 | 39] [39]`.
vLLM's own modules run eagerly inside the same FULL graph for:

- the embedding;
- the PLE block (on the input of the launch that starts with layer 1);
- the QSA attention up to its output gate (projections, KV and indexer caches, top-k, sparse
  attention);
- the final mixer.

Prefill, mixed and PIECEWISE steps run the stock forward, and so do steps outside these limits
that "Wide steps" below does not take.

The kernel (`mono/`) is built for this model's geometry, vLLM's caches and the BF16 checkpoint:

- **projections**: bf16 (packed copies, about 2.5 GB in total);
- **routed experts**: MXFP4 (`--quantization mxfp4`, MoE only; vLLM's AITER layout, read in place)
  or bf16 (AITER-shuffled, read in place);
- **shared expert**: always bf16;
- **GDN states**: updated in place in vLLM's speculative layout. Every KV-cache group of GDN layers
  has its own state indices.

### Enabling

```bash
VLLM_ROCM_USE_AITER=1 vllm serve <Qwen4-35B-A3B> --monokernel \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  [--quantization mxfp4 --quantization-config '{"linear":{"weight":null,"activation":null}}']
```

With MTP a step serves at most 16 rows (the full mode 20), 4 requests with 3 draft tokens; without
MTP 1 to 8 requests, or 2 to 8 with MXFP4 experts (`request_range` in `runtime/mono.py`). Outside
these limits the stock path measured faster than these launches: at 32 rows (8 requests under MTP3),
at 10 to 16 requests without MTP, and at 1 with MXFP4 experts.

Unsupported deployments fail at startup and list every reason (`runtime.mono.unsupported`):

- TP/PP/DP > 1, EP, sequence-parallel HC;
- ReplaySSM;
- a speculative method other than MTP;
- more than 3 draft tokens;
- another model's shapes;
- a GPU other than gfx950;
- a GPU with fewer than 256 CUs (a partition such as DPX).

### Wide steps

Without MTP, pure decode steps of 9 to 128 rows run the wide kernels' phases as one kernel
(`wide/one.py`), one launch a GDN layer and two a QSA layer:

| layer | launches | phases |
| --- | --- | --- |
| GDN (30) | 1 | attn mix, GDN projection + conv, gated delta rule + gated norm, out_proj + combine, MLP mix, router, routing + MXFP4 quantization, experts, MoE combine |
| QSA (10) | 2, vLLM's QSA attention between them | attn mix, qkv_proj + index_qk_proj; gated o_proj + combine and the MLP half |

The embedding, the PLE block, the QSA attention from its indexer to its output gate and the
final mixer are vLLM's. The kernel is built for every FULL decode graph of 9 to 128 requests
(`--compilation-config.decode_cudagraph_capture_request_sizes`); a step runs in the smallest
graph that holds it.

`--monokernel` is the only switch. A deployment that the launches above serve but these do not
starts all the same: the log names every reason, and the steps the launches above do not take run
the stock forward.
The reasons are those of the wide decode above (such as speculative decoding), PIECEWISE-only
graphs, no such graph, `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1`, bf16 routed experts and a bf16
recurrent state.

**Numerics:** the shared expert runs from an MXFP4 copy of its bf16 weights, with MXFP4
activations, as a routed expert does; steps of other widths and prefills keep it in bf16. The
other differences from the stock path are the wide kernels' (the SwiGLU intermediate and the
transcendentals, above).

Tests, in `tests/models/qwen4_exp/amd_specialized_decode/`:

- `test_one.py`: both layer kinds, a step of three layers, a prefix-cache block boundary and a
  late workgroup, against float64 references;
- `test_one_dispatch.py`: which deployments, models, KV caches and steps take the launches;
- `test_layers.py`, `test_qwen4_35b_wide_steps`: three layers on vLLM's modules against a
  float64 reference and the stock forward, and padded graphs.

### Layout

```text
runtime/mono.py  refusals, weight views, launch plan, the planned step's forward
mono/
  config.py  Qwen4-35B geometry, MonoBuild (the build key of a launch)
  layout.py  compile-time geometry, pointer-table slots, scratch mailbox layout
  kernel.py  the FlyDSL kernel of one launch (build_qwen4_mono_kernel)
  packing.py bf16 tile packing, pointer-table rows
  runner.py  scratch, step epoch, built and flyc.compile'd launchers
  common/    device runtime (guard, sync, ops, plan, epoch, peer)
```

Tests: `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py`. Each launch is checked against
a torch reference of vLLM's decoder layer on random weights: both expert formats, f32 and bf16
SSM states, both conv-state layouts, 1-8 requests x 4 tokens and 1-16 x 1, 3-layer launches that
share cache tensors with their own slots, launches that open with a QSA layer's half (from its
attention output, before or after the gate and o_proj) and launches that close with a QSA
layer's attention mix.

### Full mode

The whole decoder runs in the launches when the loaded model fits it; otherwise the split plan
above serves, with a warning listing why:

- **QSA layers** (`att`): attention mix, the bf16 q/k/v/gate + index q/k projection, q/k and
  index norms, RoPE, the fp8 KV cache, raw index-key ring and fp8 compressed-key stores at
  vLLM's slot mappings, the index scores, the exact top-512 selection, the sparse attention
  over the selected blocks and the open group's tail, the output gate, o_proj and the MLP half;
- **the PLE block**: the launch before the PLE layer gathers the step's n-gram embedding rows
  (`prelude`), the PLE layer's launch applies kv_proj, the gate, norms and the short conv in
  vLLM's spec state layout (`front="ple"`);
- **the final mixer**, in the last launch.

The step is `[0] [1, 2, 3] [4 .. 7] ... [36 .. 39] + final mixer` (11 launches); vLLM runs the
embedding only. The MTP drafter (`MonoDraft`, hooked on `Qwen4ExpMTP.__call__`) runs its draft
prefill (R x L) and decode steps (R x 1) as one launch each: the input fusion (`front="mtp"`),
its QSA layer and its mixer. The drafter's launches select their own top-k at every draft step
instead of reusing step 0's (`index_share_for_mtp_iteration`).

The full mode needs MTP (the PLE state's spec layout), fp8 QSA caches, the fused QSA prepare
and `max_model_len` <= 294912. Its steps take up to 20 rows (5 requests under MTP3), where the
full launches still beat the stock path.

Tests: `tests/models/qwen4_exp/amd_specialized_decode/test_mono_full.py` checks every stage of
a GDN + QSA + final-mixer launch on vLLM's QSA caches (contexts of 60 to 140k tokens, pad
requests, a CUDA graph replay), the PLE prelude and block against vLLM's PLE kernels, and the
MTP input fusion.

### Scope

In the split plan the kernel covers the GDN layers and the QSA layers' hyper-connection sites,
o_proj and MoE; the full mode adds the QSA attention, the PLE block, the final mixer and the MTP
drafter. The embedding and the lm_heads stay in vLLM (the drafter's FP8 lm_head:
`draft_lm_head_quantization`).
