# Qwen4-35B-A3B specialized decode (MI355X, MI300X, `--monokernel`)

An opt-in decode path for Qwen4-35B-A3B (Qwen4Exp) at TP1 on MI355X (gfx950), and with a
narrower scope on MI300X (gfx942, see [MI300X](#mi300x-gfx942)). A step that is a
pure uniform MTP verify (R requests x num_speculative_tokens + 1 rows) or a pure decode step
(R x 1) of at most 16 rows, eager or replayed from a FULL CUDA graph, runs its decoder layers as
persistent FlyDSL launches. Each launch is 256 CTAs x 512 threads, one per CU.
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

Prefill, mixed, wider and PIECEWISE steps run the stock forward.

The kernel (`mono/`) is built for this model's geometry, vLLM's caches and the BF16 checkpoint:

- **projections**: bf16 (packed copies, about 2.5 GB in total);
- **routed experts**: MXFP4 (`--quantization mxfp4`, MoE only; vLLM's AITER layout, read in place)
  or bf16 (AITER-shuffled, read in place);
- **shared expert**: always bf16;
- **GDN states**: updated in place in vLLM's speculative layout. Every KV-cache group of GDN layers
  has its own state indices.

## Enabling

```bash
VLLM_ROCM_USE_AITER=1 vllm serve <Qwen4-35B-A3B> --monokernel \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  [--quantization mxfp4 --quantization-config '{"linear":{"weight":null,"activation":null}}']
```

A step serves at most 16 rows (`MAX_ROWS` in `runtime.py`): 16 requests without MTP, 4 with
3 draft tokens. At 32 rows (8 requests under MTP3) the stock path measured faster.

Unsupported deployments fail at startup and list every reason (`runtime.unsupported`):

- TP/PP/DP > 1, EP, sequence-parallel HC;
- ReplaySSM;
- a speculative method other than MTP;
- more than 3 draft tokens;
- another model's shapes;
- a GPU other than gfx950 or an MI300X (the other gfx942 GPUs, MI325X included, are not
  validated);
- a GPU with fewer than 256 CUs (a partition such as DPX).

## Layout

```text
runtime.py   refusals, weight views, launch plan, the planned step's forward
mono/
  config.py  Qwen4-35B geometry, MonoBuild (the build key of a launch)
  layout.py  compile-time geometry, pointer-table slots, scratch mailbox layout
  kernel.py  the FlyDSL kernel of one launch (build_qwen4_mono_kernel)
  packing.py bf16 tile packing, pointer-table rows
  runner.py  scratch, step epoch, built and flyc.compile'd launchers
  common/    device runtime (guard, sync, ops, plan, epoch, peer), compile target (arch, gfx942)
```

Tests: `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py` (on an MI300X: the
bf16-expert cases of every width it serves, and the split plan's launches whole). Each launch is
checked against a torch reference of vLLM's decoder layer on random weights: both expert formats,
f32 and bf16 SSM states, both conv-state layouts, 1-8 requests x 4 tokens and 1-16 x 1, 3-layer
launches that share cache tensors with their own slots, launches that open with a QSA layer's half
(from its attention output, before or after the gate and o_proj) and launches that close with a QSA
layer's attention mix.

## MI300X (gfx942)

gfx942 has 64 KB of LDS a workgroup (gfx950: 160 KB) and lacks the 16x16x32 bf16 MFMA, the
permlane swaps, the MXFP4 MFMA and the OCP FP8 conversions. On an MI300X (the GPU
`vllm.platforms.rocm` names `AMD_Instinct_MI300X`) the launches therefore serve:

- **the split plan only** (12 launches): the full mode's QSA attention needs 135 KB of LDS
  and OCP FP8, so vLLM runs the QSA attention, the PLE block, the final mixer and the MTP
  drafter, as it does on gfx950 when the full mode does not fit;
- **bf16 routed experts only**: serve the BF16 checkpoint without `--quantization`; MXFP4
  experts are refused at startup;
- **steps of at most 12 rows** (`GFX942_MAX_T` in `mono/config.py`): 1-3 requests with 3 draft
  tokens, 1-12 without speculative decoding; wider steps run the stock forward.

A step replays the CUDA graph of the next captured request count, and the launches are captured
for the counts whose rows fit. With 3 draft tokens vLLM captures 1, 2, 4, 6, ... requests by
default, so the launches serve steps of 1 and 2 requests: a step of 3 requests replays the
4-request graph (16 rows), a stock one here. With 3 added to
`decode_cudagraph_capture_request_sizes` it has a 12-row graph of its own and runs a launch.
Without speculative decoding the default counts are 1, 2, 4, 8, 16, ...: the launches serve
steps of 1-8 requests.

The kernel differs there in four places (`mono/common/arch.py`: `GFX942`): the bf16 MFMA is
two 16x16x16 MFMAs (`mono/common/gfx942.py`), lane exchanges at offsets 16 / 32 are shuffles,
the LDS arena is 64 KB with the work areas right above the one accumulator tile in use, and
out_proj stages its K in two parts from 5 rows. A launch is still 256 CTAs x 512 threads; the
48 other CUs of an MI300X stay idle.

## Full mode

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

## Scope

In the split plan the kernel covers the GDN layers and the QSA layers' hyper-connection sites,
o_proj and MoE; the full mode adds the QSA attention, the PLE block, the final mixer and the MTP
drafter. The embedding and the lm_heads stay in vLLM (the drafter's FP8 lm_head:
`draft_lm_head_quantization`).
