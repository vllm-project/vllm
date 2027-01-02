# GLM-5.3-Flash specialized decode

`--monokernel` (or `--additional-config '{"decode_backend": "latency_specialized"}'`)
on CDNA4 (gfx950: measured on MI355X; MI350X is the same chip and CU count but
untested) runs each MoE decoder layer 3-43 of a decode
step as one persistent FlyDSL launch (256 CTAs, one per CU), in place of
vLLM's decoder layer. There are two launch kinds (`mono/ffn/kernel.py`):

- **KDA layers** (30): attention-side mHC seam, in-projections, short conv,
  KDA gates and recurrence, gated norm, o_proj and its TP reduce;
- **sparse-attention layers** (11): attention-side mHC seam, fused q_a / kv_a,
  KV and kpool index-cache writes, the indexer query (FWHT-128 + FP8), pool
  scoring and top-2048 selection, split attention, o_proj and its TP reduce;

each followed by the FFN half: mHC seam, RMSNorm, router, top-8, shared
expert, MXFP4 experts and the MoE TP reduce. Layers 0-2 and 44 (whose mHC
post contracts the streams) run vLLM's code.

## Supported

- Checkpoint: `amd/GLM-5.3-Flash-Quark-MXFP4` (exact geometry checked), routed
  experts on the `AITER_MXFP4_MXFP4` MoE backend; attention projections FP8
  block-128 or bf16.
- TP 2, 4 or 8 on dedicated, unpartitioned GPUs.
- Pure decode of 1, 2, 4 or 8 rows (widths 2/4/8; 2/4 at TP2), eager or
  replayed from a FULL CUDA graph. Prefill, mixed and larger steps and
  PIECEWISE replays run vLLM's layers.
- KV cache bf16 or e4m3 (`--kv-cache-dtype fp8`); KDA recurrent state fp32.
- MTP (`--speculative-config '{"method": "mtp", "num_speculative_tokens": k}'`):
  uniform verify steps of whole requests, 1 + k rows each, at most 8 rows (4 at
  TP2); wider verify steps run vLLM's layers.
- gfx942 (MI325X): `zai-org/GLM-5.3-Flash`, block-FP8 experts on the `AITER`
  MoE backend; TP 4; decode of 1, 2 or 4 rows (widths 2/4); KV cache and
  attention projections bf16. MTP with 5 draft tokens (validated on MI300X):
  verify steps of one to three requests (6, 12 or 18 rows); wider verify steps
  run vLLM's layers.

## Layout

`runtime/` owns refusals, planning, cache binding and health:

- `spec.py`: `DecodeConfig`, config refusals, `specialized_decode_config()`;
- `guards.py`: refusals of the loaded model;
- `weights.py`: views of vLLM's loaded weights and their checks (no copy);
- `layers.py`: packing, cache binding, eligibility and the launch per layer;
- `decode.py`: `SpecializedDecode`, with the NVIDIA executor's interface
  (`plan()`, `run()`, `prepare_kv()`, `build_logits()`, `compute_logits()`), and
  `Step.layer()`;
- `routing.py`: the rank-uniform per-step decision;
- `failstop.py`: the health check of the kernels' error words.

`mono/` owns the kernels and their host launchers. `../model_state.py` builds
the decode after load and binds it to every KV cache vLLM allocates.

## Refusals

Unsupported deployments are refused with every reason at once: the config
before load (platform, PP, DP, EP, EPLB, DCP, PCP, LoRA, KV connectors,
routed-expert capture, speculative decoding other than MTP (and MTP with
adaptive verification, dynamic speculation or KDA RecoverSSM), sleep mode, CPU
weight offload, weight updates, prompt embeds, online quantization, graph modes
and capture sizes, geometry, TP size, sequence-parallel MoE, cache dtypes), the
model after load (MoE backend, layer kinds, FlyDSL, compute units) and the
caches at every bind (dtype, shape, strides).

## Fail-stop

Every cross-CTA and cross-rank wait is bounded. An expired wait sets its
stage's sticky error word. After each step (`compute_logits`) the health check
reads the words copied at an earlier step, once that copy has landed, without
blocking the stream: the output rank raises with the stage names and exits
after a grace period, the other ranks exit their workers. The check trails the
GPU by a step or two, so the step that expired, and the steps until the check,
can return wrong tokens to their requests; if the engine goes idle after such a
step, the stop comes with the next step it runs. The op tests stall a rank
through the runtime's `fault` argument (`FaultSpec`); serving builds no fault
code.
