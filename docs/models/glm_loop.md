# GLM-5.4

GLM-5.4 checkpoints execute their shared decoder region multiple times. For a
checkpoint with `model_type=glm_loop` and
`architectures=["GlmLoopForConditionalGeneration"]`, start it directly:

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve /path/to/GLM-5.4 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --enforce-eager
```

vLLM registers its own `GlmLoopConfig`, `GlmLoopTextConfig`, and
`GlmLoopVisionConfig` classes, so a separate Transformers patch is unnecessary.
Multimodal serving requires the Rust frontend. Python uses Transformers'
`Glm5NextProcessor` to determine encoder profiling budgets; Rust preprocesses
images and videos. For Python text-only inference, set
`limit_mm_per_prompt={"image": 0, "video": 0}`.
The text configuration has `model_type=glm_loop_text`. Checkpoints with legacy
GLM5Next metadata must use the new model types and architecture name. You can
also supply a separate config file with the corrected metadata.

To limit each video to 160,000 vision tokens, add this option to
`vllm serve`:

```bash
--mm-processor-kwargs '{"videos_kwargs":{"max_image_tokens":160000}}'
```

The GLM5Next video processor uses `max_image_tokens` for the entire video.
Both Rust preprocessing and the engine's encoder memory profiling use this
video budget.

The multimodal model reuses GLM5Next's vision layout with ordinary
SwiGLU and `vision_config.model_type=glm_loop_vision`.
Vision block normalization uses `vision_config.rms_norm_eps`.
Keep `vision_config.out_hidden_size`
equal to the checkpoint's text hidden size.

MLA, DSA, indexer LayerNorm, repeated decoder execution, normalized damp gates,
and overlapping current/previous-cycle KV banks are fixed architecture properties.
Checkpoint configs do not need the legacy `mla`, `enable_dsa`, `index_dsa_use_layernorm`,
`use_loop`, `loop_damp_gate`, `loop_damp_gate_norm_input`, `loop_swa_prev_kv`, or
`loop_swa_prev_kv_overlap` switches. `mla_nope`, `use_qk_norm`, `loop_style`,
and `loop_init_from_dense` are also omitted: GLM-5.4 always uses RoPE, Q/K
normalization, and learned damp gates from the checkpoint. Its language
backbone uses ordinary DSA indexers without KPool compression, KDA, or mHC.
Text MLPs, shared experts, routed experts, MTP, vision MLPs, and the patch merger
use ordinary SwiGLU without projection clamping. Neither the text nor vision
config requires `swiglu_limit`; legacy values do not enable clamping.
It preserves the checkpoint's per-layer `indexer_types` and GLM MRoPE axis
ordering. Images use MRoPE coordinates
for rotation and sequence token offsets for the loop's causal sliding window.
When omitted from a checkpoint, `rope_interleave` and
`indexer_rope_interleave` default to `true`, and `position_embedding_type`
defaults to `mrope-interleave`. Keep these defaults: the indexer shares a
backend with models that use a different rotary layout. The sliding window
does not retain sink tokens and does not require `loop_swa_sink`.

Weights remain in the physical layer layout. vLLM expands the execution schedule
to `loop_prelude_layers + loop_cycles * loop_layers + loop_coda_layers`, sharing
the repeated layers' parameters while allocating separate KV caches. Target-side
MTP weights are ignored. `loop_cycles` must be at least 2. Learned damp gates
must include weight and bias for every cycle.

The implementation currently supports CUDA only and supports
`FLASHMLA_SPARSE` and `FLASHINFER_MLA_SPARSE`. When no attention backend is
specified, `auto` / `fp8_ds_mla` / `bfloat16` select `FLASHMLA_SPARSE`, while
explicit `--kv-cache-dtype fp8_e4m3` (or `fp8`) selects
`FLASHINFER_MLA_SPARSE` (FA4 1CTA FP8 sparse prefill and TRTLLM-Gen FP8 decode).
On Blackwell (SM100), automatic KV cache selection uses `fp8_ds_mla`;
`bfloat16`, `fp8_e4m3`, and `nvfp4_ds_mla` (with either `FLASHMLA_SPARSE` or
`--attention-backend FLASHINFER_MLA_SPARSE`) are also supported. The sliding-window width
must be a positive multiple of 128. Prelude, cycle-0, and coda layers retain
full KV. Later cycles use sliding-window KV retention, including the history
needed by the first query and every token of an in-flight prefill chunk.
Their cycle-0 prefix and current-window banks have independent block tables.
For a full-cache comparison, set `loop_kv_cache_swa` to `false` with
`--additional-config`; this changes retention, while attention still uses the same
causal window and unified dual-bank softmax.

Optional TP layer sharding retains each main MLA layer on one TP rank. In a
decode-only step the owner sends just the rows each token's sparse attention
reads (top-k, plus the window in later cycles) on the compute stream, so the
transfer does not grow with context length and needs no host synchronization.
Steps with prefill rows prefetch the running batch's live pages before that
layer's KV writes.
Two current-bank and two prefix-bank buffers allow the next layer's history
to overlap computation without overwriting a current read. Indexer K remains
replicated. A dense staging area packs strided pages for NCCL transfer.
Cache admission includes the largest owner's layers, the staging area, and all
prefetch buffers; the resulting capacity gain depends on TP size and grouping.
In the fused FP8 path, prefetch overlaps MLA computation and completes before
the output projection or MoE launches further TP collectives. The ordinary
forward path finishes prefetch before entering attention.

```bash
vllm serve /path/to/GLM-5.4 \
    --tensor-parallel-size 8 \
    --enforce-eager \
    --additional-config '{"loop_kv_cache_layer_sharding":true}'
```

Both cache options are engine settings supplied through `--additional-config`
or `LLM(additional_config=...)`; they do not belong in the checkpoint's model
configuration. SWA retention defaults to `true`. Layer sharding defaults to
`false` and requires TP >= 2 and eager execution with block size 64.
KV transfer/offloading and MTP are not supported with layer sharding.
The page prefetch of prefill steps synchronizes GPU metadata and prefetch with
the CPU, which can increase latency and fails `VLLM_GPU_SYNC_CHECK=error`.
Ordinary SWA retention supports MTP and prefix caching;
disabling the hybrid KV cache manager restores full-cache allocation.

Without `--enforce-eager`, GLM-5.4 automatically enables Breakable CUDA Graphs
for the text, multimodal, and MTP architectures and disables `torch.compile`.
Setting `VLLM_USE_BREAKABLE_CUDAGRAPH=1` manually is unnecessary.
`--enforce-eager` disables both compilation and CUDA Graph capture.

Enable the checkpoint's MTP layer with:

```bash
vllm serve /path/to/GLM-5.4 \
    --tensor-parallel-size 8 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'
```

The draft uses `GlmMoeDsa`'s MTP predictor with GLM-5.4's RoPE and ordinary SwiGLU.
It loads MTP weights after the physical decoder layers, independently of the
target's expanded execution schedule, and shares the target's embedding and LM
head. A checkpoint must include `num_nextn_predict_layers` and its corresponding
MTP weights. More than one speculative token reuses the trained MTP layers.

GLM-5.4 also serves with DFlash2, using the public draft
[`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2):

```bash
vllm serve zai-org/GLM-5.4 \
    --tensor-parallel-size 8 \
    --speculative-config '{"model": "Inferact/GLM-5.4-DFlash2", "method": "dflash", "num_speculative_tokens": 7, "draft_tensor_parallel_size": 1, "attention_backend": "FLASH_ATTN", "kv_cache_dtype": "auto", "draft_sample_method": "probabilistic", "rejection_sample_method": "block"}'
```

The draft samples among its top 16 candidates at the request's temperature
and passes its probabilities to block verification. It reads the target's
residual stream at effective layers 82, 88, 94, 100 and 106 of the unrolled
loop schedule (the looped layers count once per cycle; 106 is the final
norm's input), runs its own sliding-window attention layers in a BF16 KV
cache, and shares the target's embedding and LM head.
`draft_tensor_parallel_size: 1` replicates the draft on every TP rank; it is
required at TP8, where the draft's 12 KV heads do not split, and optional at
TP4. With data and expert parallelism the draft runs on each rank as is.
DFlash with prefill/decode disaggregation or context parallelism is not
supported yet.

Data parallelism with expert parallelism is supported, for example on four GPUs:

```bash
vllm serve /path/to/GLM-5.4 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --api-server-count 1
```

Each rank then keeps its own requests' KV cache, so it holds more concurrent
long-context requests than tensor parallelism, at a higher single-request
latency. `--api-server-count 1` keeps request placement exact at low
concurrency: with one API server per rank (the default), servers routing a burst
of requests at the same time can place several on one rank while others idle.

Prefill/decode disaggregation works with `NixlConnector`, including
heterogeneous TP (for example TP2 prefill to TP1 decode), a DP + EP decode
instance and MTP on both sides (the speculative method must match).
`MooncakeStoreConnector` offloads and restores the KV cache, alone or with
NIXL in a `MultiConnector`. On GB200/GB300 NVL72, NIXL reads the KV cache of a
prefill instance on another tray over NVLink; see
[Multi-node NVLink](../features/nixl_connector_usage.md#multi-node-nvlink-gb200gb300-nvl72).

For FP8 checkpoints with `model_type=glm_loop`, the target and MTP drafter load MXFP8
weights as stored (E4M3 with one UE8M0 scale per 32 weights in each row).
The checkpoint's `quantization_config` selects the loader:

- With `quant_method: mxfp8` and `weight_block_size: [1, 32]`, linears use
  DeepGEMM with per-128 activation groups. Checkpoints with 128x128 block FP8
  scales are rejected.
- With `quant_method: mxfp8` and no `weight_block_size`, the same serving
  command uses ModelOpt. It honors the checkpoint's BF16 exclusions and
  accepts uint8 scales named `weight_scale_inv`. Leave `--moe-backend` at
  its default for these checkpoints; DeepGEMM MegaMoE does not support the
  ModelOpt expert layout.

Under data + expert parallelism (tensor parallel size 1) on Blackwell, the
DeepGEMM MXFP8 and NVFP4 expert paths use MegaMoE by default. It overlaps
expert dispatch and combine with the expert GEMMs inside one kernel, for both prefill
and decode. Pass another `--moe-backend` (for example `flashinfer_trtllm`) to
keep the TRTLLM-Gen experts.

DEP4 prefill throughput (32K-token prompts) rises 5-7%. On DEP8 over two GB300
trays serving prefill and decode together, output throughput at 32K and 128K
context rises 10-20% at 16-64 concurrent requests, while single-request TTFT is
about 15% higher. The routed experts are converted to MegaMoE's MXFP8 or NVFP4
layout in place of the TRTLLM-Gen one, so the instance
always runs MegaMoE. It supports
EPLB, which rebalances the routed experts shared across cycles by their load
over all cycles (the MTP layer's experts are not rebalanced). Keep the
asynchronous rebalancer (the default): with `"use_async": false` prefill
throughput dropped about 40%. For example, `--enable-eplb --eplb-config
'{"num_redundant_experts": 32}'` raises DEP4 prefill throughput about 3.5% more
on random-token prompts, at about 23 GB more weight memory per GPU; the
redundant experts slow decode, so leave EPLB off when the instance also decodes.

Pipeline parallelism splits the slot schedule at region boundaries (the starts
of cycle 0, cycle 1 and the coda), so set `VLLM_PP_LAYER_PARTITION` to match,
for example on two four-GPU trays:

```bash
VLLM_PP_LAYER_PARTITION=54,52 vllm serve /path/to/GLM-5.4 \
    --pipeline-parallel-size 2 \
    --tensor-parallel-size 4
```

or `26,28,28,24` with `--pipeline-parallel-size 4`. When the cut between cycle 0
and cycle 1 separates them, the later stage keeps its own copy of the loop
layers' weights and a replica of the cycle-0 KV cache, and the earlier stage
sends it each step's cycle-0 KV rows and Top-K indices with the hidden states.
MTP runs on the last stage. KV connectors see the replica under the source
layers' names on both stages, so NIXL pushes cycle-0 KV from each of them
(the bytes are identical) and SimpleCPUOffload or Mooncake Store keep a copy
per stage. Pipeline parallelism runs without the specialized decode and does
not support KV layer sharding.

Sequence and context parallelism, DBO, EPLB (except with MegaMoE above),
HiSparse, and speculative methods other than MTP and DFlash are currently
unsupported. Start with eager execution when validating a new checkpoint.

TP query sharding (`sparse_mla_shard_q`) is disabled for GLM-5.4 because
later-cycle attention reuses token-aligned top-k indices across its KV banks.
KV layer sharding uses a fully allocated backing buffer, so it disables
the extensible KV cache and sizes its capacity from profiling estimates.

## Latency-specialized decode

On SM100-family GPUs with TP2 or more (no data, expert or pipeline
parallelism, no `VLLM_BATCH_INVARIANT`), decode steps of up to 128 tokens
run fused kernels: the TP all-reduce fused with the next RMSNorm, small-M MoE
kernels for MXFP8 and NVFP4 experts, sparse MLA decode kernels for the FP8
and `nvfp4_ds_mla` caches, and low-latency MXFP8 projections. Each kernel runs
only at the token counts where it is faster than the stock path.

`--additional-config '{"decode_backend": "stock"}'` turns all of this off, and
`"latency_specialized"` raises instead of falling back on an unsupported
deployment (the default, `"auto"`, falls back). Individual kernels are switched
off with their `--additional-config` keys, for example
`{"glm_loop_sparse_mla": false}`: `glm_loop_small_m_moe`,
`glm_loop_moe_ll_nvfp4`, `glm_loop_mega_moe_nv`, `glm_loop_sparse_mla`,
`glm_loop_fused_banks`, `glm_loop_prologue_later_cycle`,
`glm_loop_prologue_fp8w`, `glm_loop_ll_mxfp8`, `glm_loop_indexer_chain`,
`glm_loop_pdl_audit` and `glm_loop_decode_topk`.

## FP8 MLA KV scales

With `fp8_ds_mla`, GLM-5.4 stores each group of 128 E4M3 main MLA KV values
with the FP32 scale `amax / 448`. The cache layout is 512 E4M3
values, four FP32 scales, and 64 BF16 RoPE values per token.

These scales require an SM100-family GPU, the GLM fused KV writer, and
`FLASHMLA_SPARSE` with `sparse_mla_force_mqa=true` (GLM-5.4 sets both). Use
TP1 and PP1, BF16 queries, and at most 65,535 batched tokens. Context
parallelism, HiSparse, and KV transfer are unsupported. Top-K and window
widths must be multiples of 64; for two-bank layers their sum must not exceed
2,560. Other FP8 configurations round the scales up to powers of two and log
a warning.

Decode reads these scales with FlashMLA where it is the faster kernel (one
bank, and two banks past 32 tokens per rank), as with power-of-two scales.
FlashMLA rounds each dequantized key to BF16 after scaling, which adds about
0.3% to the attention error against the unquantized cache. Pass
`--additional-config '{"glm_loop_reference_decode": true}'` to decode with
the GLM sparse decode kernel only, which keeps the reference implementation's
results bit for bit at up to 16% higher decode step time.

With `VLLM_BATCH_INVARIANT=1` and continuous FP8 KV scales, prefill and
decode rows use the same sparse attention kernel. Each row uses the same
reduction order regardless of its neighbors. Later cycles attend the prefix
and sliding-window banks in one softmax. This path also applies when a request
reuses a cached prefix; it can increase prefill latency on long prompts.

## Indexer projections

On SM100-family GPUs with TP1, GLM-5.4 can run the indexer's WK projection
with stored MXFP8 weights and its BF16 gate separately with FP32 output.
DeepGEMM uses the fused attention prologue. With ModelOpt, FlashInfer CuTeDSL
or CUTLASS can use the stored WK scales; for `fp8_ds_mla` without context
parallelism, compatible attention and indexer query projections also share
one quantization of the normalized input. Other configurations, including
weight transfer, use the fused BF16 WK and gate projection. In batch invariant
mode, the separate gate projection keeps the reduction order fixed and returns FP32. When using
preprocessed weights from a weight cache daemon, run both sides on the same
configuration.
