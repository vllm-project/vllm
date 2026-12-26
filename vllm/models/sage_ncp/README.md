# Sage-NCP in vLLM

Architecture, KV cache layout, scheduling invariants, clock translation,
absorbed MLA execution, CUDA graph capture, and vision-language integration
for `SageNCPForCausalLM` and `SageNCPVLForConditionalGeneration`.

## Quickstart

### Requirements

- NVIDIA Hopper (H100/H200, SM90) or newer GPU with CUDA 12.8+
- PyTorch 2.x, FlashInfer, and `transformers >= 5.18`
- Checkpoint `config.json` with `"model_type": "sage_ncp"` (`SageNCPForCausalLM`)
  or `"model_type": "sage_ncp_vl"` (`SageNCPVLForConditionalGeneration`)

### Offline Inference (Python)

```python
from vllm import LLM, SamplingParams

llm = LLM(model="internlm/Sage-NCP-Preview-9B-Base", dtype="bfloat16")
outputs = llm.generate(
    ["Hello, world!"],
    SamplingParams(temperature=0.0, max_tokens=128),
)
print(outputs[0].outputs[0].text)
```

### OpenAI-Compatible Server

```bash
vllm serve internlm/Sage-NCP-Preview-9B-Base \
    --dtype bfloat16 \
    --port 8000
```

For reasoning / tool-calling checkpoints, pass
`--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder`.

## 1. Architecture

Three single-clock towers run sequentially on every step:

| Tower | Depth | Clock | Cross-MUDD Inputs | Concept Injection |
| --- | --- | --- | --- | --- |
| `encoder` | 8 | text (`1`) | none | no |
| `predictor` | 16 | concept (`stride`) | `encoder` bank | no |
| `decoder` | 8 | text (`1`) | `encoder` and `predictor` banks | yes |

Within each tower, every `mla_period`-th layer (`3, 7, 11, 15`) is an absorbed
latent MLA layer and the remaining layers are Gated Delta Networks (GDN). Each
layer receives four streams updated via per-layer Self-MUDD over retained block
ends (`self_mudd_block_size = 4`), optional Cross-MUDD over predecessor banks,
and (in the decoder) folded per-layer `ConceptInjection`.

### Two Clocks and Phases

Text positions advance once per token. A concept spans `concept_stride`
consecutive text positions (`shift_tokens + 1 = 4`) as the `float32` mean of
the encoder outputs across that chunk. Concept `j` closes at text position
`stride * j + stride - 1`, and text position `p` reads concept
`(p + 1) // stride - 1` (positions before `stride - 1` read exact zeros).

During decode, a request's phase is `position % stride`. All decoding requests
in a batch share one phase, so the 16-layer predictor executes only on closing
phases (`1 / stride` of decode steps).

## 2. Unified KV Cache Layout

vLLM shares block IDs across KV cache groups, requiring equal byte sizes per
page across all groups:

| Spec Kind | Layers | Spec | Page Contents |
| --- | --- | --- | --- |
| GDN recurrent | 24 | `MambaSpec` | `conv (3, 8192)` + `ssm (32, 128, 128)` (`bf16`, `1,097,728` B) |
| Text-clock MLA | 4 | `MLAAttentionSpec` (`rate=1`) | 1 compressed row (`latent + key_pos + rms_scales`, `1,536` B) per token |
| Concept-clock MLA | 4 | `MLAAttentionSpec` (`rate=stride`) | 1 compressed row (`1,536` B) per closed concept |
| Concept store | 1 | `MambaSpec` | `concept (hidden,)` + `bank (5, hidden)` (`bf16`) |

`NCPConceptMLABackend.customize_spec` reports the absorbed `1,536`-byte row
width so the platform selects block size `768` (`768 * 1,536 = 1,179,648` B)
for text-clock groups and `3,072` (`768 * 4`) for concept-clock MLA.
`_group_size_within_padding_budget` groups the layers into groups of 4 (`9`
groups total) to bound per-step host scheduling and metadata overhead.

### Prefix Caching and Concept Pages

When prefix caching is enabled, `SageNCPModelConfig.verify_and_update_config`
sets `cache_config.prefix_match_unit = 64` (a multiple of `concept_stride`
dividing `768`). `NCPConceptStore` registers the latest closed concept and
predictor bank as engine-managed Mamba pages so prefix hits inherit the cached
concept state automatically. Partial chunk sums live in `ChunkAccumulator` per
request seat because block boundaries always fall on chunk boundaries (phase 0).

## 3. Scheduling Invariants

Enforced in `vllm/v1/core/sched/scheduler.py`:

1. **Single-phase decode batches:** Decoding requests execute on steps where
   `current_step % stride == num_computed_tokens % stride`, delaying newly
   joining requests by at most `stride - 1` steps once.
2. **Chunk-aligned prefill splits:** `_concept_aligned_split` clips intermediate
   prefill chunks to multiples of `concept_stride` so chunks are never split
   across steps.
3. **Chunk-aligned start boundaries:** Resumed prefill positions must be
   multiples of `concept_stride`.

Speculative decoding is rejected because drafted tokens span multiple phases.
Data parallelism (`data_parallel_size > 1`) is rejected in `Scheduler.__init__`
because concept phases are not synchronized across DP ranks.

## 4. Clock Metadata Translation

`clock_metadata.in_rows` translates text-clock `CommonAttentionMetadata` into
concept-clock offsets, sequence lengths, slot mappings, and aligned state page
indices once per KV cache group per step (keyed on the identity of the group's
`CommonAttentionMetadata`), using 4-slot pinned host staging rings to avoid
overwriting in-flight async H2D transfers. Pure decode steps skip `row_plan`
construction, and non-closing decode steps outside graph capture short-circuit
concept-clock metadata building.

## 5. Absorbed Latent MLA and Weight Folding

On decode, queries project into the `512`-dim latent basis via `w_k_up` and
score directly against cached latents, shared positional keys, and per-head RMS
scales in `hopper_decode_stage1` / `hopper_decode_merge` (Hopper TMA) or
`decode_stage1` / `decode_combine` without expanding cached KV. On
prefill, cold uncached groups reuse the current step's expanded KV directly,
while cached prefix groups gather and expand cached rows for FlashAttention.

After weight loading (`fold_absorbed()`):

- `NCPMLAAttention` absorbs `k_layernorm` into `kv_up_proj` and extracts
  `w_k_up` and `w_v_up`.
- `NCPGatedDeltaNet` packs its five input projections in place into three GEMMs.
- `PackedConceptHeads` folds `projection` and `codebooks` into one linear layer
  with bias.
- `ConceptInjection` folds `final_diag` into `norm.weight`.

## 6. Compilation and CUDA Graphs

Each tower is compiled dynamically via `@support_torch_compile`, while the
engine uses `CUDAGraphMode.FULL_DECODE_ONLY` with per-phase FULL decode graphs
keyed by `(num_tokens, concept_phase)`. Steps carrying prompts run compiled
eager (`_carries_a_prompt`), keeping CUDA graph pool memory near `0.2 GiB`.
During padded FULL graph replay, padded slots past live requests use `seq_len=0`,
`slot_mapping=-1`, and `NULL_BLOCK_ID` / page `0` so live state is untouched.

## 7. Non-Negotiable Invariants

- **Zero device-to-host syncs in a step:** `VLLM_GPU_SYNC_CHECK=error` must pass.
- **No fallbacks:** Unsupported configurations or misaligned steps raise
  immediately with diagnostic context.
- **Elementwise numerical agreement** with the checkpoint reference
  `modeling_sage_ncp.py`.

## 8. Vision-Language Integration

`SageNCPVLForConditionalGeneration` (`model_type = "sage_ncp_vl"`)
attaches the Qwen3.5 Vision Transformer (`Qwen3_VisionTransformer`, DeepStack
disabled) to `SageNCPForCausalLM` via input-layer token embedding
replacement and 1D RoPE (no M-RoPE). Visual features replace `image_token_id`
and `video_token_id` rows inside `embed_input_ids` before entering the
three-tower dual-clock language backbone. `SageNCPVLMultiModalProcessor`
uses standard `Qwen3VLProcessor` preprocessing by default and switches to
Route 1 right-bottom-pad image/video preprocessing (`common/image_prep.py`)
when `ncp_vl_image_prep` / `ncp_vl_video_prep` blocks are declared in the
checkpoint's preprocessor JSON files.

## 9. Engine Integration Points

| File | Role |
| --- | --- |
| `config/model.py` | `ModelConfig.concept_stride` |
| `forward_context.py` | `concept_phase` on `BatchDescriptor` and `ForwardContext` |
| `model_executor/models/config.py` | `SageNCPModelConfig.verify_and_update_config` |
| `model_executor/models/registry.py` | `SageNCPForCausalLM` and `SageNCPVLForConditionalGeneration` registration |
| `transformers_utils/config.py`, `configs/__init__.py` | `SageNCPConfig` and `SageNCPVLConfig` registration |
| `v1/core/kv_cache_planning.py` | `_group_size_within_padding_budget` |
| `v1/core/sched/scheduler.py` | Phase-aligned decode and `_concept_aligned_split` |
| `v1/worker/gpu/concept_clock_utils.py` | Phase validation and CUDA graph dispatch helpers |
| `v1/worker/gpu/cudagraph_utils.py` | Per-phase FULL graph capture and `_capture_reqs` |
| `v1/worker/gpu/dp_utils.py` | `concept_phase` propagation across DP dispatch |
| `v1/worker/gpu/input_batch.py` | `concept_phase` support on dummy capture batches |
| `v1/worker/gpu/model_runner.py` | `_dispatch_phase` and eager prompt gating |
| `v1/worker/gpu/model_states/mamba_hybrid.py` | `req_idx` propagation into `CommonAttentionMetadata` |
