# SoloSpec

SoloSpec drafts with the target model itself. A LoRA adapter turns the target
into a block drafter: one forward pass over the pending token and
`num_speculative_tokens` draft positions proposes all draft tokens at once. The
unchanged target model then verifies them, so the output distribution is the
target's own.

The draft pass runs the target's own layers with the adapter applied. It reads
the target's KV cache and recurrent state without changing what verification
committed. No draft model is needed.

## How it works

`K` is `num_speculative_tokens`. The *pending token* of a request is the last
token that the sampler produced; it has no KV yet. Each decode step:

1. Verification runs the target on the pending token and the `K` drafts, and
   commits the accepted tokens.
2. The *draft pass* runs the target's own layers, with the adapter applied,
   once over a *draft block* for each request: `1 + K` rows at the positions
   `n` to `n + K`, where `n` is the position of the new pending token. Row 0
   is the pending token, and each other row is a carry row or a mask row.
   Attention in the block is non-causal: each row sees the committed context
   and every row of its block.
3. The sampler draws draft `r` from the output of row `r`, or a correlator
   in the adapter folder picks the drafts of the block together (see
   [Correlator](#correlator)).

- **Mask row**: a draft row whose input is the embedding of `mask_token_id`.
- **Carry row**: a draft row whose input comes from the last verification,
  which also scored the drafts after the first rejection. Those verifier rows
  predict positions of the next block. A carry row starts from the
  probability-weighted embedding of the verifier's top-k tokens for its
  position (`carry_top_k`), without the mask token. The top k comes from the
  target's logits, before token masks or a grammar change them.
- **Committed state**: the KV and recurrent state of the accepted tokens. The
  draft pass leaves it unchanged. The block writes its KV into the slots of
  positions `n` to `n + K`, which the scheduler reserves for the next
  verification. That verification runs the same positions and overwrites all
  of these slots. Mamba2 layers run a *read-only pass*: they start from the
  committed state and store none.

The module docstring of `vllm/v1/worker/gpu/spec_decode/solospec/speculator.py`
maps these steps to the code. `lora.py` in the same folder loads the adapter
and adds its low-rank product `(x Aᵀ) Bᵀ` to each adapted linear layer. The
draft model runs copies of the target's decoder layers that share the
target's weights and forward, with the adapted linear layers wrapped. The
Nemotron-H draft pass is in `vllm/models/nemotron_h/`: with SoloSpec, the
model builds an attention backend for the draft pass, and its draft model names
the layers that an adapter can adapt. `MambaMixer2` runs the read-only pass when
the layer's metadata sets `read_only_state_indices_d`. Nothing in the target
changes at run time, and verification runs the target's own layers.

## Usage

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
    --no-enable-prefix-caching \
    --speculative-config '{
      "method": "solospec",
      "num_speculative_tokens": 11,
      "speculator_options": {"adapter_path": "/path/to/solospec-adapter"}
    }'
```

- `adapter_path` is the only option: a local folder or a Hugging Face Hub id
  (see [Adapter folder](#adapter-folder)).
- Set `num_speculative_tokens` to at most the adapter's trained block size
  minus one. With `block_size` in `solospec_config.json`, SoloSpec checks it.
- SoloSpec applies the adapter in the draft pass only, so `--enable-lora` is
  not needed. The adapter's factors, in the model dtype, are the only weights
  that SoloSpec adds (`2 × rank × (inputs + outputs)` bytes for each adapted
  BF16 layer).
- `draft_sample_method` selects greedy (default) or probabilistic proposals,
  as for other draft-model methods.

## Requirements

The target model must have a SoloSpec draft pass (`SupportsSoloSpec`):
Nemotron-H, or Nemotron-H Omni, whose language model drafts (tested with text
prompts only). SoloSpec checks the other requirements at startup and names
every unmet one in one error:

- One GPU: all parallel sizes 1. The adapter is applied to whole layers on one
  device.
- No prefix caching (`--no-enable-prefix-caching`): it places recurrent state
  by sequence length, which the draft block changes.
- No ReplaySSM (`--use-replayssm`).
- No request LoRA adapters (`--enable-lora`): the draft adapter is trained for
  the unchanged target.
- The FlashInfer attention backend (the default).
- No KV transfer connector: the draft pass runs the attention layers again.
- No prefetch weight offloading (`offload_backend` `prefetch`, or
  `offload_group_size` > 0 with `auto`): the adapter factors would stay on the
  CPU.
- CPU weight offloading (`cpu_offload_gb` > 0) only through UVA: UVA must be
  available and `VLLM_WEIGHT_OFFLOADING_DISABLE_UVA` unset. Without UVA, the
  offloaded weights move to the GPU in the forward of the target's layers,
  which the draft pass does not call.
- In `solospec_config.json`: `mask_token_id` below the vocabulary size, and
  `num_speculative_tokens` below `block_size` when it is set.

SoloSpec does not support adaptive verification.

With CUDA graphs, the decode mode must be `FULL`, and the attention backend
must capture the draft block in a FULL graph.

## Limitations

- Attention: the draft block is non-causal. SoloSpec is tested on SM100 GPUs.
  There, with the trtllm-gen decode kernel, each row of a draft block runs as
  a one-token decode request that sees the committed context and its whole
  block, in a FULL CUDA graph. Other GPUs use FlashInfer's own non-causal
  path, where SoloSpec is not tested. On SM90 and SM12x, the XQA decode
  kernel runs the block for the head sizes and KV cache types that it
  supports, and can use FULL CUDA graphs. Otherwise FlashInfer runs the block
  as a non-causal prefill, which has no FULL CUDA graph: only this case needs
  `--enforce-eager`.
- Memory: on SM100, the draft pass's attention makes a page table for the
  rows of the draft blocks at its first draft step, after the KV cache is
  sized. It takes `min(max_num_seqs × (1 + K), max_num_batched_tokens) ×
  ceil(max_model_len / page_size) × 4` bytes. For example, 1024 sequences,
  `K` = 11, 2048 batched tokens, a 131072-token context and 16-token pages
  take 2048 × 8192 × 4 bytes, about 67 MB.
- Draft weight updates (`start_draft_weight_update`) are refused: SoloSpec
  has no draft weights apart from the adapter.
- MoE layers route each draft row as the target routes a token. Settings for
  other draft routing (for example `"moe_routing": "shared"`, one set of
  experts per draft block) are ignored with a warning.
- LoRA on MoE experts, shared experts, latent projections or MLP layers is
  refused: the adapter can adapt the attention projections (`q_proj`,
  `k_proj`, `v_proj`, `o_proj`) and the Mamba projections (`in_proj`,
  `out_proj`).
- The draft model is compiled apart from the target's graph, because it takes
  embeddings where the target takes token ids.

## Adapter folder

The adapter folder describes how the adapter was trained, so all settings
other than its path live there:

- The adapter: a PEFT LoRA adapter (`adapter_config.json`,
  `adapter_model.safetensors`). Module names are those of the target's
  language model.
- `solospec_config.json`:

| Key | Default | Description |
| --- | --- | --- |
| `mask_token_id` | required | Token that fills draft rows without a carried distribution. |
| `carry_top_k` | `8` | Width of the verifier distribution that seeds each carry row. `0` drafts from mask tokens only. |
| `carry_last_verify_row` | `true` | Whether the carry also seeds the draft row that the last verify row predicts. Some training recipes leave that row a mask token; their adapters set `false`. |
| `skip_layers` | `[]` | Decoder blocks that the draft pass leaves out, for an adapter trained without them (`model.layers.<index>`). |
| `block_size` | unset | Rows of the draft blocks that the adapter was trained on. When it is set, `num_speculative_tokens` must be below it. |
| `correlator` | none | Subfolder of the adapter folder (also after links are resolved) with a LiLiCorr correlator that picks the draft tokens (see [Correlator](#correlator)). |

Other keys are ignored with a warning. A key that is close to one of the keys
above gets a warning that it looks like a typo of that key.

```json
{
  "mask_token_id": 18,
  "carry_top_k": 8
}
```

### Correlator

By default, each draft token is the argmax (or a sample) of its own row's
logits. A [LiLiCorr](lilicorr.md) correlator (`LiLiCorrHead`) picks
the tokens of the block together: it takes the top-k candidates of each draft
row and scores each transition from a candidate of one row to a candidate of
the next row. Its inputs are the candidates' token embeddings (from the
target's embedding layer, which can be quantized) and log probabilities, the
hidden states of the draft rows, and the verifier's hidden state at the last
accepted token. A walk over the scores picks the tokens, as for LiLiCorr. With
probabilistic drafts, the proposal distribution covers the k candidates of
each row; verification stays lossless.

The correlator folder, named by `correlator`, holds two files:

- `config.json`: `block_size` (the trained block, so `num_speculative_tokens`
  is at most `block_size - 1`), `hidden_size` (the target's), `rms_norm_eps`
  and the `lilicorr_*` keys of `LiLiCorrHead`. A quantized correlator is not
  supported.
- `model.safetensors`: every tensor of `LiLiCorrHead` in the model dtype,
  under its module names (an optional `lilicorr.` prefix is removed).

At startup, SoloSpec refuses a correlator folder outside the adapter folder,
names a missing file and a mismatch with the other unmet requirements, and
refuses missing or unknown tensors and tensors of another shape or dtype. The correlator must be trained on the rows of this target's
draft pass with this adapter; a LiLiCorr drafter's correlator was trained on
other hidden states.

```json
{
  "mask_token_id": 18,
  "carry_top_k": 8,
  "correlator": "correlator"
}
```
