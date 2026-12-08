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
3. The sampler draws draft `r` from the output of row `r`.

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
- **Shared routing** (`"moe_routing": "shared"`): all rows of a draft block
  use one set of experts in each MoE layer, so the draft pass reads fewer
  expert weights. The set has the best experts by the rows' mean router
  score, plus places that the adapter's settings reserve for the best
  experts of the first rows. Each row weights the set by its own scores.
  Verification routes each token as the target does.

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
- ReplaySSM (`--use-replayssm`) only with the FlashInfer Mamba backend
  (`--mamba-backend flashinfer`), which can write a request's committed SSM
  state from its checkpoint and ring, and only with a BF16 model.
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
- ReplaySSM: a Mamba2 layer keeps a request's committed SSM state as a
  checkpoint and a ring of the inputs accepted since. Each request then has
  one more SSM state block, and before each draft pass one FlashInfer launch
  writes the committed state of every Mamba2 layer to it. The read-only pass
  reads it from there; the checkpoint and the ring stay unchanged.
- Fused draft kernels (CuTe DSL, GPUs with `nvidia-cutlass-dsl`): on SM100 and
  SM120 GPUs, a Mamba2 layer with the shape of Nemotron-3.5-Lightning or
  -Super runs the convolution, the scan and the gated norm of its read-only
  pass in one kernel, for draft blocks of 8, 12 or 16 rows, where the GPU
  holds a thread-block cluster of a norm group's heads (SM120 GPUs hold the 8
  of Nemotron-3.5-Lightning, not the 16 of -Super). On SM100 GPUs, with shared
  routing, an NVFP4 MoE layer with the shape of Nemotron-3.5-Lightning on the
  Marlin expert kernel runs its routed experts and shared expert in two
  kernels, for sets of 6 experts and blocks of up to 16 rows. Other layers run
  the stock kernels. The fused MoE kernels hold a copy of the shared expert's
  weights in the Marlin layout (0.26 GB for Nemotron-3.5-Lightning) and a
  scratch of 10 MB (blocks of up to 8 rows) or 22 MB (9 to 16 rows) for each
  draft block that they run at once, up to `max_num_seqs` blocks and at most
  27 on a GB200. Larger batches run the stock kernels.
- Shared routing needs an expert kernel that takes the selected experts, so
  with it the MoE layers of the target use such a kernel in all passes. A
  layer whose kernel pads the hidden size, takes a fixed number of experts
  for each token other than the set's size (unless it skips slots of expert
  -1), or whose router does not use sigmoid scores with a score bias, routes
  each draft row as the target does, with a warning.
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
| `adapter_format` | `model` | `model`: the adapter's factors in the model dtype. `nvfp4`: in NVFP4, multiplied by Marlin's weight-only GEMM, for ranks that are multiples of 16; about a quarter of the bytes, for GPUs where the draft pass is bound by memory bandwidth (DGX Spark). The drafts can change. |
| `moe_routing` | `per_token` | `per_token`: MoE layers route each draft row as the target routes a token. `shared`: shared routing. |
| `moe_top_k` | the target's | `shared`: the experts of a block's set, at most the target's experts per token. |
| `moe_shared_row_weights` | first draft rows weigh most | `shared`: the weight of each block row in the block's expert score, the pending token's row first. |
| `moe_shared_reserved` | `[]` | `shared`: `[row, count]` pairs. The block's set holds the `count` best experts of each `row`; an earlier pair has priority. |
| `moe_shared_weight_power` | `1.0` | `shared`: each row weights the experts of the set by its router probability to this power. |
| `block_size` | unset | Rows of the draft blocks that the adapter was trained on. When it is set, `num_speculative_tokens` must be below it. |

Other keys are ignored with a warning. A key that is close to one of the keys
above gets a warning that it looks like a typo of that key. The settings of
the Nemotron-3.5-Lightning adapter:

```json
{
  "mask_token_id": 18,
  "carry_top_k": 8,
  "moe_routing": "shared",
  "moe_shared_reserved": [[1, 2], [0, 2], [2, 1], [3, 1]],
  "moe_shared_weight_power": 0.8
}
```
