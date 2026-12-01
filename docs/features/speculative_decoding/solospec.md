# SoloSpec

SoloSpec drafts with the target model itself. A LoRA adapter turns the target
into a block drafter: one forward pass over the pending token and
`num_speculative_tokens` draft positions proposes all draft tokens at once. The
unchanged target model then verifies them, so the output distribution is the
target's own.

The draft pass runs the target's own layers with the adapter applied. It reads
the target's KV cache and recurrent state without changing what verification
committed. No draft model is needed.

## Usage

SoloSpec needs an adapter folder made for the exact target model. The folder
holds the adapter and the settings it was trained with, such as the id of the
mask token (see [Adapter folder](#adapter-folder)).

```bash
vllm serve /path/to/target \
    --speculative-config '{
      "method": "solospec",
      "num_speculative_tokens": 7,
      "speculator_options": {
        "adapter_path": "/path/to/solospec-adapter"
      }
    }'
```

- Set `num_speculative_tokens` to the adapter's trained block size minus one.
- The adapter is a PEFT LoRA adapter on the target's linear layers. SoloSpec
  applies it during the draft pass only, so `--enable-lora` is not needed.
- In the draft pass an adapted layer computes its own product, with its own
  weight in its own format, and adds the adapter's low-rank product
  (x Aᵀ) Bᵀ. No copy of a target weight is made: the adapter's factors, in the
  model dtype, are the only weights that SoloSpec adds (`2 × rank × (inputs +
  outputs)` bytes for each adapted BF16 layer).

### Options

| Option | Default | Description |
| --- | --- | --- |
| `adapter_path` | required | Adapter folder that makes the target a block drafter. |
| `mask_token_id` | from the adapter folder | Token that fills draft positions without a carried distribution. |
| `carry_top_k` | `8` | Each draft position starts from the verifier's top-k prediction for it, when the last verification scored that position. The carry reads the logits that the sampler computed for those positions. Where a grammar bitmask or masked token ids change them, or sampling is batch-sharded, the speculator computes the logits of one verifier row for each draft position again, scored or not, so that no step waits for the acceptance counts. `0` drafts from mask tokens only. |
| `carry_last_verify_row` | `true` | Whether the carry also seeds the draft position that the last verify row predicts. `false` leaves that position a mask token. Use `false` for drafters that were trained without carrying that row. No effect when `carry_top_k` is `0`. |
| `moe_routing` | `per_token` | How the draft pass selects MoE experts. `per_token` keeps the target's rule. `shared` gives the rows of one draft block the same set of experts, which makes the draft pass cheaper. |
| `moe_top_k` | the target's | Experts for each token, or for each block with `shared`, in the draft pass. |
| `moe_shared_row_weights` | first draft rows weigh most | `shared`: the weight of each block row in the block's expert score, the pending token's row first. |
| `moe_shared_reserved` | `[]` | `shared`: `[row, count]` pairs. The block's set holds the `count` best experts of each `row`; an earlier pair has priority. |
| `moe_shared_weight_power` | `1.0` | `shared`: each row weights the experts of the set by its router probability to this power. |
| `skip_layers` | `[]` | Module names of decoder blocks that the draft pass skips, for an adapter trained without them. Only for targets with a draft forward of their own in their model folder (Nemotron-H: `model.layers.<index>`). |

`draft_sample_method` selects greedy (default) or probabilistic proposals, as
for other draft-model methods.

### Adapter folder

A new target needs files only. The adapter folder holds:

- The adapter: a PEFT LoRA adapter (`adapter_config.json`,
  `adapter_model.safetensors`).
- `solospec_config.json` with the options above that the adapter was trained
  or tuned with:

```json
{
  "mask_token_id": 18,
  "moe_routing": "shared",
  "moe_shared_reserved": [[1, 2], [0, 2], [2, 1], [3, 1]],
  "moe_shared_weight_power": 0.8
}
```

Options in `speculator_options` have priority over the file. Module names in
the folder (adapter, `skip_layers`) are those of the target's language
model.

### Fused draft kernels

For some layer shapes, the draft forward of a Nemotron-H target
(`vllm/models/nemotron_h/nvidia/`) runs two layer types in CUDA kernels made
for a draft block. vLLM builds them for SM100-family GPUs (CUDA 13 or later).
When a kernel does not apply, the layers run their own path and the log names
the reason.

- MoE layers with `"moe_routing": "shared"`: one launch for the up projections
  and one for the down projections of the block's routed experts and the
  shared expert, in place of separate routed and shared passes. Conditions:
  NVFP4 experts on the Marlin kernel, 6 experts for each block, hidden size
  2688, routed width 1856, one shared expert of width 3712, ReLU² without a
  gate projection, BF16 activations, blocks of at most 16 rows. When the target
  uses another kernel for the shared expert, the draft pass keeps a copy of
  that expert's weights in the Marlin layout (about 11 MB for each layer).
- Mamba2 mixers: the convolution, the scan and the gated norm in one launch.
  Conditions: 64 or 128 heads of 64 channels, state size 128, 8 groups,
  convolution width 4, blocks of 8, 12 or 16 rows (`num_speculative_tokens` 7,
  11 or 15), and an FP32 scan state (`--mamba-ssm-cache-dtype float32`, which
  vLLM sets for Nemotron-H models). With `--use-replayssm`, the draft pass
  gives the kernel a slot with the committed scan state.

These are the shapes of Nemotron-3.5-Lightning (the MoE kernels and the Mamba
kernel) and of Nemotron-3.5-Super (the Mamba kernel), and the kernels need an
SM100 family GPU. They read the target's weights, so a layer keeps its own path
when the adapter changes its shared expert or its convolution. The kernels sum in FP32 where the layers' own kernels round to
BF16 between their steps, so drafts can differ in their last bits. Verification
runs the target's own kernels.

### Tree head

With `tree_head` in `--speculative-config`, the tree head of
[TreeFlash](treeflash.md) arranges the drafts of a block as a tree: the pending
token is the root, and each draft token is the child of an earlier node. The
head reads the draft rows' hidden states and logits and the target's token
embedding. The target verifies the tree in one forward pass and accepts drafts
by sample-and-match.

```bash
vllm serve /path/to/nemotron-3.5-super-nvfp4 \
    --max-num-seqs 1 --no-enable-prefix-caching \
    --kv-cache-dtype fp8 --mamba-backend flashinfer \
    --speculative-config '{"method": "solospec", "num_speculative_tokens": 11,
      "speculator_options": {"adapter_path": "/path/to/solospec-adapter"},
      "tree_head": "/path/to/tree_head.pt", "tree_hedge_weight": 0.7}'
```

- The server must meet the [TreeFlash requirements](treeflash.md#requirements),
  with `"method": "solospec"` in place of the LiLiCorr draft model.
  `num_speculative_tokens` is the depth of the tree head, and
  `tree_hedge_weight` the weight of its hedge in training.
- The draft block runs the target's tree layers as stock layers.
- With `--use-replayssm`, the tree verify reads the committed SSM state from
  the slot that the draft pass fills, stores no state and appends the rows of
  all nodes to the ring; the commit moves the rows of the accepted path to
  where a chain step leaves them. A step that no draft pass came before (the
  last prompt token, run as a decode) first fills that slot.
- After a tree step, the carry reads the verified rows of the first-child chain
  below the node where acceptance stopped. The rows after that node in node
  order can be on other branches.

With `"tree_head": "headless"`, a drafter without a trained tree head still
drafts a tree, of any `num_speculative_tokens`. Each draft row offers its 6
best candidates: on a request sampled at temperature 1.0, a hedge picks them
from the row's top 20 with the target sampler's own noise, and on any other
request they are the row's most probable tokens. The bigram and next-token
tables of the request add Markov deltas to the candidates' log-probabilities,
and the best-first builder of the tree head builds the tree.
`tree_hedge_weight` is not read.

## Scope

SoloSpec supports text-only targets whose attention backend supports non-causal
attention. Hybrid targets are supported when their recurrent layers can run a
pass without storing state. These layers can:

- Mamba2 layers.
- Qwen gated delta net layers, as in Qwen3.5 models, on GPUs. In the draft
  pass they run their Triton kernels and not the fused CUDA decode kernel,
  which always stores state.

With FlashInfer ReplaySSM (`--use-replayssm --mamba-backend flashinfer`), a
Mamba2 layer holds its committed state as a checkpoint plus a ring of the
inputs accepted since, and each verification pass appends to the ring. The
draft pass must not, so with SoloSpec each request gets one more SSM state
slot. Before each draft pass, one FlashInfer launch writes the committed state
of every Mamba2 layer into that slot, and the draft pass reads it there. The
checkpoint, the ring and its trackers stay as they are. The extra slot costs
one SSM state for each request and layer.

The draft pass is a forward of the target model, so it always runs in a full
CUDA graph. SoloSpec refuses to start when CUDA graphs are on and the decode
mode is not `FULL`, or when the attention backend cannot capture the draft
block. For a target that vLLM compiles with `torch.compile`, the draft pass has
its own compiled graph: it feeds embeddings where the target was compiled for
token ids, and the adapted layers add the adapter's product. A target that runs
eagerly, such as Qwen3.5 on NVIDIA GPUs, drafts eagerly.

The speculator sets up the draft behavior of the target's layers once, at load
time: an adapted linear layer gets a quant method that adds the adapter's
product, and a MoE layer with draft routing gets a router that applies it.
Both act only inside a draft pass, which the speculator marks in the forward
context. No pass changes the layers, and the draft pass reads the layers' own
weights. A target can also bring a draft forward of its own in
its model folder, selected per target type; Nemotron-H has one
(`vllm/models/nemotron_h/`), which leaves out the skipped blocks.

It also refuses to start with:

- Prefix caching on a hybrid target (use `--no-enable-prefix-caching`): it
  stores recurrent state by position during the forward pass, and the draft
  block must leave the committed state as it is.
- ReplaySSM on the Triton Mamba backend, which has no kernel that writes the
  committed state to another slot, or ReplaySSM with gated delta net layers.
- Request LoRA adapters (`--enable-lora`): the draft adapter is trained for the
  unchanged target.
- Tensor, pipeline, data or decode-context parallelism: the adapter is applied
  to whole layers on one device.
- Expert load balancing: it would register the target's experts twice.
- Adaptive verification and local argmax reduction: both read the draft logits
  in ways that cannot exclude the mask token.
- KV transfer connectors: the draft block writes temporary KV into the target's
  cache.

With draft routing, vLLM builds the MoE layers that the draft pass routes with
kernels that take the selected experts as an input. A layer whose router the
draft rule cannot follow keeps the kernel it would have had. If the target's
default kernel selects the experts itself, the verification pass then runs on
another kernel: on Nemotron-3.5-Super NVFP4 at batch 1 that kernel verifies a
block 0.38 ms faster, and other batch sizes are not measured. Some of those kernels take a fixed number of experts for each token
from the model's config. If such a kernel skips the slots of expert -1 (the
FlashInfer TRT-LLM NVFP4 kernel does), `shared` fills the slots past its set
with -1; otherwise that layer drafts with the target's routing. `shared` follows
the scores of the layer's own router: sigmoid scores with a score bias, or
softmax scores. For another router SoloSpec logs a warning, and that layer
drafts with the target's routing. The verification pass always uses the
target's routing.
