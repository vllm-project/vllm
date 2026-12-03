# TreeFlash

TreeFlash extends [LiLiCorr](lilicorr.md) drafting from a chain to a tree. In
each decode step the drafter runs once and a small tree head turns its per-slot
candidates into a tree: the pending token plus one node per draft token, the
same target rows as a chain of `num_speculative_tokens` tokens (8 rows for a
head of depth 7, as below). The target model scores the whole tree in one
forward pass, and the deepest root path that matches the target's own draws is
accepted. Sibling nodes cover alternative continuations, so more tokens are
accepted per step from the same number of target rows.

The [SoloSpec](solospec.md#tree-head) drafter can use the tree head too.

TreeFlash is opt-in; the default stays the chain. It is implemented for one
model family, Nemotron-H on NVIDIA GPUs with compute capability 10.x or 12.x
(GB10): see [Requirements](#requirements) and [Limitations](#limitations).

## Usage

Set `tree_head` in `--speculative-config` to the tree-head checkpoint trained
for the target and drafter pair.

```bash
vllm serve /path/to/nemotron-3.5-super-nvfp4 \
    --trust-remote-code --language-model-only --max-num-seqs 1 \
    --attention-backend FLASHINFER --kv-cache-dtype fp8 \
    --mamba-backend flashinfer \
    --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 \
    --speculative-config '{"method": "dflash", "model": "/path/to/lilicorr",
      "num_speculative_tokens": 7, "attention_backend": "TRITON_ATTN",
      "tree_head": "/path/to/tree_head.pt"}'
```

`--max-num-seqs 1`, an fp8 KV cache and `--mamba-backend flashinfer` are
[required](#requirements). `--attention-backend FLASHINFER` and the two Mamba
cache dtypes spell out what a bfloat16 Nemotron-H model uses when they are left
unset. `--language-model-only` and the drafter's `attention_backend` are the
setup TreeFlash was validated with.

Without `tree_head` the same command serves the LiLiCorr chain and no TreeFlash
module is imported. `num_speculative_tokens` is the depth of the tree head, and
`tree_hedge_weight` (default 0.5) the weight of its hedge in training.

## How a step works

Speculative decoding rests on three facts: the drafter guesses, the target
checks every guess in one forward pass, and the caches must end the step as if
only the confirmed tokens had been fed. A tree changes one thing: a guess
continues its parent, not the row before it. So one extra piece of data, the
parent of each of the 8 rows, has to reach the three places where "the row
before" was assumed: the target's recurrent and attention layers, the acceptance
walk, and the commit.

```mermaid
flowchart TD
  subgraph PROPOSE["after sampling: TreeFlashSpeculator.propose (drafter CUDA graph)"]
    D["LiLiCorr drafter: 7 mask slots"] --> K["TreeHead: the 20 best tokens of each slot"]
    K --> H["TreeHeadNetwork: score every candidate under every parent"]
    H --> B["TreeHead: tree builder, root + 7 best nodes"]
    B -->|parent of the 8 nodes| T[("TreeState<br/>owned by TreeVerifyState,<br/>an add-on of the model state")]
    B -->|7 draft tokens, node order| R["runner: next step's 8 rows"]
  end
  subgraph VERIFY["next step: target forward (one FULL CUDA graph)"]
    R --> F["8 rows at positions P .. P+7"]
    T -. plan tables .-> M["TreeMambaMixer2:<br/>each node continues its parent's state"]
    T -. ancestors .-> A["TreeVerifyFlashInferImpl:<br/>each node attends to the context and its ancestors"]
    F --> M --> L["logits of the 8 nodes"]
    F --> A --> L
    L --> S["TreeAcceptor: sample-and-match along the tree"]
    T -. tree .-> S
    S -->|accepted path| T
    S --> O["emitted tokens"]
    T -. accepted path .-> C["KeyValueCommit, MambaCommit:<br/>caches of the accepted path, in prefix order"]
  end
```

The proposal, the acceptance and the commit live in
`vllm/v1/worker/gpu/spec_decode/treeflash/`; the tree layers, their kernels and
the head network are model code and live in `vllm/models/nemotron_h/nvidia/`.
The runtime side verifies trees for a Mamba2-hybrid target whose paged key/value
cache holds no positional encoding. The proposal side is specific to the
LiLiCorr drafter, whose own correlator head is not used.

### Tree verification

A node must see exactly its root path. MoE and all other layers are row-wise and
unchanged.

- **Mamba.** The causal convolution and the selective state update run over the
  8 nodes in index order. A node takes its convolution window and its recurrent
  state from its parent; which node reads what, and where each node's state is
  stored, is a small plan that `TreeState` derives from `parent` once per step.
- **Attention.** The stock FlashInfer decode kernel reads the committed context
  once for all 8 rows, as a chain step does. What that call leaves out for a
  row lies within 15 keys: the last 7 context tokens and the 8 tree tokens. One
  small kernel adds the context tokens the call left out and the nodes on the
  row's root path, and merges the two parts by their log-sum-exp.

**Cost and context length.** Nothing a tree step adds to a chain step depends
on the context length: attention reads the committed context with the one stock
decode call that a chain step also makes, and the tree adds a fixed window of
15 keys per row. Once per request, when its prompt has been processed, the tree
head counts the token pairs of the prompt (one sort of the prompt tokens).

**Not bitwise equal to a chain step.** A tree step computes the same function as
a chain step on each root path, not the same bits. The stock call and the
15-key window split the keys of a row differently, so the attention outputs of
a tree row and of the chain row on the same path differ by a few percent of a
head vector. That is the level at which the stock fp8 kernel's own rows differ
from exact (float64) attention, and the tree row is no farther from exact
attention than the chain row. The unit tests hold the Mamba layers to the chain
within bfloat16 rounding; on live servers, against the stock kernels on the
same inputs, an output row differed by at most 6.2e-3 (relative L2) and a
stored state by at most 2.8e-3. On compute capability 12.x the XQA decode
kernel reads the committed context and the tree in one call, with the tree's
root paths as its row mask: a chain-shaped tree is the chain step bit for bit,
and a tree row differs from the chain row on its path only where XQA sums the
keys in another order (at most 2.2e-3 relative rms in the unit tests).
Sampling is exact (see
[Sample-and-match](#sample-and-match)). On MMLU (7,021 test questions,
reasoning enabled, at most 8,192 new tokens, temperature 1.0, top-p 0.95;
Nemotron 3.5 Super NVFP4 on GB300) TreeFlash answers 86.83 % of the questions
correctly and the chain 86.81 %, one question apart: +0.01 points (95 % paired
interval -0.48 to +0.53).

### Sample-and-match

For every node the target draws its next token with its own sampler, keyed by
the request seed and the node's position on its root path. A draft node is
accepted when its token equals the draw at its parent and its parent is
accepted; the step emits the tokens of the deepest accepted path followed by the
draw at its last node. Every emitted token is the target's own draw, whatever
the drafts were. A request without a `seed` is served the same way, with the
seed vLLM draws for it; a server without speculation can sample such a request
with FlashInfer's fused sampler when it sets `top_k` or `top_p`, which draws
from the same distribution with other noise.

### Commit

The tree forward writes only the stock caches. After acceptance the key/value
rows, Mamba states and convolution columns of the accepted path are moved to
prefix order, so the next step starts from the caches a chain step leaves.

## Requirements

The server checks the following at start-up and stops with an error that names
what is not met; where one of vLLM's own checks fails first, the message is
vLLM's. The checks run at several points of start-up, so fixing one error can
reveal the next. Model Runner V2 is required: vLLM refuses a LiLiCorr drafter
on Model Runner V1.

- `"method": "dflash"` with a LiLiCorr draft model, or `"method": "solospec"`;
  `num_speculative_tokens` equal to the depth of the tree head and at most 30,
  greedy draft sampling and standard rejection sampling (both defaults), no
  adaptive verification and no
  `num_speculative_tokens_per_batch_size`.
- A Nemotron-H target whose model dtype is bfloat16, on a GPU with compute
  capability 10.x or 12.x, and `--max-num-seqs 1`.
- The FlashInfer attention backend with an fp8 KV cache on every attention
  layer (`--kv-cache-dtype fp8`, or `auto` where it resolves to fp8, as it does
  for Nemotron 3.5 Super NVFP4); on compute capability 10.x quantized queries,
  which select the trtllm-gen decode kernel (the default), on 12.x the XQA
  decode kernel (the default there); no sliding-window attention and no fused
  attention output quantization. On 12.x a block has 99 KB of shared memory,
  which bounds the tree of Nemotron 3.5 Super's Mamba2 layers to 21 nodes.
- `--mamba-backend flashinfer` with `--mamba-ssu-algorithm auto` (the default),
  a bfloat16 Mamba conv state, a bfloat16 or float32 SSM state and no Mamba
  cache stochastic rounding. ReplaySSM (`--use-replayssm`) only with
  `"method": "solospec"` (see [SoloSpec](solospec.md#tree-head)).
- Tensor, pipeline, data and context parallel sizes of 1.
- Full CUDA graphs for decode steps: `cudagraph_mode` `FULL_AND_PIECEWISE` (the
  default) or `FULL_DECODE_ONLY`, with the attention ops among
  `compilation_config.splitting_ops` (the default). `--enforce-eager` and the
  modes `NONE` and `PIECEWISE` are refused; vLLM turns `FULL` into
  `FULL_AND_PIECEWISE` for a Mamba model.
- No custom logits processors (`--logits-processors` or an installed plugin),
  no `--return-sampling-mask`, no `--enable-return-routed-experts`, no KV
  connector (`--kv-transfer-config`, `--kv-offloading-size`) and no
  `--watermark-config`.
- An existing tree-head checkpoint that fits the target and the drafter; see
  [Checkpoint requirements](#checkpoint-requirements).
- CuTe DSL (`nvidia-cutlass-dsl`) and FlashInfer, which vLLM's CUDA requirements
  install; without them the import of the tree layers fails.

## Limitations

- One request in flight; further requests wait in the queue.
- One model family and one attention backend. The tree layers are written for
  Nemotron-H's Mamba2 and for FlashInfer's trtllm-gen and XQA decode; other
  models need their own tree layers. Only Nemotron 3.5 Super has been
  validated: another Nemotron-H model must also have the layer sizes the tree
  kernels are written for, and the kernels raise an error for other sizes when
  they are compiled.
- Requests that set `presence_penalty`, `frequency_penalty`,
  `repetition_penalty`, `bad_words`, `min_tokens`, `allowed_token_ids`,
  `logprobs`, `prompt_logprobs`, `logprob_token_ids`,
  `prompt_logprob_token_ids`, `structured_outputs` or `thinking_token_budget`
  are rejected with a validation error (HTTP 400), in addition to `min_p` and
  `logit_bias`, which every speculative method rejects. The four logprob
  parameters are accepted when `max_tokens` is 1. `temperature`, `top_p`,
  `top_k` and `seed` are served.
    - `response_format` and tool calls that vLLM constrains with a grammar (a
      forced `tool_choice`, strict tools, `parallel_tool_calls: false`) are
      structured outputs and are rejected.
    - Server-side defaults count: if the server's generation config sets a
      penalty, send the neutral value with each request.
- Steps that are not a decode step of all tree rows, such as prompt chunks and
  a step that the model's context limit cuts short, run the chain forward;
  drafts from the tree head are then matched as a chain, still by
  sample-and-match.
- Not validated: GPUs other than GB300 (compute capability 10.3), LoRA
  adapters, multimodal inputs, and a server with prefix caching disabled
  (`--no-enable-prefix-caching`).

## Checkpoint requirements

`tree_head` is a local file written by `torch.save`: a dict whose `state` entry
holds the head's tensors by name, read with `weights_only=True`. Start-up fails
with an error that names the tensors in question unless `state` holds exactly
the head's tensors, in shapes that fit `num_speculative_tokens` draft rows, 20
candidates per row, the target's token embedding width and the drafter's
hidden width; a head too large for the shared memory of the head kernel is
refused as well. Tensor dtypes are converted, not checked. The head's constants
are those of `vllm/models/nemotron_h/nvidia/tree_head.py`, whatever the head
was trained with.

## Start-up

TreeFlash adds no compiled extension. Its CuTe DSL kernels are compiled while
the server starts; its Triton kernels compile at their first launch, as the
stock runner's do. `--mamba-backend flashinfer` builds a FlashInfer JIT module
the first time it is used on a host, with or without TreeFlash, so that start
needs FlashInfer's JIT tool chain or a cache that already holds the module.
With the tree head, loading Nemotron 3.5 Super NVFP4 takes 0.31 GiB more GPU
memory than without it (68.57 against 68.26 GiB).
