# LiteTree

LiteTree extends [LiLiCorr](lilicorr.md) drafting from a chain to a tree. In
each decode step the drafter runs once and a small tree head turns its per-slot
candidates into an 8-node tree: the pending token plus 7 draft tokens, the same
8 target rows as a 7-token chain. The target model scores the whole tree in one
forward pass, and the root path whose tokens are the ones the target
itself sampled is accepted. Sibling nodes cover alternative continuations, so
more tokens are accepted per step from the same number of target rows.

LiteTree is used when the LiLiCorr drafter checkpoint ships a tree head; a
drafter checkpoint without one serves the chain. It is implemented for one
model family and platform, Nemotron-H on NVIDIA GPUs with compute capability
10.x or 12.x: see [Requirements](#requirements) and [Limitations](#limitations).

## Usage

The tree head ships with the LiLiCorr drafter: vLLM serves the tree when the
drafter checkpoint declares a tree head in its `config.json`, and
`--speculative-config` has no LiteTree option. The command line is the
LiLiCorr one, with a drafter checkpoint that ships a tree head trained for the
target and drafter pair.

```bash
VLLM_USE_RUST_FRONTEND=0 vllm serve /path/to/nemotron-3.5-super-nvfp4 \
    --trust-remote-code --language-model-only --max-num-seqs 1 \
    --attention-backend FLASHINFER --kv-cache-dtype fp8 \
    --mamba-backend flashinfer \
    --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 \
    --speculative-config '{"method": "dflash",
      "model": "/path/to/lilicorr-with-tree-head",
      "num_speculative_tokens": 7, "attention_backend": "TRITON_ATTN"}'
```

`--max-num-seqs 1`, an fp8 KV cache and `--mamba-backend flashinfer` are
[required](#requirements). `--attention-backend FLASHINFER` and the two Mamba
cache dtypes spell out what a bfloat16 Nemotron-H model uses when they are left
unset. `--language-model-only` and the drafter's `attention_backend` are the
setup LiteTree was validated with. `VLLM_USE_RUST_FRONTEND=0` selects the
Python frontend, which rejects the requests that tree verification does not
support; see [Limitations](#limitations).

The drafter checkpoint declares the tree head with `litetree_*` entries in
the `dflash_config` of its `config.json`, beside the drafter's own entries
(left out below), and holds the head's weights in
`tree_head/model.safetensors`; see
[Checkpoint requirements](#checkpoint-requirements).

```json
{
  "dflash_config": {
    "litetree_enabled": true,
    "litetree_num_drafts": 7,
    "litetree_num_candidates": 20,
    "litetree_bigram_entries_per_token": 8,
    "litetree_nucleus_top_p": 0.95,
    "litetree_sampled_token_weight": 0.5
  }
}
```

A drafter checkpoint that declares a tree head always serves the tree: there
is no switch on the server, and a server outside the
[requirements](#requirements) stops at start-up with an error instead of
serving the chain. To serve the LiLiCorr chain, use a drafter checkpoint
without a tree head; neither the LiteTree modules nor the tree layers, the
tree state and the commit described below are then imported.

## How a step works

Speculative decoding rests on three facts: the drafter guesses, the target
checks every guess in one forward pass, and the caches must end the step as if
only the confirmed tokens had been fed. A tree changes one thing: a guess
continues its parent, not the row before it. So one extra piece of data, the
parent of each verify row, has to reach the three places where "the row
before" was assumed: the target's recurrent and attention layers, the
acceptance, and the commit.

vLLM carries that data and does the acceptance for every speculator that
drafts trees (see
[Custom Speculators](README.md#custom-speculators-experimental)). The config
of such a speculator sets `drafts_trees`, and the speculator owns a table of
parents, `spec_tree_parents`. In each step the runner gathers the table into
the batch and places every verify row at its depth in the tree, vLLM's tree
sampler, `TreeRejectionSampler`, accepts along it, and the runner then calls
the speculator's `commit_spec_tree`. LiteTree supplies the rest: the tree,
the tree layers with their kernels, and the commit of the accepted path in
that hook.

```mermaid
flowchart TD
  subgraph PROPOSE["after sampling: LiteTreeSpeculator.propose (drafter CUDA graph)"]
    D["LiLiCorr drafter: 7 mask slots"] --> K["TreeHead: the 20 best tokens of each slot"]
    K --> H["TreeHeadNetwork: score every candidate under every parent"]
    H --> B["TreeHead: tree builder, root + 7 best nodes"]
    B -->|parent of the 8 nodes| Q[("spec_tree_parents<br/>of the speculator")]
    B -->|7 draft tokens, node order| R["runner: next step's 8 rows"]
  end
  subgraph VERIFY["next step: target forward (one FULL CUDA graph)"]
    R --> F["8 rows, each at position P + its depth"]
    T[("TreeState<br/>of the model state,<br/>a TreeVerifyMixin")]
    Q -. parents of the step .-> T
    T -. index tables .-> M["TreeMambaMixer2:<br/>each node continues its parent's state"]
    T -. ancestors .-> A["TreeVerifyFlashInferImpl:<br/>each node attends to the context and its ancestors"]
    F --> M --> L["logits of the 8 nodes"]
    F --> A --> L
    L --> S["TreeRejectionSampler of vLLM:<br/>sample-and-match along the parents"]
    Q -. parents of the step .-> S
    S -->|accepted path| T
    S --> O["emitted tokens"]
    T -. accepted path .-> C["KeyValueCommit, MambaCommit:<br/>caches of the accepted path, in prefix order"]
  end
```

The tree head's runtime and the speculator live in
`vllm/v1/worker/gpu/spec_decode/litetree/`. The tree state, the commit and
the model-state mixin are not specific to LiteTree: they live in
`vllm/v1/worker/gpu/spec_decode/tree_utils/`. The acceptance is vLLM's own,
in `vllm/v1/worker/gpu/spec_decode/tree_rejection_sampler.py`. The tree
layers, their kernels and the head network are model code and live in
`vllm/models/nemotron_h/nvidia/`. `tree_utils/` verifies trees for a
Mamba2-hybrid target whose paged key/value cache holds no positional encoding.
The proposal side is specific to the LiLiCorr drafter, whose own correlator
head is not used.

### Tree verification

A node must see exactly its root path. MoE and all other layers are row-wise and
unchanged.

- **Mamba.** The causal convolution and the selective state update run over the
  nodes in index order. A node takes its convolution window and its recurrent
  state from its parent; which node reads what, and where each node's state is
  stored, is a small set of index tables that `TreeState` derives from `parent`
  once per step. With FlashInfer ReplaySSM (`--use-replayssm`) the state
  update runs in FlashInfer's `checkpointing_ssu` with the tree's ancestor
  mask.
- **Attention.** The stock FlashInfer decode kernel reads the committed context
  once for all rows, as a chain step does. With N rows, what that call leaves
  out for a row lies within 2N - 1 keys: the last N - 1 context tokens and the
  N tree tokens (15 keys for the 8 rows of LiteTree). One small kernel adds
  the context tokens the call left out and the nodes on the row's root path,
  and merges the two parts by their log-sum-exp.

**Cost and context length.** Nothing a tree step adds to a chain step depends
on the context length: attention reads the committed context with the one stock
decode call that a chain step also makes, and the tree adds a fixed window of
2N - 1 keys per row (15 for LiteTree). Once per request, when its prompt has
been processed, the tree head counts the token pairs of the prompt (one sort of
the prompt tokens).

**Not bitwise equal to a chain step.** A tree step computes the same function as
a chain step on each root path, not the same bits. The stock call and the
15-key window split the keys of a row differently, so the attention outputs of
a tree row and of the chain row on the same path differ by a few percent of a
head vector. That is the level at which the stock fp8 kernel's own rows differ
from exact (float64) attention, and the tree row is no farther from exact
attention than the chain row. The unit tests hold the Mamba layers to the chain
within bfloat16 rounding; on live servers, against the stock kernels on the
same inputs, an output row differed by at most 6.2e-3 (relative L2) and a
stored state by at most 2.8e-3. Sampling is exact (see
[Sample-and-match](#sample-and-match)). On MMLU (7,021 test questions,
reasoning enabled, at most 8,192 new tokens, temperature 1.0, top-p 0.95;
Nemotron 3.5 Super NVFP4 on GB300) LiteTree answers 86.83 % of the questions
correctly and the chain 86.81 %, one question apart: +0.01 points (95 % paired
interval -0.48 to +0.53).

### Sample-and-match

vLLM's tree sampler, `TreeRejectionSampler`, does the acceptance, the same for
every speculator that drafts trees (see
[Custom Speculators](README.md#custom-speculators-experimental)). For every
node the target samples its next token, the node's target token, with the
server's sampler, at the node's position on its root path. From the root, the
child whose token equals the target token of its parent is accepted, down to a
node without such a child; the step emits the draft tokens of that path
followed by the target token of its last node. Every emitted token is one the
target itself sampled, whatever the drafts were.

For a request that samples at temperature 1.0, the tree head gives weight
(`litetree_sampled_token_weight`) to the token it predicts the target's
sampler will pick: it computes the noise that sampler keys by the seed of the
request and the position, with the seed vLLM draws for a request without a
`seed`. At another temperature the head makes no such prediction. vLLM can
sample a request without a `seed` that sets `top_k` or `top_p` with
FlashInfer's fused top-k / top-p sampler, which draws with noise of its own.
A LiteTree server does not use that sampler, which the model state turns off
at start-up: the target always draws with the keyed noise, so the prediction
applies with or without a `seed`. The emitted tokens are exactly the target's
own sampling.

### Commit

The tree forward writes only the stock caches. After the acceptance, and
before it post-processes the target's state (which saves it for prefix
caching, for example), vLLM calls the speculator's `commit_spec_tree`.
LiteTree commits there: the key/value rows, Mamba states and convolution
columns of the accepted path are moved to prefix order, so that
post-processing and the next step start from the caches a chain step leaves.
The accepted rows are the ones the tree sampler leaves in
`InputBatch.spec_tree_path`.
With ReplaySSM, LiteTree moves the accepted ring rows instead of the Mamba
states and advances the ring trackers as a chain step does.

## Requirements

The server checks the following at start-up and stops with an error that names
what is not met; where one of vLLM's own checks fails first, the message is
vLLM's. The checks run at several points of start-up, so fixing one error can
reveal the next.

- `"method": "dflash"`, `"num_speculative_tokens"` equal to the drafter
  checkpoint's `litetree_num_drafts` (the draft rows the tree head is trained
  for), greedy draft sampling and standard rejection sampling (both defaults),
  no adaptive verification, no `num_speculative_tokens_per_batch_size`, no
  `prefill_context_kv_only`, no `prefill_skip_draft_verification`, and a
  drafter checkpoint without `sample_from_anchor: true` (the tree head reads
  the fill-in query layout). `draft_temperature_scale` is refused: the tree
  head drafts at the temperature of the request.
- A Nemotron-H target whose model dtype is bfloat16, on a GPU with compute
  capability 10.x or 12.x, and `--max-num-seqs 1`.
- The FlashInfer attention backend with an fp8 KV cache on every attention
  layer (`--kv-cache-dtype fp8`, or `auto` where it resolves to fp8, as it does
  for Nemotron 3.5 Super NVFP4). Use trtllm-gen with quantized queries on
  10.x or XQA on 12.x. Neither path supports CAKE, sliding-window attention
  or fused attention output quantization.
- `--mamba-backend flashinfer` with `--mamba-ssu-algorithm auto` (the default)
  and bfloat16 convolution state. Use `--use-replayssm` on 12.x. ReplaySSM
  supports bfloat16 or int8 SSM state (`--mamba-ssm-cache-dtype int8`).
  Only int8 ReplaySSM supports stochastic rounding. ReplaySSM needs a
  FlashInfer whose `checkpointing_ssu` takes `tree_mask`.
- Tensor, pipeline, data and context parallel sizes of 1.
- Full CUDA graphs for decode steps: `cudagraph_mode` `FULL_AND_PIECEWISE` (the
  default) or `FULL_DECODE_ONLY`, with the attention ops among
  `compilation_config.splitting_ops` (the default). `--enforce-eager` and the
  modes `NONE` and `PIECEWISE` are refused; vLLM turns `FULL` into
  `FULL_AND_PIECEWISE` for a Mamba model.
- No custom logits processors (`--logits-processors` or an installed plugin),
  no `--return-sampling-mask`, no auxiliary outputs
  (`--enable-return-routed-experts`, or hidden states with
  `--aux-output-config`), no KV connector (`--kv-transfer-config`,
  `--kv-offloading-size`), no `--watermark-config`, no trace replay
  (`--enable-trace-replay`), no batch-sharded sampling
  (`--enable-batch-sharded-sampling`) and no microbatching (`--enable-dbo`,
  or a `--ubatch-size` above 1).
- A tree head in the drafter checkpoint that fits the target and the drafter;
  see [Checkpoint requirements](#checkpoint-requirements).
- CuTe DSL (`nvidia-cutlass-dsl`) and FlashInfer, which vLLM's CUDA requirements
  install; without them the import of the tree layers fails.

vLLM makes part of these checks itself, for every speculator that drafts trees
(see [Custom Speculators](README.md#custom-speculators-experimental)): it
refuses to start with watermarking, adaptive verification, a rejection
sampling method other than `standard`, trace replay, sampling masks,
batch-sharded sampling, microbatching, pipeline or prefill context
parallelism, custom logits processors, a model-specific sampler, or a target
attention backend that does not verify trees; the backends of LiteTree's tree
layers do. LiteTree makes the other checks of the list.

## Limitations

- One request in flight; further requests wait in the queue.
- One model family and one attention path. The tree layers are written for
  Nemotron-H's Mamba2 and for FlashInfer's trtllm-gen decode; other models need
  their own tree layers. Only Nemotron 3.5 Super has been validated: another
  Nemotron-H model must also have the layer sizes the tree kernels are written
  for, and the kernels raise an error for other sizes when they are compiled.
- A tree has `num_speculative_tokens + 1` nodes. The tree tables hold 2 to 31
  nodes (one bit per node in a signed 32-bit mask), and start-up fails for a
  number outside that range or for a tree whose kernels need more shared
  memory per thread block than the GPU has. With `--use-replayssm` a tree has
  at most 16 nodes, FlashInfer ReplaySSM's largest window.
- Requests that set `logprobs`, `logprob_token_ids`, `repetition_penalty`,
  `frequency_penalty`, `presence_penalty`, `bad_words`,
  `thinking_token_budget` or `structured_outputs` are rejected with a
  validation error (HTTP 400). This is vLLM's validation for every speculator
  that drafts trees (see
  [Custom Speculators](README.md#custom-speculators-experimental)), and the
  Python frontend makes it. The Rust frontend, which `vllm serve` selects
  when it can serve the configuration, does not: serve LiteTree with
  `VLLM_USE_RUST_FRONTEND=0` (see
  [Frontend selection](../../serving/online_serving/openai_compatible_server.md#frontend-selection)).
  The logprob parameters are rejected for a request with `max_tokens` 1 as
  well, so what sends such requests is not served: beam search
  (`use_beam_search`, `LLM.beam_search`) and the Generative Scoring API
  (`/generative_scoring`) fail with that error, as would the Decisions APIs
  (`/v1/decisions`, `/v1/systemone`), which vLLM does not offer for
  Nemotron-H.
  `trace_decode_token_ids` is rejected as well, as on any server that runs
  without trace replay. `temperature`, `top_p`, `top_k` and `seed` are served.
    - `response_format` and tool calls that vLLM constrains with a grammar (a
      forced `tool_choice`, strict tools, `parallel_tool_calls: false`) are
      structured outputs and are rejected.
    - Server-side defaults count: if the server's generation config sets a
      penalty, send the neutral value with each request.
- Steps that are not a decode step of `num_speculative_tokens + 1` rows (8
  for LiteTree), such as prompt chunks and a step that the model's context
  limit cuts short, run the chain forward; drafts from the tree head are then
  matched as a chain, still by sample-and-match.
- FlashInfer's fused top-k / top-p sampler is off for the whole server, also
  on steps without drafts and whatever `VLLM_USE_FLASHINFER_SAMPLER` is set
  to; see [Sample-and-match](#sample-and-match).
- Not validated: GPUs other than GB300 (compute capability 10.3), LoRA
  adapters, multimodal inputs, a server with prefix caching disabled
  (`--no-enable-prefix-caching`), and requests that set `min_tokens`,
  `allowed_token_ids`, `min_p`, `logit_bias`, `prompt_logprobs` or
  `prompt_logprob_token_ids`.

## Checkpoint requirements

The tree head is part of the LiLiCorr drafter checkpoint, a local folder or a
Hugging Face repository. It adds two things to the drafter's files, which are
otherwise unchanged:

- Entries in the `dflash_config` of `config.json`: `litetree_enabled`
  (`true`) and the hyper-parameters the head was trained with, all required:
    - `litetree_num_drafts`: the head's draft rows, one per draft token (7).
    - `litetree_num_candidates`: the candidate tokens of each draft row (20).
    - `litetree_bigram_entries_per_token`: the entries per token of the
      request's token-pair tables (8).
    - `litetree_nucleus_top_p`: the top-p that bounds the candidates kept of
      a draft row and of the target's next-token distribution after a
      verified node (0.95).
    - `litetree_sampled_token_weight`: the weight, in a candidate's score, of
      the token the target's sampler picks with the step's keyed noise, at
      temperature 1.0 (0.5); see [Sample-and-match](#sample-and-match).
- `tree_head/model.safetensors`: the head's tensors by name.

Start-up fails with an error that names the entry or the tensors in question
unless every hyper-parameter is declared with a value the head's kernels can
be built for, and the weights file holds exactly the head's tensors, in shapes
that fit the declared sizes, the target's token embedding width and the
drafter's hidden width; a head too large for the shared memory of the head
kernel is refused as well. Tensor dtypes are converted, not checked.

## Start-up

LiteTree adds no compiled extension. Its CuTe DSL kernels are compiled while
the server starts; its Triton kernels compile at their first launch, as the
stock runner's do. `--mamba-backend flashinfer` builds a FlashInfer JIT module
the first time it is used on a host, with or without LiteTree, so that start
needs FlashInfer's JIT tool chain or a cache that already holds the module.
With the tree head, loading Nemotron 3.5 Super NVFP4 takes 0.31 GiB more GPU
memory than without it (68.57 against 68.26 GiB).
