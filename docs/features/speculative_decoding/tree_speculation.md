# Tree Speculation

Tree speculative decoding verifies a compact branching tree of candidate draft
tokens per request in a single target forward pass. Compared to a single linear
draft chain of the same depth, shallow branching increases the probability that
the target model's sampled token matches one of the drafted continuations,
reducing inter-token latency in memory-bound regimes.

vLLM isolates sibling KV states during verification via Dual-Plane Split-KV
attention:

1. **Read-only main PagedKV during verification**: Decode and placeholder slots
   are masked to `PAD_SLOT_ID` while valid prompt writes remain intact.
2. **Ancestor-masked scratch plane**: Each tree node attends over committed
   PagedKV history plus its own ancestors from the current-step tree K/V
   (gated by `CommonAttentionMetadata.spec_tree_ancestor_masks`), while saving
   current-step K/V into the per-layer scratch plane for commit.
3. **Lossless verification and deferred path commit**: `TreeRejectionSampler`
   samples from the target distribution and walks the matching root-to-node
   path (which may end at an internal node); only accepted tokens on that
   winning path are committed into main PagedKV.

## Usage

Enable compact Markov tree speculation for a compatible DSpark draft checkpoint
by setting `dspark_tree_num_drafts` in `--speculative-config`. On CUDA, the
default `FLASH_ATTN` backend dispatches Prefill, `CHAIN`, and `SKIP` steps to
native FlashAttention (FA3/FA4) while dispatching `TREE` verification steps to
Dual-Plane Triton on the same unified 4D KV cache (`TRITON_ATTN` is also
supported):

```bash
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method": "dspark",
    "model": "deepseek-ai/dspark_qwen3_8b_block7",
    "dspark_tree_num_drafts": 15
  }'
```

When `dspark_tree_num_drafts` is set and `num_speculative_tokens` is omitted,
vLLM resolves `num_speculative_tokens` to `dspark_tree_num_drafts`
automatically. Passing a conflicting `num_speculative_tokens` raises a
`ValueError`.

## Configuration options

| Key | Default | Meaning |
| --- | --- | --- |
| `dspark_tree_num_drafts` | `None` | Number of draft nodes per request (`1..min(62, pool_size)`, bounded by the 64-bit ancestor bitmask and beam candidate pool). Enables tree speculation when set. |
| `dspark_tree_beam_widths` | `None` (`(3, 3, 2, ...)` when unset) | Optional per-depth beam widths of length `k_pred - 1` (for a DSpark checkpoint predicting `k_pred` positions). |

## Requirements and limitations

- **Explicit backend and model-state opt-in**: Every target attention layer must
  use a concrete `AttentionBackend` class that explicitly sets
  `supports_spec_tree_verify = True` in its own class namespace (subclasses such
  as DiffKV or RDNA overrides do not inherit opt-in) and an `AttentionImplBase`
  implementation providing the four deferred-commit methods
  (`validate_spec_tree_verify`, `tree_scratch_bytes`, `allocate_tree_scratch`,
  `commit_accepted_tree_kv`), unless the model state explicitly provides
  model-level grouped tree KV management by attaching a `TreeKV` implementation
  to `ModelState.tree_kv` (`validate_tree_kv`, `tree_kv_scratch_bytes`,
  `allocate_tree_kv_scratch`, `commit_accepted_tree_kv`).
  Composite or delegating multi-variant attention implementations without
  model-level grouped KV support are rejected. Target models must use a
  `ModelState` subclass that explicitly declares
  `supports_spec_tree_verify = True` in its own class namespace
  (`DefaultModelState`; hybrid recurrent/Mamba models fail closed).
- **Attention backend envelope (CUDA `FLASH_ATTN` / `TRITON_ATTN`)**: Causal
  decoder attention with unquantized FP16/BF16 KV cache; no attention sinks,
  KV sharing, `kv_cache_update_bypass`, ALiBi, or R-SWA. Decode-only tree
  backends that do not support mixed prefill+tree batches can declare
  `supports_mixed_prefill_tree_verify = False` so adaptive verification
  proactively routes continuing chunked prefills to ordinary `CHAIN`
  verification instead of dropping decode drafts.
- **Drafter, parallelism, and sampling constraints**: Requires a DSpark
  checkpoint with a trained `block_size` and non-recurrent Markov head
  (`draft_sample_method` must remain deterministic,
  `rejection_sample_method="standard"`, no `dspark_draft_topk`). Watermarking,
  batch-sharded sampling, custom logits processors, custom samplers,
  structured outputs, pipeline parallelism (`PP > 1`), prefill/decode context
  parallelism (`PCP > 1` / `DCP > 1`), multi-ubatch execution, KV transfer
  connectors, and path-dependent sampling parameters (e.g.,
  frequency/presence/repetition penalties) fail closed at request validation.
- **Adaptive tree verification**: Combine `dspark_tree_num_drafts` with
  `enable_adaptive_verification: true` to trim verified tree prefixes across
  concurrency and sampling regimes. Adaptive tree verification requires
  `FULL`-capable varlen decode graphs and an effective Markov candidate pool
  size `<= 64`.

## Adaptive Tree Verification

Fixed-width tree speculation verifies all `M` draft nodes for every request,
which can improve low-concurrency latency on memory-bound regimes but increases
verification and deferred KV-commit cost under high concurrency or
high-temperature sampling.

Enabling [adaptive verification](adaptive_verification.md) alongside tree
speculation scores each candidate node by its calibrated root-to-node survival
probability (`IS_CUMULATIVE` mode), trims requests to connected ancestor-closed
prefixes using the 2D live cost surface (including deferred KV-commit cost),
and updates a two-bank (greedy vs. stochastic) FP32 online IRLS calibrator
using 64-bit on-path ancestor bitmaps so unreachable subtrees under rejected
parents are never mislabeled:

```bash
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method": "dspark",
    "model": "deepseek-ai/dspark_qwen3_8b_block7",
    "dspark_tree_num_drafts": 15,
    "enable_adaptive_verification": true
  }'
```

Combining adaptive tree verification with a dual-mode DSpark drafter enables
unified `{TREE, CHAIN, SKIP}` proposal selection on the live 2D cost surface
(including per-mode target verification, deferred KV commit, and head drafting
costs). When concurrency or tree-verification slope rises to the point where
ordinary linear chain drafting (`CHAIN`) or bypassing drafting (`SKIP`) delivers
higher global useful tokens per millisecond, vLLM smoothly switches modes
without dropping out of `FULL` CUDA graphs (using split backbone + lightweight
head subgraphs and a widened drafter request grid). Under
`data_parallel_size > 1`, all ranks coordinate `{TREE, CHAIN, SKIP}` mode
selection and `tree_verify` graph compatibility in a single CPU metadata
all-reduce (`sum(Y) / max(W)` with hysteresis), keeping synchronized `FULL`
graphs and uniform MoE/EP collective schedules. Use `VLLM_SPEC_DECODE_MODE`
(`""` / `"auto"` (default), `"tree"`, `"chain"`, or `"skip"`) to inspect or
override the automatic mode policy.
