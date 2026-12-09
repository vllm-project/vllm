# Single- and Double-Forward Drafting

The `single_forward` and `double_forward` methods draft with the target model
itself. A checkpoint for them, which carries a `single_forward` block in its
`config.json`, decodes autoregressively and also predicts a block of future
tokens from rows of mask tokens (the canvas). There is no
separate draft model. Verification is lossless: outputs follow the target
model's distribution at any sampling temperature.

vLLM supports the ZAYA1.5 diffusion checkpoints, such as
`Zyphra/ZAYA1.5-8B-Diffusion`, with either method:

- **Single-forward** (`single_forward`): the canvas rides along each verification step,
  so one forward verifies the previous drafts and proposes the next ones
  (7 drafts per step).
- **Double-forward** (`double_forward`): a canvas-only draft forward runs after each verification
  step, and the first draft comes from the target's own head (15 drafts per
  step).

## Usage

```bash
# Single-forward
vllm serve Zyphra/ZAYA1.5-8B-Diffusion \
    --speculative-config '{"method":"single_forward"}' \
    --enable-auto-tool-choice --tool-call-parser zaya --reasoning-parser zaya

# Double-forward
vllm serve Zyphra/ZAYA1.5-8B-Diffusion \
    --speculative-config '{"method":"double_forward"}' \
    --enable-auto-tool-choice --tool-call-parser zaya --reasoning-parser zaya
```

Without `--speculative-config`, the checkpoint serves as a plain
autoregressive model.

## Options

| Key | Default | Meaning |
| --- | --- | --- |
| `num_speculative_tokens` | 7 (single-forward), 15 (double-forward) | Drafts per step. |
| `draft_lm_head_quantization` | `"fp8"` on CUDA and MI355X | FP8 draft heads and Markov bias. |
| `draft_sample_method` | `"probabilistic"` | Drafts are sampled, and their distributions are kept for verification. |
| `rejection_sample_method` | `"block"` | Block verification. |
| `speculator_options.ar_seed` | `true` with the default draft count | Double-forward only: first draft from the target head. |
| `speculator_options.draft_canvas_rows` | the checkpoint's block size | Double-forward only: mask rows of the draft forward. |
| `speculator_options.draft_temperature_scale` | the checkpoint's, else 0.6 (single-forward) or 0.8 (double-forward), ZAYA1.5's calibration | Draft logits are divided by this scale before sampling and verification. |
| `speculator_options.draft_temperature_scale_table` | none | One scale per (drafts accepted in the previous step, draft position), in place of a single scale. |

The draft temperature scale is a per-checkpoint calibration. A checkpoint sets
it in the `single_forward` block of its `config.json`, the options override it, and
`1.0` turns it off. Because the same scaled logits are sampled and verified,
the scale changes only the acceptance rate, not the output distribution.

## Supported configurations

- Validated on NVIDIA GB200 and GB300 GPUs, and on AMD MI355X with
  `VLLM_ROCM_USE_AITER=1`, on the GPU Model Runner V2.
- For settings left unset, the model picks its serving defaults: online FP8
  (128x128 block) routed experts for an unquantized checkpoint, a MoE backend
  for the GPU (`--moe-backend`), FlashAttention for either method on CUDA, and CUDA
  graph capture up to `--max-num-batched-tokens` tokens and `--max-num-seqs`
  requests. Explicit flags win.
- On ROCm, both methods need a BF16 KV cache.
- With the Rust frontend, `tool_choice` `required` and named tool choice are
  not constrained by a grammar.

Measure acceptance and latency on your own workload with the
[acceptance metrics](acceptance_metrics.md) and the
[benchmark CLI](../../benchmarking/cli.md).
