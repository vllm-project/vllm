# Cosmos4 DSpec

Use `dspec` with a matching `Qwen3DSparkConvModel` export.
`dspec` is an alias for `dspark`, so existing method settings still work.
The draft directory must contain the exported `config.json` and
`model.safetensors`. vLLM loads the grouped convolutions, Markov head and
confidence head directly. Disable any external plugins that replace the
Cosmos4 target or the DSpec draft.

## Bundled draft

To bundle the draft with a text or multimodal Cosmos4 checkpoint, place
the draft's `config.json` and `model.safetensors` in the target's `dspec/`
subdirectory. Keep the target's files at the root. The `dspec` method
loads this draft by default.

```bash
vllm serve /models/ultra-4352 --tensor-parallel-size 4 --enable-expert-parallel \
    --speculative-config '{"method":"dspec"}'
```

Omit `--speculative-config` to serve the target alone. If the draft is in
`dspark/`, use `--speculative-config '{"method":"dspec","subfolder":"dspark"}'`.
Set `model` in `--speculative-config` to load a separate draft checkpoint.

## Separate draft checkpoint

The following examples use separate RC1 draft directories. Replace the paths
with your local checkpoints. Each six-layer draft was trained for one target iteration.
Matching tensor dimensions alone cannot establish that the pair is correct.

```bash
serve_cosmos4_dspec() {
    vllm serve "$1" --tensor-parallel-size "$3" "${@:4}" --dtype bfloat16 \
        --quantization online --quantization-config '{"moe":"mxfp8"}' \
        --kv-cache-dtype fp8 \
        --speculative-config "{
          \"method\": \"dspec\",
          \"model\": \"$2\",
          \"num_speculative_tokens\": 8,
          \"draft_sample_method\": \"probabilistic\",
          \"rejection_sample_method\": \"standard\",
          \"enable_adaptive_verification\": true
        }"
}

# Super, iteration 2956, TP 1
serve_cosmos4_dspec /models/super-2956 \
    /models/c4_super_lc1214_i2956_dspec_l6_b8_mxfp8_rc1 1

# Ultra, iteration 4352, TP 4, with expert parallelism
# Run this server separately after stopping Super.
serve_cosmos4_dspec /models/ultra-4352 \
    /models/c4_ultra_lc1214_i4352_dspec_l6_b8_mxfp8_rc1 4 --enable-expert-parallel
```

These examples use MXFP8 for target experts and FP8 for KV caches. To run
entirely in BF16, omit `--quantization`, `--quantization-config` and
`--kv-cache-dtype` and allow for the additional GPU memory.

## Sampling and verification

The drafter loads BF16 weights even when the export directory name includes
`mxfp8`. Leave draft quantization unset. Sampling runs sequentially over the
full vocabulary. For greedy proposals, set `draft_sample_method` to `"greedy"`.

In these RC1 exports, the anchor predicts the first of eight draft tokens.
If you omit `num_speculative_tokens`, vLLM uses all prediction slots in the
exported block. A block of eight yields eight proposals with anchor sampling
and seven with fill-in sampling, where the anchor occupies a separate slot.
You can explicitly request fewer proposals.

With [adaptive verification](adaptive_verification.md), vLLM uses confidence
scores to select how many proposals to verify. This requires full decode
CUDA graphs. Set `enable_adaptive_verification` to `false` for fixed verification.

Both text and multimodal targets supply hidden states from the requested
decoder layers. Looping targets have no unique output for a repeated layer
and cannot serve as DSpec targets. DSpec rejects `--enable-batch-sharded-sampling`
under tensor parallelism. Verification must use the draft probabilities
that produced rank zero's proposals.
