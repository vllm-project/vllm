# DMTP

DMTP drafts with two models: the target's native multi-token prediction (MTP)
layer proposes the first token, T1, and a DFlash2 block drafter proposes the
next six in one pass. The drafter sees `[A, T1, MASK x 6]`, where `A` is the
last emitted token, and adds a learned residual of the MTP hidden state that
predicted T1 to T1's input embedding. The DFlash2 candidate selector starts its
walk from T1. The target verifies all seven proposals.

See the [DMTP paper](https://arxiv.org/abs/2611.37561) and
[RFC #69895](https://github.com/vllm-project/vllm/issues/69895).

## Usage

DMTP needs a target with a native MTP layer that shares its embeddings
(Qwen3.5/3.6/3.8) and a DMTP draft checkpoint (`DFlash2T1ResidualDraftModel`
or `DFlash2T1LowRankResidualDraftModel`), such
as [`Piggy12/Qwen3.6-27B-DMTP`](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP)
for `Qwen/Qwen3.6-27B`:

```bash
vllm serve Qwen/Qwen3.6-27B --language-model-only \
    --max-model-len 3072 --no-enable-prefix-caching --no-async-scheduling \
    --speculative-config '{"method": "dmtp", "model": "Piggy12/Qwen3.6-27B-DMTP", "num_speculative_tokens": 7}'
```

The native MTP weights (`mtp.*`) are read from the target checkpoint, which
must be an indexed safetensors export. The native MTP layer runs as vLLM's
Qwen3.5 MTP predictor, and its KV cache is allocated by the KV cache manager
like any other draft layer's.

### Qwen4-35B-A3B

Qwen4 DMTP uses the target's native hyper-connection MTP predictor and
the DFlash2 draft checkpoint's post-next-HC-mix features. The released draft
config selects a linear low-rank T1 residual and scores the six continuation
tokens from slots 1–6 of the eight-slot query block.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen4-35B-A3B \
    --language-model-only --dtype bfloat16 --tensor-parallel-size 2 \
    --max-model-len 4096 \
    --speculative-config '{"method":"dmtp","model":"Piggy12/Qwen4-35B-A3B-dmtp","num_speculative_tokens":7}'
```

Use matching target and draft TP sizes. Qwen4 DMTP currently requires an
unquantized BF16 NVIDIA model, text-only inputs, and PP=DP=PCP=DCP=1. The
native predictor uses tensor parallelism, without expert parallelism, KV
transfer or HiSparse. The default is greedy drafting. To use the candidate
selector's proposal distribution for standard rejection sampling, set
`draft_sample_method: probabilistic` in the speculative config.

To validate the Qwen4 path on a CUDA system with locally downloaded weights:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 DMTP_QWEN4=1 DMTP_TP_SIZE=2 \
    DMTP_TARGET=/models/Qwen4-35B-A3B \
    DMTP_DRAFT=/models/Qwen4-35B-A3B-dmtp \
    pytest -v -s tests/v1/e2e/spec_decode/test_dmtp.py
```

The regression exercises greedy target log-probability agreement, acceptance
beyond T1, CUDA graphs, eager chunked prefill, and prefix caching with async
scheduling. Use the same target checkpoint, TP size, request set, sampling
parameters, and concurrency for no-speculation, native MTP, DFlash2, and DMTP
serving benchmarks. Record output throughput, inter-token latency and acceptance
length together.

For each serving configuration, run the same benchmark at concurrency 1, 8,
and 32. For example:

```bash
vllm bench serve --model Qwen/Qwen4-35B-A3B \
    --dataset-name random --random-input-len 1024 --random-output-len 1024 \
    --num-prompts 128 --max-concurrency 8 --seed 42 --ignore-eos --save-result
```

## Limitations

- `num_speculative_tokens` must be 7 (one MTP and six DFlash2 proposals).
- Dense Qwen3 DMTP drafting is greedy (`draft_sample_method: greedy`). Random requests fall
  back to target-only acceptance; this has not been benchmarked yet.
- Data parallelism and decode context parallelism are not supported.
- The native MTP layer runs outside CUDA graphs.
- Prefix caching works but never reuses a block whose successor token differs,
  because the native layer's KV at a position reads the token after it. This
  costs one block of reuse per request. See
  `DMTPSpeculatorConfig.draft_kv_depends_on_lookahead`.
- Follow the context limit of the selected draft checkpoint.
