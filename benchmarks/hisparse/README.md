# HiSparse layer-wide LRU A/B

This offline benchmark compares the native per-request cache and the layer-wide
LRU on the same vLLM CUDA build, with tensor parallelism set to 2.

Run the benchmark from a vLLM Git checkout in an environment with the
layer-wide LRU extension built and importable. Use two idle CUDA GPUs and
Qwen4-35B-A3B. This command reproduces the original GPU selection and NCCL
setting.

```bash
CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 \
    .venv/bin/python benchmarks/hisparse/benchmark.py \
    --model /path/to/Qwen4-35B-A3B --output-dir /path/to/hisparse-ab
```

The model can also be a model ID. Pass `--revision` to pin it and
`--trust-remote-code` if the model and tokenizer require it. You can set
`--kv-cache-memory-bytes` and `--host-pool-gib` to change the common budgets.
The defaults are 4.4 GiB of KV capacity per GPU and a 24 GiB host pool.

The workload has 64 prompts across 4K, 8K, 16K, and 32K buckets. Half use
independent prefixes and half share prefixes in groups of four. The input
corpus defaults to commit `8fd55d77fceec38d4d3367dbfca98f33733f88fc`. Fetch
that commit if your checkout is shallow. To use a different corpus, pass
`--corpus-revision`. Both policies consume the same saved token IDs.

Each policy runs a timing pass and a separate H2D counting pass, with 384
generated tokens per request by default. Use `--workload-only` to generate
the prompts and hashes without loading model weights. For a shorter GPU
smoke run, pass `--output-tokens 8`. Report the token limit with the results.

The output directory contains the workload, run configuration, per-policy
runtime metadata, logs, per-request measurements, and `summary.json`.
The native control reserves matching workspace and state buffers. The
benchmark verifies the two policies use the same CUDA extension, GPU KV
capacity, and workspace before reporting the comparison.

Pass `--max-num-seqs 256` to compare the policies at a larger scheduler
capacity with the same 64 prompts. To submit 256 prompts, also pass
`--workload-multiplier 4`. The actual decode concurrency depends on available
KV capacity.

Throughput measures the output tokens over the elapsed generate call,
including prefill. TPOT uses each request's first and last token timestamps.
H2D measures the decode KV payload from the copy plans. The H2D pass
instruments the gather path, and its timings are excluded from the speed
comparison. Free generation can produce different tokens and KV access
sequences across cache policies. The summary records output token agreement
alongside the performance metrics.
