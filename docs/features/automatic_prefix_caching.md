# Automatic Prefix Caching

## Introduction

Automatic Prefix Caching (APC in short) caches the KV cache of existing queries, so that a new query can directly reuse the KV cache if it shares the same prefix with one of the existing queries, allowing the new query to skip the computation of the shared part.

APC reuses only the longest run of full blocks at the start of the prompt that is already cached. Each block's hash covers every token before it, so a prompt that differs at one token recomputes that block and every block after it, even if the later text is identical. Technical details on how vLLM implements APC can be found [here](../design/prefix_caching.md).

## Enabling APC in vLLM

Set `enable_prefix_caching=True` in vLLM engine to enable APC. Here is an example:

[examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py](../../examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py)

## Hybrid Mamba models

With prefix caching enabled, Mamba state is stored only on the Mamba block grid, so a prefix-cache hit can resume only at a block boundary. `--enable-mamba-shared-prefix-checkpoint` also stores a checkpoint at the shared-prefix junction, the point where an earlier request with the same prefix stopped. Requests whose shared prefix ends inside a block can then reuse it.

This helps when many requests share a long system prompt and then diverge. It is off by default, and takes effect only when all of the following hold:

- prefix caching enabled
- `--prefix-match-unit` smaller than the Mamba block size

```bash
vllm serve <hybrid-model> \
    --prefix-match-unit 64 \
    --enable-mamba-shared-prefix-checkpoint
```

`--prefix-match-unit` is required. It sets the granularity at which prefix-cache keys are computed. When unset it defaults to the greatest common divisor of the prefix-cacheable KV cache group block sizes. For hybrid Mamba models that is the block size itself, so no sub-block boundary exists and the flag has no effect.

Choose a value that divides the block size of every prefix-cacheable KV cache group, matches the block size of any group that requires block-aligned lookups (such as sliding-window attention), and is a multiple of the per-state compression ratio for models that use one, such as sparse MLA. vLLM validates these at startup and fails if an explicit value would disable partial cache hits. Read the served block size from the startup log. 64 is a reasonable starting point.

### Decode checkpoint alignment

Under sparse retention, vLLM saves the last complete decode checkpoint before releasing a request's blocks. It excludes in-flight tokens and aligns the checkpoint to a block boundary shared by all cacheable groups. With DCP, for example, an attention block can span several Mamba blocks.

A follow-up turn can resume there only if every group has the state it needs, including the full sliding window. If any required block has already been recycled, lookup falls back to an earlier complete prefix.

### Checkpoint eviction

vLLM takes free blocks first, then evicts from a FIFO queue, then from the least recently used (LRU) queue. New prompt checkpoints enter LRU. An admitted hit moves only the matched checkpoint to the back of LRU, even if it was in the FIFO.

The retention interval controls which checkpoints vLLM saves. The target model's context requirements determine their eviction order.

- **Tail first** applies when every target group needs the entire prefix. Evict the oldest leaf, then its parent if it has no other children.
- **Prefer recent prompts** applies when a target group needs only part of the prefix. New decode checkpoints enter the FIFO. If three adjacent checkpoints A → B → C mark the ends of completed prompts, finishing C also moves A to the FIFO unless A has more than two children. An intermediate prefill chunk or decode checkpoint breaks this chain.

Suppose X is an older, unrelated checkpoint. A new prompt P generates two decode checkpoints C and D. The table shows the eviction order with no further hits or active readers.

| Policy | Evict first → last |
| --- | --- |
| Tail first | X → D → C → P |
| Prefer recent prompts | C → D → X → P |

During sparse decode, vLLM refreshes the shared prefix when available, otherwise the checkpoint for replaying the prompt.

Under pressure, hybrid caches skip checkpoints whose blocks all have readers. A branch point in LRU gets one more pass through the queue per allocation. Evicting a checkpoint may release no blocks if its children still need them. See [Eviction of completed prefixes](../design/hybrid_kv_cache_manager.md#eviction-of-completed-prefixes).

### Admission headroom

For hybrid checkpoint caches with retention interval zero, the scheduler budgets one extra block per limited-context target group for each running request before admitting new or preempted work. Groups with identical lookup requirements count once. Running requests can still use this space. This allowance adds to `--watermark` and scales with concurrency. Use `--no-per-request-admission-headroom` to disable it.

### FlashInfer ReplaySSM

FlashInfer ReplaySSM caches recent inputs to reduce full-state writes during Mamba2 decoding. It is disabled by default. Both Model Runners V1 and V2 support prefix caching with ReplaySSM, including MTP speculative decoding.

This example enables ReplaySSM and prefix caching with three MTP draft tokens:

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
    --tensor-parallel-size 2 \
    --max-model-len 12288 \
    --dtype bfloat16 \
    --mamba-backend flashinfer \
    --mamba-ssm-cache-dtype float16 \
    --enable-mamba-cache-stochastic-rounding \
    --mamba-cache-philox-rounds 5 \
    --use-replayssm \
    --replayssm-buffer-len 16 \
    --enable-prefix-caching \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

`--enable-prefix-caching` also caches Mamba states at block boundaries. To use ReplaySSM without prefix caching, replace this flag with `--no-enable-prefix-caching`. To disable speculative decoding, remove `--speculative-config`.

FlashInfer ReplaySSM has these limits:

- Prefix caching requires BF16 model inputs for its replay rings. The SSM state dtype is independent. The example uses FP16 state with stochastic rounding.
- The logical replay buffer cannot exceed 16 tokens. For speculative decoding, it must contain at least `1 + num_speculative_tokens` tokens.
- Pipeline parallelism, microbatching, and KV connectors are not supported.

With `--mamba-backend triton` (for example on ROCm), ReplaySSM also supports speculative decoding with or without prefix caching. It has the same speculative-decoding buffer requirement and parallelism limits, has no 16-token buffer cap, and does not support stochastic rounding.

Prefix reuse still requires a shared prefix with a saved Mamba checkpoint. The matching rules for hybrid Mamba models above also apply.

### 8-bit SSM state

`--mamba-ssm-cache-dtype int8` or `fp8` stores the Mamba2 SSM state in 8 bits, with one FP32 scale for each state row.
The convolution cache and ReplaySSM replay inputs remain in BF16.
Each Mamba backend declares the SSM state dtypes it supports, and vLLM rejects other combinations at startup.
Currently, only FlashInfer ReplaySSM decoding declares 8-bit state, with Triton prefill (the default `--mamba-prefill-backend`).
8-bit state fits more requests in the same cache memory, so it raises throughput when the cache caps the batch below the size where throughput saturates.
Otherwise, throughput stays close to that of FP16 state.

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
    --dtype bfloat16 \
    --mamba-cache-dtype bfloat16 \
    --mamba-ssm-cache-dtype int8 \
    --mamba-backend flashinfer \
    --use-replayssm \
    --enable-mamba-cache-stochastic-rounding \
    --mamba-cache-philox-rounds 5 \
    --enable-prefix-caching
```

Replace `int8` with `fp8` for FP8 E4M3FN state.
The stochastic-rounding options control decode state writes. Prefill conversion uses nearest rounding.
Quantization can change model output.
The FlashInfer kernel requires Mamba2 head dimension 64, state size 128, BF16 activations, and the automatic SSU algorithm.

### Gated DeltaNet ReplaySSM

Qwen3.5 and Qwen4Exp models (Gated DeltaNet hybrids) support ReplaySSM for standard and speculative decoding with `--mamba-backend triton`, with or without prefix caching:

```bash
vllm serve nvidia/Qwen3.5-122B-A10B-NVFP4 \
    --mamba-backend triton \
    --use-replayssm \
    --enable-prefix-caching
```

`--enable-mamba-cache-stochastic-rounding`, a `--replayssm-buffer-len` above 32, and more than 7 speculative tokens are not supported. With speculative decoding, each step verifies the whole draft window from the checkpoint and the cached rows instead of storing a state per draft token, and the rings hold `B + 1 + T` rows for `T` draft tokens. ReplaySSM pays off at serving batch sizes. On one GB300, Qwen3.5-122B-A10B-NVFP4 decodes 1.1–1.3x faster at 64–512 concurrent requests, and Qwen3.8-Flash-Next-NVFP4 1.1–1.2x faster at 256–512; with a single request both are 3–7% slower.

The replay rings keep the cached inputs in the SSM state dtype, so the rebuilt state has the precision of `--mamba-ssm-cache-dtype`. With the default 16-token buffer they add 16–19% to each request's SSM state. Where the existing padding of the Mamba page cannot hold them, the attention block grows and the KV cache holds fewer tokens: up to 13% with an FP32 state and up to 7% with a 16-bit state.

With `--prefix-match-unit`, a request can resume inside a Mamba block, so ReplaySSM also flushes its exact state at every prefix match unit. A unit that is a multiple of the buffer length adds no flushes.

## Example workloads

We describe two example workloads, where APC can provide huge performance benefit:

- Long document query, where the user repeatedly queries the same long document (e.g. software manual or annual report) with different queries. In this case, instead of processing the long document again and again, APC allows vLLM to process this long document *only once*, and all future requests can avoid recomputing this long document by reusing its KV cache. This allows vLLM to serve future requests with much higher throughput and much lower latency.
- Multi-round conversation, where the user may chat with the application multiple times in the same chatting session. In this case, instead of processing the whole chatting history again and again, APC allows vLLM to reuse the processing results of the chat history across all future rounds of conversation, allowing vLLM to serve future requests with much higher throughput and much lower latency. This only works while earlier messages stay token-identical between rounds and new content is appended at the end.

## Measuring the hit rate

Divide the increase in `vllm:prefix_cache_hits` by the increase in `vllm:prefix_cache_queries` (both count tokens).

For per-request counts, start the server with `--enable-prompt-tokens-details` to get `usage.prompt_tokens_details.cached_tokens` from `/v1/chat/completions` and `/v1/completions` (streaming needs `stream_options: {"include_usage": true}`). `/v1/responses` always reports `usage.input_tokens_details.cached_tokens`.

## Limits

APC in general does not reduce the performance of vLLM. With that being said, APC only reduces the time of processing the queries (the prefilling phase) and does not reduce the time of generating new tokens (the decoding phase). So APC does not bring performance gain when vLLM spends most of the time generating answers to the queries (e.g. when the length of the answer is long), or new queries do not share the same prefix with any of existing queries (so that the computation cannot be reused).
