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

### Declaring a shared prefix

By default, Mamba and sliding-window layers keep their state only near the end of a prompt and where a prompt leaves an earlier one. Two kinds of traffic lose reuse that way:

- After a new system prompt, every request goes on differently, so the second one finds no state in the shared part. It computes that part again and stores the state where the two prompts part. The third request is the first to hit.
- Reasoning templates end a prompt with a generation prompt such as `<think>\n`, which the next turn's history renders differently. If the last state covers one of these tokens, the next turn finds none that it can use.

A request can say with `shared_prefix_tokens` how much of its prompt later requests repeat:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "<model>",
    "messages": [
        {"role": "system", "content": "<system prompt that later requests share>"},
        {"role": "user", "content": "Hello"}
    ],
    "vllm_xargs": {"shared_prefix_tokens": 4096}
}'
```

A positive value counts tokens from the start of the prompt. To get the length of a system prompt, send it to `/tokenize` with `"add_generation_prompt": false`. A negative value leaves out that many tokens at the end. It depends only on the chat template, so a gateway can set it once per model: `-1` for a template whose `<think>\n` becomes `<think>\n\n</think>` in the next turn.

vLLM keeps the state at the last block boundary in that prefix, or at the last multiple of the prefix match unit with `--enable-mamba-shared-prefix-checkpoint`. A shared prefix that vLLM finds itself goes first. The value is a hint: a wrong one can cost reuse or one more prefill step, but does not change the output. Models with only full attention ignore it.

### Decode checkpoint alignment

Under sparse retention, a finished request retains its latest decode checkpoint on the common block grid of all KV cache groups. With DCP, attention blocks are larger than Mamba blocks, so a follow-up turn resumes from that boundary and reprocesses at most one common block of old tokens.

### Superseded Mamba state eviction

With prefix caching enabled, vLLM automatically deprioritizes superseded Mamba checkpoints in multi-turn workloads with no extra configuration:

- **Eviction order**: `uncached -> deprioritized (FIFO) -> normal LRU cached`. Deprioritized blocks keep their prefix hashes while free blocks remain and are only evicted ahead of normal LRU-cached blocks under memory pressure.
- **One-turn fallback protection**: when a finished request advances a conversation's cached Mamba tip, the immediate predecessor (`t-1`) stays in normal LRU to shield against small tail rollbacks (such as tool retries), while states two or more turns behind (`t-2` and older) are deprioritized.
- **Shared-prefix protection**: shared-prefix junctions and multi-branch fork points keep normal LRU priority.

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
- Pipeline parallelism, microbatching, and KV connectors other than `SimpleCPUOffloadConnector` are not supported.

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

To also offload the cache to CPU memory, use `SimpleCPUOffloadConnector`, the only KV connector that ReplaySSM supports:

```bash
vllm serve nvidia/Qwen3.5-122B-A10B-NVFP4 \
    --mamba-backend triton \
    --use-replayssm \
    --enable-prefix-caching \
    --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":68719476736}}'
```

`--kv-offloading-size` with the native backend selects this connector only when `VLLM_USE_SIMPLE_KV_OFFLOAD=1` is set.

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
