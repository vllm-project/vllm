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

## Snapshot mode

With prefix caching enabled, the engine uses snapshot matching and eviction by default on supported layouts. A snapshot records what the model needs to resume at one position, including the attention KV and any required recurrent state or window. It is unrelated to [initialized snapshots](initialized_snapshots.md).

Choose the mode with `--prefix-caching-mode`.

- `auto` (default) selects snapshots for [supported setups](#supported-setups). Other setups keep block mode. A single cacheable full-attention group uses the block path because each full block already defines a recovery point.
- `block` opts out of snapshot matching and eviction while keeping prefix caching enabled.
- `snapshot` checks support at startup and reports an error for unsupported configurations. The single full-attention group optimization still applies.

The mode does not enable prefix caching for a model that disables it. Use `--no-enable-prefix-caching` to turn off both implementations.

Snapshots sit where block mode already keeps resumable state: at every scheduler block for full attention, and at every saved Mamba state for hybrid models. Snapshot mode changes only how the cache is matched and evicted:

- **Match**: the deepest snapshot on the request's own path, the same hit block mode finds in the same cache. For sliding-window layouts without Mamba layers, a window whose blocks different snapshots hold also counts, as in block mode.
- **Eviction**: least recently used snapshot first. Full attention evicts only snapshots without children, so a cached prefix never has a hole. For hybrid models, evicting a snapshot that has children drops only its state; evicting one without children frees its KV, then each ancestor left with neither a state nor children. With Mamba layers, superseded states go first, as in block mode (see [Superseded Mamba state eviction](#superseded-mamba-state-eviction)).
- **Recency**: snapshots are refreshed as block mode refreshes the blocks behind them.
    - Full attention: when a request finishes, its deepest snapshot and every ancestor of it become the most recently used, the deepest newest, as block mode refreshes every block a finished request held. A shared prefix (e.g. a system prompt) is therefore refreshed by every request that passes through it.
    - Hybrid models: a state becomes the most recently used when a request that resumed from it or saved it lets go of it (it commits a deeper snapshot, or finishes), as block mode refreshes only the state blocks a request held. A state that later requests only pass through is not refreshed, so an earlier turn's state ages while the conversation goes on.
- **No unresumable KV**: blocks no snapshot can resume from are freed at once, where block mode keeps them until LRU eviction reaches them. These are, when a request finishes, the KV past its last saved state (hybrid models) and duplicate copies of a cached prefix, and, while a request runs, blocks that left its sliding window and no snapshot holds. One exception: when the Mamba block is larger than the full-attention block, the full-attention blocks past a finished request's last state (less than one Mamba block) stay cached until that state is evicted, so a request that continues the same conversation can still save and hit a state there, as in block mode.

Idle snapshot blocks count as free, as in block mode, so the free-block count, admission and `vllm:kv_cache_usage_perc` keep their meaning. With `--kv-cache-metrics`, a block counts as evicted when snapshot mode uncaches it, which for the unresumable KV above is when its request finishes, not when the block is reused.

KV cache events report a block hash removed only when its last cached copy goes, so a consumer that indexes events by hash (as KV-aware routers do) keeps a prefix while a duplicate copy freed early has another cached copy. The `BlockRemoved` events of those earlier copies are sent with the last one, so `BlockStored` and `BlockRemoved` still pair up for a consumer that counts copies.

### Hits compared with block mode

- Without memory pressure, a request usually hits the same number of tokens in both modes. On hybrid and sliding-window models, snapshot mode saves and frees states at slightly different points, so some requests hit deeper or shallower than in block mode (for example, the next turn of a sliding-window conversation can hit the end of the previous turn, past where block mode hits).
- Under memory pressure, the two modes evict different blocks, so a hit can be shorter or longer than in block mode, by up to the whole prompt.
- A hit of the same length can use a different copy of a block, computed in a different step (for example decode instead of prefill), so greedy outputs can differ in rare tokens, as they can in block mode after an eviction.

Compare `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`, `vllm:num_preemptions` and `vllm:kv_cache_usage_perc` against an explicit `--prefix-caching-mode block` run on the same workload.

### Supported setups

| Setup | Snapshot mode |
| --- | --- |
| Full attention, including MLA, with one or several KV cache groups (e.g. EAGLE and MTP drafters) | yes; with one cacheable full-attention KV cache group (other groups not prefix-cacheable, e.g. DeepSeek-V4.1's bounded-replay sliding windows), block mode runs (every cached block is a snapshot there, and block mode frees a request's tail blocks first) |
| Hybrid full attention + Mamba or Gated DeltaNet (e.g. Qwen3.5, Qwen3-Next) | yes |
| Speculative decoding | yes |
| Tensor, pipeline and data parallelism | yes |
| No KV connector; `MooncakeStoreConnector` as `kv_both` or `kv_producer` | yes |
| Disaggregated prefill, prefill instance: `NixlConnector` as `kv_producer` in pull transfer mode (the default), or a `MultiConnector` of it and `MooncakeStoreConnector` | yes |
| `NixlConnector` in push transfer mode (`"transfer_mode": "push"`, which uses `NixlPushConnector`) | no |
| Disaggregated prefill, decode instance: `NixlConnector` as `kv_consumer` or `kv_both`, `MooncakeStoreConnector` as `kv_consumer` | no |
| Other KV connectors (LMCache, offloading, P2P NCCL, ...) | no |
| Sliding-window and chunked local attention, alone or with Mamba (e.g. gpt-oss, Llama 4, MiMo) | yes (a snapshot holds each such group's window at its position) |
| DFlash and DSpark drafters (a sliding window read only before the end of the request) | yes (a hit checks the drafter blocks the request reads, as block mode does) |
| Models without a full-attention group (e.g. Mamba-only) | no |
| Other KV cache group types (e.g. sparse sliding window, HiSparse, `StaticSinkAttention`, R-SWA) | no |
| Hits finer than a block: `--prefix-match-unit`, or a hash block smaller than the Mamba block (so also `--enable-mamba-shared-prefix-checkpoint`) | yes |
| Decode context parallelism | yes, except with sliding-window or chunked local attention, including DFlash and DSpark drafters |
| Prefill context parallelism | no |

For disaggregated prefill with NIXL pull, `auto` can use snapshots on the prefill instance and block mode on the decode instance. The prefill instance keeps blocks in use until the send completes. With `MooncakeStoreConnector`, asynchronously loaded KV becomes eligible for a local hit only after the load succeeds. The existing load failure policy applies in both modes.

## Example workloads

We describe two example workloads, where APC can provide huge performance benefit:

- Long document query, where the user repeatedly queries the same long document (e.g. software manual or annual report) with different queries. In this case, instead of processing the long document again and again, APC allows vLLM to process this long document *only once*, and all future requests can avoid recomputing this long document by reusing its KV cache. This allows vLLM to serve future requests with much higher throughput and much lower latency.
- Multi-round conversation, where the user may chat with the application multiple times in the same chatting session. In this case, instead of processing the whole chatting history again and again, APC allows vLLM to reuse the processing results of the chat history across all future rounds of conversation, allowing vLLM to serve future requests with much higher throughput and much lower latency. This only works while earlier messages stay token-identical between rounds and new content is appended at the end.

## Measuring the hit rate

Divide the increase in `vllm:prefix_cache_hits` by the increase in `vllm:prefix_cache_queries` (both count tokens).

For per-request counts, start the server with `--enable-prompt-tokens-details` to get `usage.prompt_tokens_details.cached_tokens` from `/v1/chat/completions` and `/v1/completions` (streaming needs `stream_options: {"include_usage": true}`). `/v1/responses` always reports `usage.input_tokens_details.cached_tokens`.

## Limits

APC in general does not reduce the performance of vLLM. With that being said, APC only reduces the time of processing the queries (the prefilling phase) and does not reduce the time of generating new tokens (the decoding phase). So APC does not bring performance gain when vLLM spends most of the time generating answers to the queries (e.g. when the length of the answer is long), or new queries do not share the same prefix with any of existing queries (so that the computation cannot be reused).
