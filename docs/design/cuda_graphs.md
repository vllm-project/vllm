# CUDA Graphs

During decode, the CPU can spend as much time launching small GPU kernels as the GPU spends running them. A CUDA graph records a sequence of GPU operations once and lets the CPU launch the whole sequence with a single replay.

## Motivation

Initial piecewise compilation was built to allow piecewise cudagraph capture, excluding cudagraph-unsupported operations (mainly attention). This allowed some speedup from cudagraphs while maintaining compatibility with all attention backends. We later added support for full CUDA graphs by disabling piecewise compilation, so that we could further reduce latency when attention supported CUDA graphs. Today, nearly all of vLLM's attention backends for NVIDIA GPUs support full CUDA graphs for single-token decode.

However, this tight coupling between compilation and CUDA graph capture led to an all-or-nothing experience with little flexibility. Many attention backends could capture a full graph for uniform decode batches but needed to run eagerly for prefill or mixed batches. Choosing a single strategy for the entire model meant giving up full graph replay for decode or losing the benefits of piecewise replay for prefill.

This led us to a more fine-grained design with four goals.

- Capture prefill and mixed batches separately from uniform decode batches.
- Separate CUDA graph capture from compilation so the same compiled model can use both full and piecewise graphs, and models can also use CUDA graphs without compilation.
- Dispatch between full and piecewise graphs at runtime depending on the composition of each batch.
- Centralize capture and dispatch in [Model Runner V2 (MRV2)](model_runner_v2.md).

## Why use piecewise CUDA graphs?

Consider two ways to process 128 new tokens in a dense Transformer decoder. During **decode**, 128 requests each contribute one token. During **prefill**, one request contributes a 128-token prompt. vLLM packs the new tokens into a matrix with one row per token.

```text
                     Decode                       Prefill
                 128 requests                    1 request

Row   1          Request 1, next token           Prompt token 1
Row   2          Request 2, next token           Prompt token 2
  ...                    ...                          ...
Row 128          Request 128, next token         Prompt token 128

Input shape      [128, hidden size]              [128, hidden size]
```

**Most operations in this layer treat rows independently.** RMSNorm computes a scale from the values in each row. The query, key and value projections and the dense feed-forward network (MLP) apply the same weights to every row. A graph captured for 128 rows can replay these operations for either batch.

**Attention needs to know which rows belong together.** In the prompt, row 2 can attend to row 1. In the decode batch, those rows belong to different requests. Each new token attends to its own request's history in the KV cache. The attention backend may choose different kernels for these two patterns.

With **piecewise CUDA graphs**, vLLM captures the work on either side of attention. It runs attention eagerly, so the backend can choose a kernel for the current batch on every step.

```text
                    Decode                       Prefill
                       |                            |
          +------------+----------------------------+------------+
Graph A   |          RMSNorm and Q, K, V projections             |
          +------------+----------------------------+------------+
                       |                            |
Eager          Decode attention             Prefill attention
                       |                            |
          +------------+----------------------------+------------+
Graph B   |          Output projection, RMSNorm and MLP          |
          +------------------------------------------------------+
```

In this example, both batches replay the same graphs A and B. Only the eager call between them needs to interpret the request boundaries. In a stack of layers, graph B can continue through the next layer's input projection until it reaches the next attention call.

When the backend can also capture attention, vLLM can replay the **full** forward pass with a single launch. For example, a backend that can capture only uniform decode can use a full graph for the 128 decode requests and piecewise replay for the 128-token prompt.

## How piecewise replay works without compilation

With piecewise compilation, the compiler splits the model around operations such as attention so vLLM can capture the compiled pieces separately.

New models such as Qwen3.5 on NVIDIA GPUs use **breakable CUDA graphs** by default. The model author marks the operations that should run eagerly with [`@eager_break_during_capture`][vllm.compilation.breakable_cudagraph.eager_break_during_capture]. vLLM discovers the boundaries as it runs the model's forward pass, without invoking `torch.compile`.

```text
Full capture        [ projection ----- attention ----- projection ]

Piecewise capture   [  graph A  ]       eager call      [  graph B  ]
                         |                  |                 |
Piecewise replay     replay A  ---->  run attention  ---->  replay B
                                            ^
                                            |
                                  current batch metadata
```

During piecewise capture, vLLM ends graph A at the marked operation, runs the operation eagerly and starts graph B. It saves the two graphs and the Python call in execution order. The same decorator leaves a full capture intact.

### What stays fixed during replay?

A captured kernel reads and writes the same memory addresses on every replay. The runner can change token IDs and positions by writing new values into persistent input buffers. The same rule applies where the graph breaks. Attention must write its output into the buffer that graph B recorded as its input. Returning a newly allocated tensor would leave graph B reading the old address.

Python code inside a captured region runs only during capture. Put work that must run on every piecewise replay inside the eager call. For example, when a layer also transfers KV cache, place `@eager_break_during_capture` outside `@maybe_transfer_kv_layer` so the wait and save hooks run on every replay.

**CUDA graph replay and model compilation are separate decisions.** On the breakable path, vLLM sets `CompilationConfig.mode` to `NONE` and can still use `cudagraph_mode=FULL_AND_PIECEWISE`. The model architecture and platform determine the default capture path. Vision encoders have [a separate capture path](cuda_graphs_multimodal.md).

## How the runner chooses a graph

The **query length** is the number of new tokens a request contributes to this forward pass. Ordinary decode usually contributes one token per request. In speculative decoding, the target model can process that token and two proposed tokens together. This gives each request a query length of `q = 1 + 2 = 3`.

Suppose the runner uses `FULL_AND_PIECEWISE` on a single GPU. For uniform decode, attention expects a fixed number of positions per request. The runner captures full graphs for several **request counts** at that query length. The projections on either side of attention operate on individual tokens, so their graphs only need a **total token count**.

```text
FULL decode, q = 3        2 requests     4 requests     6 requests
                              |              |              |
                          6 tokens       12 tokens      18 tokens

PIECEWISE                 8 tokens       16 tokens      24 tokens
```

Compare two batches with five requests and 15 new tokens each. The tokens are distributed differently across requests, so the runner selects different graphs and pads each batch to fit the selected graph.

```text
                 New tokens per request
                           |
           +---------------+----------------+
           |                                |
     [3, 3, 3, 3, 3]                 [11, 1, 1, 1, 1]
      uniform decode                 prompt chunk + decode
           |                                |
     5 requests at q = 3             15 tokens
           |                                |
     pad to 6 requests               pad to 16 tokens
           |                                |
     FULL (18 tokens)                PIECEWISE (16 tokens)
```

For uniform decode, the runner first looks for a graph captured with the same `q` and enough room for all the requests. That graph takes priority even though the 16-token piecewise graph would need less padding.

The mixed batch includes an 11-token prompt chunk. The 18-token graph expects three positions per request, so it cannot handle that chunk. The 16-token piecewise graph works because attention runs eagerly with the actual request boundaries.

**A decode batch can also use a prefill graph.** With seven requests at `q = 3`, the largest full decode graph is too small. The 21 tokens fit the 24-token piecewise graph. With nine requests, the 27 tokens exceed both limits and the runner executes the forward pass without graph replay.

## Configuration and runtime modes

[`CUDAGraphMode`][vllm.config.compilation.CUDAGraphMode] determines which graphs vLLM prepares. The runner selects `FULL` or `PIECEWISE` for each step that fits a captured graph. If no compatible graph fits, the step runs in `NONE`.

| `cudagraph_mode` | Dedicated decode graphs | Graphs shared across batch types |
| --- | --- | --- |
| `NONE` | None | None |
| `PIECEWISE` | None | Piecewise, sized by tokens |
| `FULL` | None | Full, sized by tokens |
| `FULL_DECODE_ONLY` | Full | None |
| `FULL_AND_PIECEWISE` | Full | Piecewise, sized by tokens |

With `FULL`, even uniform decode uses the shared token sizes. With `FULL_DECODE_ONLY`, a decode batch that outgrows the dedicated graphs has no piecewise fallback. The default [optimization level](optimization_levels.md) `-O2` requests `FULL_AND_PIECEWISE`. Model and backend constraints can change the effective mode.

### What the attention backend must support

A full graph must be valid for every attention layer it captures. For a model with multiple attention backends, vLLM uses the most restrictive [`AttentionCGSupport`][vllm.v1.attention.backend.AttentionCGSupport] reported by their metadata builders for the current configuration.

| Support level | Batches eligible for full capture | Examples on NVIDIA GPUs |
| --- | --- | --- |
| `ALWAYS` | All batches, including prefill and mixed batches | FlashAttention 3 and 4, Triton Attention, FlashInfer MLA |
| `UNIFORM_BATCH` | Decode with equal query lengths, including multi-token verification | FlashAttention 2, FlashMLA, GDN, Mamba2 |
| `UNIFORM_SINGLE_TOKEN_DECODE` | Decode with one token per request | FlashInfer with decode context parallelism |
| `NEVER` | None | Default for builders that declare no support |

The same backend can report different levels. For example, FlashInfer can report `UNIFORM_BATCH` for causal attention with its native FlashAttention 2 decode path. With decode context parallelism across multiple ranks, it reports `UNIFORM_SINGLE_TOKEN_DECODE`.

A backend limited to uniform decode cannot use a shared `FULL` graph for mixed batches. vLLM can select a dedicated decode mode instead. Some combinations fail at startup, such as requesting `FULL` with a backend that reports `NEVER`. See [`resolve_cudagraph_mode_and_sizes`][vllm.config.compilation.CompilationConfig.resolve_cudagraph_mode_and_sizes] for the resolution rules.

With adaptive verification, requests in one decode batch can have different query lengths. A backend can separately declare a [maximum query length for variable-length replay][vllm.v1.attention.backend.AttentionMetadataBuilder.get_varlen_cudagraph_max_query_len]. The target model then uses full decode graphs sized by total tokens and checks the per-request bound. A prompt chunk does not qualify just because it fits that bound.

### Capture and dispatch in MRV2

Each runner has a [`CudaGraphManager`][vllm.v1.worker.gpu.cudagraph_utils.CudaGraphManager]. It builds a set of [`BatchExecutionDescriptor`][vllm.v1.worker.gpu.cudagraph_utils.BatchExecutionDescriptor] objects describing the runtime mode, padded capacity and shape constraints of each graph.

```text
Startup    resolve modes and sizes --> warm up and capture
                                                |
                                         available graphs
                                                |
                                                v
Each step  scheduled requests -------------> dispatch
                                                |
                                         fill input buffers
                                                |
                          +---------------------+-------------------+
                          |                     |                   |
                         FULL               PIECEWISE              NONE
                     replay once       replay and call Python    run model
```

- **At startup**, the manager warms up selected shapes without replay. It captures piecewise graphs first, then full graphs, largest shapes first within each mode. This lets later captures reuse space in the graph pool.
- **At dispatch**, the manager checks the batch against the captured shapes. LoRA specialization and the number of microbatches can constrain a match. Data-parallel ranks may need to agree on a larger padded size.
- **At execution**, the manager replays a full graph directly. For breakable piecewise execution, the [wrapper][vllm.compilation.breakable_cudagraph.BreakableCUDAGraphWrapper] runs the saved sequence of graph segments and eager calls. In `NONE`, the runner calls the model without replay. The model may still be compiled.

## Usage guide

MRV2 lets you configure prefill and decode capture sizes independently. If you set a size list or a cap for only one, the other keeps its defaults.

- **Prefill** uses total tokens. Set `prefill_cudagraph_capture_token_sizes` for an explicit list or `max_prefill_cudagraph_capture_tokens` to cap the default sizes.
- **Uniform decode** uses requests at a given query length. Set `decode_cudagraph_capture_request_sizes` for an explicit list or `max_decode_cudagraph_capture_requests` to cap the default sizes.

Pass a [`CompilationConfig`][vllm.config.compilation.CompilationConfig] to `LLM` or use `--compilation-config` with `vllm serve`. This example sets the two size lists from the walkthrough. The model and speculative decoding settings determine the query lengths.

```bash
vllm serve Qwen/Qwen3.5-0.8B \
    --cudagraph-metrics \
    --compilation-config '{
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "decode_cudagraph_capture_request_sizes": [2, 4, 6],
        "prefill_cudagraph_capture_token_sizes": [8, 16, 24]
    }'
```

`max_decode_cudagraph_capture_tokens` also limits the token cost of each dedicated decode graph. For example, a budget of 15 tokens allows at most five requests at `q = 3`, even if the request limit is six.

For an offline run, enable statistics explicitly. This example captures only full decode graphs. The mixed batch in the walkthrough would run without replay.

```python
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen3.5-0.8B",
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
    disable_log_stats=False,
    cudagraph_metrics=True,
)
```

## Checking CUDA graph coverage

With `--cudagraph-metrics`, vLLM logs a summary of target-model forward steps each statistics interval. Here is a sample summary for the four steps in the walkthrough with a decode budget of 8,192 tokens. The `Batch` column describes the scheduled work and `Mode` describes how the runner executed it. A mixed batch appears under `prefill`.

```text
CUDA graphs: 4 steps, 25.0% eager (configured FULL_AND_PIECEWISE, PIECEWISE prefill graphs up to 24 tokens, FULL decode graphs up to 6 requests within 8192 tokens):
| Mode      | Batch   | Steps | Share | Avg tokens | Max tokens | Padding |
| --------- | ------- | ----- | ----- | ---------- | ---------- | ------- |
| FULL      | decode  | 1     | 25.0% | 15         | 15         | 16.7%   |
| PIECEWISE | decode  | 1     | 25.0% | 21         | 21         | 12.5%   |
| PIECEWISE | prefill | 1     | 25.0% | 15         | 15         | 6.2%    |
| NONE      | decode  | 1     | 25.0% | 27         | 27         | 0.0%    |
1 of 1 eager steps had more tokens than max_prefill_cudagraph_capture_tokens=24.
```

- **Padding** is the fraction of padded capacity unused by real tokens. The first step uses 15 of 18 positions, so padding is `3 / 18 = 16.7%`. Average and maximum token counts exclude padding and include draft tokens.
- **`PIECEWISE` decode** can be a successful fallback. In this example the seven-request batch exceeds the six-request limit. Increasing that limit could let it use a full graph.
- **`NONE`** means no replay. Here 27 tokens exceed the shared limit of 24. Increasing that limit could cover the step with a piecewise graph. Steps within the limits can also run without replay, for example when an encoder-decoder model schedules new encoder inputs.

Use `VLLM_LOGGING_LEVEL=DEBUG` to see step counts by padded size. If a frequent batch wastes many positions, add a capture size near that batch. Compare startup time, graph memory and KV cache capacity before and after changing the sizes. More graphs can leave less memory for the KV cache.

### Prometheus metrics

When statistics logging is enabled, the server exposes two metrics on `/metrics` even without `--cudagraph-metrics`. Both have `runtime_mode` and `batch` labels and cover the target model's forward pass only.

- `vllm:cudagraph_step_tokens` is a histogram of unpadded tokens per step. Its `_count` counts steps and its `_sum` counts tokens.
- `vllm:cudagraph_padding_tokens_total` counts tokens added to fit captured sizes or align data-parallel ranks.

To measure the fraction of steps that ran without replay over the last minute, use the step counts.

```promql
sum(rate(vllm:cudagraph_step_tokens_count{runtime_mode="NONE"}[1m]))
  / sum(rate(vllm:cudagraph_step_tokens_count[1m]))
```

To count steps without replay above a 2,048-token limit over a benchmark interval, subtract the cumulative bucket at that limit from the total.

```promql
sum(increase(vllm:cudagraph_step_tokens_count{runtime_mode="NONE"}[$range]))
  - sum(increase(vllm:cudagraph_step_tokens_bucket{runtime_mode="NONE", le="2048.0"}[$range]))
```

The `le` value must match a bucket boundary. To add a boundary, use `--custom-histogram-buckets` with the `iteration_tokens` family. This also sets the buckets for `vllm:iteration_tokens_total`.
