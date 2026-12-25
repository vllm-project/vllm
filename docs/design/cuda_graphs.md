# CUDA Graphs

A CUDA graph records GPU work so the CPU can launch it again with a single replay. This is especially useful during decode, when launching many small kernels can take as much time as running them.

New models such as Qwen3.5 on NVIDIA GPUs use **breakable CUDA graphs** by default. vLLM captures GPU work directly from the model's forward pass without running `torch.compile`. It can replay the entire forward pass or leave selected operations, such as attention, free to run different kernels on each step.

Two batches each have five requests and 15 new tokens. Why might vLLM pad one to 18 tokens and replay the whole forward pass, but pad the other to 16 and run attention separately?

The answer depends on **what the graph captured** and **which parts of the batch can change at replay**. This page follows the target model's decoder through [Model Runner V2 (MRV2)](model_runner_v2.md). Vision encoders have [a separate capture path](cuda_graphs_multimodal.md).

## What stays fixed during replay?

Consider one layer with a projection on each side of attention. During capture, vLLM runs the Python code that launches the GPU operations. The graph records the operations and the memory addresses they use. On replay, the GPU reads new values from those same addresses. Python decisions made during capture do not run again.

```text
                           captured once
                 +------------------------------+
                 |                              |
input buffer --> projection --> attention --> projection --> output buffer
     ^                                                            |
     |                                                            v
write new values                                           read new results
```

For example, the token IDs and positions can change on every step. The runner writes them into persistent buffers before replay. If attention chooses a different kernel for a prompt chunk than for a decode token, changing those buffer contents alone cannot change the captured kernel.

### How piecewise replay works without compilation

The model author marks operations that need to make a fresh decision on each step with [`@eager_break_during_capture`][vllm.compilation.breakable_cudagraph.eager_break_during_capture]. During piecewise capture, vLLM ends the current graph at each marked operation, runs the operation eagerly and starts a new graph. It saves the eager call alongside the graph segments, in order.

```text
                    projection        attention         projection
                         |                |                  |
FULL                [-------------- one graph -------------------]

PIECEWISE capture   [  graph A  ]     eager call       [  graph B  ]
                         |                |                  |
PIECEWISE replay    replay A  ---->  call attention  ---->  replay B
                                          |
                                 current step's metadata
```

The eager call runs on every replay and can choose a kernel using the current attention metadata. Its output must land in the buffer that graph B recorded as its input. Returning a newly allocated tensor from Python would leave graph B reading the old address.

For a model author, this determines where to place a break. Put any Python work needed on every step inside the eager call. For example, when a layer also transfers KV cache, place `@eager_break_during_capture` outside `@maybe_transfer_kv_layer` so the wait and save hooks run on every piecewise replay. The decorator does not split a `FULL` capture.

**CUDA graph replay and model compilation are separate decisions.** On the breakable path, vLLM sets `CompilationConfig.mode` to `NONE` and can still use `cudagraph_mode=FULL_AND_PIECEWISE`. The model architecture and platform determine the default capture path. Models that use [`torch.compile`](torch_compile.md#cudagraph-capture) can also replay piecewise graphs around operations excluded by the compiler.

## How the runner chooses a graph

The **query length** is the number of new tokens a request contributes to this forward pass. Ordinary decode usually contributes one token per request. In speculative decoding, the target model can process that token and two proposed tokens together. This gives each request a query length of `q = 1 + 2 = 3`.

Suppose the runner uses `FULL_AND_PIECEWISE` on a single GPU. For uniform decode, attention expects a fixed number of positions per request. The runner captures full graphs for several **request counts** at that query length. The projections on either side of attention operate on individual tokens, so their graphs only need a **total token count**.

```text
FULL decode, q = 3        2 requests     4 requests     6 requests
                              |              |              |
                          6 tokens       12 tokens      18 tokens

PIECEWISE                 8 tokens       16 tokens      24 tokens
```

The runner pads each batch to fit a captured size. The extra positions do no useful work. Here is how the two 15-token batches fit.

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

| Support level | Batches eligible for full capture |
| --- | --- |
| `ALWAYS` | Including prefill and mixed batches |
| `UNIFORM_BATCH` | Decode with equal query lengths, including multi-token verification |
| `UNIFORM_SINGLE_TOKEN_DECODE` | Decode with one token per request |
| `NEVER` | None |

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
