# CUDA Graphs

During decode, the CPU can spend as much time launching small GPU kernels as the GPU spends running them. A CUDA graph records a sequence of GPU operations once and lets the CPU launch the whole sequence with a single replay.

In 2024, [vLLM V1](https://github.com/vllm-project/vllm/pull/10058) introduced [piecewise CUDA graphs](https://github.com/vllm-project/vllm/pull/9715) to reduce this CPU overhead even when attention runs eagerly. A single replay can launch all the kernels between two consecutive attention calls.

## Motivation

Full CUDA graphs are widely supported for single-token decode, while support for prefill and mixed batches varies across attention backends. A full graph replaces per-layer graph launches and eager attention calls with one replay. When attention cannot be captured, piecewise graphs still let vLLM replay the surrounding work.

With `FULL_AND_PIECEWISE`, vLLM captures both kinds of graphs and selects the replay mode **for each batch**.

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

With `cudagraph_mode=PIECEWISE`, both batches replay the same graphs A and B. Attention runs eagerly between them and uses the request boundaries for the current batch.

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

In a stack of layers, graph B can continue through the next layer's input projection until it reaches the next attention call.

Now switch to `FULL_AND_PIECEWISE`. If the runner has captured a full graph for 128 single-token decode requests, it replays that graph once, including attention. The 128-token prompt still uses graphs A and B.

## How piecewise replay works without compilation

**CUDA graph replay and model compilation are separate decisions.** With breakable CUDA graphs, vLLM sets `CompilationConfig.mode` to `NONE` and can still use `cudagraph_mode=FULL_AND_PIECEWISE`.

With piecewise compilation, the compiler splits the model around operations such as attention. With **breakable CUDA graphs**, the model author marks these operations with [`@eager_break_during_capture`][vllm.compilation.breakable_cudagraph.eager_break_during_capture]. vLLM discovers the boundaries as it runs the forward pass, without invoking `torch.compile`.

During piecewise capture, vLLM builds an ordered list of calls to run on each replay. Here is how that list grows when the forward pass reaches a marked attention operation.

```text
During capture                         Saved calls, in replay order

Start capturing graph A                []
          |
Reach attention and end graph A        [replay A]
          |
Run attention eagerly                  [replay A, call attention]
          |
Start capturing graph B                [replay A, call attention]
          |
Finish the forward pass and end B      [replay A, call attention, replay B]
```

On replay, vLLM invokes the saved calls in order, including the Python call to attention. During full capture, the decorator leaves the graph intact.

### What stays fixed during replay?

A captured kernel reads and writes the same memory addresses on every replay. The values at those addresses can change. Before replay, the runner writes new token IDs and positions into persistent input buffers. In a full graph, attention can read the current batch's request boundaries from a buffer that the runner updates in the same way.

The same rule applies where the graph breaks. Attention must write its output into the buffer that graph B recorded as its input. Returning a newly allocated tensor would leave graph B reading the old address.

Python code inside a captured region runs only during capture. Put work that must run on every piecewise replay inside the eager call. For example, when a layer also transfers KV cache, place `@eager_break_during_capture` outside `@maybe_transfer_kv_layer` so the wait and save hooks run on every replay.

## How the runner chooses a graph

The **query length** is the number of new tokens a request contributes to this forward pass. Ordinary decode usually contributes one token per request. In speculative decoding, the target model can process that token and two proposed tokens together. This gives each request a query length of `q = 1 + 2 = 3`.

Suppose [Model Runner V2 (MRV2)](model_runner_v2.md) uses `FULL_AND_PIECEWISE` on a single GPU. The runner captures two sets of graphs.

- **Decode capture sizes** specify how many requests a graph holds at a given query length. At `q = 3`, a full graph for six requests holds 18 tokens.
- **Prefill capture sizes** specify how many tokens a graph holds. In this configuration, vLLM uses these sizes for piecewise graphs that can serve prefill, mixed batches and decode batches that outgrow the full graphs.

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

With seven decode requests at `q = 3`, the largest full graph is too small. The 21 tokens fit the piecewise graph captured at the 24-token prefill size. With nine requests, the 27 tokens exceed both limits and the runner executes the forward pass without graph replay.

## Configuration and runtime modes

**Capture sizes** determine which batch shapes a graph can hold. The **runtime mode** describes how the runner executes a step. It replays the entire forward pass (`FULL`), replays segments around eager operations (`PIECEWISE`), or runs without replay (`NONE`).

The default mode of vLLM is `FULL_AND_PIECEWISE`. Model and backend constraints can change the effective mode. Each [`cudagraph_mode`][vllm.config.compilation.CUDAGraphMode] setting maps batch types to runtime modes. If no compatible graph fits, the runner uses `NONE`.

| `cudagraph_mode` | Uniform decode | Prefill or mixed batch |
| --- | --- | --- |
| `FULL_AND_PIECEWISE` | `FULL` with `PIECEWISE` fallback | `PIECEWISE` |
| `FULL_DECODE_ONLY` | `FULL` | `NONE` |
| `FULL` | `FULL` | `FULL` |
| `PIECEWISE` | `PIECEWISE` | `PIECEWISE` |
| `NONE` | `NONE` | `NONE` |

`FULL_AND_PIECEWISE` and `FULL_DECODE_ONLY` use the decode capture sizes for uniform decode. In the seven-request example above, `FULL_AND_PIECEWISE` falls back to the 24-token piecewise graph, while `FULL_DECODE_ONLY` runs without replay. In `FULL` and `PIECEWISE` modes, all batches use the prefill capture sizes, including uniform decode batches.

The model architecture and platform determine the default capture path. For example, Qwen3.5 on NVIDIA GPUs uses breakable CUDA graphs by default. Vision encoders have [a separate capture path](cuda_graphs_multimodal.md).

### What the attention backend must support

A full graph must be valid for every attention layer it captures. For a model with multiple attention backends, vLLM uses the most restrictive [`AttentionCGSupport`][vllm.v1.attention.backend.AttentionCGSupport] reported by their metadata builders for the current configuration.

| Support level | Batches eligible for full capture | Examples on NVIDIA GPUs |
| --- | --- | --- |
| `ALWAYS` | All batches, including prefill and mixed batches | FlashAttention 3 and 4, Triton Attention, FlashInfer MLA, Qwen GDN (with FlashInfer GDN prefill and fused CUDA prefill conv) |
| `UNIFORM_BATCH` | Decode with equal query lengths, including multi-token verification | FlashAttention 2, FlashMLA, GDN (other configs), Mamba2 |
| `UNIFORM_SINGLE_TOKEN_DECODE` | Decode with one token per request | FlashInfer with decode context parallelism |
| `NEVER` | None | Default for builders that declare no support |

The same backend can report different levels. For example, FlashInfer can report `UNIFORM_BATCH` for causal attention with its native FlashAttention 2 decode path. With decode context parallelism across multiple ranks, it reports `UNIFORM_SINGLE_TOKEN_DECODE`.

Qwen GDN layers can report `ALWAYS` and use token-keyed, variable-length `FULL` graphs with FlashInfer GDN prefill and the fused CUDA prefill convolution. This requires NVIDIA Hopper (SM90) or Blackwell (SM100) GPUs, BF16 activations and convolution state, 128-dimensional key/value heads, width-4 SiLU convolution, and a full-attention backend supporting `ALWAYS` (such as FA3/FA4). For example, use `--attention-backend FLASH_ATTN --compilation-config '{"cudagraph_mode":"FULL"}'`. Unsupported combinations retain the normal CUDA graph fallback policy. Batch invariance, speculative decoding, ReplaySSM and RecoverSSM do not use this path.

The same GDN chunk kernel handles prefill, decode and mixed batches, so `FULL` is intended for prefill-heavy workloads; `FULL_AND_PIECEWISE` retains the specialized decode path and may be faster for small decode batches. Steps exporting Mamba prefix-cache checkpoints run eagerly, while subsequent prefix-cache hits can replay FULL graphs. This execution mode does not itself configure or validate disaggregated KV transfer.

For a disaggregated deployment with a connector that supports both attention KV and GDN state transfer, enable `FULL` on the prefill instance and leave the decode instance's graph mode at its default. Configure the connector separately using the [disaggregated prefill guide](../features/disagg_prefill.md). This preserves the decode instance's specialized GDN path; it does not guarantee identical decode latency when faster prefill changes decode batch formation.

Set `max_num_seqs` to suit the intended concurrency: larger graph request capacities can increase padding work even at the same token budget. Keep capture sizes equal when comparing graph modes, and ensure there are enough Mamba cache blocks for the configured request capacity. Prefix-cache checkpoint export still requires eager execution, so do not assume every prefill step or every long cold request benefits from FULL replay.

If a backend supports full capture only for uniform decode, vLLM can resolve `FULL` to `FULL_AND_PIECEWISE` or `FULL_DECODE_ONLY`. Some combinations fail at startup, such as requesting `FULL` with a backend that reports `NEVER`. See [`resolve_cudagraph_mode_and_sizes`][vllm.config.compilation.CompilationConfig.resolve_cudagraph_mode_and_sizes] for the resolution rules.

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
- **At execution**, the manager replays a full graph directly. For breakable piecewise execution, the [wrapper][vllm.compilation.breakable_cudagraph.BreakableCUDAGraphWrapper] runs the saved sequence of graph segments and eager calls. In `NONE`, the runner calls the model without replay.

## Usage guide

MRV2 lets you configure prefill and decode capture sizes independently. If you set a size list or a cap for only one, the other keeps its defaults.

- **Prefill capture sizes** are measured in tokens. Set `prefill_cudagraph_capture_token_sizes` for an explicit list or `max_prefill_cudagraph_capture_tokens` to cap the default sizes.
- **Decode capture sizes** are measured in requests for uniform decode. Set `decode_cudagraph_capture_request_sizes` for an explicit list or `max_decode_cudagraph_capture_requests` to cap the default sizes.

Pass a [`CompilationConfig`][vllm.config.compilation.CompilationConfig] to `LLM` or use `--compilation-config` with `vllm serve`. This example uses the two size lists from the walkthrough and enables multi-token prediction (MTP) with two draft tokens. The target model captures uniform decode graphs at `q = 3`. Without `--speculative-config`, ordinary decode uses `q = 1`.

```bash
vllm serve Qwen/Qwen3.5-0.8B \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' \
    --cudagraph-metrics \
    --compilation-config '{
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "decode_cudagraph_capture_request_sizes": [2, 4, 6],
        "prefill_cudagraph_capture_token_sizes": [8, 16, 24]
    }'
```

`max_decode_cudagraph_capture_tokens` also limits the token cost of each decode graph. For example, a budget of 15 tokens allows at most five requests at `q = 3`, even if the request limit is six.

In a [disaggregated prefill](../features/disagg_prefill.md) deployment, a prefill-only instance can skip capturing decode graphs. Passing the following value to `--compilation-config` keeps the default prefill sizes and avoids spending startup time and GPU memory on unused decode graphs.

```json
{"decode_cudagraph_capture_request_sizes": []}
```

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
- **`PIECEWISE` decode** is a fallback for the seven-request batch. Extending `decode_cudagraph_capture_request_sizes` to `[2, 4, 6, 8]` lets it use the full graph for eight requests. Both graphs hold 24 tokens, so the padding stays the same.
- **`NONE`** means no replay. The nine-request batch has 27 tokens. Extending `prefill_cudagraph_capture_token_sizes` to `[8, 16, 24, 32]` lets it use the 32-token piecewise graph. Steps within the limits can also run without replay, for example when an encoder-decoder model schedules new encoder inputs.

When you specify a list, raising its cap alone does not add capture sizes.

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

To count steps without replay that exceeded 2,048 tokens in the last five minutes, subtract the cumulative bucket at that limit from the total.

```promql
sum(increase(vllm:cudagraph_step_tokens_count{runtime_mode="NONE"}[5m]))
  - sum(increase(vllm:cudagraph_step_tokens_bucket{runtime_mode="NONE", le="2048.0"}[5m]))
```

The `le` value must match a bucket boundary. To add a boundary, use `--custom-histogram-buckets` with the `iteration_tokens` family. This also sets the buckets for `vllm:iteration_tokens_total`.
