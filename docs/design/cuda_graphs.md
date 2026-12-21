# CUDA Graphs

This write-up introduces the new CUDA Graphs modes in vLLM v1 beyond previous [torch.compile integration](torch_compile.md). To summarize, we:

1. Added flexible `cudagraph_mode` configuration
2. Made full CUDA Graphs support orthogonal to compilation
3. Introduced a central controller that picks the desired runtime mode and CUDA Graphs per batch automatically

In this document we will discuss the:

* [Motivation](#motivation)
* [CUDA Graphs modes](#cudagraphmodes)
* [Detailed design](#detailed-design)
* [Example usage of the different CUDA Graphs modes](#usage-guide)
* [Vision Encoder (ViT) CUDA Graphs](cuda_graphs_multimodal.md)

!!! note
    In this document, we refer to pure decode (`max_query_len=1`) or speculative decode (`max_query_len =1+num_spec_tokens`) as **uniform decode** batches, and the opposite would be **non-uniform** batches (i.e., prefill or mixed prefill-decode batches).

!!! note
    The following contents are mostly based on the last commit of <https://github.com/vllm-project/vllm/pull/20059>.

## Motivation

Initial piecewise compilation was built to allow piecewise cudagraph capture, excluding cudagraph-unsupported operations (mainly attention). This allowed some speedup from cudagraphs while maintaining compatibility with all attention backends. We later added support for "full cudagraphs" by not compiling piecewise, so that we could further reduce the latency in cases where attention supported cudagraphs. However, this tight coupling between compilation and cudagraph capture led to an all-or-nothing experience with little flexibility. Many attention backends also weren’t ready for unified "full" CUDA Graphs capture (e.g., only FlashAttention 3 supports it currently) or only support CUDA Graphs for pure decode batches (e.g., Flashinfer, FlashMLA, and Mamba, etc.). That led to confusing performance/compatibility tradeoffs, inconsistent CUDA Graphs support, and increasingly complex code structure.

This led us to seek a more fine-grained CUDA Graphs solution with the following features:

* Explicitly aware of CUDA Graphs for prefill/mixed or (uniform-)decode batch and capture them separately.
* Separate CUDAGraph capture logic from compilation (as much as feasible) for feature orthogonality, which suggest:
    * Capturing piecewise and full cudagraphs using the same compiled graph, and
    * Full cudagraph capture without compilation.
* Dispatch between full and piecewise cudagraph at runtime depending on batch composition.
* Centralized control of CUDAGraph behavior for reduced code complexity and allowed more extendibility.

These features allow the most flexibility for cudagraph capture and compilation for all kinds of startup/performance tradeoffs and feature support.

## `CudagraphModes`

[CUDAGraphMode][vllm.config.compilation.CUDAGraphMode] is the single knob you tune in `CompilationConfig.cudagraph_mode`:

* `NONE` — turn CUDA Graphs off. Good for debugging.
* `PIECEWISE` —  a single-mode strategy (and past default). It is the most flexible: attention or other CUDA Graphs-incompatible operations stay eager, everything else goes into CUDA Graphs. Requires piecewise compilation.
* `FULL` — a single-mode strategy, which only captures full CUDA Graphs for non-uniform batches, then uniform-decode batches reuse the CUDA Graph of non-uniform batch of the same batch_size, since they are compatible; can be good for small models or workloads with small prompts.
* `FULL_DECODE_ONLY` — full CUDA Graph for uniform decode, no cudagraph for prefill/mixed etc.; suitable for decode instances in a P/D setup where prefill is not as important, this way we can save the memory needed for `PIECEWISE` CUDA Graphs.
* `FULL_AND_PIECEWISE` — (default mode) full CUDA Graph for uniform decode, piecewise CUDA Graphs for others; generally the most performant setting, especially for low latency with small models or MoEs, but also requires the most memory and takes the longest to capture.

Defaults: If you’re on v1 with piecewise compilation, we default to `FULL_AND_PIECEWISE` for better performance, (for pooling models, it's still `PIECEWISE`). Otherwise, e.g. if piecewise compilation unavailable, we default to `NONE`.

While `NONE` , `PIECEWISE`, and `FULL` are single-mode configurations and simply equivalent to past implementations of eager execution, piecewise CUDA Graphs, and full CUDA Graphs respectively, `FULL_DECODE_ONLY` and `FULL_AND_PIECEWISE` are newly appended dual-mode configurations, which require dispatching to switch between concrete runtime modes according to runtime batches dynamically.

!!! note
    Here, the single-modes `NONE`, `PIECEWISE`, and `FULL` are treated as the runtime modes for CUDA Graphs dispatching. If using a dual-mode, the dispatcher will always dispatch to one of its member modes (plus a potential `NONE` if no suitable CUDA Graph available), depending on the batch composition.

!!! note
    Not all CUDA Graph modes are compatible with every attention backend. We automatically "downgrade" modes to the closest supported mode. For example, if a backend only supports CUDA Graphs for pure decode/uniform batches, we convert `FULL` to `FULL_AND_PIECEWISE` if piecewise compilation is enabled, and `FULL_DECODE_ONLY` otherwise.

## Detailed Design

### Overview

The new CUDA Graphs logic is built on top of piecewise compilation and supports dual CUDA Graphs runtime mode switching. The system contains the following core components:

* [CUDAGraphWrapper][vllm.compilation.cuda_graph.CUDAGraphWrapper]: wrapper that handles CUDAGraph capture & replay on the wrapped callable
* [CudaGraphManager][vllm.v1.worker.gpu.cudagraph_utils.CudaGraphManager]: the central controller that captures a runner's CUDA Graphs and handles dispatching between them.
* [CUDAGraphMode][vllm.config.compilation.CUDAGraphMode]: enum describing the supported and runtime modes (introduced above).
* [BatchDescriptor][vllm.forward_context.BatchDescriptor], serving as a unique representation of the runtime batch used for dispatching.

See the following figures for a quick comparison between the previous and current design patterns of CUDA Graphs with inductor compilation. We can see that previously the CUDA Graphs logic and compilation logic were tightly coupled into the vllm `PiecewiseBackend`, and CUDA Graphs was implicitly dispatched by `batch_size` idly. Now the CUDA Graphs logic is separated into the `CUDAGraphWrapper` class, responsible for both full and piecewise CUDA Graphs abilities, and dispatching is **explicitly** done via **runtime mode** plus the `BatchDescriptor` as the **dispatch key** via `CudagraphDispatcher`.

**Before:**

![previous_design](../assets/design/cuda_graphs/previous_design.png)

**After:**

![new_design](../assets/design/cuda_graphs/current_design.png)

### `BatchDescriptor`

[BatchDescriptor][vllm.forward_context.BatchDescriptor] is a component within `ForwardContext`, alongside the CUDA Graphs runtime modes, serving as the core structure for dispatching keys at runtime. The prototype is:

```python
class BatchDescriptor(NamedTuple):
    num_tokens: int
    num_reqs: int
    uniform: bool = False
```

where `num_tokens` can be the padded token length, and `uniform` indicates if all the requests have the same query lengths. Many attention backends only support full cudagraphs when the batches are uniform; pure decode batches are uniform but may not be query length 1 (i.e. `num_tokens == num_reqs`), this occurs in the validation pass of spec-decode where "decode" batches will have a query length of  `1+num_spec_tokens`.

The goal of this structure is to uniquely identify a (padded) batch with minimal possible items corresponding to a CUDA Graphs item.

!!! note
    The prototype of `BatchDescriptor` may be extended for more general situations in the future, e.g., include more items, like `uniform_query_len` to support multiple different uniform decode lengths settings (<https://github.com/vllm-project/vllm/pull/23679>), or other modifications needed to support CUDA Graphs for models whose inputs are not necessarily token length aware (for example, some multi-modal inputs).

### `CudaGraphManager`

A [CudaGraphManager][vllm.v1.worker.gpu.cudagraph_utils.CudaGraphManager] captures the CUDA Graphs of one runner and dispatches each batch to one of them. Uniform decode batches take graphs keyed by request count (`decode_cudagraph_capture_request_sizes`), and other batches take graphs keyed by token count (`prefill_cudagraph_capture_token_sizes`).

Its `dispatch()` method takes the batch's shape and returns the graph to run it with: a uniform decode batch takes the smallest decode graph of its query length that covers it, and any other batch takes the smallest compatible token-keyed graph. If no graph fits, it returns a descriptor with `CUDAGraphMode.NONE` for eager execution.

### `CUDAGraphWrapper`

A [CUDAGraphWrapper][vllm.compilation.cuda_graph.CUDAGraphWrapper] instance wraps a runnable and simply mimics the runnable with appended CUDA Graphs abilities. Each wrapper instance is bound to a specific `runtime_mode`, which is restricted to `PIECEWISE` and `FULL` mode, and takes responsibility for capturing/replaying and passing through (directly calling) the runnable.  At runtime, each wrapper would:

1. inspect the runtime_mode and batch_descriptor(dispatching key) from the global forward context.
2. If runtime_mode is `NONE` or runtime_mode does not match the mode of the wrapper, just call the runnable directly.
3. Otherwise, i.e., the runtime_mode matches the mode of the wrapper, the wrapper will perform CUDA Graphs capture (if key does not exist, create
a new entry and cache it) or replay (if key exists in the cache).

The above steps are based on the assumption that the CUDA Graphs wrapper would directly trust what’s in the forward context (controlled by the manager). This lets us simplify and centralize the logic, reducing the complexity as well as the risk of mismatched state between the wrappers and the dispatcher. It also allows reusing the wrapper class for both `FULL` and `PIECEWISE` runtime modes. See the implementation [here](https://github.com/vllm-project/vllm/blob/f751e50b7a2aae3110d83ed0d88202fc91b3e78a/vllm/compilation/cuda_graph.py#L106).

#### Nested Wrapper design

The core mechanism of making a full CUDA Graphs and piecewise CUDA Graphs coexist and compatible is the nested CUDA Graphs wrapper design, building on top of piecewise compilation with only a single piecewise FX graph.  We wrap a FULL mode wrapper outside the entire model for the full CUDA Graphs functionality; meanwhile, each piecewise backend is wrapped via a `PIECEWISE` mode wrapper inside the compilation.

The flow chart below should clearly describe how it works.
![wrapper_flow](../assets/design/cuda_graphs/wrapper_flow.png)

Therefore, for a `FULL` runtime mode, it is safe to capture/replay a full CUDA Graph since the piecewise wrapper is not activated. The situation is similar for `PIECEWISE` mode, as there are no conflicts between the `FULL` mode wrapper and `PIECEWISE` mode wrappers.  For the `NONE` runtime mode, both `FULL` and `PIECEWISE` wrappers would not be activated, so we simply fall through to eager execution.

### Full CUDA Graph capturing & warm-up

`CudaGraphManager` uses runtime mode `NONE` for warmup and `FULL` for its own FULL capture; the in-model wrappers are PIECEWISE-scoped, so they run eagerly inside it. For full CUDA Graph capture, we explicitly capture different cases (i.e., prefill/mixed batch or uniform_decode batch) by properly setting attention metadata to make sure the underlying attention backends launch the desired kernel routines. To distinguish prefill/mixed batch or uniform_decode batch, the most important property is the `max_query_len` in attn_metadata (true for most attention backends). We set it to the desired `uniform_query_len` for uniform_decode otherwise we make it just the `num_tokens` for a non-uniform_decode batch.

The CUDA Graphs wrapper no longer manages the warm-up logic. The warm-up process is now controlled directly by the GPU model runner, where the `NONE` runtime mode is assigned to play an eager execution for warm-up. When warming up for a full CUDA Graph, it is also important to explicitly run attention during the warmup `dummy_run` call.

## CUDA Graphs Compatibility of Attention Backends

To signal the CUDA Graphs compatibility of the attention backends, we introduce a new enum type [AttentionCGSupport][vllm.v1.attention.backend.AttentionCGSupport], which is an enum type that tracks the capability of the attention backend to support CUDA Graphs. The value is sorted in the order of the capability, i.e., `ALWAYS`> `UNIFORM_BATCH`> `UNIFORM_SINGLE_TOKEN_DECODE`> `NEVER`.

```python
class AttentionCGSupport(enum.Enum):
    """Constants for the CUDA Graphs support of the attention backend"""

    ALWAYS = 3
    """CUDA Graphs always supported; supports mixed-prefill-decode"""
    UNIFORM_BATCH = 2
    """CUDA Graphs supported for batches that only contain query lengths that are
    the same, this can be used for spec-decode 
        i.e. "decodes" are 1 + num_speculative_tokens"""
    UNIFORM_SINGLE_TOKEN_DECODE = 1
    """CUDA Graphs supported for batches that only contain query_len==1 decodes"""
    NEVER = 0
    """NO CUDA Graphs support"""
```

Suppose we have hybrid attention backends (e.g., in mamba mixer models). In that case, we seek the minimum capability of all backends to determine the final capability of the model, and we might resolve the incompatible CUDA Graphs mode by downgrading the mode to the best fit one. For example, downgrading `FULL` mode to `FULL_AND_PIECEWISE` mode if the minimum capability is `UNIFORM_BATCH`, or `PIECEWISE` mode if the minimum capability is `NEVER` for -O3 compilation mode. For the complete fallback policy, please see the code for [this][vllm.config.compilation.CompilationConfig.resolve_cudagraph_mode_and_sizes].

Variable-length decode batches, where each request carries a different number of query tokens read from the device `query_start_loc` (as in adaptive verification), are declared separately and not ordered against the enum: `AttentionMetadataBuilder.get_varlen_cudagraph_max_query_len()` returns the largest per-request query length a FULL decode graph can replay. It returns `None` for builders reporting `ALWAYS`, which replay any batch, and for builders that cannot replay variable-length batches; FlashInfer returns `1 + num_speculative_tokens` when its TRTLLM-GEN varlen decode path is active. Batches with a prefill never replay these graphs.

The following table lists backends that support full CUDA Graphs at the time of writing.

| Attention Backend | cudagraph_support | Comments |
| :---------------- | :---------------- | :------- |
| FlashAttention v2 | `UNIFORM_BATCH` | Actually `ALWAYS` but workaround to fallback to `FULL_AND_PIECEWISE` for performance reason |
| FlashAttention v3 | `ALWAYS` | has unified routine for both batches, so `FULL` mode is good |
| Triton Attention | `ALWAYS` | prefer `FULL_AND_PIECEWISE` since it has different kernels for prefill/mixed and pure decode batches |
| AITER FlashAttention | `UNIFORM_BATCH` | |
| FlashInfer | `UNIFORM_SINGLE_TOKEN_DECODE` | Will be set to `UNIFORM_BATCH` when using TRTLLM attention on Blackwell |
| FlashMLA | `UNIFORM_BATCH` | |
| FlashInferMLA | `UNIFORM_BATCH` | |
| FlashInferMLASparse | `UNIFORM_BATCH` | |
| AITER MLA | `UNIFORM_SINGLE_TOKEN_DECODE` | |
| CUTLASS MLA | `UNIFORM_SINGLE_TOKEN_DECODE` | |
| Mamba attention | `UNIFORM_SINGLE_TOKEN_DECODE` | |

Unlisted backends are all declared as `NEVER`.

## Usage guide

Now the CLI is directly using the uppercase string of cudagraph_mode for compilation_config: `--compilation-config '{"cudagraph_mode": "..."}'`, where `...` should be one of `NONE`, `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY`, and `FULL_AND_PIECEWISE`. Note that all `PIECEWISE` related modes require piecewise compilation, and all `FULL` related modes need CUDA Graphs support of attention backends. For example:

```bash
vllm serve --model meta-llama/Llama-3.1-8B-Instruct --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
```

### Python examples

```python
import os
os.environ.setdefault("VLLM_LOGGING_LEVEL", "DEBUG")

import vllm
from vllm.config import CUDAGraphMode

compilation_config = {"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}
model = vllm.LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    dtype="auto",
    compilation_config=compilation_config,
)
sampling_params = vllm.SamplingParams(
    temperature=0,  # greedy decoding
    max_tokens=1024,
)
outputs = model.generate(
    ["My name is John and"],
    sampling_params=sampling_params,
)
```

### Runtime CUDA graph capture

`runtime_cudagraph_config` lets vLLM capture extra FULL decode graphs while serving. It targets the decode batches that recur at shapes the startup grid pads. It is **off by default**.

A deployment can start from a coarse capture grid, which is fast to capture and uses little memory, and still replay exact-size graphs for the batch sizes its traffic actually produces.

```bash
vllm serve Qwen/Qwen3.5-9B --max-num-seqs 1024 \
  --compilation-config '{"cudagraph_capture_sizes": [1,2,4,8,16,32,64,128,256,512,1024],
    "runtime_cudagraph_config": {"enabled": true}}'
```

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `False` | Enable runtime capture. |
| `policy` | `"cap"` | Which graphs to capture and evict: `"cap"`, `"frequency"`, or the qualified name of a `RuntimeGraphPolicy` subclass. |
| `max_graphs` | derived | Most runtime graphs alive at once: by default the decode batch sizes the startup grid skips up to `max_num_seqs`, at most 64 and no more than fit in 5% of device memory. Reserved out of the KV cache. |
| `policy_kwargs` | `{}` | Passed to the policy, e.g. `{"min_misses": 4}` or `frequency`'s `decay_steps`, `admission_threshold` and `evict_interval`. |

How it works:

* Each step, the graph manager tells the policy which exact graph a padded decode batch would ideally replay.
* Between steps, it applies the policy's capture and evict actions. Capture goes through the same path as startup capture. A graph is evicted only after its replacement is captured, and a shape that fails to capture is not retried.
* Policies must be deterministic functions of what they observe. Every TP/PP rank sees the same batches, so ranks agree without coordination.
* Policies that evict get a private memory pool per graph, so eviction never frees memory that other graphs replay.

Choosing a policy:

| policy | captures | evicts | use for |
| --- | --- | --- | --- |
| `cap` | recurring shapes, until `max_graphs` | never | the default; runtime graphs share the startup memory pool, so it uses the least memory and never churns |
| `frequency` | recurring shapes | least frequently used, with decaying counts and at most one eviction per `evict_interval` (512) observations | traffic whose shapes shift over time; it needs its own memory pool per graph |

Things to expect:

* Capture is synchronous at a step boundary. Each new graph costs one device sync plus tens of milliseconds, on the step that triggers it.
* Graphs are only ever narrower than the startup graph they replace. Batches wider than the startup sizing still run eager. Without a startup FULL decode graph of at least two requests (e.g. with `cudagraph_mode=PIECEWISE`), runtime capture turns itself off with a warning.
* CUDA only. Not supported with data parallelism, elastic EP, EPLB, HiSparse, varlen decode (adaptive verification), sleep mode or explicitly enabled specialized decode (`--monokernel` or `decode_backend=latency_specialized`). Enabling it there is an error.
* The probed per-graph cost includes state a backend keeps per batch size (e.g. FlashInfer decode wrappers). `frequency` does not free that state when it evicts a graph; `cap` tries at most `max_graphs` sizes (a size that fails to capture uses up a slot), so its reserve covers it.
* Captures and evictions are logged at INFO (`Captured runtime CUDA graph ...`).

### Piecewise compilation and full graph custom passes (attention fusion)

Unfortunately, some custom compile passes have to see the whole graph to be effective and hence aren't compatible with piecewise compilation. This includes `AttnQuantFusionPass`. As a short-term solution, we automatically disable piecewise compilation (by setting `splitting_ops=[]`) when attention fusion is enabled. We use CUDA Graph modes `FULL` or `FULL_DECODE_ONLY` (depending on backend support). However, this leads to another optimization incompatibility and confusing performance tradeoffs.

Long term, we've added the ability to partition the graph in Inductor instead of right after Dynamo. It can be enabled with `CompilationConfig.use_inductor_graph_partition=True` but is currently experimental and only available with `torch>=2.9`. This also increases compilation time as it has to compile the whole graph and cannot reuse piecewise compilation artifacts. Once vLLM supports 2.9, we plan to make this the default approach as it will also speed up piecewise cudagraph capture.

## Checking CUDA graph coverage

A step that replays no CUDA graph runs eagerly: every kernel is launched from Python, so the step is usually bound by host time and can take several times longer than a graph replay. When serving throughput stops scaling with concurrency, check how the steps actually ran before profiling kernels. Start the server with `--cudagraph-metrics`. Every stats logging interval (`VLLM_LOG_STATS_INTERVAL`, 10 s by default), the server then logs one summary of the target model's forward steps:

```text
CUDA graphs: 88 steps, 100.0% eager (configured FULL_AND_PIECEWISE, PIECEWISE prefill graphs up to 512 tokens, FULL decode graphs up to 128 requests):
| Mode | Batch   | Steps | Share | Avg tokens | Max tokens | Padding |
| ---- | ------- | ----- | ----- | ---------- | ---------- | ------- |
| NONE | decode  | 83    | 94.3% | 768        | 768        | 0.0%    |
| NONE | prefill | 5     | 5.7%  | 6243       | 8097       | 0.0%    |
5 of 5 eager steps had more tokens than max_prefill_cudagraph_capture_tokens=512.
```

This interval comes from Qwen4-35B-A3B with MTP (`num_speculative_tokens=3`) on H200, at 192 concurrent requests with prefill graphs limited to 512 tokens.

* **Batch:** `decode` steps hold no prefill and can replay a FULL decode graph. `prefill` steps hold at least one prompt chunk, so only the prefill graphs fit them.
* **Mode:** the graph mode the step replayed. `NONE` means it ran eagerly.
* **Avg tokens** and **Max tokens:** the tokens the target model ran, before padding, speculative tokens included. At query length `q`, a decode step of `n` requests holds `n * q` tokens.
* **Padding:** the share of a graph's tokens that are padding, spent on rows that do no work.

The configured limits are those of [Cudagraph Capture](torch_compile.md#cudagraph-capture). What to look at:

* **`NONE` rows** are the usual cause of a throughput plateau. A step with more tokens than `max_prefill_cudagraph_capture_tokens` fits no prefill graph. If it is also a decode step, it exceeded the FULL decode graph limits too. The last line of the summary counts these steps. In the example, the 768-token decode batches (192 requests × 4 tokens) exceed both the 128-request decode limit and the 512-token prefill limit. Raising `max_prefill_cudagraph_capture_tokens` to 2048 lets them replay PIECEWISE graphs. Long prompt chunks near `max_num_batched_tokens` often stay eager, which costs little while their share is small.
* **`NONE` steps within the limits** ran eagerly for another reason, for example when the batch schedules encoder inputs of an encoder-decoder model.
* **`PIECEWISE` decode rows** are decode batches above the FULL decode graph limits (`max_decode_cudagraph_capture_requests`, `max_decode_cudagraph_capture_tokens`), replaying the prefill graphs instead. This is usually cheap. Wider FULL decode graphs cost graph memory, which comes out of the KV cache.
* **High padding** means the captured sizes are coarse around the batch sizes the workload hits. Explicit `prefill_cudagraph_capture_token_sizes` or `decode_cudagraph_capture_request_sizes` can fit them better.

Any change to capture sizes moves graph memory and startup time, so compare the `Graph capturing finished in ... secs, took ... GiB` line and the KV cache size before and after. With `VLLM_LOGGING_LEVEL=DEBUG`, each interval also logs the step count for every padded size. The `LLM` class disables stats logging by default; pass `disable_log_stats=False` together with `cudagraph_metrics=True`.

The server also exports the same steps on `/metrics` whenever stats logging is enabled, without `--cudagraph-metrics`, labeled by `runtime_mode` and `batch` as in the summary. Like the summary, they cover the target model's forward only, not drafter or encoder graphs:

* `vllm:cudagraph_step_tokens` (histogram): unpadded tokens per step. `_count` counts steps and `_sum` their tokens; the buckets show how many steps exceeded a capture limit.
* `vllm:cudagraph_padding_tokens_total` (counter): padding tokens added to fit steps to the captured sizes, or to the largest data-parallel rank's step.

Being cumulative, they map onto benchmark phases after the fact: scrape them before and after each run, or query the time range of each run. For example, the share of eager steps, and the eager steps over a run with more tokens than `max_prefill_cudagraph_capture_tokens=2048`:

```promql
sum(rate(vllm:cudagraph_step_tokens_count{runtime_mode="NONE"}[1m]))
  / sum(rate(vllm:cudagraph_step_tokens_count[1m]))

sum(increase(vllm:cudagraph_step_tokens_count{runtime_mode="NONE"}[$range]))
  - sum(increase(vllm:cudagraph_step_tokens_bucket{runtime_mode="NONE", le="2048.0"}[$range]))
```

The `le` value must be a bucket boundary. For a limit that is not one, such as 1536, add it with `--custom-histogram-buckets` (family `iteration_tokens`, which also sets the buckets of `vllm:iteration_tokens_total`).

## About the Performance

See the following links for examples:

* [20059#issuecomment-3160858458](https://github.com/vllm-project/vllm/pull/20059#issuecomment-3160858458)
* [20059#issuecomment-3188735226](https://github.com/vllm-project/vllm/pull/20059#issuecomment-3188735226)
* [20059#issuecomment-3219888738](https://github.com/vllm-project/vllm/pull/20059#issuecomment-3219888738)
