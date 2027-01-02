# Optimization and Tuning

This guide covers optimization strategies and performance tuning for vLLM V1.

!!! tip
    Running out of memory? Consult [this guide](./conserving_memory.md) on how to conserve memory.

## Optimization Levels

vLLM provides 4 optimization levels (`-O0`, `-O1`, `-O2`, `-O3`) that allow users to trade off startup time for performance:

- `-O0`: No optimizations. Fastest startup time, but lowest performance.
- `-O1`: Fast optimization. Simple compilation and fast fusions, and PIECEWISE cudagraphs.
- `-O2`: Default optimization. Additional compilation ranges, additional fusions, FULL_AND_PIECEWISE cudagraphs.
- `-O3`: Aggressive optimization. Currently equal to `-O2`, but may include additional time-consuming or experimental optimizations in the future.

For more information, see the [optimization level documentation](../design/optimization_levels.md).

## Faster Startup

Beyond the optimization levels, three mechanisms reduce time-to-first-token on repeated boots of the same (model, config, hardware) combination:

- **Reuse the compile cache.** vLLM persists `torch.compile` artifacts under `VLLM_CACHE_ROOT` (default `~/.cache/vllm`), and the cache directory can be copied between machines or baked into a container image; see the [torch.compile design doc](../design/torch_compile.md). Set `VLLM_FORCE_AOT_LOAD=1` to fail loudly instead of silently recompiling when the cache misses (any change to the model, config, relevant `VLLM_*` environment variables, torch build, or GPU model invalidates it).
- **Skip memory profiling with `--kv-cache-memory`.** On startup, vLLM logs the exact `--kv-cache-memory` value that reproduces the current allocation. Passing it back on the next boot skips the memory-profiling measurement and the CUDA-graph memory estimation pass. Note that this has performance implications: the KV cache is sized to exactly the given value instead of being measured, so a conservative value caps batch concurrency (and therefore throughput), while an optimistic one fails at allocation time. The value is only valid on the same GPU with the same initial free memory; if a boot OOMs after hardware or co-tenant changes, remove the flag to re-profile. On CUDA and ROCm, the flag also turns off the extensible KV cache (see [GPU Memory Utilization](#gpu-memory-utilization)), whose measured sizing already skips the CUDA-graph memory estimation pass.
- **Serve without CUDA graphs using `--enforce-eager`.** Skips both compilation and CUDA-graph capture for the fastest possible startup, at the cost of steady-state decode performance. Useful for development loops and for measuring how much of a boot is compile/capture.

## GPU Memory Utilization

On CUDA and ROCm, vLLM sizes the KV cache from the memory actually free after
CUDA graph capture and warmup (the extensible KV cache, `--enable-extensible-kv-cache`).
It keeps the transient memory it measured free, plus a safety margin, so
`gpu_memory_utilization` defaults to 1.0 there and doesn't need tuning to avoid
out-of-memory errors. Leave it unset unless you need to leave headroom: an explicit
value is a hard cap on everything the instance uses, and anything below 1.0 takes
memory away from the KV cache. vLLM warns at startup when a value above 0.7 keeps
free memory out of the KV cache.

Set it below 1.0 only to leave memory for something vLLM doesn't measure:

- **Other processes on the same GPU**, such as another vLLM instance, a colocated
  training process, or an encoder instance, especially ones that allocate memory after
  vLLM has started. vLLM measures free memory once, after warmup, so it can't see
  later allocations.
- **Unified-memory devices**, such as DGX Spark (GB10) or Jetson, where the CPU and
  the operating system share the same memory.
- **Weight updates**, for example in reinforcement learning. Weight transfer engines
  create their communicators and receive buffers (such as the NCCL backend's packed
  buffers or the [sharded engine](../training/weight_updates/engines/sharded.md)'s receive
  buffers) after the KV cache is sized, and vLLM doesn't reserve memory for them.
  During a pause that cleared the KV cache, a layer-by-layer update that is short of
  memory for the weights borrows the cache's memory, but that check doesn't count
  these buffers.
- **KV connectors that allocate their own device buffers**, which they do after the
  KV cache is sized (for example the HF3FS connector's copy buffers).

Once the KV cache is sized, vLLM limits how much memory PyTorch's caching allocator
may reserve, so that it releases cached blocks rather than taking the memory kept for
other allocations. On ROCm, PyTorch also allocates from
[expandable segments](https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
from then on, so that at that limit it can release free memory even from a block that
is partly in use, instead of failing with fragmented memory. Set
`PYTORCH_ALLOC_CONF=expandable_segments:False` to keep its default segments.

On other platforms (TPU, XPU, CPU and others), and where vLLM falls back to
estimate-based sizing, `gpu_memory_utilization` still sets the fraction of device memory
vLLM uses for weights, activations and the KV cache: it defaults to 0.92, and a higher
value gives a larger KV cache. vLLM falls back, for example, with
`--no-enable-extensible-kv-cache`, `--kv-cache-memory` or `--num-gpu-blocks-override`,
with KV connectors that share or register the KV cache in ways it doesn't support
(LMCache's multi-process connector; NIXL, Mooncake or MoRIIO on ROCm), and with NIXL
within a host that has no IMEX channel.

## Preemption

Due to the autoregressive nature of transformer architecture, there are times when KV cache space is insufficient to handle all batched requests.
In such cases, vLLM can preempt requests to free up KV cache space for other requests. Preempted requests are recomputed when sufficient KV cache space becomes
available again. When this occurs, you may see the following warning:

```text
WARNING 05-09 00:49:33 scheduler.py:1057 Sequence group 0 is preempted by PreemptionMode.RECOMPUTE mode because there is not enough KV cache space. This can affect the end-to-end performance. Increase gpu_memory_utilization or tensor_parallel_size to provide more KV cache memory. total_cumulative_preemption_cnt=1
```

While this mechanism ensures system robustness, preemption and recomputation can adversely affect end-to-end latency.
If you frequently encounter preemptions, consider the following actions:

- Leave `gpu_memory_utilization` unset, or increase it. With the extensible KV cache (the default on CUDA and ROCm) it defaults to 1.0, and a lower value takes memory away from the KV cache; elsewhere it defaults to 0.92 and sets the fraction of device memory vLLM uses. See [GPU Memory Utilization](#gpu-memory-utilization).
- Decrease `max_num_seqs` or `max_num_batched_tokens`. This reduces the number of concurrent requests in a batch, thereby requiring less KV cache space.
- Increase `tensor_parallel_size`. This shards model weights across GPUs, allowing each GPU to have more memory available for KV cache. However, increasing this value may cause excessive synchronization overhead.
- Increase `pipeline_parallel_size`. This distributes model layers across GPUs, reducing the memory needed for model weights on each GPU, indirectly leaving more memory available for KV cache. However, increasing this value may cause latency penalties.

You can monitor the number of preemption requests through Prometheus metrics exposed by vLLM. Additionally, you can log the cumulative number of preemption requests by setting `disable_log_stats=False`.

In vLLM V1, the default preemption mode is `RECOMPUTE` rather than `SWAP`, as recomputation has lower overhead in the V1 architecture.

## Chunked Prefill

Chunked prefill allows vLLM to process large prefills in smaller chunks and batch them together with decode requests. This feature helps improve both throughput and latency by better balancing compute-bound (prefill) and memory-bound (decode) operations.

In V1, **chunked prefill is enabled by default whenever possible**. With chunked prefill enabled, the scheduling policy prioritizes decode requests. It batches all pending decode requests before scheduling any prefill operations. When there are available tokens in the `max_num_batched_tokens` budget, it schedules pending prefills. If a pending prefill request cannot fit into `max_num_batched_tokens`, it automatically chunks it.

This policy has two benefits:

- It improves inter-token latency (ITL) and generation decode because decode requests are prioritized.
- It helps achieve better GPU utilization by locating compute-bound (prefill) and memory-bound (decode) requests to the same batch.

### Performance Tuning with Chunked Prefill

You can tune the performance by adjusting `max_num_batched_tokens`:

- Smaller values (e.g., 2048) achieve better ITL because there are fewer prefills slowing down decodes.
- Higher values achieve better time to first token (TTFT) as you can process more prefill tokens in a batch.
- For optimal throughput, we recommend setting `max_num_batched_tokens > 8192` especially for smaller models on large GPUs.
- If `max_num_batched_tokens` is the same as `max_model_len`, that's almost the equivalent to the V0 default scheduling policy (except that it still prioritizes decodes).

!!! warning
    When you disable chunked prefill, set `max_num_batched_tokens` to at least `max_model_len`.
    The longest allowed prompt must fit in one scheduling step, including any limit set by
    `max_num_scheduled_tokens` and the space reserved for speculative decoding.
    Generation leaves room for one output token. If the engine discovers at startup that a
    model has no KV cache, it disables chunked prefill and prefix caching and lowers the
    effective context length when necessary to fit this budget.

```python
from vllm import LLM

# Set max_num_batched_tokens to tune performance
llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct", max_num_batched_tokens=16384)
```

See related papers for more details (<https://arxiv.org/pdf/2401.08671> or <https://arxiv.org/pdf/2308.16369>).

## Prefill Progress

`--enable-prefill-progress` makes the engine report, per request, how much prefill work it has left, so a router can price a running request by what remains instead of by what it estimated at admission. It is off by default and requires the Rust frontend: the value travels on the request's gRPC stream, which the Python OpenAI server does not serve.

## Parallelism Strategies

vLLM supports multiple parallelism strategies that can be combined to optimize performance across different hardware configurations.

### Tensor Parallelism (TP)

Tensor parallelism shards model parameters across multiple GPUs within each model layer. This is the most common strategy for large model inference within a single node.

**When to use:**

- When the model is too large to fit on a single GPU
- When you need to reduce memory pressure per GPU to allow more KV cache space for higher throughput

```python
from vllm import LLM

# Split model across 4 GPUs
llm = LLM(model="meta-llama/Llama-3.3-70B-Instruct", tensor_parallel_size=4)
```

### Pipeline Parallelism (PP)

Pipeline parallelism distributes model layers across multiple GPUs. Each GPU processes different parts of the model in sequence.

**When to use:**

- When you've already maxed out efficient tensor parallelism but need to distribute the model further, or across nodes
- For very deep and narrow models where layer distribution is more efficient than tensor sharding

Pipeline parallelism can be combined with tensor parallelism for very large models:

```python
from vllm import LLM

# Combine pipeline and tensor parallelism
llm = LLM(
    model="meta-llama/Llama-3.3-70B-Instruct",
    tensor_parallel_size=4,
    pipeline_parallel_size=2,
)
```

#### Balancing pipeline stages

By default, vLLM divides the layers evenly. It assigns any remaining layers
one per stage, starting at the second-to-last stage and working backward.
For example, the default split for 22 layers across four stages is `5,6,6,5`.

To override the split, set `VLLM_PP_LAYER_PARTITION` to a comma-separated list
of nonnegative layer counts in pipeline order. Specify one count per stage.
The counts must sum to the model's layer count. Use the same setting on all nodes.
For example, if the last stage needs more memory for the LM head,
`VLLM_PP_LAYER_PARTITION=5,6,7,4` moves one layer to the preceding stage.

When [speculative decoding](../features/speculative_decoding/README.md#speculative-decoding-with-pipeline-parallelism)
uses a draft model, the entire draft model runs on the last stage.
`VLLM_PP_LAYER_PARTITION` applies only to the target model.

#### Sizing prefill chunks

With [chunked prefill](#chunked-prefill), different stages can process successive
chunks of a long prompt concurrently. To limit prefill work at each step, vLLM
divides the remaining uncached prefill tokens across all requests by the number
of stages and rounds up.
`--pp-microbatch-min-tokens` (default `4096`) sets a lower bound on this limit.
The available token budget or the remaining prompt can still yield a smaller chunk.

The PP limit does not apply when chunked prefill is disabled or when
`--disable-chunked-mm-input` is set. It also does not apply when prefill chunks
must meet alignment requirements, such as when prefix caching is enabled for
models with Mamba layers.

For example, consider a single uncached prompt of 18,000 tokens, four stages,
and `--max-num-batched-tokens 16384`. With no other limits on the prefill budget,
the first chunk has 4,500 tokens (`18000 / 4`). At the next step,
`13500 / 4 = 3375`, so the 4,096-token floor applies. The five chunks contain
`4500, 4096, 4096, 4096, 1212` tokens.

Lower the floor to allow smaller chunks and more overlap on light workloads.
Set `--pp-microbatch-min-tokens 0` to disable the PP limit while keeping chunked
prefill enabled. The same prompt then splits into `16384, 1616` tokens.

### Expert Parallelism (EP)

Expert parallelism is a specialized form of parallelism for Mixture of Experts (MoE) models, where different expert networks are distributed across GPUs.

**When to use:**

- Specifically for MoE models (like DeepSeekV3, Qwen3MoE, Llama-4)
- When you want to balance the expert computation load across GPUs

Expert parallelism is enabled by setting `enable_expert_parallel=True`, which will use expert parallelism instead of tensor parallelism for MoE layers.
It will use the same degree of parallelism as what you have set for tensor parallelism.

### Data Parallelism (DP)

Data parallelism replicates the entire model across multiple GPU sets and processes different batches of requests in parallel.

**When to use:**

- When you have enough GPUs to replicate the entire model
- When you need to scale throughput rather than model size
- In multi-user environments where isolation between request batches is beneficial

Data parallelism can be combined with the other parallelism strategies and is set by `data_parallel_size=N`.
Note that MoE layers will be sharded according to the product of the tensor parallel size and data parallel size.

### NUMA Binding for Multi-Socket GPU Nodes

On multi-socket GPU servers, GPU worker processes can lose performance if their
CPU execution and memory allocation drift away from the NUMA node nearest to the
GPU. vLLM can pin each worker with `numactl` before the Python subprocess starts,
so the interpreter, imports, and early allocator state are created with the
desired NUMA policy from the beginning.

By default, vLLM binds automatically when the environment supports it:
CUDA-alike platform, multiple NUMA nodes, `numactl` installed, permission to
set NUMA memory policy, unrestricted CPU affinity, a default NUMA memory policy,
the `spawn` multiprocessing start method (the CLI default), and a local `mp` or
`uni` executor with multiprocessing DP, including supported prefill context
parallelism (PCP) launches. Ray, external launchers and `--device-ids` remapping
are excluded from automatic binding.
Otherwise vLLM starts unbound. Use
`--numa-bind` to make a missing `numactl` or undetectable GPU-to-NUMA topology a
startup error, or `--no-numa-bind` to disable binding. Passing
`--numa-bind-nodes` or `--numa-bind-cpus` explicitly enables binding even without
`--numa-bind`: either list requests strict `--membind`, not automatic soft memory
preference or CPU-only binding. Neither can be combined with `--no-numa-bind`.
Automatic binding preserves an existing non-default memory policy, such as
interleave, preferred-node, or bind. Explicit enablement may override it.

Automatic binding uses `--cpunodebind=<node> --preferred=<node>` for each worker:
memory allocations prefer the GPU-local node but can fall back to other nodes.
EngineCore prefers its shard's nodes with `--preferred-many=<nodes>` when the
shard spans multiple NUMA nodes, or `--preferred=<node>` for a single-node shard.
Explicit `--numa-bind` or binding lists retain strict `--membind=<nodes>`.
When you need a custom CPU policy, add `--numa-bind-cpus` and vLLM will switch
to `--physcpubind=<cpu-list>`.

Automatic eligibility and topology validation happen in each local launcher
before starting its first bound subprocess, using freshly discovered topology.
The mapping must cover all visible GPUs and local workers, and each mapped NUMA
node must have CPUs. The resolved decision and mapping are passed to spawned
children, so an already-bound EngineCore does not repeat detection under its
restricted CPU affinity.
PCP workers use the full TP × PCP × PP shard size for local DP GPU offsets;
EngineCore's CPU affinity covers all workers in its shard.
Multi-node multiprocessing launchers resolve their own host-local mapping;
NUMA node IDs are never interpreted as cluster-wide IDs.

Before each bound launch, vLLM probes the selected policy with
`numactl <args> true`. If CPU-and-memory binding is rejected, it retries with
CPU-only binding; if that is also rejected, the subprocess starts unbound.
Logs report the selected policy or fallback. If `--preferred-many` is unsupported,
automatic mode falls back to CPU-only binding, never strict memory binding.
These probes test policy acceptance, not future allocation capacity.

These `--numa-bind*` options only apply to GPU execution processes. They do not
configure the CPU backend's separate thread-affinity controls. Automatic
GPU-to-NUMA detection is currently implemented for CUDA/NVML-based as well as
ROCM-based platforms; other GPU backends must provide explicit binding lists if
they use these options.

`--numa-bind-nodes` takes one non-negative NUMA node index per visible GPU, in
the same order as the GPU indices.
`--numa-bind-cpus` takes one `numactl` CPU list per visible GPU, in the same
order as the GPU indices. Each CPU list must use
`numactl --physcpubind` syntax such as `0-3`, `0,2,4-7`, or `16-31,48-63`.

```bash
# Require binding, auto-detecting NUMA nodes for visible GPUs
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 4 \
  --numa-bind

# Explicit NUMA-node mapping
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 4 \
  --numa-bind \
  --numa-bind-nodes 0 0 1 1

# Explicit CPU pinning, useful for PCT or other high-frequency core layouts
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 4 \
  --numa-bind \
  --numa-bind-nodes 0 0 1 1 \
  --numa-bind-cpus 0-3 4-7 48-51 52-55
```

Notes:

- The CLI defaults to `spawn` when `VLLM_WORKER_MULTIPROC_METHOD` is unset. Automatic NUMA binding never changes the start method: if it is `fork`, default binding stays off. Python API usage normally defaults to `fork`; set `VLLM_WORKER_MULTIPROC_METHOD=spawn` to allow binding and follow Python's `if __name__ == "__main__":` requirements.
- Automatic memory preference permits allocations on other NUMA nodes when local memory is unavailable. Explicit `--numa-bind` still uses `--membind`, which restricts host allocations to the selected nodes; for host-memory-heavy setups (e.g. large CPU KV offload), avoid explicit strict binding if workers need memory from other nodes. The policy probes do not check allocation capacity or container memory limits.
- Automatic detection relies on NVML (CUDA) or amdsmi (ROCm) and NUMA support from the host. If it cannot determine the mapping reliably, default mode starts unbound; pass `--numa-bind-nodes` to provide a mapping explicitly.
- Explicit `--numa-bind-nodes` and `--numa-bind-cpus` values must be valid `numactl` inputs. vLLM does a small amount of validation, but the effective binding semantics are still determined by `numactl`.
- The current implementation binds GPU execution processes such as `EngineCore` and multiprocessing workers. It does not apply NUMA binding to frontend API server processes or the DP coordinator.
- Ray actors are not bound by the multiprocessing executable wrapper. Enabling automatic NUMA binding for Ray requires a separate actor-launch implementation.
- In containerized environments, NUMA policy syscalls may require extra permissions, such as `--cap-add SYS_NICE` when running via `docker run`.

### CPU Backend Thread Affinity

The CPU backend uses a different mechanism from `--numa-bind`. CPU execution is
configured through CPU-specific environment variables such as
`VLLM_CPU_OMP_THREADS_BIND`, `VLLM_CPU_NUM_OF_RESERVED_CPU`, and
`CPU_VISIBLE_MEMORY_NODES`, rather than the GPU-oriented `--numa-bind*` CLI
options.

By default, `VLLM_CPU_OMP_THREADS_BIND=auto` derives OpenMP placement from the
available CPU and NUMA topology for each CPU worker. To override the automatic
policy, set `VLLM_CPU_OMP_THREADS_BIND` explicitly using the CPU list format
documented for the CPU backend, or use `nobind` to disable this behavior.

For the current CPU backend setup and tuning guidance, see:

- [Related runtime environment variables](../getting_started/installation/cpu.md#related-runtime-environment-variables)
- [How to decide `VLLM_CPU_OMP_THREADS_BIND`](../getting_started/installation/cpu.md#how-to-decide-vllm_cpu_omp_threads_bind)

The GPU-only `--numa-bind`, `--numa-bind-nodes`, and `--numa-bind-cpus` options
do not configure CPU worker affinity.

### Batch-level DP for Multi-Modal Encoders

By default, TP is used to shard the weights of multi-modal encoders just like for language decoders,
in order to reduce the memory and compute load on each GPU.

However, since the size of multi-modal encoders is very small compared to language decoders,
there is relatively little gain from TP. On the other hand, TP incurs significant communication
overhead because of all-reduce being performed after every layer.

Given this, it may be advantageous to instead shard the batched input data using TP, essentially
performing batch-level DP. This has been shown to improve the throughput and TTFT by around 10% for
`tensor_parallel_size=8`. For vision encoders that use hardware-unoptimized Conv3D operations,
batch-level DP can provide another 40% improvement compared to regular TP.

Nevertheless, since the weights of the multi-modal encoder are replicated across each TP rank,
there will be a minor increase in memory consumption and may cause OOM if you can barely fit the model already.

You can enable batch-level DP by setting `mm_encoder_tp_mode="data"`, for example:

```python
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen2.5-VL-72B-Instruct",
    tensor_parallel_size=4,
    # When mm_encoder_tp_mode="data",
    # the vision encoder uses TP=4 (not DP=1) to shard the input data,
    # so the TP size becomes the effective DP size.
    # Note that this is independent of the DP size for language decoder which is used in expert parallel setting.
    mm_encoder_tp_mode="data",
    # The language decoder uses TP=4 to shard the weights regardless
    # of the setting of mm_encoder_tp_mode
)
```

!!! important
    Batch-level DP is not to be confused with API request-level DP
    (which is instead controlled by `data_parallel_size`).

Batch-level DP needs to be implemented on a per-model basis,
and enabled by setting `supports_encoder_tp_data = True` in the model class.
Regardless, you need to set `mm_encoder_tp_mode="data"` in engine arguments to use this feature.

Known supported models (with implementation references and benchmarks where available):

- dots_ocr (<https://github.com/vllm-project/vllm/pull/25466>)
- Gemma 4 (<https://github.com/vllm-project/vllm/pull/60314>)
- GLM-4.1V or above (<https://github.com/vllm-project/vllm/pull/23168>)
- HY4 VL and HY4-Flash VL (<https://github.com/vllm-project/vllm/pull/69676>)
- InternVL (<https://github.com/vllm-project/vllm/pull/23909>)
- Kimi-K2.5/K2.6 (<https://github.com/vllm-project/vllm/pull/68739>)
- Kimi-VL (<https://github.com/vllm-project/vllm/pull/23817>)
- Llama4 (<https://github.com/vllm-project/vllm/pull/18368>)
- MiniCPM-V-2.5 or above (<https://github.com/vllm-project/vllm/pull/23327>, <https://github.com/vllm-project/vllm/pull/23948>)
- MiMo-V2.6 (<https://github.com/vllm-project/vllm/pull/64179>)
- Mistral 3 or above, Pixtral and LightOnOCR (<https://github.com/vllm-project/vllm/pull/71968>)
- Qwen2-VL or above (<https://github.com/vllm-project/vllm/pull/22742>, <https://github.com/vllm-project/vllm/pull/24955>, <https://github.com/vllm-project/vllm/pull/25445>)
- Step3 (<https://github.com/vllm-project/vllm/pull/22697>)

## Input Processing

### fastokens Backend

By default vLLM uses the standard Hugging Face `tokenizers` library to power
the fast tokenizer. For BPE tokenizers (Qwen, Llama, DeepSeek, GPT-OSS, etc.)
you can switch to the [fastokens](https://github.com/crusoecloud/fastokens)
Rust backend, a drop-in replacement that's substantially faster on
encode/decode and on streaming detokenization. `VLLM_USE_FASTOKENS` is
available in vLLM v0.23.0 and later. If your installed vLLM version does not
recognize the environment variable, upgrade vLLM before enabling the override:

```console
VLLM_USE_FASTOKENS=1 vllm serve Qwen/Qwen3-8B
```

Equivalent in the offline API:

```python
import os
os.environ["VLLM_USE_FASTOKENS"] = "1"

from vllm import LLM
llm = LLM(model="Qwen/Qwen3-8B")
```

The `fastokens` Python package (>= 0.3.6) must be installed; if it isn't, or
is older, vLLM raises a clear `ImportError` at tokenizer load. The override applies to
any `--tokenizer-mode` that ends up loading an HF fast tokenizer (`hf`,
`deepseek_v32`, `deepseek_v4`, …). Models that don't use the HF
fast tokenizer (`mistral`, `kimi_audio`) ignore the flag.

Tokenizer-bound workloads — long shared prefixes, bursty short prompts,
batch detokenization — see the largest wins. If your bottleneck is GPU
prefill/decode, the tokenizer change is unlikely to be visible end-to-end.

### Parallel Processing

You can run input processing in parallel via [API server scale-out](../serving/data_parallel_deployment.md#internal-load-balancing).
This is useful when input processing (which is run inside the API server)
becomes a bottleneck compared to model execution (which is run inside engine core)
and you have excess CPU capacity.

```console
# Run 4 API processes and 1 engine core process
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --api-server-count 4

# Run 4 API processes and 2 engine core processes
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --api-server-count 4 -dp 2
```

!!! note
    API server scale-out is only available for online inference.

!!! warning
    By default, 8 CPU threads are used in each API server to load media items (e.g. images)
    from request data.

    If you apply API server scale-out, consider adjusting `VLLM_MEDIA_LOADING_THREAD_COUNT`
    to avoid CPU resource exhaustion.

!!! note
    API server scale-out disables [multi-modal IPC caching](#ipc-caching)
    because it requires a one-to-one correspondence between API and engine core processes.

    This does not impact [multi-modal processor caching](#processor-caching).

## Multi-Modal Caching

Multi-modal caching avoids repeated transfer or processing of the same multi-modal data,
which commonly occurs in multi-turn conversations.

### Processor Caching

Multi-modal processor caching is automatically enabled
to avoid repeatedly processing the same multi-modal inputs in `BaseMultiModalProcessor`.

### IPC Caching

Multi-modal IPC caching is automatically enabled when
there is a one-to-one correspondence between API (`P0`) and engine core (`P1`) processes,
to avoid repeatedly transferring the same multi-modal inputs between them.

#### Key-Replicated Cache

By default, IPC caching uses a **key-replicated cache**, where cache keys exist
in both the API (`P0`) and engine core (`P1`) processes, but the actual cache
data resides only in `P1`.

#### Shared Memory Cache

When multiple worker processes are involved (e.g., when TP > 1), a
**shared-memory cache** is more efficient. This can be enabled by setting
`mm_processor_cache_type="shm"`. In this mode, cache keys are stored
on `P0`, while the cache data itself lives in shared memory accessible by all
processes.

For online serving with the shared-memory cache, `--renderer-num-workers`
controls how many multimodal requests can be preprocessed concurrently. More
workers can improve throughput when preprocessing is the bottleneck, but also
increase CPU use and transient memory for in-flight requests. Set
`--renderer-num-workers 1` to serialize preprocessing.

This applies when SHM caching is active: the processor cache must be enabled,
with one API process and either one data-parallel replica or external load
balancing. Configurations that fall back to processor-only caching, use the
LRU cache, or disable the cache retain one multimodal preprocessing worker.
The offline `LLM` entrypoint continues to preprocess prompts serially.

### Configuration

You can adjust the size of the cache by setting the value of `mm_processor_cache_gb` (default 4 GiB).
A processed item larger than this budget is served uncached (with a warning)
instead of failing engine startup; raise `mm_processor_cache_gb` if you want
those items cached.

With processor-only caching, a request can contain more processed multi-modal
data than the cache budget. Cached tensors and prompt updates needed by the
request remain referenced while its inputs are merged, even if they are evicted
from the LRU. The budget limits cache storage, not transient per-request memory.

If you do not benefit much from the cache, you can disable both IPC
and processor caching completely via `mm_processor_cache_gb=0`.

Examples:

```python
# Use a larger cache
llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    mm_processor_cache_gb=8,
)

# Use a shared-memory based IPC cache
llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    tensor_parallel_size=2,
    mm_processor_cache_type="shm",
    mm_processor_cache_gb=8,
)

# Disable the cache
llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    mm_processor_cache_gb=0,
)
```

### Cache Placement

Based on the configuration, the content of the multi-modal caches on `P0` and `P1` are as follows:

| mm_processor_cache_type | Cache Type | `P0` Cache | `P1` Engine Cache | `P1` Worker Cache | Max. Memory |
| ----------------- | ----------- | ---------- | ---------- | ----------- | ----------- |
| lru | Processor Caching | K + V | N/A | N/A | `mm_processor_cache_gb * data_parallel_size` |
| lru | Key-Replicated Caching | K | K + V | N/A | `mm_processor_cache_gb * api_server_count` |
| shm | Shared Memory Caching | K | N/A | V | `mm_processor_cache_gb * api_server_count` |
| N/A | Disabled | N/A | N/A | N/A | `0` |

K: Stores the hashes of multi-modal items
V: Stores the processed tensor data of multi-modal items

## CPU Resources for GPU Deployments

vLLM V1 uses a multi-process architecture (see [V1 Process Architecture](../design/arch_overview.md#v1-process-architecture)) where each process requires CPU resources. Underprovisioning CPU cores is a common source of performance degradation, especially in virtualized environments.

### Minimum CPU Requirements

For a deployment with `N` GPUs, there are at minimum:

- **1 API server process** -- handles HTTP requests, tokenization, and input processing
- **1 engine core process** -- runs the scheduler and coordinates GPU workers
- **N GPU worker processes** -- one per GPU, executes model forward passes

This means there are always at least **`2 + N` processes** competing for CPU time.

!!! warning
    Using fewer physical CPU cores than processes will cause contention and significantly degrade throughput and latency. The engine core process runs a busy loop and is particularly sensitive to CPU starvation.

The minimum is `2 + N` physical cores (1 for the API server, 1 for the engine core, and 1 per GPU worker). In practice, allocating more cores improves performance because the OS, PyTorch background threads, and other system processes also need CPU time.

!!! important
    Please note we are referring to **physical CPU cores** here. If your system has hyperthreading enabled, then 1 vCPU = 1 hyperthread = 1/2 physical CPU core, so you need `2 x (2 + N)` minimum vCPUs.

### Data Parallel and Multi-API Server Deployments

When using data parallelism or multiple API servers, the CPU requirements increase:

```console
Minimum physical cores = A + DP + N + (1 if DP > 1 else 0)
```

where `A` is the API server count (defaults to `DP`), `DP` is the data parallel size, and `N` is the total number of GPUs. For example, with `DP=4, TP=2` on 8 GPUs:

```console
4 API servers + 4 engine cores + 8 GPU workers + 1 DP coordinator = 17 processes
```

### Performance Impact

CPU underprovisioning particularly impacts:

- **Input processing throughput** -- tokenization, chat template rendering, and multi-modal data loading all run on CPU
- **Scheduling latency** -- the engine core scheduler runs on CPU and directly affects how quickly new tokens are dispatched to the GPU workers
- **Output processing** -- detokenization, networking, and especially streaming token responses use CPU cycles

If you observe that GPU utilization is lower than expected, CPU contention may be the bottleneck. Increasing the number of available CPU cores and even the clock speed can significantly improve end-to-end performance.

## Attention Backend Selection

vLLM supports multiple attention backends optimized for different hardware and use cases. The backend is automatically selected based on your GPU architecture, model type, and configuration, but you can also manually specify one for optimal performance.

For detailed information on available backends, their feature support, and how to configure them, see the [Attention Backend Feature Support](../design/attention_backends.md) documentation.

### Qwen4Exp QSA prefill

On a single SM89 or SM90 node with TP4 or TP8, enable
`--attention-config.qsa_prefill_token_sharding true` to shard BF16 Triton
attention rows within the ranks that share each KV head. This path requires two
KV heads. Each KV head is shared by two ranks at TP4 or four ranks at TP8.
Mixed batches shard their prefill rows, and decode rows follow the standard
decode path. HiSparse uses its own attention path.

Enable `--attention-config.qsa_prefill_indexer_sharding true` to also shard BF16
indexer scoring across the entire TP group. Both KV-head groups consume the
gathered Top-K indices. This option requires single-node multiprocessing with
PyNccl. The sharded indexer uses four 128-dimensional query heads, a
2,048-token selection budget, and compression ratio four. Replicated selection
handles context parallelism, full mixed-batch graphs, batch-invariant execution,
and configurations with disabled PyNccl or NCCL symmetric memory.

On L20 or H20 TP2, set `--attention-config.qsa_prefill_indexer_sharding true`
to split indexer scoring for a single prefill with no concurrent decode.
The step must have at least 4,096 new tokens and reach 65,536 context
tokens. Each rank owns a distinct KV head, so attention stays local
even if token sharding is requested. TP2 defaults to replicated scoring.

When both options are unset, H20 TP4 and TP8 can select both paths automatically
for the 16- and 24-head QSA layouts (two KV heads, head dimension 256).
This requires BF16 attention and indexer caches, one NVLink-connected
TP group with active custom all-reduce and an existing PyTorch symmetric
memory buffer, DP1, PP1, no HiSparse, LoRA or microbatching, and
either no speculation or fixed three-token MTP. The batch token budget
must be at least 4,096.

Selection runs at each scheduler step. For one prefill without concurrent
decode, the table gives the minimum number of **new** tokens. The context
includes the cached prefix and the current chunk. Use the long-context
column first when the context reaches 65,536 tokens. The minimum context
applies only to the cost estimate for multiple prefills.

| TP | Query heads | Prefix below 1,536 | Prefix at least 1,536 | Long context | Minimum context counted in a batch | Long prefill joining 1–7 decodes |
| --: | --: | --: | --: | --: | --: | --: |
| 4 | 16 | 3,072 | 2,688 | 2,560 | 448 | 2,944 |
| 4 | 24 | 2,688 | 1,920 | 1,920 | 640 | 2,176 |
| 8 | 16 | 3,584 | 3,328 | 3,072 | 320 | 3,328 |
| 8 | 24 | 2,560 | 2,304 | 2,176 | 320 | 2,432 |

Multiple prefills can share an exchange. The estimate uses each request's
scheduled rows and visible context, capped at the 2,048 selected keys.
For example, at TP8 with 16 query heads, four fresh 1,024-token requests
stay local and eight such requests can shard. A long request mixed with
many short requests can stay local because all rows pay for the exchange.
For TP4 prefill-only batches containing a request below the minimum
context above, one more condition applies. Either the counted new
tokens or the longest visible context must reach at least
2,688 tokens for 16 heads or 3,328 for 24 heads.
On TP4 with 24 query heads, a fresh 2,491-token request with six
272-token requests stays local. With 4,096 visible tokens for the first
request, the same batch has enough work to shard.
If no decode is active, a batch with many short requests can still
qualify when requests at 65,536 context or above contribute at least
3,072 new tokens and at least one fifth of the prefill rows.
The scheduler never waits for more requests to enable sharding.

When new requests arrive during decode, only prefill rows can shard.
For a single arrival with fewer than 2,048 cached tokens, add 256 rows
to the first threshold, or 512 rows with eight or more active decodes.
A longer prefix at 65,536 context or above uses the last column when
joining up to seven decodes. Other prefix hits use the smaller of the
first threshold and the last column plus 384. Multiple arrivals require
at least 6,144 prefill rows in the step.

Uneven verification widths or missing host context lengths in a mixed
batch keep both paths unsharded. Automatic exchange uses the existing
TP symmetric buffer. If necessary, multiple exchanges reuse that buffer
within one prefill step, preserving the original reduction order.

Independent Top-K selection can differ between the local and sharded
paths, so greedy decoding can produce different text. To keep the
original path, set both options to false.

Setting either option disables automatic selection. The other option
defaults to off.
With explicit opt-in, each enabled path requires at least 4,096
prefill rows in a scheduling step. On SM89 TP4, at least one request must
contribute 4,096 rows in that step. This avoids exchanging many short queries
just because one request has a long cached prefix.

The longest sequence normally needs to reach 65,536 tokens in the same step.
On SM89 TP4/TP8 and SM90 TP8, when both paths are enabled and eligible,
they can start together if the step has at least 12,288 prefill rows or
if `prefill_rows * max_seq_len >= 12288**2`. The product estimates indexer
work using the longest sequence in the batch. It can overestimate work
for mixed lengths. Steps that reuse Top-K keep the original thresholds.

For example, with a 16,384-token budget and 576-token blocks, a single
uncached 65,536-token prompt can run as four 16,128-token chunks followed
by 1,024 tokens. The first four steps reach only 64,512 tokens. With both
paths eligible, those four steps shard on SM89 TP4/TP8 and SM90 TP8.
On SM90 TP4 or with only one option enabled, none of the five steps shard.
The final step has too few prefill rows on either architecture.

With an 8,192-token budget and the same block size, the same prompt can
run as eight 8,064-token chunks and a 1,024-token tail. With both paths
eligible, steps three through eight shard on SM89 TP4/TP8 and SM90 TP8.
The first two steps and the tail keep the original path.
