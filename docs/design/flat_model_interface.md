# Flat Model Interface

## Motivation

When most models are variations of the same dense Transformer, sharing a forward pass is a good way to move fast. An optimization in a common layer or a compiler pass can benefit dozens of models at once.

Two things have changed.

**Model architectures have become more complex.** A decoder can mix dense and sparse attention, carry several residual streams between layers, and route tokens to experts on different GPUs. An optimization that works well on one GPU may require moving work across layer boundaries on another. It gets harder to agree on a single way to divide the model into operations.

**Writing specialized code has become cheaper.** AI coding agents can quickly adapt a forward pass or generate a new kernel. Extending a shared abstraction still requires understanding its other callers and checking for regressions across models and hardware backends.

We want to try several implementations, measure them on the target hardware, and discard the ones that don't work. If every experiment has to fit a shared abstraction, we pay much of the cost of generalizing an optimization before we know whether it works.

**Flat Model gives developers the freedom to iterate on one model and one hardware backend at a time.** Implementations share an interface with the model runner. Each backend controls the forward pass behind that interface.

```text
Specialize each operation             Specialize the model

Model runner                          Model runner
  |                                     |
  +-- Shared forward                    +-- NVIDIA forward
        |                               |     +-- NVIDIA kernels
        +-- NVIDIA kernels              +-- AMD forward
        +-- AMD kernels                 |     +-- AMD kernels
        +-- Intel XPU kernels           +-- Intel XPU forward
                                              +-- Intel XPU kernels
```

## Where should a fused kernel begin and end?

Consider DeepSeek V4. The [model registry](../contributing/model/registration.md) maps the architecture to the `vllm.models.deepseek_v4` package. When vLLM asks for `DeepseekV4ForCausalLM`, the package selects a class for the current platform. To see why the choice belongs at the model level, follow three fusion decisions in the decoder.

### Preparing queries and updating the KV cache

Before computing attention scores, the model normalizes each query head and applies rotary position embeddings (RoPE). It also applies RoPE to part of the current token's KV vector, quantizes the remaining elements and writes the result to the sliding-window cache.

For the `fp8_ds_mla` cache format, the NVIDIA and Intel XPU implementations divide this work differently. Each box below represents one kernel launch.

```text
NVIDIA CUDA
+------------------------------------------------------+
| Q   RMSNorm -> RoPE                                  |
| KV  RoPE -> FP8 quantization -> cache write          |
+------------------------------------------------------+

Intel XPU
+---------------------+      +-------------------------+
| Q   RMSNorm -> RoPE |      |                         |
| KV  RoPE            | ---> | FP8 quantize -> write   |
+---------------------+      +-------------------------+
                   temporary KV buffer
```

The CUDA kernel writes directly to the cache. On XPU, the first kernel stores the rotated KV vector in a temporary buffer. This lets the XPU implementation reuse an existing Triton kernel for quantization and cache insertion.

Both implementations fit behind the same function. The caller gets the prepared queries and can read the updated cache. It never sees the temporary buffer.

### Fusing across decoder layers

DeepSeek V4 uses manifold-constrained hyper-connections (mHC). Each decoder layer carries several residual streams. At the end of a layer, an mHC **post** operation mixes the feed-forward output back into those streams. At the start of the next layer, an mHC **pre** operation combines the streams into the input for attention.

The post operation of one layer feeds directly into the pre operation of the next. They belong to different calls to `layer.forward`. To fuse them, the model can defer the post operation to the next layer.

```text
                  Layer i           |         Layer i + 1
                                    |
Separate     feed-forward -> post   |   pre -> RMSNorm -> attention
                                    |
Deferred     feed-forward           |   post + pre -> RMSNorm -> attention
                                    |
```

Now layer `i` must return enough information to finish its own computation. It passes the feed-forward output, residual streams and mixing coefficients to layer `i + 1`. The model also has to finish the last post operation itself because there is no next layer.

Should the fusion also include the RMSNorm that prepares the attention input? The NVIDIA decoder passes the RMSNorm weights to its TileLang mHC implementation. Intel XPU calls RMSNorm separately. On AMD, the decoder can fold RMSNorm into mHC when the selected kernels support the model's hidden size, or run it separately.

Flat Model lets the author change the kernel, the values returned by each layer and the loop over layers together.

### Fusing most of a decoder layer

DeepSeek V4 Pro has an optional AMD decode path that goes further. For eligible decode batches on CDNA 4 GPUs with eight-way tensor parallelism, the `--monokernel` path uses two persistent kernels for most of the layer's work. Each kernel performs several stages of computation in a single launch.

```text
First kernel       Mix residuals, prepare queries and update the KV cache
      |
      v
vLLM               Run the compressor and, where needed, the indexer
      |
      v
Second kernel      Compute attention, combine results across GPUs,
                   run the mixture of experts and combine its results
```

The second kernel spans attention, communication and expert computation. A shared forward pass that always called attention and the experts separately would have to make an exception for this path. Here the AMD decoder can select it for eligible steps and keep its regular implementation for other batches. The NVIDIA and XPU decoders need no changes.

## What stays common?

For text generation, the [model runner](model_runner_v2.md) calls [`forward`][vllm.model_executor.models.interfaces_base.VllmModel] to obtain hidden states, selects the rows needed for sampling and passes them to [`compute_logits`][vllm.model_executor.models.interfaces_base.VllmModelForTextGeneration]. The runner can use the same batching and sampling logic across all three platforms.

The model author can express fusions directly in the forward pass. This makes it possible to test them in eager execution and use [breakable CUDA graphs](cuda_graphs.md) without relying on a full-graph `torch.compile` pass to discover those fusions.

Separate implementations have a maintenance cost. A correctness fix in one decoder may need to be applied to another. The NVIDIA and XPU implementations share the surrounding attention code because they agree on what the query and cache update must return. When an experiment changes what passes between layers, developers can first try it in one model and use the results to decide what to generalize.
