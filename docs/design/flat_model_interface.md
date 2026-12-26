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

Model authors can call fused kernels directly in the forward pass and test them in eager execution. With [breakable CUDA graphs](cuda_graphs.md), vLLM can also capture that code in pieces without relying on full-graph `torch.compile` to discover the fusions.

## Where should a fused kernel begin and end?

### Preparing queries and updating the KV cache

Before computing attention scores, DeepSeek V4 normalizes each query head and applies rotary position embeddings (RoPE). It also writes the current token's KV vector to the sliding-window cache. In the `fp8_ds_mla` format, the 64 elements that receive RoPE stay in BF16. The other 448 elements are quantized to FP8.

The NVIDIA and Intel XPU implementations divide this work differently. Each box below represents one kernel launch.

```text
NVIDIA CUDA
+----------------------------------------------------------+
| Q        RMSNorm -> RoPE                                 |
| KV        64 elements -> RoPE (BF16)  ---+               |
|          448 elements -> quantize (FP8) -+-> cache write |
+----------------------------------------------------------+

Intel XPU
+---------------------+      +--------------------------------+
| Q   RMSNorm -> RoPE |      |                                |
| KV   64 -> RoPE     | ---> |  64 -> keep BF16 ---+          |
|     448 unchanged   | ---> | 448 -> quantize FP8 +-> write  |
+---------------------+      +--------------------------------+
                   temporary KV buffer
```

The CUDA kernel writes directly to the cache. On XPU, the first kernel stores the rotated KV vector in a temporary buffer. This lets the XPU implementation reuse an existing Triton kernel for quantization and cache insertion.

Both implementations fit behind the same function. The caller gets the prepared queries and can read the updated cache. It never sees the temporary buffer.

What happens when a fusion changes what a layer must return?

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

With separate operations, layer `i` returns the updated residual streams. When it defers the post operation, it passes the feed-forward output, the residual streams and the mixing coefficients to layer `i + 1`. The model must finish the last post operation itself because there is no next layer.

A shared forward pass supporting both approaches would have to account for that choice in each decoder layer and in the loop over layers. Even the code after the loop would need to check whether the last post operation was still pending. Flat Model lets a backend change all three places together without adding those checks to other implementations.

Even backends that defer the post operation can draw the fusion boundary differently. The NVIDIA decoder passes the RMSNorm weights to its TileLang mHC implementation. Intel XPU calls RMSNorm separately. On AMD, the decoder can fold RMSNorm into mHC when the selected kernels support the model's hidden size, or run it separately.

## What stays common?

The [model registry](../contributing/model/registration.md) maps the DeepSeek V4 architecture to the `vllm.models.deepseek_v4` package. When vLLM asks for `DeepseekV4ForCausalLM`, the package selects a class for the current platform.

For text generation, the [model runner](model_runner_v2.md) calls [`forward`][vllm.model_executor.models.interfaces_base.VllmModel] to obtain hidden states, selects the rows needed for sampling and passes them to [`compute_logits`][vllm.model_executor.models.interfaces_base.VllmModelForTextGeneration]. The runner can use the same batching and sampling logic across all three platforms.

## When should we share code?

Separate implementations have a maintenance cost. A correctness fix in one decoder may need to be applied to another. We accept some duplication while developers explore different ways to run a model.

Once an optimization works across several models or backends, their implementations show which parts are worth sharing. In DeepSeek V4, NVIDIA and Intel XPU share the attention code that calls the query and cache update. Each backend remains free to change how many kernels it launches or which intermediate tensors it stores.
