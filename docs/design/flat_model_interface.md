# Flat Model Interface

In DeepSeek V3.2, the first decoder layer normalizes token embeddings before passing them to attention. The NVIDIA implementation can do that normalization inside the embedding lookup, before the first layer even runs. How can a hardware backend move work across a layer boundary?

**The unit of hardware specialization in Flat Model is the whole model.** Implementations share an interface with the model runner. Each backend can define its own internal layer interfaces and express fusion, communication and kernel selection directly in the forward pass.

## Why the boundary matters

Consider a single token. The first decoder layer needs the embedding twice. Attention takes the normalized vector, while the residual connection carries the original vector around attention.

```text
token ID
   |
   v
embedding lookup
   |
   +--------------------------+
   |                          |
   v                          |
RMSNorm                       | residual
   |                          |
   v                          |
attention                     |
   |                          |
   +------------> add <-------+
```

The usual interface passes a single tensor from the embedding lookup to the decoder layer. Fusing the two operations requires information to flow in both directions. The lookup needs the first layer's normalization weights, and the layer needs a way to accept both vectors.

The NVIDIA implementation changes both sides of this interface. When the GPU holds the full, unquantized embedding table, the model passes the first layer's RMSNorm weights to [`fused_embed_norm`][vllm.model_executor.layers.fused_embed_norm.fused_embed_norm]. One kernel reads the embedding and produces both vectors.

```text
      token ID         first layer's RMSNorm weights
          |                         |
          v                         v
     +-----------------------------------+
     |         fused_embed_norm          |
     +-----------------------------------+
          |                         |
  original embedding       normalized embedding
   (hidden_states)              (attn_in)
          |                         |
          v                         v
       residual                 attention
```

The first layer uses `attn_in` directly, saving a kernel launch and a second read of the embedding. Subsequent layers receive no `attn_in` and apply their own normalization.

When tensor parallelism splits the vocabulary across GPUs, a GPU may not hold the requested token's embedding. The model first combines the lookup results across GPUs, then the first layer applies RMSNorm. The AMD implementation also keeps lookup and normalization separate. Its decoder layer has no `attn_in` argument.

The fusion is explicit in the model code. It works without a full-graph `torch.compile` pass, and vLLM can capture the fused kernel in a [CUDA graph](cuda_graphs.md).

## How vLLM selects an implementation

The [model registry](../contributing/model/registration.md) maps an architecture name to a module and a class name. For DeepSeek V3.2, the module is a package that exports a different class depending on the current platform.

```text
                   DeepseekV32ForCausalLM
                             |
                       model registry
                             |
                             v
                  vllm.models.deepseek_v32
                             |
            +----------------+----------------+
            |                |                |
           CUDA             ROCm            other
            |                |                |
            v                v                v
       nvidia/model.py   amd/model.py   generic DeepSeek V3
```

The package chooses the implementation at import time. The NVIDIA model checks the embedding table layout at initialization. At each forward pass, it can also receive embeddings directly, in which case it skips the lookup entirely.

The platform check stays in the package entry point. The NVIDIA and AMD implementations can evolve their decoder layers independently while sharing the same language model wrapper and its implementation of `compute_logits`.

## What the runner sees

Flat Model uses vLLM's existing model protocols. [`VllmModel`][vllm.model_executor.models.interfaces_base.VllmModel] defines how to construct a model, request embeddings with `embed_input_ids` and run `forward`. [`VllmModelForTextGeneration`][vllm.model_executor.models.interfaces_base.VllmModelForTextGeneration] adds `compute_logits`.

Why separate `forward` from `compute_logits`? Consider a batch with one decode token for request A and a three-token prompt for request B. The model returns four rows of hidden states. For ordinary next-token sampling, the runner needs logits only for the last token of each request.

```text
Model runner                                  Model

input_ids, positions  --------------------->  forward
[A0, B0, B1, B2]      <---------------------  hidden states
        |
select rows 0 and 3
        |
        v
[A0, B2]              --------------------->  compute_logits
                      <---------------------  logits for A and B
sample one token per request
```

In [Model Runner V2](model_runner_v2.md), `ModelState` handles model-specific input preparation and row selection. Its default sampling path selects `hidden_states[input_batch.logits_indices]` and passes those rows to `compute_logits`. Here, `logits_indices` is `[0, 3]`, so vLLM skips the vocabulary projection for B0 and B1.

The runner can select A0 and B2 because it knows where each request ends. The model can fuse the embedding lookup with RMSNorm because it knows how the weights are distributed and how the first layer consumes them. Changing that fusion leaves the runner's batching and sampling logic untouched.
