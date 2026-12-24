# Context Parallel Deployment

Context parallel mainly solves the problem of serving long context requests. As prefill and decode present quite different characteristics and have quite different SLO (service level objectives), we need to implement context parallel separately for them. The major considerations are:

- For long context prefill, we need to control the TTFT (time to first token) by amortizing the computation time of the prefill across query tokens.
- For long context decode, we need more space for KV cache to increase the batchsize (and hence the throughput).

## Prefill Context Parallel

During prefill, for a long request with `T` new tokens, we need to compute query/key/value tensors for these new tokens. Say we have `N` GPUs, we can split the request into `N` chunks, and each GPU computes one chunk of the query/key/value tensors.

Depending on the use case, there are two possible strategies:

1. Partial query, full key/value: If the request token length is moderately long (we can afford holding the full key/value tensors), and the goal is to accelerate the prefill (and amortize the computation time of the prefill across query tokens), then we can gather the key/value tensors from all GPUs and let each GPU compute the attention output corresponding to the query tokens of its chunk.
2. Partial query, partial key/value: If the request token length is too long, we cannot afford holding the full key/value tensors anymore, then we can only compute one chunk of query/key/value tensors for each GPU, and use techniques like [ring-attention](http://arxiv.org/abs/2310.01889) to send/recv key/value tensors chunk by chunk.

Both approaches are under active development.

### DeepSeek-V4.1-Flash on ROCm

ROCm supports eager prefill context parallelism for the text-only
DeepSeek-V4.1-Flash model:

```bash
VLLM_ROCM_USE_AITER=1 vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
  --language-model-only \
  --tensor-parallel-size 2 \
  --prefill-context-parallel-size 2 \
  --no-enable-prefix-caching \
  --enforce-eager
```

This configuration requires PP=DP=DCP=1 and does not support microbatching,
speculative decoding, KV transfer, prefix caching, MegaMoE, or the ROCm
monokernel. TP and PCP multiply, so TP=2 with PCP=2 requires four GPUs.

## Decode Context Parallel

Due to the auto-regressive nature of decoding, every decoding step needs to compute a small amount of query tokens w.r.t. a large number of key/value tokens stored in the paged KV cache. The core of decode context parallel is how to shard the KV cache across GPUs.

`engine_client.vllm_config.cache_config.effective_attention_block_size` reports the
initialized full-attention block size in tokens, including DCP: a physical block of
16 tokens with DCP=4 represents 64 tokens. The same value is available through
gRPC `Control.GetServerInfo.effective_attention_block_size`. Physical block-size
fields retain their existing meaning. The new value is unavailable (`None` in
Python, absent in gRPC) if there is no common full-attention size, the scheduler
does not expose it, or an older engine omits it. gRPC also omits the value when
engine replicas disagree. Partial cache events carry their own actual size.

For a model with `H` kv-heads, a request with `T` tokens in the context needs to store `H * T` key/value tensors in the KV cache.

1. If one GPU can hold them all, and the performance is good enough, then no parallelization is needed.
2. If one GPU cannot hold them all, or we want to hold more requests in the KV cache, we can first shard the KV cache along the `H` dimension, that's the plain tensor parallel sharding. It's as simple as adding `-tp <num_gpus>` to the command line.
3. Since `H` is limited (determined by the model architecture), when we continue to increase the tensor parallel size, the KV cache for each GPU will be duplicated for `tp_size / H` times. Of course, duplication is not good for efficiency. Then we need to add decode context parallel to further shard the KV cache along the `T` dimension. This is as simple as adding `-dcp <size>` to the command line. Note that `size` does not increase the number of GPUs we need to launch, but just reduces the KV cache duplication. The dcp size should lie in the range of `[1, tp_size/H]`. With larger dcp size, the KV cache duplication is reduced, but the communication overhead increases.

Theoretically, it is possible to extend the dcp size beyond `tp_size / H` to further shard the KV cache and accelerate the decoding phase. However, since the number of query tokens is limited in decoding, it's unclear what should we do for the remaining `dcp_size - tp_size / H` GPUs for non-attention layers. For the sake of simplicity, dcp size is upper bounded by `tp_size / H`. If you want to further accelerate the decoding phase, you can consider increasing the `tp_size` first, and then increasing the dcp size.

For an out-of-tree GQA model, set `supports_multi_kv_head_dcp = True` on the
model class if its attention kernels and KV cache layout support DCP across
multiple KV heads on every participating layer. Without PCP, the wider DCP
size must divide TP and be a multiple of the number of TP replicas per KV
head. For example, TP=16 and eight KV heads give two replicas per head. A
model with this capability can also use DCP=4 or DCP=8.

Note that kv cache can grow during decoding, and the sharding strategy needs to be carefully implemented. We use an interleaving strategy to shard the KV cache along the `T` dimension, so that kv cache for future tokens can be naturally sharded along the `T` dimension. This is proposed by [Chao Hong from Moonshot](https://github.com/youzhedian), and also explained in details in [this paper](http://arxiv.org/abs/2507.07120).

Case study:

For DeepSeek-R1, we have 1 kv-head when MLA is enabled. The typical single-node deployment with `-tp 8` causes 8x KV cache duplication. We can consider adding `-dcp 8` to reduce the KV cache duplication.

For Kimi-K2, the architecture is similar to DeepSeek-R1, but with more parameters. When we deploy it with `-tp 16`, the KV cache duplication is 16x. We can add `-dcp 16` to completely remove the KV cache duplication, at the cost of more communication overhead. We can also add `-dcp 8` to reduce the KV cache duplication to 2x. Although it still duplicates the KV cache twice, the communication overhead is smaller since the DCP communication only happens inside one node.

For Qwen3-235B-A22B, we have 4 kv-heads. When we deploy it with `-tp 8`, the KV cache duplication is 2x. Then we can add `-dcp 2` to remove the KV cache duplication.

In short, for decode context parallel, try to increase `-tp` size until you get satisfactory performance, and then add `-dcp` to reduce the KV cache duplication.

Decode context parallel is supported in vLLM, for both MLA and GQA models. Some attention backends also support the combination of decode context parallel and MTP (multi-token prediction) to further accelerate the decoding phase.

The `FLASH_ATTN_DIFFKV` backend supports DCP with unequal Q/K and V head
dimensions in compatible FlashAttention 3 or 4 configurations. Enable it with
`--decode-context-parallel-size`, subject to the same tensor-parallel and KV-head
constraints described above.

### Parallelism Groups

Use `-tp.<group> N` (or `--tensor-parallel-size.<group> N`) to set the
**total number of weight shards** for selected layers. These groups reuse
workers in the existing topology. Unspecified groups inherit the model TP
size. Check the resolved sizes and any warnings about unused groups in the
startup log.

#### Vocabulary weights

| Group | Layers | Example |
| ----- | ------ | ------- |
| `embed_tokens` | The token embedding. Its TP size can span the PCP ranks and then a divisor of the DP ranks, which exchange their tokens' IDs and partial embeddings. | `-tp 1 -pcp 4 -dp 2 -tp.embed_tokens 8` holds an eighth of the embedding per rank instead of all of it. |
| `lm_head` | The LM head. Its TP size can span the PCP ranks and then a divisor of the DP ranks. | `-tp 2 -pcp 2 -dp 2 -tp.lm_head 8` holds an eighth of the LM head per rank instead of half. |

Both sizes must equal `tp_size` or `tp_size * pcp_size * d`, where `d`
divides `dp_size`. Tied input and output weights require matching sizes.
For example, this eight-worker deployment splits both matrices eight ways.

```bash
vllm serve Qwen/Qwen3-30B-A3B -tp 2 -pcp 2 -dp 2 \
    --enable-expert-parallel -tp.embed_tokens 8 -tp.lm_head 8
```

Embedding gathers token IDs across the participating PCP and DP ranks.
Its eager padding uses the largest token count in the participating DP
subgroup. The LM head gathers hidden states across its DP subgroup. It sizes
the exchange from the largest number of sampling rows in that subgroup,
including scheduled draft verification rows. The existing DP synchronization
carries these counts before PCP partitions the requests. Idle replicas
participate in the same collectives and discard their padding. Graph replay
uses the agreed capture bucket for operations inside the graph.

When the return would require two collectives, each rank uses the same
inclusive byte limits across all vocabulary group sizes. The input gather
is separate.

| Layer | Single collective | Bytes measured per rank | Eager limit | Graph limit |
| --- | --- | --- | --- | --- |
| Embedding | All-reduce | Padded input | 48 MiB | 2 MiB |
| LM head | All-gather | Full gathered output including all padded DP replicas | 64 MiB | 15 MiB |

Above these limits, embedding uses reduce-scatter followed by TP all-reduce.
The LM head uses DP all-to-all followed by PCP × TP all-gather.
With TP size one, embedding only needs reduce-scatter. The LM head only
needs all-gather within a single DP replica or all-to-all when sharded
across DP alone.

For large two-stage logits exchanges in eager mode, align each destination
block of at least 8 MiB to 128 bytes before the DP all-to-all. The second
collective can keep that alignment on full replicas. Short replicas
discard unused rows before gathering within PCP × TP.

Greedy and top-k selection account for all vocabulary shards. An LM head
spanning multiple DP ranks does not support prompt logprobs or the
combination of pipeline parallelism and asynchronous scheduling. Embedding
alone can span DP without restricting prompt logprobs. Speculative decoding
requires matching draft and target TP sizes. Multi-module and Gemma 4 MTP
are unsupported with sharded vocabulary weights.

#### Decoder projections

The following groups split selected decoder projections across DP ranks.
Each size must divide DP. They require model TP, PCP, DCP and PP sizes of one.
Support depends on the model's actual layers and the platform's kernels.

| Group | Sharded weights | Communication |
| ----- | --------------- | ------------- |
| `o_proj` | Attention output projection | All-to-all input channels, then reduce-scatter partial outputs. |
| `mlp` | Dense feed-forward layers in an MoE model | All-gather input rows, then reduce-scatter after the down projection. |
| `shared_expert` | Shared expert MLP | Same as a dense MLP. Routed experts keep their own layout. |
| `qkv_iproj` | Kimi or GLM-5-Next linear attention input projections | All-gather rows and return projected head slices by all-to-all. |
| `g_proj` | Supported Kimi or GLM-5-Next gate projections | Exchange projected channels with the token owner. Compatible packed slices share a collective. |

For example, `-tp 1 -dp 4 --enable-expert-parallel -tp.o_proj 4` splits the
attention output projection across four ranks. Use `-tp.mlp` only for models
with dense decoder layers and `-tp.shared_expert` only for models with a
separate shared MLP. Fused implementations that bypass these layers can
require a platform-specific implementation. Projections use the current
DP subgroup's token maximum in eager mode and the graph bucket during
capture and replay.

For block-quantized packed QKV and gate projections, load each matrix's
scales separately if a checkpoint boundary falls inside a block. The
portable implementation can place one partial block last in the local
GEMM and restore the original output order. Each sharded matrix must
either split on block boundaries or fit in one shared output block.
Ambiguous fused scales and multiple partial blocks are rejected.

Groups that span DP require an MoE model whose replicas step together.
Per-layer sharding is incompatible with LoRA, batch-sharded sampling,
microbatching, elastic EP and fault tolerance.

Load the original checkpoint when layer groups span PCP or DP.
The `sharded_state` and `runai_streamer_sharded` formats identify shards
only by PP and TP rank. Saving sharded state is also unsupported.

ZAYA's `single_forward` and `double_forward` drafting methods add rows
after DP synchronization. Keep the embedding within a single DP replica
when using these methods.

When reloading weights with online quantization, reload all members of a
sharding group together. A scale reduction can block if only a subset of
the DP replicas enters the reload.

## Technical Discussions

The main discussions happen in the `#sig-context-parallel` channel of [vLLM Slack](https://slack.vllm.ai/).
