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

Some layers can use a TP, PCP or DCP size that differs from the rest of the model's. They belong to a parallelism group, whose size is set by appending the group's name to the flag: `-tp.<group>`, `-pcp.<group>` or `-dcp.<group>`. `-qp` and `-kvp` are aliases of `-pcp` and `-dcp`. Groups are nested, and a group without a size of its own uses its parent's. When a group flag is passed, the server logs each group's resolved sizes at startup, and each worker warns about a TP or DCP size that no layer of the model uses.

| Group | Layers | Example |
| ----- | ------ | ------- |
| `q_proj` | The query projection of the attention layers (on GQA models, the whole QKV projection). | `-tp 4 -tp.q_proj 2 -dcp 2` shards the heads over 2 ranks, so the 2 ranks of each DCP group hold the same heads and shard their KV cache along `T` without gathering the query: Helix attention on GQA models (`FLASH_ATTN` and Llama or the Transformers modeling backend only), query replication on MLA models (`deepseek_v2.py`, dots3). |
| `attention` | The attention between the projections. Its TP size is `tp_size / max(dcp_size, pcp.attention)` and cannot be set. | `-tp 4 -pcp.attention 2` splits the prefill queries of sparse-MLA (DSA) models by token across pairs of ranks, each attending twice the heads (ShardQ). |
| `attention.indexer` | The sparse-attention indexer of models such as GLM-5.3 and Mistral Large 4. | `-tp 4 -dcp.indexer 4` shards only the indexer's key cache along `T`; the main KV cache stays replicated, as [HiSparse](../design/hisparse.md) requires. |
| `embed_tokens` | The token embedding. Its TP size can also span the PCP ranks and then the DP ranks, which exchange their tokens' IDs and embeddings. | `-tp 1 -pcp 4 -dp 2 -tp.embed_tokens 8` holds an eighth of the embedding per rank instead of all of it. |
| `lm_head` | The LM head. Its TP size can also span the PCP ranks, which hold the same tokens when sampling. | `-tp 2 -pcp 2 -tp.lm_head 4` holds a quarter of the LM head per rank instead of half. |

`-tp.q_proj` must be `tp_size` or `tp_size / dcp_size`, every DCP size above 1 must be the same, and `-dcp.attention` is `-dcp`. ShardQ defaults to `-pcp.attention` at `tp_size` for sparse-MLA models without HiSparse, with DCP off or spanning the TP group; `-pcp.attention 1` turns it off. It applies to prefill steps of at least `sparse_mla_shard_q_min_tokens` tokens on the FlashInfer and FlashAttention sparse MLA backends, FlashMLA sparse with an FP8 DeepSeek KV cache, and on ROCm for models that opt in. `pcp.attention` must divide `tp_size` and cannot be combined with a model-wide `-pcp`. `-tp.embed_tokens` must be `tp_size`, `tp_size * pcp_size` or `tp_size * pcp_size * dp_size`, and `-tp.lm_head` `tp_size` or `tp_size * pcp_size`; with tied word embeddings they must match. Spanning the DP ranks needs an MoE model, whose DP ranks step together, without multimodal or prompt-embedding inputs. Neither works with speculative decoding, LoRA, batch-sharded sampling or elastic EP.

## Technical Discussions

The main discussions happen in the `#sig-context-parallel` channel of [vLLM Slack](https://slack.vllm.ai/).
