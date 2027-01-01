# Request parallelism for mixed prefill and decode

A long prefill on one data-parallel (DP) rank delays every peer at the next
expert exchange. The proposed single-node path balances token-wise work
without changing which rank schedules a request or owns its KV cache.

## Example

Suppose two ranks schedule 12 and 4 tokens. The first rank has four decode
tokens followed by an eight-token prefill. The second has only decode tokens.
Moving the last four prefill rows gives each rank eight rows for the MLP.
The second rank must return those rows before the first rank samples logits.
Both ranks keep all their decode tokens.

## Execution boundaries

1. Agree on eligible prefill spans and a deterministic transfer plan before
   entering the model. Skip transfers when no work can be moved.
2. Run token-wise operations in the balanced layout. Use the resulting row
   counts for expert dispatch. Restore owner order around attention so that
   positions, cache slots and sequence metadata remain valid.
3. For the distributed MLA path, keep queries on helpers and expose only
   the causal prefix of the owner's KV cache. New KV rows must be visible to
   readers before attention and remain on the owner for subsequent decode.

Validate row ordering and cache continuity across consecutive chunks before
comparing mixed-load throughput and latency against ordinary DP with expert
parallelism. The owner-attention path introduces two transfers per layer.
Their cost can outweigh the benefit for small imbalances.

## Experimental usage

Set `request_parallel` to the JSON boolean `true` for eager owner attention
on either supported architecture. Only GLM-5.3 DSA accepts the string
`"mla"`. Omitting the key or setting it to `false` disables sharding.

On a single node with the NVIDIA V2 runner and an mHC GLM-5-Next checkpoint,
add these flags to the server command.

```bash
vllm serve "$MODEL" --enforce-eager --data-parallel-size 2 \
    --enable-expert-parallel --additional-config '{"request_parallel":true,"decode_backend":"stock"}'
```

Each rank offers its largest multi-token prefill span. A CPU all-gather
exchanges spans and row counts on every step, including decode-only steps.
Only imbalanced steps with eligible work exchange activations. Embedding,
attention and sampling stay on the owner. Helpers run mHC and feed-forward
operations. This owner-attention mode requires eager execution.

For GLM-5.3 checkpoints using `GlmMoeDsaForCausalLM`, the same flags select
a narrower split. Each decoder layer distributes the normalized attention
output, computes the dense or expert MLP, and returns its output to the
owner before the residual addition. This keeps attention, residuals and
cache writes in their original layout. The default MoE padding mask
follows redistributed rows. Eager execution preserves local padding and
marks borrowed prefill rows active. Graph replay masks the unused tail of
the smaller capture bucket and restores the original mask afterward.

GLM-5.4 (GLM Loop) uses two KV banks in later cycles and reuses the
first cycle's sparse selection. Its configuration rejects request parallelism.

## Distributed sparse MLA on GLM-5.3

For GLM-5.3 DSA on NVIDIA with FlashInfer sparse MLA and standard FP8 KV,
select the distributed query path explicitly.

```bash
vllm serve "$MODEL" --enforce-eager \
    --data-parallel-size 8 --enable-expert-parallel \
    --attention-config '{"sparse_mla_force_mqa":true}' \
    --additional-config '{"request_parallel":"mla","decode_backend":"stock"}'
```

Each rank offers its largest prefill of at least 256 rows. The model distributes
token IDs and positions before embedding. Queries, residuals and MLP inputs stay
on the assigned rank until the final hidden states return for sampling. Each
layer routes the KV projection and index keys back to the original owner for
normalization, rotary embedding and cache insertion. On indexer layers, helpers
read temporary copies of the owner's quantized index keys and scales.
Each helper scores its own index queries with the native sparse indexer.
The original token position plus one bounds each query's visible keys,
including for a slice that begins after a cached prefix. The helper keeps
the selected logical indices for all MLA layers sharing that indexer.

Query normalization uses the same RMS reduction as the fused owner kernel.
Changing the number of rows in the BF16 index-key projection can still
change rounding and which keys cross the top-k cutoff. To check routing,
replay the same projected queries, weights, keys and scales in both layouts.
Compare causal bounds, distinct key counts and selected scores. Keys tied
at the cutoff can appear in different orders or be selected interchangeably.

With one owner the prototype broadcasts FP8 pages over NCCL, including the
cached prefix. With multiple owners, one variable-size all-to-all sends
each owner's pages only to the helpers that received queries from it.
Each helper runs sparse attention against a compact block table for each borrowed span. The helper maps logical indices
to rows in the replica. The temporary copy is discarded
after that layer. The original request and all persistent KV blocks stay on the
owner. Traffic grows with prefix length and the number of owners. This mode
does not implement direct peer reads for cache traffic.

## Breakable graphs and one-sided MoE on GLM-5.3

For the GLM-5.3 NVFP4-MXFP8 checkpoint on eight NVLink-connected B200s,
the distributed MLA path supports both `PIECEWISE` and `FULL_AND_PIECEWISE`.
These graph modes require token IDs as input. With `FULL_AND_PIECEWISE`,
compatible uniform decode batches replay a full graph.
Mixed batches still use breakable graph segments, so a decode rank can
help with a peer's prefill. Only a globally selected full replay bypasses
the RP planner regardless of token count. Pure `FULL` and
`FULL_DECODE_ONLY` lack the piecewise path that RP needs.
The following command selects one-sided FlashInfer for expert communication.
The automatic backend selector can fall back to all-gather and reduce-scatter
for mixed quantization. Verify that the worker logs show
`FlashInferNVLinkOneSidedPrepareAndFinalize` for this checkpoint.

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1 vllm serve "$MODEL" \
    --data-parallel-size 8 --enable-expert-parallel \
    --all2all-backend flashinfer_nvlink_one_sided --moe-backend flashinfer_trtllm \
    --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 16 \
    --no-enable-prefix-caching --no-enable-flashinfer-autotune \
    --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512,576,1024,2048,4096]}' \
    --attention-config '{"sparse_mla_force_mqa":true}' \
    --additional-config '{"request_parallel":"mla","decode_backend":"stock"}'
```

The runner prepares attention metadata in owner order. On a sharded step
the planner excludes graph padding and picks the smallest captured size
covering the largest helper batch. A shared graph smaller than 256 rows
per rank cannot contain an eligible prompt on any owner, so the runner
skips the plan collective for that step. Eager ranks still participate
because they can have different batch sizes. If the plan would use the
original graph size, the runner retains the owner layout and skips transfers.
For example, one 4,096-token prefill
and seven ranks decoding nine tokens each use a 576-row graph. Every
rank uses the same graph size for expert dispatch. The runner restores
the original inputs, positions and padding mask after replay. It also
pads the restored owner hidden states back to the original graph size for
MTP, with zeros in place of borrowed or padded rows.

Query projections, query normalization, rotary embedding and expert
computation run in graph segments. The cache writer and sparse attention
breaks read the current ownership plan on every replay. These breaks handle
the variable-length exchange, cache insertion, index selection and sparse
MLA. When a bucket across all ranks cannot hold 256 tokens, no eligible
prefill can use it. Those small graphs retain the fused cache write inside
capture. One-sided MoE dispatch leaves the NCCL cache transfers unchanged.
The graph path requires token IDs, stock decode, TP=PP=PCP=DCP=1 and
no LoRA or dual batch overlap. The configuration
above covers the full scheduling budget. Smaller graph limits can leave
long prefills in eager mode.

### MTP and external KV storage

The distributed MLA graph path accepts MTP with final hidden states only.
The target model restores hidden states, token IDs and positions to owner
order before proposal. Drafting and verification of decode rows stay on
the owner. Other speculation methods and auxiliary hidden states are
unsupported. For a five-token draft, add
`--speculative-config '{"method":"mtp","num_speculative_tokens":5}'`.
For performance diagnostics only, setting `rejection_sample_method` to
`synthetic` and `synthetic_acceptance_length` to 3.5 simulates acceptance.
This cannot establish output quality or real acceptance rates.

External connectors must support the installed vLLM scheduler and cache
group interfaces. For connectors exporting PyTorch storage with CUDA IPC,
disable extensible KV with `--no-enable-extensible-kv-cache` and set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` before startup.
Verify a store on one rank and a retrieve on another. A repeated request
on the same rank can hit the local prefix cache alone.

## Measuring sustained throughput

Serve the same checkpoint twice with the graph launch settings above. Add
`--served-model-name glm --host 127.0.0.1 --port 18543` for the benchmark.
For the DP control omit the `request_parallel` key. Run this command once
per server with a different output directory.

```bash
python benchmarks/benchmark_request_parallel.py results-dp
```

The client starts 72 streams and replaces each request as it completes.
It uses deterministic token IDs and verifies the generated token count
for every request. Short inputs have 64 tokens and long inputs have 4,096.
The first three phases generate 64 tokens with long prompt shares of
0%, 6.25% and 25%. These fixed lengths can synchronize completions.
The fourth phase varies outputs from 32 to 96 tokens with one long prompt
every 16 requests to spread arrivals across decode steps.

Each phase warms up for 15 seconds and measures for 60 seconds. It records
request completions at stream end, prompt tokens at first token and output
tokens on arrival. In-flight work crosses window boundaries. The output rate
therefore need not equal the request rate multiplied by output length.
Compare generated tokens/s and completed requests/s within each mix.
The three 20-second blocks describe variation within a run. Independent
repeats are needed to estimate run-to-run variability. Requests use synthetic
prompts without cache reuse, so these numbers cannot predict AgentX throughput.
