# Context Parallelism Architecture

Long-context LLM inference hits two opposite bottlenecks. Prefill is compute-bound—dense causal attention scales quadratically with prompt length and dominates **Time to First Token (TTFT)**. Decode is memory-bound—long KV caches cap concurrency and saturate HBM bandwidth, driving **Time Per Output Token (TPOT)**.

Because one parallelism axis cannot solve both well, vLLM splits Context Parallelism (CP) into two orthogonal dimensions: **Prefill Context Parallelism (PCP)** to parallelize long prompts across additional GPUs, and **Decode Context Parallelism (DCP)** to shard the KV cache across existing GPUs. This document explains the core ideas, algorithms, and tradeoffs behind both. For CLI flags and deployment recipes, see the [Context Parallel Deployment Guide](../serving/context_parallel_deployment.md).

!!! note
    Context Parallelism in vLLM is under active development, and its implementation and supported topologies continue to evolve. This design document is based on commit [`afee139e`](https://github.com/vllm-project/vllm/commit/afee139e11ffa76a02bb426246aa46fb190eca6f).

## Overview and Parallel Topology

Standard Tensor Parallelism (TP) splits weights and query heads across `TP` GPUs. Whenever `TP` exceeds the number of KV heads—most notably in Multi-Head Latent Attention (MLA), which stores one shared compressed KV latent per token, or in Grouped-Query Attention (GQA) with few KV heads—multiple TP ranks store identical copies of the KV cache.

PCP and DCP address complementary sides of this problem:

| Dimension | Primary Goal | Extra GPUs | KV Cache Ownership | Best For |
| --- | --- | --- | --- | --- |
| **PCP** | Parallelize long-prompt compute (lower TTFT vs. DP; lower TTFT and higher throughput vs. TP) | Multiplies GPUs by `PCP` | Full KV replica per rank when `DCP = 1` | Compute-bound long prompts, especially on indexer-based sparse-attention models (DSA / sparse MLA) |
| **DCP** | Expand KV capacity in prefill and decode, and shard decode KV reads (lower TPOT on long sequences) | Zero — reuses existing `TP` and/or `PCP` ranks | Sequence-sharded within each `DCP` group | Larger KV capacity and memory-bound long-context decode |
| **PCP + DCP** | Lower TTFT while eliminating KV duplication within each DCP group—and across both axes when `DCP = PCP * TP` | Multiplies GPUs by `PCP`; `DCP` overlays `PCP` or `PCP x TP` | Sequence-sharded within each `DCP` group | Ultra-long prompts needing fast prefill and high capacity |

vLLM arranges workers in a five-dimensional logical mesh:

$$
\text{ExternalDP} \times \text{DP} \times \text{PP} \times \text{PCP} \times \text{TP}
$$

Within a single DP replica and pipeline stage, workers form a 2D `PCP x TP` grid: TP groups span rows (sharding heads and weights), while PCP groups span columns (sharding prefill tokens). **DCP adds no GPUs**; it overlays existing ranks along `PCP` first and `TP` second, ordered by global rank for collective consistency:

- **Standalone DCP (`PCP = 1`)**: `DCP` divides `TP` (`TP % DCP == 0`), subject to attention head layout and backend capability.
- **Combined with PCP (`PCP > 1`)**: `DCP` must equal `1` (disabled), `PCP`, or `PCP * TP`. With `DCP = PCP`, each DCP group spans one PCP column and shares the same TP head slice; with `DCP = PCP * TP`, a single DCP group covers the entire `PCP x TP` plane across distinct TP head slices.

![PCP x TP parallel mesh and DCP group overlays](../assets/design/context_parallel/01-cp-parallel-mesh.svg)

## Prefill Context Parallelism (PCP)

PCP builds on [Model Runner V2](model_runner_v2.md) and targets MLA models, delivering its strongest gains on indexer-based sparse-attention architectures such as DeepSeek Sparse Attention (DSA) and sparse MLA—lowering TTFT compared to DP, and delivering both lower TTFT and higher throughput compared to TP. Its partitioning and cross-rank collectives apply to partitioned target-model forward steps—auxiliary steps on the same workers, such as local draft decode, may run unpartitioned without decode round-robin splitting or cross-PCP KV gather. The architecture rests on three ideas: keeping the scheduler completely blind to PCP, balancing dense causal attention with Head-Tail splitting, and trading ring communication for a compact Full-KV Gather.

### Virtual Batch: Decoupling Scheduling from Execution

Making the scheduler aware of per-rank prompt fragments would complicate token budgeting, preemption, and KV allocation. Instead, the scheduler stays entirely on the **global batch**—it budgets tokens and allocates KV blocks as if `PCP = 1`.

At the model-runner boundary, each PCP rank slices its assigned tokens out of the global batch and pads them to a shared token count, forming a rank-local **Virtual Batch** with decode rows first and prefill fragments second. Uniform padding lets every rank run collectives in lockstep, even when a rank owns fewer tokens or none at all. After the final layer, ranks `all_gather` hidden states across the PCP group and use a saved **restore index** to recover the original global batch order, so logits and sampling run unchanged on the global view.

### Head-Tail Splitting and Round-Robin Decode

A naive contiguous split of a prompt of length $L$ creates severe load imbalance under dense causal attention: the first rank attends to short prefixes, while the last rank attends to nearly the entire prompt.

PCP fixes this with **Head-Tail (Dual-Chunk)** partitioning. Each scheduled prefill is divided into up to $2 \times \mathrm{PCP}$ chunks of size $\lceil L / (2 \times \mathrm{PCP}) \rceil$, and each rank receives one early chunk paired with one symmetric late chunk:

$$
\mathrm{chunks}(\mathrm{pcp\_rank}) = \bigl(\,\mathrm{pcp\_rank},\; 2 \times \mathrm{PCP} - 1 - \mathrm{pcp\_rank}\,\bigr)
$$

When chunks have equal length, pairing a light head with a heavy tail balances idealized QK-pair work in dense causal attention across all PCP ranks exactly. When $L$ is not evenly divisible, trailing chunks may be shorter or empty, and standalone PCP simply skips empty trailing chunks. Each fragment keeps its global token positions and computed-prefix length so causal masking stays exact:

```text
Global prompt chunks (PCP = 4): | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 |
pcp_rank 0:                     | C0 |                             | C7 |
pcp_rank 1:                          | C1 |                   | C6 |
pcp_rank 2:                               | C2 |         | C5 |
pcp_rank 3:                                    | C3 | C4 |
```

For partitioned target-model decode under standalone PCP (`DCP = 1`), every PCP rank keeps a full replica of the KV cache for its TP head slice. Because no request's history is pinned to a single rank, vLLM distributes active decode requests round-robin across PCP ranks each step (`decode_ordinal % PCP`), letting ownership rotate freely as requests join or finish.

![PCP Virtual Batch and Head-Tail partitioning flow](../assets/design/context_parallel/02-pcp-virtual-batch.svg)

### Why Full-KV Gather Instead of Ring Attention

Ring Attention avoids holding full KV on each GPU by passing KV blocks around a ring over `PCP` sequential communication rounds, which adds synchronization latency and complicates paged KV kernels. vLLM takes a **Partial-Query, Full-KV** approach instead.

This choice pairs naturally with MLA. Because MLA compresses keys and values into a small shared latent vector plus compact RoPE keys, running a pre-cache cross-PCP KV gather stage during partitioned forward steps—collecting newly projected latent KV, RoPE keys, and, where applicable, sparse indexer keys across prefill fragments and owned decode rows—is inexpensive. Each rank writes all gathered real tokens into its own full KV cache replica (masking out padding rows via a sentinel slot) and then runs standard local attention kernels over its own query fragments against the full visible context.

For dense MLA prefill with cached history or earlier fragments from the same step, each fragment computes causal attention over its own locally projected KV, attends to the earlier visible context in the local KV cache, and combines the two via Log-Sum-Exp (LSE) merge; an initial fragment with no prior context skips the history merge directly. Sparse attention instead attends directly over selected positions in the visible context without a separate dense history LSE merge. **Chunked prefill** falls out with zero special cases: each newly scheduled chunk goes through the exact same Head-Tail split and pre-cache KV gather against the already-cached prefix.

After attention, dense FFN layers remain rank-local on each GPU's Virtual Batch, whereas MoE layers still coordinate across PCP ranks: when Expert Parallelism (EP) is enabled, EP spans `DP x PCP x TP`, and when EP all-to-all kernels are not used, MoE runs a cross-PCP `all_gather` before experts and a `reduce_scatter` afterward.

![Standalone PCP Full-KV Gather per-layer execution](../assets/design/context_parallel/03-pcp-kv-gather.svg)

## Decode Context Parallelism (DCP)

DCP scales KV cache capacity and decode memory bandwidth **without adding GPUs**. By sharding every sequence's KV cache along the sequence dimension across the `DCP` ranks in a group, it removes intra-group KV duplication—multiplying effective token capacity per GPU by up to `DCP` on sharded layers. Across execution phases, DCP primarily increases KV cache capacity during prefill, while during decode it expands capacity and trades extra cross-GPU collective communication against KV read bandwidth—degrading TPOT on short sequences and lowering TPOT on long sequences.

### Virtual Block Size (`B × DCP`)

The central abstraction in vLLM's DCP is the **Virtual Block**:

$$
\text{Virtual Block Size} = B \times \mathrm{DCP}
$$

where $B$ is each GPU's local physical block size. Every GPU still allocates ordinary physical pages of $B$ tokens, but logically vLLM binds the same `blk_id` across all `DCP` ranks into a single Virtual Block covering $B \times \mathrm{DCP}$ global tokens. This cleanly separates cluster-wide memory management from device-local kernels:

- **Shared block tables**: In a single sharded KV cache group, block allocation and request block tables operate in Virtual Block units while the scheduler still budgets in tokens. In multi-group hybrid models, each group tracks its own effective block span on a unified alignment boundary. Either way, every rank in a DCP group receives identical block IDs with no per-rank allocation logic.
- **Synchronized Prefix Caching**: In a single sharded group, [Automatic Prefix Caching](prefix_caching.md) hashes and evicts full Virtual Blocks; multi-group layouts may hash at a finer compatible granularity. Because all `DCP` physical shards share one `blk_id` and lifecycle, cache hits and evictions stay consistent across ranks automatically.
- **Rank-local KV addressing**: KV addresses and physical pages are strictly rank-local—attention kernels index into local physical blocks of size $B$ and their local KV shard without remote GPU memory addresses. Some backends still consume global sequence lengths and shard metadata alongside local lengths to enforce exact multi-token causal masking.

### Interleaved Token Placement

Contiguous sequence sharding breaks down during decode: newly generated tokens would always append to the last rank, concentrating both KV memory growth and decode compute on a single GPU.

vLLM avoids this by assigning tokens round-robin across `DCP` ranks in strides of `interleave_size` ($I$, with $B \bmod I = 0$). Token-level interleaving ($I = 1$, default) yields the tightest load balance, keeping per-rank lengths within 1 token of each other. Block-level interleaving ($I = B$) fills an entire physical block on one rank before advancing to the next, keeping physical blocks contiguous for cross-instance KV transfer while still balancing across Virtual Blocks.

For any global token position $x \ge 0$, its Virtual Block, owning rank, and local physical offset are given by:

$$
\begin{aligned}
\mathrm{virtual\_block\_idx}(x) &= \left\lfloor \frac{x}{B \times \mathrm{DCP}} \right\rfloor, &
v &= x \bmod (B \times \mathrm{DCP}) \\[4pt]
\mathrm{owner\_rank}(x) &= \left\lfloor \frac{v}{I} \right\rfloor \bmod \mathrm{DCP}, &
\mathrm{local\_slot\_offset}(x) &= \left\lfloor \frac{v}{I \times \mathrm{DCP}} \right\rfloor \times I + (v \bmod I)
\end{aligned}
$$

For a sequence of total length $L$, the number of tokens stored on `dcp_rank` is:

$$
L_{\mathrm{local}}(\mathrm{dcp\_rank}) = \left\lfloor \frac{L}{I \times \mathrm{DCP}} \right\rfloor \times I + \operatorname{clip}\!\bigl(\,(L \bmod (I \times \mathrm{DCP})) - \mathrm{dcp\_rank} \times I,\; 0,\; I\,\bigr)
$$

![DCP Virtual Block size and interleaved token placement](../assets/design/context_parallel/04-dcp-virtual-block.svg)

With $B = 8$, `DCP = 4`, and $I = 2$, a single Virtual Block covers 32 tokens as shown above. For a partial sequence of $L = 13$ tokens (`t0..t12`), ranks `0..3` hold `[4, 4, 3, 2]` tokens respectively. Only the owning rank writes each token while non-owners receive a sentinel ignore slot. At read time, every rank looks up the same `blk_id` in the shared block table—avoiding physical block `0`, which is reserved as the null block—and reads its local $L_{\text{local}}$ slots directly; for instance, `blk_id = 7` maps local offsets `0..7` to flat slots `56..63`.

### Sharded Attention and LSE Merge

Gathering a long KV cache over the network during decode would defeat sequence sharding. Instead, DCP **exchanges the much smaller queries and partial attention outputs while keeping KV shards local**. On long sequences where KV cache reads dominate decode latency, splitting those reads across GPUs lowers TPOT; on short sequences, however, the extra cross-GPU collective overhead can outweigh those bandwidth savings and increase TPOT.

In the typical full-context sharded MLA decode path, each rank first obtains the full query heads of its DCP group—either via a DCP `all_gather` along the head dimension, or, for MLA with small query projections, by optionally replicating the query projection weights at load time to skip that collective. Every rank then runs local paged attention against its own $L_{\text{local}}$ KV shard, producing a partial output $O_r$ and per-head softmax $\text{LSE}_r$.

Because softmax normalization decomposes across disjoint key/value partitions, the exact global output across ranks $r \in \{0, \dots, \mathrm{DCP} - 1\}$ is recovered via LSE merge:

$$
m = \max_{r} \text{LSE}_r, \qquad w_r = \exp(\text{LSE}_r - m), \qquad O_{\text{global}} = \frac{\sum_{r} w_r \, O_r}{\sum_{r} w_r}
$$

The formula above uses natural log; backends returning base-2 LSE use $\exp_2$ or convert bases equivalently. Any rank holding zero local tokens for a short sequence or padding row sets $\text{LSE}_r = -\infty$ and explicitly zeros its output contribution before reduction, and rows where all shards are empty safely return zero.

vLLM's general DCP merge path provides two collective families—configured across `ag_rs`, `a2a`, and the fused A2A variant `flashinfer_a2a_fused`—to combine partial outputs and return each rank's TP-local heads. While `ag_rs` is the fallback default on the general path, individual models may override that default to `a2a`, and specialized attention backends may fix their own A2A-based merge such as direct symmetric-memory A2A or NCCL A2A:

- **`ag_rs` (general-path fallback default)**: Gathers LSE scalars with `all_gather(LSE)`, rescales each $O_r$ locally by $w_r / \sum_k w_k$, and runs `reduce_scatter(O)` along the head dimension. It serves as the general fallback default and extends directly to `PCP + DCP` via `all_reduce`, using two collectives in the merge stage.
- **`a2a` family (low-latency path)**: Packs $(O_r, \text{LSE}_r)$ by destination TP head slice, exchanges them in a single `all_to_all`, and reduces locally. On a standard MLA decode path with a query `all_gather`, this trims attention from 3 collectives per layer to 2—query replication saves another, while sparse indexers may add separate collectives—and fused symmetric-memory variants such as `flashinfer_a2a_fused` further cut launch and NVLink overhead.

![DCP decode execution and LSE merge backends](../assets/design/context_parallel/05-dcp-decode-flow.svg)

*Note: the diagram illustrates the typical full-context sharded MLA decode path; sparse attention backends can restrict each query to selected KV positions, while two-stage backends such as FlashAttention GQA run DCP merge only over non-causal history and then combine it with local current-token attention.*

**Prefill and two-stage decode with cached history.** During prefill—and during decode on two-stage backends such as FlashAttention GQA—each new token is written only on its owning `dcp_rank`. Because newly scheduled tokens are already present locally, backends that support history-skipping can run purely locally with zero DCP context communication whenever the entire batch has no cached history. When sharded historical KV is present, vLLM follows two representative strategies: dense MLA prefill gathers bounded chunks of compact compressed latents across DCP and merges prefix attention with local causal attention via LSE, whereas FlashAttention GQA runs DCP-merged non-causal attention over historical KV—through `ag_rs` or `a2a`—and fuses that result with local current-token attention.

### Gather-Based DCP (`--dcp-gather`)

Sharded attention needs DCP support in every attention backend the model uses. `--dcp-gather` runs DCP for MLA models without it: the KV cache keeps the sharded layout above with a block-sized interleave ($I = B$, so rank $r$ stores page $r$ of every Virtual Block) and capacity still scales with `DCP`, but attention runs as if `DCP = 1` on a scratch cache that holds every rank's pages.

- **Symmetric-memory KV cache.** Each rank allocates its KV cache from symmetric memory, so its peers can read it directly over NVLink.
- **Layer-ahead pull.** Before each layer's attention, a side stream copies the batch's pages from every rank into that layer's scratch cache, overlapped with the previous layer's output projection and MoE. Only blocks holding already-computed tokens are pulled; the step's new tokens are written by the layer before it reads them.
- **Write-back.** After the layer's last KV access, the side stream copies the pages this rank owns among the step's new blocks back to its own cache. A layer marks those accesses with `acquire` and `release` calls on the gather runtime; attention backends are unchanged. Models whose layers make these calls declare `supports_dcp_gather = True`; others reject `--dcp-gather`.
- **Ordering.** A layer's first KV write waits for its pull: under `--dcp-gather`, KV cache writes break CUDA graph capture so `acquire` also runs on replay. Block copies (copy-on-write of a partial prefix hit) finish on every rank before any rank pulls the copied pages.
- **Kernel blocks.** Block tables keep the scheduler's Virtual Blocks but hold kernel blocks `blk_id × DCP + r`, so attention addresses the scratch cache directly with the physical block size $B$.

The KV cache planner sizes the pool with each block's physical stride plus one scratch page per rank and distinct sharded cache shape; caches that stay replicated, such as sliding windows, need none. Every layer runs with the model's TP and no DCP groups (no `-dcp.<group>` sizes or replicated queries); only the KV cache layout keeps the DCP size. Because acquire and release run eagerly between graph pieces, full CUDA graphs fall back to `PIECEWISE`. DeepSeek-V4, which has no native DCP, always runs DCP this way.

## Combining PCP and DCP

Stacking PCP and DCP accelerates long-prompt prefill while keeping the KV cache sequence-sharded across `PCP` (`DCP = PCP`) or across the full `PCP x TP` plane (`DCP = PCP * TP`). Combined `PCP + DCP` is currently supported on compatible sparse MLA models and backends using the `ag_rs` merge path.

**Uniform global KV gather in sparse MLA.** Because PCP assigns different Head-Tail query fragments to each rank, sizing DCP KV gathers from rank-local query chunks could cause ranks to issue mismatched collectives. Sparse MLA avoids this by deriving a uniform, bounded KV gather plan from the global request view—sizing gathers over each request's full visible sequence KV, combining the cached prefix with newly written current-step KV, using shared chunk boundaries and padded shard lengths across the DCP group—so every rank participates in identically sized collectives regardless of its local fragment length, including on initial prefill steps with no cached prefix.

**How prefill and decode compose.** Prefill keeps the $2 \times \mathrm{PCP}$ Head-Tail Virtual Batch—except when ceiling-rounded chunking would leave an empty trailing chunk, in which case the scheduled prefill is replicated across PCP ranks so no rank drops a chunk. On KV-producing layers, partitioned prefill inputs run a cross-PCP KV gather stage—covering latent KV, RoPE keys, and, when the layer owns and updates a sparse indexer, indexer keys—then intersect the PCP write mask with DCP slot ownership so each token lands on a single owner per DCP group; read-only KV-sharing layers reuse their source layer's cache and skip both the pre-write gather and KV update. Before attention, ranks gather each request's full visible sequence KV—both the cached prefix and newly written current-step KV—uniformly via the global plan.

Decode cannot use single-owner round-robin once KV is sharded across ranks. Instead, decode requests are **replicated** across all PCP ranks so every rank attends against its own KV shard. On KV-producing layers, PCP rank 0 identifies the canonical row for write-slot deduplication and final sampling restoration, while the single owning rank per DCP group writes its local decode KV directly; some implementations also broadcast replicated rows across PCP ranks to suppress cross-layer numerical drift.

**Full-plane TP head exchange and decode-only DCP merge.** When `DCP = PCP`, ranks in each DCP group already share the same TP head slice, so no TP query `all_gather` or output head slicing is needed. When `DCP > PCP` (the full `PCP x TP` plane with `TP > 1`), ranks run a TP `all_gather` along the head dimension across **all** sparse MQA rows—covering both prefill and decode rows, even in pure-prefill steps with no decode rows—before splitting into per-branch attention. Prefill rows run local sparse attention directly on the gathered queries against the uniformly gathered KV; decode rows run local sharded attention and merge partial outputs across DCP via LSE-weighted `all_reduce`—rather than `reduce_scatter`, because DCP spans replicated PCP ranks. Finally, when `DCP > PCP`, the combined prefill and decode attention output is sliced back to each rank's TP-local heads before output projection. After the final layer, hidden states are gathered across PCP and restored to global order.

![Combined PCP and DCP per-layer architecture](../assets/design/context_parallel/06-pcp-dcp-combined.svg)

## Key Design Tradeoffs and Further Reading

- **Lockstep collectives**: Every rank in a PCP or DCP group must take identical collective branches on every step. Decisions such as skipping DCP context attention must rely strictly on rank-invariant global sequence lengths—never on whether one rank's local shard is empty.
- **Model scope**: PCP runs on Model Runner V2 and targets MLA models; standalone DCP supports MLA and GQA subject to head layout and backend capability; combined `PCP + DCP` is currently supported for compatible sparse MLA models with `ag_rs`.
- **Hybrid KV cache groups**: In models with multiple KV cache groups, DCP sequence sharding and Virtual Block Size expansion apply only to sharding-capable full-attention-class groups. Replicated groups such as Mamba retain their own unsharded granularity, and other layer groups must satisfy DCP compatibility constraints.
- **CUDA Graphs**: Under PCP, Virtual Batches align token counts across ranks for collective execution; supported pure-decode batches can also pad the request dimension for full CUDA graphs, while prefill and mixed batches use piecewise CUDA graphs or eager execution. Under standalone DCP, full versus piecewise capture depends on the attention backend and graph mode.

### Further Reading

- [Context Parallel Deployment Guide](../serving/context_parallel_deployment.md) — user-facing flags, topology rules, and deployment recipes.
- [Architecture Overview](arch_overview.md) — vLLM V1 multi-process topology and token-budget scheduler.
- [Model Runner V2 Design](model_runner_v2.md) — persistent state and input-batch decoupling underlying PCP's Virtual Batch.
- [Automatic Prefix Caching](prefix_caching.md) — block hashing, eviction, and reuse mechanics.
- [Hybrid KV Cache Manager](hybrid_kv_cache_manager.md) — KV cache groups, page sizing, and multi-group coordination.
- [CUDA Graphs](cuda_graphs.md) — uniform decode versus non-uniform batch dispatch and capture modes.
