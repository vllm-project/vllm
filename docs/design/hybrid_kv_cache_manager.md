# Hybrid KV Cache Manager

!!! warning
    This document was written based on commit [458e74](https://github.com/vllm-project/vllm/commit/458e74eb907f96069e6d8a4f3c9f457001fef2ea). This feature is still in its early stage and things may change.

## What is a hybrid model?

Many recent "hybrid" LLMs combine multiple attention types within one model. For example:

1. Sliding window attention (sw) + full attention (full): gpt-oss, Gemma 2/3, Ministral, cohere, etc.
2. Mamba + full: Bamba, Minimax, etc.
3. Local chunked attention + full: Llama4

To serve these models efficiently, our [KVCacheManager][vllm.v1.core.kv_cache_manager.KVCacheManager] must:

1. Allocate different slots to different layer type, for example:
    - Full attention layers: reserve slots for **all** tokens.
    - Sliding window layers: reserve slots only for the most recent **`sliding_window_size`** tokens.
2. Support layer-specific prefix-cache rules, for example:
    - Full attention: a cache hit prefix requires **all** tokens remain in the KV cache.
    - Sliding window: a cache hit prefix only requires the last **`sliding_window_size`** tokens remain in the KV cache.

## Definitions

1. **kv hidden size**: The number of bytes to store one token's KV cache for a single layer.
2. **block size**: number of tokens inside a block. Each KV cache group (see below) has its own block size.
3. **page size**: the bytes of one block of one layer, `KVCacheSpec.page_size_bytes` in the code. For an attention layer, it is:

    $$
    \text{block_size} \times \text{kv_hidden_size}
    $$

    For a Mamba layer, it is the size of one state.

4. **slab**: the unit the KV cache memory is divided into. All slabs have the same size. The KV cache group that takes a slab cuts it into its own number of blocks, `blocks_per_slab`.

## Allocation

### High level idea

We use a single memory pool for all layer types, divided into equal slabs. Each KV cache group allocates from its own [BlockPool][vllm.v1.core.block_pool.BlockPool], and all block pools take slabs from one [SlabPool][vllm.v1.core.block_pool.SlabPool]. A group takes a whole slab and cuts it into `blocks_per_slab` blocks, so groups don't need the same page size: each attention layer keeps a block size its backend supports, and a Mamba layer stores one state per slab.

![Slab pool](../assets/design/hybrid_kv_cache_manager/slab_pool-light.svg#only-light)
![Slab pool](../assets/design/hybrid_kv_cache_manager/slab_pool-dark.svg#only-dark)

In the figure, the full attention group takes 4 blocks per slab and the Mamba group takes 1. Block IDs are local to their group: block `b` lives in slab `b // blocks_per_slab`, so slab 1 holds full attention blocks 4-7. Slab 0 is never allocated: block 0 of every group is the null block.

The slab pool counts the referenced blocks and the cached blocks of each slab. A slab is in use while any of its blocks is referenced, and free once none is. A free slab keeps its cached blocks, which prefix caching can still hit, until a group takes the slab again; slab 4 above is such a slab. The block pool that took a slab last owns it until another takes it. A block pool reaches the slabs through three calls: `claim` takes a free slab for new blocks and tells only its previous owner to drop the blocks it kept there, `hold` references a block of a slab again (for example on a prefix-cache hit), and `release` drops a reference when a block is freed and tells only the owner when the slab becomes free. Because block IDs are local to their group, the cache manager takes the IDs of blocks to evict per group.

### KV cache groups

The layers are divided into *KV cache groups*. The layers of a group share one block table, so they must have:

1. **The same attention type**, so they need the same number of blocks for a given request.
2. **The same block size and DCP sharding.**

Layers may differ in page size: for example, Qwen4Exp's PLE state shares the Gated DeltaNet group, filling part of the padding of its slab.

Before grouping, each attention layer takes the largest block size its attention backend supports that divides `--block-size`. Layers that end up with different block sizes land in different groups.

In a layer-outermost memory layout (see [Memory Layout](#memory-layout)), a slab has one region per layer of a group, and every group's slabs start at the first region. A group with fewer layers than another would leave regions of its slabs unused, so layers that could share a block table are split into groups of equal size, at most 8 per kind. The layers are dealt to the groups in turn, so each group gets an even share of every pipeline stage. Among the possible splits, the planner keeps the one in which a `max_model_len` request takes the fewest bytes.

![Group split](../assets/design/hybrid_kv_cache_manager/group_split-light.svg#only-light)
![Group split](../assets/design/hybrid_kv_cache_manager/group_split-dark.svg#only-dark)

For example, in a layer-outermost layout, a model with 10 full attention layers and 20 sliding window attention layers is divided into 3 KV cache groups:

- Group 0: 10 full attention layers (full.0 - full.9)
- Group 1: 10 sliding window attention layers (sw.0, sw.2, ..., sw.18)
- Group 2: 10 sliding window attention layers (sw.1, sw.3, ..., sw.19)

In a block-outermost layout, a block holds all the layers of its group, so groups of different sizes waste no space. The same model gets one group per kind, and a slab holds one sliding window block or two full attention blocks.

KV sharing refers to a layer using the KV cache of another layer, e.g., gemma-3n.
In these models, [KVCacheManager][vllm.v1.core.kv_cache_manager.KVCacheManager] ignores all layers with kv sharing and only allocates KV cache for layers that need kv cache, and some patches are made in model runner to apply the allocation result to kv sharing layers.

### Slab size

The planner picks the slab size and every group's `blocks_per_slab` together. It tries every slab width that is a whole number of some group's blocks, from the largest block up to 4 times it, and keeps the width in which a `max_model_len` request takes the fewest bytes, each block taking its share of a slab. Full attention and sliding window groups can take several blocks per slab, which a request grows into. A group whose requests each hold a fixed block, such as a ring buffer, packs the blocks of up to 64 requests into a slab. Other groups, such as Mamba, take one block per slab.

A group's block stride is the slab width divided by its `blocks_per_slab`, so a block can be followed by padding. The planner keeps a padded block as aligned as its bytes, up to the 16 bytes TMA loads need.

For example, Qwen3-Next-80B-A3B-Instruct-FP8 on one GPU with a bfloat16 KV cache has 12 full attention layers and 36 Gated DeltaNet layers, a kind of Mamba layer. In its layer-outermost layout, the planner makes 4 groups of 12 layers: one full attention group and three Gated DeltaNet groups. Per layer, a Gated DeltaNet state takes 1,097,728 bytes and a 64-token full attention block takes 131,072 bytes. The slab is 9 attention blocks wide, 1,179,648 bytes per layer: the full attention group takes 9 blocks per slab, and each Gated DeltaNet state takes a slab with 80 KiB of padding.

### Allocating blocks

A request's step is counted before anything changes. Each group's manager says how many new blocks the group needs, and its block pool counts the free blocks of the slabs the group holds once the request's prefix-cache hits are held, plus the free slabs those hits reopen. A group needs at least `ceil(max(0, new blocks - free blocks) / blocks_per_slab)` free slabs, and the step needs these and the reopened slabs. If the free slabs cover the step, every group gets its blocks whatever order the groups allocate in; otherwise nothing changes. A step that must leave slabs to others, the admission watermark or slabs reserved for in-flight KV loads, must fit where its groups prefer to put the blocks: squeezing into slabs other requests hold would evict their cached blocks. A reservation for an in-flight KV load counts whole slabs, since the free blocks of held slabs serve every request of the group.

The step then holds every hit and claims new blocks group by group. A group takes whole slabs beyond its minimum only from the spare slabs, those left after every group's minimum and the slabs admission keeps free. It prefers them over free blocks of held slabs only while room for the running requests' prefix-cached Mamba states to grow by a few tokens stays free.

Within that budget, the block pool first tries the block right after the request's last block: if it is free and in the same slab, the request's blocks stay contiguous. After that, `--slab-sharing-preference` decides where the remaining blocks come from:

- `exclusive` (the default) prefers whole slabs, so that a slab is freed whole when its request finishes. It continues the request's own slab, evicting a cached block if needed, then takes free slabs while it prefers them, and only then uses free blocks in slabs that other requests of the group hold.
- `shared` prefers individual blocks: it uses uncached free blocks in slabs the group holds before it takes a free slab.

Packed groups always allocate in the `shared` order, so a new request's ring takes a free block of a slab another ring already uses.

![Allocation policy](../assets/design/hybrid_kv_cache_manager/allocation_policy-light.svg#only-light)
![Allocation policy](../assets/design/hybrid_kv_cache_manager/allocation_policy-dark.svg#only-dark)

When either policy has to evict and the spare slabs allow, it compares a cached free block in a held slab with the next free slab, and evicts the one that was released first.

### Eviction

Free slabs wait in the slab pool's free slab queue, in eviction order:

1. Slabs without cached blocks, so allocation takes them before it evicts anything.
2. Slabs whose cached blocks were deprioritized, such as superseded Mamba states (see [Case 3](#case-3-mamba-models)).
3. Slabs with cached blocks, in the order they were freed (LRU).

Taking a free slab evicts every cached block in it. A slab in use can also contain cached free blocks, for example blocks a finished request left in a slab that another request still uses. The group reuses such a block alone, evicting only its contents.

A prefix-cache hit on a block of a free slab takes the slab out of the free slab queue, and the slab's other free blocks become available to the group again.

### Admission

Admission decides whether a waiting or preempted request starts now, and it sees only slab counts, never which blocks a step would take. While other requests are running, it keeps a watermark of free slabs for them, which includes headroom for their prefix-cached Mamba states to grow, and the step must fit beside it. With `scheduler_reserve_full_isl` (the default), the request must also fit a bound on the slabs of its full sequence, counted from the same free blocks and reopened slabs as the step.

## Prefix caching

For simplicity, we assume `block_size=1` in this section.

### High level idea

Each group's block pool uses a dict similar to `tuple(block_hash, group_id) -> block` to cache the full blocks. That means the same tokens of different groups are cached and evicted independently.

When a new request comes in, we check the cache hit prefix of each group, and return the intersection of these groups as the cached prefix of the request. See below for the detailed algorithm for checking the cache hit of one group & performing the intersection.

### Case 0: full attention only models

For full attention layers, blocks are allocated for all tokens in the request. For details on the underlying design, see [Prefix Caching](prefix_caching.md)

To find the longest cache hit prefix of a request, we enumerate from left (the first block) to right (the last block), checking whether the block is cached, and exit when cache misses. For example, we will return the first 7 tokens (0-6) as the cache hit prefix in the below example (blue blocks are cached):

![Prefix Caching of Full Attention](../assets/design/hybrid_kv_cache_manager/full_attn.png)

### Case 1: sliding window attention only models

For sliding window attention layers, a naive implementation for memory allocation is to allocate `sliding_window_size` blocks and fill in the blocks in a round-robin way. But this naive implementation is not compatible with prefix caching so we didn't pick this design. In vLLM,  we allocate different blocks for different tokens and free blocks that are outside the sliding window.

For a new request, the cache hit prefix only requires the last `sliding_window_size - 1` tokens being cached.
Let's say `sliding_window_size = 4` and `block_size = 1`, and the request is a 15-token prompt (blue blocks are cached):

![Prefix Caching of Sliding Window Attention](../assets/design/hybrid_kv_cache_manager/sw_attn.png)

There are 3 possible cache hit prefixes:

- cache hit length 5, compute prefill with [2, 3, 4] → [5, 6, …, 14]
- cache hit length 6, compute prefill with [3, 4, 5] → [6, 7, …, 14]
- cache hit length 14, compute prefill with [11, 12, 13] → [14] (most efficient)

We can check the cache hit from right to left, and early exit when we find a match.This is opposite from full attention, where we check from left to right and early exit when the match fails. One potential cons (compared to full attention) is that we end up iterating over the entire list of tokens when there's no match, which is often a common case. This could potentially cause non-negligible overheads, but fine with full + swa, as discussed below.

### Case 2: sliding window attention + full attention models

The first problem is how to find the cache hit prefix. We need to "intersect" the cache hits of global and sliding window attention layers by:

1. Get the longest cache hit for full attention (scanning from left to right)
2. Get the longest cache hit for sliding window attention that is within that length. Implemented by checking cache hits from right to left starting from the cache hit length of full attention.

It can be ensured that the resulting cache hit of sliding window attention layers is also a cache hit of full attention layers. This is more efficient than finding all possible prefixes of each group and doing the intersection, because our approach can exit early if there is no cache hit.

The algorithm applies to models with exactly two attention types full attention + X, where X can be an arbitrary efficient attention algorithm like sliding window, llama 4 local attention, and mamba. It doesn't support models without full attention layers, and models with more than 2 types of attention. This is enough for most hybrid models at the moment of writing this doc.

The second question is the cache eviction policy. All KV cache groups share the slab pool's free slab queue, described in [Eviction](#eviction). Blocks become eviction candidates when they are freed, either because the request is finished or the block is out of the sliding window.

### Case 3: mamba models

Models with mamba layers + full attention layers support prefix caching via the full attention + X algorithm in case 2, with the Mamba state cached at block boundaries.

Because recurrent checkpoints from older turns accumulate across every Mamba KV cache group, vLLM enables superseded-state deprioritization by default whenever prefix caching is active for Mamba groups. When a finished request caches a deeper Mamba tip past an earlier tip, the immediate predecessor (`t-1`) remains in normal LRU as a one-turn rollback fallback (and shared-prefix junctions or multi-branch fork points stay in normal LRU), while the free slabs of states two or more turns behind (`t-2` and older) are moved to the middle deprioritized tier of the free slab queue. Deprioritized slabs keep their cached states until reused, so they are evicted after uncached slabs and before normal LRU-cached slabs (such as slabs of active full-attention KV blocks). See [Automatic Prefix Caching](../features/automatic_prefix_caching.md).

## Implementation

### Overview

![Overview of Hybrid KV Cache Manager](../assets/design/hybrid_kv_cache_manager/overview.png)

The `KVCacheManager` is organized into 3 layers:

- **[KVCacheManager][vllm.v1.core.kv_cache_manager.KVCacheManager]**: The interface between the scheduler and kv cache management system.
- **[KVCacheCoordinator][vllm.v1.core.kv_cache_coordinator.KVCacheCoordinator]**: coordinate per-group SingleTypeKVCacheManagers to generate the allocation result of a request. Depending on the model's configuration, one of these coordinators is chosen:
    - **[KVCacheCoordinatorNoPrefixCache][vllm.v1.core.kv_cache_coordinator.KVCacheCoordinatorNoPrefixCache]**: Used when prefix caching is disabled.
    - **[UnitaryKVCacheCoordinator][vllm.v1.core.kv_cache_coordinator.UnitaryKVCacheCoordinator]**: If only one KV cache group. The prefix caching logic is simplified as no intersection is needed.
    - **[HybridKVCacheCoordinator][vllm.v1.core.kv_cache_coordinator.HybridKVCacheCoordinator]**: Handles exactly two KV cache groups (must include one full‑attention group plus one other efficient‑attention group). Other cases are not implemented. You can disable prefix caching to use the KVCacheCoordinatorNoPrefixCache.
- **[SingleTypeKVCacheManager][vllm.v1.core.single_type_kv_cache_manager.SingleTypeKVCacheManager]**: Each instance manages allocation and prefix caching for one KV cache group, implementing the attention‑type–specific logic (e.g., full attention, sliding window, Mamba). Each has its own `BlockPool`, and all of them share one `SlabPool`.

The blue box in the above figure shows the case with 10 full attention layers and 20 sliding window attention layers, thus:

- use `HybridKVCacheCoordinator`
- use 1 `FullAttentionManager` and 2 `SlidingWindowManager` for the 3 `KVCacheGroup`s.

### Memory Layout

The KV cache of all groups is one device allocation. Its layout puts either the layer or the block dimension outermost, depending on what the attention backends support. Block IDs are the same in both:

- **Layer-outermost** (e.g. LBHNC): the allocation is split into one region per layer of a group. Region `r` is shared by layer `r` of every group, and slab `s` is the same slice of every region. Each layer views the blocks of its group in its region, with the group's block stride.
- **Block-outermost** (e.g. BLHNC): a slab is one contiguous range of bytes. A block holds all the layers of its group, and the blocks of a slab sit side by side.

![Memory layout](../assets/design/hybrid_kv_cache_manager/memory_layout-light.svg#only-light)
![Memory layout](../assets/design/hybrid_kv_cache_manager/memory_layout-dark.svg#only-dark)

In the layer-outermost example with 10 full attention layers and 20 sliding window attention layers, all layers have the same page size, so every group takes 1 block per slab. The memory has 10 regions: region 0 is shared by full.0, sw.0 and sw.1, and each slab holds one block of whichever group took it.

### CPU offloading

The CPU tier of the offloading connector also allocates in slabs when the offloaded groups have different block bytes, without pipeline parallelism. A CPU slab is as large as the largest group's offload chunk. [CPUSlabAllocator][vllm.v1.kv_offload.cpu.slab_allocator.CPUSlabAllocator] fills each slab with chunks of one group, and returns the slab to the pool when its last chunk is removed. A chunk being transferred protects its whole slab from eviction.
