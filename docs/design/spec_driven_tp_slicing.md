# Spec-Driven TP Slicing

In [disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/),
prefill (P) and decode (D) can use different tensor parallel (TP) sizes.
Each worker in a TP group has a number called its *rank*. Suppose two
prefill workers (P0 and P1) hand a request to four decode workers
(D0 through D3). Should P0 split its cache between D0 and D1, or send
both ranks a full copy?

Both answers are possible, even for the same attention backend.
**The cache spec describes what a rank holds without knowing anything
about its peer.** Shared TP logic uses the descriptions from both sides
to work out who needs which slice.

## A common logical layout

vLLM uses `[B, H, N, C]` as the **common logical layout** for one
layer's cache on one rank. A *view* describes how to index a tensor
without copying its data. Backends can store the bytes in different
orders and still present the same logical view.

The [cache spec][vllm.v1.kv_cache_interface.KVCacheSpec] takes this
per-layer view as the only input to
[`slice_for_tp_transfer`][vllm.v1.kv_cache_interface.KVCacheSpec.slice_for_tp_transfer].

```python
def slice_for_tp_transfer(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
    ...
```

The method returns one named view for each part of the cache that TP
splits independently. All these views follow the same convention.
**Dimension 1 (`dim=1`) is the axis TP partitions.**

### What is dimension 1?

PyTorch numbers tensor dimensions from zero, so dimension 1 is the
second axis. For grouped-query attention (GQA), it selects KV heads.

```text
Dimension        0          1          2          3
                 |          |          |          |
Shape         [  B,         H,         N,         C   ]
Logical view  [blocks,   KV heads,   states,   content]
                            ^
                         TP axis
```

For GQA, `B` counts blocks, `H` counts local KV heads, and `N` counts
token positions in each block. `C` counts the elements in the key and
value combined for one head at one position. Other layers can expose
convolution channels along the same TP axis.

Each rank owns a contiguous slice along that logical axis or a replica
of one. Its bytes can be scattered in memory. The view's strides tell
us how far to step in memory when moving along each axis.

## Splitting KV heads in GQA

Consider a GQA layer with eight KV heads. Each prefill rank holds four
heads and each decode rank needs two.

```text
Prefill (TP2)                     Decode (TP4)

P0 [ H0 H1 H2 H3 ] ----+-------> D0 [ H0 H1 ]
                       +-------> D1 [ H2 H3 ]

P1 [ H4 H5 H6 H7 ] ----+-------> D2 [ H4 H5 ]
                       +-------> D3 [ H6 H7 ]
```

Suppose P0 holds 100 blocks of 16 tokens each, with 256 elements per
head per token for K and V combined. P0 exposes the same local view
of shape `[100, 4, 16, 256]` whether decode uses TP2 or TP4.

The peer's TP size first matters when matching shards.
[`pair_shards`][vllm.distributed.kv_transfer.kv_connector.utils.pair_shards]
uses both TP sizes and the lengths of the views along dimension 1 to
match slices at the same logical position. Here it pairs the first two
heads of P0's view with all of D0's view, and the last two with D1's.
In this example, we can express P0's split with a single PyTorch call.

```python
for_d0, for_d1 = p0_view.chunk(2, dim=1)
```

Both slices have shape `[100, 2, 16, 256]`. Each keeps all blocks and
token positions for its two heads.

## Replicating KV heads in GQA

Keep the same TP sizes and reduce the number of KV heads to two.
Each prefill rank now holds one head. Four decode ranks still need
one head each, so each head has two replicas on the decode side.

```text
Prefill (TP2)                     Decode (TP4)

P0 [ H0 ] -------------+-------> D0 [ H0 ]
                       +-------> D1 [ H0 ]

P1 [ H1 ] -------------+-------> D2 [ H1 ]
                       +-------> D3 [ H1 ]
```

The TP ratio is unchanged, but P0 now sends its entire view to both
D0 and D1. **Each receiver needs one copy of its slice.** One sender
can supply several receivers. What happens when several senders hold
the same slice?

## Replicating the latent cache in MLA

Multi-head latent attention (MLA) caches a latent representation for
each token that all attention heads share. For TP transfer, the spec
exposes a single logical head. Every TP rank holds the full latent
cache for the block.

```text
Prefill (TP2)                     Decode (TP4)

P0 [ latent ] ---------+-------> D0 [ latent ]
                       +-------> D1 [ latent ]

P1 [ latent ] ---------+-------> D2 [ latent ]
                       +-------> D3 [ latent ]
```

Compare the last two diagrams. In GQA, P0 and P1 hold different heads.
In MLA, either source can supply any receiver. The same pairing works
for both. Each local view has length one along the TP axis, and each
receiver gets one copy. `pair_shards` needs no MLA-specific branch.

## Partitioning multiple components in GDN

So far a single view has described each layer's cache.
What if several groups share a tensor and each needs its own split?

A Gated DeltaNet (GDN) layer keeps a short history of inputs to its
convolution. It stores three groups of channels in one tensor. The
names `conv/q`, `conv/k` and `conv/v` identify the history for each group.
A second tensor holds the recurrent state, which TP splits by head.

```text
                    Tensor 1                  Tensor 2
           +---------+---------+---------+-----------------+
           | conv/q  | conv/k  | conv/v  | recurrent state |
           +---------+---------+---------+-----------------+
TP axis     channels  channels  channels        heads
```

If each connector had to recover these boundaries from the model type
and page size, every new layout could add a branch to every connector.
Instead, the GDN spec exposes **four named views over two tensors**
without moving any data. Each view puts its own TP axis at dimension 1.

### Which group, and which channels in that group?

For this example, one prefill worker (P0) sends its state to two decode
workers (D0 and D1). D0 needs half of every channel group. How does it
find the data for its `conv/k` view?

**First, find the group.** Suppose P0 holds eight channels of `conv/q`
and eight of `conv/k`. Their shapes are identical. To tell them apart,
each worker's spec labels its views with the group names. These labels
are the keys in the dictionary returned by `slice_for_tp_transfer`.
To **match views by name**, `pair_shards` looks up the same key,
`"conv/k"`, in both workers' dictionaries.

**Then, find the channels.** The numbers below identify channels within
`conv/k`. Both decode workers use the same name, but D0 owns the first
four channels and D1 owns the last four.

```text
Prefill (TP1)             P0 conv/k
               +--------------+--------------+
               |  0  1  2  3  |  4  5  6  7  |
               +--------------+--------------+
                       |              |
                       v              v
Decode (TP2)     [ 0  1  2  3 ] [ 4  5  6  7 ]
                   D0 conv/k      D1 conv/k
```

The same rule that split KV heads in GQA now splits channels.
`pair_shards` only needs the two specs to agree on the name. It never
needs to know how a convolution works.

## Where are the bytes?

Call the two halves of `conv/k` in the diagram `k0` and `k1`. Use the
same numbering for the other groups and the recurrent state (`R`).
Here is how each worker stores one block of this layer's cache in
memory, assuming a channel-first convolution layout with no padding.

```text
P0  | q0 | q1 | k0 | k1 | v0 | v1 | R0 | R1 |
D0  | q0 | k0 | v0 | R0 |
D1  | q1 | k1 | v1 | R1 |
```

On P0, `k0` follows both `q0` and `q1`. On D0, it follows only `q0`.
If each of these three slices occupies 32 bytes, the same channels
start at byte 64 on P0 and byte 32 on D0.

[`contiguous_byte_ranges`][vllm.distributed.kv_transfer.kv_connector.utils.contiguous_byte_ranges]
reads the offsets and strides of the paired views. For `k0` it returns
one range, `(64, 32, 32)`, giving the source offset, destination offset
and length in bytes.

Suppose the backend now interleaves channels by time step. D0 still
needs channels 0 through 3. The spec exposes different strides and the
same pair of logical slices now maps to several byte ranges.

## How do the bytes move?

[NIXL](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/)
and [Mooncake](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/)
combine the ranges with the request's physical block IDs. For the
channel-first layout above, the connector can reuse the same range
for `k0` across block pairs.

```text
P0 block 17 + 64 bytes  ---- 32 bytes ---->  D0 block 5 + 32 bytes
P0 block 23 + 64 bytes  ---- 32 bytes ---->  D0 block 9 + 32 bytes
```

Each connector checks which layouts it supports and handles its own
transfer protocol. Neither needs to know what `conv/k` means.

## What changes when you add a cache layout?

```text
Cache spec                      What does this rank hold?
    | named local views
    +<--- peer views and TP size
    v
pair_shards                     Who needs which slice?
    | paired slices
    v
contiguous_byte_ranges          Where are the bytes?
    | byte ranges
    v
NIXL or Mooncake                How do the bytes move?
```

When adding a cache layout, identify the components that TP partitions
independently and expose each one's TP axis as dimension 1. If the
layout fits this convention, the existing matching and byte-range
logic works unchanged. Test the result by reconstructing each decode
rank's local state from the prefill pages.

See the [KV layout RFC](https://github.com/vllm-project/vllm/issues/42082)
and the [NIXL](https://github.com/vllm-project/vllm/pull/67559) and
[Mooncake](https://github.com/vllm-project/vllm/pull/76118) implementations.
