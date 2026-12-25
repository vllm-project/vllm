# Spec-Driven TP Slicing

In [disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/),
two prefill ranks (P0 and P1) might hand a request to four decode ranks
(D0 through D3). Should P0 send half of its cache to D0 and half to D1,
or send both ranks a full copy?

The tensor parallel (TP) sizes alone cannot tell us. Even with the same
attention backend, the answer can change with the number of KV heads.

## Why describe the layout once?

A KV connector moves cache data between engines. To decide which bytes
to transfer, it needs to know how a layer partitions its state. If every
connector infers that from the model type and page size, adding a new
layout can require another branch in both NIXL and Mooncake.

The layer already knows how it stores its state. Its
[`KVCacheSpec`][vllm.v1.kv_cache_interface.KVCacheSpec] describes the local
cache layout, including the shapes, data types and boundaries of its
components. **The spec needs no information about the peer.** Shared
logic matches the two sides and translates the result into byte ranges.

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

## A common logical layout

vLLM uses `[B, H, N, C]` as the logical layout for one layer's cache on
one rank. A tensor *view* lets a backend present this layout without
rearranging the underlying bytes. For grouped-query attention (GQA),
the axes have the following meaning.

```text
Dimension        0          1          2          3
                 |          |          |          |
Shape         [  B,         H,         N,         C   ]
Logical view  [blocks,   KV heads,   states,   content]
                            ^
                         TP axis
```

For example, a local view of shape `[100, 4, 16, 256]` holds 100 blocks,
four KV heads, 16 token positions per block and 256 elements of K and V
combined per head per token.

The cache spec's
[`slice_for_tp_transfer`][vllm.v1.kv_cache_interface.KVCacheSpec.slice_for_tp_transfer]
method takes this local view as its only input.

```python
def slice_for_tp_transfer(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
    ...
```

It returns one named view for each component that TP splits independently.
**Dimension 1 (`dim=1`) is the TP axis of every returned view.** Each rank
holds a contiguous slice along that logical axis or a replica of one.
The bytes of a slice can be scattered in memory.

## Matching shards across ranks

### Splitting KV heads in GQA

Consider a layer with eight KV heads. Line up the local views in rank
order along the head axis. Each column below represents the same KV
head on both engines.

```text
KV head        0    1    2    3    4    5    6    7
             +-------------------+-------------------+
Prefill TP2  |        P0         |        P1         |
             +---------+---------+---------+---------+
Decode TP4   |   D0    |   D1    |   D2    |   D3    |
             +---------+---------+---------+---------+
```

[`pair_shards`][vllm.distributed.kv_transfer.kv_connector.utils.pair_shards]
uses the TP sizes and the length of each local view along dimension 1
to find where the ranks overlap. D1 needs heads 2 and 3. Those are the
last two heads on P0 and the entire local view on D1.

P0 exposes the same four heads whether decode uses TP2 or TP4. For TP4
decode, the split of P0's view is equivalent to this PyTorch operation.

```python
for_d0, for_d1 = p0_view.chunk(2, dim=1)
```

### Replicating KV heads in GQA

Keep the same TP sizes and reduce the number of KV heads to two.
Each prefill rank holds one head. With four decode ranks, each head
is replicated across two ranks.

```text
Prefill (TP2)                     Decode (TP4)

P0 [ H0 ] -------------+-------> D0 [ H0 ]
                       +-------> D1 [ H0 ]

P1 [ H1 ] -------------+-------> D2 [ H1 ]
                       +-------> D3 [ H1 ]
```

This answers the opening question. With eight heads, P0 splits its
view. With two heads, P0 sends its entire view to both D0 and D1.

### Replicating the latent cache in MLA

What if several senders can supply the same slice? Multi-head latent
attention (MLA) caches a latent representation that all attention heads
share. The spec exposes a single logical head, and every TP rank holds
the full latent cache for the block.

```text
Prefill (TP2)                     Decode (TP4)

P0 [ latent ] ---------+-------> D0 [ latent ]
                       +-------> D1 [ latent ]

P1 [ latent ] ---------+-------> D2 [ latent ]
                       +-------> D3 [ latent ]
```

In the previous GQA example, D0 had to read from P0. Here either P0 or
P1 could supply D0. The same pairing works in both cases because each
local view has length one along the TP axis and **each receiver needs
only one copy**. `pair_shards` needs no MLA-specific branch.

## Multiple components in one tensor

A Gated DeltaNet (GDN) layer stores convolution history for three channel
groups in a single tensor. A second tensor holds the recurrent state.
With TP1 prefill and TP2 decode, D0 needs the first half of **each
group** and D1 needs the second half. The suffixes 0 and 1 below
identify the destination ranks.

```text
P0's tensors       Convolution history        Recurrent state
               +---------+---------+---------+  +---------+
               | q0 | q1 | k0 | k1 | v0 | v1 |  | R0 | R1 |
               +---------+---------+---------+  +---------+

P0's views           D0   D1       TP axis
                    +----+----+
conv/q              | q0 | q1 |    channels
conv/k              | k0 | k1 |    channels
conv/v              | v0 | v1 |    channels
Recurrent state     | R0 | R1 |    heads
                    +----+----+
```

The GDN spec exposes **four views over two tensors** without copying
any data. Each view puts its own TP axis at dimension 1, so the GQA
matching rule applies independently to every row.

**The name identifies the component.** Even if `conv/q` and `conv/k`
have identical shapes, `pair_shards` pairs P0's `conv/k` with D0's
`conv/k` by looking up the same key in both specs' dictionaries.

**The rank determines the slice.** If `conv/k` has eight channels,
D0 takes channels 0 through 3 (`k0`) and D1 takes channels 4 through 7
(`k1`).

## From logical slices to physical bytes

How many contiguous byte ranges make up one logical slice? Consider
a GQA block with two heads and three tokens. Each cell holds one
head's K and V for one token. D0 needs head H0 at all three positions.

```text
Head-major   | H0t0 H0t1 H0t2 | H1t0 H1t1 H1t2 |
               <------------>
                    D0

Token-major  | H0t0 H1t0 | H0t1 H1t1 | H0t2 H1t2 |
               <-->        <-->        <-->
                D0          D0          D0
```

The same logical slice occupies one range in head-major order and
three in token-major order.
[`contiguous_byte_ranges`][vllm.distributed.kv_transfer.kv_connector.utils.contiguous_byte_ranges]
uses the offsets and strides of the paired views to find ranges that
are contiguous **on both sides**.

The offsets can also differ. Return to the GDN example and follow
`k0` through one block with a channel-first convolution layout and
no padding.

```text
P0  | q0 | q1 | k0 | k1 | v0 | v1 | R0 | R1 |
D0  | q0 | k0 | v0 | R0 |
D1  | q1 | k1 | v1 | R1 |
```

On P0, `k0` follows both `q0` and `q1`. On D0, it follows only `q0`.
If `q0`, `q1` and `k0` each occupy 32 bytes, the range for `k0` is
`(64, 32, 32)`, giving the source offset, destination offset and length
in bytes.

## How connectors use the ranges

[NIXL](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/)
and [Mooncake](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/)
combine the ranges for one block with the request's physical block IDs.
For example, the same range for `k0` applies to both block pairs below.

```text
P0 block 17 + 64 bytes  ---- 32 bytes ---->  D0 block 5 + 32 bytes
P0 block 23 + 64 bytes  ---- 32 bytes ---->  D0 block 9 + 32 bytes
```

Each connector checks which layouts it supports and handles its own
transfer protocol.

## Adding a cache layout

Identify the components that TP partitions independently. Give each a
consistent name across ranks and expose its TP axis as dimension 1.
If the layout fits this convention, the existing shard matching and
byte-range logic works unchanged. Test the result by reconstructing
each decode rank's local state from the prefill pages.

See the [KV layout RFC](https://github.com/vllm-project/vllm/issues/42082)
and the [NIXL](https://github.com/vllm-project/vllm/pull/67559) and
[Mooncake](https://github.com/vllm-project/vllm/pull/76118) implementations.
