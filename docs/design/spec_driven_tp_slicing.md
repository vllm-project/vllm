# Spec-Driven TP Slicing

In [disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/),
prefill (P) and decode (D) can use different tensor parallel (TP) sizes.
Suppose a single prefill rank, P0, has just computed the cache for a
Gated DeltaNet (GDN) layer. A decode engine with either two or four
ranks could pick up the request.

Does the layer need to know which engine will read its cache?
**The cache spec needs no information about the peer.** It describes
what P0 holds. Shared TP logic decides which parts each decode rank
needs.

## What does the layer know?

The layer knows how it packed its state. In this example, one tensor
stores convolution history for three channel groups, `conv/q`, `conv/k`
and `conv/v`. TP splits each group independently by channel. A second
tensor holds the recurrent state, which TP splits by head.

```text
P0 (TP1)            Tensor 1                  Tensor 2
           +---------+---------+---------+-----------------+
           | conv/q  | conv/k  | conv/v  | recurrent state |
           +---------+---------+---------+-----------------+
TP axis     channels  channels  channels        heads
```

If each connector had to recover those boundaries from the model type
and page size, every new layout could add a branch to every connector.
The [cache spec][vllm.v1.kv_cache_interface.KVCacheSpec] gives the layer
one place to describe the layout.

Should the spec also decide which channels P0 sends to decode rank D0?
That would require every spec to understand how ranks on the two
engines map to each other. Consider the signature of
[`slice_for_tp_transfer`][vllm.v1.kv_cache_interface.KVCacheSpec.slice_for_tp_transfer].

```python
def slice_for_tp_transfer(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
    ...
```

The only argument is the local cache tensor. The spec exposes a named
view for each independently partitioned component. For GDN, that gives
us **four views over two tensors** without moving any data.

The views share one convention. **Dimension 1 is the axis TP splits.**
Each rank holds a contiguous slice along that logical axis or a replica
of one. The bytes backing the slice can be scattered in memory.

## Who needs which slice?

Suppose P0 holds eight channels each for `conv/q` and `conv/k`. With
TP2 decode, D0 holds four channels of each. The two views on D0 have
the same shape. How does P0 know which one corresponds to its `conv/k`?

[`pair_shards`][vllm.distributed.kv_transfer.kv_connector.utils.pair_shards]
**matches views by name**. For each key in the dictionary returned by
`slice_for_tp_transfer`, it looks up the same key in the peer's dictionary.
Here are the three convolution views for this layer.

```text
P0 (TP1)                              D0 (TP2)
views["conv/q"]   8 channels  <-->   other_views["conv/q"]   4 channels
views["conv/k"]   8 channels  <-->   other_views["conv/k"]   4 channels
views["conv/v"]  16 channels  <-->   other_views["conv/v"]   8 channels
```

Both specs must agree on the key. `pair_shards` never needs to interpret
the string `"conv/k"`.

Now that we have the two `conv/k` views, **which channels go to D0?**
The numbers below are channel indices.

```text
Prefill TP1   +---------------------------------------+
              |  0    1    2    3    4    5    6    7 |  P0
              +---------------------------------------+

Decode TP2    +-------------------+-------------------+
              |  0    1    2    3 |  4    5    6    7 |
              +-------------------+-------------------+
                       D0                  D1

Decode TP4    +---------+---------+---------+---------+
              |  0    1 |  2    3 |  4    5 |  6    7 |
              +---------+---------+---------+---------+
                  D0        D1        D2        D3
```

P0 exposes the same eight-channel view in both cases. With TP2, D0
needs channels 0 through 3. With TP4, D0 needs only channels 0 and 1.

`pair_shards` uses the TP sizes and the length of each view along
dimension 1 to pair slices at the same logical position across ranks.
If several senders hold the same slice, each receiver needs just one copy.

**What if the numbers in the diagram were KV heads?** Every box would
stay in the same place. The same reasoning applies to recurrent state
heads. Once the spec exposes the TP axis, one matching algorithm works
for all three.

## Where are the bytes?

Return to TP2. Label the two halves of each component by destination
rank. For example, `k0` holds channels 0 through 3 of `conv/k`, and
`R0` holds D0's recurrent state. The pages below have no padding and
use a channel-first convolution layout.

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
