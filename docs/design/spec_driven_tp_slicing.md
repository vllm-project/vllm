# Spec-Driven TP Slicing

In [disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/), prefill (P)
and decode (D) can use different tensor parallel (TP) sizes. A decode
rank needs the same cache contents it would have produced by running
prefill locally. Which bytes should it get from each prefill rank?

Describe how a layer partitions its state once, in the cache spec.
**The spec needs no information about the peer.** NIXL and Mooncake
share the logic that matches the two ranks' views and translates the
matching shards into byte ranges.

## How GDN partitions a cache page

Consider a Gated DeltaNet (GDN) layer with TP1 on prefill and TP2 on
decode. A single convolution state tensor stores input history for three
channel groups, `conv/q`, `conv/k` and `conv/v`. TP splits each group
independently by channel and the recurrent state by head.

The diagram assumes an unpadded page with a channel-first convolution layout.

```text
                conv/q      conv/k      conv/v  Recurrent state
             +-----+-----+-----+-----+-----+-----+-----+-----+
P0   TP1     | q0  | q1  | k0  | k1  | v0  | v1  | R0  | R1  |
             +-----+-----+-----+-----+-----+-----+-----+-----+
Bytes for D0 | q0  |     | k0  |     | v0  |     | R0  |     |
Bytes for D1 |     | q1  |     | k1  |     | v1  |     | R1  |
             +-----+-----+-----+-----+-----+-----+-----+-----+

Packed decode pages
             +-----+-----+-----+-----+
D0   TP2     | q0  | k0  | v0  | R0  |
             +-----+-----+-----+-----+
D1   TP2     | q1  | k1  | v1  | R1  |
             +-----+-----+-----+-----+
```

The GDN spec exposes **four views over two state tensors**. The same
slicing rule applies to all four. D0 takes the first half of each prefill
view along its TP axis and D1 takes the second.

## Where the layout decisions belong

The layer already knows how it packed the page. If every connector has
to reconstruct that information from the TP ratio, page size and model
type, each new packing scheme can require a new branch in every connector.
A common representation lets the layer pass that knowledge on directly.

```text
Model layers           Attention                 GDN
                        KV heads     Conv state + recurrent state
                           |                      |
                           +----------+-----------+
                                      |
Cache spec                  Named local views
                                      |
Shared TP logic                 Match shards <--- Peer views and TP size
                                      |
                          Find contiguous byte ranges
                                      |
                           +----------+-----------+
                           |                      |
Connectors                NIXL                 Mooncake
```

### Following `k0` from P0 to D0

In the GDN example, `k0` follows both `q0` and `q1` on P0, but only
`q0` on D0. Suppose `q0`, `q1` and `k0` each occupy 32 bytes.

**The [cache spec][vllm.v1.kv_cache_interface.KVCacheSpec] describes what a rank holds.**
[`slice_for_tp_transfer`][vllm.v1.kv_cache_interface.KVCacheSpec.slice_for_tp_transfer]
takes only the local cache tensor and exposes a named view for each
component without moving data. P0's `conv/k` view spans `k0` and `k1`
whether decode uses TP1 or TP2.

Dimension 1 of each view is the TP axis. Here it represents convolution
channels. For attention or recurrent state it represents heads. Each rank
owns a contiguous slice of that logical axis or a replica of one. The
corresponding bytes need not be contiguous in memory.

**The shared TP logic matches shards and locates their bytes.**
[`pair_shards`][vllm.distributed.kv_transfer.kv_connector.utils.pair_shards]
matches views by name and uses both TP sizes to pair slices covering
the same channels. With TP1 decode, D0 receives P0's entire `conv/k`
view. With TP2 decode, D0 receives `k0` and D1 receives `k1`. If several
senders hold the same slice, each receiver needs just one copy.

[`contiguous_byte_ranges`][vllm.distributed.kv_transfer.kv_connector.utils.contiguous_byte_ranges]
uses the views' storage offsets and strides to find ranges contiguous on
both sides. With TP2 decode, it returns one range for `k0`, `(64, 32, 32)`.
The first two values are byte offsets within the source and destination
pages. The third is the number of bytes to transfer.

**The connectors move the bytes.** [NIXL](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/)
and [Mooncake](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/)
combine the range with the request's physical block IDs. For example,
the same range applies to both block pairs below.

```text
P0 block 17 + 64 bytes  ---- 32 bytes ---->  D0 block 5 + 32 bytes
P0 block 23 + 64 bytes  ---- 32 bytes ---->  D0 block 9 + 32 bytes
```

Each connector controls its transfer protocol and checks which layouts
it supports. Neither needs to know what `conv/k` means.

## What changes when a cache format changes?

Suppose a GDN backend interleaves the convolution channels by time step.
The bytes for `k0` now occur in several runs. D0 still needs `q0`,
`k0`, `v0` and `R0`. Only the byte ranges change.

The spec describes the new strides. The shared logic derives the new
byte ranges. A connector that can transfer those ranges needs no
GDN-specific slicing code.

This is the boundary to preserve when adding a cache format. If its TP
partitioning fits the view contract, describe it in the spec and test that
the transferred bytes reconstruct each destination rank's local state.

See the [KV layout RFC](https://github.com/vllm-project/vllm/issues/42082)
and the [NIXL](https://github.com/vllm-project/vllm/pull/67559) and
[Mooncake](https://github.com/vllm-project/vllm/pull/76118) implementations.
