# Spec-Driven TP Slicing

In [disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/), prefill (P)
and decode (D) can use different tensor parallel (TP) sizes. A decode
rank needs the same cache contents it would have produced by running
prefill locally. Which bytes should it get from each prefill rank?

**Describe how a layer partitions its state once, in the cache spec.**
NIXL and Mooncake can then share the logic that matches shards across
ranks and translates them into byte ranges.

## Why cutting a page in half fails

Consider a [Gated DeltaNet (GDN) layer][vllm.model_executor.layers.mamba.gdn.base.GatedDeltaNetAttention]
with TP1 on prefill and TP2 on decode. Assume an unpadded page with a
channel-first convolution layout. Each decode rank needs exactly half
the bytes in the prefill page. **Which half?**

A GDN page stores the convolution state followed by the recurrent state.
The convolution state holds input history for three sets of channels,
`conv/q`, `conv/k` and `conv/v`. TP splits each of these by channel and
the recurrent state by head.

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

D0 needs the first half of **each component**. Suppose the convolution
state occupies 192 bytes and the recurrent state occupies 256 bytes.
D0 needs 96 bytes of convolution state and 128 bytes of recurrent state.

Copying the first 224 bytes of the page would pass a size check. But D0
would get all 192 bytes of convolution state and only 32 bytes of
recurrent state.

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
                                      +<-- Peer views
                                      |
Shared TP logic           Match shards across ranks
                                      |
                          Find contiguous byte ranges
                                      |
                           +----------+-----------+
                           |                      |
Connectors                NIXL                 Mooncake
```

**The [cache spec][vllm.v1.kv_cache_interface.KVCacheSpec] describes what a rank holds.**
Its [`slice_for_tp_transfer`][vllm.v1.kv_cache_interface.KVCacheSpec.slice_for_tp_transfer]
method exposes a named view for each independently partitioned component.
Dimension 1 always marks the axis TP partitions. It can mean KV heads for
attention, channels for a GDN convolution, or heads for the recurrent
state. Each rank owns a contiguous slice of that logical axis or a
replica of one. The corresponding bytes need not be contiguous in memory.
Views preserve the original storage offsets and strides, so
describing a page requires no data movement.

**The shared TP logic decides which bytes go where.**
[`pair_shards`][vllm.distributed.kv_transfer.kv_connector.utils.pair_shards]
matches components by name and pairs slices that cover the same logical
state. If several senders hold the same slice, each receiver needs just
one copy. [`contiguous_byte_ranges`][vllm.distributed.kv_transfer.kv_connector.utils.contiguous_byte_ranges]
uses the strides on both sides to determine whether a pair maps to one
contiguous range or several.

**The connectors move the bytes.** [NIXL](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/)
and [Mooncake](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/) combine the ranges
for one block with the physical block IDs for a request. Each connector
owns its transfer protocol and checks which layouts it supports.

## What changes when a cache format changes?

Suppose a GDN backend interleaves the convolution channels by time step.
The bytes for `conv/q` now occur in several runs. D0 still needs `q0`,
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
