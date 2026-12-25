# Spec-Driven TP Slicing

In [disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/), prefill (P)
and decode (D) can use different tensor parallel (TP) sizes. A decode
rank needs the same cache contents it would have produced by running
prefill locally. Which bytes should it get from each prefill rank?

**Describe how a layer partitions its state once, in the cache spec.**
NIXL and Mooncake can then share the logic that matches shards across
ranks and translates them into byte ranges.

## Why cutting a page in half fails

Consider a [Gated DeltaNet (GDN) layer](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/gdn/base.py)
with TP1 on prefill and TP2 on decode. Each decode rank needs exactly
half the bytes in the prefill page. **Which half?**

A GDN page stores the convolution state followed by the recurrent state.
The convolution state holds input history for three sets of channels,
`conv/q`, `conv/k` and `conv/v`. TP splits each of these by channel and
the recurrent state by head.

```text
                conv/q      conv/k      conv/v  Recurrent state
             +-----+-----+-----+-----+-----+-----+-----+-----+
P0   TP1     | q0  | q1  | k0  | k1  | v0  | v1  | R0  | R1  |
             +-----+-----+-----+-----+-----+-----+-----+-----+
D0   TP2     | q0  |     | k0  |     | v0  |     | R0  |     |
D1   TP2     |     | q1  |     | k1  |     | v1  |     | R1  |
             +-----+-----+-----+-----+-----+-----+-----+-----+
```

Read down each column to see where that part of P0's page goes. D0 needs
the first half of **each component**. The components can differ in size.
In the [TP slicing test](https://github.com/vllm-project/vllm/blob/main/tests/v1/kv_connector/unit/test_tp_slicing.py),
the convolution state occupies 192 bytes and the recurrent state occupies
256 bytes. Copying the first 224 bytes would give D0 the entire convolution
state and just 32 of the 128 recurrent bytes it needs. A size check would pass.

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

**The [cache spec](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py) describes what a
rank holds.** It exposes a named view for each independently partitioned
component. Dimension 1 always marks the axis TP partitions. It can mean
KV heads for attention, channels for a GDN convolution, or heads for the
recurrent state. Views preserve the original storage offsets and strides,
so describing a page requires no data movement.

**The [shared TP logic](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/utils.py)
decides which bytes go where.** It matches components by name and pairs
the slices that cover the same logical state. If several senders hold
the same slice, each receiver needs just one copy. The strides on both
sides determine whether a pair maps to one contiguous range or several.

**The connectors move the bytes.** [NIXL](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/)
and [Mooncake](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/) combine the ranges
for one block with the physical block IDs for a request. Each connector
owns its transfer protocol and checks which layouts it supports.

## What changes when a cache format changes?

Suppose a GDN backend interleaves the convolution channels by time step.
The bytes for `conv/q` now occur in several runs. The spec describes the
new strides, while the component names and the channels owned by each rank
stay the same. The shared logic derives the new byte ranges. A connector
that can transfer those ranges needs no GDN-specific slicing code.

This is the boundary to preserve when adding a cache format. If its TP
partitioning fits the view contract, describe it in the spec and test that
the transferred bytes reconstruct each destination rank's local state.

See the [KV layout RFC](https://github.com/vllm-project/vllm/issues/42082)
and the [NIXL](https://github.com/vllm-project/vllm/pull/67559) and
[Mooncake](https://github.com/vllm-project/vllm/pull/76118) implementations.
