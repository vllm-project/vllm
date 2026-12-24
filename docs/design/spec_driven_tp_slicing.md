# Spec-Driven TP Slicing for KV Cache Transfer

In [disaggregated prefilling](../features/disagg_prefill.md), the prefill
(P) and decode (D) engines can use different tensor parallel (TP) sizes.
Which bytes should a decode rank read from each prefill rank?

Consider a grouped-query attention (GQA) layer with eight KV heads. With
TP2 on P and TP4 on D, each prefill rank supplies two decode ranks. The
highlighted transfer sends heads 2 and 3 from prefill rank 0 (P0) to
decode rank 1 (D1).

```mermaid
flowchart LR
    subgraph P["Prefill · TP2"]
        P0["P0 · heads 0–3"]
        P1["P1 · heads 4–7"]
    end
    subgraph D["Decode · TP4"]
        D0["D0 · heads 0, 1"]
        D1["D1 · heads 2, 3"]
        D2["D2 · heads 4, 5"]
        D3["D3 · heads 6, 7"]
    end
    P0 --> D0
    P0 ==> D1
    P1 --> D2
    P1 --> D3
```

Taking the second half of P0's page works if each head occupies a contiguous
range and the page has no padding. It fails if the page interleaves heads
by token or packs several components that each split independently.

vLLM separates three decisions. The cache spec identifies the sharded
dimension of each component. `pair_shards` matches the components across
ranks. `contiguous_byte_ranges` translates those matches into copies using
the strides on **both** sides. The connector can reuse this result across
requests that use the same layouts.

## How a spec describes a page

For one layer, the logical cache view has shape `[B, H, N, C]`. In a byte
view, `B` counts blocks, `H` counts heads, `N` counts stored states per
block, and `C` counts bytes per state per head. For ordinary attention,
each token contributes one state. A recurrent state can occupy a single
slot for an entire block.

[`KVCacheSpec.slice_for_tp_transfer(cache)`](../../vllm/v1/kv_cache_interface.py)
returns a dictionary of views **local to one rank**. The key names a
component, with `""` for a single unnamed component. Dimension 1 of every
returned view is the axis TP partitions. A component can expose channels
on this axis even when the original page has a single head.

The connector uses `byte_view` to represent a layer as a meta tensor.
The tensor carries shape, strides and storage offset in bytes without
allocating space for KV data.
The peers exchange these properties for each component, so each side can
reconstruct the other's views even when the physical layouts differ.

## How ranks pair their shards

For each component, [`pair_shards`](../../vllm/distributed/kv_transfer/kv_connector/utils.py)
splits both local views along dimension 1. The width of a shard is the
greatest common divisor of the two local widths. In the example, P0 holds
four heads and D1 holds two, so a shard spans two heads.

Number the shards in rank order, then in order within each rank. P0 holds
shards 0 and 1, P1 holds shards 2 and 3, and D1 holds shard 1. Matching
shard 1 pairs P0's local heads `[2:4]` with D1's local heads `[0:2]`.

### Replicated heads

When TP exceeds the number of KV heads, consecutive ranks can hold copies
of the same head. Each receiver needs one copy. If P and D have `S` and
`R` shards in total for a component, counting replicas, receiver shard
`i` takes sender shard `(i * S) // R` (zero-based). With two KV heads,
TP8 on P and TP4 on D, this selects every other prefill rank.

| KV head | Prefill replicas | Decode replicas | Selected transfers |
| --- | --- | --- | --- |
| 0 | P0, P1, P2, P3 | D0, D1 | P0 → D0, P2 → D1 |
| 1 | P4, P5, P6, P7 | D2, D3 | P4 → D2, P6 → D3 |

In the reverse direction, one sender supplies several receivers. The same
rule applies to a replicated MLA latent. A rank with no matching shard
for a component contributes no bytes for that component.

## From head pairs to byte ranges

Return to P0 and D1. Give each head two token positions and four bytes
per position. Each cell below occupies four bytes. `h2t1` means global
head 2 at token position 1.

```text
Byte offset     0      4      8     12     16     20     24     28
P0  LBHNC    | h0t0 | h0t1 | h1t0 | h1t1 | h2t0 | h2t1 | h3t0 | h3t1 |
                                          ^----- wanted by D1 -------^
D1  LBHNC    | h2t0 | h2t1 | h3t0 | h3t1 |
D1  LBNHC    | h2t0 | h3t0 | h2t1 | h3t1 |
```

The layout names include a layer axis (`L`) and a block axis (`B`).
Within a block, storing heads before tokens on both sides (`LBHNC`)
allows one 16-byte copy. Storing tokens before heads on D (`LBNHC`)
swaps the middle two cells.
The logical views keep the same shape, but a copy can extend only while
the next bytes are adjacent in both views.

This example uses a single FP16 value for K and another for V. Transposing
D's two equal-sized axes changes the strides while preserving the shape.

```python
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import (
    byte_view,
    contiguous_byte_ranges,
    pair_shards,
)
from vllm.v1.kv_cache_interface import AttentionSpec


def views(cache):
    spec = AttentionSpec(
        block_size=2, num_kv_heads=cache.shape[1], head_size=1, dtype=cache.dtype
    )
    return spec.slice_for_tp_transfer(byte_view(cache))


def ranges_for_d1(dst):
    pairs = pair_shards(views(p), 2, 0, views(dst), 4, receiving=False)
    return contiguous_byte_ranges(pairs[1])


p = torch.empty((1, 4, 2, 2), dtype=torch.float16, device="meta")
d = torch.empty((1, 2, 2, 2), dtype=torch.float16, device="meta")
assert ranges_for_d1(d) == [(16, 0, 16)]
assert ranges_for_d1(d.transpose(1, 2)) == [
    (16, 0, 4),
    (20, 8, 4),
    (24, 4, 4),
    (28, 12, 4),
]
```

Each tuple gives the local byte offset, peer byte offset and length.
Here P0 is local, so the first offset is the source. Calling
`pair_shards` from D1 with `receiving=True` puts the destination first.
The two calls must agree after swapping the offsets.

## When a page has several components

A [Gated DeltaNet (GDN) layer](../../vllm/model_executor/layers/mamba/gdn/base.py)
stores convolution state for Q, K and V alongside a temporal state.
For TP1 → TP2, each decode rank needs its share of **all four** components.
The diagram shows a channel-first convolution state. Subscripts identify
the destination rank. Component widths can differ.

```mermaid
flowchart TB
    subgraph P["P0 · one state page"]
        Q["conv/q · Q₀ Q₁"]
        K["conv/k · K₀ K₁"]
        V["conv/v · V₀ V₁"]
        S["temporal · S₀ S₁"]
    end
    Q --> D0["D0 · Q₀ K₀ V₀ S₀"]
    K --> D0
    V --> D0
    S --> D0
    Q --> D1["D1 · Q₁ K₁ V₁ S₁"]
    K --> D1
    V --> D1
    S --> D1
```

[`MultiComponentSpec`](../../vllm/v1/kv_cache_interface.py) splits the page
recursively. The [convolution spec](../../vllm/model_executor/layers/mamba/mamba_utils.py)
exposes channels on dimension 1 for each of `conv/q`, `conv/k` and `conv/v`.
The temporal component exposes value heads on that dimension. Pairing
each component separately also handles a Mamba2 layer where the convolution
groups B and C are replicated while the temporal state is sharded.

## How connectors use the ranges

The ranges describe one block. The request supplies the block IDs.
For example, a source offset of 16 in physical block 7 becomes
`source_base + 7 * source_block_stride + 16`. The destination uses its
own block ID, base address and stride. Padding or interleaved layers can
make the stride larger than the bytes a layer contributes.

- [NIXL](../../vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py)
  computes ranges by region, cache group and peer rank during the handshake.
  It uses them to build transfer descriptors. For supported pull transfers
  with a layout change, NIXL can receive data in the producer's layout and
  reorder it locally.
- [Mooncake](../../vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py)
  pairs layers by name and plans copies in P-to-D order for both reads and
  writes. Request mode can merge adjacent copies across layers. Layerwise
  mode keeps the layer identity so a copy waits for its own layer's writes.

The example above illustrates what the shared helpers can express.
Supported combinations of TP, block size and cache layout depend on the
[NIXL](../features/nixl_connector_compatibility.md) or
[Mooncake](../features/mooncake_connector_usage.md) transfer mode.

## Adding a cache format

1. Reuse the default view if dimension 1 already represents the TP split.
   For independently sharded components, give each a stable name and a
   spec. Override `split` for custom packing. Preserve the offsets and
   strides of the original storage so every range addresses the registered page.
2. Check that corresponding components have matching shapes after slicing.
   Equal page sizes alone cannot establish compatibility. Peers must also
   agree on what the bytes mean, including their dtype and quantization.
3. Follow the [TP slicing tests](../../tests/v1/kv_connector/unit/test_tp_slicing.py).
   Construct the global state, shard it independently for P and D, then
   apply the planned copies to an empty D page. Compare the resulting
   payload byte for byte with the expected D shard. Exercise both TP
   directions, replication and different physical layouts.

The [KV layout RFC](https://github.com/vllm-project/vllm/issues/42082)
describes the original design. The implementation separates the local
spec's view construction from the rank pairing shared by connectors.
