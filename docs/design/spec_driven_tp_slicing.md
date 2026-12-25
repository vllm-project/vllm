# Spec-Driven TP Slicing

In [disaggregated prefilling](../features/disagg_prefill.md), prefill (P)
and decode (D) can use different tensor parallel (TP) sizes. How does a
connector know which bytes of the KV cache to transfer between ranks?

Each cache format describes its sharding once. NIXL and Mooncake use the
same algorithm to turn that description into byte ranges.

## How 448 bytes become two 272-byte pages

Consider a [Mamba2 layer with one state group](../../tests/v1/kv_connector/unit/test_tp_slicing.py).
Prefill runs at TP1 and decode at TP2. Each decode rank needs half of the
convolution input `x` and half of the temporal state `T`, but a full
copy of both `B` and `C`.

```text
                       Convolution               Temporal
             +--------+--------+-----+-----+--------+--------+
P0   TP1     |   x0   |   x1   |  B  |  C  |   T0   |   T1   |
             +--------+--------+-----+-----+--------+--------+

D0   TP2     |   x0   |        |  B  |  C  |   T0   |
D1   TP2              |   x1   |  B  |  C  |        |   T1   |
             +--------+--------+-----+-----+--------+--------+
                    split        replicate        split
```

The rows align by source position. Gaps show which parts a rank skips.
Here `x`, `B` and `C` have 16, 8 and 8 channels, each holding three FP16
values. The temporal state has eight heads of eight FP32 values each.

```text
                x       B       C        T
P0             96 B  + 48 B  + 48 B  + 256 B  = 448 B
D0 or D1       48 B  + 48 B  + 48 B  + 128 B  = 272 B
```

The extra 96 bytes across the two destinations are the second copies of
`B` and `C`. A layer-wide `replicated` flag has no way to express this.
The unit of sharding is a **component**.

## Where the layout decisions belong

When a connector computes offsets from the TP ratio and page size, it has
to recover information the layer already had when it packed the page.
For example, the old [Mooncake sender](https://github.com/vllm-project/vllm/blob/18abe905f660f5048ea4ef16b8345fd4c532ca64/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py#L342-L394)
branched on the TP ratio and whether each side replicated KV heads.
The old [NIXL worker](https://github.com/vllm-project/vllm/blob/a6e87997b5ae45214ec82fc8809ea1ed859579a3/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2312-L2364)
computed convolution offsets and temporal state sizes separately.
Each connector needed its own rules for the layouts it supported.

The shared interface separates three decisions.
**The spec describes what a rank holds. A shared algorithm
decides which ranks exchange which bytes.** The connector chooses how to
move those bytes.

```text
  Attention           Gated DeltaNet             Mamba2
  KV heads            Q, K, V, temporal          x, B, C, temporal
      |                       |                        |
      +-----------------------+------------------------+
                              |
                   slice_for_tp_transfer
                              |
                 named views on each rank
                              |
                        pair_shards          Who owns each slice?
                              |
                  contiguous_byte_ranges     Where are its bytes?
                              |
                  +-----------+-----------+
                  |                       |
           NIXL descriptors        Mooncake copies
```

For a new packing that fits this interface, only the spec needs to know
how to unpack it. Neither connector needs another branch in its TP planner.

## One rule for sharding and replication

### Describe the local page

[`KVCacheSpec.slice_for_tp_transfer(cache)`](../../vllm/v1/kv_cache_interface.py)
returns a dictionary of rank-local views.
**Dimension 1 of every view is the axis that TP partitions.** Each rank
holds a contiguous interval along that axis or a replica. The bytes of
that interval can be scattered in physical memory.

For ordinary attention, the default `{"": cache}` exposes the heads in a
`[blocks, heads, states, bytes]` view. For packed state, `MultiComponentSpec`
recursively splits the page. [Mamba2](../../vllm/model_executor/layers/mamba/mamba_mixer2.py)
describes the convolution parts as `x`, `B` and `C`.
[Gated DeltaNet](../../vllm/model_executor/layers/mamba/gdn/base.py) supplies
`q`, `k` and `v` to the [same helper](../../vllm/model_executor/layers/mamba/mamba_utils.py).
In both cases, dimension 1 indexes channels in each convolution view
and heads in the temporal view. The pairing code never inspects the
component names beyond matching them across peers.

The connector uses `byte_view` to represent a layer as a meta tensor.
Exchanging the names, shapes, byte strides and storage offsets lets peers
reconstruct these views without allocating or moving any KV data.

### Pair each component independently

[`pair_shards`](../../vllm/distributed/kv_transfer/kv_connector/utils.py)
matches views by name. For each pair, it splits dimension 1 into shards
whose width is the greatest common divisor of the two local widths.
In the Mamba2 example, widths count channels for the first three rows
and heads for the last.

| Component | P0 width | Width per D rank | Shard width | D0 takes | D1 takes |
| --- | ---: | ---: | ---: | --- | --- |
| `conv/x` | 16 | 8 | 8 | x0 | x1 |
| `conv/B` | 8 | 8 | 8 | B | B |
| `conv/C` | 8 | 8 | 8 | C | C |
| `temporal` | 8 | 4 | 4 | T0 | T1 |

Number the shards on each side in rank order, then in order within a
rank. Let `S` and `R` be the total sender and receiver shard counts for
one component, including replicas. Receiver shard `i` takes sender shard
`(i * S) // R`, starting at zero.

- For `conv/x`, `S = R = 2`. The two receivers select shards 0 and 1.
- For `conv/B`, `S = 1` and `R = 2`. Both receivers select shard 0.

The same rule selects one source when the sender has more replicas.
With two KV heads, TP8 on P and TP4 on D, consecutive ranks hold copies
of the same head. Each receiver reads from just one of them.

```text
KV head           0                   1
Prefill    P0  P1  P2  P3      P4  P5  P6  P7
            |       |           |       |
Decode     D0      D1          D2      D3
```

## Same shard, different byte ranges

Consider grouped-query attention with eight KV heads. With TP2 on P
and TP4 on D, each shard spans two heads. Follow shard 1 from P0 to D1.

```text
Global head     0    1    2    3    4    5    6    7
             +-------------------+-------------------+
Prefill      |        P0         |        P1         |
             +---------+---------+---------+---------+
Decode       |   D0    |   D1    |   D2    |   D3    |
             +---------+---------+---------+---------+
                       ^---------^
                 P0[2:4]  ->  D1[0:2]     (local heads)
```

Give each head two token positions. Each cell holds one FP16 key and
one FP16 value, four bytes total. `h2t1` means head 2 at token position 1.
The selected cells occupy bytes `[16, 32)` on P0.

```text
                  P0 source                   D1 destination
Offset         16    20    24    28          0     4     8    12
             +-----+-----+-----+-----+    +-----+-----+-----+-----+
Head first   |h2t0 |h2t1 |h3t0 |h3t1 | -> |h2t0 |h2t1 |h3t0 |h3t1 |
             +-----+-----+-----+-----+    +-----+-----+-----+-----+
                         1 range of 16 bytes

             +-----+-----+-----+-----+    +-----+-----+-----+-----+
Token first  |h2t0 |h2t1 |h3t0 |h3t1 | -> |h2t0 |h3t0 |h2t1 |h3t1 |
on D only    +-----+-----+-----+-----+    +-----+-----+-----+-----+
                         4 ranges of 4 bytes
```

Swapping the two middle cells on D changes only the strides.
`contiguous_byte_ranges` can extend a copy only while consecutive bytes
stay adjacent **on both sides**. The shard pairing stays the same.

### Reproduce the two plans

Each tuple gives the local offset, peer offset and length in bytes.
Here P0 is local, so the first offset is the source. Calling `pair_shards`
from D1 with `receiving=True` puts the destination first.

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
        block_size=2,
        num_kv_heads=cache.shape[1],
        head_size=1,
        dtype=cache.dtype,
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

The connectors still decide when a whole-page copy is safe. For example,
Mooncake can copy identical contiguous pages, including padding, **after**
selecting the right replica. NIXL excludes sharded Mamba state from its
whole-page shortcut. These decisions affect how a connector executes a
transfer. They do not change how it pairs shards.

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

See the [KV layout RFC](https://github.com/vllm-project/vllm/issues/42082)
and the [NIXL](https://github.com/vllm-project/vllm/pull/67559) and
[Mooncake](https://github.com/vllm-project/vllm/pull/76118) implementations.
