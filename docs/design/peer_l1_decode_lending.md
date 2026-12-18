# Decode instance cache lending design

## Overview

A decode instance in the `decode` role publishes its cached blocks so that
prefill instances can read them, but never reads from peers itself. It keeps
the regular owner, publication, leases and discovery of
[Peer L1 KV cache sharing](peer_l1_share.md) and adds three mechanisms: an
eviction order that frees blocks prefill already caches first, an admission
budget that bounds how much decode capacity peer reads can hold, and an
admission gate that stops new reads while decode is under load. User
configuration is described in
[Decode instance cache lending](../features/peer_l1_decode_lending.md).

Membership marks each instance as `full` or `decode`, and all ranks of an
instance must use the same role. A decode instance subscribes only to `full`
members, and its lookups always return no peer hit, so the decode request path
sends no acquires. MoRIIO READ allocations use the same pool insertion callback
as locally computed blocks. The owner serves either source only after the
worker's completed-step watermark covers the insertion.

## Eviction order

`DecodeCacheOrder` is installed as the block pool's `eviction_order_policy`;
`full` owners leave it unset. A full group block is redundant if the KV-events table shows
that some `full` instance caches it. The policy moves redundant blocks ahead of
other cached blocks for eviction, but only under memory pressure, so a decode
instance with spare capacity keeps its cached blocks in LRU order.

The pressure check looks at the first 256 blocks of the free queue. If all of
them are empty (have no hash), decode is not under pressure. The check runs at
the end of every scheduler step and again at each release while decode is
under pressure. A new policy starts without pressure.

Under pressure, `BlockPool.free_blocks` calls `classify` once for each batch of
newly freed cached blocks. `classify` queries the replicas without waiting for
their locks. Redundant blocks are prepended to the free queue; the others are
appended as usual. If a lock is contended, the whole batch keeps the usual
order. Blocks freed without pressure keep their LRU position even after
pressure begins. Explicit `evict_first` frees bypass the policy. Source blocks
freed after completed peer reads go through the same policy.

Placement can change after a block was moved to the front. The policy keeps
the blocks it moved in a candidate list. In each step it rechecks up to 256 of
them and moves those that no `full` instance caches any more to the tail of the
free queue; the others rotate to the end of the list. A block leaves the list
when it is reused, cached again or evicted. A placement clear discards prior
candidates without moving their blocks, since a gap can hide a surviving copy.
A successful prefix-cache reset
clears the list. Hints can lag, so evicting the last GPU copy of a block costs
a later miss, not wrong data. `decode_order_blocks_total` counts blocks moved to
the front (`front`), moved back to the tail (`retired`) and rechecked
(`scanned`).

## Admission budget

The scheduler charges one protected block per distinct physical block with a
peer pin, including blocks also held by local requests. Overlapping grants
share the charge until the last one releases the block or its lease expires.
Each grant separately counts toward the existing pin-reference limit.

The default `protected_cap_blocks` is twice the blocks of one prompt of
`max_model_len` tokens, summed over the prefix-cached groups. A sliding-window
group counts at most two windows. The default is capped at 65536.

Before resolving keys, the owner compares the requested key count with the
smaller of the unused protected blocks and remaining pin references. An
oversized request receives `CapacityLimit(available_blocks)`. This lets
the reader shorten a prefix even when placement for its tail is stale.
The reader can send one strictly shorter aligned plan to that owner with a
fresh sequence and acquisition time within its original lookup deadline.
A capacity hint bounds new plans to that owner epoch for 50 ms. A zero hint
skips the owner until expiry. Every acquire still has to fit the owner's
ordinary batch budget. A refusal leaves active grants intact.

`owner_protected_blocks` and `owner_protected_high_water` report the current
and peak number of distinct protected blocks.

## Admission gate

The gate decides whether a decode owner accepts new grants. It is open only
while all of these hold:

- The pool's free block count is at least
  `max(1, min(256, num_blocks // 100))`.
- No more than `max_num_seqs` requests are running.
- No request waits to be scheduled for computation. Requests waiting for PD
  KV, grammar compilation or streaming input do not count.

The scheduler checks current request statuses and pool headroom when it serves
each acquire. A closed gate yields a `Gated` reply. Readers skip that owner
for 50 ms and can continue to other peers. Finishing a decode request wakes
the scheduler so an idle engine updates the `decode_gate_open` gauge.

The PD transfer that fills the decode cache in the first place uses MoRIIO
replay-tail retention; see
[Retaining replay tails](../features/moriio_connector_usage.md#retaining-replay-tails).
