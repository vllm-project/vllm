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
sends no acquire or cancel RPC. Prefill readers treat decode owners as ordinary
cross-instance sources, except that they always send deferred acquires to
them.

## Eviction order

`DecodeCacheOrder` is installed as the block pool's `eviction_order_policy`;
`full` owners leave it unset. A block is redundant if a placement replica shows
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
when it is reused, cached again or evicted, and a successful prefix-cache reset
clears the list. Hints can lag, so evicting the last GPU copy of a block costs
a later miss, not wrong data. `decode_order_blocks_total` counts blocks moved to
the front (`front`), moved back to the tail (`retired`) and rechecked
(`scanned`).

## Admission budget

The budget bounds the KV capacity that lending takes from decode. Let `P` be
the number of distinct blocks charged to lending and `R` the reserve (see
[Admission](peer_l1_share.md#admission)). The native owner keeps
`P + R <= protected_cap_blocks` under its mutex. A block is charged from its
first grant until it has no pins and is neither absorbed nor withheld, and
until the absorb that releases it is complete. Blocks that local requests also
use stay charged. A block held by several grants, or cached under several
block hashes, is charged once.

The default `protected_cap_blocks` is twice the blocks of one prompt of
`max_model_len` tokens, summed over the prefix-cached groups, where a
sliding-window group counts at most two windows; it is capped at 65536. The
pin window is at most half of the remaining budget, so there is always room for
reserve and pins of the same interval. An immediate grant must fit both its new
blocks and the reserve; a deferred grant must fit its new blocks at absorb.
Refusals are counted as `protected_cap` (immediate) and `budget` (deferred) in
`owner_rejections_total`. Budget checks never revoke an existing grant.

Placement frames advertise the remaining budget, limited by the remaining pin
references, as capacity. A reader shortens a hit from a decode owner to that
capacity at cache-hit alignment boundaries and counts it in
`reader_truncations_total{reason="protected_cap"}`. A capacity of zero makes
the reader skip that owner. The gauges `owner_protected_blocks` and
`owner_protected_high_water` report `P + R`.

## Admission gate

The gate decides whether a decode owner accepts new grants. It is open only
while all of these hold:

- The pool's admissible free blocks (after the reserve) are at least
  `max(1, min(256, num_blocks // 100))`.
- No more than `max_num_seqs` requests are running.
- No request waits to be scheduled for computation. Requests waiting for PD
  KV, grammar compilation or streaming input do not count.

The scheduler updates the gate when a request arrives, at every step, and
after a request finishes. A finishing request also requests one engine step,
so an idle engine reopens the gate once the blocks are free. A gate change
increases the owner's generation and sets the advertised capacity to zero
while closed. A closed gate refuses immediate acquires with a gated reply and
queued acquires at absorb, both counted with the reason `gate`. Readers skip a
gated owner instead of waiting on it. The gate never revokes existing grants.
`decode_gate_open` reports its state.

The PD transfer that fills the decode cache in the first place uses MoRIIO
replay-tail retention; see
[Retaining replay tails](../features/moriio_connector_usage.md#retaining-replay-tails).
