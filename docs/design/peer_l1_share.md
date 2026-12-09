# Peer L1 KV cache sharing design

## Overview

Requests routed to different data-parallel ranks can repeatedly compute the same
prompt prefix even when another GPU already caches it. `PeerL1Connector` copies
compatible, completed KV blocks from a peer into the requesting rank's cache,
falling back to computation when no read can be safely authorized or completed.
User configuration is described in
[Peer L1 KV cache sharing](../features/peer_l1_share.md).

| Component | Process and execution context | Responsibility |
| --- | --- | --- |
| `PeerL1Connector` / `PeerScheduler` | Each rank's engine scheduler process, scheduler thread | Match prefixes, acquire source grants, allocate targets through the KV manager, publish completed blocks and reconcile pool references. |
| `PeerWorker` / `IpcCopier` | Each rank's GPU worker process, model execution thread and copy stream | Import IPC mappings, enqueue copies, record the step event after KV writers and report completed steps. |
| `NativeOwner` / native `Owner` | Scheduler process, native RPC and subscription threads | Validate exact keys and epochs, grant source pins and serve placement updates under an owner mutex. Native threads serve while Python holds the GIL; GPU completion callbacks also enqueue cleanup without entering Python. |
| `CleanupQueue` | Scheduler and GPU worker processes, native sender thread | Retry grant releases; GPU callbacks only enqueue preallocated nodes. |

All block-pool mutation stays on the scheduler
thread. Source pins belong to the native owner; the scheduler turns them into
block-pool references once per step (see [Admission](#admission)).

The owner's directory maps full-block keys to physical KV blocks. Placement
hints can lag or collide and never authorize a copy:
the source owner revalidates the complete keys and its epoch. Compatibility
checks cover model/KV geometry and prefix hash settings.

### One same-instance IPC hit

1. **Lookup:** the reader scheduler checks local KV first and probes placement
   hints for the missing prefix. A miss or stale candidate falls back to another
   candidate or computation.
2. **Acquire:** the source owner validates every required key and its epoch
   and pins the blocks as one grant. IPC grants require explicit release after
   commit; a timer cannot expire an active copy.
3. **Allocate:** the reader KV manager allocates local targets; the scheduler
   pairs them with granted source blocks. An unused or unallocated grant is
   cancelled before a copy can start.
4. **Copy:** the worker waits on prior target writers, enqueues IPC copies on its
   copy stream and orders the model stream after completion. A possible IPC
   copy failure stops execution while retaining ownership.
5. **Publish/release:** a native GPU completion callback queues source release.
   The worker reports the newest completed step; the scheduler publishes the
   full blocks cached up to that step. Lost cleanup replies are retried; owner pin
   changes become pool references or releases at the next absorb.

## Owner protocol

Within an instance, the owner of DP rank `r` listens on the abstract Unix
socket `vllm-peer-l1/<engine hash>/<r>` and serves placement updates on the
same name with `.sub`. Both ends check that the other process runs as the same
Unix user before exchanging any data.

A block key is the SHA-256 digest of the vLLM block hash together with its
four-byte cache group ID. Every request starts with a fixed header: magic,
operation, owner epoch, reader, sequence, word count `n`, and a 32-byte
credential. The body holds `n` 32-byte keys. The reply is the owner's epoch
and `n`, followed by `n` 64-bit words. The owner closes the connection without
a reply on a wrong magic or credential, an unknown operation, or a body above
its limit. A request for another epoch gets an empty reply carrying the
current epoch, which tells the caller that the owner restarted.

| Operation | Code | Body | Reply |
| --- | --- | --- | --- |
| `RELEASE`, `CANCEL` | 3, 4 | None | Empty. Ends the grant `(reader, sequence)`; `RELEASE` means the reader copied the blocks. |
| `CLEANUPS` | 6 | Up to 64 `(reader, sequence, consumed)` entries | Empty. Batched releases and cancellations sent by `CleanupQueue`. |
| `ACQUIRE_EXACT` | 7 | Keys | A grant without expiry (IPC), or a control reply. |
| `SUBSCRIBE` | 10 | None | Placement frames on the subscription socket. |
| `ACQUIRE_DEFERRED` | 11 | Keys | Like `ACQUIRE_EXACT`, but queued instead of refused when it does not fit. |

The reader is the reader rank's own owner epoch, and the sequence increases per
owner channel, so `(reader, sequence)` identifies a grant. Repeating an acquire
with the same pair returns the stored result. The owner remembers the highest
finished sequence per reader and refuses older sequences, so a late retry
cannot recreate a released grant.

An acquire is all-or-nothing, including keys that alias one block. The reply
is one of:

- `n` block IDs, one per key: the grant.
- `[-3 - generation, w]` with `w >= 0`: busy; `w` is the current pin window.
- `[-3 - generation, -1]`: queued for the next absorb.
- Empty: refused, because a key is unknown, the sequence is stale, the owner
  is resetting its cache, or the request has too many keys.

### Placement subscription

Each reader keeps one subscription per owner in a `PlacementReplica`. A
`SUBSCRIBE` request can name an applied base `(epoch, sequence)`.

The first frame is a snapshot of all published keys, unless the owner's event
log still covers the reader's base.

## Admission

An owner bounds what readers can hold so that peer reads cannot take blocks
the local scheduler has already counted on. The following terms are used in
the rest of this page:

- **Grant:** the blocks pinned for one read, identified by
  `(reader, sequence)`.
- **Pin:** the owner's count of grants holding a block. Pins live in the native
  owner, and RPC threads add them at any time.
- **Absorb:** once per scheduler step, in `build_connector_meta`, the scheduler
  applies the owner's pin changes to the block pool. It adds a pool reference
  for each newly pinned block, frees blocks whose last pin ended, and returns
  withheld blocks. No allocation happens between the owner's snapshot and
  applying these actions. An owner with pending changes wakes an idle engine
  through an eventfd.
- **Pin window:** the maximum number of blocks that can become newly pinned
  between two absorbs. Each absorb sets it to `min(16384, F / 9)`, where `F`
  is the number of free blocks. It is advertised in placement frames.
- **Withheld block:** a pinned free block that the pool evicts from the prefix
  cache before the pin is absorbed. The pool takes it out of the free queue
  instead of reusing it, and an absorb returns it after its last pin ends.
- **Reserve:** the unused part of the pin window, `window - withheld`.
  `BlockPool.get_num_free_blocks()` subtracts it, so request admission never
  counts on a block that may become withheld.

Withholding a block uses reserve, not admissible capacity. Let `F` be the free
blocks and `R` the reserve at some point between two absorbs. Allocating `a`
blocks and withholding `d` leaves `F - a - d` free blocks and `R - d` reserve,
so admissible capacity becomes `F - R - a`: only allocation reduces it. The pin
window bounds the blocks that can be withheld before the next absorb. When an
allocation needs more blocks, the pool shrinks the pin window to free them,
unless that would put it below the blocks newly pinned since the last absorb.
Pins never block eviction or make the owner wait for a reader. If a pinned
block is evicted while a local request still uses it, the scheduler adds a
pool reference for the pin before the request's reference can be freed.

### Immediate and deferred grants

An acquire is granted at once if its blocks that are not yet absorbed fit the
pin window and all pins stay within 65536 references. Otherwise an immediate acquire gets a busy reply.

Readers send a deferred acquire when the hit has more blocks than the
advertised pin window. The owner queues the keys
without pinning. Before the next absorb, the scheduler snapshots the queued
blocks and records which of them local requests use. The owner then grants
each queued request if all keys still exist, the pin limit allows, and the free blocks it would take fit half of the free blocks
left after immediate pins. Otherwise it refuses the request and counts the
reason in `owner_rejections_total`. Requests queued after the snapshot wait for
the next absorb. Queued keys count against the 65536-reference limit.

On the reader side, each lookup's acquire RPCs share one 50 ms deadline. After
a busy or queued reply, the reader retries with the same sequence once the
owner's generation advances, for at most one second; a decided result is still
used after that deadline.

### Eviction order of served blocks

When a reader has copied a block and the owner's release drops the block's
reference count to zero, a `full` owner frees it as served. The pool then
reuses uncached blocks first, served blocks next in FIFO order, and other
cached blocks last in LRU order. A block that a local request still references
keeps the usual ordering, and so does a block whose grant was cancelled.

A prefix-cache reset first stops new grants. It succeeds only when no pins,
queued requests, withheld blocks or unpublished blocks remain; the owner then
clears its directory.

## Publication

Only full blocks of supported attention groups are shared. When the pool
caches a block, the scheduler stages its key with the next step number. The
worker records a CUDA event in `wait_for_save`, after every KV writer of the
step including speculative drafts, and reports the latest step whose events
and all earlier ones have completed. The scheduler publishes the staged keys
up to that step. Evicting a block removes its keys from the directory before
the block can be reused.

## Failure handling

**IPC.** All IPC copies of a step share the copy stream, and one completion
callback releases their grants. A failed IPC copy stops the engine while the
grants stay held; no timer can release a block that an IPC copy might still
read.
