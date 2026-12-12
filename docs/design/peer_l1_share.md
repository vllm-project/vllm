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
| `PlacementReplica` | Scheduler process, native subscription thread with scheduler-thread queries | Maintain advisory placement, generation and capacity hints. |
| `Resolver` | Scheduler process, Python discovery thread | Validate compatible cross-instance membership and replace placement replicas away from request ingress. |
| `RdmaReadMover` / `PeerReadTransport` | GPU worker process, startup registration and dedicated RDMA I/O thread | Register backing memory, open remote sessions, post reads and distinguish completion from DMA drain. |
| `CleanupQueue` | Scheduler and GPU worker processes, native sender thread | Retry grant releases; GPU callbacks only enqueue preallocated nodes. |

Each rank is both a source, called an owner, and a reader in the default `full`
role. A [decode owner](peer_l1_decode_lending.md) only lends its cache; PD
still loads its requests. All block-pool mutation stays on the scheduler
thread. Source pins belong to the native owner; the scheduler turns them into
block-pool references once per step (see [Admission](#admission)).

The owner's directory maps full-block keys to physical KV blocks. Placement
hints can lag or collide and never authorize a copy:
the source owner revalidates the complete keys and its epoch. Compatibility
checks cover model/KV geometry and prefix hash settings.

```mermaid
flowchart LR
    subgraph reader[Reader rank]
        RS[Scheduler and placement replica]
        RW[GPU worker and copy executor]
        RS -->|allocated targets and copy job| RW
        RW -->|completion or quarantine| RS
    end
    subgraph source[Source rank]
        SO[Native owner in scheduler process]
        SW[Worker GPU KV storage]
    end
    SO -.->|placement hints| RS
    RS -->|ACQUIRE / CANCEL| SO
    SW -->|IPC copy or RDMA READ| RW
    RW -->|completion cleanup RELEASE| SO
```

### One same-instance IPC hit

1. **Lookup:** the reader scheduler checks local KV first and probes placement
   hints for the missing prefix. A miss or stale candidate falls back to another
   candidate or computation.
2. **Acquire:** the source owner validates every required key and its epoch
   and pins the blocks as one grant. IPC grants require explicit release after
   commit; a timer cannot expire an active copy. Busy or deferred replies allow
   retries within the reader's busy budget; missing keys or a closed admission
   gate yield no hit.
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

### One cross-instance RDMA hit

1. **Lookup:** the resolver discovers compatible owners in the background. The
   scheduler checks placement hints, preferring IPC unless RDMA provides the
   required additional prefix. Incompatible or unavailable owners yield no hit.
2. **Acquire lease:** an exact acquire pins source blocks for a finite lease.
   Deferred retries retain the original acquisition time. Failed authorization,
   an exhausted busy budget or a closed gate falls back to computation.
3. **Allocate:** the scheduler allocates targets and emits an asynchronous copy
   job with the source descriptor and grant. Allocation not selecting that hit
   cancels the grant. Submitted targets remain owned through completion or drain.
4. **Copy:** the worker records the step event after the last target write
   and queues the read. The I/O thread revalidates the source epoch, waits for
   that event and posts ranges within the original half-lease bound and
   transfer timeout. Setup,
   queueing, owner-change, provider and deadline failures report a failed receive
   for recomputation; possible DMA additionally quarantines targets.
5. **Publish/release:** a successful receive allows the request to resume and
   take part in normal publication. The worker queues source
   release only after DMA drains. Failed undrained targets keep extra pool
   references until drain or process exit; status failure or lease expiry alone
   cannot free them. Source cooldown and the quarantine limit restrict new reads.

## Owner protocol

Within an instance, the owner of DP rank `r` listens on the abstract Unix
socket `vllm-peer-l1/<engine hash>/<r>` and serves placement updates on the
same name with `.sub`. Both ends check that the other process runs as the same
Unix user before exchanging any data. Across instances it listens on TCP
`control_host:control_port + 2 * r` and serves placement updates on the next
port. Same-instance ranks exchange descriptions and a random credential over
the DP group at startup; cross-instance owners are found by discovery.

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
| `HELLO` | 8 | None | The owner's `PeerMemory` description as JSON. |
| `ACQUIRE_LEASED` | 9 | Keys | A grant that expires after the lease (RDMA), or a control reply. |
| `SUBSCRIBE` | 10 | None | Placement frames on the subscription socket. |
| `ACQUIRE_DEFERRED` | 11 | Keys | Like `ACQUIRE_EXACT`, but queued instead of refused when it does not fit. |
| `ACQUIRE_DEFERRED_LEASED` | 12 | Keys | The leased form of `ACQUIRE_DEFERRED`. |
| `MEMBERS` | 13 | None | All ranks' descriptions for the instance, as JSON. Also accepted with epoch 0. |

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
- `[-3 - generation, -2]`: the decode owner's admission gate is closed.
- Empty: refused, because a key is unknown, the sequence is stale, the owner
  is resetting its cache, or the request has too many keys.

### Placement subscription

By default, each reader keeps one subscription per owner in a `PlacementReplica`.
A `SUBSCRIBE` request can name an applied base `(epoch, sequence)`. The owner
answers with frames: a header with epoch, sequence, event count, a snapshot
flag, generation, pin window and capacity, followed by `(sequence, key,
present)` events. The key in an event is the first 64 bits of the block key,
so hints can collide.

The first frame is a snapshot of all published keys, unless the owner's event
log still covers the reader's base. Later frames carry the events since the
previous frame, or only a new generation or capacity. A subscriber whose base
has left the event log gets a new snapshot. A stream that makes no progress
for 5 seconds is dropped, and the reader reconnects. The generation increases
whenever the owner's admission state changes; a reader that got a busy or
queued reply retries once it sees a newer generation. Capacity is the decode
owner's remaining budget, and zero while its gate is closed.

### Discovery

Same-instance members come from the DP startup exchange. For other instances,
a `Resolver` thread in each scheduler process fetches `MEMBERS` from every
configured seed about once per second, backing off on failure, and checks each
new member with `HELLO`. It keeps members with the same `kv_compatibility_id`,
model and KV signature, prefix hash settings and RDMA transport name; decode
instances accept only `full` members. It builds one placement replica per
remote instance and drops instances it could not refresh for 10 seconds. The
scheduler adopts a new snapshot at a lookup or step when no read is waiting
for allocation, so discovery never blocks request ingress.

### Placement index

With `index_endpoint`, one index process subscribes to every owner and sends
all placement traffic through a single feed per reader. This replaces each
reader's per-owner subscriptions and configured discovery seeds. Each instance's
DP rank 0 registers its control endpoint. The index verifies membership with
`MEMBERS` and `HELLO` and publishes an ordered owner list. Readers match local
owners to the DP handshake and filter remote owners for compatibility.
Registration and feed subscriptions use the shared TCP credential.

Each feed session binds slot numbers to that owner list. Readers receive a
snapshot for each available slot followed by ordered deltas. A gap in an
owner stream invalidates its slot until a fresh snapshot arrives. A feed
disconnect or missed heartbeat invalidates all slots. Readers cancel affected
queued acquires and recompute on misses. Accepted grants, copies and releases
still go directly between reader and owner.

After an index restart, live instances register again. A restart or a change
in membership starts a new session. Peer hits resume as readers apply its
snapshots to their local placement replicas.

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
- **Lease:** the expiry of an RDMA grant, 30 seconds after acquisition. IPC
  grants have no lease; they end only by release or cancellation.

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
pin window, all pins stay within 65536 references, and a decode owner's budget
allows it. Otherwise an immediate acquire gets a busy reply.

Readers send a deferred acquire when the hit has more blocks than the
advertised pin window, and always to decode owners. The owner queues the keys
without pinning. Before the next absorb, the scheduler snapshots the queued
blocks and records which of them local requests use. The owner then grants
each queued request if all keys still exist, the pin limit allows, its lease
has not expired, and the free blocks it would take fit half of the free blocks
left after immediate pins. Otherwise it refuses the request and counts the
reason in `owner_rejections_total`. Requests queued after the snapshot wait for
the next absorb. Queued keys count against the 65536-reference limit.

On the reader side, each lookup's acquire RPCs share one 50 ms deadline. After
a busy or queued reply, the reader retries with the same sequence once the
owner's generation advances, for at most one second; a decided result is still
used after that deadline. Candidates are tried IPC first, then by longest
prefix. An RDMA candidate must add at least four cache-hit alignment units
beyond the best hit so far, including the local prefix. A longer grant from a
later candidate replaces an earlier one, which is cancelled.

### Eviction order of served blocks

When a reader has copied a block and the owner's release drops the block's
reference count to zero, a `full` owner frees it as served. The pool then
reuses uncached blocks first, served blocks next in FIFO order, and other
cached blocks last in LRU order. A block that a local request still references
keeps the usual ordering, and so does a block whose grant was cancelled.
Decode owners use their own policy; see
[Eviction order](peer_l1_decode_lending.md#eviction-order).

Decode owners also bound the blocks readers can hold with a shared budget and
an admission gate; see [Admission budget](peer_l1_decode_lending.md#admission-budget)
and [Admission gate](peer_l1_decode_lending.md#admission-gate). These controls
never revoke an existing grant.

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

## Read transport interface

`PeerReadTransport(storage, host)` registers the complete backing allocation
synchronously. Its class `name` is the wire identity: discovery requires equal
transport names as well as KV and hash compatibility. The `rdma_transport`
option selects a registered name from `TRANSPORTS`; without a selection,
exactly one implementation must be available. The MoRI-IO implementation uses
the existing MoRIIO engine wrapper.

The interface separates preparation, posting, completion and drain:

- `available()` checks dependencies; `advertisement() -> bytes` exports opaque
  registration metadata; `open(advertisement) -> RemoteSession` creates a session.
- `RemoteSession.prepare(ranges) -> ReadBatch` prepares source offsets, target
  offsets and sizes without posting. `post(batch) -> None` can submit part of a
  batch before raising.
- `ReadBatch.state() -> ReadState` returns `PENDING`, `SUCCEEDED` or `FAILED`.
  Success proves that the DMA has drained; failure alone does not.
- `ReadBatch.drained() -> bool` never waits, including during concurrent posts,
  status checks or cleanup. A serialized backend must return `False` if its lock
  is held; handle release must use that same lock.
- `close() -> None` returns promptly without revoking published registrations
  or freeing anything an undrained batch can use.

Class attributes bound the work: `max_range_bytes`, `max_ranges_per_post` and
`max_bytes_per_post` limit one post, and `max_outstanding_posts` and
`max_outstanding_bytes` limit posts in flight. The executor splits ranges and
owns queueing, step events, deadlines, `HELLO` checks and process-lifetime
retention, independently of the transport implementation.

## Failure handling

**IPC.** All IPC copies of a step share the copy stream, and one completion
callback releases their grants. A failed IPC copy stops the engine while the
grants stay held; no timer can release a block that an IPC copy might still
read.

**RDMA deadlines.** Queueing, setup and waiting for the step event after the
target writes must finish within half of the grant's lease, counted from
acquisition. The first
possible post starts the `read_timeout_s` inactivity limit, which each
completed batch renews; it never extends past the half-lease bound. Before
posting, the I/O thread repeats `HELLO` and fails the read if the owner
restarted while the job was queued. A full submission queue (128 reads) fails
the read before posting.

**Failed receive.** The worker reports the request as a failed receive, and the
scheduler recomputes it under `kv_load_failure_policy=recompute`. That request
no longer selects RDMA sources. Unless the read was cancelled, found the
submission queue full or expired before posting, the owner is cooled down for
1 second, doubling with each further failure up to 30 seconds. A successful
read acquired after the cooldown ended clears it. A control RPC failure
skips the owner for 50 ms, and a changed epoch triggers discovery again.

**Quarantine.** A read that may still be writing is quarantined: the worker
reports its target blocks, and the scheduler takes an extra pool reference on
each before recomputation, abort or finish can free the request's references.
A transfer is quarantined when `post()` raised, or when it failed or timed out
before `drained()` returned true. Quarantine belongs to the transfer, not the
request, and ends when the batches drain or the process exits. An elapsed
lease or failed status alone is not drain proof, and a `post()` exception keeps
the read unknown until exit. While quarantined blocks exceed 1/16 of the pool,
the reader selects no RDMA sources.

**Release and retention.** The worker releases a source grant only after its
DMA drained. `CleanupQueue` retries releases with backoff up to one second.
Cleanup carries the owner epoch and sequence, so stale cleanup cannot release
a newer grant of a restarted owner. Published registrations and their backing
storage stay alive until process exit, because remote reads cannot be
enumerated or revoked. Undrained reads also keep their batches, sessions and
submission arguments.
