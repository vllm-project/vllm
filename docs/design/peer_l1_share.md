# Peer L1 KV cache sharing design

Each data-parallel rank can reuse prompt-prefix KV from a same-host DP peer
over IPC or from a remote owner over RDMA. The worker handshake exchanges
IPC memory handles, geometry, hash
settings, a random epoch per rank and the shared control credential. Workers
keep the mappings alive through their last copy. See the
[configuration guide](../features/peer_l1_share.md).

## Finding a prefix

A listener tracks GPU stores and removals for supported cache groups in one
set per peer. A reset, a malformed event or a gap in a publisher's sequence
clears that peer's hints. The hints can also lag or collide. Only the owner
can authorize a read.

The reader considers the owners in descending prefix-bound order and
uses the KV cache coordinator to find the longest usable plan. It sends
one acquire for the missing positions and returns control to the scheduler.
A later pass matches the reply by endpoint, epoch and sequence. Before using
a grant it checks the local token count, preemption count, locally supplied
blocks and source block IDs. A changed local prefix requires a fresh plan.
A busy source or a miss lets the reader try another source within the same
one-second deadline.

### Discovery

Same-instance members come from the DP startup exchange. For other instances,
a `Resolver` thread in each scheduler process fetches `MEMBERS` from every
configured seed about once per second, backing off on failure, and checks each
new member with `HELLO`. It keeps members with the same `kv_compatibility_id`,
model and KV signature, prefix hash settings and RDMA transport name. Members
advertise a KV events port on their TCP control host. The listener retains
each surviving owner's socket and placement column across membership changes.
A replacement starts with an empty column. The resolver drops instances it
could not refresh for 10 seconds. The scheduler adopts a new snapshot at a
lookup or step when no read is waiting
for allocation, so discovery never blocks request ingress.

### Placement index

With `index_endpoint`, each instance's DP rank 0 registers its control endpoint
with the index. The index verifies the ranks through authenticated `MEMBERS`
and `HELLO` requests and expires registrations after 10 seconds. Readers use
this membership to identify owners by control endpoint and epoch. Local owners
must match the DP handshake and remote owners must pass compatibility checks.

The index subscribes once to each member's KV events port and forwards the
original topic, publisher sequence and payload on a single PUB socket. Each
reader needs one SUB. On each upstream disconnect the index discards the SUB
and its buffer and opens a fresh SUB. If it forwarded data for that owner since
the last reset, it sends a member reset. The reader clears that owner's hints.

A forwarder session and sequence cover every batch, reset and one-second
heartbeat. A session change, sequence gap or three seconds of silence clears
all hints. New stores repopulate the empty table.
Accepted grants, copies and releases still go directly between reader and owner.

IPC candidates are considered first. An RDMA plan must improve on the best
prefix found so far by at least four cache-hit alignment units. The scheduler
rechecks RDMA eligibility before it accepts a grant.

## Serving a grant

The control socket is a ZeroMQ ROUTER with an IPC endpoint in a private directory.
When configured for RDMA, the same socket also binds TCP. The DP handshake
supplies private IPC paths. Discovery returns TCP descriptors and manifests
directly from the I/O thread, which checks the credential and epoch before
enqueuing scheduler requests. It
wakes the engine when the queue becomes nonempty. Each reader uses a DEALER
with non-blocking sends and receives. The sockets have finite high-water
marks. Each channel permits 64 outstanding acquires, including grants
awaiting cleanup acknowledgment.

The owner scheduler resolves every (block hash, group) in the pool. A full
block becomes eligible once the worker reports completion of the step that
inserted its key. Inserting a key again restages it, including after eviction
or reset. The worker records the step event after all writers, including
speculative drafts.

A grant takes one pool reference per distinct source block and returns the ID
for each requested position. Each serving batch can take at most half the
initial free blocks off the free queue. Already referenced blocks cost no
free capacity. The owner also limits outstanding peer references to 65536.
Full owners reply busy when either limit is exceeded. A decode owner also
checks its local load and protected-block cap when serving each acquire.
See [decode lending](peer_l1_decode_lending.md) for the capacity reply and
shorter-prefix retry.

## Copy completion and cleanup

After allocation, the worker waits for earlier target writes, submits the
IPC copies on its copy stream, and makes the model stream wait for them.
When the completed-step watermark reaches the copy step, the reader sends
a release. It cancels unused grants immediately. IPC grants have no timeout
because an outstanding device copy may still read the source.

The I/O thread acknowledges a release once queued. The reader resends
outstanding releases every 100 ms until acknowledged. The owner drops the
pool references once per grant. Decode owners use prefill placement hints when ordering
newly freed blocks.

## Read transport

The transport registers the backing allocation and opens a session for each
remote owner. The worker splits reads to fit the provider's per-post and
in-flight limits. A failed or partially posted batch can still write to its
targets until the provider confirms drain.

## Failure handling

**RDMA deadlines.** Queueing, setup and waiting for the step event after the
target writes must finish within half of the grant's lease, counted from the acquire send. The first
possible post starts the `read_timeout_s` inactivity limit, which each
completed batch renews; it never extends past the half-lease bound. Before
posting, the I/O thread repeats `HELLO` and fails the read if the owner
restarted while the job was queued. A full submission queue (128 reads) fails
the read before posting.

**Failed receive.** The worker reports the request as a failed receive, and the
scheduler recomputes its prefix locally under `kv_load_failure_policy=recompute`.
Unless the read was cancelled, found the submission queue full or expired
before posting, the owner is cooled down for 1 second, doubling with each
further failure up to 30 seconds. A successful
read acquired after the cooldown ended clears it. A control RPC failure
skips the owner for 50 ms, and the resolver refreshes membership independently.

**Quarantine.** A read that may still be writing is quarantined: the worker
reports its target blocks, and the scheduler takes an extra pool reference on
each before recomputation, abort or finish can free the request's references.
A transfer is quarantined when `post()` raised, or when it failed or timed out
before `drained()` returned true. Quarantine belongs to the transfer, not the
request, and ends when the batches drain or the process exits. An elapsed
lease or failed status alone is not drain proof, and a `post()` exception keeps
the read unknown until exit. While quarantined blocks exceed 1/16 of the pool,
the reader selects no RDMA sources.

**Release and retention.** At drain the worker reports the owner endpoint,
epoch and sequence. The scheduler sends
the cleanup even if the worker reported failure in an earlier step. It wakes
every 100 ms while quarantined reads need polling. An unacknowledged leased
cleanup stops at lease expiry. The owner wakes to reclaim abandoned pins
after 30 seconds. Published registrations and their backing storage stay alive
until process exit. Undrained reads retain their batches and sessions.
