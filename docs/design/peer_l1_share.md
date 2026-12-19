# Peer L1 KV cache sharing design

Each data-parallel rank can reuse prompt-prefix KV from another GPU on the
same host. The worker handshake exchanges IPC memory handles, geometry, hash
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

## Serving a grant

The control socket is a ZeroMQ ROUTER in a private directory. Its I/O thread
checks the credential and epoch and enqueues authenticated requests. It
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
A request that exceeds either limit gets a busy reply.

## Copy completion and cleanup

After allocation, the worker waits for earlier target writes, submits the
IPC copies on its copy stream, and makes the model stream wait for them.
When the completed-step watermark reaches the copy step, the reader sends
a release. It cancels unused grants immediately. IPC grants have no timeout
because an outstanding device copy may still read the source.

The I/O thread acknowledges a release once queued. The reader resends
outstanding releases every 100 ms until acknowledged. The owner drops the
pool references once per grant.
