# NIXL push-mode KV transfer

The default NIXL connector is **pull-based**: the decode (D) instance
reads KV blocks from the prefill (P) instance via `NIXL READ` after
prefill completes. `NixlPushConnector` adds a **push-based** alternative
in which P writes the KV blocks directly into D's pre-allocated memory
via `NIXL WRITE`.

Enable push with `"kv_connector": "NixlPushConnector"`. Alternatively, use
`"kv_connector": "NixlConnector"` and set
`"kv_connector_extra_config": {"transfer_mode": "push"}`.

For the built-in `NixlConnector`, `transfer_mode` defaults to `"pull"` and accepts
only `"pull"` or `"push"`; other values raise `ValueError`.
Explicit `NixlPullConnector` and `NixlPushConnector` names ignore this option.
`kv_connector_module_path` takes precedence over built-in selection.
Under `MultiConnector`, set `transfer_mode` in the NIXL child's
`kv_connector_extra_config`.

To overlap KV transfer with prefill, set `{"chunk_wise_push": true}` in
P's `kv_connector_extra_config`; see [Chunk-wise push](#chunk-wise-push).

This document describes the threading, queues, and scheduling
interactions specific to the push design. The pull-mode design is
unchanged; the push connector reuses the same handshake, NIXL agent
setup, and metadata path wherever possible.

## High-level flow

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant Proxy
    participant DSched as D Scheduler
    participant DWorker as D Worker (main)
    participant DWriter as D Writer
    participant PWriter as P Writer
    participant PWorker as P Worker (main)
    participant PSched as P Scheduler

    Client->>Proxy: POST /v1/completions
    Proxy->>PSched: prefill leg (do_remote_decode=True, max_tokens=1)
    Proxy->>DSched: decode leg (do_remote_prefill=True, P coordinates)

    note over DSched,DWriter: D side - register blocks with P
    DSched->>DSched: update_state_after_alloc, stash registration, arm watchdog
    DSched->>DWorker: build_connector_meta -> meta.push_registrations
    DWorker->>DWriter: enqueue (req_id, reg_data) on _reg_send_inbox
    DWriter->>PWriter: NIXL send_notif PUSH_REG msgpack

    note over PSched,PWriter: P side - prefill, stage chunks or finished blocks
    PSched->>PSched: request_finished, stash blocks or cancellation
    PSched->>PWorker: build_connector_meta -> push_finished_blocks / push_cancelled_reqs
    PSched->>PWorker: wait_for_save -> push_chunks or push_armed_blocks
    PWorker->>PWriter: enqueue batches on _queued_push_items

    note over PWriter: P writer matches and WRITEs
    PWriter->>PWriter: get_new_notifs returns PUSH_REG, route via _handle_push_reg_notif
    alt registration and P request both present
        PWriter->>PWriter: attach the registration to the request's push generator
    else registration not yet received
        PWriter->>PWriter: stash and wait, self-poll until it arrives
    end
    PWriter->>PWriter: _ensure_handshake to D (async; the push state holds the future)
    PWriter->>DWriter: NIXL WRITE direct to D GPU (+ notif for a whole-request WRITE)
    PWriter->>DWriter: else, once every WRITE is DONE, send_notif completion

    note over DWorker,DWriter: D side - completion accounting
    DWriter-->>DWorker: forward HB and completion notifs via _pending_format_notifs
    DWorker->>DWorker: _get_new_notifs drains, HB extends lease, completion marks recv done
    DWorker->>DSched: update_connector_output(finished_recving)
    DSched->>DSched: clear watchdog deadline

    note over PWorker,PWriter: P side - reclaim
    PWorker->>PWorker: get_transfer_results, report completed pushes and expired leases
    PWorker->>PSched: update_connector_output(finished_sending)
    PSched->>PSched: free lease

    DWorker-->>Proxy: stream decode tokens
    Proxy-->>Client: response
```

## Threads

``NixlPushConnectorWorker`` introduces a single dedicated background
thread per worker (i.e. per TP rank), named ``nixl-push-writer``.
Each owns the new push-specific NIXL operations on its rank:

* ``nixl_wrapper.get_new_notifs()`` — receive notifications.
* ``nixl_wrapper.send_notif(...)`` for the ``PUSH_REG:<msgpack>`` (D
  side) and for the per-WRITE completion notif (P side).
* ``nixl_wrapper.make_prepped_xfer(...) / transfer(...)`` — submit the
  WRITE itself.

Heartbeats continue to go out from the engine main thread via the
existing base-worker ``_send_heartbeats`` plumbing inside
``start_load_kv``.

### Wake model

The writer thread blocks on ``_push_writer_wake`` (a
``threading.Event``) when it has no work. The following callers set the
event:

1. **``start_load_kv``** (worker main thread, called once per engine
   step with the scheduler's metadata) — sets the wake only when the
   step actually hands the writer new work, i.e. when
   ``meta.push_registrations``, ``meta.push_finished_blocks``, ``meta.reqs_to_send``,
   ``meta.reqs_not_processed`` or ``meta.push_cancelled_reqs`` is
   non-empty. ``wait_for_save`` also wakes the writer after recording
   the device event for new chunks or armed final tables.
2. **``get_transfer_results``** (worker main thread, called once per engine
   step to report completions) — always sets the wake. The writer is
   the sole consumer of ``nixl_wrapper.get_new_notifs()`` for push,
   so this gives it a chance to drain inbound notifs (heartbeats from
   D, completion notifs after a WRITE, late-arriving ``PUSH_REG``)
   even when there is no new metadata to act on.
3. **Handshake-completion callback** (background handshake executor
   thread) — both handshakes run on the executor and never block the
   writer; neither ``send_notif`` nor the NIXL WRITE may run off the
   writer thread, so the callbacks only set the wake:
    * the **D→P** handshake (before sending ``PUSH_REG``) re-enqueues the
      registration onto ``_reg_send_inbox``;
    * the **P→D** handshake (before a WRITE) is a future kept in the
      request's push state; the writer checks it every round.

   Once ``_ensure_handshake`` returns ``None`` (the agent is connected)
   the writer sends the ``PUSH_REG`` / issues the WRITE directly. If a
   handshake *failed*, the P→D push is abandoned and its terminal result
   releases the blocks after outstanding WRITEs drain; the D→P request is
   failed, so there is no retry loop (see Failure handling).

In addition to event-driven wakes, the writer self-polls at
``_PUSH_WRITER_POLL_INTERVAL_MS = 1.0`` ms while a P request has no
``PUSH_REG`` yet, a device event is pending or WRITEs are in flight.

Only cancellations go through ``_cancel_inbox``. A completed push exits its
generator; a push still waiting for a registration or handshake observes
lease expiry on its next writer round.

## Writer-local matching tables

| Table                          | Owner            | Holds                                                                  |
|--------------------------------|------------------|------------------------------------------------------------------------|
| `_pending_d_registrations`     | writer           | D registrations received from a remote D, waiting for P's blocks       |
| `_push_generators`             | writer           | the live push of each P request: its blocks, handles and handshake     |

Either side can arrive first. The writer matches in both directions:
when a ``PUSH_REG`` arrives it is attached to the waiting P request in
``_push_generators``, and when a P request starts it looks up
``_pending_d_registrations``.
Both lookups match on the per-dispatch ``transfer_id`` the router sets in the
``kv_transfer_params`` of both requests (D sends it in ``PUSH_REG``).
Request ids can't serve as the key: the router may forward the caller's
``X-Request-Id`` to P and D, which repeats on a client retry.
A request without a ``transfer_id`` skips the KV transfer: P frees its
blocks right away while D prefills locally.

## Wire format

A push registration is sent as a NIXL notification:

```text
PUSH_REG:<msgpack-encoded dict>
```

Fields in the dict:

| Field                   | Set by   | Meaning                                                                                                 |
| ----------------------- | -------- | ------------------------------------------------------------------------------------------------------- |
| ``request_id``          | D        | D's own vLLM request id, echoed in the completion notif                                                 |
| ``transfer_id``         | router   | per-dispatch id from the router; P's match key                                                          |
| ``decode_engine_id``    | D        | D's engine id (P uses this for the reverse handshake)                                                   |
| ``decode_host``         | D        | D's NIXL side-channel host                                                                              |
| ``decode_port``         | D        | D's NIXL side-channel port                                                                              |
| ``decode_tp_size``      | D        | D's tensor-parallel size                                                                                |
| ``local_block_ids``     | D        | per-group lists of D's *logical* block ids (preallocated)                                               |
| ``local_block_offsets`` | D        | per-group first uncached logical block index for full-attention groups; `None` for clipped state groups |
| ``remote_engine_id``    | D        | P's engine id (for the existing P-side handshake)                                                       |
| ``remote_host``         | D        | P's NIXL side-channel host                                                                              |
| ``remote_port``         | D        | P's NIXL side-channel port                                                                              |
| ``remote_tp_size``      | D        | P's tensor-parallel size                                                                                |

D ships **logical** block ids; P expands them to physical block ids at
WRITE-submission time using the ratio learned during the NIXL
handshake (`remote_physical_blocks_per_logical`). This matches the
pull-mode contract — schedulers ship logical ids, workers expand to
physical at submission.

The completion notif uses the existing `<request_id>:<tp_size>` format of pull
mode (here ``request_id`` is D's own request id, taken from the
registration); with KV checksums it carries them instead. Whole-request pushes
attach it to the WRITE. D marks the request received after one notif from each
P rank whose KV cache specs slice bytes for it, counted at the handshake. KV
that several P ranks replicate (e.g. MLA when P TP > D TP) is written by one of
them; the others write nothing and finish the request at once.

The writer collects ready inputs, cancellations and registrations before
resuming a request's generator: it sends the round's items in, and the
generator yields back whether it still needs polling. The writer ends a
submission by throwing into the generator, never by a sent value. Once the
generator processes the final table and submits any remaining blocks, it leaves
the submission loop and drains outstanding handles, even if the final table
required no new WRITE. For chunk WRITEs, the writer then notifies each target
rank separately once all handles have completed successfully; NIXL need not
complete them in submission order. On preemption the writer discards the cursor
and falls back to a whole-request WRITE from the final table. The runner drains reads of
preempted pages before reusing them.

## Pipeline parallelism and hybrid KV caches

A peer's KV regions do not line up with the local ones by index under
pipeline parallelism (PP) or a hybrid (HMA) KV layout:

* a PP-sharded prefiller (**P**) holds only a slice of the model's
  layers while the `PP=1` decoder (**D**) holds them all, so region
  counts differ;
* with HMA, layers of several cache groups can share one region, and
  which layers share a region can differ between P and D.

Both connectors therefore pair regions **by layer**, for every peer. Each
worker advertises which layers back each of its NIXL regions in the
handshake metadata (`NixlAgentMetadata.region_members`). On the
handshake, `_pair_regions` looks each layer up on both sides and records
one pair (remote region, local region, cache group) per layer,
deduplicated; a layer registered as two regions (K and V apart) pairs
them in order. The remote descriptor list keeps only the remote regions
that pair, and a transfer reads or writes each pair at its cache group's
blocks. A region shared by several groups thus transfers once per group
it holds a layer of, from one descriptor list.

```text
D (PP=1):  region 0 = [L0, L0.swa]   region 1 = [L1]   region 2 = [L2]
P stage 1: region 0 = [L2]

pairs (remote, local, group) on P: (2, 0, 0)  ->  D's region 2 only
```

Region capacities stay per region on both sides, so P and D need not
allocate the same number of blocks. Physical allocations are still
registered once, even when multiple layers share them. Mamba/SSM hybrids
pair the same way: each SSM region's conv and SSM-state descriptors are
built from the peer region its layers pair with, so P and D may group the
same layers into regions differently. A layer in different cache groups on
P and D is refused at the handshake for these models.

Packed MLA caches (block-outermost layouts such as DeepSeek-V4's) store the
pages of every layer for one block in a single row. A PP stage holds only its
own layers, so its rows are shorter and each layer sits at a different offset:

```text
D (PP=1),    block b: | L0 | L1 | L2 | L3 | L4 | L5 |
P (stage 2), block b: | L3 | L4 | L5 |
```

`PP=1` packed MLA peers transfer whole rows. They also advertise where each layer's page
sits in the row (`NixlAgentMetadata.packed_member_layouts`). A PP **push** producer
registers one region per layer, so it views each of D's rows as one region per
layer and pairs its pages with those. Page sizes must match; offsets, row
strides, and block counts may differ. Because PP stages can list the same
attention backends in a different order, packed push compares the sorted set of
backend names during the handshake. Pull does not split PP stages' packed rows
this way. Packed pull PP is rejected on either endpoint, independently of HMA;
other packed combinations, including dense views that can register strided
per-layer regions, remain unvalidated for pull PP.

Invariants enforced when pairing:

* for push, the remote D must hold every layer of the local P stage; remote
  layers owned by other P stages are skipped;
* for pull from a PP1 peer, the remote must hold every required local layer;
* for pull from a PP producer, each remote stage holds a subset of the local
  D's layers. `_add_remote_stage` checks that all stages together hold every
  required local KV layer exactly once when all stages are known. A missing or
  duplicated layer fails the handshake instead of leaving stale KV;
* a remote that does not advertise its layers fails the handshake
  instead of falling back to pairing by index;
* a layer must span the same number of regions on both sides;
* TP ranks within one remote stage must pair the same way; different stages
  hold different layer subsets, recorded separately in `_remote_stages`;
* a layer in different cache groups on P and D is refused by push. Each
  worker advertises every layer's cache group
  (`NixlAgentMetadata.layer_group_ids`), so this is caught even when the
  layer's region is shared by several groups.

Decode-side PP is unsupported because completions are counted per
consumer TP rank. Both connectors therefore require `kv_role="kv_producer"`
under PP and reject bidirectional transfer, which would make P a receiver.
Every PP stage of a Mamba/SSM hybrid must hold an attention layer. DCP in push
mode requires the same DCP size on P and D, so shards pair rank to rank.
Packed PP push
requires MLA caches and equal P/D block sizes. MLA pages are replicated
across TP ranks, so producer TP1 to consumer TP2 is supported.

### Pull from pipeline stages

The PP1 decoder handshakes with the source TP ranks it needs in every P stage.
For each TP `ReadSpec`, it submits READs using that stage's region pairs,
capacities, descriptor handle and agent. Thus the number of READs depends on
the TP mapping and the groups with blocks to transfer; it is not always one
READ per stage. A stage with no blocks to read still receives a completion
notification, including on a full D prefix-cache hit.

A notification completes the request on its P worker. The P scheduler releases
the request's blocks only after completion is aggregated across all P TP and
PP workers; one stage's notification does not independently release its blocks.
On a READ error, D retains destination blocks and keeps renewing P leases while
outstanding sibling READs drain. Terminal receive completion, including failure,
or a request abort stops renewal. Workers missing completion notifications finish
when their leases expire, after which aggregation permits release. An aborted
request's destination blocks also remain reserved until outstanding READs drain.
A READ stuck in `PROC` can keep an unaborted request renewing its P lease;
lease expiry does not cancel remote DMA. With the `recompute` load failure policy,
D recomputes locally; this does not retry the network READ.

## Chunk-wise push

By default P WRITEs a request's KV once. Eligible single-token prefill
requests use the last forward rather than waiting for request completion. With
`chunk_wise_push` it WRITEs each prefill chunk as soon as that chunk's forward
completes, so the transfer overlaps the rest of the prefill. It pays off when
the link is the bottleneck: a low-bandwidth interconnect, or KV large relative
to prefill time. On a fast link the transfer is already a small part of prefill
and the overlap hides little.

```bash
vllm serve <MODEL> \
  --kv-transfer-config '{
    "kv_connector":"NixlPushConnector",
    "kv_role":"kv_producer",
    "kv_connector_extra_config":{"chunk_wise_push":true}
  }'
```

Set it on the prefill instances only. D does not need it, and D must be
dispatched together with P (as the push proxy does): a registration that
arrives after prefill has nothing left to overlap.

* Only default-role, non-host-resident full-attention groups are pushed per
  chunk, including compressed caches (`tokens_per_state > 1`), whose states are
  whole tokens inside one block. Ring buffers, sliding-window and SSM groups are
  pushed whole from the final table.
* A group whose state straddles a block boundary
  (`block_size % tokens_per_state != 0`) is not pushed per chunk.
* With replicated PCP, only PCP rank 0 pushes. With sharded PCP (TP=1,
  DCP=PCP), each rank pushes its shard. As for whole-request push, PCP is
  producer-only and P and D must have the same DCP size.
* For DCP-sharded groups, chunk boundaries and D's cached prefix are counted
  in logical blocks spanning `block_size * dcp_size` tokens.
* Chunk-wise push is disabled, with a warning, for `kv_buffer_device="cpu"`
  and for models without a qualifying group; the request is then pushed whole.
* Each chunk carries the request's `transfer_id`, so the writer can pair the
  request with D's registration before the request finishes. A request the
  router gave no `transfer_id` is not pushed at all: P frees its blocks and D
  prefills locally.
* The registration carries per-group `local_block_offsets`, so
  `NIXL_CONNECTOR_VERSION` is 22: upgrade P and D together.

## Scheduler-side responsibilities

`NixlPushConnectorScheduler` extends the base scheduler with:

* **D side** — `update_state_after_alloc` stashes registration data in
  `_push_pending_registrations` and arms a soft watchdog
  (`_push_registration_deadlines`). `build_connector_meta` drains the
  stash into `meta.push_registrations` and any expired entries are
  dropped with a warning.
* **P side** — the final table comes from the last prefill step for requests
  armed by the scheduler, and from request completion otherwise. D may be
  notified before P commits; only the commit or cancellation permits P to
  report its source blocks free. On cancellation of an early send, the worker gets only
  the request ID and a cancellation marker; the worker stops submission and
  drains outstanding WRITEs. The scheduler keeps the engine stepping until
  workers confirm the WRITEs have drained and the allocator can reuse the
  source blocks.
* **Both sides** — `has_pending_push_work` keeps the engine main loop
  stepping while there is in-flight push state, so the writer always
  gets at least one wake per step.

`update_connector_output`:

* `finished_sending` (P side) clears the lease entry and pending-push tracking.
* `finished_recving` (D side) clears the watchdog deadline.

## Timeouts and watchdogs

Two per-request timers are armed on the scheduler:

* **D-side registration watchdog** — ``_push_registration_deadlines``.
  If a registered request does not see a push completion within
  ``push_registration_timeout`` seconds (defaults to
  ``decoder_kv_blocks_ttl``), ``build_connector_meta`` drops the stale
  registration and the pending entry, logs a warning, and stops trying
  to resend the registration. The corresponding request remains tracked
  in ``_reqs_need_recv``; it is the engine's request-level abort path
  (or the user / proxy timing out the HTTP call) that ultimately fails
  the request.
* **P-side block lease** — same ``_kv_lease_duration`` used by pull
  mode. ``request_finished`` sets the expiration in ``_reqs_need_send``
  and ``update_connector_output(finished_sending=...)`` clears it once
  drained WRITEs are reported. Stale leases are reaped during the worker's
  per-step housekeeping in ``start_load_kv``; the next ``get_transfer_results``
  reports them and wakes the writer.

## Failure handling

* A failed D→P handshake fails the receive. If a registration send fails
  partway through its fanout, the receive stays pending so D does not recycle
  blocks while a producer that received the registration might still WRITE into
  them.
* A chunk-wise push that fails or is cancelled stops issuing WRITEs. If the
  request was paired with D's registration and D is reachable, each producer
  sends `PUSH_FAIL:<request_id>:<tp_size>` after its outstanding WRITEs drain.
  D fails the receive after all expected producers report; it never decodes the
  partial KV.
* Once a terminal notification has been submitted (including one attached
  to a WRITE), P does not broadcast another on error: D counts notifications
  per request, not per sender. Missing notifications, including those from
  unreachable peers, still require request-level timeout or abort.

## Summary

The push design is a small, well-contained extension on top of the
existing NIXL connector:

* one new connector class, one new scheduler class, one new worker
  class — all subclasses of the existing base classes;
* one dedicated background thread per worker;
* a few cross-thread queues, each with a single consumer (the writer);
  most have one producer, except ``_reg_send_inbox`` (registrations
  replayed after their D→P handshake), fed by both the engine main thread
  and a handshake-completion callback;
* registration and failure notifications (`PUSH_REG` and `PUSH_FAIL`).

Behavior on the engine main thread is otherwise unchanged. The writer
thread is event-driven and idle when there is no push work.
