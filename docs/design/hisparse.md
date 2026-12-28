# HiSparse local KV offload architecture

Status: experimental

## The short version

There are three different jobs:

1. The normal KV cache system manages GPU block pools and tables.
2. `HiSparseCoordinator` manages logical host blocks, host-prefix identity, and
   host/GPU residency transitions.
3. `HiSparseConnector` carries residency work between scheduler and worker;
   `HiSparseConnectorWorker` coordinates transfers, while per-cache
   `HiSparseRuntime` objects own host/hot views and GPU replacement state.

Neither worker-side object allocates or frees logical blocks. HMA provides the
GPU allocation shared by the device and hot groups; it does not manage CPU
memory or KV identity.

```text
request ────► HiSparseCoordinator ── host blocks + residency policy
                    │
                    ├──► KV cache manager ── device/hot GPU leases (HMA)
                    │
                    └──► HiSparseConnector ── host bytes + copies + GPU LRU
```

## Enabling HiSparse

Set the total host memory budget on `hisparse_config`:

```bash
vllm serve DSA_MODEL --attention-config.hisparse_config.auto_total_host_mem_gib 64
```

vLLM then configures the KV connectors: `HiSparseConnector`, and with prefix
caching an `OffloadingConnector` for the indexer cache, splitting the budget
between them (see [Indexer KV offloading](#indexer-kv-offloading)). The split
depends on the model's page sizes and is reported at startup. For example, a
GLM-5.3 deployment logs 60.22 GiB for the HiSparse host pool and 3.77 GiB for
the indexer tier, so the flag above is roughly equivalent to:

```bash
vllm serve DSA_MODEL --kv-transfer-config '{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {"connectors": [
    {"kv_connector": "HiSparseConnector", "kv_role": "kv_both",
     "kv_connector_extra_config": {"host_pool_gib": 60.22}},
    {"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
     "kv_connector_extra_config": {"cpu_bytes_to_use": 4048000000}}
  ]}
}'
```

The flag sizes the indexer tier by token count rather than bytes, so the two
pools always cover the same tokens. It also counts the tier's copies: one per
node when the TP ranks share it (MLA on CUDA or XPU), otherwise one per rank,
which an explicit `cpu_bytes_to_use` must include.

For P/D, keep the NIXL `--kv-transfer-config` and add the same flag; vLLM
composes its connectors with yours through `MultiConnector`:

```bash
vllm serve DSA_MODEL \
    --attention-config.hisparse_config.auto_total_host_mem_gib 64 \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
```

A `--kv-transfer-config` that already contains `HiSparseConnector` or a KV
offloading connector is used as written, without
`hisparse_config.auto_total_host_mem_gib`. Set either `host_pool_gib` or
[`host_pool_provider`](#optional-external-host-capacity) on `HiSparseConnector`,
and add an `OffloadingConnector` with its own
`cpu_bytes_to_use` to keep prefix caching effective.

`host_pool_gib` is the usable host-cache capacity per data-parallel replica,
not a node-wide memory budget.
MLA tensor-parallel ranks hold replicated views of that logical cache, using
private per-rank backing or one shared physical allocation. QSA stores full K/V
heads in private per-rank pools, with each rank writing its own shard. Its
logical capacity counts each unique K/V head once; heads replicated when TP
exceeds the K/V head count still consume physical memory in each rank's pool.
Padding also contributes to physical allocation, not logical capacity. Physical
host memory consumption is therefore topology- and implementation-dependent. The
realized capacity may be slightly smaller because the budget is rounded down
to complete host blocks.

Startup logs report two concurrency bounds at `max_model_len`. The generic
`Maximum concurrency` line charges each request its full admission footprint,
including the in-flight window of every device group. The `HiSparse
steady-state maximum concurrency` line charges running requests that read from
host only their active tail pages, plus one request being admitted at its full
footprint. Host-pool metrics are listed in
[Metrics](../usage/metrics.md#hisparse-kv-connector-metrics).

### Optional external host capacity

Platforms can supply a named host pool provider. Configure it on
`HiSparseConnector`, including when the connector is a child of
`MultiConnector`. The example assumes a platform that implements `my_pool`.

```json
{
  "kv_connector": "HiSparseConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "host_pool_provider": {"provider": "my_pool", "logical_capacity_gib": 64}
  }
}
```

`host_pool_provider` is mutually exclusive with `host_pool_gib` and
`hisparse_config.auto_total_host_mem_gib`. Without a provider, native host
allocation is unchanged. An unsupported provider name fails initialization.

`logical_capacity_gib` sizes each replica's block table and logical host layout.
The provider controls physical capacity. Independent single-worker engines
can draw physical pages from one budget.
Each engine retains its own block IDs and prefix cache. This feature supports
one host group with HiSparse device and hot groups and full-attention groups.
It excludes multi-worker execution and groups that recycle slots during
admission. The indexer tier keeps its own storage.

The platform creates two endpoints through `HiSparseBackend.create_host_pool_provider`.
With `is_worker=False`, return a `SchedulerHostPoolProvider` that reserves,
aborts and releases mappings. With `is_worker=True`, return a
`WorkerHostPoolProvider` that binds the configured host layout.
Both endpoints implement `close()` and may use the same implementation
class. Bind them to the same unique engine incarnation.
Each mapping belongs to that session, a local block ID
and a generation. Reusing an engine name or local ID must never revive an
old grant. Independent DP replicas and P/D instances may share a budget.
Each still does its own prefix lookup. Sharing capacity alone gives no
permission to read another engine's KV.

#### Mapping and admission

The worker calls `bind(size)` once per logical layout. The provider receives
the KV cache configuration at creation. Keep the null block mapped in every
layer until close. The provider can return either representation.

- A stable, registered, one-dimensional CPU int8 tensor uses native layer
  views, row addressing and DMA.
- A platform `HostKVBinding.resolve_rows` resolves runs of logical token rows
  by layer name. Each run must be contiguous within one logical block.
  Return one local 64-bit address per run, preserving order and rejecting
  stale mappings. Zero and all-ones are invalid. No host payload tensor is
  allocated or registered by core. `HiSparseBackend.transfer_host_rows` receives
  the same descriptors and an explicit copy direction. Submit on the current
  stream or join it before returning so existing events cover completion.
  A synchronous transport must first wait for the input dependencies.

Address mode requires `HiSparseBackend.bind_host_addresses` to install any
platform attention views and return cache ops for prefill and decode. The
backend must check transport compatibility and support CoW. A transfer
address need not be a pointer a device kernel can dereference. The default
backend rejects address mode. No external address backend is bundled.

The logical layout is layer-major. Compute byte ranges from each layer's actual
offset and stride. One logical block can span several physical pages and a
page can cover several blocks. The backend tracks those references, checks
bounds and keeps shared pages mapped until every binding is safe to retire.
Never initialize or dereference holes in the virtual window. A CPU tensor
does not establish CPU access to imported memory. Provider CoW goes through
`HiSparseBackend.copy_host_blocks`, which must order against previous writes
and complete before returning. The default rejects provider copies.

`KVCacheManager.allocate_slots()` returns blocks or `None`. If local slots or
shared capacity run out, the scheduler applies its usual preemption policy
to running requests and stops admitting waiting requests for this step.

The coordinator checks device demand before mapping. It commits prefix hits,
device reclamation and logical allocation only when all required blocks
have mappings. The worker must acknowledge every layer of each new mapping.
Full-prompt admission can hold mappings for later chunks. Imports include
the configured first-step headroom. Failed receives drop unused reservations,
and ordinary request teardown retires the received slots. Decoding within
an existing block requires no provider RPC.

| Provider response | Scheduling decision |
| --- | --- |
| `MAPPED` | All requested bindings are accessible. Commit allocation. |
| `PartialReservation(mapped_block_ids)` | Keep confirmed mappings and fill the gap from idle local prefixes. |
| `NO_CAPACITY` | Cancel the attempt and try local reuse before normal allocation failure handling. |
| `BusyBlocks(block_ids)` | Cancel the attempt and move only the busy IDs behind other candidates for the next step. |
| `RETRY` | Defer preemption and further pool admissions until the next step. |

A waiting request may retry on every decode step. The host pool checks
the free slot count before scanning candidates. If the provider can rule
out a grant locally, it should return `NO_CAPACITY` without an RPC.
The scheduler still calls `abort_reservation`. The provider can handle
that call locally if it allocated nothing and no late grant is possible.

A provider may identify busy slots with a nonempty, duplicate-free subset
of the requested IDs, including the full batch. No grants survive cancellation.
Providers that only signal a general retry retain the current candidate order.

Partial reservations are optional. Only report a nonempty, duplicate-free
strict subset of the requested IDs for a known capacity shortage. Omitted
IDs must stay unmapped for this generation, including after late replies.
If local reuse cannot cover the gap, the scheduler aborts that generation
without evicting any prefixes. Providers that only return `NO_CAPACITY` on
shortage may receive one smaller request in a new generation if idle pages
cover part of the demand.

A timeout or late grant follows the `RETRY` path after cancellation.
Preemption can free local slots without returning physical pages if a
cached prefix still owns them. Progress across engines is not guaranteed.

#### Optional read-only host pages

Under the default first-hit policy of `MultiConnector`, the selected loader
can implement `HostPageSource` and the scheduler provider can implement
`HostViewProvider`. Both capabilities are opt-in. Other loaders, range-based
plans and ordinary providers continue to use the copy path.

1. Verify the prefix, model, layout and shards during lookup. Combine each
   group's local prefix with its contiguous external coverage. A gap in
   either main KV or indexer KV limits the common end. For example, main KV
   through token 1024 and an indexer prefix of 384 with coverage [384, 896)
   allow a hit of 896. Only 512 indexer rows need loading.
2. During reservation, `get_host_page_refs(request, start_page, end_page)`
   returns a mapping from absolute page index to `HostPageRef(key, version)`
   for the adopted full pages. Omit pages that need a copy. This query must
   have no side effects. The coordinator excludes replay and partial pages.
3. `reserve_blocks_with_views(block_ids, generation, deadline, *, candidates)`
   receives candidates by **logical block ID**. Map the whole batch atomically.
   Return the exact subset of protected views by ID and the same object
   versions. All remaining IDs must already be writable. An empty mapping
   accepts the entire batch as writable. Use the normal refusal and abort
   protocol if capacity cannot be reserved.
4. In `update_state_after_alloc`, call the coordinator's
   `get_host_copy_ranges(request_id, host_start, adopted_end)` with the
   host group's own local boundary. Load only the returned half-open token
   ranges. Protect copy sources through completion. A lost source or a
   version mismatch is a load failure, even if a different version is
   available. Use the regular connector result and failure policy.

Workers keep logical IDs in residency and hot-cache tags. A backend resolves
logical rows through its own layer-specific access table at read time.
For a block size of 128, logical row 643 can point to row 2563 in a contiguous
view, but recycling logical block 5 must still invalidate block 5.
Address bindings must implement `validate_write` for read-only pages.
The provider must keep granted views valid for every outstanding reader
through the last worker operation. Use a protected copy when this guarantee
or local addressing is unavailable. The last local reference retires a
borrowed page instead of recycling its mapping as writable capacity.

#### Publishing accepted rows

For reliable producers, override `get_kv_delivery(request)` only when a
successful response requires confirmed storage. Return a scheduler-local
`KVDelivery(deadline=time.monotonic() + timeout_s, poll=...)`. The default
`None` keeps normal completion. Capture the request instance, operation and
version. Use the existing worker metadata to verify the accepted endpoint,
all layers, indexer data and scales. A scheduled save is insufficient.

The scheduler holds the terminal output and blocks, calls
`update_connector_output` in the usual order, then polls even on empty
steps. Return `None` to wait, `True` once the exact version is protected and
readable, or `False` to fail this request. The poll must be nonblocking.
Each required child of a multi-connector must confirm. Return the handoff
parameters in the existing finish callback. Never wait here for a receiver
that needs those parameters to start. On cancellation, timeout or failure,
cancel pending work in the finish callback, delaying release if necessary.
Only report `finished_sending` for delayed releases after that callback.

Once the worker confirms all layers, including delayed draft writes, the
storage connector can query `get_host_publication(request, published_tokens=...,
completed_tokens=...)`. Supply a page-aligned cursor covering already published
or imported pages, and the confirmed exclusive token end for the same attempt.
The snapshot contains the newly completed full pages. Keep their references
while saving and advance the cursor only on a successful storage acknowledgement.
The caller owns the cursor, the storage versions and any handoff timeout.

To publish provider pages in place, pin the exact versions and drain writers.
On the scheduler thread call `seal_host_publication(request, snapshot, refs)`
with one `HostPageRef` per absolute full-page index. The snapshot carries
mapping generations and a local admission identity. Do not serialize it or
include the private tail in `refs`. Sealing checks the entire snapshot before
retiring its writable mappings. Install worker write protection before
advertising the objects. Storage must preserve their lifetime independently.
Retry a lost storage acknowledgement using the same immutable versions.
If the backend cannot enforce this, publish independent protected copies.

For a designated P/D receiver, `include_private_tail=True` also returns a
separate (logical ID, valid row count) for the final partial prompt page.
Never index this tail as a shared prefix. With 1,000 prompt tokens, 128 rows
per page and a one-token replay, the receiver copies 103 of the 104 private
rows and computes token 999. After 24 more accepted writes that page can
be published as [896, 1024). Acknowledge only after the receiver has copied
or independently protected the exact version. An expired acknowledgement
cannot release another reader's protection.

#### Retention and completion

A zero-reference writable prefix remains mapped while its hash is visible. The
local block pool reuses idle cached blocks in eviction order during the
same allocation, excluding hits for the current request.
Explicit eviction or a prefix cache reset removes the hashes. Once a block
has neither a reference nor a cached hash, the native free queue can reuse
its logical ID. The scheduler hands the retired mapping to the provider.

An idle engine can retain cached pages indefinitely. Another engine cannot
reclaim them. The provider must keep visible mappings valid until release.
The optional `reclaim_budget` is reserved and has no scheduling effect.

HiSparse defers freeing blocks until the scheduler processes the last
step using them, even for a single in-flight batch. After drafting,
`wait_for_save()` submits pending row mirrors and orders the compute stream
after the host write event. The step output waits for this stream. Backends
must join any side-stream readers (including graph replay) to the step
before output completion. Whole-page transfers and host CoW retain their
own references until the worker reports completion.

Reserve and abort calls get an absolute local monotonic deadline.
The scheduler endpoint can supply a positive finite `call_timeout_s` to
override the 10 ms default. Size it for mapping, IPC and worker acknowledgement.
Pass remaining durations across clocks. The scheduler cannot interrupt a
blocking provider. A step may involve multiple calls.

Abort every rejected, invalid, exceptional or late grant. Abort must also
suppress late replies. An uncertain abort or failed logical commit stops
admission for the session.

`release_blocks(bindings)` is a bounded local handoff. The provider must
accept the entire batch before returning or raise to stop session admission.
It owns physical reclamation, retries and recovery even when the engine is
idle or shutting down. Never wait for a remote release acknowledgement on
the scheduler thread.

Make cleanup idempotent for each (session, logical ID, generation). A slot
can be reserved again before cleanup finishes. Prefer `BusyBlocks` for
IDs that cannot be rebound safely yet. Report a terminal failure if recovery
is impossible.
A delayed release must never invalidate a newer binding. Neither a timeout
nor closing an endpoint proves that outstanding device accesses have drained.

## Nomenclature

| Term | Meaning |
| --- | --- |
| Host block / host page | A block of the separate CPU pool and the KV page it holds. The host pages are the authoritative copy of a request's sparse-attention KV. |
| Host group | The cache group whose blocks come from the host pool (`HiSparseHostManager`, `host_resident=True`). |
| Host leader | The TP rank that creates, writes and imports into a node's shared host pool (`get_hisparse_host_leader_rank`); its peers only read it. |
| Device page / device group | A request's KV page held in a GPU block, and the cache group holding those blocks (`HiSparseDeviceManager`). Hot rows are also in GPU memory but are not device pages. |
| Device pool groups | Every GPU group sharing the device pool: the indexer, device and hot groups, plus ordinary groups. |
| Indexer group | The indexer's KV (`KVCacheGroupRole.HISPARSE_INDEXER`). It stays in an ordinary prefix-cacheable GPU group; HiSparse never offloads it. |
| Hot cache | The GPU cache group, and its tensor, that holds every request's hot buffer. |
| Hot buffer / hot row | A request's fixed set of GPU blocks that hold host pages fetched for attention, and one row within it. |
| Write-back | Copying a device page to its host page. Happens eagerly, not only under memory pressure. |
| Page transfer | One tracked write-back or restore of a page, identified by its transfer ID. |
| Mirror | Copying each step's newly written KV rows to their host pages, rather than waiting to write back whole pages. |
| Host-synced | A page whose write-back (or import) has completed, so its device block can be released. |
| Publish | Registering host-synced pages in the prefix cache so later requests can hit them. |
| Resolve residency | Mapping attention's top-k positions to physical rows: device pages directly, hot rows on a hit, and host rows copied into the hot buffer on a miss (`resolve_residency`). |
| Prefill staging | Gathering a prefill's selected rows from device pages and host pages into a contiguous buffer before attention (`HiSparsePrefillStagingPlan`). |
| Group prefetch | The indexer layer resolving top-k once for every layer sharing it and queuing their host misses ahead of their attention. |
| Restore | Copying a host page back into a device page. |
| Import | KV arriving from a P/D prefill node into host pages. |
| Promote | Restoring an import's earlier pages into new device pages while the pool has room above the read-from-host watermark. |
| Import reservation | Host pages held back for an admitted import's remaining sequence, so later admissions cannot take them. |
| Pin / release | Holding or dropping a device page's allocation reference. Releasing (`BlockPool.unpin_blocks` in core) keeps the block readable until the pool evicts it. |
| Lease / free | An extra block reference a page transfer or pending publication holds (`BlockPool.touch`) so the block outlives the copy, and dropping it (`BlockPool.free_blocks`). |
| Active tail | The last `ACTIVE_TAIL_PAGES` pages of a request, which stay pinned because an in-flight step may still write them. |
| Read-from-host watermark | The free device-pool block count below which requests ask for a hot buffer, so they can read from host and release their host-synced pages (`read_from_host_watermark`). |
| GPU copy | A host-synced device page whose reference was released but whose contents stay readable until the pool evicts its block. |
| Revive | A host-prefix hit taking back a released GPU copy the pool has not yet evicted, re-pinning it instead of reading the page from host. |
| Evict | The pool handing a released block to another allocation, which destroys any GPU copy it held. |
| Residency update | The scheduler telling the worker which GPU block, if any, each of a request's pages is read from (`take_residency_updates`). The block table stays append-only. |

## QSA models

For Qwen4Exp QSA models, HiSparse offloads the main K/V cache.

```bash
vllm serve QSA_MODEL --attention-config.hisparse_config.auto_total_host_mem_gib 8
```

The device layout resolves to `BLNHC`, so one copy row holds a token's K and V
for every local K/V head. HiSparse leaves compressed indexer keys, raw-key rings
and recurrent state in their normal GPU cache groups. With prefix caching,
prefixes are reused at whole scheduler-page boundaries; matching tokens past
the boundary are recomputed.

QSA does not yet implement decode context parallelism, even without HiSparse.
The current HiSparse configuration also rejects DCP.

QSA P/D with HiSparse requires a separate NIXL integration for mixed host/GPU
cache registration and transfer-group mapping across P and D. It is not yet
supported by this implementation.

## Ownership

| Thing | Owner | What “owner” means |
| --- | --- | --- |
| HiSparse host-prefix identity | `HiSparseCoordinator` | maps tokens to logical host blocks |
| Device block leases | normal KV cache manager | allocates and frees HMA blocks |
| Device block tables | normal KV cache manager | append-only record of a request's device allocations |
| Per-page residency | `HiSparseCoordinator` | decides which pages attention reads from GPU and sends residency updates |
| Residency transitions | `HiSparseCoordinator` | plans write-back-before-release transactions |
| Logical host block allocation | `HiSparseCoordinator` | owns the separate CPU block pool and its lifecycle |
| Pinned host-pool lifecycle | `HiSparseHostPool` | per-process backing, registration and teardown, shared by the node's TP ranks when the pool is shared |
| Per-cache host view and hot contents | `HiSparseRuntime` | binds host/hot storage and fills cache-manager-provided hot leases |
| Hot row map and LRU | `HiSparseRuntime` | resolves hits and chooses victims on GPU |
| Device-cache route | `HiSparseCacheHandle` | exposes device or host/hot resolution to attention |
| Sparse attention | attention backend | consumes a device cache and physical row IDs |
| HMA | allocator | provides GPU capacity; owns no KV meaning |

The key distinction is logical allocation versus contents. `HiSparseCoordinator`
owns host block IDs and their request/prefix associations.
`HiSparseConnectorWorker` and its per-cache runtimes own the corresponding
bytes. The normal cache manager sees only device pools.
The host group has `block_pool_id=None`; device-pool consumers must narrow it
before indexing, so host ownership cannot masquerade as a numeric GPU pool.

For MLA with MP tensor parallelism, every TP worker on a node maps the same
pinned host pool and uses the same block and layer offsets. MLA KV is replicated
across TP ranks, so this stores one physical copy per node instead of one copy per
rank. The host leader, the lowest TP rank on each node, writes that node's pool; its peers wait on
its IPC events before reading it. Other executor and parallel layouts retain
private per-rank pools.

The shared layout backs the per-replica logical capacity with one physical pool
per node; the private layout allocates one physical pool per rank. Physical pool
size includes block-stride alignment.

## Code boundary

```text
scheduler process                           worker process

HiSparseConnector                          HiSparseConnector
  └─ HiSparseCoordinator                         └─ HiSparseConnectorWorker
       │                                          │
       │ connector metadata                       ├─ host bytes
       │ - page transfers                         ├─ copy scheduling
       │ - residency updates                      └─ per-layer hot state
       └───────────────────────────────────────────────►│
       ◄──────── connector worker metadata ─────────────┘
                    enqueued and completed transfer IDs
```

The command travels in `kv_connector_metadata`; transfer updates return in
`KVConnectorOutput.kv_connector_worker_meta`. The model runner does not
interpret page transfers. Enqueue acknowledgements let the scheduler free
device leases in stream order; completion acknowledgements make the copied
pages host-synced and publish them.

## Device pages

Device pages are intentionally outside `HiSparseRuntime`.

KV-cache initialization binds cache-manager allocations to the attention-facing
`HiSparseCacheHandle` before constructing `HiSparseConnectorWorker`. That same
handle's runtime retains the device group index needed by a transfer plan.
There is no second device object or registration wrapper.

```text
KV cache setup
   │
   ├─ bind device allocation ──► HiSparseCacheHandle
   │                               cache + block table + slot mapping
   │
   ├─ bind host/hot allocation ──► HiSparseRuntime
   │                               host + hot + GPU LRU
   │
   └─ register cache handles ────► HiSparseConnectorWorker
                                   step-level transfers

HiSparseConnectorWorker registers the same HiSparseCacheHandle objects directly
```

Attention construction links each layer to the most recent layer that actually
owns an indexer. This releases a follower's duplicate LRU tensors before GPU
memory profiling. Cache binding only attaches storage; it does not infer
semantic groups from the physical packed-tensor order. The construction cursor
is discarded with the worker's pinned state.

Every HiSparse decode batch uses the same fused resolver. It checks device
pages first, then hot rows, then pinned host memory. A device hit exits inside
the kernel before hot-LRU lookup or host copying; there is no framework-level
residency route or separate CUDA graph. No CPU decision is added to the decode
path. The resolver consumes the existing graph-stable request mapping from
attention metadata; neither the worker nor individual cache handles keep a
duplicate mapping.

Speculative decoding resolves all verification rows of a request in one pass:
one block resolves the union of the rows' top-k against the request's hot-buffer
state, so rows that select the same host row share its hot row and no row
evicts a hot row another row of the step still reads. Draft layers write their
rows after the target forward, so their host mirror runs at the start of the
next step, after the drafter, and the step's page transfers are submitted
behind it.

## P/D import target

For supported P/D configurations, NIXL and Mooncake import offloaded main KV
into the host tier; under a shared host pool, each node's host leader receives
it. Admission reserves the import's host pages for its full sequence. After an
import completes, the coordinator restores the tail page and promotes earlier
imported pages using free GPU blocks above the read-from-host watermark.
Promoted pages keep their host backing and follow the normal residency policy.
A cancelled import still publishes its host prefix but restores nothing.
Indexer KV is transferred to its GPU cache group.

## Indexer KV offloading

HiSparse does not keep a private CPU copy of indexer KV. The indexer remains a
normal prefix-cacheable GPU cache group. `OffloadingConnector` stores and
restores that group through the generic KV offloading path; HiSparse continues
to own only the main sparse-attention host tier.

Every prefix hit needs both its host pages and its indexer KV. Without an
offload tier, a prefix is lost as soon as its indexer blocks are evicted from
the GPU pool, long before the host pool fills. With
`hisparse_config.auto_total_host_mem_gib`, vLLM adds an `OffloadingConnector` under prefix
caching and splits the budget between the HiSparse host pool and the indexer
tier so that both hold the same tokens.

With an explicit `--kv-transfer-config`, the capacity on `HiSparseConnector`
sizes only the HiSparse host pool. vLLM warns when it
runs with prefix caching but without an `OffloadingConnector` or
`MooncakeStoreConnector`.

The two prefix sources can have different hit lengths. When the HiSparse host
prefix extends beyond the device indexer prefix, the scheduler asks
`OffloadingConnector` to restore only the missing indexer suffix, capped at the
host prefix boundary. If that suffix is unavailable, all groups fall back to
the shorter prefix they share.

## Write-back transaction

A device page cannot be released until its write-back has completed.

```text
HiSparseCoordinator                            HiSparseConnectorWorker
          │                                     │
          │ lease device and host blocks        │
          │── HiSparsePageTransfer ────────────►│
          │                                     │ enqueue GPU-to-host copy
          │◄── enqueued transfer ID ────────────│
          │ free device leases                  │
          │                                     │ copy reaches its event
          │◄── completed transfer ID ───────────│
          │ mark page host-synced               │
          │ release it if the request can       │
          │   read from host                    │
          │ free host lease; publish            │
```

“Enqueued” means the copy has entered the worker stream. Stream ordering makes
it safe to free the device leases, since later GPU work cannot overtake the
copy, but the page is not yet host-synced. “Completed” means the worker has
observed the copy's event; only then does the coordinator mark the page
host-synced, release its device block once the request can read from host,
publish the host page for prefix reuse and free its host lease. A host-write
event separately protects direct CPU readers from writes already queued on the
accelerator.

The worker transfer contains only its transfer ID and physical copy
coordinates. Request identity and logical page state remain in the scheduler.

## Hot lookup and LRU

### Speculative decode group prefetch

HiSparse prefetches historical KV for layers sharing an indexer during pure
decode batches, including multi-token verification with speculative decoding
such as MTP. It uses the existing speculative-decoding configuration and swap
capacity; no additional switch or backend capability flag is required.

The index-producing layer resolves the current top-k once and queues each
layer's missing rows on the group's copy stream. Each layer waits on its own
completion event before consuming those rows, allowing later layers' copies to
overlap earlier layers' computation. Prefill and mixed prefill/decode batches
retain per-layer staging.

This prefetch eligibility is separate from single-token device-write and host
mirror policy. Current verification tokens remain in device pages, are excluded
from the historical host-row swap plan, and are written by each layer before
its attention runs. Prefetching does not publish rejected draft tokens as
host-synced KV. The benefit depends on host misses, shared-index group size,
and how much copy work can overlap computation.

The CUDA compact gather uses at most 64 thread blocks per launch. Workers loop
over additional rows when verification expands the batch beyond that limit;
the existing column parallelism is retained for smaller batches. This bounds
copy-kernel occupancy while later layers are prefetched, without reading miss
counts back to the CPU or launching a separate compaction kernel. Actual copy
bandwidth and end-to-end latency must be measured together, since bounding the
grid can trade peak copy throughput for compute overlap.

### Row resolution

The NVIDIA CUDA path keeps replacement entirely on the accelerator:

```text
top-K logical positions
        │
        ▼
device page? ── yes ──► device physical row
        │ no
        ▼
hot row? ──────── yes ──► existing hot physical row + update GPU LRU
        │ no
        ▼
choose GPU LRU victim ──► copy pinned host row ──► hot physical row
```

Device operations are selected by `Platform.get_hisparse_backend_cls()`. The base
platform returns `None`; CUDA selects `CUDAHiSparseBackend` in `platforms/cuda.py`.
Hardware plugins can provide a `HiSparseBackend` for host registration, cache
operations, IPC events, capture queries, and transfers while reusing the common
runtime and connector. HiSparse validates availability and cache formats before
allocation. Sparse-MLA index groups and HiSparse create their side, copy and DMA
streams with `new_unpooled_stream()`. On NVIDIA GPUs it creates them outside
torch's per-device stream pool, which hands out its 32 streams round-robin, so a
side stream cannot be the stream of the forward pass or of another index group;
other platforms get `torch.Stream`. Ordinary events, current-stream queries, and
synchronization use `torch.Event` and `torch.accelerator` directly. The backend
provides IPC event creation/import/export only for shared host pools.
Without HiSparse, sparse attention keeps its normal event path.
ROCm selects `ROCmHiSparseBackend` (gfx950 only) through
`ROCM_AITER_MLA_SPARSE`, for bfloat16 models with the 512 + 64 MLA head layout,
`auto`/`bfloat16`/`fp8` KV caches (not `fp8_ds_mla`) and no attention sinks.
ROCm keeps one private host pool per tensor-parallel rank, so physical host
memory is `host_pool_gib` times the local TP size. HIP does provide interprocess
events, but on ROCm 10 (HIP 7.15) a stream wait on one returns before an
earlier asynchronous device-to-host copy on the recording stream has completed;
an ordinary event orders the same copy correctly. Peers waiting on rank 0's IPC
events could therefore read partially mirrored rows, so `ROCmHiSparseBackend`
leaves `supports_shared_host_pool` off until HIP orders copies behind them.

## Main classes

| Class | Inherits / implements | Responsibility |
| --- | --- | --- |
| `HiSparseCoordinator` | plain scheduler component | host allocation, host prefixes, device leases, and page-transfer state machine |
| `HiSparseConnector` | `KVConnectorBase_V1`, `SupportsHMA` | scheduler/worker metadata and lifecycle boundary |
| `HiSparseHostManager` | `FullAttentionManager` | host-group allocation from the private host pool and prefix publication once host-synced |
| `HiSparseDeviceManager` | `SingleTypeKVCacheManager` | normal block-pool bookkeeping with host-backed holes |
| `HiSparseHotManager` | `SingleTypeKVCacheManager` | allocates a request's hot buffer once it must read from host |
| `PagedCacheView` | immutable data object | shared device/hot HMA tensor binding |
| `HiSparseConnectorWorker` | connector-owned worker component | worker-wide transfer scheduling |
| `HiSparseHostPool` | plain worker component | pinned host backing and its registration |
| `HiSparseBackend` | platform plugin | host registration, cache operations, IPC events and transfers |
| `HiSparseRuntime` | plain worker-owned component | per-cache host/hot tensors, GPU LRU, and fused resolution |
| `HiSparseCacheHandle` | plain attention component | device view and fused cache resolution |
| `HiSparseTransferCommand` | dataclass | opaque scheduler-to-worker work |

## Performance invariants

- Device hits bypass hot-LRU lookup and host copies inside the fused resolver.
- Hot lookup, victim selection, and LRU updates stay on the GPU.
- A hot miss still copies directly from registered pinned host memory.
- Top-K resolution stays inside the attention invocation and remains graph
  capturable.
- Compatible layers still share one miss plan.
- Index-sharing followers release their private LRU state before memory sizing.
- Indexer KV is untouched by HiSparse unless a generic KV offloader is configured.
- Device and hot leases can still share one packed HMA allocation.
- No device scalar readback or CPU/device metadata round trip is added.
- The abstraction wraps the fused kernel; it does not add another kernel
  launch.
- When HiSparse is disabled, the scheduler does not construct an offload
  command or empty update table.

## What remains platform-specific

The command/result and attention-layer boundaries can be shared. The host
allocator, copy implementation, hot layout, and replacement policy should stay
platform-specific. NVIDIA uses the current accelerator LRU and fused host/hot
kernel. Other accelerators can implement `HiSparseBackend` and return its class
path from their platform override without changing the shared control flow.
