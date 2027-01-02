# KV Offload Architecture

Use this map when deciding where a change belongs. A component's role is defined
by what it owns and what it must not know. It is the shortcut for placement
questions. Update it in the same change whenever a role or boundary moves; a
stale map is a defect.

## Layer map

```text
vLLM core
  Scheduler ─ KVCacheManager ─ BlockPool
        │  KVConnectorBase_V1 (scheduler hooks / worker hooks)
Connector adapter
  OffloadingConnector ─ scheduler/ (scheduler, state, events, store triggers),
                        worker, config, metrics
        │  OffloadingSpec → OffloadingManager / OffloadingWorker
Native offload core
  OffloadingSpec / OffloadingManager / OffloadingWorker,
  config, factory, async lookup, stats
        ├─ cpu/ primary tier
        │     spec / manager / policy / transfer worker / shared region
        │        │  ParentManager / SecondaryTierManager
        │        └─ tiering/ secondary tiers (fs, obj, p2p, kvcr, example)
        │              all via the CPU primary
        └─ fs/ direct path (FSOffloadingSpec)
              device memory to files, no CPU staging
```

## Roles

| Component | Owns | Must not know |
| --- | --- | --- |
| `Scheduler`, `KVCacheManager`, `BlockPool` | Admission, GPU block allocation, prefix cache, request lifecycle. | Connector implementation, offload capacity, offload keys, tiers. |
| `KVConnectorBase_V1` | The two-role contract: scheduler-side planning and worker-side transfer hooks. | Any concrete policy or backend. |
| `OffloadingConnector` | The v1 facade: builds an `OffloadingSpec` and owns the scheduler/worker halves. | Policy, transfer mechanics, tiering. |
| `OffloadingConnectorScheduler` | Per-request `RequestOffloadState`, key lookup/commit, prefetch-hint keys and positions, job creation, events and stats. | GPU bytes, blocking I/O, tier internals, group semantics beyond the normalized config. |
| `OffloadingConnectorWorker` | Executes scheduler metadata: submits loads/stores, reports completions. Common code lives in `worker.py`; platform code sits behind an abstraction. | Eviction, hit policy, request scheduling. |
| `OffloadingSpec` | Backend factory: creates one manager and one worker; declares capabilities. | Executing transfers or scheduling. |
| `OffloadingManager` | Scheduler-side cache index: key lifetime, refcounts, lookup/commit/prepare lifecycle, prefetch entry point. | GPU memory, I/O, model layout. |
| `OffloadingWorker` | Worker-side async transfer for exactly one medium. | Scheduling, eviction, hashes beyond the spec. |
| CPU endpoint | Host rows, per-direction group refs, registration and host setup. | Scheduling, eviction, request state. |
| CPU primary tier manager | Physical slot pool, key refcounts, prepare/complete; a key owns one or more slots, with eviction delegated to `CachePolicy`. Stays request-stateless where possible. | Secondary tiers, byte movement. |
| `CachePolicy` | Eviction decision from keys and residency. | Bytes, requests, I/O. |
| `RetentionLeases` | Per-request lease lifetime and expiry. | Bytes or I/O. |
| `parse_cpu_actions` | Decoding and validation of `cpu.*` hint actions (`retain`, `release`, `invalidate`, `prefetch`); bounded hint metric labels. | Prefetch keys or promotion, request scheduling. |
| `TieringOffloadingManager` | Composition: lookup cascade, prefetch jobs, promotion/cascade, backpressure, tier poll. | Copying bytes; concrete primary-tier internals. |
| `ParentManager` / `SecondaryTierManager` | One tier's I/O and key translation; the only upward channel from a tier. | Direct GPU memory, holding a lock across a process boundary, heavy scheduler-thread work. |
| `AsyncLookupManager` | Per-tier background existence probes. | Primary tier or scheduler state. |
| Store triggers (`on_compute`, `on_hit`, `on_handoff`, `on_preemption`) | When finished/prompt/hit/preempted chunks become store jobs. | Other triggers, transfer backends. |
| FS thread pool | Generic priority executor for disk I/O. | Domain types such as `JobId`. |
| `canonical_mapping` | Derives canonical byte mappings and format ids from vLLM KV layout. Lives in the adapter. | Policy. |

## Boundary rules

1. **Threads.** Every scheduler-side hook runs on the EngineCore busy-loop
   thread. When a tier runs work off-thread, the tiering manager's lock is the
   only shared entry point. No I/O, construction, or blocking wait on that
   thread; background drains and off-thread polling only where the tier opts in.
   The tier-poll thread may invoke the connector's in-process `refresh_request`
   only when every readable secondary tier opts into off-thread polling; that
   call holds the manager lock and must never cross a process boundary.
2. **Bytes.** Only `OffloadingWorker` touches device memory. Managers deal in
   keys, block ids, specs, and pointers; a secondary tier moves bytes only
   between the primary tier and its own medium, through async jobs.
3. **Knowledge.** The connector is unaware of tiers; tiers are unaware of the
   connector; the manager is unaware of the model; core is unaware of budget or
   capacity. Frontend and core never see offload keys or tier ids.
   `vllm/v1/kv_offload` is self-contained: it may use vLLM utilities, native
   ops and kernels, and shared value types, but not the engine's config,
   KV-cache managers, attention/Mamba specs, distributed runtime, or the
   connector adapter. Existing violations are debt, not precedent: fix the one
   you touch and add no new ones. Deployment: an engine resets only its own
   cache; instances share KV only when model, dtype, and parallel layout match.
4. **Ownership.** `RequestOffloadState` is the adapter scheduler's per-request
   record. `ReqContext` is the frozen manager-facing context the adapter builds
   for each call: token counts (fixed once the request finishes), transfer
   params, hints, the session id, and the tier filter. Calls that insert or
   rank chunks also take each key's position with the keys. The adapter
   reports the keys a request gains through `on_request_keys`, before the
   commit or store that first passes them, and the tiering manager forwards
   them to its tiers.
   `RequestOffloadingContext` is the manager's `on_new_request` return: the
   offload policy it applies to that request, not stored state. Managers and
   tiers key their own per-request state by `req_id`.
   Each layer uses the other's public accessors, never its private fields. Hit
   and admission policy live in the manager; per-tier policy is enforced by the
   tiering manager. Splitting one admitted store into independent jobs requires
   a selectable destination spec (`SupportsChunkSelection`).
5. **Failure.** A tier that is not ready returns MISS or skips the store.
   Expected tier and I/O failures become events at the connector; invariant
   violations still assert. See CODE_PRINCIPLES **Failure** for the boundary.
6. **Group semantics.** Consume the normalized `OffloadingGroupConfig` fields
   (for example `sliding_window_size_in_chunks`); never import or branch on
   vLLM KV-cache spec classes. Group layout and sharding stay in the adapter.
7. **API stability.** Target: the `OffloadingManager` boundary is small and
   serializable, plain values only, with no vLLM objects, locks, tensors, or
   callbacks. The beta-API policy and the wire-protocol exception are in
   [CODE_PRINCIPLES](CODE_PRINCIPLES.md#api-stability).

## Maintaining this map

Update it in the same PR that adds, removes, or moves a role or boundary. Use
symbol names, not line numbers, so renames and line drift do not make the map
wrong. Boundary violations already in the tree are debt, not precedent. This map
does not catalogue them because the list would go stale: when adding an import,
search for `from vllm` under the package and fix the one you touch.

## One request

1. `add_request` → `OffloadingConnector.on_new_request` creates the per-request
   state and calls `manager.on_new_request`.
2. `get_num_new_matched_tokens` → connector lookup → `manager.lookup` /
   `commit_hits`. The scheduler gets a hit length, not storage detail.
3. `allocate_slots` → `update_state_after_alloc` → `manager.prepare_load`; the
   adapter builds a load spec of destination block ids.
4. `build_connector_meta` packs load/store jobs and calls
   `manager.on_schedule_end`. After planning spills, the adapter matches
   possible peer destinations against pending store sources, including
   jobs still draining after reset.
5. `handle_preemptions` submits stores that must complete before block reuse
   and fences compute on their completion. Before a peer can start a load,
   the worker waits for overlapping stores and joins the other TP ranks.
   One rank can publish a destination for the whole group. The worker
   then drains previously queued
   `ON_COMPUTE` stores and any remaining background `ON_PREEMPTION` stores
   (whose source KV is already computed). The model-runner hook `pre_forward`
   binds metadata for the connector worker and calls `start_load_kv` when a
   step has sync loads (otherwise after forward). `ON_COMPUTE` stores are
   queued by `prepare_store_kv` for the next step (or drained in
   `start_kv_transfers` if `handle_preemptions` did not run). An async load
   makes the request wait for `finished_recving`; a sync load runs in the same
   step.
6. Completions flow back through the worker metadata, the output aggregator, and
   `update_connector_output` → `manager.on_step_end`; events and stats are
   drained from the connector.

## Prefetch hints

`cpu.*` hint actions are decoded by the CPU tier's `parse_cpu_actions`
(`cpu/hints.py`). For every `cpu.prefetch` action, the connector expresses the
hint as the load it precedes: the keys are the chunks the load path reads for
a load ending at the hinted prefix, named by that same chunk-range rule. A
readable connector hands them to the manager. The tiering manager owns the
hint's job (lookup, all-or-none commit, promotion, close) under a synthetic
request id that no client request can mint; the synthetic context keeps the
carrier's tier restriction, drops its `kv_hints`, and clears its token counts.
The hint's keys are reported through `on_request_keys`, so key-tracking tiers
see them and finalize the whole set when the job closes; each tier sees the hint
through the ordinary `on_new_request` / `on_request_finished` calls. Only the
tiers registered before one whose `on_new_request` raises are finished, and the
error propagates. Duplicate key sets do not open another job. A live request's
admission or a peer claim closes open hints when it needs their capacity. The
manager probes each key once and re-probes only keys still answering RETRY on
each step, counting a re-probe as synchronous progress. A hint whose lookup keeps answering RETRY is dropped after a bounded
wait. `applied` is counted at the tiering hand-over, not where hints are parsed;
a valid hint declined during planning is counted as `ignored`.

## Where does my change go?

- Key derivation or layout → adapter config / `canonical_mapping`.
- When to store → `scheduler/store_triggers`.
- Hit, admission, or eviction policy → manager / `CachePolicy`.
- Moving bytes → `OffloadingWorker`.
- Transport for one tier → `SecondaryTierManager`.
- Scheduling semantics → core; get agreement before touching it.
