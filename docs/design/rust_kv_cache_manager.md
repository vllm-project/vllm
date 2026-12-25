# Rust KV Cache Manager

This document describes the architecture, Python/Rust boundary, core data
structures, and parity guarantees of `RustKVCacheManager`, a self-contained
native KV cache metadata engine implementing the
[`KVCacheManager`][vllm.v1.core.kv_cache_manager.KVCacheManager] contract.

!!! note
    **Status: opt-in (`VLLM_USE_RUST_KV_CACHE_MANAGER`).** Defaults to `0`
    (Python `KVCacheManager`). Set to `1` to require the Rust backend or `auto`
    to use Rust on supported layouts and fall back cleanly to Python otherwise.

For the underlying multi-group page-sizing and prefix-caching model shared by
both implementations, see [Hybrid KV Cache Manager](hybrid_kv_cache_manager.md)
and [Automatic Prefix Caching](prefix_caching.md).

## Motivation and Goals

In vLLM V1, every scheduling step runs on the single-threaded EngineCore CPU
loop. For long-context prompts, high prefix-cache hit rates, and hybrid models
combining multiple attention/state groups (for example Full Attention, Sliding
Window, Mamba, CircularBuffer, and speculative lookahead), Python metadata
management becomes a measurable share of step time:

- **Per-block Python object churn**: the Python `BlockPool` holds a
  `KVCacheBlock` object per physical slot, mutating doubly-linked free-queue
  pointers and refcounts through Python attribute access.
- **Prefix lookup and caching loops**: multi-group prefix scans and hash
  registration traverse thousands of blocks per request through Python dicts and
  `BlockHashWithGroupId` wrappers.
- **Block table materialization**: passing `KVCacheBlocks` between
  `get_computed_blocks()`, `allocate_slots()`, and `SchedulerOutput` allocates
  intermediate `list[KVCacheBlock]` and `list[int]` containers even when the
  worker handoff only needs packed integer block IDs.

`RustKVCacheManager` targets four goals:

1. **Exact behavioral parity**: match Python `KVCacheManager` on every
   observable effect — block allocation, free-queue/LRU eviction order, prefix
   reconciliation, refcounts, CoW copies, Mamba checkpoints/TIPS/boundary
   offloads, KV cache events, and residency metrics.
2. **Strict `KVCacheManager` boundary with minimal Python core diff**:
   `Scheduler`, `AsyncScheduler`, workers, and KV connectors stay
   backend-agnostic; `vllm/v1/core/kv_cache_manager.py` remains unmodified and
   `vllm/v1/core/sched/scheduler.py` only selects the manager factory.
3. **Pure-Rust core reusable without Python**: `vllm-kv-cache` has zero PyO3
   dependency and tests with plain `cargo test`, so a future Rust scheduler or
   engine core can embed it directly.
4. **Fail-closed safety**: unsupported layouts (such as host-resident /
   HiSparse) are rejected explicitly in `is_supported()` and fall back cleanly
   in `auto` mode; internal inconsistencies return structured errors instead of
   panicking (workspace builds use `panic = "abort"`).

## Architecture and Layering

```mermaid
flowchart TB
    subgraph Callers["EngineCore Callers (Backend-Agnostic)"]
        Sched["Scheduler / AsyncScheduler"]
        Conn["KV Connectors"]
    end

    subgraph PyAdapter["Python Adapter (vllm/v1/core/)"]
        Factory["create_kv_cache_manager() + KVCacheManagerProtocol"]
        Adapter["rust_kv_cache_manager.py<br/>RustKVCacheManager, KVCacheBlockIds,<br/>_NativeKVCacheBlocks, _LiveRequestKVCacheBlocks"]
        Proxy["rust_kv_cache_proxy.py (legacy compat)<br/>_BlockPoolFacade, _CoordinatorFacade,<br/>_GroupDescriptor, _NativeKVCacheBlock"]
    end

    subgraph Binding["PyO3 Binding — vllm-kv-cache-py (vllm._rust_kv_cache)"]
        CorePy["KVCacheManagerCore · ManagerConfig · NativeBlockView<br/>PyRequestReader · PyBlockHashes · Error mapping"]
    end

    subgraph RustCore["Pure-Rust Core — vllm-kv-cache (no PyO3)"]
        Alloc["allocation.rs<br/>AllocRequest trait · allocate_slots()"]
        Coord["coordinator.rs<br/>KVCacheCoordinator · LookupGroup · multi-group free"]
        Mgrs["managers/<br/>SingleTypeManager · PrefixCacheManager · SkipEvictionManager<br/>FullAttention · Rswa · SlidingWindow · DFlash · SparseSWA<br/>ChunkedLocal · CircularBuffer · CrossAttention · Mamba"]
        Table["block_table.rs<br/>BlockTable (first_live) · ReqIdInterner (generation) · BlockHashSource"]
        Pool["block_pool.rs<br/>Arena BlockPool · intrusive LRU queue · cached_head<br/>primary & secondary hashes · unmaterialized · atomic ops"]
    end

    Sched --> Factory
    Conn --> Factory
    Factory --> Adapter
    Adapter -. "legacy pool/coordinator access" .-> Proxy
    Adapter --> CorePy
    Proxy --> CorePy
    CorePy --> Alloc
    CorePy --> Coord
    Alloc --> Coord
    Coord --> Mgrs
    Coord --> Table
    Coord --> Pool
    Mgrs --> Table
    Mgrs --> Pool
```

### Module Mapping

Keeping a 1:1 structural correspondence with Python during the dual-implementation
phase makes policy updates and differential debugging straightforward:

| Layer | Python reference | Rust implementation |
| --- | --- | --- |
| Factory & contract | [`kv_cache_manager.py`](../../vllm/v1/core/kv_cache_manager.py) | [`rust_kv_cache_manager.py`](../../vllm/v1/core/rust_kv_cache_manager.py), [`vllm/_rust_kv_cache.pyi`](../../vllm/_rust_kv_cache.pyi) |
| Legacy proxy compat | Direct `.block_pool` / `.coordinator` | [`rust_kv_cache_proxy.py`](../../vllm/v1/core/rust_kv_cache_proxy.py) |
| PyO3 binding | — | [`rust/src/kv-cache/python/src/`](../../rust/src/kv-cache/python/src/manager_core.rs) (`vllm-kv-cache-py`) |
| Request admission | `KVCacheManager.allocate_slots` | [`rust/src/kv-cache/src/allocation.rs`](../../rust/src/kv-cache/src/allocation.rs) |
| Multi-group coord | [`kv_cache_coordinator.py`](../../vllm/v1/core/kv_cache_coordinator.py) | [`rust/src/kv-cache/src/coordinator.rs`](../../rust/src/kv-cache/src/coordinator.rs) |
| Per-policy managers | [`single_type_kv_cache_manager.py`](../../vllm/v1/core/single_type_kv_cache_manager.py) | [`rust/src/kv-cache/src/managers/`](../../rust/src/kv-cache/src/managers/mod.rs) |
| Physical block pool | [`block_pool.py`](../../vllm/v1/core/block_pool.py) | [`rust/src/kv-cache/src/block_pool.rs`](../../rust/src/kv-cache/src/block_pool.rs) |
| Block tables & IDs | `list[KVCacheBlock]` / `str` req IDs | [`rust/src/kv-cache/src/block_table.rs`](../../rust/src/kv-cache/src/block_table.rs) |
| Errors | Python exceptions | [`rust/src/kv-cache/src/error.rs`](../../rust/src/kv-cache/src/error.rs) + [`python/src/error.rs`](../../rust/src/kv-cache/python/src/error.rs) |

### Build Packaging

[`tools/build_rust.py`](../../tools/build_rust.py) registers
`vllm._rust_kv_cache` as a `setuptools-rust` PyO3 extension built alongside
`vllm-rs` in wheels and all Docker build stages (`Dockerfile`, `Dockerfile.cpu`,
`Dockerfile.rocm`, `Dockerfile.xpu`). On GIL-enabled builds it compiles with
`pyo3/abi3-py310` so one `.abi3.so` works across Python 3.10–3.14; on
free-threaded Python (`Py_GIL_DISABLED`) it builds without the limited ABI.

## Core Data Structures and Invariants

### Arena `BlockPool` and Intrusive Free Queue

[`BlockPool`](../../rust/src/kv-cache/src/block_pool.rs) stores all physical
blocks in a contiguous `Vec<BlockState>` indexed by `block_id: u32` (slot `0`
is the reserved null block; usable blocks are `1..num_blocks`).

- **Intrusive doubly-linked LRU queue**: each `BlockState` holds
  `previous_free: Option<u32>`, `next_free: Option<u32>`, and
  `in_free_queue: bool`, giving `O(1)` push, pop, remove, and splice with zero
  heap allocations.
- **`cached_head` partition**: mirrors Python's `FreeKVCacheBlockQueue`
  separation between uncached free blocks (prepended at `free_head`, reused
  first) and cached free blocks (appended at `free_tail`, evicted in LRU order
  starting from `cached_head`). Deprioritization moves blocks ahead of
  `cached_head` so they are evicted before normal cached entries.
- **Primary and secondary hash indexes**: `cached_blocks` is a
  `Vec<FxHashMap<Box<[u8]>, Vec<u32>>>` indexed by `group_id`; each `BlockState`
  owns its primary `CacheKey` and `block_hash_num_tokens`, while
  `secondary_cache_keys` tracks fine-grained / partial Mamba hashes bound to
  the same physical block. A per-block `hash_clear_epoch` lets Mamba detect
  stale partial-tail caches without keeping extra reverse maps.
- **Unmaterialized block tracking**: `unmaterialized_block_ids` records blocks
  populated by the current step (CoW targets or in-flight writes) so same-step
  hits requiring CoW are rejected before forward completion, matching Python's
  unmaterialized-block protection.
- **Atomic batch mutations and rollback**: `allocate_into`, `touch`, `release`,
  `unpin`, `deprioritize`, and `evict` validate block IDs (or roll back
  refcounts on mid-batch errors) so an invalid or duplicate ID never leaks
  blocks or leaves the free queue corrupted. Likewise,
  `drop_stored_events_since()` rolls back uncommitted `FullStored` /
  `PartialStored` events if reading a request's block hashes fails mid-caching.

### Compact Request Interning and Live-View Generations

[`ReqIdInterner`](../../rust/src/kv-cache/src/block_table.rs) interns each
active string `request_id` once at the coordinator boundary into a `Copy`
`ReqId(u32)` recycled on `free()`. Per-policy managers key their state by
`ReqId`, avoiding `String` clones and hashing across every KV cache group.

Interning also assigns every request admission a strictly increasing
`generation: u64`. When a caller retains a `KVCacheBlocks` object from
`get_blocks(request_id)`, `RustKVCacheManager` returns a
`_LiveRequestKVCacheBlocks` bound to `(request_id, generation)`:

- While the request is alive, subsequent `allocate_slots()` or SWA evictions
  are immediately visible through the retained view (matching Python's live
  reference to `req_to_blocks[request_id]`), tracked via a monotonic
  `block_table_version`.
- Once the request is freed — even if a later request reuses the exact same
  `request_id` string — generation mismatch causes the old view to report empty
  blocks instead of aliasing the new request's block table.

### `BlockTable` and the `first_live` Cursor

Sliding-window, sparse-SWA, chunked-local, and Mamba requests frequently hold
long prefixes of skipped null blocks (`[0, 0, ..., 0, 42]`).
[`BlockTable`](../../rust/src/kv-cache/src/block_table.rs) keeps the full
logical `Vec<u32>` so logical block indices, connector block layouts, and Mamba
speculative-block relocation remain identical to Python, while maintaining a
`first_live: usize` invariant:

- `blocks[..first_live]` contains only `0` (null blocks).
- `first_live == blocks.len()` or `blocks[first_live] != 0`.

Hot operations (`touch`, `count_evictable`, `live_slice`) iterate only over
`blocks[first_live..]`, turning `O(seq_len)` scans into `O(live_blocks)` without
altering logical semantics.

### Coordinator Policies, Step Outputs, and Free Ordering

[`KVCacheCoordinator`](../../rust/src/kv-cache/src/coordinator.rs) owns the
single `BlockPool` and a `Vec<Box<dyn SingleTypeManager>>`. Shared policy
capabilities live in focused sub-traits (`PrefixCacheManager`,
`SkipEvictionManager`), while Mamba-specific hooks (checkpoint publication,
TIPS, partial-tail offloads) stay directly on `MambaManager`.

- **Lookup partitioning**: `_compile_native_layout()` reuses Python's
  `prefix_lookup_groups()` and passes explicit `lookup_group_ids` to Rust so
  groups with incompatible lookup policies (e.g., two SWA groups differing only
  in `same_step_hits` or `extra_retained_tokens`) never share a lookup bucket.
- **Per-group step outputs**: `StepOutputs` stores separate per-group queues
  (`new_attention_block_ids`, `pending_cow_copies`,
  `pending_boundary_state_offloads`) and drains them in group order without
  needing a sort pass.
- **Exact `BlockPool` mutation ordering**:
    - On `free()`, the coordinator runs `cache_blocks_on_free()` followed by
      releasing blocks per group, matching Python's exact free-queue order even
      during same-step preemption when an undrained Mamba prefill checkpoint is
      rolled back.
    - When prefix caching is enabled on multi-group hybrid models, freed blocks
      are released tail-first interleaved by descending token end so cache
      eviction preserves aligned hybrid prefixes across groups.
    - `evict_uncomputed_blocks()` evicts per group in group order so
      `BlockRemoved` event streams match Python.

## Python ↔ Rust Boundary Design

The binding follows a strict **pure core + thin binding** split: decision logic
lives in `vllm-kv-cache`; `vllm-kv-cache-py` only extracts arguments, converts
types, maps errors, and packages results. Calls go strictly one way (Python →
Rust).

```mermaid
sequenceDiagram
    participant S as Scheduler (Python)
    participant A as RustKVCacheManager (Python)
    participant B as vllm._rust_kv_cache (PyO3)
    participant C as KVCacheCoordinator (Rust)

    S->>A: get_computed_blocks(request)
    A->>B: find_longest_cache_hit(request.block_hashes, ...)
    B->>C: Prefix scan via PyBlockHashes (&[u8] borrow)
    C-->>B: Vec<BlockTable>, hit_tokens, shared_boundary
    B-->>A: frozen NativeBlockView (no list/PyInt alloc)
    A-->>S: _NativeKVCacheBlocks

    S->>A: allocate_slots(request, num_new_tokens, new_computed_blocks)
    A->>B: allocate_slots(request, NativeBlockView, args)
    B->>C: Lazy PyRequestReader reads only needed attrs
    C->>C: Admission check -> skip evict -> adopt -> alloc -> cache
    C-->>B: AllocOutcome (DoesNotFit | NoNewBlocks | NewBlocks)
    B-->>A: NativeBlockView (or None / empty)
    A->>A: Flush metrics, raw KV events, triggered reuse watchers
    A-->>S: _NativeKVCacheBlocks

    S->>A: blocks.get_block_ids(packed=True)
    A->>B: NativeBlockView.to_packed_bytes()
    B-->>A: contiguous PyBytes + group lengths
    A-->>S: fresh tuple[array('i'), ...] for NewRequestData
```

Key boundary choices:

- **Lazy request reading (`AllocRequest` + `PyRequestReader`)**:
  `allocation.rs` defines the pure-Rust `AllocRequest` trait; `PyRequestReader`
  reads `request_id` and `num_computed_tokens` unconditionally and defers
  `num_prompt_tokens`, `num_in_flight_tokens`, `num_tokens`, `block_hashes`,
  and `shared_prefix_boundary` via `OnceCell` until a configured policy
  actually requests them. Steady-state decode steps skip prompt and hash reads.
- **Zero-copy prefix hash scanning (`BlockHashSource` + `PyBlockHashes`)**:
  casts `request.block_hashes` to `PyList` once per call and borrows `&[u8]`
  directly from each `PyBytes` element during hash-table probes, allocating a
  `Box<[u8]>` only when inserting a new cached block.
- **Deferred block materialization with mutation isolation**:
    - `get_computed_blocks()` and `allocate_slots()` return
      `_NativeKVCacheBlocks` wrapping an immutable `#[pyclass(frozen)]`
      `NativeBlockView`. Passing it back into `allocate_slots()` avoids
      round-tripping Python lists.
    - Calling `get_block_ids(packed=True)` packs `u32` block IDs into one
      contiguous `PyBytes` buffer unpacked into `array("i")` slices (zero
      per-block `PyInt` allocations); `get_block_ids(packed=False)` constructs
      fresh `list[int]` copies. Every call returns independent mutable
      containers, preventing downstream callers (such as KV connectors calling
      `.extend()`) from corrupting cached views or making packed and unpacked
      views disagree.
    - Connector unhashed/hashed queries (`get_unhashed_block_ids`,
      `get_unhashed_block_ids_all_groups`, `get_num_hashed_blocks_per_group`)
      filter directly in Rust over `NativeBlockView` or live request tables.
- **One-way post-hooks**: Rust never holds Python callbacks. Metrics
  (`(op_code, block_id)`), raw KV events (`FullStored`, `PartialStored`,
  `Removed`, `AllCleared`), and triggered reuse-watcher block IDs (ordered by
  monotonic watcher insertion sequence on reset) are buffered in Rust and
  flushed by the Python adapter immediately after the native call returns.
- **Pointer-sized error mapping**: `KVCacheError` is boxed to one pointer width
  (`size_of::<KVCacheError>() == size_of::<usize>()`) and mapped centrally in
  [`rust/src/kv-cache/python/src/error.rs`](../../rust/src/kv-cache/python/src/error.rs)
  (`InvalidConfig` / `InvalidArgument` / `BlockIdOutOfRange` / `NoFreeBlocks` →
  `ValueError`, `UnknownRequest` → `KeyError`, `Invariant` → `AssertionError`,
  `RequestSource(PyErr)` → re-raised unchanged with original type and
  traceback).
- **GIL policy**: per-request calls take microseconds and read Python request
  attributes / hash sequences on demand, so the binding intentionally keeps the
  GIL rather than paying millisecond-scale re-acquisition stalls behind busy
  Python threads.

## Supported Policies, Selection, and Compatibility

### Supported Policy Coverage

`RustKVCacheManager.is_supported(kv_cache_config)` checks every KV cache group
against `_SUPPORTED_MANAGER_CLASSES` and rejects `host_resident=True` (such as
HiSparse) or unknown manager classes rather than falling through to a default:

| Python `SingleTypeKVCacheManager` | Rust `ManagerConfig` variant |
| --- | --- |
| `FullAttentionManager` | `FullAttention` |
| `SinkFullAttentionManager` | `FullAttention` (validated `sink_len` alignment + admission cap) |
| `RSWAManager` | `Rswa` |
| `SlidingWindowManager` | `SlidingWindow` (supports `extra_retained_tokens`, `same_step_hits`) |
| `DFlashSlidingWindowManager` | `DFlashSlidingWindow` |
| `SparseSlidingWindowManager` | `SparseSlidingWindow` |
| `ChunkedLocalAttentionManager` | `ChunkedLocal` |
| `CircularBufferManager` | `CircularBuffer` |
| `CrossAttentionManager` | `CrossAttention` |
| `MambaManager` | `Mamba` (partial hits, CoW, checkpoints, TIPS, shared prefix checkpoints, boundary offloads) |

### Backend Selection (`VLLM_USE_RUST_KV_CACHE_MANAGER`)

In [`vllm/v1/core/sched/scheduler.py`](../../vllm/v1/core/sched/scheduler.py),
when `VLLM_USE_RUST_KV_CACHE_MANAGER` is `False` (`0`, the default), `Scheduler`
instantiates Python `KVCacheManager` directly without importing the Rust
adapter. Otherwise it calls `create_kv_cache_manager()`:

| Value | Behavior |
| --- | --- |
| `0` (default) | Always use Python `KVCacheManager`. |
| `1` | Force `RustKVCacheManager`; raise `ImportError` / `ValueError` if extension or layout is unsupported. |
| `auto` | Use `RustKVCacheManager` when `is_supported()` is `True`; log once and fall back to Python `KVCacheManager` otherwise. |

Static API conformance between Python `KVCacheManager` and `RustKVCacheManager`
is checked via `KVCacheManagerProtocol` under `ty`.

### Legacy Compatibility Layer (`rust_kv_cache_proxy.py`)

New callers must use top-level methods on `KVCacheManager` (including connector
APIs such as `get_cached_block_id`, `is_block_unmaterialized`,
`get_block_hash_info`, `iter_free_block_hashes`, and `deprioritize_block_ids`).

A few remaining callers and tests still reach through
`kv_cache_manager.block_pool` or `kv_cache_manager.coordinator` (for example
`LMCacheMPConnector`'s `bind_block_pool`, legacy `bind_gpu_block_pool`, and
`ForwardAnchoredSends.arm`'s `coordinator.single_type_managers`). All legacy
facades (`_BlockPoolFacade`, `_CoordinatorFacade`, `_GroupDescriptor`,
`_NativeKVCacheBlock`, `_LazyBlockList`) are isolated in
[`vllm/v1/core/rust_kv_cache_proxy.py`](../../vllm/v1/core/rust_kv_cache_proxy.py)
so the core adapter stays focused and the compatibility module can be deleted
once those callers migrate to top-level `KVCacheManager` methods.

## Verification and Benchmarking

### Rust Core Unit Tests

Plain Cargo tests verify pure-Rust invariants without linking `libpython`:

```bash
cargo test --manifest-path rust/Cargo.toml -p vllm-kv-cache
```

These cover randomized `BlockTable.first_live` invariants, atomic `release` /
`unpin` error rollback, `drop_stored_events_since` rollback, reuse-watcher
insertion-order firing on reset, `deprioritize` filtering, and lazy
`AllocRequest` reads during decode and delayed caching.

### Python Parity and Differential Fuzzing

[`tests/v1/core/test_rust_kv_cache_manager.py`](../../tests/v1/core/test_rust_kv_cache_manager.py)
imports `vllm._rust_kv_cache` directly (failing immediately if the extension
fails to load) and validates:

- **Existing suite compatibility**: runs the existing `test_prefix_caching.py`
  tests against `RustKVCacheManager`.
- **Policy & feature parity**: side-by-side comparisons against Python
  `KVCacheManager` across all 10 supported policies, hybrid model layouts
  (Qwen, DeepSeek-V4 DSpark, DeepSeek-V4.1-Flash, Gemma/SWA, Llama 4), DCP, KV
  events, connector helpers, `ForwardAnchoredSends`, admission caps, live view
  generation invalidation, and mutation isolation.
- **Lockstep differential fuzzing** (`@pytest.mark.cpu_test`): drives Python
  and Rust managers — and full `Scheduler` / `AsyncScheduler` instances — in
  lockstep over randomized multi-request workloads (chunked prefill, decode,
  same-step preemption before draining checkpoints/CoW copies, resets, and
  request-ID reuse) and asserts exact equality on the entire free queue, block
  tables, CoW copies, checkpoints, boundary offloads, and stats.

### Microbenchmark

[`benchmarks/benchmark_kv_cache_manager.py`](../../benchmarks/benchmark_kv_cache_manager.py)
measures public-API CPU latency (`get_computed_blocks`, `allocate_slots`,
`free`) across `full`, `hybrid-swa`, `hybrid-mamba`, `hybrid-all`,
`deepseek-v4`, and `deepseek-v4.1-flash` layouts outside request setup and
hashing:

```bash
python benchmarks/benchmark_kv_cache_manager.py \
    --manager-backends python rust \
    --assert-rust-faster
```

## Future Work

- **Retire `rust_kv_cache_proxy.py`**: migrate remaining `block_pool` /
  `coordinator` reach-through callers (such as `LMCacheMPConnector` and
  `ForwardAnchoredSends`) onto top-level `KVCacheManager` methods and remove
  the proxy module.
- **Rollout to default**: validate end-to-end serving workloads under
  `VLLM_USE_RUST_KV_CACHE_MANAGER=auto` before considering enabling by default.
- **Native Rust scheduler integration**: embed `vllm-kv-cache` directly from a
  Rust scheduler / engine core by implementing `AllocRequest` and
  `BlockHashSource` over native Rust request structures, eliminating the PyO3
  hop completely.
- **Internal core optimizations**: follow-up optimizations (such as enum
  dispatch over `SingleTypeManager` or contiguous request-indexed storage
  replacing per-manager `FxHashMap<ReqId, _>`) can be evaluated independently
  against the differential fuzz suite and microbenchmark once the initial
  backend lands.
