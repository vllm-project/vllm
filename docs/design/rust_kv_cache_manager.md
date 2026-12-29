# Rust KV Cache Manager

`RustKVCacheManager` is an opt-in native KV cache metadata engine behind vLLM's
[`KVCacheManager`][vllm.v1.core.kv_cache_manager.KVCacheManager] interface.
It moves block-pool management, multi-group coordination, and prefix-cache
lookup and eviction into a pure-Rust core. The scheduler calls
`create_kv_cache_manager()` once and uses the same scheduling path for both
backends.

!!! note
    **Status: opt-in (`VLLM_USE_RUST_KV_CACHE_MANAGER`).** Defaults to `0`
    (Python `KVCacheManager`). Set to `1` to require Rust, or `auto` to use
    Rust for supported layouts and fall back cleanly to Python otherwise.

For the multi-group KV cache model shared by both implementations, see
[Hybrid KV Cache Manager](hybrid_kv_cache_manager.md) and
[Automatic Prefix Caching](prefix_caching.md).

## Why a Native Backend

KV cache metadata runs on EngineCore's single-threaded CPU scheduling loop on
every step. For long-context prompts, high prefix-cache hit rates, and hybrid
models with multiple attention/state groups, Python metadata overhead (per-block
`KVCacheBlock` objects, free-queue pointer churn, hash-table prefix scans, and
intermediate block-list allocations) becomes a noticeable share of step latency.

## Design philosophy

Keep policy changes easy to review across both implementations. The same
component should make the same decision in each backend. For example, the
coordinator protects local prefix hits across **all** groups before any
group allocates external blocks. Otherwise, an allocation in one group
could recycle a hit that another group is about to use. That ordering
belongs in both coordinators. Each pool can choose its own representation
for the free queue.

Start with what a caller needs to do. A worker needs physical addresses,
a transfer needs to distinguish cached positions from writable ones, and
an in-flight copy needs a guarantee that its endpoints stay allocated.
Each operation has a different lifetime. A Python block object bundles all
three and exposes mutable pool state in the process.

Keep those operations explicit in the manager and its allocation result.
Exercise them with the same request sequences on both backends, including
allocation failure, eviction, copy-on-write and checkpoint release. The
Rust core can then change how it stores blocks without adding Python
objects or per-block calls to the scheduling loop.

## Layered Architecture

```mermaid
flowchart TB
    subgraph Callers["EngineCore Callers (Backend-Agnostic)"]
        Sched["Scheduler / AsyncScheduler"]
        Conn["KV Connectors"]
    end

    subgraph PyLayer["Python Adapter Layer (vllm/v1/core/)"]
        Factory["create_kv_cache_manager() · KVCacheManagerProtocol"]
        Adapter["rust_kv_cache_manager.py<br/>Config compilation · KVCacheBlocks views · Post-hooks"]
    end

    subgraph Binding["Thin PyO3 Binding — vllm-kv-cache-py (vllm._rust_kv_cache)"]
        PyO3["Type conversion · Lazy Request/Hash adapters · Error mapping<br/>KVCacheManagerCore · ManagerConfig · NativeBlockView"]
    end

    subgraph Core["Pure-Rust Core — vllm-kv-cache (no PyO3)"]
        Coord["KVCacheCoordinator & Allocation<br/>Admission · Multi-group reconciliation · Ordered free"]
        Mgrs["Per-Policy SingleTypeManagers<br/>Full (including R-SWA) · SWA · DFlash · SparseSWA<br/>ChunkedLocal · CircularBuffer · CrossAttn · Mamba"]
        Pool["BlockPool & BlockTables<br/>Arena pool · Intrusive LRU queue · Prefix hash index"]
    end

    Sched --> Factory
    Sched --> Conn
    Conn --> Adapter
    Factory --> Adapter
    Adapter --> PyO3
    PyO3 --> Coord
    Coord --> Mgrs
    Coord --> Pool
    Mgrs --> Pool
```

| Layer | Location | Responsibility |
| --- | --- | --- |
| Python adapter | [`rust_kv_cache_manager.py`](../../vllm/v1/core/rust_kv_cache_manager.py) | Compiles `KVCacheConfig` into native layout configs, implements `KVCacheManagerProtocol`, exposes `KVCacheBlocks` wrappers, and flushes Python-side hooks (events and metrics). |
| PyO3 binding | [`rust/src/kv-cache/python/`](../../rust/src/kv-cache/python/src/lib.rs), [`vllm/_rust_kv_cache.pyi`](../../vllm/_rust_kv_cache.pyi) | Thin `cdylib` (`abi3-py310` on GIL builds) exposing only `KVCacheManagerCore`, `ManagerConfig`, and frozen `NativeBlockView`. Contains no policy logic. |
| Pure-Rust core | [`rust/src/kv-cache/src/`](../../rust/src/kv-cache/src/lib.rs) | Self-contained metadata engine (`BlockPool`, `BlockTable`, `KVCacheCoordinator`, `allocation`, and per-policy `managers/`). Builds and tests with plain `cargo test`, without `libpython`. |

## Key Design Principles

### 1. What crosses the manager boundary

A request owns a logical sequence of token positions. Each cache group maps
those positions to physical slots using its own block size and retention
policy. The manager owns that mapping, the prefix index and the lifetimes of
the slots. Only the manager knows when a slot can safely be reused.

The scheduler and connectors use the same queries on both backends. Choose
the smallest result that answers the caller's question.

| Caller | Question | Interface |
| --- | --- | --- |
| Worker handoff | Where does this request read and write KV? | `get_block_ids(packed=True)` on the allocation result |
| Remote load | Which local slots need KV and how many blocks already hit? | `get_unhashed_block_ids_all_groups()` and `get_num_hashed_blocks_per_group()` |
| Offloading and MoRI | Which positions can receive data, including gaps in a sparse group? | `get_unhashed_block_mask()` alongside the group's IDs |
| Forward-anchored sends | How much leading padding does the receiver expect? | `get_num_skipped_blocks()` |
| Residency metrics | Which physical slot changed state? | The block ID in an allocation, access or eviction event |

For example, a group with a cached slot, a null slot and a fresh slot might
have IDs `[7, 0, 12]`. The compact list of unhashed IDs is `[12]`. The
aligned mask is `[False, False, True]`, so the connector can match slot 12 to
the third logical position. For synchronous loads that already have hashes,
the offloading connector uses the token range and skips null slots.

**Reading a block table.** Use `get_block_ids(request_id)` when only the
addresses matter. `get_blocks(request_id)` captures the positions at the
time of the call. Each ID export is independently mutable. Read the
table again after allocation or window movement. Hash queries inspect the
current pool state. Keeping an ID or a query result does not pin the slot,
and a released ID can later refer to different KV.

**Holding a block.** An asynchronous copy can outlive its request. For
deferred frees, copy endpoints and Mamba checkpoints, the scheduler keeps
the returned references in order until the worker fence completes, then
passes them to the same manager's `free_blocks()`. Treat those references as
opaque. Python can retain objects from different pools, where the same ID
can name different slots. Rust can retain IDs directly in its single pool.

When a caller needs more information, add a query to the shared contract and
test the observable result on both backends. Keep Python block objects,
free-list links and native handles inside the implementation. Each backend
owns its event queue and uses `build_block_stored_event()` to format full,
partial and reused blocks.

### 2. Pure Core + Thin Binding, One-Way Calls

The boundary between Python and Rust follows three rules:

- **The core decides; the binding converts**: all admission, eviction, prefix
  lookup, and state-lifecycle decisions live in `vllm-kv-cache`. When the core
  needs caller-owned request fields or block hashes, it reads them through
  pure-Rust traits (`AllocRequest`, `BlockHashSource`) that the PyO3 binding
  implements lazily over Python `Request` objects (borrowing hash bytes without
  copying on lookup). A native Rust caller can implement the same traits
  directly without changing the core.
- **Calls go strictly one way (Python → Rust)**: the core never stores or
  invokes Python callbacks. KV cache events and residency metrics
  are buffered in Rust and flushed by the Python adapter after each call.
- **Coarse calls, deferred materialization, safe semantics**:
    - Prefix hits flow from `get_computed_blocks()` back into
      `allocate_slots()` via an opaque, immutable `NativeBlockView`, avoiding
      eager `list[KVCacheBlock]` or `list[int]` allocations.
    - Worker handoff exports packed integer buffers (`array("i")`), while every
      public `get_block_ids()` call returns fresh independent containers so
      caller mutations cannot corrupt internal state.
    - Core errors map centrally to standard Python exceptions without panicking,
      and caller-side Python exceptions propagate unchanged.

### 3. Block allocation and eviction

The Rust implementation uses two main components:

- A unified `BlockPool` (contiguous arena + intrusive LRU free queue +
  per-group prefix hash index, with atomic batch mutations on error).
- A `KVCacheCoordinator` coordinating multi-group prefix reconciliation and
  two-phase block adoption over independent `SingleTypeManager` policy modules.

Block IDs are local to a pool. Two backends may assign different IDs to
the same logical block. Each must preserve block positions and sharing
across requests, and keep a block alive until its last user releases it.
Eviction order matters when it changes which prefixes survive. For example,
hybrid groups release the tail first so earlier tokens remain reusable
under memory pressure.

### 4. Fail-Closed Backend Selection

`create_kv_cache_manager()` reads `VLLM_USE_RUST_KV_CACHE_MANAGER` to select
the backend.

| Mode | Behavior |
| --- | --- |
| `0` (default) | Always use Python `KVCacheManager` (does not import the Rust adapter). |
| `1` | Require Rust and report an incompatible extension, layout or connector during initialization. |
| `auto` | Use Rust when the extension, layout and connector support it. Otherwise use Python. |

`is_supported()` checks every KV cache group against an explicit allowlist of
natively implemented manager policies (all standard attention, sliding-window,
chunked-local, circular-buffer, cross-attention, and Mamba policies) and
rejects unsupported configurations (such as host-resident / HiSparse groups)
rather than guessing a default.

Connectors should use `bind_kv_cache_manager()` to access the selected manager.
During migration, `requires_gpu_block_pool` treats an override of the deprecated
`bind_gpu_block_pool()` hook as a dependency on the Python pool.
`MultiConnector` checks each child. The built-in LMCache MP connector needs
the pool only when lazy offload is enabled.

If a connector needs the pool, `VLLM_USE_RUST_KV_CACHE_MANAGER=auto` selects
Python and `VLLM_USE_RUST_KV_CACHE_MANAGER=1` raises an error at startup.

## Scheduling Step Flow

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant A as RustKVCacheManager
    participant C as vllm-kv-cache (via PyO3)

    S->>A: get_computed_blocks(request)
    A->>C: Prefix scan (zero-copy hash borrow)
    C-->>A: Frozen NativeBlockView + hit tokens
    A-->>S: KVCacheBlocks wrapper

    S->>A: allocate_slots(request, new_tokens, computed_blocks)
    A->>C: Lazy request read -> admit -> adopt -> allocate -> cache
    C-->>A: Block IDs, native view or allocation failure + buffered events and metrics
    A->>A: Flush Python-side post-hooks
    A-->>S: KVCacheBlocks wrapper

    S->>A: blocks.get_block_ids(packed=True)
    A->>C: Pack u32 block IDs into contiguous bytes
    C-->>A: Packed buffer
    A-->>S: Fresh tuple[array("i"), ...] for worker IPC
```

## Verification

Use the [`make_manager` fixture](../../tests/v1/core/conftest.py) anywhere
under `tests/v1/core/` to run shared behavior tests on both backends.
Use [`make_python_manager`](../../tests/v1/core/kv_cache_test_utils.py) for
Python internals and unsupported layouts such as HiSparse. For unsupported
layouts, also verify that forced Rust rejects the layout and `auto` falls
back to Python.
[`test_rust_kv_cache_manager.py`](../../tests/v1/core/test_rust_kv_cache_manager.py)
checks the manager API, compiled PyO3 signatures, and Rust-specific contracts.

[`test_kv_cache_manager_parity.py`](../../tests/v1/core/test_kv_cache_manager_parity.py)
replays the same seeded operations on both managers and on synchronous and
asynchronous schedulers. Some traces pass the same physical IDs back to
both managers for pinning and eviction. Their exact ID checks help locate
the first divergence while the allocators follow the same policy. An ID
difference alone does not establish a behavioral regression.

The eviction check compares the hashes and token counts that would be
evicted at each position, including uncached slots. Secondary hash aliases
can appear in any order. Within one `evict_uncomputed_blocks` call, removals
in the same group can also appear in any order. The tests preserve group
order and count every removal, including duplicates.

Run `cargo test -p vllm-kv-cache` in the Rust workspace for core invariants.
The [public-API microbenchmark](../../benchmarks/benchmark_kv_cache_manager.py)
compares metadata latency across single-group and hybrid layouts.
