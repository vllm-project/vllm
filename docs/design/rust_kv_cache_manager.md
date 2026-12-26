# Rust KV Cache Manager

`RustKVCacheManager` is an opt-in native KV cache metadata engine behind vLLM's
[`KVCacheManager`][vllm.v1.core.kv_cache_manager.KVCacheManager] interface.
It moves block-pool management, multi-group coordination, and prefix-cache
lookup/eviction into a pure-Rust core while keeping `Scheduler`, workers, and
KV connectors completely backend-agnostic.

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

The design is guided by four architectural goals:

1. **Drop-in behavioral parity**: preserve the semantics of allocation,
   eviction policy, prefix lookup, refcounts, CoW copies, Mamba
   state lifecycle, KV events, and metrics.
2. **Strict `KVCacheManager` boundary**: callers only invoke top-level
   `KVCacheManager` methods; `kv_cache_manager.py` stays unmodified and
   `scheduler.py` only selects the manager factory.
3. **Pure-Rust core**: all policy and metadata logic lives in a Python-free
   crate so a future Rust scheduler or engine core can embed it directly.
4. **Fail-closed rollout**: unsupported layouts fall back cleanly in `auto`
   mode, and errors are returned cleanly across the boundary rather than
   panicking.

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
        Proxy["rust_kv_cache_proxy.py (temporary legacy compat)<br/>BlockPool / Coordinator / Block read-only facades"]
    end

    subgraph Binding["Thin PyO3 Binding — vllm-kv-cache-py (vllm._rust_kv_cache)"]
        PyO3["Type conversion · Lazy Request/Hash adapters · Error mapping<br/>KVCacheManagerCore · ManagerConfig · NativeBlockView"]
    end

    subgraph Core["Pure-Rust Core — vllm-kv-cache (no PyO3)"]
        Coord["KVCacheCoordinator & Allocation<br/>Admission · Multi-group reconciliation · Ordered free"]
        Mgrs["Per-Policy SingleTypeManagers<br/>Full · SWA · DFlash · SparseSWA · RSWA<br/>ChunkedLocal · CircularBuffer · CrossAttn · Mamba"]
        Pool["BlockPool & BlockTables<br/>Arena pool · Intrusive LRU queue · Prefix hash index"]
    end

    Sched --> Factory
    Conn --> Factory
    Factory --> Adapter
    Adapter -. "legacy reach-throughs only" .-> Proxy
    Adapter --> PyO3
    Proxy --> PyO3
    PyO3 --> Coord
    Coord --> Mgrs
    Coord --> Pool
    Mgrs --> Pool
```

| Layer | Location | Responsibility |
| --- | --- | --- |
| Python adapter | [`rust_kv_cache_manager.py`](../../vllm/v1/core/rust_kv_cache_manager.py) | Compiles `KVCacheConfig` into native layout configs, implements `KVCacheManagerProtocol`, exposes `KVCacheBlocks` wrappers, and flushes Python-side hooks (events, metrics, reuse watchers). |
| Legacy proxy | [`rust_kv_cache_proxy.py`](../../vllm/v1/core/rust_kv_cache_proxy.py) | Isolates `.block_pool` / `.coordinator` / `KVCacheBlock` compatibility views for unmodified tests and external connectors that have not yet migrated to top-level `KVCacheManager` APIs. |
| PyO3 binding | [`rust/src/kv-cache/python/`](../../rust/src/kv-cache/python/src/lib.rs), [`vllm/_rust_kv_cache.pyi`](../../vllm/_rust_kv_cache.pyi) | Thin `cdylib` (`abi3-py310` on GIL builds) exposing only `KVCacheManagerCore`, `ManagerConfig`, and frozen `NativeBlockView`. Contains no policy logic. |
| Pure-Rust core | [`rust/src/kv-cache/src/`](../../rust/src/kv-cache/src/lib.rs) | Self-contained metadata engine (`BlockPool`, `BlockTable`, `KVCacheCoordinator`, `allocation`, and per-policy `managers/`). Builds and tests with plain `cargo test`, without `libpython`. |

## Key Design Principles

### 1. Strict `KVCacheManager` Boundary

Both backends sit behind the same top-level `KVCacheManager` contract
(statically verified via `KVCacheManagerProtocol`):

- Callers interact only with `KVCacheManager` methods and standard
  `KVCacheBlocks` results, never with internal `BlockPool`,
  `KVCacheCoordinator`, `SingleTypeManager`, or Rust handles.
- When the scheduler or a connector needs a new capability, it is added as a
  top-level `KVCacheManager` method rather than a reach-through proxy.
- Legacy `.block_pool` / `.coordinator` facades live in a separate
  `rust_kv_cache_proxy.py` module so they stay out of the main adapter and can
  be deleted once remaining external connectors finish migrating.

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
  invokes Python callbacks. KV cache events, residency metrics, and reuse
  watcher notifications are buffered as compact data in Rust and flushed by the
  Python adapter after each call returns.
- **Coarse calls, deferred materialization, safe semantics**:
    - Prefix hits flow from `get_computed_blocks()` back into
      `allocate_slots()` via an opaque, immutable `NativeBlockView`, avoiding
      eager `list[KVCacheBlock]` or `list[int]` allocations.
    - Worker handoff exports packed integer buffers (`array("i")`), while every
      public `get_block_ids()` call returns fresh independent containers so
      caller mutations cannot corrupt internal state.
    - `get_blocks()` returns a live view bound to the request's admission
      lifetime, preserving Python's live-view semantics while remaining safe
      across request-ID reuse.
    - Core errors map centrally to standard Python exceptions without panicking,
      and caller-side Python exceptions propagate unchanged.

### 3. Block allocation and eviction

The Rust implementation uses two main components:

- A unified `BlockPool` (contiguous arena + intrusive LRU free queue +
  per-group prefix hash index, with atomic batch mutations on error).
- A `KVCacheCoordinator` coordinating multi-group prefix reconciliation and
  two-phase block adoption over independent `SingleTypeManager` policy modules
  (with capability sub-traits for prefix caching and skip eviction).

Block IDs are local to a pool. Two backends may assign different IDs to
the same logical block. Each must preserve block positions and sharing
across requests, and keep a block alive until its last user releases it.
Eviction order matters when it changes which prefixes survive. For example,
hybrid groups release the tail first so earlier tokens remain reusable
under memory pressure.

### 4. Fail-Closed Backend Selection

`Scheduler` selects the backend from `VLLM_USE_RUST_KV_CACHE_MANAGER`:

| Mode | Behavior |
| --- | --- |
| `0` (default) | Always use Python `KVCacheManager` (does not import the Rust adapter). |
| `1` | Force `RustKVCacheManager`; fail immediately if the extension or layout is unsupported. |
| `auto` | Use `RustKVCacheManager` when `is_supported()` passes; log once and fall back to Python otherwise. |

`is_supported()` checks every KV cache group against an explicit allowlist of
natively implemented manager policies (all standard attention, sliding-window,
chunked-local, circular-buffer, cross-attention, and Mamba policies) and
rejects unsupported configurations (such as host-resident / HiSparse groups)
rather than guessing a default.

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
    C-->>A: NativeBlockView (or None) + buffered events/metrics/reuse IDs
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
