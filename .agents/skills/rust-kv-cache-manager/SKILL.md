---
name: rust-kv-cache-manager
description: "Keep Python and Rust KV cache behavior in sync. Use when changing allocation, prefix caching, eviction, BlockPool, cache policies, Scheduler KV cache calls, or either KVCacheManager backend."
---

# Rust KV Cache Manager

`RustKVCacheManager` is a self-contained native backend behind the
`KVCacheManager` contract. Keep the boundary strict so both Python and Rust
implementations stay interchangeable without leaking internals.
For how the Rust crates and the PyO3 binding divide the work, see the
[`rust-python-boundary`](../rust-python-boundary/SKILL.md) skill.

## Strict `KVCacheManager` Boundary

- **All calls go through `KVCacheManager`.** `Scheduler`, KV connectors, and
  other callers must invoke top-level methods on `KVCacheManager`, never reach
  into `kv_cache_manager.coordinator.*`, `kv_cache_manager.block_pool.*`
  internals, or `single_type_managers[i].*`.
- **Self-contained, no leaked abstractions.** Do not expose internal
  abstractions (`KVCacheCoordinator`, `BlockPool`, `SingleTypeKVCacheManager`,
  or Rust handles like `NativeBlockView`) across the `KVCacheManager` boundary.
- **Extend the top-level API, not proxies.** When `Scheduler` or a connector
  needs a new operation (e.g. checkpoint publication, transfer tracking,
  eviction), add a top-level method on `KVCacheManager` and implement it on
  `RustKVCacheManager` instead of adding proxy reach-throughs or `isinstance`
  checks.
- **No backend-specific types in callers.** Keep `Scheduler`,
  `SchedulerOutput`, workers, and connectors completely agnostic to the
  backend. Return standard `KVCacheBlocks` semantics: fresh independent
  `list[int]` / `array("i")` from `get_block_ids(..., packed=...)` and snapshots
  of block positions with live block metadata from `get_blocks()`.

```python
# Good: top-level contract on KVCacheManager (implemented by both Python and Rust)
self.kv_cache_manager.evict_uncomputed_blocks(req_id, num_computed_tokens)

# Bad: reaching through internal abstractions
self.kv_cache_manager.coordinator.cache_checkpoints(req, start)
self._kv_transfer_req_ids = self.kv_cache_manager.block_pool.kv_transfer_req_ids
```

## Changing behavior in either backend

1. Identify what a caller can observe. Internal refactors with unchanged
   behavior need no matching rewrite. When a supported policy gains an
   option, exercise its non-default value even if the manager API is unchanged.
2. In `tests/v1/core/`, use the `make_manager` fixture for shared behavior.
   Run both pytest IDs (`python` and `rust`). Use `make_python_manager` for
   Python internals and unsupported layouts such as HiSparse. Never add a
   compatibility proxy just to run a Python implementation test on Rust.
3. For a new shared API, update both managers and `KVCacheManagerProtocol`.
4. For unsupported configurations, update `unsupported_reason()` and verify
   forced Rust rejects them while `auto` falls back to Python.
5. Run the affected manager and scheduler differential tests. For step-level
   changes, include same-step preemption before draining checkpoints and
   CoW copies. Replay failures by pytest node ID (including seed) and use the
   recent operations in the failure report to reduce them to a regression.

### Comparing results

Assert the expected outcome independently on each backend. Physical block
IDs are local to a pool. Check which positions share a block, when it can
be reused, and which prefix survives eviction. A lockstep test that feeds
the same IDs back to both pools assumes matching allocation order. If that
changes, replay the operation using each pool's own IDs.

Keep order when it affects block positions or event replay. For unordered
data such as secondary hash aliases, compare contents including duplicates.
Normalize only the operation and field with unspecified order. For example,
`evict_uncomputed_blocks` evicts a set per group. Compare the group sequence
and event counts within that call. Sorting the entire event stream could
hide a removal that crossed a store.

## Build and Verify

Rebuild the `abi3` extension after any change under `rust/src/kv-cache/`:

```bash
cargo fmt --manifest-path rust/Cargo.toml -p vllm-kv-cache -p vllm-kv-cache-py
cargo test --manifest-path rust/Cargo.toml -p vllm-kv-cache
cargo clippy --manifest-path rust/Cargo.toml -p vllm-kv-cache -p vllm-kv-cache-py \
  --features pyo3/abi3-py310 --all-targets -- -D warnings
cargo build --release --manifest-path rust/Cargo.toml -p vllm-kv-cache-py \
  --features pyo3/abi3-py310
cp rust/target/release/lib_rust_kv_cache.so vllm/_rust_kv_cache.abi3.so
```

Run the parity and differential fuzz suite:

```bash
.venv/bin/python -m pytest -x tests/v1/core/test_prefix_caching.py \
  tests/v1/core/test_kv_cache_manager_parity.py \
  tests/v1/core/test_rust_kv_cache_manager.py
```
