---
name: rust-kv-cache-manager
description: "Boundary rules and development workflow for `RustKVCacheManager` (`rust/src/kv-cache/` and `vllm/v1/core/rust_kv_cache_manager.py`). Use when changing `KVCacheManager`, `Scheduler` KV cache calls, `KVCacheCoordinator`, `BlockPool`, `SingleTypeKVCacheManager`, or the Rust KV cache crate."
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
  `list[int]` / `array("i")` from `get_block_ids(..., packed=...)` and live
  views from `get_blocks()`.

```python
# Good: top-level contract on KVCacheManager (implemented by both Python and Rust)
self.kv_cache_manager.evict_uncomputed_blocks(req_id, num_computed_tokens)

# Bad: reaching through internal abstractions
self.kv_cache_manager.coordinator.cache_checkpoints(req, start)
self._kv_transfer_req_ids = self.kv_cache_manager.block_pool.kv_transfer_req_ids
```

## Keeping Python and Rust in Parity

- **Exact observable equivalence.** Any change to allocation, free-queue
  eviction order, prefix-cache lookup, refcounts, KV events, or step outputs in
  Python must be mirrored in `rust/src/kv-cache/`. Preserve per-group execution
  order on shared `BlockPool` mutations (e.g. `cache_blocks_on_free` before
  each group's `free`).
- **Fail closed on unsupported modes.** If a new layout or opt-in mode is not
  yet implemented natively, gate it in `RustKVCacheManager.is_supported()` so
  `create_rust_kv_cache_manager` falls back cleanly to Python.
- **Test at scheduler-step granularity.** Add differential tests comparing
  Python and Rust `KVCacheManager` on full free-queue order, outputs, and
  same-step preemption before draining pending checkpoints/CoW copies.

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
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -x tests/v1/core/test_rust_kv_cache_manager.py
```
