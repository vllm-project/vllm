---
name: rust-python-boundary
description: "Design rules for Rust code that Python calls through PyO3: how the crates split, what crosses the boundary, errors, the GIL, and where logic lives. Use when adding or changing a PyO3 extension under `rust/` (such as `vllm-kv-cache-py`), the pure Rust crate behind it, or the Python adapter that calls it."
---

# Rust ↔ Python Boundary

Rust code that Python calls is a pure Rust library with a thin PyO3 binding in
front of it. These rules are the target design. Existing code does not meet all
of them yet: do not copy a violation as precedent, and when a change touches
such code, move it toward the rule or say in the PR why it cannot.

For the `KVCacheManager` contract and Python/Rust parity, see the
[`rust-kv-cache-manager`](../rust-kv-cache-manager/SKILL.md) skill.

## Pure Core Crates, One Extension

- Each component's logic lives in a core crate (such as `vllm-kv-cache`) that
  does not depend on `pyo3` and builds and tests with plain `cargo test`,
  without libpython. Core crates depend on each other directly, so a Rust
  caller, such as a Rust scheduler using the KV cache manager, never goes
  through Python.
- Python loads one Rust extension module. Its binding crate is the only crate
  that depends on `pyo3`: a `cdylib` with `test = false`, one module per
  component, depending on the cores and never the reverse. A new component
  adds a module to it rather than a second `cdylib`: each extension links its
  own copy of the core crates, and a Rust object from one cannot be passed to
  the other.
- The core never names a PyO3 type (`Python`, `Bound`, `PyAny`, `PyErr`). If a
  core change seems to need one, define a trait or return a value instead.

## The Binding Converts, the Core Decides

- The binding extracts arguments, converts types, maps errors, and packages
  results. A branch that changes behavior belongs in the core, with a Rust
  test.
- When the core needs state the caller owns, the core defines a trait for
  exactly what it reads, and the binding implements it over the Python object,
  reading each attribute only when the core asks:

```rust
// Core: what allocation reads from a request.
pub trait AllocRequest {
    fn request_id(&self) -> Result<&str>;
    fn num_tokens(&self) -> Result<usize>;
    // ...
}

// Binding: backed by the Python `Request`, reading attributes on demand.
impl AllocRequest for PyRequestReader<'_, '_> { /* ... */ }
```

A Rust caller later implements the same trait natively, and the core does not
change.

## Calls Go One Way

- Python calls Rust; Rust does not call back into Python. The core stores and
  invokes no Python callbacks. When the core needs the caller to act midway,
  it returns an outcome that says so, and the caller acts and calls again.
- Keep the boundary narrow and typed: a few coarse calls per scheduler step
  that pass data (ids, counts, packed arrays), not objects whose methods the
  other side invokes.
- Do not hand Python a handle to core internals. Return fresh values, packed
  buffers, or deliberately read-only views (`#[pyclass(frozen)]`). Python
  callers use the adapter's top-level API; when they need a new operation, add
  a top-level method instead of a facade that reaches into core structures.
- Specify who owns each result and how long it stays valid. Test that mutable
  snapshots are independent, including repeated selections from a packed
  buffer. Bind live views to one admission so reusing a request ID cannot
  expose a later request. Test both growth and release.

## Errors

- The core has one pure-Rust error type. Its variants are the categories a
  caller handles differently, plus one that carries a failure to read
  caller-owned state as an opaque source.
- The binding maps core errors to Python exceptions in one place, and
  re-raises the caller's own Python exception from that source unchanged,
  with its type and traceback.
- Report broken internal bookkeeping as an error, not a panic: `rust/Cargo.toml`
  sets `panic = "abort"`, so a panic kills the engine process.

## The GIL

- Do not release the GIL around per-request calls that take microseconds:
  re-acquiring it behind a busy Python thread can take milliseconds. Release it
  (`py.detach`) only around long, Python-free work, such as a long prefix scan
  or a prefix-cache reset.
- Never wait on a Rust lock while holding the GIL if the lock's holder may need
  the GIL.

## Where Logic Lives

- Decision logic belongs in the core, so a Rust caller (a Rust scheduler or
  engine core) can reuse it without Python. The Python adapter keeps only what
  needs Python objects: building the core's config from Python config objects,
  and wrapping results in the Python types callers expect.

## Tests and Stubs

- Test core invariants in Rust (`cargo test -p vllm-<name>`). Test parity with
  the Python implementation from Python.
- Update the `.pyi` stub with each `#[pymethods]` change. Rebuild and compare
  the compiled extension's public members and signatures with the stub
  (for KV cache, run `test_native_extension_matches_stub`). Check types and
  ownership separately since runtime signatures omit annotations.
