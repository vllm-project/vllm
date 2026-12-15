# Offloading connector adapter

The vLLM-facing adapter between the scheduler/KV cache manager and the native
offload core (`vllm/v1/kv_offload`). This guide also covers the facade in
`v1/offloading_connector.py`, which sits outside this directory.

- Before changing a boundary or role, read
  [ARCHITECTURE](../../../../../../vllm/v1/kv_offload/ARCHITECTURE.md).
- Before a review or non-trivial change, read
  [CODE_PRINCIPLES](../../../../../../vllm/v1/kv_offload/CODE_PRINCIPLES.md).
- If a change adds, removes, or moves a role or boundary, update both in the
  same change.

## Local facts

- Adapter-only knowledge (vLLM KV layout, group semantics): ARCHITECTURE
  **Knowledge** and **Group semantics**.
- Tests: search `tests/` for `OffloadingConnector` and extend that module; the
  test must fail before the fix and assert observable behavior, not handler
  internals.
