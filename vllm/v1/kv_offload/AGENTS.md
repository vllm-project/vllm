# KV offload core

Backend-neutral scheduler-side cache index and worker-side transfer interface.
This package is not the vLLM adapter.

- Before changing a boundary or role, read [ARCHITECTURE.md](ARCHITECTURE.md).
- Before a review or non-trivial change, read
  [CODE_PRINCIPLES.md](CODE_PRINCIPLES.md).
- If a change adds, removes, or moves a role or boundary, update both in the
  same change.

## Local facts

- Self-containment (no vLLM internals): ARCHITECTURE **Knowledge**.
- State ownership and group semantics: ARCHITECTURE **Ownership** and
  **Group semantics**.
- Tests: extend the area's existing test module; a behavior fix needs a test
  that fails before it; skip, not fail, on unsupported platforms.
