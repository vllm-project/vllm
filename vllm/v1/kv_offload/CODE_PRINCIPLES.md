# KV offload code principles

Apply when changing or reviewing this stack. Verify any uncertain claim against
the code; these rules do not replace reading the path you touch. Where they
overlap with the repository's [AGENTS.md](../../../AGENTS.md), those win. Roles
and boundaries are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Design

- Design from the caller's side: it must not know the callee's internals, and
  must not pass them across the boundary (ARCHITECTURE **Knowledge** and
  **Group semantics**).
- A name states what the thing is, not how it works or one current use. One
  concept, one term; audit every introduced name.
- Coalesce near-duplicates into one parameterized mechanism; state what a
  net-neutral add-and-delete gained.
- Keep files focused. A growing `base.py` or scheduler is a defect to solve,
  not a budget to accept.
- Hot path: no I/O, allocation, or blocking work on the scheduler thread or
  under the manager lock (ARCHITECTURE **Threads**).
- No per-operation allocation on lookup paths; avoid redundant lookups, and
  build static tables at init. A later group can lower an earlier hit, so
  re-checking at the new length is not redundant.
- Do conditional work only when the condition holds; the owner reports what it
  dropped instead of downstream consumers re-scanning.

## Components

- CPU endpoints own host row layouts and per-direction group refs.
- One component, one role. When a change adds substantial complexity, extract it
  into a new component behind a clear boundary instead of growing the existing
  one.
- Give a new component its own `base.py` only when it may have multiple
  implementations; otherwise keep it concrete.
- Keep the directory layout aligned with existing conventions and the boundary:
  new files live with the component that owns them, not in a generic bucket.
- Annotate public APIs; avoid `Any` and untyped dicts at boundaries; use a
  dataclass or `TypedDict` for structured values.

## `base.py`

- Contracts and neutral types only: no logic, parsing, validation, construction,
  or one backend's fields. Factories construct.
- No speculative API: every method, field, type, and enum needs a named caller
  and a concrete flow. A large feature landing in parts may add a member before
  its final caller when the next step uses it and the PR names that step; a
  guess with no planned consumer is still speculative.
- No implementation-specific members in a shared base (a p2p-only field, a tier
  concept).
- Parse wire parameters once in the entry hook; hot paths assert the typed
  record exists instead of re-parsing (#48021).
- One generalized, context-taking hook beats several per-case APIs.
- Delete the superseded API in the same change; do not keep both.

## Boundaries

- Carry state through an opaque slot handed back unchanged; a generic
  component must not import the caller's domain types.
- Return only what the caller needs; do not make it derive state the owner
  already has.
- No budgets, capacities, or algorithm constraints across a boundary; no
  boolean mode flags or anonymous boolean returns.
- Cross a boundary through public accessors only; never read another
  component's private fields. Per-deployment choice is config, not a new API.
- Keep reuse ordering in the adapter. A compute-stream wait covers forward
  writes. A peer that can write independently needs its source reads to
  finish before any participating rank can publish a destination.
- Do not bind core to a concrete implementation when a state or positional
  check expresses the same fix.

## API stability

- The API is beta: keep it simple even when that breaks out-of-tree consumers.
  No compatibility machinery (dual paths, deprecation shims, feature flags).
- Wire protocols are the exception: version them and keep compatibility (the
  p2p tier's control and data protocols).
- The manager boundary is the API surface: the target is small and serializable
  (ARCHITECTURE **API stability**).

## State

- A CPU key owns all its physical slots through one lifetime; admission and
  atomic eviction account for slot counts, while policy ordering stays over keys.
- One typed holder per layer. Which layer owns `ReqContext` and which owns
  `RequestOffloadState` is ARCHITECTURE **Ownership**.
- `ReqContext` is a frozen value built per call; keep per-request state with
  its owner, keyed by `req_id`.
- `NamedTuple`/dataclasses for multi-field records; no positional or nested
  tuples the reader must decode.
- The type carries the role: consumer/producer dataclasses, not booleans or
  `None` checks.
- No side-channel state; progress travels with the job/result that owns it.
- Model each fact once and assert the invariant instead of clamping or keeping a
  second counter.
- Route invariant updates through one mutator that applies the change and fires
  the hook. Do not snapshot state that a lock already protects.
- Hints are advisory unless the contract says otherwise.

## Failure

- Fail construction the same way in every mode; only background initialization
  may degrade gracefully.
- Expected tier and I/O failures, including a wait that hits its bound, become
  events at the connector. Invariant violations still assert; never weaken an
  assert or wrap it in try/except-to-event.
- Prefer an explicit error over a silent fallback. A failed entry must never
  remain valid in an index; expected partial failures log at debug.
- Assertions are for invariants; exceptions are for invalid caller input or
  configuration. An error message names the invalid value and the expectation.
- Do not log and raise the same failure, and do not catch broad exceptions
  without re-raising or converting them with the cause.

## Metrics

Use the [metrics design](../../../docs/design/metrics.md) house style, including
its deprecation path for a released name. One metric has one denominator; name
the property, not the consumer; labels are bounded enums that partition their
universe; ship docs, help text, and every frontend (Python and Rust today)
together.

## Comments

- Short and why-focused. No history, line numbers, revision references, or
  commented-out code; a TODO names an issue or owner and its removal condition.

## Config and lifecycle

- A default must be justified; add an env var or CLI flag only when automatic
  selection is insufficient. Validate configuration at startup and fail fast.
- Construct fully before use; inject dependencies through the constructor, not
  setters or globals.
- Clean up on every path: join threads, await futures, close resources. Shutdown
  is idempotent.
- Every queue or buffer has a bound and a defined behavior at the bound.

## Tests

- Prefer extending the nearest existing test module. When a new module has no
  nearby suite, add `tests/<mirrored path>/test_<module>.py` so it mirrors the
  source tree.
- Platform-gate a skip for an unsupported platform; never skip to buy a green
  run. The full test policy is in
  [tests/AGENTS.md](../../../tests/AGENTS.md).
