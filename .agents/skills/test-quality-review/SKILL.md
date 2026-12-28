---
name: test-quality-review
description: >-
  Review whether vLLM tests detect the regressions they claim to cover.
  Use for a test quality review of a PR, local diff, or test suite, including
  ineffective assertions, flakiness, CI selection gaps, and avoidable GPU
  memory or runtime costs in shared CI jobs.
---

# Test quality review

Review the requested scope without editing files or posting comments unless
asked. Apply [the test guidelines](../../../tests/AGENTS.md). For a diff, focus
on protection added, weakened, or lost, including changes to shared fixtures,
comparison helpers, and CI filters. For a named suite, assess its current behavior.

## Follow a failure through the test

For each distinct claim, identify a plausible wrong result and the exact check
that should reject it. When auditing a suite, start with shared helpers and
trace at least one caller per finding. Counts of mocks, skips, or tests without
inline assertions are search leads. Never report them as counts of defects.

1. **Check what the comparison covers.** Read the helper with the caller's
   flags. For `check_logprobs_close`, distinguish exact tokens, mutual top-k
   membership and equal top-k sets. Try a correct first token followed by
   disjoint candidates. Check early exits, missing tails in `zip`, empty
   streams, and whether a mismatch after divergence is meaningful.
2. **Follow the failure to pytest.** Trace exceptions through handlers,
   async tasks and worker processes. Would a missing tool call merely print
   an error? Would a child that never invokes the test exit successfully?
   Check for re-raises, deferred failures and parent-side assertions.
3. **Trace the expected result.** Check whether a reference repeats the bug
   or reads a buffer after mutation. For padding, change the first padded
   row and a later one separately. Check the slice boundary and whether
   the test saved the original values. Two independent calls with identical
   inputs can legitimately test determinism.
4. **Trace parameters to execution.** Follow indirect fixtures, overrides,
   mocks and dispatch. Compare the actual shapes, weights and backends
   across cases. A batch-size sweep using the same identity matrix can
   duplicate work. Source text or a config flag alone cannot show that a
   backend ran. For a cache restore, could warmup alone satisfy a cumulative
   counter? Look for evidence specific to the restored request. Check that
   the signal updates during graph replay as well as eager execution.
5. **Compare the old and new guarantees.** For a changed tolerance, removed
   case, skip, or retry, give an input or failure the old suite caught that
   now escapes. Check for equivalent coverage elsewhere and intentional
   contract changes. For flakiness, show a specific valid execution order or
   numerical variation that would cause a false failure.
6. **Verify CI selection when relevant.** Trace the Buildkite trigger and
   pytest command through markers, exclusions and runtime skips. A file match
   can miss individual cases. Distinguish selection from actual execution
   using the test ID and outcome in CI when available.

## Check the cost of GPU tests

For a CI cost review or a change that could raise resource needs, map the
largest case to its Buildkite job and shards. A short spike can raise the
memory quota for every shard. Estimate the reservation impact in GiB-minutes
from the quota difference and affected GPU minutes when both are known.

- Compare the kernel inputs with the reference, setup and teardown. Estimate
  simultaneously live storage from shape, stride and dtype. Count copies from
  advanced indexing, FP32 casts and head replication. Count shared storage
  once. For example, gathering 128 tokens × 4 routes × 6144 × 3072 FP32
  weights costs 36 GiB. Eight-token reference chunks need 2.25 GiB per gather.
- Check for repeated model startup, compilation, timing loops and CPU worker
  pools multiplied across cases or pods. Require measurements before blaming
  contention or recommending a concurrency limit.
- Correlate [CI GPU samples](../../../.buildkite/scripts/ci-otel/README.md)
  with test IDs and commands. Separate estimates, sampled usage and requested
  quota. Check for overlapping work. If an engine fails to start, compare its
  free memory in isolation and after the preceding test before blaming it.
- Prefer bounding reference temporaries while preserving the kernel shape,
  precision and assertions. If the large allocation exercises a real boundary,
  consider isolating that case. Verify the same cases still run without new
  skips under the proposed quota. Report missing measurements explicitly.

## Verify and report

For a reproducible bug, check the same test against the base and fix. Verify
the base failed for the claimed reason. Import errors, setup failures and
skips do not establish reproduction. For a suspect assertion, try a small
isolated probe with a valid input and a single deliberate fault. Distinguish
such probes from full test runs and static reasoning.

Lead with findings ordered by impact. Give the file and line, the affected
test or parameter, a counterexample or cost estimate, and the smallest
change that preserves coverage. Group findings by root cause.
Separate missed regressions from redundant work and maintenance costs.
Request additional tests only for a specific uncovered behavior required by
the contract or repository guidance.

Separate missing evidence from confirmed defects. State what was run or
inspected and what remains unverified. If there are no supported findings,
say so without filling out a checklist.
