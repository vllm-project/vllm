---
name: pr-checklist
description: Prepare a vLLM change for human PR review or re-review, or analyze an open pull request. Use before opening a PR, drafts included (e.g. `gh pr create`), or pushing review fixes, to check design fit, behavioral coverage, performance evidence, diff quality, and closure of previous feedback.
---

# PR Checklist

This SKILL is designed to help systematically enforce vLLM's code quality and contribution standards during the pull request process,
and to reduce the burden of manual code review on maintainers.

## Usage

The following checklist can be used to polish a change in preparation for a vLLM pull request, analyze an open pull request (either as the author or as a reviewer), or ensure that all contribution standards are met before requesting maintainer attention. To use this checklist effectively, go through each item and verify that it has been addressed in the diff / pull request.

This is intended to be used with a human in the loop: when running programmatically, prepare notes on every section to ensure a thorough report, with a clear header summarizing the findings and areas needing attention. When running interactively, present this report to the user with a clear list of actionable follow-up tasks and design decisions to make, then iterate.

### Re-Review

To update a PR following a review, read all comments and threads on the PR. For each concrete concern, work with your human operator to decide on a plan of action to address each either by a direct reply or by updating the change and acknowledging with a comment. Ensure the PR description remains fresh and all relevant documentation (including comments) in the change is up-to-date.

`gh pr view --comments` does not include inline review comments. Set `pr` to the PR number, then fetch all pages of conversation comments, review submissions, and inline comments (including replies):

```bash
gh api --paginate "repos/vllm-project/vllm/issues/$pr/comments"
gh api --paginate "repos/vllm-project/vllm/pulls/$pr/reviews"
gh api --paginate "repos/vllm-project/vllm/pulls/$pr/comments"
```

Use `in_reply_to_id` to group inline replies with their parent comments. Use GraphQL `reviewThreads` when resolved or outdated thread status is needed.

## Sections

### 1. Design Fit

Does the change align with the overall design and architecture of vLLM? Does it introduce any design inconsistencies or anti-patterns? Are there any potential long-term maintenance concerns related to this change?

#### 1.1: Impact on Core Components

vLLM's core components are shared across many different deployments. Changes to these files have high risk and changes should be structured in order to be easily maintainable and minimally invasive.

Such components include:

- The Model Runner (`vllm/v1/worker/*/model_runner.py`)
- The Scheduler (`vllm/v1/core/sched/*`)
- Core infrastructure (`vllm/v1/core/*`, including KV cache managers and utilities)

etc.

Changes should be structured to minimize complexity added to these files. Consider refactoring or isolating new functionality to reduce the impact on core components, both in terms of code maintainability and potential for introducing bugs.

Nontrivial logic associated with non-standard/non-default functionality should not be added to core/common code paths and files.

#### 1.2: Replication

Some changes may duplicate code that already exists elsewhere in the codebase. Does the change introduce unnecessary replication, or could existing functionality be reused instead? Consider refactoring to reduce duplication and improve maintainability.

Consult the affected area's agent instructions and contribution guides for its reuse conventions. See the [model implementation guide](../../../docs/contributing/model/basic.md) for model code and the [MRV2 development guidance](../../../docs/design/model_runner_v2.md#development-philosophy). Justify any duplication needed to isolate functionality and limit its impact on existing workflows.

#### 1.3: Complexity

Changes which increase the complexity of the codebase should be carefully scrutinized. Specifically those which add new abstractions, dependencies, or branching cases to existing components should be evaluated for their necessity and potential impact on maintainability. Keep the diff focused and small, including tests.

Consider whether the added complexity could be mitigated through refactoring, modularization, or other design improvements. Aim to keep the codebase as simple and understandable as possible while still achieving the desired functionality.

Prefer defaults or automatic selection based on existing hardware and model. Before adding an environment variable, config field, or CLI flag, explain why existing controls or automatic selection are insufficient. Validate correctness, compatibility, and performance across affected configurations before choosing the default; an opt-in switch does not replace this assessment.

As a rule of thumb, the complexity of a change can be estimated by the number of new lines of code added to the main codebase:

- Low complexity: < 50 lines. Generally easy to review and unlikely to introduce significant complexity.
- Medium complexity: 50-250 lines. Requires careful review and consideration of potential impact on maintainability.
- High complexity: > 250 lines. May introduce significant complexity and requires thorough review and justification.

You may exclude test cases and documentation updates from this line count, as they typically do not contribute significantly to the complexity of the main change. Note that line count is only a coarse indicator, meant to guide and flag possible overly-complex contributions. Use judgement when assessing the true semantic complexity and implied review burden.

Bug fixes should aim to remain below the "High complexity" bar. Those which exceed this threshold often warrant additional scrutiny and justification. Redesigning core components, modifying core interfaces, or otherwise introducing significant complexity in order to patch a bug is very often discouraged and should be carefully justified.

A PR that adds significant complexity or a substantial amount of new code must be well justified. A new feature should be relevant to, or requested by, enough users to warrant its size and complexity. A performance optimization should deliver end-to-end improvements on workloads that matter, and those gains should be large enough to outweigh the complexity it adds.

#### 1.4: Correctness and Compatibility

Ensure that all changes to vLLM are sound and do not violate existing contracts. Specifically, verify that all affected deployments which share an execution pathway with the changed code will remain correct. Trace related implementations, alternative backends sharing the same flow, and affected call sites of modified functions. Check that new validation for generic capabilities does not hard-code in-tree platform allow-lists (`is_cuda_alike()`, `is_xpu()`, `is_cpu()`) that block out-of-tree platform plugins; prefer `Platform` capability hooks (`supports_*()`) or `check_and_update_config`.

Use the [vLLM security review skill](../review-vllm-security/SKILL.md) when a change affects how vLLM handles untrusted input, how callers can consume shared resources, or who can access data or privileged actions. Verify the relevant safeguards on each affected entry point and backend.

When adding features or changing contracts, ensure that relevant feature compatibility is assessed. Identify any potential incompatibilities or breaking changes and justify them explicitly in the PR notes.

When adding functionality, consider parallels with existing designs and identify opportunities to simplify and unify them rather than adding a separate implementation alongside them.

#### 1.5: Tradeoffs

When making a design change, adding a feature, or contributing a performance improvement, assess the tradeoffs and potential downsides. When changing a default backend to improve performance as measured on one configuration, could this cause a decrease in performance for another configuration? Could a new architecture change accelerate one workload but cause a feature incompatibility or performance regression in another? Ensure tradeoffs are clearly noted and validation is sufficient to catch potential lurking regressions or drawbacks.

Check that the change does not introduce CPU/GPU synchronization on the main model execution thread during steady-state inference. Inspect explicit synchronization, host reads of GPU tensors, boolean tensors as indices, and transfers that can block the host. Run the affected configuration with `VLLM_GPU_SYNC_CHECK=error` to confirm a concern; passing CI is insufficient when CI does not exercise that configuration. See the [MRV2 async execution design](../../../docs/design/model_runner_v2.md#2-async-first) for examples.

#### 1.6: Model Runner V1 Deprecation

Account for Model Runner V1 (MRV1) deprecation when reviewing model-runner changes. Target new GPU model-runner features at Model Runner V2 (MRV2) and follow its [design and development guidance](../../../docs/design/model_runner_v2.md#development-philosophy). For fixes needed by deployments still using MRV1, explain why the legacy path needs the change and check whether MRV2 is also affected.

### 2. Testing and Validation

All runtime, serving, model, kernel, and behavioral changes contributed to vLLM must be _validated_ end-to-end (E2E) on the real target hardware/backend (`LLM`, `RemoteOpenAIServer`, `vllm serve`, `vllm bench serve`, or E2E pytest suites): bug fixes must be reproduced and verified before and after the fix, and new features or performance optimizations must be run locally and/or benchmarked to confirm correctness and effectiveness. Mock-only tests and macOS (Apple Silicon / CPU-only) or CPU-only runs do not validate GPU, serving, or other-backend runtime changes. Strictly non-runtime (docs, CI, tooling) or strictly CPU/macOS-only changes still require genuine validation on their actual target; Rust frontend changes follow [`rust/AGENTS.md`](../../../rust/AGENTS.md#validation) (in-process `mock_engine` tests validate HTTP/gRPC routing and error mapping only, not deployment wiring or model output).

**Fail closed:** If required E2E validation on target hardware has not been run by the agent or the human submitter (e.g. working on macOS or a CPU-only host for a GPU/serving change), stop, report what could not be validated, and do not open a PR.

Beyond _validation_, many (but not all) changes to vLLM should be _tested_: this includes writing new tests, updating existing tests, and ensuring that the test suite continues to provide reliable coverage of the affected functionality.

#### 2.1: Test Coverage and Effectiveness

When adding or modifying tests, consider both the coverage and the effectiveness of the test suite. Coverage refers to the extent to which the codebase is exercised by tests, while effectiveness refers to the ability of the tests to catch regressions and ensure correctness.

Assess whether the included test cases are meaningful, concise, and maintainable. Testing should not be exhaustive: local E2E validation is typically sufficient to ensure baseline correctness of the change. Contributed tests should focus exclusively on areas that are deemed prone to errors, regressions, or complex interactions within the codebase. Recommend deletion of redundant, trivial, or otherwise unnecessary tests: this is one of the most common complaints raised during code reviews.

Check added and changed tests against [`tests/AGENTS.md`](../../../tests/AGENTS.md) for test-construction, mock-restriction, and reproducer rules (or [`rust/AGENTS.md`](../../../rust/AGENTS.md#validation) for Rust frontend tests). For reproducible bugs, the PR must show the new test failing without the fix and passing with it on target hardware.

Verify that testing actually exercises the new path, rather than passing through an unchanged path or fallback. Ensure added speculative decoding correctness tests assert nonzero acceptance rate, selection tests identify the desired backend, etc.

Do not rely on mock-only unit tests to prove behavioral or runtime fixes; mocks coupled to internal logic do not substitute for real E2E validation.

#### 2.2: Test Reliability and Robustness

Some tests are considered "flaky": they may pass or fail intermittently without any changes to the codebase. Flaky tests can undermine confidence in the test suite and block successful CI runs. Analyze the added tests for potential flakiness and ensure they are reliable and robust.

Frequent sources of flaky tests include:

- Assertions requiring bit-exact output correctness when minor floating-point variation is expected. For example, a change in default kernel selection priority may cause exact-floating-point-correctness assertions to fail.
- Tests that depend on the order of execution or the state of shared resources, which can lead to intermittent failures when tests are run in parallel or in different environments.

#### 2.3: Test Automation and Integration

vLLM's CI runs in Buildkite, with the launch configuration under `.buildkite/`, and does not auto-run on untrusted PRs. Ensure new tests run in an appropriate CI workflow when the required resources are available; add or update a workflow where needed. If CI cannot exercise the changed path because the required hardware or checkpoint is unavailable, document the missing coverage, the resource constraint, and validation performed outside CI. A CI coverage gap — or waiting on CI — never waives local E2E validation on target hardware: the human submitter must confirm the required validation before publishing the PR.

### 3. Code Quality and Style

Code quality is another of the primary areas that maintainer effort is spent to address. Carefully audit the changes for adherence to coding standards, readability, maintainability, and overall design principles.

#### 3.1: Comments

Keep comments concise and use them sparingly. Consider whether the same information can be conveyed in fewer lines, and prefer clear code with meaningful, concise variable names, and fewer comments overall. Use comments to explain the reasoning behind complex logic, non-obvious decisions, or important context that is not immediately apparent from the code itself. Context regarding specific user decisions made during the design phase are often not needed and can instead be included as notes in the PR description instead.

When writing new functions, consider when a docstring may be useful. Most short helper functions do not need a docstring, but more complex functions or those forming part of the public API should include one. In particular, docstrings are useful when adding custom kernels or other performance-optimized implementations of otherwise-straightforward logic, as they make clear the input and output shapes/dtypes/assumptions, and can shed light on hard-to-follow implementations.

For bug fixes, there is no need to include details of the original bug and explanation of why the pre-changed version of the code would be incorrect. Those details should be in the PR description instead.

#### 3.2: Documentation and Examples

User-visible changes need docs in the same PR, placed and checked per [Documenting User-Visible Changes](../../../docs/contributing/README.md#documenting-user-visible-changes); missing or unfindable docs are blocking. Add usage examples under `examples/` where applicable.

#### 3.3: Helper Functions

Identify and inline trivially-simple helper functions which have only one call site.

#### 3.4: Formatting

Avoid formatting or whitespace changes that are unrelated to the PR, as long as pre-commit still passes.

#### 3.5: C++/CUDA Build Cost

Files in `csrc/` are compiled once per GPU architecture, so a build's critical path is one unit rather than the sum: when a PR grows a kernel translation unit, check whether it is, or is about to become, that unit, and whether the variants it instantiates should be split over several units instead. See [`csrc/AGENTS.md`](../../../csrc/AGENTS.md).

### 4. Pull Request Contents

This section pertains to the contents of the pull request itself, rather than the changes.

When acting as the author, prepare or update these contents. When acting as a reviewer, assess them and report missing context or evidence.

Start from `.github/PULL_REQUEST_TEMPLATE.md`, retaining its sections and checklist. When creating a PR interactively, use `gh pr create --template .github/PULL_REQUEST_TEMPLATE.md`. For noninteractive creation or editing, fill out a copy of that template and pass the completed file with `--body-file`.

#### 4.1: Description and Context

Ensure the PR description opens with a Motivation section: a concise, self-contained statement of the problem and its cause (for features and refactors, the motivation; for performance, the bottleneck). For bug fixes, this is the root-cause analysis (4.2). This section should link relevant issues, predecessor/blocking PRs, and provide any necessary context for the changes.

Keep Modifications to a short description of the changes, referencing specific components or files (a bulleted list often works best). Keep Result to a few concrete, verifiable bullets that do not restate the Motivation, followed by the evidence supporting them (4.3). Use the optional Details section only for material that is needed and relevant to the final state of the PR, and reference it from the section it expands on. Keep explanations concise throughout while retaining the evidence, root cause, tradeoffs, and limitations needed to assess the change. Link full logs or use collapsible HTML details for lengthy supporting material rather than polluting the main narrative.

#### 4.2: Root-Cause Analysis

When fixing bugs or issues, provide a clear root-cause analysis in the Motivation section, at the front of the description. Explain what caused the problem, how it was identified, and why the chosen solution effectively addresses it. A patch which resolves the issue without a proper root-cause analysis may lead to recurring problems and increased maintenance overhead.

For fixes that involve disaggregated prefill/decode (PD) logic, such as the NIXL connector (`vllm/distributed/kv_transfer/kv_connector/v1/nixl/`), make a best effort to include a minimal example of the flow being changed and/or the initial flow that caused the failure. A short numbered sequence (or diagram) of a request's path across the P and D instances, e.g. scheduler admission, prefill execution, KV transfer registration and write, decode-side read, token generation, lets reviewers trace the root cause and the fix without reconstructing the distributed flow from the diff. Keep the example minimal: only the steps and components involved in the change. See the [disaggregated prefill](../../../docs/features/disagg_prefill.md), [NIXL KV push](../../../docs/design/nixl_kv_push_connector.md), and [NIXL KV cache lease](../../../docs/design/nixl_kv_cache_lease.md) docs for the flows involved.

#### 4.3: Result: Claims and Supporting Evidence

Ensure the Result section makes clear, concise claims about the accomplishment:

- For bug fixes, what specific issue is being resolved and how can it be verified?
- For new features, what functionality is being added and how can it be utilized?
- For refactoring, what improvements are expected?
- For performance optimizations, what specific model/hardware/serving configurations & workloads are being targeted and how can the performance gains be measured?

For the stated claims, ensure the PR provides sufficient evidence, examples, or references to support them, making it easy for reviewers to verify the correctness and impact of the changes.

Disclose the commit SHA, OS and target hardware/accelerator (e.g. GPU model or CPU), Python version, model configuration, full E2E and pytest commands (including server startup), and raw before/after output (including pytest summary lines and test times) for both main and the PR. Mocked unit tests and macOS (Apple Silicon / CPU-only) or CPU-only runs are not valid evidence for GPU, serving, or other-backend runtime fixes. Results measured on Python 3.12 or older, 3.13 before 3.13.13, or 3.14 before 3.14.4 do not support performance claims; see the [agent workflow guide](../../../docs/contributing/agent-workflow.md#environment-setup). Paste or attach raw reproducer, accuracy, and benchmark output; summary tables are not a substitute. For repeated benchmarks, report run count and variability. For kernel performance changes, include before/after profile visualizations/timelines when they help explain the measured gains. Link relevant CI failures or regressing PRs when they motivate the change. Use detail tags to organize and contain long sections.

- For bug fixes, show the same E2E command failing on main and passing on the PR on target hardware, with raw error and success logs.
- For new features, ensure that E2E usage examples are included and validated on target hardware to confirm that the feature works as intended.
- For refactoring, ensure that changes are sufficiently validated at appropriate test levels (unit is sufficient for minor refactors, E2E serving on target hardware is required for significant refactoring).
- For model-affecting changes, include before/after accuracy evaluation commands and raw output (e.g. `lm_eval`) on relevant tasks.
- For performance optimizations, include benchmarks or tests that validate the claimed gains. Demonstrate an end-to-end speedup on a concrete serving workload (e.g. `vllm bench serve`); microbenchmarks alone are insufficient.

#### 4.4: Implementation Details

Describe the implementation in Modifications, including design decisions, trade-offs, and any relevant technical details. Highlight any non-obvious choices, tradeoffs, potential limitations, and areas where maintainer attention is required. When this needs more than a few lines, put the longer explanation in Details and reference it from Modifications.

#### 4.5: Contributing Guide

Ensure that the PR follows the [contributing guide](https://docs.vllm.ai/en/latest/contributing), including adhering to coding standards, commit message conventions, and any other project-specific guidelines. This helps maintain consistency and quality across the codebase.
