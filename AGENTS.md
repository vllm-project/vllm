# Agent Instructions for vLLM

## Design Principles

This is your project and your codebase: you will maintain it for a long time, over which a high volume of changes will be made. When making a change for a particular purpose, consider how maintainability would be affected if hundreds of similar changes were made every week. It is crucial to keep the design clean and complexity to a minimum.

### New Features and Functionality

Avoid "bolting on" new functionality to the existing structure; think deeply about how it can be incorporated in the cleanest and least invasive way. For example, would it make sense to generalize something existing that is similar or analogous? Look for unification opportunities. Use abstractions sparingly, where they provide a significant benefit.

Treat core parts and paths of the code much more carefully than others. Changes for uncommon or non-default functionality must introduce no, or extremely minimal, code in the core files below; encapsulate the corresponding logic separately.

#### Core Files

Most critical (all under `vllm/`): [`v1/engine/core.py`](vllm/v1/engine/core.py), [`v1/core/sched/scheduler.py`](vllm/v1/core/sched/scheduler.py), [`v1/core/sched/async_scheduler.py`](vllm/v1/core/sched/async_scheduler.py), [`v1/worker/gpu/model_runner.py`](vllm/v1/worker/gpu/model_runner.py), [`v1/worker/gpu/input_batch.py`](vllm/v1/worker/gpu/input_batch.py), [`v1/worker/gpu/async_utils.py`](vllm/v1/worker/gpu/async_utils.py), [`v1/worker/gpu/block_table.py`](vllm/v1/worker/gpu/block_table.py), [`v1/worker/gpu/buffer_utils.py`](vllm/v1/worker/gpu/buffer_utils.py), [`v1/worker/gpu/sample/`](vllm/v1/worker/gpu/sample).

Similarly important, but not to the same degree: the rest of [`v1/worker/gpu/`](vllm/v1/worker/gpu), [`v1/engine/core_client.py`](vllm/v1/engine/core_client.py), [`v1/engine/input_processor.py`](vllm/v1/engine/input_processor.py), [`v1/engine/output_processor.py`](vllm/v1/engine/output_processor.py), the rest of [`v1/core/`](vllm/v1/core).

### Bug Fixes

When diagnosing and fixing bugs, it is crucial to deeply understand the underlying reason for the problem and address it, rather than just fixing the symptoms. This could be a flaw or oversight in the design. Often the best place for the fix is a different component or layer than the one in which the bug materializes.

Once the root cause is properly understood, consider whether it is a specific case of something more general that should be fixed, and check for similar or analogous occurrences of the same problem elsewhere in the codebase.

### All Changes

For features, fixes, and optimizations alike, make changes as minimal and simple as possible. This applies both to the design and approach, which should be as elegant as possible, and to the actual lines of code and syntax. Choose syntax that minimizes the number of lines of code without hurting readability, taking the formatter rules and the 88-character line limit into account. Minimal means the simplest resulting codebase, not the smallest diff: a small refactor that removes a special case beats a shorter patch that adds one.

Code on the steady-state model execution path must not add CPU/GPU synchronization (host reads of GPU tensors, blocking transfers, boolean-tensor indexing).

Use code comments and docstrings sparingly and keep them minimal; in particular, avoid any historical context or decisions made while developing the change, which belong in the PR description.

### Workflow

- **Before editing**, for anything beyond a trivial change, state the root cause or need, the existing mechanism you will extend, and any core files affected. If core files must change, first look for a design where they don't; when working interactively, agree on substantial core changes with the user before making them.
- **Before finishing**, reread the full diff and remove anything not needed. Every line added to a core file must be justified.
- **Before opening a PR** (drafts included) or requesting re-review, run the [`pr-checklist`](.agents/skills/pr-checklist/SKILL.md) skill and address its findings.

## Contribution Policy (Mandatory)

Breaching these rules can result in automatic banning.

- **No duplicates.** Before proposing a PR, check open issues and PRs for the same work. If your approach is materially different, explain why in the issue.
- **No busywork.** No one-off PRs for tiny edits (a single typo, style change, or mutable default); bundle mechanical cleanups with substantive work.
- **Human accountability.** Pure agent PRs are not allowed. The human submitter must understand and defend the change end-to-end, review every changed line, and run the relevant tests.
- **Mandatory E2E validation.** PRs affecting runtime, serving, model, or kernel behavior must be validated end-to-end (E2E) on real target hardware (`LLM`, `RemoteOpenAIServer`, `vllm serve`, or E2E pytest suites). Mock-only tests and macOS (Apple Silicon / CPU-only) or CPU-only runs do not validate GPU or serving changes; see [`pr-checklist`](.agents/skills/pr-checklist/SKILL.md#2-testing-and-validation).
- **Fail closed.** If the work is duplicate or busywork, or required E2E validation on target hardware cannot be run (e.g. macOS or CPU-only host for a GPU/serving change), stop and report what is missing — do not open a PR.

PR description, commit, and documentation requirements are in the [agent workflow guide](docs/contributing/agent-workflow.md#pull-requests).

## Commands

Use `uv` and `.venv/bin/python`; never system `python3` or bare `pip`. For performance work, use Python 3.14.4+ or 3.13.13+, never 3.12 or older ([why](docs/contributing/agent-workflow.md#environment-setup)). Run `pre-commit run` before committing. Environment setup, tests, linting, docstring format, and commit conventions are in the [agent workflow guide](docs/contributing/agent-workflow.md).

## Domain-Specific Guides

Read the relevant guide before changing code in its area. If it conflicts with the requested change, stop and explain why.

- **Tests (`tests/`)**: [`tests/AGENTS.md`](tests/AGENTS.md)
- **Rust frontend (`rust/`)**: [`rust/AGENTS.md`](rust/AGENTS.md); Rust benchmark client: [`rust/src/bench/AGENTS.md`](rust/src/bench/AGENTS.md)
- **C++/CUDA kernels (`csrc/`)**: [`csrc/AGENTS.md`](csrc/AGENTS.md)
- **CUDA architecture selection** — Before changing architecture selection, kernel targets or `-gencode`
  flags, you must read [`cmake/cuda.cmake`](cmake/cuda.cmake) and check the
  shared architecture lists. Reuse or compose existing lists whenever they
  match the kernel's requirements. Justify any new target or compiler version
  with a specific instruction, dependency, or verified build constraint.
- **KV offload core (`vllm/v1/kv_offload/`)**: [`vllm/v1/kv_offload/AGENTS.md`](vllm/v1/kv_offload/AGENTS.md)
- **Offloading connector (`vllm/distributed/kv_transfer/kv_connector/v1/offloading/`, `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`)**: [`vllm/distributed/kv_transfer/kv_connector/v1/offloading/AGENTS.md`](vllm/distributed/kv_transfer/kv_connector/v1/offloading/AGENTS.md)
- **Output parsing**: [`vllm/parser/`](vllm/parser/AGENTS.md), [`vllm/reasoning/`](vllm/reasoning/AGENTS.md), [`vllm/tool_parsers/`](vllm/tool_parsers/AGENTS.md)
- **Model Runner V2**: [development philosophy](docs/design/model_runner_v2.md#development-philosophy)
- **Model implementations**: [model guide](docs/contributing/model/basic.md); some models have their own `AGENTS.md` (e.g. `specialized_decode/`)
- **Security**: [`SECURITY.md`](SECURITY.md), [`docs/usage/security.md`](docs/usage/security.md), and the [`review-vllm-security`](.agents/skills/review-vllm-security/SKILL.md) skill
- **Editing agent instructions**: [`docs/contributing/editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md)
