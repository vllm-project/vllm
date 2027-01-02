# Agent Workflow

Practical setup and process steps for AI agents working on vLLM. The design principles and contribution policy in [`AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/AGENTS.md) take priority over everything here.

## Environment Setup

Never use system `python3` or bare `pip`/`pip install`. All Python commands go through `uv` and `.venv/bin/python`.

```bash
# Install `uv` if you don't have it already:
curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv --python 3.14
source .venv/bin/activate

# Install `pre-commit` and its hooks:
uv pip install -r requirements/lint.txt
pre-commit install

# Editable install with precompiled artifacts (without an NVIDIA driver, `auto`
# installs for CPU; pass a CUDA backend such as `cu132` to target GPUs):
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto

# Precompiled FlashInfer kernels; rerun whenever the FlashInfer version changes:
vllm download-kernels
```

If FlashInfer reports missing kernels or `nvcc`, run `vllm download-kernels` rather than installing a CUDA toolkit or looking for kernel wheels elsewhere.

For performance work (benchmarks, profiling, A/B comparisons), use Python 3.14.4+ or 3.13.13+, never 3.12 or older. Earlier versions map and unmap a frame-stack chunk on every call that crosses a chunk boundary ([python/cpython#142183](https://github.com/python/cpython/issues/142183)). Depending on stack depth, this can more than double host time on hot Python paths, so a measurement can move just because a code change shifted the stack. Check `.venv/bin/python --version` before measuring.

When serving throughput or latency is the question, check CUDA graph coverage before profiling kernels: run `vllm serve` with `--cudagraph-metrics` and read the per-interval summary, or diff `vllm:cudagraph_step_tokens` on `/metrics` before and after each benchmark run ([how to read them](../design/cuda_graphs.md#checking-cuda-graph-coverage)). Eager steps are host-bound and often explain a throughput plateau at high concurrency.

For C/C++ or CUDA changes, follow the [incremental compilation workflow](incremental_build.md).

## Tests

```bash
# Install test dependencies:
uv pip install -r requirements/test/cuda.in

# Run a specific test file:
.venv/bin/python -m pytest tests/path/to/test_file.py -v
```

Before writing tests, read [`tests/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/tests/AGENTS.md). For model-specific requirements, see [model tests](model/tests.md).

Runtime, serving, model, and kernel changes must be validated end-to-end (E2E) on real target hardware (`LLM`, `RemoteOpenAIServer`, `vllm serve`, or E2E pytest suites). Mock-only tests and macOS (Apple Silicon / CPU-only) or CPU-only runs do not validate GPU or serving changes; strictly non-runtime (docs/CI) or CPU/macOS-only changes still require genuine validation on their actual target.

## Linting and Style

```bash
pre-commit run                          # staged files
pre-commit run --all-files              # all files
pre-commit run ruff-check --all-files   # one hook
```

- The Python line length limit is 88 characters.
- Use [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) (`Args:`/`Returns:`/`Raises:`), not Sphinx fields (`:param:`, `:return:`).
- Docstrings render as Markdown: write code in single backticks, not double backticks or Sphinx roles like `:class:`, and wrap shapes and indexing like `[block][2][16]` in backticks so mkdocs does not read them as cross-references (the `check-docstring-style` hook enforces this).
- Match existing code style and assume the reader is familiar with vLLM.

## Commits

Add attribution with commit trailers such as `Co-authored-by:`, in one block at the end of the message:

```text
Your commit message here

Co-authored-by: Agent Name Here
Signed-off-by: Your Name <your.email@example.com>
```

## Pull Requests

Check for duplicate work first:

```bash
gh issue view <issue_number> --repo vllm-project/vllm --comments
gh pr list --repo vllm-project/vllm --state open --search "<issue_number> in:body"
gh pr list --repo vllm-project/vllm --state open --search "<short area keywords>"
```

PR descriptions for AI-assisted work must include:

- Why this does not duplicate an existing PR.
- Real E2E validation evidence: full validation commands (including server startup or pytest commands), raw before/after output (for bug fixes, failing on base and passing with the fix), commit SHA, OS, target hardware/accelerator (e.g. GPU model or CPU), and Python version. For added or modified pytest tests, also include the reproducible pytest command and exact summary line (including time).
- Model evaluation results when the change affects output, accuracy, or serving.
- A clear statement that AI assistance was used.

If target-hardware E2E validation cannot be run (e.g. on a macOS or CPU-only host for a GPU/serving change), **fail closed**: stop and report what could not be validated rather than opening a PR (see [`AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/AGENTS.md#contribution-policy-mandatory)).

User-visible changes (features, CLI args, config fields, env vars, models, hardware, defaults, deprecations) must update the rendered docs in the same PR; see [Documenting User-Visible Changes](README.md#documenting-user-visible-changes).

Before opening a PR (drafts included) or requesting re-review, run the [`pr-checklist`](https://github.com/vllm-project/vllm/blob/main/.agents/skills/pr-checklist/SKILL.md) skill and address its findings.
