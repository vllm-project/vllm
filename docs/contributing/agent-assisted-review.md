# Agent-assisted independent review

`tools/review_pr.py` prepares an exact checkout of a local diff, runs explicitly selected correctness tests, and starts a fresh reviewer with no shell, editor, delegation, network, or publication tools. It exists to make agent-assisted review reproducible and useful to a human reviewer.

The default reviewer is a new Kimi Code session with a custom `Read`/`Grep`/`Glob` agent. The runner owns test execution. It never approves a PR, posts a comment, adds a label, or changes the source diff.

For the `kimi` reviewer command, the runner creates a temporary `HOME` and `KIMI_CODE_HOME`. Only model, provider, and thinking configuration carries over; global instructions, hooks, previous sessions, plugins, and other user-level behavior do not. A credentials symlink supports authentication, and deny rules block reviewer tool access to the source and temporary Kimi homes. The temporary home is removed after the reviewer exits. Custom reviewer commands use the environment and isolation supplied by their operator.

## Run a review

From a vLLM checkout with its Python environment installed:

```bash
.venv/bin/python -P tools/review_pr.py \
  --source . \
  --base upstream/main \
  --output /tmp/vllm-independent-review \
  --pytest 'tests/kernels/core/test_activation.py -q'
```

`--base` selects the revision used both to create the isolated checkout and to compute the patch. The runner uses its merge-base with `HEAD`, so older branches do not include unrelated upstream changes. Use `HEAD` for uncommitted changes only. Use `upstream/main` for a branch's complete change. Changed-file and native-input metadata is derived from the applied patch in the isolated checkout, keeping it tied to the saved binary diff.

The output directory must be outside the source checkout. It must be empty or be an output directory created by an earlier run. The runner refuses to remove any other directory. When reusing an output, the previous source identity is used to unregister its worktree, including when the new review uses a different source checkout.

Useful options:

- `--include path/to/file.py`: copy an untracked file into the review checkout.
- `--python /path/to/python`: choose the test interpreter. The default is `.venv/bin/python` from the source checkout, when present.
- `--native-build-command 'COMMAND'`: record the native rebuild command already run for this exact diff. Required for native-affecting changes when tests are supplied.
- `--env NAME=VALUE`: pass a required test setting. Repeat for multiple settings.
- `--memory-max 20G`: set the test scope's memory limit.
- `--no-scope`: run tests without `systemd-run` when it is unavailable. Timeout cleanup then covers only the test process group; use scoped execution for tests that create detached descendants.
- `--test-timeout 1200`: set each test's timeout in seconds.
- `--agent-timeout 1200`: set the reviewer's timeout in seconds.
- `--reviewer-cmd 'kimi -m MODEL_ALIAS'`: add options to the reviewer command. The runner appends its custom agent file and the review prompt with `-p`.
- `--no-agent`: produce the isolated checkout and evidence packet without invoking a model.
- `--guide`: write a deterministic local upskilling guide from the exact diff, findings, commands, and raw logs. Requires a parsed reviewer report.
- `--cleanup`: remove the isolated checkout after the run or a post-preparation failure, while preserving other output evidence.

`--pytest` may be repeated. Each invocation has its own log. Unless skipped for missing native provenance, tests run whether they pass or fail, because failure evidence is part of the review. On cancellation or unexpected process I/O failure, the runner makes a best-effort attempt to kill the scope or process group, waits for the direct child, closes its pipes, and re-raises the original exception.

For changes under `csrc/`, `rust/`, `cmake/`, or the other native build inputs identified in `source.json`, test execution requires `--native-build-command`. Both sides of renames and base/working-tree symlink targets are considered. Base symlink chains are resolved through Git tree entries with escape and cycle handling. Use it to record the rebuild command you already ran for the exact diff. This is an operator attestation tied to the recorded artifact hashes; the runner does not execute or independently verify that command. Without it, requested pytest commands are skipped and recorded in `skipped_tests` and the review prompt, the report status is `native_evidence_unverified`, and the runner exits nonzero. Static reviews without pytest commands do not require this attestation.

## Output

The output directory contains:

- `changes.patch`: the exact binary diff.
- `source.json`: base commit, diff hash, changed files, includes, native-affecting files, and runtime-artifact hashes and modes.
- `checkout/`: the isolated checkout, unless `--cleanup` was requested.
- `test-*.log`: exact commands, exit codes, durations, stdout, and stderr. Output is streamed to disk rather than retained in runner memory.
- `REVIEW_PROMPT.md`: the evidence supplied to the fresh reviewer.
- `reviewer_agent.md`: the reviewer's read-only tool restrictions.
- `reviewer.stdout.txt` and `reviewer.stderr.txt`: raw model output and diagnostics. Raw output is preserved in full; at most 1 MiB is parsed. Larger reviewer output produces `agent_output_invalid`.
- `report.json`: machine-readable source, test, skipped-test, and reviewer evidence, including test-log and reviewer-output hashes.
- `review_report.md`: the human-readable findings.
- `UPSKILLING_GUIDE.md`: the optional deterministic local learning guide when `--guide` succeeds.

The runtime overlay includes shared libraries, generated FlashAttention and FlashMLA Python, the Rust frontend, and vendored runtime trees. Source-controlled FlashAttention interface files come from the patch rather than the overlay. Source and destination hashes must match before and after each runtime-artifact or include copy; a copy-time change aborts the review. Artifact contents and permission modes are checked again after the review.

The runner checks that the isolated patch reproduces the input patch byte for byte. It also checks included-file contents and permission modes, runtime-artifact contents and modes, and all untracked files after the review, including ignored files. Only `.pyc` and `.pytest_cache` outputs are exempt as generated caches. `source_drift` means the reviewed checkout changed during execution and the report must not be trusted.

`completed` means all supplied tests passed, any required native rebuild attestation is present, and the reviewer returned a valid report. `tests_failed` means the reviewer returned a valid report and at least one test failed. `native_evidence_unverified` means native-affecting tests were skipped because rebuild provenance is missing. `cleanup_incomplete` means a detached descendant kept output pipes open after timeout; the runner closes its pipes, preserves the report, and exits nonzero, but that descendant may still be running. `packet_ready` means `--no-agent` was used. These are workflow states, not approval decisions.

## Guided upskilling

`--guide` writes `UPSKILLING_GUIDE.md` after a `completed` or `tests_failed` review with a parsed reviewer and complete process cleanup. The guide links the base commit, exact binary diff and its SHA-256, reviewer findings and raw output, exact test argv, exit codes, and raw log paths and hashes. It distinguishes a reproducible pytest failure from a timeout, collection error, or other nonzero exit.

Before manual reproduction, the guide sets `PYTHONPATH` to the learner's exact-diff checkout and enables `PYTHONNOUSERSITE`. It lists native-affecting files, the operator-attested rebuild command, source-relative runtime artifact paths, hashes, permission modes, and skipped tests. Missing or mismatched artifacts block reproduction. The fix sequence rebuilds native artifacts from the updated diff before pass-after testing. Additional operator-supplied environment values remain outside the report and must be obtained from the operator.

Guide generation rechecks every log and reviewer-output hash and reparses the reviewer output. It rejects drifted sources, incomplete cleanup, invalid reviewer states, substituted artifacts, and external or symlinked evidence paths. A guide error preserves the ordinary report and raw evidence, adds `guide_error` to `report.json` and `review_report.md`, and returns nonzero. Guide generation executes no tests, changes no source, contacts no network, and publishes nothing.

## Trust boundary

The runner works only with local source trees. It does not check out PRs automatically and does not execute code from forks. Review any code you intend to run yourself. A memory-limited `systemd` scope is not a security sandbox.

Sensitive path components, common credential filenames, `.env` variants, and private-key suffixes are rejected, including resolved symlink targets. These include `.netrc`, `.kube/config`, `.docker/config.json`, Google Cloud configuration and application-default credentials, Azure, OCI, Alibaba Cloud, doctl, and GitHub CLI configuration, credential databases, and private-key filenames. Test and reviewer environments contain only an allowlist of settings plus explicit `--env` assignments. Environment values are not printed into the report.

The reviewer receives `Read`, `Grep`, and `Glob` only. It cannot delegate, execute commands, edit files, use the network, or publish anything. Test commands come from the operator, not from the reviewer. The tool allowlist is not a filesystem sandbox: ambient CLI and operating-system permissions still apply beyond the credential-home deny rules, so use a reviewer provider and local permission boundary appropriate for all readable content. Reviewer JSON must contain exactly the documented top-level and finding fields, with a nonempty summary and all required lists present; incomplete, malformed, or unexpected fields produce `agent_output_invalid` without aborting report generation.

Reports require human review before being shared or acted on. Raw model output is preserved for malformed or incomplete findings.

## Integration path

The feature stays in contributor tooling. `tools/review_pr.py` owns packet creation, review, and guide generation. `tests/tools/test_review_pr.py` exercises both the public functions and the real CLI parser. The `cpu-independent-review` Buildkite step selects that suite and declares `tools/review_pr.py` as a source dependency. This document is linked from the contributor workflow and PR checklist. No model execution, serving, scheduler, or other vLLM runtime file is involved.

## Development checks

```bash
.venv/bin/python -P -m pytest tests/tools/test_review_pr.py -q
```

The `cpu-independent-review` Buildkite step runs the same suite.
