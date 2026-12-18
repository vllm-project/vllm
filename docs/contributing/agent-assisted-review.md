# Reproducible review evidence packets

`tools/review_pr.py` prepares an exact checkout of a local diff and runs explicitly selected correctness tests. It produces a self-contained evidence packet and review prompt for an independent human or agent reviewer. This stage never invokes a model.

The runner owns all execution. It never approves a PR, posts a comment, adds a label, changes the source diff, or publishes the packet.

## Prepare a packet

From a vLLM checkout with its Python environment installed:

```bash
.venv/bin/python -P tools/review_pr.py \
  --source . \
  --base upstream/main \
  --output /tmp/vllm-review-packet \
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
- `--cleanup`: remove the isolated checkout after writing the report.

`--pytest` may be repeated. Each invocation has its own log. Unless skipped for missing native provenance, tests run whether they pass or fail, because failure evidence is part of the packet. On cancellation or unexpected process I/O failure, the runner makes a best-effort attempt to kill the scope or process group, waits for the direct child, closes its pipes, and re-raises the original exception.

For changes under `csrc/`, `rust/`, `cmake/`, or the other native build inputs identified in `source.json`, test execution requires `--native-build-command`. Both sides of renames and base/working-tree symlink targets are considered. Base symlink chains are resolved through Git tree entries with escape and cycle handling. Use it to record the rebuild command you already ran for the exact diff. This is an operator attestation tied to the recorded artifact hashes; the runner does not execute or independently verify that command. Without it, requested pytest commands are skipped and recorded in `skipped_tests` and the review prompt, the report status is `native_evidence_unverified`, and the runner exits nonzero. Static packets without pytest commands do not require this attestation.

## Output

The output directory contains:

- `changes.patch`: the exact binary diff.
- `source.json`: base commit, diff hash, changed files, includes, native-affecting files, and runtime-artifact hashes and modes.
- `checkout/`: the isolated checkout, unless `--cleanup` was requested.
- `test-*.log`: exact commands, exit codes, durations, stdout, and stderr. Output is streamed to disk rather than retained in runner memory.
- `REVIEW_PROMPT.md`: review instructions and supplied evidence for an independent reviewer.
- `report.json`: machine-readable source, test, and skipped-test evidence.
- `review_report.md`: the human-readable evidence summary.

The runtime overlay includes shared libraries, generated FlashAttention and FlashMLA Python, the Rust frontend, and vendored runtime trees. Source-controlled FlashAttention interface files come from the patch rather than the overlay. Source and destination hashes must match before and after each runtime-artifact or include copy; a copy-time change aborts preparation. Artifact contents and permission modes are checked again after test execution.

The runner checks that the isolated patch reproduces the input patch byte for byte. It also checks included-file contents and permission modes, runtime-artifact contents and modes, and all untracked files after execution, including ignored files. Only `.pyc` and `.pytest_cache` outputs are exempt as generated caches. `source_drift` means the reviewed checkout changed during execution and the packet must not be trusted.

`packet_ready` means packet preparation completed. A failing supplied test is preserved in the report and produces a nonzero runner exit. `native_evidence_unverified` means native-affecting tests were skipped because rebuild provenance is missing. `cleanup_incomplete` means a detached descendant kept output pipes open after timeout; the runner closes its pipes, preserves the report, and exits nonzero, but that descendant may still be running. These are workflow states, not approval decisions.

## Trust boundary

The runner works only with local source trees. It does not check out PRs automatically and does not execute code from forks. Review any code you intend to run yourself. A memory-limited `systemd` scope is not a security sandbox.

Sensitive path components, common credential filenames, `.env` variants, and private-key suffixes are rejected, including resolved symlink targets. These include `.netrc`, `.kube/config`, `.docker/config.json`, Google Cloud configuration and application-default credentials, Azure, OCI, Alibaba Cloud, doctl, and GitHub CLI configuration, credential databases, and private-key filenames. Test environments contain only an allowlist of settings plus explicit `--env` assignments. Environment values are not printed into the report.

Reports require human review before being shared or acted on.

## Development checks

```bash
.venv/bin/python -P -m pytest tests/tools/test_review_pr.py -q
```

The `cpu-independent-review` Buildkite step runs the same suite without invoking a model.
