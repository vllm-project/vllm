# tests

- **Design before you write.** Decide what the module is for, its I/O
  contract, what failure you are guarding against, and the cheapest level that
  reproduces it. Assert observable outcomes through public APIs and state why
  in the name or docstring; skip trivial wiring.
- **Reuse and minimize.** Extend existing test files, `conftest.py` fixtures,
  and helpers; add a new file only when no nearby suite fits. One behavior per
  test with the smallest setup that triggers it; if the test diff dwarfs the
  code change, cut scope.
- **No one-off kernel benchmarks here.** Put kernel perf work in
  `benchmarks/kernels/`; prove correctness in existing pytest suites. For
  model-affecting changes, run evals (search `tests/evals/` or use
  `vllm bench`) and include results in the PR.
- **Test real objects on the lightest real path.** Construct vLLM objects with
  their real constructors; do not stand them in with `SimpleNamespace` or
  `MagicMock`, set private attributes, or patch methods to reach a state. For
  unit tests that need a `ModelConfig` or `VllmConfig` without downloading a
  checkpoint, use `create_test_model_config` or `create_test_vllm_config`
  (search for `def create_test_model_config`). Mock only external services.
  Pick the cheapest setup that exercises the change: a layer or kernel test
  does not need `vllm_runner`, and single-rank parallel state is enough when
  parallelism is irrelevant. A fix to user-visible behavior needs at least one
  regression test through `LLM` (`vllm_runner`) or `RemoteOpenAIServer`, with
  real weights when loading is involved. A test that only asserts
  `assert_called*` or "no exception" guards nothing.
- **Show the failure before the fix.** When the bug is reproducible, run the new
  test on the base commit (rebuild if the fix touches `csrc/`) and confirm it
  fails for the reported reason, then passes with the fix. Paste both commands
  and the relevant output in the PR; "fails before" without output is not
  evidence.
- **Never buy a green CI.** Do not add `flaky`/reruns, retry loops, `skip`,
  `xfail`, lowered thresholds, wider `atol`/`rtol`, or deletions to make a test
  pass. Find out whether the failure is caused by your change or also happens
  on main (`.buildkite/scripts/rerun-test.sh`,
  `docs/contributing/ci/failures.md`); the only exception is
  `xfail(strict=True)` linking an open issue for a bug on main.
- **Deterministic and exact by construction.** Use greedy or seeded sampling.
  Assert equality where the result is exact (a change that must not alter
  output is compared against the code it replaces, not another reference), and
  keep tolerances as tight as the math allows. vLLM is not batch invariant by default: batch size, chunked
  prefill, prefix caching, backend, and TP size can flip greedy tokens, so
  compare against a reference with `check_logprobs_close` /
  `check_embeddings_close`, or require `VLLM_BATCH_INVARIANT=1` for exact
  equality. Never synchronize with a fixed `sleep`; poll an explicit condition
  with a timeout, and force race orderings with events.
- **No personal-account checkpoints.** Tests must not load models from
  personal Hugging Face accounts; see `docs/contributing/model/tests.md`
  (Model loading) for moving them into the `vllm` org.
- **Server tests go in `tests/entrypoints/e2e/`.** A test that launches an
  API server (`RemoteOpenAIServer`) lives there; every other frontend test
  lives in `tests/entrypoints/unit_tests/`, and the two trees mirror each
  other. CI runs `e2e/` against both the Python and the Rust frontend. When
  the Rust frontend does not support what a test exercises, mark the module,
  test, or parameter `@pytest.mark.skip_rust_frontend("<what is missing>")`
  instead of excluding it in YAML. This states a feature gap; it is not a way
  to skip a failure.
- **Make sure CI runs it.** A test no step in `.buildkite/test_areas/*.yaml`
  selects never runs, which looks like passing. Check that the step's
  `commands` and pytest markers (`core_model`, `slow_test`, `distributed`)
  select the test and its `source_file_dependencies` cover the changed files;
  update the step if not. When a command names more than one test path
  (including `--ignore` / `--deselect`), write it as a `>-` block with
  `pytest -v -s` on the first line and one path per line, so concurrent PRs
  adding tests do not conflict on the same line.
- **A specialized decode belongs in the shared suite.** An AMD
  `specialized_decode/` or `mono/` package under `vllm/models/` replaces a
  whole decoder layer, so a tolerance its own test picks proves little.
  Subclass `DecodeNumerics` and name the package in the subclass body: the
  suite then derives the float64 reference and the error bound from the
  arithmetic the model declares. A package with no such test fails the
  `Decode Numerics Coverage` step;
  `docs/contributing/model/specialized_decode_numerics.md` is the how-to.
  `.buildkite/decode_numerics_allowlist.txt` holds the pre-existing gaps, not
  new ones: adding a line there, or adding this package's name to
  `KNOWN_GAPS` in `tests/tools/test_check_decode_numerics.py`, to turn a red
  step green instead of writing the adapter is exactly what "Never buy a
  green CI" above forbids. Both lists only ever shrink.
