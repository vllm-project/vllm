# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the test-tethering pre-commit check.

The check answers one question - "does any Buildkite job (in
`.buildkite/test_areas/` or the legacy `.buildkite/test-amd.yaml`) collect
this test file?" - by parsing job `commands` as shell. The risk that
matters is a *false tether*: a misparse that invents coverage makes the gate
pass while the test still never runs, which is the exact failure the check
exists to catch. So the parser cases below pin both directions, and
`test_no_selection_matches_everything` guards the catastrophic version of
it.
"""

import textwrap
from pathlib import Path

import pytest

import tools.pre_commit.check_test_tethering as checker
from tools.pre_commit.check_test_tethering import (
    FindSelection,
    PytestSelection,
    _parse_command,
    _to_repo_relative,
    all_test_modules,
    allowlist_entries_missing_reason,
    deselected_tests,
    is_test_module,
    is_tethered,
    load_allowlist,
    load_selections,
    main,
    marker_expr_selects,
    normalize_test_path,
    run_changed_files_check,
    run_full_scan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def runs(command: str, test_file: str) -> bool:
    """True if `command` collects `test_file` (path relative to `tests/`)."""
    return any(sel.runs(test_file) for sel in _parse_command(command))


# --------------------------------------------------------------------------- #
# pytest path arguments
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("command", "test_file", "expected"),
    [
        # Directory sweeps cover everything nested underneath.
        ("pytest -v -s kernels", "kernels/test_attention.py", True),
        ("pytest -v -s kernels/", "kernels/moe/test_moe.py", True),
        ("pytest -v -s kernels", "lora/test_lora.py", False),
        # An exact file argument covers that file and nothing beside it.
        ("pytest -v -s kernels/test_a.py", "kernels/test_a.py", True),
        ("pytest -v -s kernels/test_a.py", "kernels/test_b.py", False),
        # Commands run from the repo root and from tests/ alike.
        ("pytest -v -s tests/kernels/test_a.py", "kernels/test_a.py", True),
        ("pytest -v -s ./kernels/test_a.py", "kernels/test_a.py", True),
        (
            "pytest -v -s /vllm-workspace/tests/kernels/test_a.py",
            "kernels/test_a.py",
            True,
        ),
        # A ::nodeid selector still collects the file.
        ("pytest -v -s kernels/test_a.py::test_one", "kernels/test_a.py", True),
        ("pytest -v -s kernels/test_a.py::Cls::test_one", "kernels/test_a.py", True),
        # Several positional paths, including a bare root-level file.
        ("pytest -v -s test_envs.py test_outputs.py", "test_outputs.py", True),
        ("pytest -v -s test_envs.py test_outputs.py", "test_regression.py", False),
        # A bare word is a path only when it is really a directory under tests/.
        ("pytest -v -s samplers", "samplers/test_sampler.py", True),
        # Glob path args do not cross a directory separator, matching the shell.
        ("pytest -v -s kernels/test_*.py", "kernels/test_a.py", True),
        ("pytest -v -s kernels/test_*.py", "kernels/moe/test_a.py", False),
        ("pytest -v -s kernels/test_*.py", "kernels/helper.py", False),
    ],
)
def test_pytest_path_arguments(command, test_file, expected):
    assert runs(command, test_file) is expected


# --------------------------------------------------------------------------- #
# --ignore / --deselect
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("command", "test_file", "expected"),
    [
        # --ignore removes a file from an otherwise covering sweep, in both the
        # `=` and space-separated spellings.
        ("pytest -v -s kernels --ignore=kernels/test_a.py", "kernels/test_a.py", False),
        ("pytest -v -s kernels --ignore kernels/test_a.py", "kernels/test_a.py", False),
        # ...and only that file.
        ("pytest -v -s kernels --ignore=kernels/test_a.py", "kernels/test_b.py", True),
        # --ignore of a directory removes the whole subtree.
        ("pytest -v -s kernels --ignore=kernels/moe", "kernels/moe/test_moe.py", False),
        (
            "pytest -v -s lora --ignore-glob=lora/*_tp.py",
            "lora/test_llama_tp.py",
            False,
        ),
        # --ignore-glob is a whole-path fnmatch (pytest semantics): its `*`
        # crosses `/`, so a bare `*_tp.py` drops a nested match too. A positional
        # path glob would not - that is the distinction the parser has to keep.
        ("pytest -v -s kernels --ignore-glob=*_tp.py", "kernels/test_a_tp.py", False),
        (
            "pytest -v -s kernels --ignore-glob=*_tp.py",
            "kernels/nested/test_a_tp.py",
            False,
        ),
        ("pytest -v -s kernels --ignore-glob '*_tp.py'", "kernels/test_a.py", True),
        # A node-id deselect leaves the file collected; a bare-path one does not.
        (
            "pytest -v -s kernels --deselect kernels/test_a.py::test_one",
            "kernels/test_a.py",
            True,
        ),
        (
            "pytest -v -s kernels --deselect kernels/test_a.py",
            "kernels/test_a.py",
            False,
        ),
    ],
)
def test_ignore_and_deselect(command, test_file, expected):
    assert runs(command, test_file) is expected


# --------------------------------------------------------------------------- #
# Options, env prefixes and other token noise
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("command", "test_file", "expected"),
    [
        # A -k / -m filter narrows which tests run but does not un-run the file.
        ("pytest -v -s kernels -k 'not slow'", "kernels/test_a.py", True),
        ("pytest -v -s kernels -m core_model", "kernels/test_a.py", True),
        # A value-taking option's value is never mistaken for a path.
        ("pytest -m core_model", "core_model", False),
        ("pytest -k kernels", "kernels/test_a.py", False),
        ("pytest -n 4 kernels/test_a.py", "kernels/test_a.py", True),
        # Buildkite shard flags carry a $$VAR and must not swallow the path.
        (
            (
                "pytest -v -s kernels --shard-id=$$BUILDKITE_PARALLEL_JOB "
                "--num-shards=$$BUILDKITE_PARALLEL_JOB_COUNT"
            ),
            "kernels/test_a.py",
            True,
        ),
        # A leading env-var assignment is not a path.
        (
            "VLLM_TEST_FORCE_LOAD_FORMAT=auto pytest -v -s kernels",
            "kernels/test_a.py",
            True,
        ),
        # `python -m pytest` is the same invocation.
        ("python3 -m pytest -v -s kernels/test_a.py", "kernels/test_a.py", True),
        # Quoted paths, wrapper commands and redirects all survive tokenizing.
        ("pytest -v -s 'kernels/test_a.py'", "kernels/test_a.py", True),
        ("timeout 600 pytest kernels/test_a.py", "kernels/test_a.py", True),
        ("pytest kernels/test_a.py > out.log 2>&1", "kernels/test_a.py", True),
        # Each sub-command of a compound line is classified on its own.
        ("pytest kernels/test_a.py && pytest lora/test_b.py", "lora/test_b.py", True),
        ("pytest kernels/test_a.py ; pytest lora/test_b.py", "lora/test_b.py", True),
        # An unresolvable $VAR path yields no coverage rather than a guess.
        ("pytest -v -s $TEST_TARGET", "kernels/test_a.py", False),
        # `\`-continued lines (one path per line in a yaml `|` block) are one
        # command: the indented continuation is not a match-everything path and
        # a continued --ignore still ignores.
        (
            "pytest -v -s kernels -m core_model \\\n  --ignore kernels/test_a.py",
            "lora/test_b.py",
            False,
        ),
        (
            "pytest -v -s \\\nkernels \\\n--ignore=kernels/test_a.py",
            "kernels/test_a.py",
            False,
        ),
        (
            "pytest -v -s \\\nkernels \\\n--ignore=kernels/test_a.py",
            "kernels/test_b.py",
            True,
        ),
        (
            'bash run.sh 30m "\npytest -x \\\nkernels \\\n--ignore=kernels/test_a.py"',
            "kernels/test_a.py",
            False,
        ),
        # An escaped backslash before a newline is not a continuation.
        ("pytest -v -s kernels/test_a.py \\\\\n", "lora/test_b.py", False),
    ],
)
def test_option_and_token_handling(command, test_file, expected):
    assert runs(command, test_file) is expected


# --------------------------------------------------------------------------- #
# find | xargs pytest pipelines
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("command", "test_file", "expected"),
    [
        ("find kernels -name 'test_*.py' | xargs pytest -v", "kernels/test_a.py", True),
        (
            "find kernels -name 'test_*.py' | xargs pytest -v",
            "kernels/moe/test_b.py",
            True,
        ),
        # A non-matching filename is not collected by the find expression.
        (
            "find kernels -name 'test_*.py' | xargs pytest -v",
            "kernels/helper.py",
            False,
        ),
        # -maxdepth 1 keeps direct children and drops nested ones.
        (
            "find kernels -maxdepth 1 -name 'test_*.py' | xargs pytest",
            "kernels/test_a.py",
            True,
        ),
        (
            "find kernels -maxdepth 1 -name 'test_*.py' | xargs pytest",
            "kernels/moe/test_b.py",
            False,
        ),
        # -not -name excludes its target and leaves siblings alone.
        (
            "find kernels -name 'test_*.py' -not -name 'test_skip.py' | xargs pytest",
            "kernels/test_skip.py",
            False,
        ),
        (
            "find kernels -name 'test_*.py' -not -name 'test_skip.py' | xargs pytest",
            "kernels/test_a.py",
            True,
        ),
        # The root confines the sweep.
        ("find kernels -name 'test_*.py' | xargs pytest", "lora/test_a.py", False),
        # -maxdepth is honored even when the find root is the tests/ root itself
        # ("." or "tests/"), not just a subdir.
        (
            "find . -maxdepth 1 -name 'test_*.py' | xargs pytest",
            "test_regression.py",
            True,
        ),
        (
            "find . -maxdepth 1 -name 'test_*.py' | xargs pytest",
            "v1/test_scheduler.py",
            False,
        ),
        (
            "find tests/ -maxdepth 1 -name 'test_*.py' | xargs pytest",
            "v1/test_scheduler.py",
            False,
        ),
        # -exec pytest wires the sweep just as `| xargs pytest` does.
        (
            "find compile -name 'test_*.py' -exec pytest -s -v {} \\;",
            "compile/test_a.py",
            True,
        ),
        # A pytest in a *separate* command on the line (not fed by the find) does
        # not arm the sweep - the find here is piped to `wc`.
        (
            "find kernels -name 'test_*.py' | wc -l ; pytest test_regression.py",
            "kernels/test_a.py",
            False,
        ),
        (
            "find kernels -name 'test_*.py' -delete && pytest test_regression.py",
            "kernels/test_a.py",
            False,
        ),
        # ...but only a *non-filtering* intermediate stage. `sort` reorders,
        # every match still reaches pytest.
        (
            "find kernels -name 'test_*.py' | sort | xargs pytest",
            "kernels/test_a.py",
            True,
        ),
        # `head` drops all but one match - the sweep is not fully tethered.
        (
            "find kernels -name 'test_*.py' | head -n 1 | xargs pytest",
            "kernels/test_a.py",
            False,
        ),
        (
            "find kernels -name 'test_*.py' | grep attention | xargs pytest",
            "kernels/test_a.py",
            False,
        ),
        # `xargs` runs `echo` here, not pytest - the trailing `pytest` is echo's
        # argument.
        (
            "find kernels -name 'test_*.py' | xargs echo pytest",
            "kernels/test_a.py",
            False,
        ),
        # An `-exec` with no `\;` / `+` terminator is a `find` syntax error - it
        # never runs pytest.
        (
            "find kernels -name 'test_*.py' -exec pytest {}",
            "kernels/test_a.py",
            False,
        ),
        # An `-exec pytest` with no `{}` runs only the named file for every
        # match - the matched files never reach pytest.
        (
            "find kernels -name 'test_*.py' -exec pytest test_regression.py \\;",
            "kernels/test_a.py",
            False,
        ),
        # `{}` as an option *value* (`--ignore {}`) doesn't reach pytest as a
        # test path either - only `test_regression.py` runs.
        (
            (
                "find kernels -name 'test_*.py' -exec pytest test_regression.py "
                "--ignore {} \\;"
            ),
            "kernels/test_a.py",
            False,
        ),
        # xargs value-flags with a space don't swallow the command.
        (
            "find kernels -name 'test_*.py' | xargs -0 -I {} pytest {}",
            "kernels/test_a.py",
            True,
        ),
        # `xargs env FOO=1 pytest` - xargs runs `env`, which runs pytest.
        (
            "find kernels -name 'test_*.py' | xargs env FOO=1 pytest",
            "kernels/test_a.py",
            True,
        ),
    ],
)
def test_find_pipelines(command, test_file, expected):
    assert runs(command, test_file) is expected


def test_find_pipeline_parses_as_find_selection():
    (selection,) = [
        s
        for s in _parse_command("find kernels -name 'test_*.py' | xargs pytest -v")
        if isinstance(s, FindSelection)
    ]
    assert selection.root == "kernels"
    assert selection.name_globs == ["test_*.py"]


# --------------------------------------------------------------------------- #
# Direct file runners
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("command", "test_file", "expected"),
    [
        (
            "python3 standalone_tests/lazy_imports.py",
            "standalone_tests/lazy_imports.py",
            True,
        ),
        (
            "python standalone_tests/lazy_imports.py",
            "standalone_tests/lazy_imports.py",
            True,
        ),
        # `timeout -k <grace> <dur>` wrapping a runner: the grace value must not
        # be consumed as the duration (which would hide `python`).
        (
            "timeout -k 5s 30s python standalone_tests/lazy_imports.py",
            "standalone_tests/lazy_imports.py",
            True,
        ),
        (
            "torchrun --nproc-per-node 2 distributed/test_a.py",
            "distributed/test_a.py",
            True,
        ),
        # The option's value is a count, not a path.
        ("torchrun --nproc-per-node 2 distributed/test_a.py", "2", False),
        (
            "VLLM_X=1 python3 standalone_tests/lazy_imports.py | grep -q ok",
            "standalone_tests/lazy_imports.py",
            True,
        ),
        # Only the executed script counts; the tokens after it are that script's
        # own argv. `--suffix v1` must not tether the whole tests/v1 subtree.
        (
            (
                "python3 features/tensorize_vllm_model.py --model facebook/opt-125m "
                "serialize --serialized-directory /tmp/ --suffix v1"
            ),
            "v1/test_scheduler.py",
            False,
        ),
        (
            (
                "python3 features/tensorize_vllm_model.py --model facebook/opt-125m "
                "serialize --serialized-directory /tmp/ --suffix v1"
            ),
            "features/tensorize_vllm_model.py",
            True,
        ),
        # A script named by an absolute `$VAR` path still resolves.
        (
            'python3 -m pytest -s -x "${GIT_ROOT}/tests/v1/e2e/test_x.py"',
            "v1/e2e/test_x.py",
            True,
        ),
        # `python -m <module>` runs the module, not a script - only `-m pytest`
        # collects tests. `compileall kernels` byte-compiles, it does not run.
        ("python -m compileall kernels", "kernels/test_a.py", False),
        ("python -m mypy kernels/test_a.py", "kernels/test_a.py", False),
        # `coverage run -m pytest` still resolves through to pytest.
        ("coverage run -m pytest kernels/test_a.py", "kernels/test_a.py", True),
        # `python -c '<code>' file.py` runs the code string; `file.py` is argv.
        ("python -c 'pass' kernels/test_a.py", "kernels/test_a.py", False),
        ("python -c 'import sys' kernels/test_a.py", "kernels/test_a.py", False),
        # a `-m pytest` *after* the `-c` code operand is that program's argv too.
        ("python -c 'pass' -m pytest kernels/test_a.py", "kernels/test_a.py", False),
        # ...but `-c` as the *script's* own arg still tethers the script.
        ("python kernels/test_a.py -c config.py", "kernels/test_a.py", True),
        # ...and pytest's own `-c <cfg>` (after `-m pytest`) is fine.
        ("python -m pytest kernels/test_a.py -c setup.cfg", "kernels/test_a.py", True),
    ],
)
def test_direct_runners(command, test_file, expected):
    assert runs(command, test_file) is expected


# --------------------------------------------------------------------------- #
# Commands that must contribute no coverage
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "command",
    [
        "export VLLM_WORKER_MULTIPROC_METHOD=spawn",
        "pip install pytest-timeout pytest-forked",
        "uv pip install -r requirements/test/cuda.in",
        "bash tests/does_not_exist.sh",
        "echo 'pytest kernels/test_a.py'",
        # `pytest` as an argument to another command - `echo` runs, not pytest.
        "echo pytest kernels/test_a.py",
        'pytest -v -s "unbalanced',
        # A `.sh` that is only an *argument* (Buildkite printing / copying a
        # filename) is not a script invocation.
        "echo tests/foo.sh",
        "cp scripts/run_tests.sh /tmp/",
        # A `find` whose output never reaches pytest is not a test selection.
        "find kernels -name 'test_*.py'",
        "find kernels -name 'test_*.py' | wc -l",
        "find kernels -name 'test_*.py' -delete",
        "find kernels -name 'test_*.py' | xargs echo pytest",
        "find kernels -name 'test_*.py' -exec pytest {}",
    ],
)
def test_non_test_commands_contribute_nothing(command):
    assert _parse_command(command) == [] or not any(
        sel.runs("kernels/test_a.py") for sel in _parse_command(command)
    )


# --------------------------------------------------------------------------- #
# Job-level yaml parsing
# --------------------------------------------------------------------------- #


def _write_area(tmp_path, monkeypatch, body: str):
    mod = checker
    area_dir = tmp_path / "test_areas"
    area_dir.mkdir(exist_ok=True)
    (area_dir / "synthetic.yaml").write_text(textwrap.dedent(body))
    monkeypatch.setattr(mod, "TEST_AREAS_DIR", area_dir)
    # Keep the real test-amd.yaml out of these isolated parsing tests.
    monkeypatch.setattr(mod, "TEST_AMD_YAML", tmp_path / "no-such-test-amd.yaml")
    # The yaml-error path reports a repo-relative name, so REPO_ROOT has to
    # contain the synthetic area too.
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    return load_selections()


def test_plain_step_commands_are_collected(tmp_path, monkeypatch):
    selections = _write_area(
        tmp_path,
        monkeypatch,
        """
        steps:
        - label: ":nvidia: (H200) Kernels"
          commands:
          - pytest -v -s kernels
        """,
    )
    assert is_tethered("kernels/test_a.py", selections)


def test_singular_command_key_is_collected(tmp_path, monkeypatch):
    selections = _write_area(
        tmp_path,
        monkeypatch,
        """
        steps:
        - label: "Singular"
          command: pytest -v -s kernels/test_a.py
        """,
    )
    assert is_tethered("kernels/test_a.py", selections)


def test_test_amd_yaml_coverage_counts_as_tethered(tmp_path, monkeypatch):
    """A test wired only into the legacy test-amd.yaml is still run by CI."""
    mod = checker
    (tmp_path / "test_areas").mkdir()
    amd_yaml = tmp_path / "test-amd.yaml"
    amd_yaml.write_text(
        textwrap.dedent(
            """
            steps:
            - label: ":amd: (MI300) Quantization"
              commands:
              - VLLM_TEST_FORCE_LOAD_FORMAT=auto pytest -v -s quantization/
              - pytest -v -s rocm/test_moe_weight_replay.py
            """
        )
    )
    monkeypatch.setattr(mod, "TEST_AREAS_DIR", tmp_path / "test_areas")
    monkeypatch.setattr(mod, "TEST_AMD_YAML", amd_yaml)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    selections = load_selections()
    assert is_tethered("rocm/test_moe_weight_replay.py", selections)
    assert is_tethered("quantization/test_foo.py", selections)


def test_missing_test_amd_yaml_is_not_fatal(tmp_path, monkeypatch):
    """When the migration finally deletes test-amd.yaml, the checker still runs."""
    mod = checker
    (tmp_path / "test_areas").mkdir()
    monkeypatch.setattr(mod, "TEST_AREAS_DIR", tmp_path / "test_areas")
    monkeypatch.setattr(mod, "TEST_AMD_YAML", tmp_path / "gone.yaml")
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    assert load_selections() == []


def test_job_dirs_come_from_ci_config(tmp_path, monkeypatch):
    """The pipeline directories are whatever `.buildkite/ci_config*.yaml` lists
    under `job_dirs:` - so a test wired only into e.g. `hardware_tests/` counts,
    and an unreadable config falls back to `test_areas/` alone."""
    mod = checker
    bk = tmp_path / ".buildkite"
    (bk / "test_areas").mkdir(parents=True)
    (bk / "hardware_tests").mkdir()
    (bk / "ci_config.yaml").write_text("job_dirs:\n  - .buildkite/hardware_tests\n")
    (bk / "ci_config_broken.yaml").write_text("job_dirs: [oops\n")  # ignored
    (bk / "hardware_tests" / "cpu.yaml").write_text(
        textwrap.dedent(
            """
            steps:
            - label: "CPU"
              commands:
              - pytest -v -s v1/e2e/test_cpu_thing.py
            """
        )
    )
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "TEST_AREAS_DIR", bk / "test_areas")
    monkeypatch.setattr(mod, "TEST_AMD_YAML", tmp_path / "no-amd.yaml")

    assert (bk / "hardware_tests") in checker._pipeline_job_dirs()
    assert is_tethered("v1/e2e/test_cpu_thing.py", load_selections())


def test_step_level_ignore_is_honored(tmp_path, monkeypatch):
    selections = _write_area(
        tmp_path,
        monkeypatch,
        """
        steps:
        - label: "Kernels"
          commands:
          - pytest -v -s kernels --ignore=kernels/test_a.py
        """,
    )
    assert not is_tethered("kernels/test_a.py", selections)
    assert is_tethered("kernels/test_b.py", selections)


def test_amd_mirror_only_command_is_collected(tmp_path, monkeypatch):
    """A mirror that overrides `commands` runs tests the base step never does."""
    selections = _write_area(
        tmp_path,
        monkeypatch,
        """
        steps:
        - label: ":nvidia: (H200) Base"
          commands:
          - pytest -v -s kernels/test_base.py
          mirror:
            amd:
              label: ":amd: (MI300) Base"
              commands:
              - pytest -v -s kernels/test_amd_only.py
        """,
    )
    assert is_tethered("kernels/test_base.py", selections)
    assert is_tethered("kernels/test_amd_only.py", selections)


def test_shell_script_continuation_vars_and_nesting(tmp_path, monkeypatch):
    """The v1 P/D integration scripts name their test through a `\\`-continued
    line, a literal shell var, and a nested `bash "$SCRIPT"`. Each indirection
    has to be followed or the check falsely reports the test untethered."""
    scripts = tmp_path / "tests" / "v1" / "kv_connector" / "nixl_integration"
    scripts.mkdir(parents=True)
    (scripts / "inner.sh").write_text(
        "python3 -m pytest -s -v \\\n"
        '  "${GIT_ROOT}/tests/v1/kv_connector/nixl_integration/test_inner.py"\n'
    )
    (scripts / "sweep.sh").write_text(
        'SCRIPT="v1/kv_connector/nixl_integration/inner.sh"\n'
        'IMPORT_CANARY="v1/kv_connector/nixl_integration/test_canary.py"\n'
        'LITERAL="v1/kv_connector/nixl_integration/test_not_run.py"\n'
        'python3 -m pytest -s -x "${IMPORT_CANARY}"\n'
        # single-quoted: the shell passes a literal $LITERAL, collecting nothing
        "python3 -m pytest -s -x '${LITERAL}'\n"
        'if ! env FOO=1 bash "${SCRIPT}"; then exit 1; fi\n'
    )
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "TESTS_DIR", tmp_path / "tests")

    selections = _parse_command("bash v1/kv_connector/nixl_integration/sweep.sh")

    def tethered(path):
        return any(s.runs(path) for s in selections)

    # `\`-continuation + $VAR-prefixed absolute path, resolved through a nested
    # `env FOO=1 bash "$SCRIPT"`:
    assert tethered("v1/kv_connector/nixl_integration/test_inner.py")
    # literal `VAR=path` + double-quoted `"$VAR"` (the import-canary pattern):
    assert tethered("v1/kv_connector/nixl_integration/test_canary.py")
    # single-quoted `'$VAR'` is NOT expanded by the shell, so not tethered:
    assert not tethered("v1/kv_connector/nixl_integration/test_not_run.py")


def test_bash_dash_c_does_not_follow_a_script_operand(tmp_path, monkeypatch):
    """`bash -c '<code>' foo.sh` runs the `-c` string; `foo.sh` is `$0` and is
    never executed, so its contents must not count as coverage."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "decoy.sh").write_text("pytest -v -s lora/test_decoy.py\n")
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "TESTS_DIR", tmp_path / "tests")

    with_c = _parse_command("bash -c 'echo hi' tests/decoy.sh")
    assert not any(s.runs("lora/test_decoy.py") for s in with_c)
    # ...but a plain `bash tests/decoy.sh` still follows it.
    plain = _parse_command("bash tests/decoy.sh")
    assert any(s.runs("lora/test_decoy.py") for s in plain)
    # ...and a `-c` that is the *script's* own flag (not bash's) is not `bash -c`.
    script_flag = _parse_command("bash tests/decoy.sh -c models.txt")
    assert any(s.runs("lora/test_decoy.py") for s in script_flag)
    # A `bash -c` trailing arg that looks like a command string is `$0`, not run.
    cmd_string_arg = _parse_command("bash -c 'echo ok' 'pytest lora/test_x.py'")
    assert not any(s.runs("lora/test_x.py") for s in cmd_string_arg)
    # ...but the `-c` code string *itself* is parsed - it is what runs.
    code_runs = _parse_command("bash -c 'pytest lora/test_x.py'")
    assert any(s.runs("lora/test_x.py") for s in code_runs)
    # a combined short-option group resolves the `-c` operand with `c` in any
    # position (`-ec`, `-ce`), and its trailing args are still `$0`, not run.
    for grp in ("-ec", "-ce", "-euxc"):
        assert any(
            s.runs("lora/test_x.py")
            for s in _parse_command(f"bash {grp} 'pytest lora/test_x.py'")
        )
    assert not any(
        s.runs("lora/test_x.py")
        for s in _parse_command("bash -ce 'echo ok' 'pytest lora/test_x.py'")
    )


def test_unparsable_yaml_is_fatal(tmp_path, monkeypatch):
    """Silently skipping a bad yaml would drop its coverage and report false
    untethered files, so it must fail loudly instead."""
    with pytest.raises(SystemExit):
        _write_area(tmp_path, monkeypatch, "steps: [oops\n")


def test_non_mapping_yaml_is_fatal(tmp_path, monkeypatch):
    """A yaml that parses but isn't a pipeline mapping (a bare list or scalar)
    must raise the actionable error, not crash on `.get`."""
    with pytest.raises(SystemExit):
        _write_area(tmp_path, monkeypatch, "- just\n- a\n- list\n")


# --------------------------------------------------------------------------- #
# is_test_module / path normalization
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/kernels/test_a.py", True),
        ("tests/kernels/a_test.py", True),
        ("tests/kernels/conftest.py", False),
        ("tests/kernels/__init__.py", False),
        ("tests/kernels/utils.py", False),
        ("tests/kernels/test_a.txt", False),
        ("vllm/kernels/test_a.py", False),
    ],
)
def test_is_test_module(path, expected):
    assert is_test_module(path) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("tests/kernels/test_a.py", "kernels/test_a.py"),
        ("./kernels/test_a.py", "kernels/test_a.py"),
        ("/vllm-workspace/tests/kernels/test_a.py", "kernels/test_a.py"),
        ("'kernels/test_a.py'", "kernels/test_a.py"),
        ("kernels/test_a.py::test_one", "kernels/test_a.py"),
        ("kernels/", "kernels"),
        ("${GIT_ROOT}/tests/kernels/test_a.py", "kernels/test_a.py"),
        ("$GIT_ROOT/tests/kernels/test_a.py", "kernels/test_a.py"),
    ],
)
def test_normalize_test_path(raw, expected):
    assert normalize_test_path(raw) == expected


# --------------------------------------------------------------------------- #
# Whole-tree invariants
# --------------------------------------------------------------------------- #


def test_real_tree_parses_into_selections():
    assert len(load_selections()) > 200
    assert len(all_test_modules()) > 1000


def test_no_selection_matches_everything():
    """A path arg that normalizes to '' or '.' would tether every test in the
    repo and silently disarm the gate - the worst possible misparse."""
    for selection in load_selections():
        if isinstance(selection, PytestSelection):
            offenders = [
                p
                for p in selection.included_paths
                if normalize_test_path(p) in ("", ".")
            ]
            assert not offenders, f"match-everything pytest arg: {offenders}"
        else:
            assert normalize_test_path(selection.root) not in ("", ".")


def test_tethering_is_deterministic():
    selections = load_selections()
    modules = all_test_modules()[:200]
    first = [is_tethered(m, selections) for m in modules]
    assert first == [is_tethered(m, load_selections()) for m in modules]


def test_allowlist_entries_are_well_formed():
    allowlist = load_allowlist()
    assert allowlist, "allowlist should not be empty while gaps remain"
    assert all(is_test_module(path.partition("::")[0]) for path in allowlist)
    assert all(not path.startswith("/") for path in allowlist)


def test_real_allowlist_entries_all_have_a_reason():
    assert allowlist_entries_missing_reason() == []


def test_bare_allowlist_entry_is_flagged(tmp_path, monkeypatch):
    allowlist = tmp_path / "allowlist.txt"
    allowlist.write_text(
        "tests/a/test_ok.py  # torchrun multi-GPU, no job\n"
        "tests/b/test_bare.py\n"
        "  # a standalone comment line is fine\n"
    )
    monkeypatch.setattr(checker, "ALLOWLIST_PATH", allowlist)
    assert allowlist_entries_missing_reason() == ["tests/b/test_bare.py"]


def test_real_tree_has_no_unallowlisted_gaps():
    """Every test module is either collected by a job or allowlisted.

    Deliberately non-strict: a stale allowlist entry is advisory by design, so
    asserting `strict=True` here would make unrelated allowlist cleanup block
    CI - the exact behaviour the two-mode design avoids.
    """
    assert run_full_scan(load_selections(), load_allowlist(), strict=False) == 0


# --------------------------------------------------------------------------- #
# CLI behaviour
# --------------------------------------------------------------------------- #


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """Point the module at a throwaway tree so the changed-files path can be
    exercised without writing test files into the real repo."""
    mod = checker
    (tmp_path / "tests" / "kernels").mkdir(parents=True)
    (tmp_path / "tests" / "kernels" / "test_new.py").write_text("def test_x(): pass\n")
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "TESTS_DIR", tmp_path / "tests")
    monkeypatch.setattr(mod, "ALLOWLIST_PATH", tmp_path / "allowlist.txt")
    # The throwaway tree is not a git checkout, so the tracked-file inventory
    # has to be stubbed rather than shelled out.
    monkeypatch.setattr(mod, "all_test_modules", lambda: ["tests/kernels/test_new.py"])
    return tmp_path


def test_untethered_changed_file_fails(fake_repo, capsys):
    rc = run_changed_files_check(["tests/kernels/test_new.py"], [], set())
    assert rc == 1
    assert "is not run by any Buildkite job" in capsys.readouterr().out


def test_tethered_changed_file_passes(fake_repo):
    selections = _parse_command("pytest -v -s kernels")
    assert (
        run_changed_files_check(["tests/kernels/test_new.py"], selections, set()) == 0
    )


def test_allowlisted_changed_file_passes(fake_repo):
    allowlist = {"tests/kernels/test_new.py"}
    assert run_changed_files_check(["tests/kernels/test_new.py"], [], allowlist) == 0


def test_non_test_and_missing_paths_are_ignored(fake_repo):
    paths = ["tests/kernels/conftest.py", "vllm/config.py", "tests/kernels/gone.py"]
    assert run_changed_files_check(paths, [], set()) == 0


def test_stale_allowlist_entries_are_advisory_but_reported(fake_repo, capsys):
    """Dangling entries must not block an unrelated PR, but they have to be
    printed - the hook sets `verbose: true` so a passing run still shows them."""
    allowlist = {"tests/kernels/gone.py"}
    rc = run_full_scan(_parse_command("pytest -v -s kernels"), allowlist, strict=False)
    out = capsys.readouterr().out
    assert rc == 0
    assert "no longer exists" in out


def test_stale_allowlist_entries_are_fatal_under_all(fake_repo, capsys):
    allowlist = {"tests/kernels/gone.py"}
    rc = run_full_scan(_parse_command("pytest -v -s kernels"), allowlist, strict=True)
    assert rc == 1
    assert "no longer exists" in capsys.readouterr().out


def test_now_tethered_allowlist_entry_is_reported(fake_repo, capsys):
    allowlist = {"tests/kernels/test_new.py"}
    rc = run_full_scan(_parse_command("pytest -v -s kernels"), allowlist, strict=True)
    assert rc == 1
    assert "is now tethered" in capsys.readouterr().out


def test_main_passes_a_tethered_file(monkeypatch):
    """The CLI's normal pre-commit path: a tethered file exits 0.

    `--all` is not asserted here on purpose - it implies `strict=True`, so a
    stale allowlist entry would turn unrelated cleanup into a CI failure.
    """
    monkeypatch.setattr(
        "sys.argv",
        ["check_test_tethering.py", "tests/tools/test_check_test_tethering.py"],
    )
    assert main() == 0


def test_main_flags_an_untethered_file(monkeypatch):
    # Must be named like a test module, or the check correctly skips it.
    orphan = REPO_ROOT / "tests" / "test_tethering_probe_orphan.py"
    orphan.write_text("def test_x(): pass\n")
    monkeypatch.setattr("sys.argv", ["check_test_tethering.py", str(orphan)])
    try:
        assert main() == 1
    finally:
        orphan.unlink()


def test_to_repo_relative_accepts_absolute_paths():
    absolute = str(REPO_ROOT / "tests" / "kernels" / "test_a.py")
    assert _to_repo_relative(absolute) == "tests/kernels/test_a.py"


# --------------------------------------------------------------------------- #
# Marker filters
# --------------------------------------------------------------------------- #


def test_marker_expression_is_kept_without_changing_collection():
    (selection,) = _parse_command("pytest -v -s kernels -m 'not core_model'")
    assert isinstance(selection, PytestSelection)
    assert selection.marker_expr == "not core_model"
    assert selection.runs("kernels/test_a.py")


@pytest.mark.parametrize(
    ("expr", "marks", "expected"),
    [
        ("core_model", [("core_model", {})], True),
        ("core_model", [("cpu_test", {})], False),
        ("not core_model", [], True),
        # A bare name matches the marker whatever its arguments are.
        ("distributed", [("distributed", {"num_gpus": 4})], True),
        ("distributed(num_gpus=2)", [("distributed", {"num_gpus": 2})], True),
        ("distributed(num_gpus=2)", [("distributed", {"num_gpus": 4})], False),
        ("distributed(num_gpus=2)", [("distributed", {})], False),
        (
            "distributed(num_gpus=1) or distributed(num_gpus=2)",
            [("distributed", {"num_gpus": 2})],
            True,
        ),
        (
            "split(group=0) and not core_model",
            [("split", {"group": 0}), ("core_model", {})],
            False,
        ),
        ("(not slow_test) and (not distributed)", [("slow_test", {})], False),
    ],
)
def test_marker_expression_evaluation(expr, marks, expected):
    assert marker_expr_selects(expr, marks) is expected


@pytest.mark.parametrize(
    ("expr", "marks"),
    [
        ("$MARKERS", []),
        ("core_model and", []),
        ("core_model cpu_test", []),
        ("distributed(num_gpus=N)", [("distributed", {"num_gpus": 2})]),
        # A marker argument that is not a literal in the test source.
        ("distributed(num_gpus=2)", [("distributed", {"num_gpus": checker._DYNAMIC})]),
    ],
)
def test_undecidable_marker_expression_raises(expr, marks):
    """Callers treat these as "selects the test": guessing `False` would
    report tests that do run."""
    with pytest.raises(ValueError):
        marker_expr_selects(expr, marks)


_MARKED_MODULE = textwrap.dedent(
    """\
    import pytest
    from tests.utils import multi_gpu_test

    CORE = pytest.param(1, marks=pytest.mark.core_model)

    def test_unmarked(): ...

    @pytest.mark.core_model
    def test_marked(): ...

    @pytest.mark.skipif(True, reason="x")
    @pytest.mark.parametrize("x", [1, (-2, "a")])
    def test_literal_params(x): ...

    @pytest.mark.parametrize("x", [pytest.param(1, marks=pytest.mark.core_model)])
    def test_param_marks(x): ...

    @pytest.mark.parametrize("x", [CORE, *OTHERS])
    def test_named_params(x): ...

    @pytest.mark.parametrize("x", CASES)
    def test_named_argvalues(x): ...

    @multi_gpu_test(num_gpus=2)
    def test_helper_decorator(): ...

    class TestMarked:
        pytestmark = [pytest.mark.core_model]
        def test_method(self): ...

    @pytest.mark.slow_test
    class TestUnselected:
        async def test_method(self): ...

    class TestDerived(Base):
        def test_method(self): ...

    class TestNotCollected:
        __test__ = False
        def test_method(self): ...
    """
)


def _write_module(repo: Path, source: str) -> str:
    (repo / "tests" / "kernels" / "test_new.py").write_text(source)
    return "tests/kernels/test_new.py"


def test_tests_no_marker_filter_selects_are_reported(fake_repo):
    """Only tests whose markers are certain are reported: a helper decorator,
    a base class, or a name standing for `pytest.param(marks=...)` could each
    add `core_model`."""
    path = _write_module(fake_repo, _MARKED_MODULE)
    selections = _parse_command("pytest -v -s kernels -m core_model")
    assert list(deselected_tests(path, selections)) == [
        f"{path}::test_unmarked",
        f"{path}::test_literal_params",
        f"{path}::TestUnselected::test_method",
    ]


@pytest.mark.parametrize(
    "other_job",
    [
        "pytest -v -s kernels/test_new.py",
        "pytest -v -s kernels -m 'not core_model'",
        # Commands whose files this check cannot name may run any of them.
        "find kernels -name 'test_*.py' | grep -v slow | xargs pytest -v -s",
        "pytest -v -s kernels/${SUITE}.py",
        'for f in kernels/test_*.py; do pytest -v -s "$f"; done',
        "uv run pytest -v -s kernels",
    ],
)
def test_a_second_job_that_may_run_the_test_reports_nothing(fake_repo, other_job):
    path = _write_module(fake_repo, _MARKED_MODULE)
    selections = [
        *_parse_command("pytest -v -s kernels -m core_model"),
        *_parse_command(other_job),
    ]
    assert deselected_tests(path, selections) == {}


@pytest.mark.parametrize(
    "module",
    [
        "pytestmark = [pytest.mark.cpu_test] if FLAG else []\ndef test_x(): ...",
        "pytestmark = []\npytestmark.append(pytest.mark.core_model)\ndef test_x(): ...",
        (
            "pytestmark = pytest.mark.a\npytestmark = pytest.mark.core_model\n"
            "def test_x(): ..."
        ),
        "from tests.marks import pytestmark\ndef test_x(): ...",
        # A fixture's params can carry marks for every test that uses it.
        (
            "@pytest.fixture(params=[pytest.param(1, marks=pytest.mark.core_model)])\n"
            "def server(request): ...\ndef test_x(server): ..."
        ),
    ],
)
def test_markers_set_outside_the_test_report_nothing(fake_repo, module):
    path = _write_module(fake_repo, f"import pytest\n{module}\n")
    selections = _parse_command("pytest -v -s kernels -m core_model")
    assert deselected_tests(path, selections) == {}


@pytest.mark.parametrize(
    "conftest",
    [
        "@pytest.fixture(params=CASES)\ndef server(request): ...",
        "def pytest_generate_tests(metafunc): ...",
    ],
)
def test_conftest_that_can_parametrize_reports_nothing(fake_repo, conftest, capsys):
    (fake_repo / "tests" / "conftest.py").write_text(f"import pytest\n{conftest}\n")
    selections = _parse_command("pytest -v -s kernels -m core_model")
    assert deselected_tests("tests/kernels/test_new.py", selections) == {}
    assert run_full_scan(selections, set(), strict=False) == 0
    assert "`-m` filters were not checked" in capsys.readouterr().out


def test_unresolved_pytest_command_is_noted(fake_repo, capsys):
    selections = _parse_command("pytest -v -s kernels/${SUITE}.py")
    assert run_full_scan(selections, {"tests/kernels/test_new.py"}, strict=False) == 0
    assert "`-m` filters were not checked" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [
        "find kernels -name 'test_*.py' | xargs pytest -v -s",
        "find kernels -name 'test_*.py' | sort | xargs -r pytest -m 'not core_model'",
    ],
)
def test_find_sweep_that_feeds_pytest_is_resolved(command):
    assert not any(map(checker._is_unresolved, _parse_command(command)))


def test_deselected_test_fails_both_modes_until_allowlisted(fake_repo, capsys):
    selections = _parse_command("pytest -v -s kernels -m core_model")
    path = "tests/kernels/test_new.py"
    node = f"{path}::test_x"

    assert run_changed_files_check([path], selections, set()) == 1
    assert run_full_scan(selections, set(), strict=False) == 1
    assert (
        capsys.readouterr().out.count(
            f"error: {node} runs in no Buildkite job: only collected with "
            "`-m core_model`"
        )
        == 2
    )

    assert run_changed_files_check([path], selections, {node}) == 0
    assert run_full_scan(selections, {node}, strict=True) == 0
    # A file-level entry covers its tests in both modes as well.
    assert run_changed_files_check([path], selections, {path}) == 0
    assert run_full_scan(selections, {path}, strict=False) == 0


def test_stale_deselected_allowlist_entry_is_reported(fake_repo, capsys):
    """A `path::test` entry goes stale once a job selects the test."""
    allowlist = {"tests/kernels/test_new.py::test_x"}
    assert run_full_scan(_parse_command("pytest -v -s kernels"), allowlist, strict=True)
    assert "test_x is no longer deselected" in capsys.readouterr().out
    # With no job collecting the file, only the untethered error applies.
    run_full_scan([], allowlist, strict=False)
    assert "no longer deselected" not in capsys.readouterr().out
