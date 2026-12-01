# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that test files are wired into ("tethered to") the Buildkite CI.

A test file is *tethered* when at least one Buildkite job actually collects it -
some job's `commands` run `pytest` (or `python` / `torchrun`, or a
`find ... | xargs pytest` pipeline) over a path that includes the file. A test
that is collected by no job silently never runs: it passes review, merges, and
rots.

How it works
------------
1. Parse every job in every Buildkite pipeline yaml (and each `mirror.amd`
   sub-step), and turn each shell command into a `Selection` describing
   which test files it runs. The pipeline directories are read from
   `.buildkite/ci_config*.yaml` (`job_dirs:`) - currently `test_areas/`,
   `hardware_tests/` and `intel_jobs/` across the CUDA, ROCm and Intel
   pipelines - plus the legacy `.buildkite/test-amd.yaml`.
2. Build the inventory of test files under `tests/`.
3. A file is a problem if no selection runs it and it is not in the allowlist
   (`tools/pre_commit/test_tethering_allowlist.txt` - the set of pre-existing
   gaps, which is only ever meant to shrink). Every allowlist entry must carry a
   trailing `# <reason>`; a bare path line is itself an error.
4. A collected file can still hold tests that never run: when every job that
   collects it passes `-m <expr>`, a test none of those expressions selects
   is reported as `path::test`. Markers are read from the source, and a test
   whose markers are not certain from it counts as run (`deselected_tests`).

Modes
-----
* **changed-files** (default): pre-commit passes the changed test files as
  arguments; each one must be tethered or allowlisted.
* **full scan**: `--all`, or automatically whenever the change set touches a
  pipeline yaml or the allowlist itself - because editing a job command can
  orphan a test that is not otherwise in the diff. The full scan also reports
  allowlist entries that have since become tethered, or whose file is gone, so
  the list stays honest.

Coverage from *any* of those pipelines counts - the question is "does some
Buildkite job run this test", not "which pipeline". `test-amd.yaml` is being
folded into `test_areas/` a group at a time; when it is gone the checker stops
parsing it automatically.

Usage::

    python tools/pre_commit/check_test_tethering.py [FILES...]
    python tools/pre_commit/check_test_tethering.py --all
"""

import argparse
import ast
import fnmatch
import functools
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import regex as re
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILDKITE_DIR = REPO_ROOT / ".buildkite"
# Fallback pipeline dir, always parsed even if ``ci_config*.yaml`` can't be read.
TEST_AREAS_DIR = BUILDKITE_DIR / "test_areas"
# The legacy hand-maintained AMD pipeline. It is being migrated into
# ``test_areas/`` piecemeal; until that finishes, a test wired only into this
# file is still genuinely run by CI, so it counts as tethered. When the file is
# removed, ``_pipeline_yaml_paths()`` stops appending it automatically.
TEST_AMD_YAML = BUILDKITE_DIR / "test-amd.yaml"
TESTS_DIR = REPO_ROOT / "tests"
ALLOWLIST_PATH = Path(__file__).resolve().parent / "test_tethering_allowlist.txt"

# `pytest` options that take a value in the *next* token, so that token must not
# be mistaken for a test path (e.g. `-k expr`, `--shard-id 3`). Options that only
# ever take their value with `=` (`--cov=...`) don't belong here - a bare
# `--cov` takes no value and would wrongly swallow the following test path.
PYTEST_OPTIONS_WITH_VALUE = {
    "-k", "-m", "-p", "-n", "-c", "-o", "-W", "-r",
    "--shard-id", "--num-shards", "--dist", "--durations", "--maxfail",
    "--timeout", "--rootdir", "--junitxml", "--tb",
}  # fmt: skip

# `pytest` options whose value is a path that is *removed* from collection at
# file granularity. ``--ignore`` takes a path prefix; ``--ignore-glob`` takes a
# glob that pytest matches against the whole path with ``fnmatch`` (so its ``*``
# *does* cross a ``/``), which is why the two are modelled separately.
PYTEST_IGNORE_OPTIONS = {"--ignore", "--ignore-glob"}

# `--deselect` takes a value too, but it removes individual node IDs - a file
# with one parametrization deselected is still collected and still "run".
PYTEST_DESELECT_OPTION = "--deselect"

PYTEST_COMMANDS = {"pytest", "py.test"}

# A leading ``$VAR/`` or ``${VAR}/`` path prefix - CI shell scripts routinely
# name a test by an absolute path rooted at a shell var
# (``"${GIT_ROOT}/tests/v1/..."``). The prefix is dropped before the path is
# interpreted; an unresolved ``$`` anywhere else still makes the token unusable.
_LEADING_VAR_PREFIX = re.compile(r"^\$\{?\w+\}?/")

# Commands that execute a Python file directly. Only the *first* path argument is
# the script that runs; everything after it is that script's own argv, not more
# test files (``python tensorize.py --suffix v1`` runs one file, not ``tests/v1``).
FILE_RUNNER_COMMANDS = {"python", "python3", "torchrun", "coverage"}


# --------------------------------------------------------------------------- #
# Shell-token helpers
# --------------------------------------------------------------------------- #


def _is_env_assignment(token: str) -> bool:
    """True for a leading `FOO=bar` shell env-var assignment - the kind some
    commands put before `pytest` (`VLLM_TEST_FORCE_LOAD_FORMAT=auto pytest`).
    """
    if "=" not in token:
        return False
    name = token.split("=", 1)[0]
    return bool(name) and name.replace("_", "").isupper()


def normalize_test_path(raw: str) -> str:
    """Reduce a path as it appears in a command to one comparable form:
    relative to `tests/`, no surrounding quotes, no `::nodeid` selector, no
    trailing slash.

    Commands run from either the repo root or from `tests/`, so both a
    `tests/` and a `/vllm-workspace/tests/` prefix are stripped, as is a
    leading `$VAR/` (`"${GIT_ROOT}/tests/..."`).
    """
    path = raw.strip().strip("'\"")
    path = path.split("::", 1)[0]
    path = _LEADING_VAR_PREFIX.sub("", path)
    for prefix in ("./", "tests/", "/vllm-workspace/tests/"):
        if path.startswith(prefix):
            path = path[len(prefix) :]
    return path.rstrip("/")


def _token_is_test_path(token: str) -> bool:
    """True if a shell token is a path argument rather than a flag, an env-var
    assignment, a Buildkite `$VAR`, or a `-m` / `-k` expression value.

    A token with a `/` or a `.py` ending is always a path. A bare word
    (`samplers`) only counts if it is really a directory under `tests/`. A
    leading `$VAR/` is dropped first, but a `$` anywhere else means the token
    can't be resolved to a known path.
    """
    if not token or token.startswith("-"):
        return False
    if _is_env_assignment(token):
        return False
    token = _LEADING_VAR_PREFIX.sub("", token)
    if "$" in token:
        return False
    if "/" in token or token.endswith(".py"):
        return True
    return (TESTS_DIR / normalize_test_path(token)).is_dir()


def _path_is_within(parent: str, path: str) -> bool:
    """True if `path` is `parent` itself or nested underneath it. A `''` /
    `'.'` parent (a command run with no path arg) contains everything."""
    if parent in ("", "."):
        return True
    return path == parent or path.startswith(parent + "/")


def _glob_match_path(pattern: str, path: str) -> bool:
    """Like `fnmatch.fnmatch`, but `*` and `?` do not match across a
    `/` - the way the shell and `pytest` treat an unexpanded glob path
    argument (`kernels/test_foo_*.py` selects one directory, not the tree).
    A `**` component keeps the cross-separator meaning."""
    if not any(ch in pattern for ch in "*?["):
        return pattern == path
    if "**" in pattern:
        return fnmatch.fnmatch(path, pattern)
    pattern_parts = pattern.split("/")
    path_parts = path.split("/")
    return len(pattern_parts) == len(path_parts) and all(
        fnmatch.fnmatch(part, glob) for part, glob in zip(path_parts, pattern_parts)
    )


# --------------------------------------------------------------------------- #
# Selections - "which test files does this command run?"
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class PytestSelection:
    """A `pytest`-style command: run everything under `included_paths`
    except what an `--ignore` (path prefix) or `--ignore-glob` (whole-path
    `fnmatch`) removes. `marker_expr` is its `-m` expression, which
    narrows the collected files to some of their tests."""

    included_paths: list[str] = field(default_factory=list)
    ignored_paths: list[str] = field(default_factory=list)
    ignored_globs: list[str] = field(default_factory=list)
    marker_expr: str | None = None

    def runs(self, test_file: str) -> bool:
        included = any(self._arg_covers(arg, test_file) for arg in self.included_paths)
        if not included:
            return False
        if any(self._arg_covers(arg, test_file) for arg in self.ignored_paths):
            return False
        # `--ignore-glob` is a plain `fnmatch` over the whole path - `*_tp.py`
        # drops `kernels/nested/test_a_tp.py`, unlike a positional glob arg.
        return not any(
            fnmatch.fnmatch(test_file, normalize_test_path(glob))
            for glob in self.ignored_globs
        )

    @staticmethod
    def _arg_covers(path_arg: str, test_file: str) -> bool:
        """True if a single pytest path argument selects `test_file` - by
        exact match, by being a parent directory, or as a glob."""
        path_arg = normalize_test_path(path_arg)
        if _path_is_within(path_arg, test_file):
            return True
        return _glob_match_path(path_arg, test_file)


@dataclass(slots=True)
class FindSelection:
    """A `find <root> -name ... [-not -name ...] [-maxdepth N] | xargs pytest`
    pipeline. `pytest` runs one file per `find` hit, so the `find`
    expression alone defines the selected set."""

    root: str
    name_globs: list[str] = field(default_factory=list)
    exclude_name_globs: list[str] = field(default_factory=list)
    max_depth: int | None = None

    def runs(self, test_file: str) -> bool:
        root = normalize_test_path(self.root)
        if not _path_is_within(root, test_file):
            return False

        # `find <root>` puts a direct child at depth 1, whether <root> is a real
        # subdir ("compile") or the tests/ root itself ("" / ".").
        below = test_file if root in ("", ".") else test_file[len(root) :]
        depth_below_root = below.lstrip("/").count("/") + 1
        if self.max_depth is not None and depth_below_root > self.max_depth:
            return False

        filename = test_file.rsplit("/", 1)[-1]
        if self.name_globs and not _glob_any(filename, self.name_globs):
            return False
        return not _glob_any(filename, self.exclude_name_globs)


Selection = PytestSelection | FindSelection


def _glob_any(name: str, globs: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, glob) for glob in globs)


# --------------------------------------------------------------------------- #
# Parsing CI commands into selections
# --------------------------------------------------------------------------- #


def _parse_pytest_command(tokens: list[str]) -> PytestSelection:
    """Read a `pytest ...` invocation's tokens into a `PytestSelection`.

    Positional path args are the included paths; `--ignore` values (and a
    bare-path `--deselect`) are ignored paths, `--ignore-glob` values are
    ignored globs. Value-taking options and their values, and every other flag,
    are skipped. A `-m` expression is kept for `deselected_tests`; it does
    not change which files the command collects. `-k` is not modelled.
    """
    selection = PytestSelection()

    # Advance past the pytest token itself (and any env-var / wrapper prefix).
    tokens = iter(tokens)
    for token in tokens:
        if token in PYTEST_COMMANDS:
            break

    for token in tokens:
        opt, eq, inline = token.partition("=")
        if opt in PYTEST_IGNORE_OPTIONS:
            value = inline if eq else next(tokens, "")
            if opt == "--ignore-glob":
                selection.ignored_globs.append(value)
            else:
                selection.ignored_paths.append(value)
        elif opt == PYTEST_DESELECT_OPTION:
            value = inline if eq else next(tokens, "")
            # A `path::node_id` deselect leaves the file collected; only a
            # bare-path deselect removes anything at file granularity.
            if value and "::" not in value:
                selection.ignored_paths.append(value)
        elif token == "-m":
            selection.marker_expr = next(tokens, None)
        elif token in PYTEST_OPTIONS_WITH_VALUE:
            next(tokens, None)  # consume and discard the option's value
        elif token.startswith("-"):
            continue
        elif _token_is_test_path(token):
            selection.included_paths.append(token)

    return selection


def _parse_find_command(tokens: list[str]) -> FindSelection | None:
    """Read a `find <root> -name ...` command's tokens into a
    `FindSelection`, or return `None` if there is no usable `find`."""
    if "find" not in tokens:
        return None

    root: str | None = None
    name_globs: list[str] = []
    exclude_name_globs: list[str] = []
    max_depth: int | None = None

    tokens = iter(tokens[tokens.index("find") + 1 :])
    negated = False
    for token in tokens:
        if token in ("-not", "!"):
            negated = True
            continue
        if token in ("-name", "-iname"):
            glob = next(tokens, "").strip("'\"")
            (exclude_name_globs if negated else name_globs).append(glob)
        elif token == "-maxdepth":
            depth = next(tokens, "")
            max_depth = int(depth) if depth.isdigit() else None
        elif (
            root is None and not token.startswith("-") and token not in PYTEST_COMMANDS
        ):
            root = token
        negated = False

    if root is None:
        return None
    return FindSelection(root, name_globs, exclude_name_globs, max_depth)


def _dash_c_code_operand(tokens: list[str]) -> str | None:
    """For `bash -c '<code>' [$0] [args]` / `sh -c ...` / a combined short
    group with `c` anywhere in it (`-ec`, `-ce`, `-euxc`), the `<code>`
    string the shell runs. `None` when this is not a `-c` invocation (plain
    `bash script.sh` / `bash -x script.sh`). Everything after the code
    operand is a positional parameter (`$0`, `$1`, ...), not a script or
    command that executes."""
    if not tokens or tokens[0].rsplit("/", 1)[-1] not in ("bash", "sh"):
        return None
    for i, token in enumerate(tokens[1:], start=1):
        if not token.startswith("-"):
            return None  # script operand reached; a later `-c` is *its* flag
        # a short-option group (single dash) with `c` among its flags.
        if not token.startswith("--") and "c" in token[1:]:
            return tokens[i + 1] if i + 1 < len(tokens) else None
    return None


def _parse_shell_script(tokens: list[str], visited: set[str]) -> list[Selection]:
    """Follow a `bash tests/foo.sh` command: read the script and parse the
    pytest / runner lines inside it. `visited` stops a script that (directly or
    otherwise) refers back to itself; nesting is one level deep in practice.
    """
    if _dash_c_code_operand(tokens) is not None:
        return []  # the `-c` code string is parsed by the caller, not a file
    script_arg = next((t for t in tokens if t.endswith(".sh")), None)
    if script_arg is None:
        return []

    rel = script_arg.strip().strip("'\"").replace("/vllm-workspace/", "")
    rel = rel.replace("vllm-workspace/", "").removeprefix("./").removeprefix("/")
    candidates = [REPO_ROOT / rel, TESTS_DIR / normalize_test_path(rel)]
    script_path = next((p for p in candidates if p.is_file()), None)
    if script_path is None or str(script_path) in visited:
        return []
    visited.add(str(script_path))

    # Join `\`-continued lines (a `pytest ... \` with its path on the next line
    # is common), then track literal `VAR=value` assignments so a later
    # `pytest "$VAR"` - the import-canary pattern - resolves to a real path.
    text = script_path.read_text().replace("\\\n", " ")
    var_values: dict[str, str] = {}
    selections: list[Selection] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        assignment = re.match(r"^(\w+)=(\S+)$", line)
        if assignment:
            var_values[assignment.group(1)] = assignment.group(2).strip("'\"")
            continue
        if var_values:
            line = _expand_vars(line, var_values)
        selections.extend(_parse_command(line, visited))
    return selections


def _expand_vars(line: str, var_values: dict[str, str]) -> str:
    """Substitute known `$VAR` / `${VAR}` in a script line - but not inside
    single quotes, where the shell does not expand (`pytest '$X'` passes a
    literal `$X`, collecting nothing)."""

    def sub(segment: str) -> str:
        return re.sub(
            r"\$\{(\w+)\}|\$(\w+)",
            lambda m: var_values.get(m.group(1) or m.group(2), m.group(0)),
            segment,
        )

    # Splitting on `'`: even-indexed segments are outside single quotes, odd are
    # inside. (A `'` within double quotes splits wrongly, but that only ever
    # drops a substitution - the safe direction.)
    parts = line.split("'")
    return "'".join(sub(p) if i % 2 == 0 else p for i, p in enumerate(parts))


# Shell tokens (or runs of them) that separate one sub-command from the next.
_SHELL_SEP_CHARS = set("|&;()<>")
_RUNNER_KEYWORDS = PYTEST_COMMANDS | FILE_RUNNER_COMMANDS

# Tokens that can precede the real command word without being it.
_COMMAND_WRAPPERS = {"if", "!", "then", "time", "exec", "nice", "command", "builtin"}


def _effective_command_index(tokens: list[str]) -> int:
    """Index of the token that names the command actually executed, past leading
    `FOO=bar` assignments and simple wrappers - `if ! env FOO=1 bash x.sh`
    resolves to the `bash`, so `echo x.sh` stays `echo` and is not
    followed. Returns `len(tokens)` when nothing executable is left."""
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if _is_env_assignment(token) or token in _COMMAND_WRAPPERS:
            i += 1
        elif token == "env":
            i += 1
            while i < len(tokens) and (
                _is_env_assignment(tokens[i]) or "$" in tokens[i] or tokens[i] == "-"
            ):
                i += 1
        elif token == "timeout" and i + 1 < len(tokens):
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                # `-k` / `--kill-after` / `-s` / `--signal` take a value.
                if tokens[i] in ("-k", "--kill-after", "-s", "--signal"):
                    i += 1
                i += 1
            i += 1  # the DURATION operand
        else:
            break
    return i


def _split_shell_stages(command: str) -> list[tuple[str, list[str]]]:
    """Tokenize a shell line - honouring quotes - and split it at the shell
    operators, tagging each stage with the operator token that *precedes* it
    (`""` for the first stage, then `"|"` / `"&&"` / `"||"` / `";"` /
    `"&"` / a subshell paren). Knowing which operator joins two stages is what
    lets a `find` sweep count only when it is genuinely piped into `pytest`,
    not merely on the same line as one. A line that cannot be tokenized
    (unbalanced quote, ...) yields nothing: better to miss a selection than to
    misparse one. Splitting *after* tokenizing means an operator inside a quoted
    argument stays part of that argument."""
    # A `\`-continued line (a yaml `|` block listing one path per line) is one
    # command to the shell; shlex would keep the escaped newline in the token.
    # An even run of backslashes is escaped backslashes, not a continuation.
    command = re.sub(r"(?<!\\)((?:\\\\)*)\\\n", r"\1 ", command)
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return []

    stages: list[tuple[str, list[str]]] = [("", [])]
    in_exec = False  # inside a `find -exec ... \;` action - its `;` terminates
    for token in tokens:
        if in_exec and token in (";", "+"):
            stages[-1][1].append(token)
            in_exec = False
        elif token and set(token) <= _SHELL_SEP_CHARS:
            stages.append((token, []))
            in_exec = False
        else:
            stages[-1][1].append(token)
            if token in ("-exec", "-execdir"):
                in_exec = True
    return [(sep, sub) for sep, sub in stages if sub]


def _looks_like_command_string(token: str) -> bool:
    """True for a single token that is itself a command line - e.g. a quoted
    `"pytest a.py && torchrun b.py"` passed as an argument to a runner
    script."""
    return " " in token and any(word in _RUNNER_KEYWORDS for word in token.split())


def _classify_subcommand(tokens: list[str], visited: set[str]) -> list[Selection]:
    """Map one already-tokenized sub-command to the selections it implies:
    find / pytest / `bash <script>` / direct file runner. Anything else
    contributes nothing - better to miss a real selection than to invent
    coverage that isn't there."""
    if not tokens:
        return []

    is_find = "find" in tokens and any(t in ("-name", "-iname") for t in tokens)
    if is_find:
        find_selection = _parse_find_command(tokens)
        return [find_selection] if find_selection is not None else []

    # A `pytest` token only counts when `pytest` is the command that actually
    # runs - `echo pytest kernels` prints text, it does not collect anything.
    if _runs_pytest(tokens):
        return [_parse_pytest_command(tokens)]

    # Resolve the real command word past `FOO=1` / `env` / `if ! ...` wrappers,
    # so `env FOO=1 bash x.sh` is followed but `echo x.sh` (Buildkite just
    # printing a filename) is not.
    cmd_index = _effective_command_index(tokens)
    command_name = (
        tokens[cmd_index].rsplit("/", 1)[-1] if cmd_index < len(tokens) else ""
    )

    if command_name in ("bash", "sh") or command_name.endswith(".sh"):
        run_tokens = tokens[cmd_index:]
        code = _dash_c_code_operand(run_tokens)
        if code is not None:
            # `bash -c '<code>' [$0] [args]` - only the `-c` string runs; the
            # trailing args are positional params, not commands.
            return _parse_command(code, visited)
        selections = _parse_shell_script(run_tokens, visited)
        # Runner scripts (run-multi-node-test.sh, ...) take the real test
        # commands as quoted string arguments - parse those too.
        for arg in run_tokens[1:]:
            if _looks_like_command_string(arg):
                selections.extend(_parse_command(arg, visited))
        return selections

    # `python` / `torchrun` / `coverage <file>.py`.
    if command_name in FILE_RUNNER_COMMANDS:
        rest = tokens[cmd_index + 1 :]
        # `python -c '<code>' [argv...]` runs the code string, not a file - a
        # later `-m pytest` or `.py` is that program's argv. Only honour a `-c`
        # that is the interpreter's own (nothing script-like precedes it).
        if "-c" in rest:
            before_c = rest[: rest.index("-c")]
            if "-m" not in before_c and not any(t.endswith(".py") for t in before_c):
                return []
        # `-m <module>` picks the module, not a script: only `-m pytest` runs
        # tests. `python -m compileall kernels` collects nothing - the trailing
        # `kernels` is compileall's argv, not a test path.
        if "-m" in rest:
            after_m = rest[rest.index("-m") + 1 :]
            if after_m[:1] and after_m[0] in PYTEST_COMMANDS:
                return [_parse_pytest_command(after_m)]
            return []
        # `python foo.py a b/c --suffix v1` executes only `foo.py`; the tokens
        # after it are that script's argv - treating them as test paths tethers
        # whatever directory an argument happens to name (`v1` -> `tests/v1`).
        script = next(
            (t for t in rest if t.endswith(".py") and _token_is_test_path(t)), None
        )
        if script is not None:
            return [PytestSelection(included_paths=[script])]

    return []


# `xargs` options that consume the following token as their value.
_XARGS_VALUE_FLAGS = {
    "-n", "-L", "-P", "-s", "-I", "-i", "-J", "-E", "-d",
    "--max-args", "--max-lines", "--max-procs", "--replace", "--delimiter",
}  # fmt: skip


def _xargs_command_tokens(tokens: list[str]) -> list[str]:
    """The command (plus its args) that `xargs` will exec, with `xargs`' own
    options stripped: `xargs -0 -n1 -I{} env FOO=1 pytest` -> `['env',
    'FOO=1', 'pytest']`."""
    i = 0
    while i < len(tokens):
        if tokens[i] in _XARGS_VALUE_FLAGS:
            i += 2
        elif tokens[i].startswith("-"):
            i += 1
        else:
            return tokens[i:]
    return []


def _runs_pytest(tokens: list[str]) -> bool:
    """True if `tokens` is a command that executes `pytest`, seeing through
    `env FOO=1` / `timeout` / `if !` wrappers (`xargs echo pytest` is
    not - `echo` is what runs)."""
    idx = _effective_command_index(tokens)
    return idx < len(tokens) and tokens[idx] in PYTEST_COMMANDS


# Pipe stages that reorder or echo the stream without dropping any line, so
# every `find` match still reaches a downstream `xargs pytest`. Anything else
# (`head`, `grep`, `shuf`, `sed -n`, ...) filters, and then only some matches
# run - not enough to claim the whole sweep is tethered.
_PIPE_PASSTHROUGH = {"sort", "tee", "cat", "tac"}


def _find_feeds_pytest(stages: list[tuple[str, list[str]]], find_index: int) -> bool:
    """True if the `find` stage at `find_index` actually runs its matches
    through `pytest`: a *terminated* `-exec pytest ... \\;` / `... +` in the
    `find` itself, or an `xargs` whose command operand is `pytest`, reached
    through `|` pipes of non-filtering stages only. A `find` piped to
    `wc` / `head` / an `xargs echo`, an unterminated `-exec`, or a
    `pytest` in a separate `;` / `&&` command, runs nothing (or not the
    whole sweep)."""
    find_tokens = stages[find_index][1]
    for i, token in enumerate(find_tokens):
        if token in ("-exec", "-execdir"):
            action = find_tokens[i + 1 :]
            if _exec_runs_matches_through_pytest(action):
                return True
    for sep, tokens in stages[find_index + 1 :]:
        if sep != "|":
            break
        if tokens[:1] == ["xargs"] and _runs_pytest(_xargs_command_tokens(tokens[1:])):
            return True
        if tokens[:1] and tokens[0] in _PIPE_PASSTHROUGH:
            continue
        break
    return False


def _terminated(exec_action: list[str]) -> bool:
    """A `find -exec` action only runs if it ends with a `;` or `+` token
    (from `\\;` / `+` on the command line)."""
    return ";" in exec_action or "+" in exec_action


def _exec_runs_matches_through_pytest(action: list[str]) -> bool:
    """True if a `find -exec`/`-execdir` action runs `pytest` over each
    *matched* file: `pytest` is the command, the action is terminated
    (`\\;` / `+`), and the `{}` placeholder lands as a positional test-path
    argument - not as the value of an option (`-exec pytest --ignore {} \\;`
    only ever runs whatever positional file is also on the line)."""
    if not action or action[0] not in PYTEST_COMMANDS or not _terminated(action):
        return False
    # Substitute a real-looking path for `{}` and see whether pytest's own arg
    # parser keeps it as an included path rather than eating it as an option value.
    probe = [t.replace("{}", "_find_match_.py") for t in action[:-1]]
    selection = _parse_pytest_command(probe)
    return any("_find_match_" in path for path in selection.included_paths)


def _parse_command(command: str, visited: set[str] | None = None) -> list[Selection]:
    """Turn one yaml `commands:` entry into the selections it implies.

    The line is tokenized (respecting quotes) and split into stages at the shell
    operators, and each stage is classified independently so that, e.g., a
    `find` and a `pytest` on the same line are both handled. A `find -name`
    sweep is kept only when `_find_feeds_pytest` confirms its output
    actually reaches `pytest` - otherwise it would invent coverage.
    """
    visited = visited if visited is not None else set()
    stages = _split_shell_stages(command)
    selections: list[Selection] = []
    in_find_pipeline = False
    for index, (sep, tokens) in enumerate(stages):
        in_find_pipeline = in_find_pipeline and sep == "|"
        found: list[Selection] = []
        for selection in _classify_subcommand(tokens, visited):
            if isinstance(selection, FindSelection):
                if not _find_feeds_pytest(stages, index):
                    continue
                in_find_pipeline = True
            found.append(selection)
        # A stage that names pytest but resolves to no selection (`uv run
        # pytest`, a loop body, `find | grep | xargs pytest`) may run any file;
        # an empty selection records that without inventing coverage.
        if not found and not in_find_pipeline and PYTEST_COMMANDS.intersection(tokens):
            found.append(PytestSelection())
        selections.extend(found)
    return selections


def _iter_job_steps(yaml_doc: dict):
    """Yield each job step in a test_areas yaml, plus a merged view of each
    `mirror.*` sub-step. The AMD mirror can override `commands`, so it has to
    be checked as its own step."""
    for step in yaml_doc.get("steps") or []:
        if not isinstance(step, dict):
            continue
        yield step

        for mirror_step in (step.get("mirror") or {}).values():
            if isinstance(mirror_step, dict):
                merged = {**step, **mirror_step}
                merged.pop("mirror", None)
                yield merged


def _pipeline_job_dirs() -> list[Path]:
    """The Buildkite job directories, read from every `.buildkite/ci_config*.yaml`
    (`job_dirs:`). Buildkite itself uses these files to assemble each pipeline,
    so a test wired into any job under any of them is genuinely run by CI. Falls
    back to `test_areas/` alone if no config is readable."""
    job_dirs: set[Path] = {TEST_AREAS_DIR}
    for config in sorted((REPO_ROOT / ".buildkite").glob("ci_config*.yaml")):
        try:
            doc = yaml.safe_load(config.read_text()) or {}
        except yaml.YAMLError:
            continue
        for rel in doc.get("job_dirs") or []:
            job_dirs.add(REPO_ROOT / rel)
    return sorted(job_dirs)


def _pipeline_yaml_paths() -> list[Path]:
    """Every Buildkite pipeline yaml whose jobs count as CI coverage: the yamls
    in every `_pipeline_job_dirs` directory plus the legacy `test-amd.yaml`
    (see `TEST_AMD_YAML`)."""
    paths: list[Path] = []
    for job_dir in _pipeline_job_dirs():
        paths.extend(sorted(job_dir.glob("*.yaml")))
    if TEST_AMD_YAML.is_file():
        paths.append(TEST_AMD_YAML)
    return paths


def load_selections() -> list[Selection]:
    """Parse every CI pipeline yaml into the full list of selections - the CI's
    complete picture of which test files it runs.

    A yaml that doesn't parse is fatal: silently skipping it would drop whatever
    coverage it defines and produce false "untethered" reports.
    """
    selections: list[Selection] = []
    for yaml_path in _pipeline_yaml_paths():
        try:
            yaml_doc = yaml.safe_load(yaml_path.read_text()) or {}
        except yaml.YAMLError as e:
            rel = yaml_path.relative_to(REPO_ROOT)
            raise SystemExit(f"error: {rel} is not valid YAML: {e}") from None
        if not isinstance(yaml_doc, dict):
            rel = yaml_path.relative_to(REPO_ROOT)
            raise SystemExit(
                f"error: {rel} is not a Buildkite pipeline "
                f"(top-level {type(yaml_doc).__name__}, expected a mapping)"
            )
        for step in _iter_job_steps(yaml_doc):
            commands = list(step.get("commands") or [])
            if step.get("command"):  # some steps use the singular form
                commands.append(step["command"])
            for command in commands:
                if isinstance(command, str):
                    selections.extend(_parse_command(command))
    return selections


def is_tethered(test_file: str, selections: list[Selection]) -> bool:
    """True if any CI selection runs `test_file` (path relative to `tests/`
    or to the repo root - both are accepted)."""
    normalized = normalize_test_path(test_file)
    return any(selection.runs(normalized) for selection in selections)


# --------------------------------------------------------------------------- #
# Marker filters - "which tests does every job's `-m` leave out?"
# --------------------------------------------------------------------------- #

# A marker as written in a test's source: its name and keyword arguments.
Mark = tuple[str, dict[str, object]]
# Stands in for a marker keyword argument that is not a literal.
_DYNAMIC = object()


def marker_expr_selects(expr: str, marks: list[Mark]) -> bool:
    """Evaluate a pytest `-m` expression (`not` / `and` / `or`, parentheses,
    `name` and `name(kwarg=value)`) against one test's markers. That grammar
    is a subset of Python's, so the expression is parsed as one. Raises
    `ValueError` for what it cannot decide: any other syntax, or a keyword
    match against a non-literal marker argument."""

    def selects(node: ast.expr) -> bool:
        match node:
            case ast.BoolOp(op=ast.And(), values=values):
                return all(selects(value) for value in values)
            case ast.BoolOp(op=ast.Or(), values=values):
                return any(selects(value) for value in values)
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return not selects(operand)
            case ast.Name(id=name):
                return any(mark_name == name for mark_name, _ in marks)
            case ast.Call(func=ast.Name(id=name), args=[], keywords=keywords):
                wanted = {kw.arg: ast.literal_eval(kw.value) for kw in keywords}
                for mark_name, kwargs in marks:
                    if mark_name != name:
                        continue
                    if any(kwargs.get(key) is _DYNAMIC for key in wanted):
                        raise ValueError(f"{name} has a non-literal argument")
                    if all(k in kwargs and kwargs[k] == v for k, v in wanted.items()):
                        return True
                return False
        raise ValueError(f"cannot evaluate marker expression {expr!r}")

    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        raise ValueError(f"cannot parse marker expression {expr!r}") from None
    return selects(tree.body)


def _literal_mark(node: ast.expr) -> Mark | None:
    """`pytest.mark.<name>` or `pytest.mark.<name>(...)` as a `Mark`;
    `None` for any other expression."""
    kwargs: dict[str, object] = {}
    if isinstance(node, ast.Call):
        for keyword in node.keywords:
            if keyword.arg is None:  # `**kwargs`
                return None
            is_literal = isinstance(keyword.value, ast.Constant)
            kwargs[keyword.arg] = keyword.value.value if is_literal else _DYNAMIC
        node = node.func
    match node:
        case ast.Attribute(
            value=ast.Attribute(value=ast.Name(id="pytest"), attr="mark"), attr=name
        ):
            return name, kwargs
    return None


def _is_literal(node: ast.expr | None) -> bool:
    """True for a constant, or a list / tuple / set / dict display of them."""
    match node:
        case ast.Constant() | ast.UnaryOp(op=ast.USub(), operand=ast.Constant()):
            return True
        case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
            return all(map(_is_literal, elts))
        case ast.Dict(keys=keys, values=values):
            return all(map(_is_literal, [*keys, *values]))
    return False


def _parametrize_can_add_marks(call: ast.expr) -> bool:
    """`parametrize` attaches markers through `pytest.param(marks=...)`,
    which a name or call among the argvalues can stand for, so only a list or
    tuple of literals is known to add none."""
    if not isinstance(call, ast.Call):
        return True
    values = next(
        (keyword.value for keyword in call.keywords if keyword.arg == "argvalues"),
        call.args[1] if len(call.args) > 1 else None,
    )
    return not (isinstance(values, ast.List | ast.Tuple) and _is_literal(values))


def _fixture_params_can_add_marks(tree: ast.AST) -> bool:
    """True if `tree` can parametrize tests out of their sight: a fixture
    whose `params` are not all literals, or a `pytest_generate_tests`
    hook. A `pytest.param(marks=...)` there marks every test it reaches."""
    for node in ast.walk(tree):
        match node:
            case ast.FunctionDef(name="pytest_generate_tests"):
                return True
            case ast.Call(
                func=ast.Name(id="fixture") | ast.Attribute(attr="fixture"),
                keywords=keywords,
            ):
                if any(
                    keyword.arg is None
                    or (keyword.arg == "params" and not _is_literal(keyword.value))
                    for keyword in keywords
                ):
                    return True
    return False


@functools.cache
def _conftest_can_add_marks(conftest: Path) -> bool:
    try:
        return _fixture_params_can_add_marks(ast.parse(conftest.read_bytes()))
    except OSError:
        return False
    except (SyntaxError, ValueError):
        return True


def _marks_from(nodes: list[ast.expr]) -> list[Mark] | None:
    """The markers a decorator list (or a `pytestmark` value) applies, or
    `None` when one of them is not a literal mark and could add any marker."""
    marks = []
    for node in nodes:
        mark = _literal_mark(node)
        if mark is None:
            return None
        if mark[0] == "parametrize" and _parametrize_can_add_marks(node):
            return None
        marks.append(mark)
    return marks


def static_test_marks(tree: ast.Module) -> dict[str, list[Mark] | None]:
    """Map each test function in a parsed module (`test_x`,
    `TestY::test_x`) to the markers it carries, or to `None` when they
    cannot be read statically."""
    tests: dict[str, list[Mark] | None] = {}
    literal_pytestmarks = 0

    def visit(body: list[ast.stmt], scope: list[Mark] | None, prefix: str) -> None:
        nonlocal literal_pytestmarks
        assigned = [
            stmt.value
            for stmt in body
            if isinstance(stmt, ast.Assign)
            and ast.unparse(stmt.targets[0]) == "pytestmark"
        ]
        literal_pytestmarks += len(assigned)
        if len(assigned) == 1:
            (value,) = assigned
            added = _marks_from(
                value.elts if isinstance(value, ast.List | ast.Tuple) else [value]
            )
            scope = None if scope is None or added is None else scope + added
        elif assigned:  # reassigned: pytest keeps the last, whichever that is
            scope = None

        for stmt in body:
            if isinstance(
                stmt, ast.FunctionDef | ast.AsyncFunctionDef
            ) and stmt.name.startswith("test"):
                added = _marks_from(stmt.decorator_list)
                tests[prefix + stmt.name] = (
                    None if scope is None or added is None else scope + added
                )
            elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
                source = ast.unparse(stmt)
                if "__init__" in source or "__test__" in source:
                    continue  # pytest may not collect it; any mention counts
                # A base class can carry markers this file does not show.
                added = None if stmt.bases else _marks_from(stmt.decorator_list)
                visit(
                    stmt.body,
                    None if scope is None or added is None else scope + added,
                    f"{prefix}{stmt.name}::",
                )

    visit(tree.body, [], "")
    # A `pytestmark` that is imported, set conditionally, appended to or
    # otherwise used outside a plain assignment makes every marker unknown.
    references = sum(
        (isinstance(node, ast.Name) and node.id == "pytestmark")
        or (
            isinstance(node, ast.alias)
            and bool({"pytestmark", "*"} & {node.name, node.asname})
        )
        for node in ast.walk(tree)
    )
    if references != literal_pytestmarks or _fixture_params_can_add_marks(tree):
        return dict.fromkeys(tests)
    return tests


def _is_unresolved(selection: Selection) -> bool:
    """A `pytest` run whose paths could not be read off the command line,
    so it may run any file."""
    return isinstance(selection, PytestSelection) and not selection.included_paths


def deselected_tests(
    test_file: str, selections: list[Selection]
) -> dict[str, list[str]]:
    """The test functions in `test_file` that no CI job runs although the
    file is collected, as `path::test` node ids mapped to the `-m`
    expressions that deselect them: every selection that collects the file
    narrows it with `-m`, and none of those expressions selects the test.
    A test whose markers cannot be read statically counts as run."""
    normalized = normalize_test_path(test_file)
    exprs: set[str] = set()
    for selection in selections:
        if _is_unresolved(selection):
            return {}
        if not selection.runs(normalized):
            continue
        expr = selection.marker_expr if isinstance(selection, PytestSelection) else None
        if expr is None:
            return {}
        exprs.add(expr)
    if not exprs:
        return {}

    path = TESTS_DIR / normalized
    for directory in path.parents:
        if _conftest_can_add_marks(directory / "conftest.py"):
            return {}
        if directory == TESTS_DIR:
            break
    try:
        tests = static_test_marks(ast.parse(path.read_bytes()))
    except (OSError, SyntaxError, ValueError):
        return {}

    deselected = {}
    for name, marks in tests.items():
        if marks is None:
            continue
        try:
            selected = any(marker_expr_selects(expr, marks) for expr in exprs)
        except ValueError:
            selected = True
        if not selected:
            deselected[f"tests/{normalized}::{name}"] = sorted(exprs)
    return deselected


# --------------------------------------------------------------------------- #
# Test-file inventory and allowlist
# --------------------------------------------------------------------------- #


def is_test_module(repo_path: str) -> bool:
    """True if `repo_path` is a pytest test module CI is expected to run - a
    `tests/**/test_*.py` or `*_test.py`, but not `conftest.py` /
    `__init__.py` or other helper modules."""
    if not repo_path.startswith("tests/") or not repo_path.endswith(".py"):
        return False
    filename = repo_path.rsplit("/", 1)[-1]
    if filename in ("conftest.py", "__init__.py"):
        return False
    return filename.startswith("test_") or filename.endswith("_test.py")


def all_test_modules() -> list[str]:
    """Every test module under `tests/`, sorted. Prefers `git ls-files` so a
    developer's local scratch files are never flagged; falls back to a
    filesystem walk when run outside a git checkout - the CI test images bake in
    `tests/` with no `.git`, and there are no untracked scratch files there.
    """
    try:
        tracked = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "tests/"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        paths = tracked.splitlines()
    except (OSError, subprocess.CalledProcessError):
        paths = [p.relative_to(REPO_ROOT).as_posix() for p in TESTS_DIR.rglob("*.py")]
    return sorted(path for path in paths if is_test_module(path))


def load_allowlist() -> set[str]:
    """Read the allowlist file into a set of repo-relative paths and
    `path::test` node ids. Blank lines and `#` comments (whole-line or
    trailing) are ignored."""
    if not ALLOWLIST_PATH.exists():
        return set()

    paths = set()
    for line in ALLOWLIST_PATH.read_text().splitlines():
        path = line.split("#", 1)[0].strip()
        if path:
            paths.add(path)
    return paths


def allowlist_entries_missing_reason() -> list[str]:
    """Allowlist paths with no trailing `# reason` on their own line. Every gap
    has to say why the test can't be wired into a job, so a bare `path` line
    (the easy way to silence the gate) is itself an error."""
    if not ALLOWLIST_PATH.exists():
        return []

    offenders = []
    for line in ALLOWLIST_PATH.read_text().splitlines():
        path, _, comment = line.partition("#")
        if path.strip() and not comment.strip():
            offenders.append(path.strip())
    return offenders


# --------------------------------------------------------------------------- #
# The two check modes
# --------------------------------------------------------------------------- #

_FIX = (
    "Give each a marker that one of those jobs selects, wire its file into a "
    "job without that filter, or add its `path::test` id to "
    f"{ALLOWLIST_PATH.relative_to(REPO_ROOT)} with a reason."
)


def _print_deselected(deselected: dict[str, list[str]]) -> None:
    for node, exprs in sorted(deselected.items()):
        filters = ", ".join(f"`-m {shlex.quote(expr)}`" for expr in exprs)
        print(f"error: {node} runs in no Buildkite job: only collected with {filters}")


def run_full_scan(
    selections: list[Selection], allowlist: set[str], *, strict: bool
) -> int:
    """Scan every test module. Untethered files and deselected tests that
    aren't allowlisted are always errors. Allowlist entries that have become
    tethered or selected, or whose file no longer exists, are reported either
    way but are only errors when `strict` (an explicit `--all` run, as opposed
    to a PR that happened to touch CI config - which shouldn't be blocked by
    unrelated allowlist cleanup).
    """
    modules = all_test_modules()
    untethered = [
        path
        for path in modules
        if path not in allowlist and not is_tethered(path, selections)
    ]
    all_deselected = {
        node: exprs
        for path in modules
        if path not in allowlist
        for node, exprs in deselected_tests(path, selections).items()
    }
    deselected = {
        node: exprs for node, exprs in all_deselected.items() if node not in allowlist
    }
    deleted = sorted(
        entry
        for entry in allowlist
        if not (REPO_ROOT / entry.partition("::")[0]).exists()
    )
    now_tethered = sorted(
        entry
        for entry in allowlist
        if "::" not in entry and is_tethered(entry, selections)
    )
    now_selected = sorted(
        entry
        for entry in allowlist
        if "::" in entry
        and entry not in all_deselected
        and entry not in deleted
        and is_tethered(entry, selections)
    )

    for path in untethered:
        print(f"error: {path} is not run by any Buildkite job")
    _print_deselected(deselected)
    if any(_is_unresolved(selection) for selection in selections):
        print(
            "note: `-m` filters were not checked - a job runs pytest on paths "
            "this check cannot resolve"
        )
    if _conftest_can_add_marks(TESTS_DIR / "conftest.py"):
        print(
            "note: `-m` filters were not checked - tests/conftest.py can "
            "parametrize any test"
        )
    for path in now_tethered:
        print(f"note: {path} is now tethered - remove it from the allowlist")
    for node in now_selected:
        print(f"note: {node} is no longer deselected - remove it from the allowlist")
    for path in deleted:
        print(f"note: {path} no longer exists - remove it from the allowlist")

    if untethered:
        print(
            f"\n{len(untethered)} test file(s) exist but run in no CI job. Wire "
            "each into a job's `commands` in a .buildkite/ pipeline yaml, or add "
            f"it to {ALLOWLIST_PATH.relative_to(REPO_ROOT)} with a reason."
        )
    if deselected:
        print(f"\n{len(deselected)} test(s) are collected but never run. {_FIX}")

    error_count = len(untethered) + len(deselected)
    if strict:
        error_count += len(now_tethered) + len(now_selected) + len(deleted)
    return 1 if error_count else 0


def run_changed_files_check(
    paths: list[str], selections: list[Selection], allowlist: set[str]
) -> int:
    """Check only the given paths (what pre-commit passes). Non-test files, and
    paths that don't exist on disk, are ignored."""
    untethered = []
    deselected: dict[str, list[str]] = {}
    for raw_path in paths:
        repo_path = _to_repo_relative(raw_path)
        if not is_test_module(repo_path) or not (REPO_ROOT / repo_path).is_file():
            continue
        if repo_path in allowlist:
            continue
        if not is_tethered(repo_path, selections):
            untethered.append(repo_path)
        deselected |= {
            node: exprs
            for node, exprs in deselected_tests(repo_path, selections).items()
            if node not in allowlist
        }

    for path in untethered:
        print(f"error: {path} is not run by any Buildkite job")
    _print_deselected(deselected)
    if deselected:
        print(f"\n{_FIX}")
    if untethered:
        print(
            "\nAdd the test to a job's `commands` (and `source_file_dependencies`)"
            " in a .buildkite/ pipeline yaml, or, if it is intentionally not run "
            f"in CI, add it to {ALLOWLIST_PATH.relative_to(REPO_ROOT)} with a "
            "comment explaining why."
        )
    return 1 if untethered or deselected else 0


def _to_repo_relative(path: str) -> str:
    if Path(path).is_absolute():
        path = str(Path(path).resolve().relative_to(REPO_ROOT))
    return path.replace("\\", "/")


def _change_set_touches_ci_config(paths: list[str]) -> bool:
    """A change to a pipeline yaml, a ci_config, or the allowlist can orphan a
    test that is not itself in the change set, so those changes force a full
    scan."""
    return any(
        ".buildkite/test_areas/" in path
        or ".buildkite/hardware_tests/" in path
        or ".buildkite/intel_jobs/" in path
        or ".buildkite/ci_config" in path
        or path.endswith("test-amd.yaml")
        or path.endswith("test_tethering_allowlist.txt")
        for path in paths
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="test files to check")
    parser.add_argument(
        "--all", action="store_true", help="scan every test file in the tree"
    )
    args = parser.parse_args()

    selections = load_selections()
    allowlist = load_allowlist()

    unreasoned = allowlist_entries_missing_reason()
    for path in unreasoned:
        print(
            f"error: {ALLOWLIST_PATH.relative_to(REPO_ROOT)}: {path} has no "
            "trailing '# <reason>' - say why it can't be wired into a job"
        )

    if args.all or _change_set_touches_ci_config(args.files):
        rc = run_full_scan(selections, allowlist, strict=args.all)
    else:
        rc = run_changed_files_check(args.files, selections, allowlist)
    return 1 if (unreasoned or rc) else 0


if __name__ == "__main__":
    sys.exit(main())
