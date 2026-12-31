# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Require every AMD specialized decode to have a `DecodeNumerics` adapter.

A specialized decode replaces a whole decoder layer with one hand-written
kernel, so "is it right?" cannot be answered by the surrounding code. The
shared `DecodeNumerics` suite derives a float64 reference and an error bound
from one declaration of the arithmetic, instead of a hand-picked tolerance. A
package with no adapter and no allowlist line fails the CI step with a
non-zero exit, so the PR adding it goes red.

A package is enforced when it is a directory named `specialized_decode` or
`mono` under `vllm/models/`, with an `__init__.py`, an `/amd/` path segment,
and no enclosing package of its own at the same enforcement.

A package is covered when some test module under `tests/` declares it:

    class TestDeepseekV41MonoNumerics(DecodeNumerics):
        package = "vllm/models/deepseek_v41/amd/mono"

The declaration is read statically, so nothing here imports torch or the
contract. A module-level `PACKAGE = "..."` constant is resolved, annotated or
not; anything that does not resolve to a string, `None` included, declares
nothing.

The reading is deliberately trusting rather than adversarial: it credits a
declaration it can see without proving pytest will run it, which is the side a
blocking check should err on (the opposite choice cost #75707 2482 lines and
still produced false rejections). The forms it cannot see are narrow, and the
failure names them, so an adapter that spells its base differently or imports
the constant from elsewhere reaches its author as a message rather than as a
silent miss.

Packages that predate the contract are listed in
`.buildkite/decode_numerics_allowlist.txt` so the check starts clean, and
`tests/tools/test_check_decode_numerics.py` holds that list to shrinking only:
deleting a line needs no edit there, adding one is a reviewed test change.

Usage:
    python3 .buildkite/check-decode-numerics.py
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST_PATH = Path(__file__).resolve().parent / "decode_numerics_allowlist.txt"

MODELS_PREFIX = "vllm/models/"
TESTS_PREFIX = "tests/"

# The AMD test image puts the source under `src/` so it does not shadow the
# installed package (see `docker/Dockerfile.rocm`). Paths are reported without
# it, so one package has one name wherever this runs.
SRC_PREFIX = "src/"

# The contract and its own self-test live here, so nothing under it registers a
# package.
CONTRACT_PREFIX = "tests/models/common/"

# Where a contributor is sent when their package has no adapter. Named here so
# the message cannot drift from the file; the self-test holds it to a path that
# exists. The step is blocking, so this is the only instruction an author gets.
GUIDE_PATH = "docs/contributing/model/specialized_decode_numerics.md"

PACKAGE_DIR_NAMES = ("specialized_decode", "mono")
BASE_CLASS = "DecodeNumerics"
DECLARATION_ATTR = "package"

# AMD only while the NVIDIA arm has no owner (see #68016). Widening the report
# is deleting this constant and the filter that reads it.
VENDOR_SEGMENT = "amd"

_INIT_SUFFIX = "/__init__.py"


def models_prefix() -> str:
    """Where the models tree is in this checkout, or `""` if it is absent.

    Returns:
        `vllm/models/`, `src/vllm/models/`, or `""`.

    """
    for prefix in (MODELS_PREFIX, SRC_PREFIX + MODELS_PREFIX):
        if (REPO_ROOT / prefix).is_dir():
            return prefix
    return ""


def _canonical(path: str) -> str:
    """`path` without the `src/` the AMD test image prepends."""
    return path[len(SRC_PREFIX) :] if path.startswith(SRC_PREFIX) else path


def _tracked(prefix: str) -> list[str]:
    """Every `.py` file under `prefix`, as repo-relative paths.

    Prefers `git ls-files` so local scratch files are never reported. The test
    images are built without a `.git`, so the filesystem fallback is the usual
    path in CI rather than a corner case.
    """
    root = REPO_ROOT / prefix
    if not root.is_dir():
        return []
    paths: list[str] = []
    if (REPO_ROOT / ".git").exists():
        try:
            paths = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "ls-files", prefix],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
        except (OSError, subprocess.CalledProcessError):
            paths = []
    if not paths:
        paths = [p.relative_to(REPO_ROOT).as_posix() for p in root.rglob("*.py")]
    return sorted(path for path in paths if path.endswith(".py"))


def _is_enforced(package: str) -> bool:
    """True if this check expects an adapter for `package`."""
    return f"/{VENDOR_SEGMENT}/" in package


def discover_packages(prefix: str) -> list[str]:
    """Every specialized-decode package under `prefix`, sorted and canonical.

    A candidate is a directory named in `PACKAGE_DIR_NAMES` holding an
    `__init__.py`. Its presence decides, never its contents: at least one is
    empty, and reading contents would make emptying a file a way to disappear a
    package.

    A candidate is a package unless another candidate encloses it *at the same
    enforcement*, which folds an implementation `mono/` into the
    `specialized_decode/` that owns it while keeping two that merely sit side by
    side. Same enforcement, because folding across it would hide a
    `foo/mono/amd/specialized_decode/` inside a `foo/mono/` nobody enforces.
    """
    candidates = set()
    for path in _tracked(prefix):
        if not path.endswith(_INIT_SUFFIX):
            continue
        package = _canonical(path[: -len(_INIT_SUFFIX)])
        if package.rsplit("/", 1)[-1] in PACKAGE_DIR_NAMES:
            candidates.add(package)
    return sorted(
        package
        for package in candidates
        if not any(
            package.startswith(f"{other}/")
            and _is_enforced(other) == _is_enforced(package)
            for other in candidates
        )
    )


def enforced_packages(packages: list[str]) -> list[str]:
    """The subset of `packages` this check expects an adapter for."""
    return [package for package in packages if _is_enforced(package)]


def is_test_module(repo_path: str) -> bool:
    """True if `repo_path` is a pytest test module CI is expected to run.

    Duplicated from `check_test_tethering.py` rather than imported: that module
    needs `yaml` and `regex`, and this script stays on the standard library so it
    can run in any image without installing anything.
    """
    if not repo_path.startswith(TESTS_PREFIX) or not repo_path.endswith(".py"):
        return False
    filename = repo_path.rsplit("/", 1)[-1]
    if filename in ("conftest.py", "__init__.py"):
        return False
    return filename.startswith("test_") or filename.endswith("_test.py")


def _names_contract(node: ast.ClassDef) -> bool:
    """True if `node` lists the contract among its bases, by name.

    By name, not by resolving the import, so a class called `DecodeNumerics`
    that is not the contract would be counted. The cost of being wrong here is
    crediting a package whose test does not actually run the contract, never
    rejecting one that does, which is the side a blocking check must err on.
    """
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == BASE_CLASS:
            return True
        if isinstance(base, ast.Attribute) and base.attr == BASE_CLASS:
            return True
    return False


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level `NAME = "..."` string constants, last binding winning.

    A real adapter names its package once and reuses it, so resolving these
    saves asking anyone to inline a literal they already have a constant for.
    An annotated `NAME: str = "..."` reads the same way. Rebinding to anything
    that is not a string drops the name rather than leaving the old value
    behind, so the last binding is the one that counts, as it would at runtime.
    """
    constants: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets: list[ast.expr] = list(stmt.targets)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
        else:
            continue

        value = stmt.value
        text = (
            value.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str)
            else None
        )
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if text is None:
                constants.pop(target.id, None)
            else:
                constants[target.id] = text
    return constants


def _assigned_value(node: ast.ClassDef, attr: str) -> ast.expr | None:
    """The right-hand side of the *last* `attr = ...` in this class body.

    Last, not first: Python rebinds, so a class that opted out one line later
    has opted out. Own body only, so a base class cannot declare coverage on
    behalf of everything that derives from it.
    """
    found: ast.expr | None = None
    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == attr:
                    found = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == attr
            and stmt.value is not None
        ):
            found = stmt.value
    return found


def _as_package(value: ast.expr | None, constants: dict[str, str]) -> str | None:
    """`value` as a package string, or `None` if it does not name one.

    `None` covers the opt-out a shared base class writes as `package = None`, and
    anything else this cannot read statically.
    """
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value
    if isinstance(value, ast.Name):
        return constants.get(value.id)
    return None


def declarations_in(source: str, where: str) -> tuple[list[str], list[str]]:
    """Packages declared by `source`, as `(packages, errors)`.

    Every class in the module counts, including one nested in a function or
    another class, which pytest would not collect. So this can credit a package
    whose adapter never runs: the direction a blocking check must be wrong in,
    never the reverse.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [], [f"{where}: cannot be parsed, so it was not read: {exc}"]
    constants = _module_constants(tree)
    packages = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or not _names_contract(node):
            continue
        package = _as_package(_assigned_value(node, DECLARATION_ATTR), constants)
        if package is not None:
            packages.append(package)
    return packages, []


def covered_packages(known: set[str]) -> tuple[set[str], list[str]]:
    """Packages declared by some test module, as `(covered, errors)`.

    `known` is every package in the tree, not just the enforced ones, so an
    adapter written ahead of this check is counted rather than reported as naming
    something that does not exist.
    """
    covered: set[str] = set()
    errors: list[str] = []
    needle = BASE_CLASS.encode()
    for rel_path in _tracked(TESTS_PREFIX):
        if not is_test_module(rel_path) or rel_path.startswith(CONTRACT_PREFIX):
            continue
        try:
            # Bytes, so the test modules that never mention the contract cost
            # a scan rather than a decode, and a file git tracks but the working
            # tree lacks (mid-rebase) is skipped rather than killing the run.
            data = (REPO_ROOT / rel_path).read_bytes()
        except OSError:
            continue
        if needle not in data:
            continue
        try:
            source = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{rel_path}: is not valid UTF-8, so it was not read: {exc}")
            continue
        declared, found = declarations_in(source, rel_path)
        errors.extend(found)
        for package in declared:
            if package not in known:
                errors.append(
                    f"{rel_path}: declares {DECLARATION_ATTR} {package!r}, which "
                    "is not a specialized-decode package"
                )
                continue
            covered.add(package)
    return covered, errors


def load_allowlist(path: Path) -> tuple[set[str], list[str]]:
    """Load allowlist packages, returning `(packages, format_errors)`."""
    if not path.is_file():
        return set(), []
    packages: set[str] = set()
    errors: list[str] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        entry, _, reason = raw.partition("#")
        package = entry.strip()
        if not reason.strip():
            errors.append(
                f"{path.name}:{lineno}: {package} has no trailing '# <reason>': "
                "say why it has no adapter yet"
            )
            continue
        if package in packages:
            errors.append(f"{path.name}:{lineno}: {package} is listed twice")
            continue
        packages.add(package)
    return packages, errors


def run_check() -> int:
    """Report uncovered packages and stale allowlist entries.

    Returns:
        2 if the model source tree is absent, 1 if there is anything to report,
        0 otherwise.

    """
    prefix = models_prefix()
    if not prefix:
        # Not "0 of 0 covered": an image without the source would otherwise
        # report a clean sweep, the one wrong answer worth refusing to give.
        print(
            f"error: neither {MODELS_PREFIX} nor {SRC_PREFIX}{MODELS_PREFIX} is "
            f"in {REPO_ROOT}, so there is nothing to scan. This reads the model "
            "source tree, so it needs an image that ships it."
        )
        return 2

    packages = discover_packages(prefix)
    enforced = set(enforced_packages(packages))
    allowlisted, errors = load_allowlist(ALLOWLIST_PATH)
    covered, declaration_errors = covered_packages(set(packages))
    errors.extend(declaration_errors)

    allowlist_name = ALLOWLIST_PATH.name
    for package in sorted(allowlisted & covered):
        errors.append(
            f"{package} now has a {BASE_CLASS} adapter, so delete its line "
            f"from {allowlist_name}"
        )
    for package in sorted(allowlisted - set(packages)):
        errors.append(
            f"{package} is not a specialized-decode package any more, so "
            f"remove it from {allowlist_name}"
        )
    for package in sorted(allowlisted & (set(packages) - enforced)):
        errors.append(
            f"{package} is outside the reported scope, so it needs no entry "
            f"in {allowlist_name}"
        )

    pending = sorted(enforced - covered - allowlisted)
    for message in sorted(errors):
        print(f"error: {message}")
    for package in pending:
        print(
            f"error: {package} has no {BASE_CLASS} adapter: add a numerics "
            f"test for it, see {GUIDE_PATH}"
        )
    if pending:
        print(
            f'note: a declaration is read as `{DECLARATION_ATTR} = "<package>"`, '
            "or a module-level string constant, in the body of a class whose "
            f"base is spelled `{BASE_CLASS}`. An adapter that already exists "
            "but names its package another way (an aliased base, an imported "
            "constant, the name set on a shared base class) is not read, and "
            "has to use one of these forms to count."
        )
    print(
        f"note: {len(covered & enforced)} of {len(enforced)} "
        f"{VENDOR_SEGMENT.upper()} specialized-decode packages have a "
        f"{BASE_CLASS} adapter, {len(enforced - covered)} pending "
        f"({MODELS_PREFIX}**/{VENDOR_SEGMENT}/, see #68016)"
    )
    return 1 if errors or pending else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    return run_check()


if __name__ == "__main__":
    sys.exit(main())
