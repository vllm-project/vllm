# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Report AMD specialized decodes that have no `DecodeNumerics` adapter.

A specialized decode replaces a whole decoder layer with one hand-written
kernel, so "is it right?" cannot be answered by the surrounding code. The
shared `DecodeNumerics` suite derives both a float64 reference and an error
bound from one declaration of the arithmetic, instead of a hand-picked
tolerance. Nothing makes a package join it, which is how `mistral_large4`
reached five figures of kernel code with no numerics test.

This script reports the gap. It does not enforce it: the CI step that runs it
turns a non-zero exit into a warning annotation, so a missing adapter is
visible on the PR without blocking anything. That is why the reading below is
deliberately trusting. A blocking gate has to reject every way of faking a
declaration, because there is no later runtime to catch one. A warning does
not, and the checks that cost the most code were exactly the adversarial ones.

A package is enforced when it is a directory named `specialized_decode` or
`mono` under `vllm/models/`, with an `__init__.py`, an `/amd/` path segment,
and no enclosing package of its own at the same enforcement.

A package is covered when some test module under `tests/` declares it:

    class TestDeepseekV41MonoNumerics(DecodeNumerics):
        package = "vllm/models/deepseek_v41/amd/mono"

The declaration is read statically, so nothing here imports torch or the
contract, and the whole scan is a few milliseconds of `ast` on the handful of
test modules that mention the base class at all. A module-level
`PACKAGE = "..."` constant is resolved, because a real adapter names the
package once and reuses it. A base class that sets `package` to anything other
than a string, `None` included, declares nothing.

Packages that predate the contract are listed in
`.buildkite/decode_numerics_allowlist.txt` so the report starts clean, and
`tests/tools/test_check_decode_numerics.py` holds that list to shrinking only.
That ratchet is the one part with teeth, and it is a plain unit test rather
than anything this script does.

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
# it either way, so one package has one name wherever this runs.
SRC_PREFIX = "src/"

# The contract and its own self-test live here, so nothing under it registers a
# package.
CONTRACT_PREFIX = "tests/models/common/"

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

    Prefers `git ls-files` so local scratch files are never reported, and falls
    back to a filesystem walk where there is no `.git` to ask. The test images
    are built without one, so the fallback is the usual path in CI rather than a
    corner case.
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
    `__init__.py`. Presence of `__init__.py` decides, never its contents: at
    least one is empty, and reading contents would make emptying a file a way to
    disappear a package.

    A candidate is a package unless another candidate encloses it *at the same
    enforcement*, which folds an implementation `mono/` into the
    `specialized_decode/` that owns it while keeping two that merely sit side by
    side. The enforcement clause matters: folding across it would let a
    `foo/mono/amd/specialized_decode/` disappear into a `foo/mono/` that is not
    enforced, and the AMD kernel would be neither covered, allowlisted, nor
    reported.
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

    By name, not by resolving the import: a class called `DecodeNumerics` that
    is not the contract would be counted. Rejecting that took import resolution
    and shadow detection, which is a large amount of code to stop a thing nobody
    does by accident, and under a warning the cost of being wrong is one line of
    output rather than a blocked push.
    """
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == BASE_CLASS:
            return True
        if isinstance(base, ast.Attribute) and base.attr == BASE_CLASS:
            return True
    return False


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level `NAME = "..."` string constants, last assignment winning.

    A real adapter names its package once and reuses it, so resolving these is
    what lets the declaration below be read without asking anyone to inline a
    literal they already have a constant for.
    """
    constants: dict[str, str] = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        if not isinstance(stmt.value, ast.Constant) or not isinstance(
            stmt.value.value, str
        ):
            continue
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                constants[target.id] = stmt.value.value
    return constants


def _assigned_value(node: ast.ClassDef, attr: str) -> ast.expr | None:
    """The right-hand side of the *last* `attr = ...` in this class body.

    Last, not first: Python rebinds, so a body that assigns twice ends up with
    the second value, and reporting the first would register coverage for a class
    that opted out one line later. Own body only, so a base class cannot declare
    coverage on behalf of everything that derives from it.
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

    Every class in the module is considered, including one nested in a function
    or another class. pytest collects neither, so this can credit a package whose
    adapter never runs. That is the direction a warning should be wrong in, and
    the alternative was tracking what pytest would collect, which is where this
    check previously spent most of its code.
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
            # Bytes, so the 99% of test modules that never mention the contract
            # cost a scan rather than a decode, and so a file git tracks but the
            # working tree does not have (mid-rebase, `git rm --cached`) is
            # skipped rather than killing the run.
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
        # report a clean sweep, which is the one wrong answer worth refusing to
        # give. The CPU test image is this case.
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
            f"warning: {package} has no {BASE_CLASS} adapter: add a test under "
            f"{TESTS_PREFIX} that subclasses it and names this package, or add a "
            f"line to {allowlist_name} saying why it has none yet"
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
