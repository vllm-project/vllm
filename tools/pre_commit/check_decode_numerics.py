# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that every AMD specialized decode is held to the `DecodeNumerics` suite.

A specialized decode replaces a whole decoder layer with one hand-written
kernel, so "is it right?" cannot be answered by the surrounding code. The
shared `DecodeNumerics` suite answers it the same way for every model: the
model declares the arithmetic it performs, and the suite derives both a
float64 reference and an error bound from that one declaration, rather than
comparing against a hand-picked tolerance.

Nothing makes a package join. A package can reach five figures of kernel code
with no numerics test at all, which is how `mistral_large4` got there, so this
gate blocks the next one rather than trusting a convention.

A package is enforced when it is a directory named `specialized_decode` or
`mono` under `vllm/models/`, with an `__init__.py`, an `/amd/` path segment,
and no enclosing package of its own (a `mono/` nested inside a
`specialized_decode/` is part of that parent, not a package in its own right).

A package is covered when some test module under `tests/` declares it:

    class TestDeepseekV41MonoNumerics(DecodeNumerics):
        package = "vllm/models/deepseek_v41/amd/mono"

The declaration is read statically, so nothing here imports torch or the
contract. It must be a string literal in the subclass body; an inherited
`package` does not count, because the class that runs is the one that must say
what it covers. `package = None` opts a shared base class out.

Packages that predate the contract are listed in
`tools/pre_commit/decode_numerics_allowlist.txt` so the gate starts green. The
list shrinks as adapters land; `tests/tools/test_check_decode_numerics.py`
holds it to that.

Usage:
    python tools/pre_commit/check_decode_numerics.py
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = Path(__file__).resolve().parent / "decode_numerics_allowlist.txt"

MODELS_PREFIX = "vllm/models/"
TESTS_PREFIX = "tests/"

# `tests/models/common/` is the contract itself - the suite and its own
# self-test live there. A model adapter lives under its model's test tree, so
# nothing here can register a package.
CONTRACT_PREFIX = "tests/models/common/"

PACKAGE_DIR_NAMES = ("specialized_decode", "mono")
BASE_CLASS = "DecodeNumerics"
DECLARATION_ATTR = "package"

# Enforcement is AMD-only for now: the T2 contract is validated on MI300X and
# MI355X, and the NVIDIA arm has no owner yet (see #68016). Widening the gate
# to every vendor is deleting this constant and the filter that reads it.
VENDOR_SEGMENT = "amd"

_INIT_SUFFIX = "/__init__.py"


def _tracked(prefix: str) -> list[str]:
    """Every tracked `.py` file under `prefix`, as repo-relative paths.

    Prefers `git ls-files` so a developer's local scratch files are never
    flagged; falls back to a filesystem walk when run outside a git checkout,
    because the CI test images bake in the tree with no `.git`.
    """
    try:
        tracked = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", prefix],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        paths = tracked.splitlines()
    except (OSError, subprocess.CalledProcessError):
        root = REPO_ROOT / prefix
        paths = [p.relative_to(REPO_ROOT).as_posix() for p in root.rglob("*.py")]
    return sorted(path for path in paths if path.endswith(".py"))


def discover_packages() -> list[str]:
    """Every specialized-decode package under `vllm/models/`, sorted.

    A candidate is a directory named in `PACKAGE_DIR_NAMES` holding an
    `__init__.py`. A candidate is a package unless another candidate encloses
    it, which folds an implementation `mono/` into the `specialized_decode/`
    that owns it while keeping two packages that merely sit side by side.
    Presence of `__init__.py` is the test, never its contents: at least one is
    empty, and reading contents would make emptying a file a way to disappear
    a package.
    """
    candidates = set()
    for path in _tracked(MODELS_PREFIX):
        if not path.endswith(_INIT_SUFFIX):
            continue
        package = path[: -len(_INIT_SUFFIX)]
        if package.rsplit("/", 1)[-1] in PACKAGE_DIR_NAMES:
            candidates.add(package)
    return sorted(
        package
        for package in candidates
        if not any(package.startswith(f"{other}/") for other in candidates)
    )


def enforced_packages(packages: list[str]) -> list[str]:
    """The subset of `packages` this gate requires an adapter for."""
    return [package for package in packages if f"/{VENDOR_SEGMENT}/" in package]


def is_test_module(repo_path: str) -> bool:
    """True if `repo_path` is a pytest test module CI is expected to run.

    A `tests/**/test_*.py` or `*_test.py`, but not `conftest.py` /
    `__init__.py` or other helper modules. Duplicated from
    `check_test_tethering.py` rather than imported: that module needs `yaml`
    and `regex`, and this gate stays on the standard library.
    """
    if not repo_path.startswith(TESTS_PREFIX) or not repo_path.endswith(".py"):
        return False
    filename = repo_path.rsplit("/", 1)[-1]
    if filename in ("conftest.py", "__init__.py"):
        return False
    return filename.startswith("test_") or filename.endswith("_test.py")


def _module_level_classes(node: ast.AST) -> list[ast.ClassDef]:
    """Classes pytest would collect from a module.

    Descends through `if` / `try` / `with` but not into functions or other
    classes, because pytest collects neither a function-local nor a nested
    class. Counting one would invent coverage that never runs.
    """
    found: list[ast.ClassDef] = []
    for field in ("body", "orelse", "finalbody", "handlers"):
        for child in getattr(node, field, None) or []:
            if isinstance(child, ast.ClassDef):
                found.append(child)
            elif isinstance(
                child, (ast.If, ast.Try, ast.With, ast.AsyncWith, ast.ExceptHandler)
            ):
                found.extend(_module_level_classes(child))
    return found


def _subclasses_contract(node: ast.ClassDef) -> bool:
    """True if `node` lists `DecodeNumerics` as a base, plain or dotted."""
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == BASE_CLASS:
            return True
        if isinstance(base, ast.Attribute) and base.attr == BASE_CLASS:
            return True
    return False


def _declared_value(node: ast.ClassDef) -> ast.expr | None:
    """The right-hand side of `package = ...` in this class body, if any.

    Only this body: an inherited declaration does not count, because the
    subclass pytest collects is the one that has to say what it covers.
    """
    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == DECLARATION_ATTR:
                    return stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == DECLARATION_ATTR
        ):
            return stmt.value
    return None


def declarations_in(source: str, path: str) -> tuple[list[str], list[str]]:
    """Packages declared by `source`, as `(packages, errors)`.

    Every way of getting the declaration wrong is an error rather than a
    silent skip - a skipped class is a package that looks covered and is not.
    """
    packages: list[str] = []
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [], [f"{path}:{exc.lineno}: cannot parse: {exc.msg}"]

    for node in _module_level_classes(tree):
        if not _subclasses_contract(node):
            continue
        where = f"{path}:{node.lineno}"
        value = _declared_value(node)
        if isinstance(value, ast.Constant) and value.value is None:
            continue
        if not node.name.startswith("Test"):
            errors.append(
                f"{where}: {node.name} subclasses {BASE_CLASS} but pytest will "
                f"not collect it - rename it so it starts with Test, or set "
                f"`{DECLARATION_ATTR} = None` if it is a shared base"
            )
            continue
        if value is None:
            errors.append(
                f"{where}: {node.name} subclasses {BASE_CLASS} but declares no "
                f"`{DECLARATION_ATTR}` - add "
                f'`{DECLARATION_ATTR} = "vllm/models/.../specialized_decode"` '
                "naming the package it covers"
            )
            continue
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            errors.append(
                f"{where}: {node.name}.{DECLARATION_ATTR} must be a string "
                "literal, so it can be read without importing the test"
            )
            continue
        packages.append(value.value)
    return packages, errors


def covered_packages(known: set[str]) -> tuple[set[str], list[str]]:
    """Packages declared by some test module, as `(covered, errors)`.

    `known` is every specialized-decode package in the tree, not just the
    enforced ones, so an adapter written for a package this gate does not yet
    require is counted rather than rejected.
    """
    covered: set[str] = set()
    errors: list[str] = []
    for rel_path in _tracked(TESTS_PREFIX):
        if not is_test_module(rel_path) or rel_path.startswith(CONTRACT_PREFIX):
            continue
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        if BASE_CLASS not in source:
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
                f"{path}:{lineno}: {package} has no trailing '# <reason>' - say "
                "why it has no adapter yet"
            )
            continue
        if package in packages:
            errors.append(f"{path}:{lineno}: {package} is listed twice")
            continue
        packages.add(package)
    return packages, errors


def run_check() -> int:
    """Report every unregistered package and stale allowlist entry."""
    packages = discover_packages()
    enforced = set(enforced_packages(packages))
    allowlisted, errors = load_allowlist(ALLOWLIST_PATH)
    covered, declaration_errors = covered_packages(set(packages))
    errors.extend(declaration_errors)

    allowlist_name = ALLOWLIST_PATH.name
    for package in sorted(enforced - covered - allowlisted):
        errors.append(
            f"{package} has no {BASE_CLASS} subclass - add a test under tests/ "
            f"that subclasses it and names this package, or add a line to "
            f"{allowlist_name} saying why it has none yet"
        )
    for package in sorted(allowlisted & covered):
        errors.append(
            f"{package} now has a {BASE_CLASS} subclass - delete its line from "
            f"{allowlist_name}"
        )
    for package in sorted(allowlisted - set(packages)):
        errors.append(
            f"{package} is not a specialized-decode package any more - remove "
            f"it from {allowlist_name}"
        )
    for package in sorted(allowlisted & (set(packages) - enforced)):
        errors.append(
            f"{package} is outside the enforced scope, so it needs no entry - "
            f"remove it from {allowlist_name}"
        )

    for error in sorted(errors):
        print(f"error: {error}")
    if errors:
        print(
            f"\nA specialized decode is held to the {BASE_CLASS} suite rather "
            "than to a tolerance of its own. See tests/AGENTS.md."
        )
        return 1

    pending = len(enforced - covered)
    print(
        f"note: {len(covered & enforced)} of {len(enforced)} enforced "
        f"specialized-decode packages have a {BASE_CLASS} adapter, "
        f"{pending} pending"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    return run_check()


if __name__ == "__main__":
    sys.exit(main())
