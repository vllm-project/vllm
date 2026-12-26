# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that every AMD specialized decode is held to the `DecodeNumerics` suite.

A specialized decode replaces a whole decoder layer with one hand-written
kernel, so "is it right?" cannot be answered by the surrounding code. The
shared `DecodeNumerics` suite derives both a float64 reference and an error
bound from one declaration of the arithmetic, instead of a hand-picked
tolerance. Nothing makes a package join it, which is how `mistral_large4`
reached five figures of kernel code with no numerics test.

A package is enforced when it is a directory named `specialized_decode` or
`mono` under `vllm/models/`, with an `__init__.py`, an `/amd/` path segment,
and no enclosing package of its own at the same enforcement.

A package is covered when some test module under `tests/` declares it:

    from tests.models.common.specialized_decode.numerics import DecodeNumerics


    class TestDeepseekV41MonoNumerics(DecodeNumerics):
        package = "vllm/models/deepseek_v41/amd/mono"

The declaration is read statically, so nothing here imports torch or the
contract. That static reading is the whole value of the gate - it runs on a
CPU agent in milliseconds - but it also means every way of faking a
declaration has to be rejected by reading alone, because there is no runtime
to catch it later. So the base class must resolve to the real contract
through an import rather than merely share its name, the declaration must be
a string literal in the subclass body, the class must be one pytest will
actually collect and run, and an inherited `package` does not count: the class
that runs is the one that must say what it covers. `package = None` opts a
shared base class out, including one this module defines for itself.

Collectability is read down the module-local base chain, not off the one
class, because pytest reads it that way: `__test__`, `__init__`, `__new__` and
a class-body `pytestmark` all reach a subclass from a base, and a shape that
only looks collected when you stop at the subclass is the shape worth hiding
one behind. Resolving the contract reads module scope the same way, counting
names rather than imports, so a module that imports the contract and then
binds that name to something else is not credited for the import.

Some decodes cannot be collected by name and are still covered. A multi-GPU
one needs a layer whose constructor is a collective over a process group the
collecting process does not have, so the suite is built inside a worker and a
module-level test fans it out. Such a class declares the test that runs it:

    class DSV41MonoFFNNumerics(DecodeNumerics):
        package = "vllm/models/deepseek_v41/amd/mono"
        driven_by = "test_the_ffn_meets_its_declared_numerics"

Declared, never inferred, and the named test has to be one pytest runs: at
module scope, named `test_...`, and not marked skip. Everything else holds
unchanged, so this widens what can be covered without widening what counts.

What static reading still cannot see, and what the contract would have to
check at runtime:

- whether the declared string names the package the test actually exercises
- whether a `skipif` the gate cannot evaluate leaves the adapter never running
  on the hardware it claims to cover
- whether a `driven_by` test ever reaches the suite it is declared to drive. A
  driver that exists, is collected, passes, and never calls `check_one`
  satisfies this gate. That is a smaller hole than having no way to declare
  the shape at all, which forced every multi-GPU decode onto the allowlist,
  but it is a hole, and `__init_subclass__` on the contract side is where it
  closes.

`DecodeNumerics` does not read `package` or `driven_by` yet. Open
`tests/models/common/specialized_decode/numerics.py` today and neither name
appears: the class is the `spec` fixture and four test methods, each reading
widths off the spec. So both attributes are a convention this gate enforces
statically and nothing enforces at runtime, until the first real adapter
(#76529) brings `__init_subclass__` and `check_one` with it. That is why the
allowlist keeps the gate green in the interim, and why a reviewer who goes
looking for `package` in the contract and finds nothing has not found a typo.

Packages that predate the contract are listed in
`tools/pre_commit/decode_numerics_allowlist.txt` so the gate starts green, and
`tests/tools/test_check_decode_numerics.py` holds that list to shrinking only.

Usage:
    python tools/pre_commit/check_decode_numerics.py
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = Path(__file__).resolve().parent / "decode_numerics_allowlist.txt"

MODELS_PREFIX = "vllm/models/"
TESTS_PREFIX = "tests/"

# The contract and its own self-test live here, so nothing under it registers
# a package.
CONTRACT_PREFIX = "tests/models/common/"

PACKAGE_DIR_NAMES = ("specialized_decode", "mono")
BASE_CLASS = "DecodeNumerics"
CONTRACT_MODULE = "tests.models.common.specialized_decode.numerics"
DECLARATION_ATTR = "package"

# The declared escape for a decode whose suite cannot be built at collection
# time. Names the test function that runs it instead.
DRIVER_ATTR = "driven_by"

# AMD only while the NVIDIA arm has no owner (see #68016). Widening the gate is
# deleting this constant and the filter that reads it.
VENDOR_SEGMENT = "amd"

_INIT_SUFFIX = "/__init__.py"

# Statements that hold module-level code, so a class under one is still a
# class pytest collects. `ast.TryStar` (`except*`) is 3.11+, and pre-commit
# builds this hook's venv from whatever `python` it finds rather than from
# vLLM's own interpreter, so it is looked up rather than named.
_NESTING_STATEMENTS: tuple[type[ast.AST], ...] = tuple(
    node
    for node in (
        ast.If,
        ast.Try,
        getattr(ast, "TryStar", None),
        ast.With,
        ast.AsyncWith,
        ast.ExceptHandler,
        ast.match_case,
    )
    if node is not None
)


class MissingTree(RuntimeError):
    """A directory this gate has to read is not in this checkout."""


def _tracked(prefix: str) -> list[str]:
    """Every tracked `.py` file under `prefix`, as repo-relative paths.

    Prefers `git ls-files` so local scratch files are never flagged, and falls
    back to a filesystem walk where there is no `.git` to ask.

    Raises `MissingTree` when `prefix` is not on disk, rather than returning no
    paths. Both readers are silent about an absent directory - `git ls-files`
    on one exits 0 with no output, and `Path.rglob` yields nothing - so an
    empty result means either "nothing here" or "not here at all", and only the
    first of those is a fact about the repository. The vLLM CI test image is
    the case that matters: it ships `tests/` and `tools/` but not `vllm/`, and
    reading that as an empty source tree reported all nine allowlisted packages
    as deleted instead of saying the tree was not there.
    """
    root = REPO_ROOT / prefix
    if not root.is_dir():
        raise MissingTree(
            f"{prefix} is not in this checkout ({REPO_ROOT}), so there is "
            "nothing to walk. This gate reads the source tree, so it needs a "
            "full checkout rather than a test image."
        )
    try:
        tracked = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", prefix],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        paths = tracked.splitlines()
    except (OSError, subprocess.CalledProcessError):
        paths = [p.relative_to(REPO_ROOT).as_posix() for p in root.rglob("*.py")]
    return sorted(path for path in paths if path.endswith(".py"))


def _is_enforced(package: str) -> bool:
    """True if this gate requires an adapter for `package`."""
    return f"/{VENDOR_SEGMENT}/" in package


def discover_packages() -> list[str]:
    """Every specialized-decode package under `vllm/models/`, sorted.

    A candidate is a directory named in `PACKAGE_DIR_NAMES` holding an
    `__init__.py`. Presence of `__init__.py` decides, never its contents: at
    least one is empty, and reading contents would make emptying a file a way
    to disappear a package.

    A candidate is a package unless another candidate encloses it *at the same
    enforcement*, which folds an implementation `mono/` into the
    `specialized_decode/` that owns it while keeping two that merely sit side
    by side. The enforcement clause matters: folding across it would let a
    `foo/mono/amd/specialized_decode/` disappear into a `foo/mono/` the gate
    does not enforce, and the AMD kernel would be neither covered, allowlisted,
    nor reported.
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
        if not any(
            package.startswith(f"{other}/")
            and _is_enforced(other) == _is_enforced(package)
            for other in candidates
        )
    )


def enforced_packages(packages: list[str]) -> list[str]:
    """The subset of `packages` this gate requires an adapter for."""
    return [package for package in packages if _is_enforced(package)]


def is_test_module(repo_path: str) -> bool:
    """True if `repo_path` is a pytest test module CI is expected to run.

    Duplicated from `check_test_tethering.py` rather than imported: that module
    needs `yaml` and `regex`, and this gate stays on the standard library.
    """
    if not repo_path.startswith(TESTS_PREFIX) or not repo_path.endswith(".py"):
        return False
    filename = repo_path.rsplit("/", 1)[-1]
    if filename in ("conftest.py", "__init__.py"):
        return False
    return filename.startswith("test_") or filename.endswith("_test.py")


def _module_level_classes(node: ast.AST) -> list[ast.ClassDef]:
    """Classes pytest would collect from a module, in source order.

    Not one in a function or another class: pytest collects neither, so
    counting one would invent coverage that never runs. One under an `if`,
    `try` or `match` is collected, so it counts.
    """
    found: list[ast.ClassDef] = []
    for field in ("body", "orelse", "finalbody", "handlers", "cases"):
        for child in getattr(node, field, None) or []:
            if isinstance(child, ast.ClassDef):
                found.append(child)
            elif isinstance(child, (*_NESTING_STATEMENTS, ast.Match)):
                found.extend(_module_level_classes(child))
    return found


def _module_level_functions(
    tree: ast.Module,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Functions pytest would collect from a module, by name.

    Same rule as `_module_level_classes`, and for the same reason: one nested
    in a function or a class is not a test pytest runs, so a driver declared to
    be one is not a driver.
    """
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in _module_scope(tree):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[stmt.name] = stmt
    return found


def _dotted_name(node: ast.expr) -> str | None:
    """`a.b.c` as a string, for a node built only of names and attributes."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _module_scope(tree: ast.Module) -> list[ast.stmt]:
    """Statements that run at module scope, flattened out of their nesting.

    One under an `if`, `try`, `with` or `match` is module scope. One in a
    function or class body is not: a name bound there is local to it, so an
    import tucked inside a helper never makes the module's own
    `DecodeNumerics` the contract.
    """
    found: list[ast.stmt] = []
    stack = list(tree.body)
    while stack:
        stmt = stack.pop()
        found.append(stmt)
        if isinstance(stmt, (*_NESTING_STATEMENTS, ast.Match)):
            for field in ("body", "orelse", "finalbody", "handlers", "cases"):
                stack.extend(getattr(stmt, field, None) or [])
    return found


def _binds(stmt: ast.stmt) -> set[str]:
    """Every name `stmt` binds, for the statement forms that bind one.

    `del` counts as a binding: it is a name the module does something to after
    the class statement ran, which is exactly what makes the class pytest
    collects stop being the one read here.
    """
    if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return {stmt.name}
    if isinstance(stmt, ast.ImportFrom):
        return {alias.asname or alias.name for alias in stmt.names}
    if isinstance(stmt, ast.Import):
        return {alias.asname or alias.name.split(".", 1)[0] for alias in stmt.names}
    targets: list[ast.expr] = []
    if isinstance(stmt, ast.Assign):
        targets = list(stmt.targets)
    elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
        targets = [stmt.target]
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        targets = [item.optional_vars for item in stmt.items if item.optional_vars]
    elif isinstance(stmt, ast.Delete):
        targets = list(stmt.targets)
    return {
        node.id
        for target in targets
        for node in ast.walk(target)
        if isinstance(node, ast.Name)
    }


def _module_bindings(tree: ast.Module) -> Counter[str]:
    """How many times each name is bound at module scope."""
    counts: Counter[str] = Counter()
    for stmt in _module_scope(tree):
        counts.update(_binds(stmt))
    return counts


def _contract_bindings(
    tree: ast.Module, bindings: Counter[str]
) -> tuple[set[str], set[str], set[str]]:
    """How this module refers to the contract.

    Returns `(class_names, modules, shadowed)`. `class_names` are names bound
    to `DecodeNumerics` itself, `modules` are names bound to the module that
    defines it, and `shadowed` are names an import bound to one of those and
    something at module scope then bound again.

    A name counts only when module scope binds it once, and that once is the
    import. Python has one binding per name, not one per import statement, so
    an import the gate can see is not yet a name the base resolves to: a module
    that imports the contract and then defines its own `class DecodeNumerics`,
    or imports it under an alias and then assigns over that alias, ends up with
    a base that is not the contract while still containing the import. Reading
    the imports alone credited every one of those.

    `shadowed` is carried out so the author is told that, rather than having
    the class quietly drop out of the walk because its base no longer resolves.
    """
    class_names: set[str] = set()
    modules: set[str] = set()
    for stmt in _module_scope(tree):
        if isinstance(stmt, ast.ImportFrom):
            module = stmt.module or ""
            for alias in stmt.names:
                if module == CONTRACT_MODULE and alias.name == BASE_CLASS:
                    class_names.add(alias.asname or alias.name)
                elif f"{module}.{alias.name}" == CONTRACT_MODULE:
                    modules.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == CONTRACT_MODULE and alias.asname:
                    modules.add(alias.asname)
    imported = class_names | modules
    shadowed = {name for name in imported if bindings[name] > 1}
    return class_names - shadowed, modules - shadowed, shadowed


def _names_contract(
    node: ast.ClassDef, class_names: set[str], modules: set[str]
) -> bool:
    """True if `node` lists the real contract as a base."""
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id in class_names:
            return True
        if isinstance(base, ast.Attribute) and base.attr == BASE_CLASS:
            if isinstance(base.value, ast.Name) and base.value.id in modules:
                return True
            if _dotted_name(base.value) == CONTRACT_MODULE:
                return True
    return False


def _mentions_contract(node: ast.ClassDef, shadowed: set[str]) -> bool:
    """True if `node` lists *something* called `DecodeNumerics` as a base.

    Deliberately looser than `_names_contract`: a class that subclasses a
    same-named local stub, or a name the contract was imported under and
    something else then took over, is reported rather than skipped, because
    skipping it would leave the author reading "has no DecodeNumerics
    subclass" about a file that plainly has one.
    """
    for base in node.bases:
        if isinstance(base, ast.Name) and (
            base.id == BASE_CLASS or base.id in shadowed
        ):
            return True
        if isinstance(base, ast.Attribute) and base.attr == BASE_CLASS:
            return True
    return False


def _contract_subclasses(
    classes: list[ast.ClassDef], class_names: set[str], modules: set[str]
) -> set[str]:
    """Names of module-level classes that reach the contract, transitively.

    A shared base defined in this module is itself a contract subclass, so the
    classes deriving from it are too. Resolving that is what makes the
    `package = None` opt-out the error messages recommend actually usable.
    """
    reaching = set(class_names)
    changed = True
    while changed:
        changed = False
        for node in classes:
            if node.name in reaching:
                continue
            if _names_contract(node, reaching, modules):
                reaching.add(node.name)
                changed = True
    return reaching - class_names


def _assigned_value(node: ast.ClassDef, attr: str) -> ast.expr | None:
    """The right-hand side of the *last* `attr = ...` in this class body.

    Last, not first: Python rebinds, so a body that assigns twice ends up with
    the second value, and reporting the first would register coverage for a
    class that opted out one line later.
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


def _ancestry(
    node: ast.ClassDef, by_name: dict[str, ast.ClassDef]
) -> list[ast.ClassDef]:
    """`node` and the module-local classes it derives from, nearest first.

    Only the ones this module defines: the contract itself is read from its own
    source elsewhere, and a base from a third module is out of reach of a gate
    that does not import. Breadth first, which is the order Python resolves a
    single-inheritance chain in, and the shape every adapter here has.
    """
    order = [node]
    seen = {node.name}
    index = 0
    while index < len(order):
        for base in order[index].bases:
            if (
                isinstance(base, ast.Name)
                and base.id in by_name
                and base.id not in seen
            ):
                seen.add(base.id)
                order.append(by_name[base.id])
        index += 1
    return order


def _defines(node: ast.ClassDef, names: tuple[str, ...]) -> str | None:
    """The first of `names` this class body defines as a method, if any."""
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            stmt.name in names
        ):
            return stmt.name
    return None


def _inherits_constructor(chain: list[ast.ClassDef]) -> tuple[str, str] | None:
    """The nearest `(class name, method)` in `chain` defining a constructor.

    Inherited counts: pytest checks whether the class *has* an `__init__` or
    `__new__`, not whether it wrote one, so a base that defines one takes every
    subclass out of collection with it.
    """
    for ancestor in chain:
        found = _defines(ancestor, ("__init__", "__new__"))
        if found is not None:
            return ancestor.name, found
    return None


def _collection_disabled_by(chain: list[ast.ClassDef]) -> str | None:
    """The class in `chain` whose `__test__` takes it out of collection.

    Nearest wins, the way attribute lookup does, so a subclass setting
    `__test__ = True` over a base's `False` is collected and is not reported.
    Anything other than a literal `True` is reported, including a value this
    gate cannot evaluate: pytest reads the attribute for truth, so a name or a
    call here decides collection at import time and nothing static can say
    which way.
    """
    for ancestor in chain:
        value = _assigned_value(ancestor, "__test__")
        if value is None:
            continue
        if isinstance(value, ast.Constant) and value.value is True:
            return None
        return ancestor.name
    return None


def _is_skip_marker(node: ast.expr) -> bool:
    """True if `node` is `pytest.mark.skip`, called or bare.

    Only the unconditional marker. A `skipif` carries a runtime condition this
    gate cannot evaluate, so it is left alone and named in the module
    docstring as a known blind spot.
    """
    if isinstance(node, ast.Call):
        node = node.func
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "skip"
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
    )


def _skips(value: ast.expr | None) -> bool:
    """True if a `pytestmark` value carries an unconditional skip.

    Both spellings, since both are used: one marker, or a list of them.
    """
    if value is None:
        return False
    marks = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
    return any(_is_skip_marker(mark) for mark in marks)


def _module_skip_markers(tree: ast.Module) -> bool:
    """True if a module-level `pytestmark` skips the whole file."""
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets = [t for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target]
            value = stmt.value
        else:
            continue
        if value is None or not any(t.id == "pytestmark" for t in targets):
            continue
        if _skips(value):
            return True
    return False


def _skipped_by(chain: list[ast.ClassDef]) -> str | None:
    """The class in `chain` whose body `pytestmark` skips it, if any.

    Every class in the chain, not just the one that runs, and no nearest-wins:
    pytest gathers marks along the whole MRO and unions them, so a subclass
    cannot take back a base's skip by assigning its own `pytestmark`.
    """
    for ancestor in chain:
        if _skips(_assigned_value(ancestor, "pytestmark")):
            return ancestor.name
    return None


def _driver_of(
    node: ast.ClassDef,
    where: str,
    package: str,
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    bindings: Counter[str],
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef | None, str | None]:
    """The test `node` declares runs it, as `(driver, error)`.

    `(None, None)` when the class declares no driver, which is the ordinary
    case of a `Test`-named class pytest collects by itself.

    A decode whose suite cannot exist at collection time is the case this is
    for: a multi-GPU one needs a layer whose constructor is a collective over a
    process group the collecting process does not have, so the class is built
    inside a worker and a module-level test fans it out. The class is then real
    coverage and pytest will never name it, which the `Test` rule alone cannot
    express.

    Declared, never inferred, and the declaration has to name a test that
    pytest actually runs: present at module scope, named so pytest collects it,
    and not marked skip. A driver that is missing or uncollectable is the same
    silent hole as a class that is, which is the property the `Test` rule was
    protecting.
    """
    declared = _assigned_value(node, DRIVER_ATTR)
    if declared is None:
        return None, None
    if not isinstance(declared, ast.Constant) or not isinstance(declared.value, str):
        error = (
            f"{where}: {node.name}.{DRIVER_ATTR} must be a string literal naming "
            "a test in this module, so it can be read without importing the test"
        )
        return None, error
    name = declared.value
    if node.name.startswith("Test"):
        error = (
            f"{where}: {node.name} declares {DRIVER_ATTR} {name!r} but is also "
            "named so pytest collects it, so the suite would run twice, the "
            f"second time without whatever {name} sets up. Rename the class, or "
            f"drop `{DRIVER_ATTR}`."
        )
        return None, error
    driver = functions.get(name)
    if driver is None:
        error = (
            f"{where}: {node.name}.{DRIVER_ATTR} names {name!r}, which is not a "
            "function at module scope in this module. A driver pytest cannot "
            "find runs nothing, and this class is the only thing holding "
            f"{package!r} covered."
        )
        return None, error
    if not driver.name.startswith("test_"):
        error = (
            f"{where}: {node.name}.{DRIVER_ATTR} names {name!r}, which pytest "
            "does not collect because it is not named test_... Rename it, so "
            "that declaring it is not the only thing making it look like a test."
        )
        return None, error
    if bindings[name] > 1:
        error = (
            f"{where}: module scope binds {name} more than once, so the "
            f"{DRIVER_ATTR} pytest runs need not be the one read here"
        )
        return None, error
    return driver, None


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

    classes = _module_level_classes(tree)
    functions = _module_level_functions(tree)
    bindings = _module_bindings(tree)
    class_names, modules, shadowed = _contract_bindings(tree, bindings)
    local_bases = _contract_subclasses(classes, class_names, modules)
    reaching = class_names | local_bases
    module_skipped = _module_skip_markers(tree)

    # Last definition wins, the way import does, so a chain walked from here
    # reaches the base that will actually be in place at collection.
    by_name = {node.name: node for node in classes}

    for node in classes:
        binds = _names_contract(node, reaching, modules)
        if not binds and not _mentions_contract(node, shadowed):
            continue
        where = f"{path}:{node.lineno}"
        if not binds:
            errors.append(
                f"{where}: {node.name} subclasses a {BASE_CLASS} that is not "
                f"{CONTRACT_MODULE}.{BASE_CLASS} - import the contract, so a "
                "same-named class cannot register a package it never checks"
            )
            continue
        # What the class says it covers comes first, so one run reports
        # everything wrong with the declaration rather than stopping at the
        # first thing wrong with the shape around it.
        value = _assigned_value(node, DECLARATION_ATTR)
        if isinstance(value, ast.Constant) and value.value is None:
            continue
        if value is None:
            errors.append(
                f"{where}: {node.name} subclasses {BASE_CLASS} but declares no "
                f"`{DECLARATION_ATTR}` - add "
                f'`{DECLARATION_ATTR} = "vllm/models/.../specialized_decode"` '
                f"naming the package it covers, or `{DECLARATION_ATTR} = None` "
                "if it is a shared base"
            )
            continue
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            errors.append(
                f"{where}: {node.name}.{DECLARATION_ATTR} must be a string "
                "literal, so it can be read without importing the test"
            )
            continue

        chain = _ancestry(node, by_name)
        driver, driver_error = _driver_of(node, where, value.value, functions, bindings)
        if driver_error is not None:
            errors.append(driver_error)
            continue
        if driver is None:
            # Collected by name, so the shape pytest reads has to hold.
            if not node.name.startswith("Test"):
                errors.append(
                    f"{where}: {node.name} subclasses {BASE_CLASS} but pytest "
                    "will not collect it - rename it so it starts with Test, "
                    f"declare the test that runs it with `{DRIVER_ATTR} = "
                    f'"test_..."`, or set `{DECLARATION_ATTR} = None` if it is '
                    "a shared base"
                )
                continue
            disabled = _collection_disabled_by(chain)
            if disabled is not None:
                where_set = (
                    "" if disabled == node.name else f" inherited from {disabled}"
                )
                errors.append(
                    f"{where}: {node.name} has `__test__` set to something "
                    f"other than True{where_set}, so pytest skips the class "
                    f"without failing - delete it, declare the test that runs "
                    f'it with `{DRIVER_ATTR} = "test_..."`, or set '
                    f"`{DECLARATION_ATTR} = None` if this one is not meant to run"
                )
                continue
        if bindings[node.name] > 1:
            errors.append(
                f"{where}: module scope binds {node.name} more than once, so "
                "the class pytest collects need not be this one - give each "
                "adapter its own name, and do not assign over it or delete it"
            )
            continue
        constructor = _inherits_constructor(chain)
        if constructor is not None:
            owner, method = constructor
            inherited = "" if owner == node.name else f", inherited from {owner}"
            why = (
                "so the suite cannot be built by the code that runs it"
                if driver is not None
                else "so pytest refuses to collect it and warns instead of failing"
            )
            errors.append(
                f"{where}: {node.name} has {method}{inherited}, {why} - build "
                f"what it needs in the `spec` fixture, or in the {DRIVER_ATTR} "
                "test if it cannot be built until that test runs"
            )
            continue
        # Whichever one pytest runs: the class when it is collected by name,
        # the driver when it is not.
        if driver is not None:
            marked = any(_is_skip_marker(d) for d in driver.decorator_list)
            runner = f"its {DRIVER_ATTR} {driver.name}"
        else:
            marked = _skipped_by(chain) is not None or any(
                _is_skip_marker(d) for d in node.decorator_list
            )
            runner = node.name
        if module_skipped or marked:
            errors.append(
                f"{where}: {runner} is marked skip, so {node.name} registers "
                f"{value.value} while running nothing - delete the marker, or "
                "add the package to the allowlist with a reason"
            )
            continue
        packages.append(value.value)
    return packages, errors


def covered_packages(known: set[str]) -> tuple[set[str], list[str]]:
    """Packages declared by some test module, as `(covered, errors)`.

    `known` is every package in the tree, not just the enforced ones, so an
    adapter written ahead of the gate is counted rather than rejected.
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
            # skipped rather than killing the hook. A missing file cannot hold
            # an adapter, and if it held the only one its package goes
            # uncovered and is reported.
            data = (REPO_ROOT / rel_path).read_bytes()
        except OSError:
            continue
        if needle not in data:
            continue
        try:
            source = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(
                f"{rel_path}: is not valid UTF-8, so it cannot be read: {exc}"
            )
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

    # Named by vendor, because `pre-commit run --all-files` prints this on every
    # PR in the repo. Someone who has never touched a specialized decode has to
    # be able to tell from the line alone that it is not about their change.
    pending = len(enforced - covered)
    print(
        f"note: {len(covered & enforced)} of {len(enforced)} "
        f"{VENDOR_SEGMENT.upper()} specialized-decode packages have a "
        f"{BASE_CLASS} adapter, {pending} pending "
        f"({MODELS_PREFIX}**/{VENDOR_SEGMENT}/, see #68016)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        return run_check()
    except MissingTree as exc:
        # One line rather than a traceback: the hook's output is read by
        # someone who was committing something else.
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
