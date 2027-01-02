# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Structural import-DAG guards for the Mooncake KV connector package."""

import ast
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1 import mooncake

pytestmark = pytest.mark.cpu_test

_PACKAGE_PREFIX = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake"
_SHIMS = frozenset({"mooncake_connector", "mooncake_pull_connector"})


def _module_name(pkg_root: Path, file_path: Path) -> str:
    rel = file_path.relative_to(pkg_root).with_suffix("")
    parts = rel.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or "__init__"


def _extract_imports(
    all_modules: set[str], file_path: Path, module_name: str
) -> tuple[set[str], set[str]]:
    """Return (internal_mooncake_modules, external_top_level_modules)."""
    tree = ast.parse(file_path.read_text())
    is_pkg = file_path.name == "__init__.py"
    pkg_parts = [] if module_name == "__init__" else module_name.split(".")
    if not is_pkg and pkg_parts:
        pkg_parts = pkg_parts[:-1]

    internal: set[str] = set()
    external: set[str] = set()

    def _record_full(name: str) -> None:
        if name == _PACKAGE_PREFIX:
            internal.add("__init__")
            return
        if name.startswith(_PACKAGE_PREFIX + "."):
            sub = name.removeprefix(_PACKAGE_PREFIX + ".")
            parts = sub.split(".")
            while parts:
                candidate = ".".join(parts)
                if candidate in all_modules:
                    internal.add(candidate)
                    break
                parts.pop()
        else:
            external.add(name.split(".")[0])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _record_full(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up else list(pkg_parts)
                if node.module:
                    full = ".".join([_PACKAGE_PREFIX, *base, node.module])
                    _record_full(full)
                    for alias in node.names:
                        _record_full(f"{full}.{alias.name}")
                else:
                    for alias in node.names:
                        _record_full(".".join([_PACKAGE_PREFIX, *base, alias.name]))
            elif node.module is not None:
                _record_full(node.module)
                if node.module == _PACKAGE_PREFIX or node.module.startswith(
                    _PACKAGE_PREFIX + "."
                ):
                    for alias in node.names:
                        _record_full(f"{node.module}.{alias.name}")

    internal.discard(module_name)
    return internal, external


def _build_package_graph() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    pkg_root = Path(mooncake.__file__).parent
    py_files = sorted(pkg_root.rglob("*.py"))
    all_modules = {_module_name(pkg_root, p) for p in py_files}
    internal_deps: dict[str, set[str]] = {}
    external_deps: dict[str, set[str]] = {}
    for file_path in py_files:
        mod = _module_name(pkg_root, file_path)
        internal, external = _extract_imports(all_modules, file_path, mod)
        internal_deps[mod] = internal
        external_deps[mod] = external
    return internal_deps, external_deps


def test_mooncake_package_import_dag_is_acyclic():
    internal_deps, _ = _build_package_graph()
    sorter = TopologicalSorter(
        {mod: deps & internal_deps.keys() for mod, deps in internal_deps.items()}
    )
    try:
        sorter.prepare()
    except CycleError as exc:
        pytest.fail(f"Import cycle detected in mooncake package: {exc.args[1]}")


def test_mooncake_forbidden_import_edges():
    internal_deps, external_deps = _build_package_graph()

    # Leaf and pure-planning boundaries stay free of ZMQ and runtime modules.
    assert internal_deps["metadata"] == set()
    assert internal_deps["config"] == set()
    assert internal_deps["protocol"] <= {"metadata"}
    assert internal_deps["transfer_plan"] <= {"metadata", "protocol"}
    assert internal_deps["scheduler"] <= {"config", "metadata"}
    for pure_mod in ("metadata", "config", "protocol", "transfer_plan", "scheduler"):
        assert "zmq" not in external_deps[pure_mod], (
            f"Module {pure_mod!r} must not import zmq"
        )

    # Direction workers stay independent; base_worker stays variant-free.
    assert "pull_worker" not in internal_deps["push_worker"]
    assert "push_worker" not in internal_deps["pull_worker"]
    for worker_mod in ("base_worker", "push_worker", "pull_worker"):
        assert "connector" not in internal_deps[worker_mod]
    assert not (
        internal_deps["base_worker"]
        & {"push_worker", "pull_worker", "layerwise", "connector"}
    )
    assert not (
        internal_deps["layerwise"]
        & {"base_worker", "push_worker", "pull_worker", "connector"}
    )

    # Implementation modules never import compatibility shims; native transfer
    # backends stay encapsulated under transfer/.
    concrete_backends = {"transfer.te", "transfer.tent"}
    backend_allowed = {
        "config_report",
        "transfer.factory",
        "transfer.te",
        "transfer.tent",
    } | _SHIMS
    for mod, deps in internal_deps.items():
        if mod not in _SHIMS:
            assert not (deps & _SHIMS), (
                f"Module {mod!r} imports shim(s): {sorted(deps & _SHIMS)}"
            )
        if mod not in backend_allowed:
            assert not (deps & concrete_backends), (
                f"Module {mod!r} imports concrete backend(s) "
                f"{sorted(deps & concrete_backends)}; use transfer.factory/backend"
            )
            assert "mooncake" not in external_deps[mod], (
                f"Module {mod!r} imports native mooncake directly"
            )
