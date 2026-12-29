# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Structural import-DAG and compatibility-shim guards for Mooncake P2P."""

import ast
from collections import defaultdict, deque
from pathlib import Path

import pytest

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import mooncake
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    base_worker,
    connector,
    mooncake_connector,
    mooncake_pull_connector,
    pull_worker,
    push_worker,
    scheduler,
)

pytestmark = pytest.mark.cpu_test

_PACKAGE_PREFIX = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake"
_SHIMS = frozenset({"mooncake_connector", "mooncake_pull_connector"})


def _module_name(pkg_root: Path, file_path: Path) -> str:
    rel = file_path.relative_to(pkg_root).with_suffix("")
    parts = rel.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _extract_imports(
    pkg_root: Path, file_path: Path, module_name: str
) -> tuple[set[str], set[str]]:
    """Return (internal_mooncake_modules, external_top_level_modules)."""
    tree = ast.parse(file_path.read_text())
    is_pkg = file_path.name == "__init__.py"
    pkg_parts = module_name.split(".") if module_name else []
    if not is_pkg and pkg_parts:
        pkg_parts = pkg_parts[:-1]

    all_modules = {
        _module_name(pkg_root, p)
        for p in pkg_root.rglob("*.py")
        if p.name != "__init__.py"
    }
    internal: set[str] = set()
    external: set[str] = set()

    def _record_full(name: str) -> None:
        if name == _PACKAGE_PREFIX:
            return
        if name.startswith(_PACKAGE_PREFIX + "."):
            sub = name.removeprefix(_PACKAGE_PREFIX + ".")
            # Normalize symbol imports down to their module if needed.
            if sub in all_modules:
                internal.add(sub)
            else:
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
    internal_deps: dict[str, set[str]] = {}
    external_deps: dict[str, set[str]] = {}
    for file_path in sorted(pkg_root.rglob("*.py")):
        if file_path.name == "__init__.py":
            continue
        mod = _module_name(pkg_root, file_path)
        internal, external = _extract_imports(pkg_root, file_path, mod)
        internal_deps[mod] = internal
        external_deps[mod] = external
    return internal_deps, external_deps


def test_mooncake_package_import_dag_is_acyclic():
    internal_deps, _ = _build_package_graph()
    in_degree = {mod: 0 for mod in internal_deps}
    reverse: dict[str, set[str]] = defaultdict(set)
    for mod, deps in internal_deps.items():
        for dep in deps:
            if dep in internal_deps:
                reverse[dep].add(mod)
                in_degree[mod] += 1

    queue = deque(mod for mod, deg in in_degree.items() if deg == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in reverse[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    cycle_nodes = sorted(mod for mod, deg in in_degree.items() if deg > 0)
    assert visited == len(internal_deps), (
        f"Import cycle detected in mooncake package: {cycle_nodes}"
    )


def test_mooncake_forbidden_import_edges():
    internal_deps, external_deps = _build_package_graph()

    # Leaf / core boundaries.
    assert not (internal_deps["metadata"] & {"protocol", "transfer_plan"})
    assert "transfer_plan" not in internal_deps["protocol"]
    assert internal_deps["transfer_plan"] <= {"metadata", "protocol"}
    assert "zmq" not in external_deps["transfer_plan"]

    # Scheduler stays free of ZMQ and data-plane/control modules.
    assert internal_deps["scheduler"] <= {"config", "metadata"}
    assert "zmq" not in external_deps["scheduler"]

    # Direction workers never import each other or the connector facade.
    assert "pull_worker" not in internal_deps["push_worker"]
    assert "push_worker" not in internal_deps["pull_worker"]
    for worker_mod in ("base_worker", "push_worker", "pull_worker"):
        assert "connector" not in internal_deps[worker_mod]

    # Base worker does not reach into direction workers or composed variants.
    assert not (
        internal_deps["base_worker"]
        & {"push_worker", "pull_worker", "layerwise", "connector"}
    )

    # Layerwise composes over kv_layout + transfer_plan, never concrete workers.
    assert not (
        internal_deps["layerwise"]
        & {"base_worker", "push_worker", "pull_worker", "connector"}
    )

    # Implementation modules never import the backward-compatibility shims.
    for mod, deps in internal_deps.items():
        if mod in _SHIMS:
            continue
        assert not (deps & _SHIMS), (
            f"Implementation module {mod!r} imports shim(s): {sorted(deps & _SHIMS)}"
        )


def test_mooncake_shims_and_factory_preserve_class_identity():
    assert mooncake_connector.MooncakeBaseConnector is connector.MooncakeBaseConnector
    assert mooncake_connector.MooncakeConnector is connector.MooncakeConnector
    assert (
        mooncake_connector.MooncakeConnectorScheduler
        is scheduler.MooncakeConnectorScheduler
    )
    assert mooncake_connector.MooncakeBaseWorker is base_worker.MooncakeBaseWorker
    assert (
        mooncake_connector.MooncakeConnectorWorker
        is push_worker.MooncakeConnectorWorker
    )
    assert mooncake_pull_connector.MooncakePullConnector is (
        connector.MooncakePullConnector
    )
    assert mooncake_pull_connector.MooncakePullConnectorWorker is (
        pull_worker.MooncakePullConnectorWorker
    )

    assert (
        KVConnectorFactory.get_connector_class(_connector_config("MooncakeConnector"))
        is connector.MooncakeConnector
    )
    assert (
        KVConnectorFactory.get_connector_class(
            _connector_config("MooncakePullConnector")
        )
        is connector.MooncakePullConnector
    )


def _connector_config(name: str):
    from vllm.config import KVTransferConfig

    return KVTransferConfig(kv_connector=name, kv_role="kv_producer")
