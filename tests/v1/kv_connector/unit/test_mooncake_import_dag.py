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


def test_connector_shutdown_forwards_to_worker_idempotently():
    """MooncakeBaseConnector.shutdown() must forward to its worker (used by
    ensure_kv_transfer_shutdown) and remain safe when called repeatedly."""
    from unittest.mock import MagicMock

    conn = connector.MooncakeConnector.__new__(connector.MooncakeConnector)
    worker = MagicMock()
    conn.connector_worker = worker

    conn.shutdown()
    worker.shutdown.assert_called_once_with()

    # Scheduler-only connector (no worker) shuts down cleanly as a no-op.
    sched_conn = connector.MooncakePullConnector.__new__(
        connector.MooncakePullConnector
    )
    sched_conn.connector_worker = None
    sched_conn.shutdown()


@pytest.mark.asyncio
async def test_peer_directory_query_cancellation_releases_waiters(monkeypatch):
    """Cancelling the initiator of a bootstrap query must not leave concurrent
    waiters stuck on an unset Event."""
    import asyncio
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import control

    started = asyncio.Event()
    never = asyncio.Event()

    async def slow_query(_addr: str, *, timeout: float):
        started.set()
        await never.wait()
        return {}

    monkeypatch.setattr(control, "query_bootstrap_workers", slow_query)
    directory = control.PeerDirectory(
        local_engine_id="d0",
        local_tp_size=1,
        transfer_topo=MagicMock(),
        connector_timeout=1.0,
    )

    t1 = asyncio.create_task(directory.query("http://bootstrap:9999"))
    await started.wait()
    t2 = asyncio.create_task(directory.query("http://bootstrap:9999"))
    await asyncio.sleep(0)

    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1

    await asyncio.wait_for(t2, timeout=2.0)
    assert "http://bootstrap:9999" not in directory.pending_queries


def test_registered_kv_layout_register_is_transactional():
    """A failed registration must not pollute layout_id or block a retry."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.kv_layout import (
        RegisteredKVLayout,
    )

    vllm_cfg = SimpleNamespace(speculative_config=None)
    kv_cfg = SimpleNamespace(
        transfer_group_ids=(),
        transfer_groups=(),
        transfer_group_index_by_layer={},
        hisparse_shared_host_pool=False,
    )
    backend = MagicMock()
    layout = RegisteredKVLayout(
        vllm_cfg,  # type: ignore[arg-type]
        kv_cfg,  # type: ignore[arg-type]
        tp=(1, 0),
        pp_size=1,
        backend=backend,
    )

    class _EmptyViews:
        memory = SimpleNamespace(segments=(), layer_spans={}, registration_tensors={})
        kernel_block_sizes: dict[int, int] = {}

        def __iter__(self):
            return iter(())

    with pytest.raises(RuntimeError, match="No KV cache tensors"):
        layout.register(_EmptyViews())  # type: ignore[arg-type]

    assert layout.layout_id == 0
    assert not layout.seen_base_addresses
    backend.register_regions.assert_not_called()


@pytest.mark.asyncio
async def test_peer_directory_rejects_incomplete_pp_topology(monkeypatch):
    """PeerDirectory must not publish an engine whose PP ranks have gaps."""
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import control

    async def partial_query(_addr: str, *, timeout: float):
        return {
            "0": {
                "engine_id": "p0",
                "worker_addr": {"0": {"0": "tcp://h:1", "2": "tcp://h:3"}},
            }
        }

    monkeypatch.setattr(control, "query_bootstrap_workers", partial_query)
    directory = control.PeerDirectory(
        local_engine_id="d0",
        local_tp_size=1,
        transfer_topo=MagicMock(),
        connector_timeout=1.0,
    )
    await directory.query("http://bootstrap:9999")
    assert not directory.has_engine("p0")


def test_worker_shutdown_drains_sender_executor_before_loop_stop(monkeypatch):
    """Regular Push shutdown must drain _sender_executor(wait=True) before
    stopping sender_loop/ROUTER so peers never reuse target blocks mid-write."""
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        control,
        push_worker,
    )

    events: list[str] = []

    class _FakeExecutor:
        def shutdown(self, wait: bool = True) -> None:
            events.append(f"executor_shutdown(wait={wait})")

    monkeypatch.setattr(
        control,
        "_stop_loop",
        lambda _loop, _thread: events.append("stop_loop") or True,
    )

    worker = push_worker.MooncakeConnectorWorker.__new__(
        push_worker.MooncakeConnectorWorker
    )
    worker._shutdown = False
    worker.is_kv_consumer = False
    worker.is_kv_producer = True
    worker._sender_executor = _FakeExecutor()  # type: ignore[assignment]
    worker._event_executor = MagicMock()
    worker.sender_loop = MagicMock()
    worker._sender_listener_t = MagicMock()
    worker.async_zmq_ctx = MagicMock()
    worker.transfer_backend = MagicMock()

    worker.shutdown()
    assert events == ["executor_shutdown(wait=True)", "stop_loop"]


def test_layerwise_check_coverage_skips_empty_local_block_ids():
    """An empty-block request (e.g. full prefix hit) must not raise IndexError
    or drop coverage tracking for sibling requests in the same ACK."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.layerwise import (
        LayerwiseWriteEngine,
        _LayerMeta,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
        PullReqMeta,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
        MooncakeXferResponse,
        MooncakeXferResponseStatus,
    )

    engine = LayerwiseWriteEngine.__new__(LayerwiseWriteEngine)
    engine.received_layers = {}
    engine._layer_meta = {
        "layer0": _LayerMeta(
            group_index=0,
            layer_index=0,
            block_size=16,
            kind="attention",
            num_speculative_blocks=0,
        ),
        "layer1": _LayerMeta(
            group_index=0,
            layer_index=1,
            block_size=16,
            kind="attention",
            num_speculative_blocks=0,
        ),
    }

    response = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.FINISH,
        ok_reqs=["empty-req", "active-req"],
        covered_layers=["layer0"],
    )
    pull_metas = {
        "empty-req": PullReqMeta(
            d_req_id="empty-req",
            transfer_id="t-empty",
            local_block_ids=[],
            remote_engine_id="p0",
            remote_bootstrap_addr="http://p:8998",
            pull_tasks_count=1,
        ),
        "active-req": PullReqMeta(
            d_req_id="active-req",
            transfer_id="t-active",
            local_block_ids=[[1, 2]],
            remote_engine_id="p0",
            remote_bootstrap_addr="http://p:8998",
            pull_tasks_count=1,
        ),
    }

    assert engine.check_coverage(response, pull_metas) == ["active-req"]
