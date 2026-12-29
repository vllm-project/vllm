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


def test_shims_are_reexports_only():
    """Shims may only contain a docstring, imports, and a literal __all__."""
    pkg_root = Path(mooncake.__file__).parent
    for shim_name in sorted(_SHIMS):
        tree = ast.parse((pkg_root / f"{shim_name}.py").read_text())
        for idx, stmt in enumerate(tree.body):
            if (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == "__all__"
                and isinstance(stmt.value, (ast.List, ast.Tuple))
                and all(
                    isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    for elt in stmt.value.elts
                )
            ):
                continue
            raise AssertionError(
                f"Shim {shim_name}.py must contain only re-exports; "
                f"found {type(stmt).__name__} at line {stmt.lineno}"
            )


def test_package_initializers_are_empty():
    """Keep __init__.py files empty so implicit import edges cannot creep in."""
    pkg_root = Path(mooncake.__file__).parent
    for init_path in sorted(pkg_root.rglob("__init__.py")):
        tree = ast.parse(init_path.read_text())
        assert not tree.body, (
            f"Initializer {init_path.relative_to(pkg_root)} must stay empty"
        )


def test_backend_ownership():
    """Concrete transfer backend implementations belong only under transfer/."""
    internal_deps, external_deps = _build_package_graph()
    concrete_backends = {"transfer.te", "transfer.tent"}
    allowed = {"transfer.factory", "transfer.te", "transfer.tent"} | _SHIMS
    for mod, deps in internal_deps.items():
        if mod in allowed:
            continue
        leaked = deps & concrete_backends
        assert not leaked, (
            f"Module {mod!r} imports concrete backend(s) {sorted(leaked)}; "
            "route through transfer.factory / transfer.backend instead"
        )
        assert "mooncake" not in external_deps[mod], (
            f"Module {mod!r} imports native mooncake directly; "
            "route through transfer.factory / transfer.te"
        )


def test_worker_direction_boundaries():
    """Push and Pull workers stay independent; base_worker stays variant-free."""
    assert not issubclass(
        pull_worker.MooncakePullConnectorWorker,
        push_worker.MooncakeConnectorWorker,
    )
    assert not issubclass(
        push_worker.MooncakeConnectorWorker,
        pull_worker.MooncakePullConnectorWorker,
    )
    pkg_root = Path(mooncake.__file__).parent
    base_src = (pkg_root / "base_worker.py").read_text()
    assert "layerwise" not in base_src.lower(), (
        "base_worker.py must not reference layerwise"
    )
    tree = ast.parse(base_src)
    referenced_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            referenced_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            referenced_names.add(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            referenced_names.add(node.name)
    forbidden_attrs = (
        "_layerwise_engine",
        "_leases",
        "_pcp_armed_reqs",
        "_reader_executor",
    )
    for attr in forbidden_attrs:
        assert attr not in referenced_names, (
            f"base_worker.py must not reference variant-specific symbol {attr!r}"
        )


def test_leaf_module_dependencies():
    """Pin exact internal dependency sets of leaf modules to prevent drift."""
    internal_deps, external_deps = _build_package_graph()
    assert internal_deps["metadata"] == set()
    assert internal_deps["config"] == set()
    assert internal_deps["protocol"] <= {"metadata"}
    assert internal_deps["transfer_plan"] <= {"metadata", "protocol"}
    for leaf in ("metadata", "config", "protocol", "transfer_plan"):
        assert "zmq" not in external_deps[leaf], f"Leaf {leaf!r} must not import zmq"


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
    conn.shutdown()
    assert worker.shutdown.call_count == 2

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


def test_layerwise_per_writer_readiness_does_not_copy_sibling_writer_early():
    """Two distinct KV cache writers sharing layer index 0 must track readiness
    independently so saving writer A never submits writer B before B runs."""
    from collections import defaultdict
    from concurrent.futures import Future
    from queue import SimpleQueue
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.layerwise import (
        Destination,
        LayerTransfer,
        LayerwiseWriteEngine,
        PeerLayout,
        RequestState,
        _LayerMeta,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
        BlockCopy,
    )

    engine = LayerwiseWriteEngine.__new__(LayerwiseWriteEngine)
    engine._is_producer = True
    engine.logical_block_size = 16
    engine._connector_config = SimpleNamespace(layerwise_transfer_interval=1)  # type: ignore[assignment]
    engine._worker_config = SimpleNamespace(abort_request_timeout=300.0)  # type: ignore[assignment]
    engine.layer_index_by_name = {
        "model.layers.0.self_attn": 0,
        "model.layers.0.other_attn": 0,
    }
    engine._layer_meta = {
        "model.layers.0.self_attn": _LayerMeta(0, 0, 16, "attention", 0),
        "model.layers.0.other_attn": _LayerMeta(0, 0, 16, "attention", 0),
    }
    engine._prefix_layer_names = ()
    engine._saved_layer_indices = set()
    engine.cached_block_slices = {}
    engine._pending_batches = {}
    engine._completed_sends = SimpleQueue()
    engine._lease_renewals = SimpleQueue()
    engine._transfer_futures = defaultdict(set)
    engine._in_flight_keys = set()
    engine._dest_futures = defaultdict(set)
    engine.retired_transfer_expiry_times = __import__("collections").OrderedDict()
    engine.request_handler = SimpleNamespace(  # type: ignore[assignment]
        get_decode_ready_requests=lambda: (),
        schedule_completion_ack=lambda *a, **kw: None,
    )

    submitted_names: list[str] = []

    class _RecordingExec:
        def submit(self, _fn, _session, tasks, _ev):
            submitted_names.extend(t.kv_cache_name for t in tasks)
            return Future()

    engine.host = SimpleNamespace(  # type: ignore[assignment]
        _sender_executor=_RecordingExec(), pcp_rank=0, record_kv_expired=lambda: None
    )
    engine._record_event = lambda: object()  # type: ignore[method-assign, assignment]

    wk = ("127.0.0.1", 10000, 0, 0, 0)
    pl = PeerLayout(
        layers={
            "model.layers.0.self_attn": LayerTransfer(
                0, 1, [BlockCopy(0, 0, 1024, 1024, 1024)]
            ),
            "model.layers.0.other_attn": LayerTransfer(
                0, 1, [BlockCopy(2048, 2048, 1024, 1024, 1024)]
            ),
        },
        covered_layers=["model.layers.0.other_attn", "model.layers.0.self_attn"],
        expected_workers=frozenset({wk}),
    )
    st = RequestState("t-0")
    st.req_id = "r-0"
    st.block_ids = ((0,),)
    st.num_prompt_tokens = 16
    st.scheduled_end_tokens = 16
    meta = SimpleNamespace(
        remote_hostname="127.0.0.1",
        remote_port=10000,
        remote_tp_rank=0,
        remote_pp_rank=0,
        remote_pcp_rank=0,
        worker_key=wk,
        req_blocks={"d-0": ("t-0", [[0]])},
        req_num_external_tokens={"d-0": 16},
    )
    st.destinations[wk] = Destination(
        remote_req_id="d-0",
        meta=meta,  # type: ignore[arg-type]
        layout=pl,
        required_layers=("model.layers.0.self_attn", "model.layers.0.other_attn"),
    )
    engine.requests_to_send = {"t-0": st}
    engine.prefilling_transfer_ids = ("t-0",)

    engine.save_kv_layer("model.layers.0.self_attn")
    assert submitted_names == ["model.layers.0.self_attn"]

    engine.save_kv_layer("model.layers.0.other_attn")
    assert submitted_names == [
        "model.layers.0.self_attn",
        "model.layers.0.other_attn",
    ]


def test_config_rejects_non_finite_lease_duration():
    """kv_lease_duration must reject NaN, inf, and non-positive values."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
        _parse_lease,
    )

    for bad in ("nan", "inf", "-inf", float("nan"), float("inf"), 0, -1):
        with pytest.raises(ValueError, match="finite positive"):
            _parse_lease(bad)
    assert _parse_lease(30) == 30.0
    assert _parse_lease(None) is None


def test_scheduler_ignores_invalid_remote_prefill_route():
    """Missing routing fields must not crash with KeyError on pre-schedule
    cancel or clobber sibling MultiConnector backends' shared flags."""
    from types import SimpleNamespace

    sched = scheduler.MooncakeConnectorScheduler.__new__(
        scheduler.MooncakeConnectorScheduler
    )
    sched.is_kv_producer = False
    sched._lease_reqs = {}
    sched._reqs_need_recv = {}

    for missing in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id"):
        params = {
            "do_remote_prefill": True,
            "remote_engine_id": "p0",
            "remote_bootstrap_addr": "http://p0:8998",
            "transfer_id": "t-1",
        }
        del params[missing]
        req = SimpleNamespace(
            request_id=f"req-{missing}",
            kv_transfer_params=params,
            status=None,
        )
        # Missing route leaves shared flag untouched and queues nothing.
        sched.update_state_after_alloc(req, None, 0)  # type: ignore[arg-type]
        assert params["do_remote_prefill"] is True
        assert req.request_id not in sched._reqs_need_recv
        # Pre-schedule cancellation must not queue an incomplete release.
        assert sched.request_finished(req, ()) == (False, None)  # type: ignore[arg-type]
        assert params["do_remote_prefill"] is True
        assert req.request_id not in sched._reqs_need_recv

    # MultiConnector mixed-role: Mooncake kv_producer sees a NIXL kv_consumer
    # request (missing Mooncake routing fields) without raising AssertionError.
    sched.is_kv_producer = True
    nixl_params = {"do_remote_prefill": True, "remote_engine_id": "nixl-0"}
    nixl_req = SimpleNamespace(
        request_id="req-nixl", kv_transfer_params=nixl_params, status=None
    )
    assert sched.get_num_new_matched_tokens(nixl_req, 0) == (0, False)  # type: ignore[arg-type]
    sched.update_state_after_alloc(nixl_req, None, 0)  # type: ignore[arg-type]
    assert sched.request_finished(nixl_req, ()) == (False, None)  # type: ignore[arg-type]
    assert nixl_params["do_remote_prefill"] is True


@pytest.mark.asyncio
async def test_listener_ignores_malformed_multipart_frames():
    """A malformed 3-frame ZMQ message must be dropped without killing the loop."""
    import asyncio
    import threading

    import zmq

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import control

    handled: list[bytes] = []

    class _FakeSock:
        def __init__(self):
            self._msgs = [
                [b"id", b"extra", b"bad"],
                [b"id", b"good"],
            ]

        def setsockopt(self, *_args):
            pass

        def bind_to_random_port(self, _addr: str) -> int:
            return 54321

        async def recv_multipart(self):
            if self._msgs:
                return self._msgs.pop(0)
            await done_event.wait()
            raise zmq.ContextTerminated()

        def close(self, linger: int = 0):
            pass

    class _FakeCtx:
        def socket(self, _kind):
            return _FakeSock()

    ready = threading.Event()
    done_event = asyncio.Event()

    async def _noop_register():
        pass

    async def _no_control(_id, _data, _sock):
        return False

    async def _handle(_sock, _id, data):
        handled.append(data)
        done_event.set()

    await control.run_sender_listener(
        _FakeCtx(),  # type: ignore[arg-type]
        "127.0.0.1",
        ready,
        on_port_bound=lambda _p: None,
        register=_noop_register,
        handle_control=_no_control,
        handle_request=_handle,
        expire_loop=None,
    )
    assert ready.is_set()
    assert handled == [b"good"]


def test_register_kv_caches_reuses_listener_on_reregister(monkeypatch):
    """A second register_kv_caches() must reuse the already-running listener
    rather than binding a new port and rolling back the active layout."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import control

    listener_calls = 0

    def _fake_wait_listener_ready(loop, coro, ready_event, *, connector_timeout):
        nonlocal listener_calls
        listener_calls += 1
        coro.close()
        ready_event.set()

    monkeypatch.setattr(control, "wait_listener_ready", _fake_wait_listener_ready)
    worker = base_worker.MooncakeBaseWorker.__new__(base_worker.MooncakeBaseWorker)
    worker.use_mla = False
    worker._listener_started = False
    worker.worker_config = SimpleNamespace(  # type: ignore[assignment]
        needs_bootstrap_registration=True, connector_timeout=5.0
    )
    worker._kv_layout = MagicMock()
    worker.sender_loop = MagicMock()

    worker.register_kv_caches(MagicMock())
    worker.register_kv_caches(MagicMock())
    assert listener_calls == 1
    assert worker._kv_layout.register.call_count == 2


def test_rollback_registration_preserves_state_on_unregister_failure():
    """If unregister_regions raises during rollback, ownership state must remain
    intact so a later unregister()/shutdown() can retry cleanly."""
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
    backend.unregister_regions.side_effect = [RuntimeError("RDMA busy"), None]
    layout = RegisteredKVLayout(
        vllm_cfg,  # type: ignore[arg-type]
        kv_cfg,  # type: ignore[arg-type]
        tp=(1, 0),
        pp_size=1,
        backend=backend,
    )
    layout.layout_id = 42
    layout.seen_base_addresses = [0x1000]
    layout._kv_data_lens = [4096]
    layout._kv_unregistered = False

    with pytest.raises(RuntimeError, match="RDMA busy"):
        layout.rollback_registration()

    # Ownership state preserved and flagged for shutdown retry.
    assert layout.layout_id == 42
    assert layout.seen_base_addresses == [0x1000]
    assert layout.has_pending_unregister is True

    # Worker shutdown drains the pending rollback unregister cleanly.
    worker = base_worker.MooncakeBaseWorker.__new__(base_worker.MooncakeBaseWorker)
    worker._shutdown = False
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker._kv_layout = layout
    worker.transfer_backend = backend
    worker.shutdown()
    assert backend.unregister_regions.call_count == 2
    assert layout.layout_id == 0
    assert not layout.seen_base_addresses
    assert layout.has_pending_unregister is False
