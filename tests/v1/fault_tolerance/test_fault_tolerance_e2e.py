# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end tests for the elastic fault-tolerance framework.

Requires nixl_ep FT hardware; gated behind `has_nixl_ep()`.
"""

import contextlib
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import psutil
import pytest
import requests

from tests.utils import RemoteOpenAIServer, multi_gpu_test
from vllm.utils.import_utils import has_nixl_ep
from vllm.utils.network_utils import get_open_port

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3-30B-A3B")

# Fault-detection timeout budget:
# - CPU: Gloo DP allreduce timeout (CPU_DISTRIBUTED_TIMEOUT_S) detects the dead peer.
# - nixl_ep: kernel masks the dead rank after ALL2ALL_TIMEOUT_S (default 30s).
# - Eager FP8 quantization can wait for the GPU timeout before the next CPU sync.
# - Recovery can finish only after both waits end, so both are short.
# - Deadline: both waits + 15s margin.
CPU_DISTRIBUTED_TIMEOUT_S = 5
ALL2ALL_TIMEOUT_S = 5
FAULT_DETECTION_DEADLINE_S = ALL2ALL_TIMEOUT_S + CPU_DISTRIBUTED_TIMEOUT_S + 15


NUM_REDUNDANT_EXPERTS = 64

# Recovery after scale_down (mask + expert redistribution + weight reload)
# is expected to finish well within this deadline; the busy-loop wrapper
# itself waits engine_recovery_timeout_sec (120s) before giving up.
SCALE_DOWN_DEADLINE_S = 20


# Patches ``gpu.dp_utils.sync_cudagraph_and_dp_padding`` (or, with
# ``target=async_eplb``, the async EPLB worker between two layer transfers, or
# with ``target=async_eplb_apply``, the apply of a layer on the main thread) to
# raise on ``rank`` once armed (via /collective_rpc). With ``hold=<path>``, the
# engine core of ``rank`` creates that file when its dummy batch fails, and
# reports the fault only once a request is queued. Gated on
# VLLM_FT_TEST_INJECT_FAULT.
_FAULT_INJECT_SITECUSTOMIZE = """\
import builtins
import os
import sys
import time

_SPEC = os.environ.get("VLLM_FT_TEST_INJECT_FAULT")
_MODULE = "vllm.v1.worker.gpu.dp_utils"
_ATTR = "sync_cudagraph_and_dp_padding"
_WORKER_MODULE = "vllm.v1.worker.gpu_worker"
_EPLB_MODULE = "vllm.distributed.eplb.async_worker"
_EPLB_STATE_MODULE = "vllm.distributed.eplb.eplb_state"
_CORE_MODULE = "vllm.v1.engine.core"

if _SPEC:
    _f = dict(kv.split("=", 1) for kv in _SPEC.split(","))
    _RANK = int(_f["rank"])
    _ARMED = [False]
    _TARGET = _f.get("target", "dp_sync")
    _HOLD = _f.get("hold")

    def _arm():
        _ARMED[0] = True

    def _patch_core(m):
        _orig_dummy = m.EngineCoreProc.execute_dummy_batch

        def _held_dummy(self):
            try:
                return _orig_dummy(self)
            except Exception:
                if getattr(self, "dp_rank", None) == _RANK:
                    open(_HOLD, "w").close()
                    q = self.input_queue
                    deadline = time.monotonic() + 60
                    while time.monotonic() < deadline:
                        with q.mutex:
                            types = [t for t, _ in q.queue]
                        if m.EngineCoreRequestType.ADD in types:
                            break
                        time.sleep(0.01)
                raise

        m.EngineCoreProc.execute_dummy_batch = _held_dummy

    def _patch(m):
        import inspect
        _orig = getattr(m, _ATTR)
        _sig = inspect.signature(_orig)
        def _wrapped(*args, **kwargs):
            result = _orig(*args, **kwargs)
            bound = _sig.bind(*args, **kwargs)
            bound.apply_defaults()
            dp_rank = bound.arguments.get("dp_rank")
            if _TARGET == "dp_sync" and dp_rank == _RANK:
                # One-shot: disarm before raising so post-retry steps pass.
                if not _ARMED[0]:
                    return result
                _ARMED[0] = False
                raise RuntimeError("FT test fault injection (rank=%d)" % _RANK)
            return result

        setattr(m, _ATTR, _wrapped)

    def _patch_eplb(m):
        # The runner submits one job per layer. Failing the next job leaves the
        # other rank's job waiting in its all-reduce, within one layer of
        # arming; a cycle start can be a whole rebalance away.
        _orig_job = m.transfer_layer_to_buffer

        def _faulting_job(*args, **kwargs):
            rank = m.get_eplb_group().device_group.rank()
            if _TARGET == "async_eplb" and rank == _RANK and _ARMED[0]:
                _ARMED[0] = False
                raise RuntimeError("FT test fault injection (rank=%d)" % _RANK)
            return _orig_job(*args, **kwargs)

        m.transfer_layer_to_buffer = _faulting_job

    def _patch_eplb_apply(m):
        _orig_apply = m.EplbModelState._move_to_workspace

        def _faulting_apply(*args, **kwargs):
            rank = m.get_ep_group().rank_in_group
            if _TARGET == "async_eplb_apply" and rank == _RANK and _ARMED[0]:
                _ARMED[0] = False
                raise RuntimeError("FT test fault injection (rank=%d)" % _RANK)
            return _orig_apply(*args, **kwargs)

        m.EplbModelState._move_to_workspace = _faulting_apply

    _real_import = builtins.__import__

    def _hook(name, *a, **k):
        module = _real_import(name, *a, **k)
        m = sys.modules.get(_MODULE)
        # During vLLM's circular import the module lands in sys.modules before
        # its functions are defined; hasattr guards against patching too early.
        if (
            m is not None
            and hasattr(m, _ATTR)
            and not getattr(m, "_ft_patched", False)
        ):
            m._ft_patched = True
            _patch(m)
        e = sys.modules.get(_EPLB_MODULE)
        if (
            e is not None
            and hasattr(e, "transfer_layer_to_buffer")
            and not getattr(e, "_ft_patched", False)
        ):
            e._ft_patched = True
            _patch_eplb(e)
        s = sys.modules.get(_EPLB_STATE_MODULE)
        if (
            s is not None
            and hasattr(s, "EplbModelState")
            and not getattr(s, "_ft_patched", False)
        ):
            s._ft_patched = True
            _patch_eplb_apply(s)
        c = sys.modules.get(_CORE_MODULE)
        if (
            _HOLD
            and c is not None
            and hasattr(c, "EngineCoreProc")
            and not getattr(c, "_ft_patched", False)
        ):
            c._ft_patched = True
            _patch_core(c)
        # Expose arming to /collective_rpc via a Worker method.
        w = sys.modules.get(_WORKER_MODULE)
        if (
            w is not None
            and hasattr(w, "Worker")
            and not getattr(w, "_ft_arm_patched", False)
        ):
            w._ft_arm_patched = True
            w.Worker.arm_ft_fault_injection = lambda self, *a, **k: _arm()
        return module

    builtins.__import__ = _hook
"""


def _install_fault_injection(
    monkeypatch, tmp_path, rank: int, target: str = "dp_sync", hold=None
) -> None:
    """Install a sitecustomize that raises on `rank` once armed.

    Disarmed until the test calls /collective_rpc (needs VLLM_SERVER_DEV_MODE,
    set here).
    """
    site_dir = tmp_path / "ft_inject"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(_FAULT_INJECT_SITECUSTOMIZE)
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        str(site_dir) + (os.pathsep + existing if existing else ""),
    )
    spec = f"rank={rank},target={target}" + (f",hold={hold}" if hold else "")
    monkeypatch.setenv("VLLM_FT_TEST_INJECT_FAULT", spec)
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")


def _ft_server_args(extra_args: list[str] | None = None) -> list[str]:
    return [
        "--enforce-eager",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "128",
        "--enable-expert-parallel",
        "--all2all-backend",
        "nixl_ep",
        "--all2all-timeout-seconds",
        str(ALL2ALL_TIMEOUT_S),
        "--enable-fault-tolerance",
        "--cpu-distributed-timeout-seconds",
        str(CPU_DISTRIBUTED_TIMEOUT_S),
        "--fault-tolerance-config",
        '{"engine_recovery_timeout_sec": 120}',
        *(extra_args or []),
    ]


def _ft_manager(extra_args: list[str] | None = None, dp_size: int = 2):
    """Build the shared DP+EP fault-tolerant server topology (one engine/server)."""
    from tests.v1.distributed.test_external_lb_dp import ExternalLBServerManager

    return ExternalLBServerManager(
        MODEL_NAME,
        dp_size,
        api_server_count=1,  # FT requires a single API server per engine
        base_server_args=_ft_server_args(extra_args),
        tp_size=1,
    )


def _server_for_rank(servers, rank: int):
    """Locate the server for a DP rank."""
    for server, sargs in servers:
        if "--data-parallel-rank" in sargs:
            idx = sargs.index("--data-parallel-rank")
            if int(sargs[idx + 1]) == rank:
                return server
    raise AssertionError(f"no server found for DP rank {rank}")


def _complete(client):
    """Issue the one standard completion the tests use everywhere."""
    return client.completions.create(
        model=MODEL_NAME,
        prompt="Hello, my name is",
        max_tokens=5,
        temperature=0.0,
        timeout=10.0,
    )


# Invalid responses count as wrong answers. Env overrides exist for tuning.
NUM_GSM8K_QUESTIONS = int(os.getenv("NUM_GSM8K_QUESTIONS", "256"))
EXPECTED_ACCURACY = float(os.getenv("EXPECTED_ACCURACY", "0.8"))
ACCURACY_TOL = float(os.getenv("ACCURACY_TOL", "0.08"))


def _run_gsm8k_eval(server, stage: str) -> float:
    """Run the gsm8k probe; assert the absolute bar, return the accuracy."""
    from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k

    host_port = server.url_for("v1").split("//")[1].split("/")[0]
    host, port_str = host_port.rsplit(":", 1)
    results = evaluate_gsm8k(
        num_questions=NUM_GSM8K_QUESTIONS,
        num_shots=5,
        host=f"http://{host}",
        port=int(port_str),
        temperature=0.0,
        seed=42,
    )
    accuracy = results["accuracy"]
    print(
        f"[{stage}] GSM8K accuracy: {accuracy:.3f} "
        f"invalid_rate={results['invalid_rate']:.3f} "
        f"({results['num_questions']} questions)"
    )
    assert accuracy >= EXPECTED_ACCURACY, (
        f"[{stage}] gsm8k accuracy {accuracy:.3f} < {EXPECTED_ACCURACY}"
    )
    return accuracy


def _in_parallel(fn, servers) -> list:
    """Run `fn(server)` for all servers concurrently; return results in order."""
    with ThreadPoolExecutor(max_workers=len(servers)) as ex:
        return list(ex.map(fn, servers))


def _get_ft_status(server) -> dict:
    resp = requests.get(server.url_for("v1/fault_tolerance/status"), timeout=10)
    resp.raise_for_status()
    return resp.json()


def _assert_serving_and_healthy(servers) -> None:
    """Wait until every engine is healthy, then serve one request per server."""
    healthy = _wait_for_engines(
        list(servers), match_key="status", match_values={"healthy"}
    )
    assert all(healthy), healthy
    _in_parallel(lambda s: _complete(s.get_client()), servers)


def _apply_ft(
    server,
    instruction: str,
    params: dict | None = None,
    request_id: str | None = None,
) -> dict:
    """POST an FT instruction; assert it is accepted (202) and return the body."""
    resp = requests.post(
        server.url_for("v1/fault_tolerance/apply"),
        json={
            "instruction": instruction,
            "params": params or {},
            "request_id": request_id or str(uuid.uuid4()),
        },
        timeout=10,
    )
    assert resp.status_code == 202, resp.text
    return resp.json()


def _arm_ft_injection(servers) -> None:
    """Arm the fault injection in every engine's workers via /collective_rpc."""
    for server in servers:
        resp = requests.post(
            server.url_for("collective_rpc"),
            json={"method": "arm_ft_fault_injection"},
            timeout=10,
        )
        assert resp.status_code == 200, resp.text


def _kill_server_process(server, process_name: str) -> None:
    """SIGKILL one named child process, leaving the API server alive."""
    processes = []
    for p in psutil.Process(server.proc.pid).children(recursive=True):
        # Skip descendants that already exited: cmdline() raises ZombieProcess
        # if unreaped, NoSuchProcess if reaped. A dead target still fails below.
        with contextlib.suppress(psutil.ZombieProcess, psutil.NoSuchProcess):
            if process_name in " ".join(p.cmdline()):
                processes.append(p)
    assert len(processes) == 1, f"expected 1 {process_name} proc, found: {processes}"
    processes[0].kill()


def _wait_for_engines(
    servers: list[RemoteOpenAIServer],
    match_key: str,
    match_values: set[str],
    deadline_s: int = FAULT_DETECTION_DEADLINE_S,
) -> list[dict[str, Any] | None]:
    """Poll `/v1/fault_tolerance/status` until each server's engine status matches.

    A server matches when its engine-status dict has `match_key` equal to
    one of `match_values`. Returns one engine-status dict per server. Servers still
    unmatched after `deadline_s` get None.
    """
    results: dict[int, dict[str, Any]] = {}
    pending = dict(enumerate(servers))
    start = time.time()
    while pending and time.time() - start < deadline_s:
        for i, server in list(pending.items()):
            with contextlib.suppress(Exception):
                for engine_status in _get_ft_status(server)["engines"]:
                    if engine_status.get(match_key) in match_values:
                        results[i] = engine_status
                        del pending[i]
                        break
        if pending:
            time.sleep(1.0)
    return [results.get(i) for i in range(len(servers))]


@contextlib.contextmanager
def _driving(*servers):
    """Pump completions at each server in the background for the block's duration.

    Keeps every engine stepping into its failed component so a fault surfaces.
    Errors are expected once faulted and are ignored.
    """
    stop = threading.Event()

    def _drive(server):
        client = server.get_client()
        while not stop.is_set():
            with contextlib.suppress(Exception):
                _complete(client)
            time.sleep(0.2)

    threads = [threading.Thread(target=_drive, args=(s,), daemon=True) for s in servers]
    for t in threads:
        t.start()
    try:
        yield
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=2)


def _wait_for_ft_failure(server, deadline_s: int) -> str | None:
    """Wait until `/v1/fault_tolerance/status` records the FT failure outcome."""
    engine_status = _wait_for_engines(
        [server],
        match_key="ft_state",
        match_values={"failed"},
        deadline_s=deadline_s,
    )[0]
    return engine_status.get("ft_error") if engine_status else None


def _servers_by_rank(servers, dp_size: int) -> dict[int, RemoteOpenAIServer]:
    """Map each DP rank to its server, so tests can index by rank not position."""
    return {r: _server_for_rank(servers, r) for r in range(dp_size)}


def _drive_to_faulted(
    servers_by_rank: dict[int, RemoteOpenAIServer],
    match_values: set[str],
) -> dict[int, dict[str, Any]]:
    """Drive every engine until each reports a matching fault status.

    Returns a `{rank: engine_status}` map. Asserts no rank hung (all matched
    within the deadline) so callers can assume every value is present.
    """
    ranks = sorted(servers_by_rank)
    all_servers = [servers_by_rank[r] for r in ranks]
    with _driving(*all_servers):
        statuses = _wait_for_engines(
            all_servers, match_key="status", match_values=match_values
        )
    faulted: dict[int, dict[str, Any]] = {}
    for rank, engine_status in zip(ranks, statuses):
        assert engine_status is not None, (
            f"rank {rank} did not report fault within "
            f"{FAULT_DETECTION_DEADLINE_S}s -- it likely hung"
        )
        faulted[rank] = engine_status
    return faulted


@pytest.mark.skipif(not has_nixl_ep(), reason="Requires nixl_ep all2all backend")
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    "policy", [None, "fail", "recompute"], ids=["idle", "busy", "busy-recompute"]
)
def test_pause_retry_recovers_healthy_engines(policy):
    """Pause closes admission and enables recovery without a detected fault."""
    extra_args = (
        ["--fault-tolerance-config.request_failure_policy", policy]
        if policy == "recompute"
        else []
    )
    with _ft_manager(extra_args) as servers:
        engines = list(_servers_by_rank(servers, 2).values())
        _assert_serving_and_healthy(engines)
        stream = None
        try:
            if policy is not None:
                client = engines[0].get_client()
                stream = client.completions.create(
                    model=MODEL_NAME,
                    prompt="Count from one to a thousand:",
                    max_tokens=1024,
                    temperature=0,
                    stream=True,
                    extra_body={"ignore_eos": True},
                )
                assert next(stream).choices[0].finish_reason is None
            for server in engines:
                _apply_ft(server, "pause")
            unavailable = _wait_for_engines(
                engines, match_key="status", match_values={"diagnosing", "unhealthy"}
            )
            assert all(unavailable), unavailable
            for server in engines:
                response = requests.post(
                    server.url_for("v1/completions"),
                    json={"model": MODEL_NAME, "prompt": "Hello", "max_tokens": 1},
                    timeout=10,
                )
                assert response.status_code == 503, response.text
            paused = _wait_for_engines(
                engines, match_key="status", match_values={"unhealthy"}
            )
            assert all(paused), paused
            if stream is None:
                # A rejected pause must preserve a failed recovery's details.
                for server in engines:
                    _apply_ft(server, "scale_down", params={"removed_dp_ranks": []})
                failed = _wait_for_engines(
                    engines, match_key="ft_state", match_values={"failed"}
                )
                assert all(s and s.get("ft_error") for s in failed), failed
                paused = failed
            pause_id = str(uuid.uuid4())
            for server, status in zip(engines, paused):
                _apply_ft(server, "pause", request_id=pause_id)
                assert _get_ft_status(server)["engines"] == [status]
            round_id = str(uuid.uuid4())
            for server in engines:
                _apply_ft(server, "retry", request_id=round_id)
            _assert_serving_and_healthy(engines)
            if stream is not None:
                expected = "length" if policy == "recompute" else "abort"
                assert list(stream)[-1].choices[0].finish_reason == expected
        finally:
            if stream is not None:
                stream.close()


@pytest.mark.skipif(not has_nixl_ep(), reason="Requires nixl_ep all2all backend")
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("target", ["dp_sync", "async_eplb"])
def test_injected_fault_retry_recovers_all_ranks(monkeypatch, tmp_path, target):
    """Resume a faulted stream and preserve accuracy after retry recovery.

    The fault is patched into `sync_cudagraph_and_dp_padding` on rank 1 via
    a generated `sitecustomize`; it raises on the engine's first DP-sync
    step after arming, so rank 1 goes UNHEALTHY and rank 0 times out on the
    DP allreduce. Both UNHEALTHY is the precondition for `retry`.

    The injection is armed (via /collective_rpc) only after the baseline
    accuracy eval; accuracy is compared before and after recovery, mirroring
    test_elastic_ep.py.
    EOS is ignored so the stream must reach its fixed token count.

    With `target="async_eplb"` the fault is raised in rank 1's async EPLB
    worker between two layer transfers instead, so rank 0's worker blocks in
    the next layer's collective until it times out. Whether that error lands
    before or after retry, it must not fault the recovered engine.
    """
    _install_fault_injection(monkeypatch, tmp_path, rank=1, target=target)
    dp_size = 2
    faulted_rank = 1
    # The async EPLB fault lands up to a few layer transfers after arming, so
    # that stream must run for longer.
    max_tokens = 300 if target == "async_eplb" else 100
    server_args = [
        "--fault-tolerance-config",
        '{"request_failure_policy": "recompute"}',
    ]
    if target == "async_eplb":
        server_args += [
            "--enable-eplb",
            "--eplb-config.use_async",
            "true",
            "--eplb-config.step_interval",
            "16",
            "--eplb-config.window_size",
            "16",
        ]
    with _ft_manager(server_args, dp_size=dp_size) as servers:
        assert len(servers) == dp_size
        servers_by_rank = _servers_by_rank(servers, dp_size)

        # 1. All engines healthy and serving.
        _assert_serving_and_healthy(list(servers_by_rank.values()))

        # 2. Baseline accuracy (the injection is still disarmed).
        initial_accuracy = _run_gsm8k_eval(servers_by_rank[0], "Initial")

        # Arm only after the stream has produced output.
        client = servers_by_rank[0].get_client()
        stream = client.completions.create(
            model=MODEL_NAME,
            prompt="Hello, my name is",
            max_tokens=max_tokens,
            temperature=0.0,
            # Enforce fixed-length recovery so EOS cannot bypass the fault.
            extra_body={"ignore_eos": True},
            stream=True,
            timeout=600.0,
        )
        chunks = []
        stream_error = None
        stream_started = threading.Event()

        def _consume():
            nonlocal stream_error
            try:
                for chunk in stream:
                    chunks.append(chunk)
                    if chunk.choices and chunk.choices[0].text:
                        stream_started.set()
            except Exception as e:
                stream_error = e

        consumer = threading.Thread(target=_consume, daemon=True)
        consumer.start()
        assert stream_started.wait(timeout=30), "stream did not start before fault"
        assert consumer.is_alive(), "stream ended before fault injection"
        _arm_ft_injection(list(servers_by_rank.values()))
        faulted = _drive_to_faulted(servers_by_rank, match_values={"unhealthy"})
        assert stream_error is None, stream_error
        assert consumer.is_alive(), "stream ended instead of stalling at fault"

        # The rank that raised carries the fault info from its own exception.
        assert faulted[faulted_rank].get("fault_info"), faulted[faulted_rank]

        # 4. retry every engine.
        round_id = str(uuid.uuid4())
        for server in servers_by_rank.values():
            _apply_ft(server, "retry", {"abort": False}, request_id=round_id)

        # 5. Recovery completes: every engine returns to healthy and serves again.
        _assert_serving_and_healthy(list(servers_by_rank.values()))

        # The stalled stream must complete without lost or duplicated tokens.
        # Async EPLB can commit a layer on every step, which slows the stream,
        # so wait for as long as tokens keep arriving.
        received = -1
        while consumer.is_alive() and len(chunks) > received:
            received = len(chunks)
            consumer.join(timeout=120)
        assert not consumer.is_alive(), "stream did not complete after recovery"
        assert stream_error is None, stream_error
        content = [c for c in chunks if c.choices and c.choices[0].text]
        assert len(content) == max_tokens, (
            f"expected {max_tokens} streamed tokens, got {len(content)}"
        )
        finish_reasons = [
            c.choices[0].finish_reason
            for c in chunks
            if c.choices and c.choices[0].finish_reason
        ]
        assert finish_reasons == ["length"], finish_reasons

        # 6. Post-recovery accuracy vs the pre-fault baseline.
        recovered_accuracy = _run_gsm8k_eval(servers_by_rank[0], "After retry")
        assert recovered_accuracy >= initial_accuracy - ACCURACY_TOL, (
            f"Accuracy dropped after retry: {recovered_accuracy:.3f} < "
            f"{initial_accuracy:.3f} - {ACCURACY_TOL}"
        )
        print(
            "\nAccuracy Summary:\n"
            f"  Initial:     {initial_accuracy:.3f}\n"
            f"  After retry: {recovered_accuracy:.3f} "
            f"(diff: {recovered_accuracy - initial_accuracy:+.3f})\n"
            f"  Tolerance:   {ACCURACY_TOL:.3f}"
        )


@pytest.mark.skipif(not has_nixl_ep(), reason="Requires nixl_ep all2all backend")
@multi_gpu_test(num_gpus=2)
def test_retry_reenables_kv_connector_after_dummy_batch_fault(monkeypatch, tmp_path):
    """A dummy batch disables the KV connector until it ends, so a fault in it
    leaves the connector disabled. After retry, the rank must save KV again.
    """
    held = tmp_path / "held"
    _install_fault_injection(monkeypatch, tmp_path, rank=1, hold=held)
    kv_dir = tmp_path / "kv"
    kv_dir.mkdir()
    kv_transfer_config = json.dumps(
        {
            "kv_connector": "ExampleConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"shared_storage_path": str(kv_dir)},
        }
    )
    with _ft_manager(["--kv-transfer-config", kv_transfer_config]) as servers:
        servers_by_rank = _servers_by_rank(servers, 2)
        engines = list(servers_by_rank.values())
        _assert_serving_and_healthy(engines)
        saved = set(kv_dir.iterdir())
        _arm_ft_injection(engines)
        with ThreadPoolExecutor(max_workers=1) as ex:
            # Only rank 0 serves, so the fault hits rank 1 in a dummy batch.
            with _driving(servers_by_rank[0]):
                deadline = time.time() + FAULT_DETECTION_DEADLINE_S
                while not held.exists():
                    assert time.time() < deadline, "rank 1 did not fault"
                    time.sleep(0.1)
                # Rank 1 reports the fault once this request is queued, so the
                # request runs first after retry: a dummy batch first would
                # re-enable the connector itself.
                served = ex.submit(
                    servers_by_rank[1].get_client().completions.create,
                    model=MODEL_NAME,
                    prompt="The quick brown fox jumps over the lazy dog. " * 50,
                    max_tokens=1,
                    timeout=120.0,
                )
                faulted = _wait_for_engines(engines, "status", {"unhealthy"})
                assert all(faulted), faulted
            round_id = str(uuid.uuid4())
            for server in engines:
                _apply_ft(server, "retry", request_id=round_id)
            served.result()
        assert set(kv_dir.iterdir()) - saved, "rank 1 saved no KV after retry"


@pytest.mark.skipif(not has_nixl_ep(), reason="Requires nixl_ep all2all backend")
@multi_gpu_test(num_gpus=2)
def test_async_eplb_apply_failure_fails_retry_on_every_engine(monkeypatch, tmp_path):
    """A layer that fails to apply on one rank can leave the ranks with
    different placements, and nothing restores them. Every engine stops, and
    the recovery vote fails retry on every engine, so none serves again.
    """
    faulted_rank = 1
    _install_fault_injection(
        monkeypatch, tmp_path, rank=faulted_rank, target="async_eplb_apply"
    )
    server_args = [
        "--enable-eplb",
        "--eplb-config.use_async",
        "true",
        "--eplb-config.step_interval",
        "16",
        "--eplb-config.window_size",
        "16",
    ]
    with _ft_manager(server_args) as servers:
        servers_by_rank = _servers_by_rank(servers, 2)
        engines = list(servers_by_rank.values())
        _assert_serving_and_healthy(engines)
        _arm_ft_injection(engines)
        _drive_to_faulted(servers_by_rank, match_values={"unhealthy"})

        round_id = str(uuid.uuid4())
        for server in engines:
            _apply_ft(server, "retry", request_id=round_id)
        failed = _wait_for_engines(
            engines, match_key="ft_state", match_values={"failed"}
        )
        assert all(failed), failed
        # The healthy rank's own recovery passed; the vote failed it.
        status = failed[1 - faulted_rank]
        assert status and "Recovery vote failed" in status["ft_error"], failed
        assert [_get_ft_status(s)["engines"][0]["status"] for s in engines] == [
            "unhealthy",
            "unhealthy",
        ]


@pytest.mark.skipif(not has_nixl_ep(), reason="Requires nixl_ep all2all backend")
@multi_gpu_test(num_gpus=4)
@pytest.mark.parametrize(
    ("quantization", "proactive", "rebalance"),
    [
        (None, False, True),
        ("fp8_per_block", False, True),
        (None, True, True),
        (None, False, False),
    ],
    ids=["detected", "detected-fp8", "idle-pause", "static-eplb"],
)
def test_scale_down_removes_dead_rank_and_recovers(quantization, proactive, rebalance):
    """Preserve physical expert IDs and reload recovered placement after scale-down.

    Survivors keep serving with a smaller DP group, including processed FP8
    weights whose checkpoint layout differs from their runtime layout. The
    static EPLB case reloads missing experts without an EPLB transfer group.

    SIGKILLing the victim's worker leaves its EngineCore DEAD while the other
    ranks detect the peer fault and go UNHEALTHY. The orchestrator then sends
    `scale_down` with the victim's rank in `removed_dp_ranks` to every survivor.

    Also verifies that a DEAD engine rejects `retry`: recovery is gated on
    UNHEALTHY, so trying `retry` on the victim records a rejection reason.

    Accuracy is measured before the fault and after scale_down; the survivor
    must stay within ACCURACY_TOL of the pre-fault baseline.
    """
    eplb_args = [
        "--enable-eplb",
        "--eplb-config.num_redundant_experts",
        str(NUM_REDUNDANT_EXPERTS),
    ]
    if not rebalance:
        eplb_args.append("--eplb-config.rebalance=false")
    if quantization is not None:
        eplb_args.extend(["--quantization", quantization])
    dp_size = 4
    # The static placement gives rank 1 experts that have no surviving replica.
    victim_rank = 0 if rebalance else 1
    with _ft_manager(eplb_args, dp_size=dp_size) as servers:
        assert len(servers) == dp_size
        servers_by_rank = _servers_by_rank(servers, dp_size)
        victim = servers_by_rank[victim_rank]
        survivor_ranks = [r for r in servers_by_rank if r != victim_rank]
        survivors = [servers_by_rank[r] for r in survivor_ranks]

        # 1. All engines healthy and serving.
        _assert_serving_and_healthy(list(servers_by_rank.values()))

        # 2. Baseline accuracy while the full DP group is healthy.
        initial_accuracy = _run_gsm8k_eval(servers_by_rank[0], "Initial")

        # 3. An external controller can prepare idle survivors without traffic.
        if proactive:
            for action in ("pause?mode=wait&clear_cache=false", "resume"):
                responses = _in_parallel(
                    lambda s, action=action: requests.post(
                        s.url_for(action), timeout=30
                    ),
                    list(servers_by_rank.values()),
                )
                for response in responses:
                    response.raise_for_status()
            _kill_server_process(victim, "DPCoordinator")
        _kill_server_process(victim, "Worker")
        if proactive:
            dead = _wait_for_engines(
                [victim], match_key="status", match_values={"dead"}
            )
            assert all(dead), dead
            assert all(
                _get_ft_status(s)["engines"][0]["status"] == "healthy"
                for s in survivors
            )
            for server in survivors:
                _apply_ft(server, "pause")
            paused = _wait_for_engines(
                survivors, match_key="status", match_values={"unhealthy"}
            )
            assert all(
                s and s.get("fault_info") == "FaultTolerancePause" for s in paused
            ), paused
        else:
            faulted = _drive_to_faulted(
                servers_by_rank, match_values={"dead", "unhealthy"}
            )
            assert faulted[victim_rank]["status"] == "dead", faulted[victim_rank]

        # 4. DEAD engine rejects retry: recovery requires UNHEALTHY.
        _apply_ft(victim, "retry")
        ft_error = _wait_for_ft_failure(victim, FAULT_DETECTION_DEADLINE_S)
        assert ft_error is not None, (
            "rejection was never recorded in /v1/fault_tolerance/status"
        )
        assert "status is DEAD" in ft_error, ft_error

        # 5. scale_down sent to every survivor: remove the dead rank.
        round_id = str(uuid.uuid4())
        store_port = get_open_port()
        for server in survivors:
            _apply_ft(
                server,
                "scale_down",
                {
                    "removed_dp_ranks": [victim_rank],
                    "dp_store_port": store_port,
                    "dp_master_ip": "127.0.0.1",
                },
                request_id=round_id,
            )

        # 6. Recovery completes: all survivors are healthy and serving.
        recovered = _wait_for_engines(
            survivors,
            match_key="status",
            match_values={"healthy"},
            deadline_s=SCALE_DOWN_DEADLINE_S,
        )
        for rank, engine_status in zip(survivor_ranks, recovered):
            assert engine_status is not None, (
                f"survivor {rank} did not recover within {SCALE_DOWN_DEADLINE_S}s "
                "-- expert reload or DP-group reinit likely failed"
            )
        # Verify all survivors actually serve.
        for server in survivors:
            completion = _complete(server.get_client())
            assert completion.choices[0].text

        # 7. Post-recovery accuracy vs the pre-fault baseline.
        recovered_accuracy = _run_gsm8k_eval(survivors[0], "After scale down")
        assert recovered_accuracy >= initial_accuracy - ACCURACY_TOL, (
            f"Accuracy dropped after scale_down: {recovered_accuracy:.3f} < "
            f"{initial_accuracy:.3f} - {ACCURACY_TOL}"
        )
        print(
            "\nAccuracy Summary:\n"
            f"  Initial:          {initial_accuracy:.3f}\n"
            f"  After scale down: {recovered_accuracy:.3f} "
            f"(diff: {recovered_accuracy - initial_accuracy:+.3f})\n"
            f"  Tolerance:        {ACCURACY_TOL:.3f}"
        )
