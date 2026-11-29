# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the opt-in built-in live_reload worker plugin."""

from __future__ import annotations

import asyncio
import hashlib
import random
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import OPTConfig

import vllm.envs as envs
import vllm.plugins as plugins_mod
import vllm.plugins.builtin_live_reload as builtin_mod
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.plugins.builtin_live_reload import (
    _FORWARD_SLOTS,
    ProcessStateDriftError,
    hot_reload_forward,
    hot_reload_forward_on_async_engine,
    hot_reload_forward_on_engine,
    register_builtin_live_reload,
    reset_runtime_state_on_async_engine,
    reset_runtime_state_on_engine,
    restore_forward,
    restore_forward_on_async_engine,
    restore_forward_on_engine,
)
from vllm.plugins.live_runtime import (
    clear_live_runtime_registry,
    get_worker_rpcs,
    register_worker_rpc,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase, WorkerWrapperBase

pytestmark = pytest.mark.cpu_test


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.register_buffer("scale", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _DummyReqStates:
    def __init__(self) -> None:
        self.req_id_to_index: dict[str, int] = {}


class _DummyCudaGraphManager:
    def __init__(self, events: list[str], *, needs: bool = True) -> None:
        self._events = events
        self._needs = needs

    def needs_capture(self) -> bool:
        return self._needs

    def release_graphs(self) -> None:
        self._events.append("release_graphs")


class _DummyModelRunner:
    def __init__(self) -> None:
        self.model = _TinyModel()
        self.req_states = _DummyReqStates()
        self.events: list[str] = []
        self.cudagraph_manager: _DummyCudaGraphManager | None = None
        self.speculator: Any = None
        self.capture_count = 0
        self.fail_capture = False

    def get_model(self) -> nn.Module:
        return self.model

    def capture_model(self) -> None:
        self.events.append("capture_model")
        if self.fail_capture:
            raise RuntimeError("simulated capture failure")
        self.capture_count += 1


class _LiveReloadDummyWorker(WorkerBase):
    """Minimal real WorkerBase subclass with a tiny nn.Module runner."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_runner = _DummyModelRunner()
        self.mm_reset_count = 0
        self.encoder_reset_count = 0

    def init_device(self) -> None:
        self.device = torch.device("cpu")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        return None

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_kv_cache_layer_configs(self) -> dict[str, Any]:
        return {
            "layer.0": FullAttentionManager.layer_config(
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.bfloat16,
                )
            )
        }

    def determine_available_memory(self) -> int:
        return 64 * 1024 * 1024

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        return None

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def execute_model(self, scheduler_output: Any) -> ModelRunnerOutput | None:
        return ModelRunnerOutput(req_ids=[], sampled_token_ids=[])

    def sample_tokens(self, grammar_output: Any) -> ModelRunnerOutput:
        return ModelRunnerOutput(req_ids=[], sampled_token_ids=[])

    def reset_mm_cache(self) -> None:
        self.mm_reset_count += 1

    def reset_encoder_cache(self) -> None:
        self.encoder_reset_count += 1


def _build_vllm_config(
    tmp_path: Path,
    *,
    compilation_mode: CompilationMode = CompilationMode.NONE,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> VllmConfig:
    model_dir = tmp_path / "opt_model"
    model_dir.mkdir(exist_ok=True)
    if not (model_dir / "config.json").exists():
        OPTConfig(
            architectures=["OPTForCausalLM"],
            vocab_size=128,
            hidden_size=128,
            ffn_dim=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=256,
        ).save_pretrained(model_dir)
    model_config = ModelConfig(
        model=str(model_dir),
        dtype="bfloat16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=128,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=128,
        enable_chunked_prefill=True,
        policy="fcfs",
        async_scheduling=False,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=False,
    )
    worker_cls = (
        f"{_LiveReloadDummyWorker.__module__}.{_LiveReloadDummyWorker.__qualname__}"
    )
    return VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=CacheConfig(block_size=16),
        parallel_config=ParallelConfig(worker_cls=worker_cls),
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(
            mode=compilation_mode,
            cudagraph_mode=cudagraph_mode,
        ),
    )


def _write_candidate(tmp_path: Path, name: str, source: str) -> tuple[Path, str]:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def _init_wrapper(tmp_path: Path) -> WorkerWrapperBase:
    wrapper = WorkerWrapperBase(rpc_rank=0)
    wrapper.init_worker(
        [
            {
                "vllm_config": _build_vllm_config(tmp_path),
                "local_rank": 0,
                "rank": 0,
                "distributed_init_method": "env://",
            }
        ]
    )
    return wrapper


@pytest.fixture(autouse=True)
def _clean_state():
    clear_live_runtime_registry()
    _FORWARD_SLOTS.clear()
    plugins_mod.plugins_loaded = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()
    yield
    clear_live_runtime_registry()
    _FORWARD_SLOTS.clear()
    plugins_mod.plugins_loaded = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


def test_builtin_registration_does_not_override_external_plugin() -> None:
    custom = lambda worker, **kwargs: {"custom": True}  # noqa: E731
    register_worker_rpc("hot_reload_forward", custom)
    register_builtin_live_reload()
    rpcs = get_worker_rpcs()
    assert rpcs["hot_reload_forward"] is custom
    assert "restore_forward" in rpcs
    assert "reset_runtime_state" in rpcs


def test_hot_reload_restore_and_engine_helpers_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    candidate_path, digest = _write_candidate(
        tmp_path,
        "cand_v1.py",
        "def make_forward(orig):\n"
        "    def _fwd(x):\n"
        "        return orig(x) + 10.0\n"
        "    return _fwd\n",
    )

    client = InprocClient(
        _build_vllm_config(tmp_path), UniProcExecutor, collect_stats=False
    )
    try:
        worker = client.engine_core.model_executor.driver_worker.worker
        x = torch.tensor([2.0])
        assert float(worker.get_model()(x).item()) == 2.0

        res = hot_reload_forward_on_engine(client, candidate_path)
        assert res == [
            {"ok": True, "active": digest, "capture_s": 0.0, "env_changed": []}
        ]
        active_mod = _FORWARD_SLOTS[worker].active_module_name
        assert active_mod is not None and active_mod in sys.modules
        assert float(worker.get_model()(x).item()) == 12.0
        assert worker.mm_reset_count == 2
        assert worker.encoder_reset_count == 1

        random.seed(999)
        _ = random.random()
        reset_res = reset_runtime_state_on_engine(client, seed=123, empty_cache=False)
        assert reset_res == [{"ok": True, "seed": 123, "empty_cache": False}]
        sample_a = (random.random(), float(torch.rand(1).item()))
        reset_runtime_state_on_engine(client, seed=123, empty_cache=False)
        sample_b = (random.random(), float(torch.rand(1).item()))
        assert sample_a == sample_b
        assert worker.mm_reset_count == 6
        assert worker.encoder_reset_count == 3

        restore_res = restore_forward_on_engine(client)
        assert restore_res == [
            {"ok": True, "active": None, "capture_s": 0.0, "env_changed": []}
        ]
        assert active_mod not in sys.modules
        assert float(worker.get_model()(x).item()) == 2.0
    finally:
        client.shutdown()


def test_async_engine_helpers_and_sync_type_guard(tmp_path: Path) -> None:
    cand_path, digest = _write_candidate(
        tmp_path, "async_cand.py", "def make_forward(o): return o\n"
    )
    calls: list[tuple[str, Any]] = []

    class _FakeAsyncEngine:
        prefix_ok = True

        async def reset_prefix_cache(self) -> bool:
            calls.append(("reset_prefix_cache", self.prefix_ok))
            return self.prefix_ok

        async def reset_mm_cache(self) -> None:
            calls.append(("reset_mm_cache", None))

        async def collective_rpc(
            self, method: str, kwargs: dict[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            calls.append(("collective_rpc", (method, kwargs)))
            return [{"ok": method}]

    async_engine = _FakeAsyncEngine()
    with pytest.raises(TypeError, match="use `\\*_on_async_engine`"):
        hot_reload_forward_on_engine(async_engine, cand_path)

    res = asyncio.run(hot_reload_forward_on_async_engine(async_engine, cand_path))
    assert res == [{"ok": "hot_reload_forward"}]
    assert (
        "collective_rpc",
        (
            "hot_reload_forward",
            {"path": str(cand_path), "sha256": digest, "raise_on_error": False},
        ),
    ) in calls
    assert ("reset_mm_cache", None) in calls

    assert asyncio.run(reset_runtime_state_on_async_engine(async_engine, seed=7)) == [
        {"ok": "reset_runtime_state"}
    ]
    assert asyncio.run(restore_forward_on_async_engine(async_engine)) == [
        {"ok": "restore_forward"}
    ]

    async_engine.prefix_ok = False
    with pytest.raises(RuntimeError, match="KV cache blocks are in use"):
        asyncio.run(hot_reload_forward_on_async_engine(async_engine, cand_path))


def test_refuses_reload_when_prefix_cache_busy_or_worker_active(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    cand_path, digest = _write_candidate(
        tmp_path, "busy_cand.py", "def make_forward(o): return o\n"
    )

    class _BusySyncEngine:
        def reset_prefix_cache(self) -> bool:
            return False

        def collective_rpc(self, method: str, **kwargs: Any) -> list[Any]:
            raise AssertionError("should not invoke RPC when prefix cache is busy")

    with pytest.raises(RuntimeError, match="KV cache blocks are in use"):
        hot_reload_forward_on_engine(_BusySyncEngine(), cand_path)

    wrapper = _init_wrapper(tmp_path)
    wrapper.worker.model_runner.req_states.req_id_to_index["req-1"] = 0
    with pytest.raises(RuntimeError, match="requests are active on worker"):
        hot_reload_forward(wrapper.worker, path=str(cand_path), sha256=digest)
    with pytest.raises(RuntimeError, match="requests are active on worker"):
        restore_forward(wrapper.worker)


def test_sha256_mismatch_unique_module_name_and_sys_modules_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    ok_path, ok_sha = _write_candidate(
        tmp_path, "ok_sha.py", "def make_forward(o): return o\n"
    )
    broken_path, broken_sha = _write_candidate(
        tmp_path, "broken_import.py", "raise RuntimeError('boom on import')\n"
    )

    wrapper = _init_wrapper(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hot_reload_forward(wrapper.worker, path=str(ok_path), sha256="0" * 64)

    with pytest.raises(RuntimeError, match="boom on import"):
        hot_reload_forward(wrapper.worker, path=str(broken_path), sha256=broken_sha)
    assert not any(
        m.startswith(f"_vllm_live_forward_{broken_sha}") for m in sys.modules
    )

    # Reloading the same sha256 allocates a unique module name and cleans up old one.
    hot_reload_forward(wrapper.worker, path=str(ok_path), sha256=ok_sha)
    first_mod = _FORWARD_SLOTS[wrapper.worker].active_module_name
    hot_reload_forward(wrapper.worker, path=str(ok_path), sha256=ok_sha)
    second_mod = _FORWARD_SLOTS[wrapper.worker].active_module_name
    assert first_mod != second_mod
    assert first_mod not in sys.modules
    assert second_mod in sys.modules


def test_process_state_guard_and_env_advisory_without_secret_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    env_cand, env_sha = _write_candidate(
        tmp_path,
        "env_cand.py",
        "import os\n"
        "def make_forward(orig):\n"
        "    os.environ['VLLM_TEST_SECRET_KEY'] = 'super-secret-value'\n"
        "    return orig\n",
    )
    drift_cand, drift_sha = _write_candidate(
        tmp_path,
        "drift_cand.py",
        "import sys\n"
        "def make_forward(orig):\n"
        "    sys.path.append('/tmp/drifted_path')\n"
        "    return orig\n",
    )

    wrapper = _init_wrapper(tmp_path)
    try:
        res = hot_reload_forward(wrapper.worker, path=str(env_cand), sha256=env_sha)
        assert "VLLM_TEST_SECRET_KEY" in res["env_changed"]
        assert "super-secret-value" not in str(res)

        with pytest.raises(ProcessStateDriftError, match="sys_path"):
            hot_reload_forward(wrapper.worker, path=str(drift_cand), sha256=drift_sha)
        assert not any(
            m.startswith(f"_vllm_live_forward_{drift_sha}") for m in sys.modules
        )
    finally:
        monkeypatch.delenv("VLLM_TEST_SECRET_KEY", raising=False)
        if "/tmp/drifted_path" in sys.path:
            sys.path.remove("/tmp/drifted_path")


def test_parameter_layout_detects_data_ptr_and_stride_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    # Same shape/dtype/device, but replaces storage (different data_ptr & stride).
    cand, sha = _write_candidate(
        tmp_path,
        "ptr_drift.py",
        "import torch\n"
        "def make_forward(orig):\n"
        "    orig.__self__.weight.data = torch.ones(2, 2).t()\n"
        "    return orig\n",
    )
    wrapper = _init_wrapper(tmp_path)
    with pytest.raises(ProcessStateDriftError, match="parameter/buffer layout"):
        hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)


@pytest.mark.parametrize(
    ("comp_mode", "cg_mode", "match"),
    [
        (CompilationMode.VLLM_COMPILE, CUDAGraphMode.NONE, "torch.compile"),
        (CompilationMode.NONE, CUDAGraphMode.PIECEWISE, "piecewise CUDA graphs"),
        (
            CompilationMode.NONE,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            "piecewise CUDA graphs",
        ),
    ],
)
def test_fail_closed_on_compile_and_piecewise_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    comp_mode: CompilationMode,
    cg_mode: CUDAGraphMode,
    match: str,
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    cand, sha = _write_candidate(tmp_path, "noop.py", "def make_forward(o): return o\n")
    wrapper = _init_wrapper(tmp_path)
    wrapper.worker.vllm_config.compilation_config.mode = comp_mode
    wrapper.worker.vllm_config.compilation_config.cudagraph_mode = cg_mode
    with pytest.raises(RuntimeError, match=match):
        hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)


def test_full_cudagraph_mode_releases_graphs_unlocks_workspace_and_recaptures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    cand, sha = _write_candidate(
        tmp_path, "noop2.py", "def make_forward(o): return o\n"
    )
    wrapper = _init_wrapper(tmp_path)
    runner = wrapper.worker.model_runner
    wrapper.worker.vllm_config.compilation_config.mode = CompilationMode.NONE
    wrapper.worker.vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY
    )

    monkeypatch.setattr(
        builtin_mod,
        "unlock_workspace",
        lambda: runner.events.append("unlock_workspace"),
    )

    # When cudagraph_manager.needs_capture() is False, skip recapture cleanly.
    runner.cudagraph_manager = _DummyCudaGraphManager(runner.events, needs=False)
    hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)
    assert runner.events == []

    # When needs_capture() is True, release_graphs + unlock_workspace precede capture.
    runner.cudagraph_manager = _DummyCudaGraphManager(runner.events, needs=True)
    res = hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)
    assert res["active"] == sha
    assert runner.events == ["release_graphs", "unlock_workspace", "capture_model"]
    assert runner.capture_count == 1


def test_restore_forward_failure_marks_slot_broken(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    cand, sha = _write_candidate(
        tmp_path, "noop3.py", "def make_forward(o): return o\n"
    )
    wrapper = _init_wrapper(tmp_path)
    runner = wrapper.worker.model_runner
    wrapper.worker.vllm_config.compilation_config.mode = CompilationMode.NONE
    wrapper.worker.vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY
    )
    runner.cudagraph_manager = _DummyCudaGraphManager(runner.events, needs=True)
    monkeypatch.setattr(builtin_mod, "unlock_workspace", lambda: None)

    hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)
    runner.fail_capture = True
    with pytest.raises(RuntimeError, match="simulated capture failure"):
        restore_forward(wrapper.worker)
    assert _FORWARD_SLOTS[wrapper.worker].broken is True
    with pytest.raises(RuntimeError, match="marked broken"):
        hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)


def test_raise_on_error_false_returns_structured_payload_and_drains_all_ranks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    cand, sha = _write_candidate(
        tmp_path,
        "drift_err.py",
        "import sys\n"
        "def make_forward(orig):\n"
        "    sys.path.append('/tmp/drifted_raise_false')\n"
        "    return orig\n",
    )
    wrapper = _init_wrapper(tmp_path)
    try:
        err_dict = hot_reload_forward(
            wrapper.worker, path=str(cand), sha256=sha, raise_on_error=False
        )
        assert err_dict["ok"] is False
        assert err_dict["error_type"] == "ProcessStateDriftError"
        assert "sys_path" in err_dict["error"]
    finally:
        if "/tmp/drifted_raise_false" in sys.path:
            sys.path.remove("/tmp/drifted_raise_false")

    # Simulate TP=2 MultiprocExecutor where both ranks return structured dicts
    # so every response_mq is drained before the client re-raises the error.
    drained_ranks: list[int] = []

    class _FakeMultiRankSyncEngine:
        def reset_prefix_cache(self) -> bool:
            return True

        def collective_rpc(
            self, method: str, kwargs: dict[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            assert kwargs is not None and kwargs.get("raise_on_error") is False
            drained_ranks.extend([0, 1])
            return [
                {
                    "ok": False,
                    "error_type": "ProcessStateDriftError",
                    "error": "rank 1: drift",
                },
                {
                    "ok": False,
                    "error_type": "ProcessStateDriftError",
                    "error": "rank 1: drift",
                },
            ]

    with pytest.raises(ProcessStateDriftError, match="rank 1: drift"):
        hot_reload_forward_on_engine(_FakeMultiRankSyncEngine(), cand, sha256=sha)
    assert drained_ranks == [0, 1]

    class _FakeMultiRankAsyncEngine:
        async def reset_prefix_cache(self) -> bool:
            return True

        async def collective_rpc(
            self, method: str, kwargs: dict[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            assert kwargs is not None and kwargs.get("raise_on_error") is False
            return [
                {"ok": True, "active": None},
                {"ok": False, "error_type": "RuntimeError", "error": "rank 1 boom"},
            ]

    with pytest.raises(RuntimeError, match="rank 1 boom"):
        asyncio.run(restore_forward_on_async_engine(_FakeMultiRankAsyncEngine()))


def test_rejects_pp_dp_missing_idle_state_and_post_swap_prefix_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    cand, sha = _write_candidate(
        tmp_path, "pp_dp.py", "def make_forward(o): return o\n"
    )
    wrapper = _init_wrapper(tmp_path)

    # Reject pipeline_parallel_size > 1 and data_parallel_size > 1.
    wrapper.worker.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(RuntimeError, match="pipeline_parallel_size > 1"):
        hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)
    wrapper.worker.parallel_config.pipeline_parallel_size = 1

    wrapper.worker.parallel_config.data_parallel_size = 2
    with pytest.raises(RuntimeError, match="data_parallel_size > 1"):
        hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)
    wrapper.worker.parallel_config.data_parallel_size = 1

    # Fail closed if runner exposes neither req_states nor requests.
    orig_req_states = wrapper.worker.model_runner.req_states
    del wrapper.worker.model_runner.req_states
    with pytest.raises(RuntimeError, match="Cannot verify worker idleness"):
        hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)
    wrapper.worker.model_runner.req_states = orig_req_states

    # restore_forward checks slot.broken inside _all_ranks_agree.
    agreed: list[str] = []
    orig_agree = builtin_mod._all_ranks_agree

    def _trace_agree(fn):
        agreed.append("entered")
        return orig_agree(fn)

    monkeypatch.setattr(builtin_mod, "_all_ranks_agree", _trace_agree)
    hot_reload_forward(wrapper.worker, path=str(cand), sha256=sha)
    _FORWARD_SLOTS[wrapper.worker].broken = True
    agreed.clear()
    with pytest.raises(RuntimeError, match="marked broken"):
        restore_forward(wrapper.worker)
    assert agreed == ["entered"]

    # Post-swap reset_prefix_cache() returning False raises RuntimeError.
    class _PostSwapBusyAsyncEngine:
        def __init__(self) -> None:
            self.prefix_calls = 0

        async def reset_prefix_cache(self) -> bool:
            self.prefix_calls += 1
            return self.prefix_calls == 1

        async def collective_rpc(
            self, method: str, kwargs: dict[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            return [{"ok": True, "active": sha}]

    eng = _PostSwapBusyAsyncEngine()
    with pytest.raises(RuntimeError, match="Post-swap reset_prefix_cache"):
        asyncio.run(hot_reload_forward_on_async_engine(eng, cand, sha256=sha))
    assert eng.prefix_calls == 2
