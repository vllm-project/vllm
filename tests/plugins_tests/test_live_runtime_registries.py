# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for VLLM_ENABLE_LIVE_RUNTIME opt-in worker RPC registry."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import OPTConfig

import vllm.envs as envs
import vllm.plugins as plugins_mod
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.plugins.live_runtime import (
    clear_live_runtime_registry,
    get_worker_rpcs,
    register_worker_rpc,
    unregister_worker_rpc,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase, WorkerWrapperBase

pytestmark = pytest.mark.cpu_test


class _LiveRuntimeDummyWorker(WorkerBase):
    """Minimal real WorkerBase subclass compatible with CPU and GPU/ROCm."""

    def init_device(self) -> None:
        self.device = torch.device("cpu")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        return None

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
        if scheduler_output.total_num_scheduled_tokens > 0:
            self._last_req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            return None
        self._last_req_ids = []
        return ModelRunnerOutput(req_ids=[], sampled_token_ids=[])

    def sample_tokens(self, grammar_output: Any) -> ModelRunnerOutput:
        req_ids = getattr(self, "_last_req_ids", [])
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[1] for _ in req_ids],
        )


def _build_vllm_config(tmp_path: Path) -> VllmConfig:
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
        f"{_LiveRuntimeDummyWorker.__module__}.{_LiveRuntimeDummyWorker.__qualname__}"
    )
    return VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=CacheConfig(block_size=16),
        parallel_config=ParallelConfig(worker_cls=worker_cls),
        device_config=DeviceConfig(device="cpu"),
    )


def _sample_general_plugin() -> None:
    @register_worker_rpc("plugin_echo")
    def _plugin_echo(worker: Any, val: Any) -> tuple[int, Any]:
        return (worker.rank, val)


@pytest.fixture(autouse=True)
def _clean_live_runtime_state():
    clear_live_runtime_registry()
    plugins_mod.plugins_loaded = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()
    yield
    clear_live_runtime_registry()
    plugins_mod.plugins_loaded = False
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


def test_registry_register_decorator_unregister_and_validation() -> None:
    with pytest.raises(ValueError, match="Invalid live runtime worker RPC name"):
        register_worker_rpc("", lambda w: None)
    with pytest.raises(ValueError, match="Invalid live runtime worker RPC name"):
        register_worker_rpc("__dunder__", lambda w: None)
    with pytest.raises(ValueError, match="Invalid live runtime worker RPC name"):
        register_worker_rpc("not-an-identifier", lambda w: None)
    with pytest.raises(TypeError, match="callable"):
        register_worker_rpc("bad", "not_callable")  # type: ignore[arg-type]

    fn_direct = lambda w: w  # noqa: E731
    assert register_worker_rpc("rpc_direct", fn_direct) is fn_direct

    @register_worker_rpc("rpc_decorated")
    def fn_decorated(worker: Any, val: int) -> int:
        return val + 1

    assert get_worker_rpcs() == {
        "rpc_direct": fn_direct,
        "rpc_decorated": fn_decorated,
    }
    assert unregister_worker_rpc("rpc_direct") is True
    assert unregister_worker_rpc("rpc_direct") is False
    assert get_worker_rpcs() == {"rpc_decorated": fn_decorated}


def test_disabled_by_default_gating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("VLLM_ENABLE_LIVE_RUNTIME", raising=False)
    assert envs.VLLM_ENABLE_LIVE_RUNTIME is False

    vllm_config = _build_vllm_config(tmp_path)
    register_worker_rpc("live_echo", lambda worker, val: val)

    wrapper = WorkerWrapperBase(rpc_rank=0)
    wrapper.init_worker(
        [
            {
                "vllm_config": vllm_config,
                "local_rank": 0,
                "rank": 0,
                "distributed_init_method": "env://",
            }
        ]
    )
    assert not hasattr(wrapper.worker, "live_echo")


def test_general_plugin_entrypoint_and_collective_rpc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "sample_live_plugin")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    ep_value = (
        f"{_sample_general_plugin.__module__}:{_sample_general_plugin.__qualname__}"
    )
    ep = importlib.metadata.EntryPoint(
        name="sample_live_plugin",
        value=ep_value,
        group="vllm.general_plugins",
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group=None: (ep,) if group == "vllm.general_plugins" else (),
    )

    client = InprocClient(
        _build_vllm_config(tmp_path), UniProcExecutor, collect_stats=False
    )
    try:
        assert client.collective_rpc("plugin_echo", args=("hello",)) == [(0, "hello")]
    finally:
        client.shutdown()


@pytest.mark.parametrize(
    ("rpc_name", "match"),
    [
        ("init_device", "conflicts with live runtime worker RPC"),
        ("init_worker", "conflicts with live runtime worker RPC"),
    ],
)
def test_worker_rpc_collision_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rpc_name: str, match: str
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_LIVE_RUNTIME", "1")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()

    register_worker_rpc(rpc_name, lambda worker: None)
    wrapper = WorkerWrapperBase(rpc_rank=0)
    with pytest.raises(ValueError, match=match):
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
