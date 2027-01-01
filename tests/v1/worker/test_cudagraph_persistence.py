# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graph persistence CLI, config pins and the optional Foundry adapter."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.config import CompilationConfig, CompilationMode, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.worker.gpu import cudagraph_persistence as cgp

# With the flag set, a non-CUDA platform turns it off at config time.
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="--cuda-graph-persistence needs CUDA"
)


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    monkeypatch.setattr(cgp, "_persistence", cgp.CudaGraphPersistence())
    # The flag pins the start method in os.environ; undo it after each test.
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)


def _config(persistence=None, path=None, **kwargs) -> VllmConfig:
    return VllmConfig(
        compilation_config=CompilationConfig(
            cuda_graph_persistence=persistence,
            cuda_graph_persistence_config=path,
            **kwargs,
        )
    )


def _worker_config(mode, path=None):
    # The adapter receives an already resolved config from the parent process.
    config = _config(mode=CompilationMode.NONE)
    config.compilation_config.cuda_graph_persistence = mode
    config.compilation_config.cuda_graph_persistence_config = path
    return config


class _Unsupported(Exception):
    def __init__(self, step, reason, quiet=False):
        super().__init__(f"unsupported at {step}: {reason}")
        self.step, self.reason, self.quiet = step, reason, quiet


def _stub_foundry(monkeypatch, active=True, refuse_at=None):
    """foundry.integration.vllm.api, recording its calls."""
    api = SimpleNamespace(
        Unsupported=_Unsupported,
        calls=[],
    )

    def record(name, result=None):
        def call(*args, **kwargs):
            api.calls.append((name, args, kwargs))
            if name == refuse_at:
                raise _Unsupported(name, "stub refusal")
            return result(*args) if callable(result) else result

        return call

    @contextmanager
    def scope(*args, **kwargs):
        api.calls.append(("scope", args, kwargs))
        yield

    for name in (
        "deactivate",
        "before_distributed_init",
        "after_distributed_init",
        "before_load_model",
        "after_load_model",
        "log_init_summary",
    ):
        setattr(api, name, record(name))
    api.activate = record("activate", active)
    api.is_active = lambda: "deactivate" not in _names(api)
    api.record_kv_budget = record("record_kv_budget", lambda measured: 7)
    api.capture_one = record("capture_one", ("graph", "outputs"))
    api.capture_one_breakable = record("capture_one_breakable", ("capture", "output"))
    api.configure_subprocess = api.capture_scope = scope
    monkeypatch.setitem(sys.modules, cgp.FOUNDRY_API, api)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    return api


def _names(api):
    return [name for name, _, _ in api.calls]


def _start(backend, vllm_config):
    """Every call site once, in engine-start order: (KV budget, capture)."""
    with backend.configure_subprocess():
        pass
    backend.before_distributed_init(vllm_config)
    backend.after_distributed_init(vllm_config)
    backend.before_weight_load()
    backend.after_weight_load(torch.nn.Linear(1, 1))
    budget = backend.record_kv_budget(5)
    with backend.capture_scope("decoder"):
        captured = backend.capture_one("desc", lambda: None, pool=None)
    return budget, captured


def test_persistence_cli_modes():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    assert parser.parse_args([]).cuda_graph_persistence is None
    auto = parser.parse_args(["--enable-cuda-graph-persistence"])
    assert EngineArgs.from_cli_args(auto).cuda_graph_persistence == "auto"
    for mode in ("save", "load"):
        args = parser.parse_args(["--cuda-graph-persistence", mode])
        assert args.cuda_graph_persistence == mode
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--enable-cuda-graph-persistence", "--cuda-graph-persistence", "save"]
        )


@requires_cuda
@pytest.mark.parametrize("mode", ["auto", "save", "load"])
def test_config_pins(mode):
    config = _config(mode)
    assert config.compilation_config.cuda_graph_persistence == mode
    assert config.compilation_config.mode == CompilationMode.NONE
    assert config.cache_config.enable_extensible_kv_cache is False
    assert config.parallel_config.disable_custom_all_reduce
    assert config.kernel_config.enable_flashinfer_autotune is False
    assert envs.VLLM_WORKER_MULTIPROC_METHOD == "spawn"
    # SAVE and LOAD of one archive hash alike.
    assert (
        config.compilation_config.compile_factors()
        == _config(mode=CompilationMode.NONE).compilation_config.compile_factors()
    )


@requires_cuda
def test_an_explicit_fork_start_method_is_refused(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    with pytest.raises(ValueError, match="VLLM_WORKER_MULTIPROC_METHOD=spawn"):
        _config("auto")


def test_non_cuda_platform_turns_the_flag_off(monkeypatch, caplog_vllm):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    config = _config("save")
    assert config.compilation_config.cuda_graph_persistence is None
    assert config.parallel_config.disable_custom_all_reduce == (
        not current_platform.use_custom_allreduce()
    )
    assert "needs CUDA" in caplog_vllm.text


def test_no_pins_without_the_flag_or_without_cuda_graphs():
    for config in (_config(), _config("load", cudagraph_mode="NONE")):
        assert config.compilation_config.cuda_graph_persistence is None
        assert config.parallel_config.disable_custom_all_reduce == (
            not current_platform.use_custom_allreduce()
        )


def test_flag_off_imports_nothing(monkeypatch):
    monkeypatch.delitem(sys.modules, cgp.FOUNDRY_API, raising=False)
    config = _config()
    backend = cgp.init_cuda_graph_persistence(config)
    assert cgp.get_cuda_graph_persistence() is backend
    assert cgp.FOUNDRY_API not in sys.modules
    assert _start(backend, config) == (5, None)


def test_missing_foundry_starts_natively(monkeypatch, caplog_vllm):
    monkeypatch.setitem(sys.modules, cgp.FOUNDRY_API, None)
    config = _worker_config("save")
    backend = cgp.init_cuda_graph_persistence(config)
    assert _start(backend, config) == (5, None)
    assert "vllm[foundry]" in caplog_vllm.text and "natively" in caplog_vllm.text


@pytest.mark.parametrize("mode", ["auto", "save", "load"])
def test_adapter_forwards_to_foundry(monkeypatch, mode):
    api = _stub_foundry(monkeypatch)
    config = _worker_config(mode, "f.toml")
    backend = cgp.init_cuda_graph_persistence(config)
    # Set up once per flag value: the spawn sites and the worker share it.
    assert cgp.init_cuda_graph_persistence(config) is backend
    assert _start(backend, config) == (7, ("graph", "outputs"))
    assert api.calls[0][2] == {"mode": mode, "config_path": "f.toml"}
    assert _names(api) == [
        "activate",
        "scope",  # configure_subprocess
        "before_distributed_init",
        "after_distributed_init",
        "before_load_model",
        "after_load_model",
        "record_kv_budget",
        "scope",  # capture_scope("decoder")
        "capture_one",
        "log_init_summary",
    ]
    assert api.calls[7][1] == ("decoder",)


def test_breakable_capture_forwards_to_foundry(monkeypatch):
    api = _stub_foundry(monkeypatch)
    backend = cgp.init_cuda_graph_persistence(_worker_config("save"))
    result = backend.capture_one_breakable(
        "desc", lambda **kw: None, pool=None, model=None, input_addresses=[]
    )
    assert result == ("capture", "output")
    assert "capture_one_breakable" in _names(api)


@pytest.mark.parametrize("refuse_at", ["activate", "before_distributed_init"])
def test_refusal_starts_natively(monkeypatch, refuse_at):
    api = _stub_foundry(monkeypatch, refuse_at=refuse_at)
    config = _worker_config("load")
    backend = cgp.init_cuda_graph_persistence(config)
    assert _start(backend, config) == (5, None)
    # After the refusal only the distributed-init agreement reaches Foundry
    # (every rank joins it, so the others do not wait for this one).
    joins = ["after_distributed_init"] if refuse_at == "before_distributed_init" else []
    assert _names(api)[_names(api).index(refuse_at) :] == [
        refuse_at,
        "deactivate",
        *joins,
    ]
    assert api.calls[_names(api).index("deactivate")][2] == {
        "step": refuse_at,
        "reason": "stub refusal",
        "quiet": False,
    }
