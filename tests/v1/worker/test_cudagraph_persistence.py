# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""--cuda-graph-persistence without a GPU: the config pins, the
inactive backend, and the Foundry adapter against a stub of Foundry's API
(the external dependency)."""

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CompilationConfig, CompilationMode, VllmConfig
from vllm.platforms import current_platform
from vllm.v1.worker.gpu import cudagraph_persistence as cgp

# With the flag set, a non-CUDA platform turns it off at config time.
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="--cuda-graph-persistence needs CUDA"
)


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    monkeypatch.setattr(cgp, "_backend", cgp._Inactive())
    monkeypatch.setattr(cgp, "_backend_key", (None, None))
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


class _Unsupported(Exception):
    def __init__(self, step, reason, quiet=False):
        super().__init__(f"unsupported at {step}: {reason}")
        self.step, self.reason, self.quiet = step, reason, quiet


def _stub_foundry(monkeypatch, version=(1, 3), active=True, refuse_at=None):
    """foundry.integration.vllm.api, recording its calls."""
    api = SimpleNamespace(
        INTEGRATION_API_VERSION=version, Unsupported=_Unsupported, calls=[]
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


@requires_cuda
def test_config_pins():
    config = _config("save")
    assert config.compilation_config.cuda_graph_persistence == "save"
    assert config.compilation_config.mode == CompilationMode.NONE
    assert config.cache_config.enable_extensible_kv_cache is False
    assert config.parallel_config.disable_custom_all_reduce
    assert config.kernel_config.enable_flashinfer_autotune is False
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    # SAVE and LOAD of one archive hash alike.
    assert (
        config.compilation_config.compile_factors()
        == _config(mode=CompilationMode.NONE).compilation_config.compile_factors()
    )


def test_non_cuda_platform_turns_the_flag_off(monkeypatch, caplog_vllm):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    config = _config("save")
    assert config.compilation_config.cuda_graph_persistence is None
    assert not config.parallel_config.disable_custom_all_reduce
    assert "needs CUDA" in caplog_vllm.text


def test_no_pins_without_the_flag_or_without_cuda_graphs():
    for config in (_config(), _config("load", cudagraph_mode="NONE")):
        assert config.compilation_config.cuda_graph_persistence is None
        assert not config.parallel_config.disable_custom_all_reduce


def test_flag_off_imports_nothing(monkeypatch):
    monkeypatch.delitem(sys.modules, cgp.FOUNDRY_API, raising=False)
    config = _config()
    backend = cgp.init_cuda_graph_persistence(config)
    assert cgp.get_cuda_graph_persistence() is backend
    assert cgp.FOUNDRY_API not in sys.modules
    assert _start(backend, config) == (5, None)


@requires_cuda
@pytest.mark.parametrize(
    "version, message",
    [(None, "pip install"), ((1, 2), "incompatible"), ((2, 0), "incompatible")],
)
def test_missing_or_incompatible_foundry_starts_natively(
    monkeypatch, caplog_vllm, version, message
):
    if version is None:
        monkeypatch.setitem(sys.modules, cgp.FOUNDRY_API, None)
    else:
        _stub_foundry(monkeypatch, version=version)
    config = _config("save")
    backend = cgp.init_cuda_graph_persistence(config)
    assert _start(backend, config) == (5, None)
    assert message in caplog_vllm.text and "natively" in caplog_vllm.text


@requires_cuda
def test_adapter_forwards_to_foundry(monkeypatch):
    api = _stub_foundry(monkeypatch)
    config = _config("save", "f.toml")
    backend = cgp.init_cuda_graph_persistence(config)
    # Set up once per flag value: the spawn sites and the worker share it.
    assert cgp.init_cuda_graph_persistence(config) is backend
    assert _start(backend, config) == (7, ("graph", "outputs"))
    assert api.calls[0][2] == {"mode": "save", "config_path": "f.toml"}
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


@requires_cuda
@pytest.mark.parametrize("version, forwarded", [((1, 3), False), ((1, 4), True)])
def test_breakable_capture_needs_foundry_1_4(monkeypatch, version, forwarded):
    """Older Foundry still persists FULL graphs; breakable ones capture natively."""
    api = _stub_foundry(monkeypatch, version=version)
    backend = cgp.init_cuda_graph_persistence(_config("save"))
    result = backend.capture_one_breakable(
        "desc", lambda **kw: None, pool=None, model=None, input_addresses=[]
    )
    assert result == (("capture", "output") if forwarded else None)
    assert ("capture_one_breakable" in _names(api)) is forwarded


@requires_cuda
@pytest.mark.parametrize("refuse_at", ["activate", "before_distributed_init"])
def test_refusal_starts_natively(monkeypatch, refuse_at):
    api = _stub_foundry(monkeypatch, refuse_at=refuse_at)
    config = _config("load")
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
