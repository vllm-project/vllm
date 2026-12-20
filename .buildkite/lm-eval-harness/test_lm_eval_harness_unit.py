# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import inspect
import logging
import os
import sys
import types
from pathlib import Path

import pytest

HARNESS_DIR = Path(__file__).resolve().parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_package(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _parse_arg_string(args: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in args.split(",") if item)


def _base_eval_config(**overrides) -> dict:
    config = {
        "model_name": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        "tasks": [{"name": "gsm8k"}],
        "num_fewshot": 5,
        "limit": 10,
    }
    config.update(overrides)
    return config


def _load_correctness_module(monkeypatch, *, is_rocm: bool, create_fn, evaluate_fn):
    shutdown_timeouts: list[float] = []
    cleanup_calls: list[bool] = []

    def shutdown_fn(timeout: float) -> None:
        shutdown_timeouts.append(timeout)

    def cleanup_fn() -> None:
        cleanup_calls.append(True)

    class FakeLLM:
        def __init__(self) -> None:
            self.llm_engine = types.SimpleNamespace(
                vllm_config=types.SimpleNamespace(
                    cache_config=types.SimpleNamespace(gpu_memory_utilization=0.9)
                ),
                engine_core=types.SimpleNamespace(shutdown=shutdown_fn),
            )

    lm_eval_mod = _make_package("lm_eval", simple_evaluate=evaluate_fn)
    lm_eval_api_mod = _make_package("lm_eval.api")
    lm_eval_registry_mod = types.ModuleType("lm_eval.api.registry")
    lm_eval_registry_mod.get_model = lambda _backend: types.SimpleNamespace(
        create_from_arg_string=create_fn
    )
    lm_eval_utils_mod = types.ModuleType("lm_eval.utils")
    lm_eval_utils_mod.simple_parse_args_string = _parse_arg_string

    vllm_mod = _make_package("vllm", LLM=FakeLLM)
    vllm_config_mod = types.ModuleType("vllm.config")
    vllm_config_mod.CacheConfig = types.SimpleNamespace(
        DEFAULT_GPU_MEMORY_UTILIZATION=0.9
    )
    vllm_dist_mod = types.ModuleType("vllm.distributed")
    vllm_dist_mod.cleanup_dist_env_and_memory = cleanup_fn
    vllm_logger_mod = types.ModuleType("vllm.logger")
    vllm_logger_mod.init_logger = logging.getLogger
    vllm_model_executor_mod = _make_package("vllm.model_executor")
    vllm_model_loader_mod = _make_package("vllm.model_executor.model_loader")
    vllm_weight_utils_mod = types.ModuleType(
        "vllm.model_executor.model_loader.weight_utils"
    )
    vllm_weight_utils_mod.drop_checkpoint_cache = lambda _name: None
    vllm_platforms_mod = types.ModuleType("vllm.platforms")
    vllm_platforms_mod.current_platform = types.SimpleNamespace(is_rocm=lambda: is_rocm)

    stubs = {
        "lm_eval": lm_eval_mod,
        "lm_eval.api": lm_eval_api_mod,
        "lm_eval.api.registry": lm_eval_registry_mod,
        "lm_eval.utils": lm_eval_utils_mod,
        "vllm": vllm_mod,
        "vllm.config": vllm_config_mod,
        "vllm.distributed": vllm_dist_mod,
        "vllm.logger": vllm_logger_mod,
        "vllm.model_executor": vllm_model_executor_mod,
        "vllm.model_executor.model_loader": vllm_model_loader_mod,
        "vllm.model_executor.model_loader.weight_utils": vllm_weight_utils_mod,
        "vllm.platforms": vllm_platforms_mod,
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    mod = _load_module(
        "test_lm_eval_correctness_under_test",
        HARNESS_DIR / "test_lm_eval_correctness.py",
    )
    monkeypatch.setattr(mod.torch.accelerator, "device_count", lambda: 1)
    monkeypatch.setattr(mod.torch.accelerator, "get_memory_info", lambda _d: (100, 100))

    state = types.SimpleNamespace(
        FakeLLM=FakeLLM,
        shutdown_timeouts=shutdown_timeouts,
        cleanup_calls=cleanup_calls,
    )
    return mod, state


def test_launch_lm_eval_rocm_shuts_down_model_on_exception(monkeypatch):
    created: list[types.SimpleNamespace] = []

    def create_fn(_model_args, _init_kwargs):
        lm = types.SimpleNamespace(model=state.FakeLLM())
        created.append(lm)
        return lm

    def evaluate_fn(**_kwargs):
        raise RuntimeError("eval failed")

    mod, state = _load_correctness_module(
        monkeypatch,
        is_rocm=True,
        create_fn=create_fn,
        evaluate_fn=evaluate_fn,
    )
    eval_config = _base_eval_config(env_vars={"TEST_LM_EVAL_SCOPED_VAR": "1"})

    with pytest.raises(RuntimeError, match="eval failed"):
        mod.launch_lm_eval(eval_config, tp_size=1)

    assert len(created) == 1
    assert state.shutdown_timeouts == [mod.ROCM_ENGINE_SHUTDOWN_TIMEOUT_S]
    assert created[0].model is None
    assert state.cleanup_calls == [True]
    assert "TEST_LM_EVAL_SCOPED_VAR" not in os.environ


def test_launch_lm_eval_rocm_create_failure_skips_shutdown(monkeypatch):
    shutdown_calls: list[object] = []

    def create_fn(_model_args, _init_kwargs):
        raise RuntimeError("create failed")

    def evaluate_fn(**_kwargs):
        raise AssertionError("simple_evaluate must not run after create failure")

    mod, _state = _load_correctness_module(
        monkeypatch,
        is_rocm=True,
        create_fn=create_fn,
        evaluate_fn=evaluate_fn,
    )
    monkeypatch.setattr(mod, "_shutdown_lm", shutdown_calls.append)

    with pytest.raises(RuntimeError, match="create failed"):
        mod.launch_lm_eval(_base_eval_config(), tp_size=1)

    assert shutdown_calls == []


def test_nemotron3_rocm_default_attention_backend(monkeypatch):
    captured_model_args: list[str] = []
    captured_eval_kwargs: list[dict] = []

    def create_fn(model_args, _init_kwargs):
        captured_model_args.append(model_args)
        return types.SimpleNamespace(model=state.FakeLLM())

    def evaluate_fn(**kwargs):
        captured_eval_kwargs.append(kwargs)
        return {"results": {}}

    mod, state = _load_correctness_module(
        monkeypatch,
        is_rocm=True,
        create_fn=create_fn,
        evaluate_fn=evaluate_fn,
    )

    mod.launch_lm_eval(_base_eval_config(), tp_size=1)

    assert len(captured_model_args) == 1
    model_args = captured_model_args[0]
    assert model_args.count("attention_backend=") == 1
    assert "attention_backend=TRITON_ATTN," in model_args
    assert captured_eval_kwargs[0]["metadata"]["attention_backend"] == "TRITON_ATTN"


def test_nemotron3_rocm_explicit_attention_backend_not_duplicated(monkeypatch):
    captured_model_args: list[str] = []
    captured_eval_kwargs: list[dict] = []

    def create_fn(model_args, _init_kwargs):
        captured_model_args.append(model_args)
        return types.SimpleNamespace(model=state.FakeLLM())

    def evaluate_fn(**kwargs):
        captured_eval_kwargs.append(kwargs)
        return {"results": {}}

    mod, state = _load_correctness_module(
        monkeypatch,
        is_rocm=True,
        create_fn=create_fn,
        evaluate_fn=evaluate_fn,
    )

    mod.launch_lm_eval(
        _base_eval_config(attention_backend="ROCM_AITER_FA"),
        tp_size=1,
    )

    assert len(captured_model_args) == 1
    model_args = captured_model_args[0]
    assert model_args.count("attention_backend=") == 1
    assert "attention_backend=ROCM_AITER_FA," in model_args
    assert "attention_backend=TRITON_ATTN" not in model_args
    assert captured_eval_kwargs[0]["metadata"]["attention_backend"] == "ROCM_AITER_FA"


def test_config_list_file_fixture_resolves_without_config_dir(
    config_list_file, pytestconfig
):
    opt = pytestconfig.getoption("--config-list-file")
    expected = Path(opt).resolve() if opt else None
    assert config_list_file == expected


def test_conftest_config_list_file_signature_and_resolution(tmp_path):
    conftest = _load_module("lm_eval_conftest_under_test", HARNESS_DIR / "conftest.py")
    assert list(inspect.signature(conftest.config_list_file).parameters) == [
        "pytestconfig"
    ]

    cfg_file = tmp_path / "models.txt"
    cfg_file.write_text("model_a.yaml\n", encoding="utf-8")

    missing_cfg = types.SimpleNamespace(getoption=lambda _name: None)
    assert conftest.config_list_file.__wrapped__(missing_cfg) is None

    present_cfg = types.SimpleNamespace(getoption=lambda _name: str(cfg_file))
    assert conftest.config_list_file.__wrapped__(present_cfg) == cfg_file.resolve()


def test_conftest_missing_config_list_file_raises_usage_error():
    conftest = _load_module("lm_eval_conftest_under_test", HARNESS_DIR / "conftest.py")
    metafunc = types.SimpleNamespace(
        fixturenames=["config_filename", "tp_size"],
        config=types.SimpleNamespace(getoption=lambda _name: None),
    )

    with pytest.raises(pytest.UsageError, match="--config-list-file"):
        conftest.pytest_generate_tests(metafunc)


def test_conftest_pytest_generate_tests_parametrizes_configs(tmp_path):
    conftest = _load_module("lm_eval_conftest_under_test", HARNESS_DIR / "conftest.py")
    cfg_file = tmp_path / "models.txt"
    cfg_file.write_text("# comment\n\nmodel_a.yaml\nmodel_b.yaml\n", encoding="utf-8")

    calls: list[tuple[str, list[Path]]] = []
    metafunc = types.SimpleNamespace(
        fixturenames=["config_filename", "tp_size"],
        config=types.SimpleNamespace(getoption=lambda _name: str(cfg_file)),
        parametrize=lambda name, values: calls.append((name, values)),
    )

    conftest.pytest_generate_tests(metafunc)

    assert calls == [
        (
            "config_filename",
            [tmp_path.resolve() / "model_a.yaml", tmp_path.resolve() / "model_b.yaml"],
        )
    ]
