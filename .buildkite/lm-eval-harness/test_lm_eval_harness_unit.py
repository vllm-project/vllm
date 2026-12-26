# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import logging
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

HARNESS_DIR = Path(__file__).resolve().parent
pytestmark = pytest.mark.skip_global_cleanup


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_config(**overrides) -> dict:
    base = {"model_name": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", "limit": 10}
    return base | {"tasks": [{"name": "gsm8k"}], "num_fewshot": 5} | overrides


def _load_harness(monkeypatch, *, create_fn=None, evaluate_fn=None):
    ev = SimpleNamespace(args=[], eval_kw=[], created=[], timeouts=[], cleanups=[])
    cache_cfg = SimpleNamespace(gpu_memory_utilization=0.9)
    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(cache_config=cache_cfg),
        engine_core=SimpleNamespace(
            shutdown=lambda timeout: ev.timeouts.append(timeout)
        ),
    )
    fake_llm = type("FakeLLM", (), {"llm_engine": engine})

    def default_create(model_args, _init_kwargs):
        ev.args.append(model_args)
        lm = SimpleNamespace(model=fake_llm())
        ev.created.append(lm)
        return lm

    def default_eval(**kw):
        return ev.eval_kw.append(kw) or {"results": {}}

    def stub(name: str, **attrs) -> None:
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    reg = SimpleNamespace(create_from_arg_string=create_fn or default_create)
    parse = lambda s: dict(x.split("=", 1) for x in s.split(",") if x)
    cache_cls = SimpleNamespace(DEFAULT_GPU_MEMORY_UTILIZATION=0.9)
    wu_mod = "vllm.model_executor.model_loader.weight_utils"
    stub("lm_eval", __path__=[], simple_evaluate=evaluate_fn or default_eval)
    stub("lm_eval.api", __path__=[])
    stub("lm_eval.api.registry", get_model=lambda _b: reg)
    stub("lm_eval.utils", simple_parse_args_string=parse)
    stub("vllm", __path__=[], LLM=fake_llm)
    stub("vllm.config", CacheConfig=cache_cls)
    stub(
        "vllm.distributed", cleanup_dist_env_and_memory=lambda: ev.cleanups.append(True)
    )
    stub("vllm.logger", init_logger=logging.getLogger)
    stub("vllm.model_executor", __path__=[])
    stub("vllm.model_executor.model_loader", __path__=[])
    stub(wu_mod, drop_checkpoint_cache=lambda _n: None)
    stub("vllm.platforms", current_platform=SimpleNamespace(is_rocm=lambda: True))

    mod = _load_module("lm_eval_corr_ut", HARNESS_DIR / "test_lm_eval_correctness.py")
    monkeypatch.setattr(mod.torch.accelerator, "device_count", lambda: 1)
    monkeypatch.setattr(mod.torch.accelerator, "get_memory_info", lambda _: (100, 100))
    return mod, ev


def test_rocm_shuts_down_model_and_restores_env_on_eval_error(monkeypatch):
    monkeypatch.delenv("TEST_LM_EVAL_SCOPED_VAR", raising=False)

    def evaluate_fn(**_kwargs):
        assert os.environ["TEST_LM_EVAL_SCOPED_VAR"] == "1"
        raise RuntimeError("eval failed")

    mod, ev = _load_harness(monkeypatch, evaluate_fn=evaluate_fn)
    with pytest.raises(RuntimeError, match="eval failed"):
        mod.launch_lm_eval(_eval_config(env_vars={"TEST_LM_EVAL_SCOPED_VAR": "1"}), 1)
    assert ev.timeouts == [mod.ROCM_ENGINE_SHUTDOWN_TIMEOUT_S]
    assert ev.created[0].model is None
    assert ev.cleanups == [True]
    assert "TEST_LM_EVAL_SCOPED_VAR" not in os.environ


def test_rocm_create_failure_skips_shutdown(monkeypatch):
    def create_fn(_model_args, _init_kwargs):
        raise RuntimeError("create failed")

    mod, ev = _load_harness(monkeypatch, create_fn=create_fn)
    shutdown_calls: list[object] = []
    monkeypatch.setattr(mod, "_shutdown_lm", shutdown_calls.append)
    with pytest.raises(RuntimeError, match="create failed"):
        mod.launch_lm_eval(_eval_config(), 1)
    assert shutdown_calls == []
    assert ev.eval_kw == []


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, "TRITON_ATTN"), ("ROCM_AITER_FA", "ROCM_AITER_FA")],
)
def test_nemotron3_rocm_attention_backend(monkeypatch, configured, expected):
    mod, ev = _load_harness(monkeypatch)
    overrides = {} if configured is None else {"attention_backend": configured}
    mod.launch_lm_eval(_eval_config(**overrides), 1)
    assert len(ev.args) == 1
    assert ev.args[0].count("attention_backend=") == 1
    assert f"attention_backend={expected}," in ev.args[0]
    assert ev.eval_kw[0]["metadata"]["attention_backend"] == expected


def test_config_list_file_fixture_without_config_dir(config_list_file, pytestconfig):
    opt = pytestconfig.getoption("--config-list-file")
    assert config_list_file == (Path(opt).resolve() if opt else None)


def test_conftest_pytest_generate_tests(tmp_path):
    conftest = _load_module("lm_eval_conftest_ut", HARNESS_DIR / "conftest.py")
    get_opt = lambda val: SimpleNamespace(getoption=lambda _n: val)
    missing = SimpleNamespace(fixturenames=["config_filename"], config=get_opt(None))
    with pytest.raises(pytest.UsageError, match="--config-list-file"):
        conftest.pytest_generate_tests(missing)

    cfg = tmp_path / "models.txt"
    cfg.write_text("# comment\n\nmodel_a.yaml\nmodel_b.yaml\n", encoding="utf-8")
    calls: list[tuple[str, list[Path]]] = []
    present = SimpleNamespace(
        fixturenames=["config_filename"],
        config=get_opt(str(cfg)),
        parametrize=lambda name, vals: calls.append((name, vals)),
    )
    conftest.pytest_generate_tests(present)
    r = tmp_path.resolve()
    assert calls == [("config_filename", [r / "model_a.yaml", r / "model_b.yaml"])]
