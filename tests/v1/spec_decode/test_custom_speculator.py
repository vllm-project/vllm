# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for speculator configs and custom V2 speculators registered with
`register_speculative_method`."""

import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.spec_decode.utils import fake_speculative_config
from tests.v1.worker.test_gpu_model_runner_v2_eplb import (
    FakeMemoryProfiler,
    _make_runner,
)
from vllm.config import LoRAConfig, SpeculativeConfig, VllmConfig
from vllm.config.utils import hash_config
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest
from vllm.model_executor.models.registry import ModelRegistry
from vllm.renderers import BaseRenderer
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.worker.gpu import model_runner as mrv2
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode import speculator_config as speculator_config_module
from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramGPUSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator import (
    BaseSpeculator,
    DraftModelSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import (
    StandaloneARSpeculatorConfig,
)


def _qualname(cls: type) -> str:
    return f"{__name__}.{cls.__qualname__}"


class DummySpeculator(BaseSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device, req_states):
        self.vllm_config = vllm_config
        self.req_states = req_states

    def init_cudagraph_manager(self, cudagraph_mode) -> None:
        pass

    def capture(self) -> None:
        pass

    def propose(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError


class DummySpeculatorConfig(SpeculatorConfig):
    speculator_class = _qualname(DummySpeculator)


class DummyNgramGPUSpeculatorConfig(NgramGPUSpeculatorConfig):
    speculator_class = _qualname(DummySpeculator)


class DummyStandaloneARSpeculatorConfig(StandaloneARSpeculatorConfig):
    speculator_class = _qualname(DummySpeculator)


class OptionsSpeculatorConfig(DummySpeculatorConfig):
    supported_options = frozenset({"speculator_options"})

    @classmethod
    def apply_options(cls, spec: SpeculativeConfig) -> None:
        if (spec.speculator_options or {}).keys() - {"seed"}:
            raise ValueError("unknown option")


class NoRequestLoRASpeculatorConfig(DummySpeculatorConfig):
    supports_request_lora = False


class NoSpeculatorClassConfig(SpeculatorConfig):
    pass


class NotASpeculatorConfig(SpeculatorConfig):
    speculator_class = _qualname(NoSpeculatorClassConfig)


@pytest.fixture
def register(monkeypatch):
    """Register custom speculative methods for a test only."""
    monkeypatch.setattr(speculator_config_module, "_CUSTOM_CONFIGS", {})
    return speculator_config_module.register_speculative_method


def _custom_spec_config(method: str = "dummy", **kwargs: Any) -> SpeculativeConfig:
    return SpeculativeConfig(method=method, num_speculative_tokens=3, **kwargs)


@pytest.mark.parametrize("lazy", [False, True])
def test_custom_speculator(register, lazy: bool):
    register(
        "dummy", _qualname(DummySpeculatorConfig) if lazy else DummySpeculatorConfig
    )
    spec_config = _custom_spec_config()

    # Not based on a built-in method.
    assert spec_config.custom_method == "dummy"
    assert spec_config.method is None
    assert type(spec_config.speculator_config) is DummySpeculatorConfig

    config = VllmConfig()
    config.speculative_config = spec_config
    assert config.num_lookahead_tokens == 0


def test_custom_speculator_inherits_builtin_config(register):
    register("my_ngram", DummyNgramGPUSpeculatorConfig)
    spec_config = _custom_spec_config("my_ngram")

    # Set up and behaves as the built-in speculator, but builds the custom one.
    assert spec_config.custom_method == "my_ngram"
    assert spec_config.method == "ngram_gpu"
    assert spec_config.prompt_lookup_min == spec_config.prompt_lookup_max == 5
    assert spec_config.speculator_config.prefer_dense_token_history
    assert type(spec_config.speculator_config) is DummyNgramGPUSpeculatorConfig

    # A draft model speculator needs a draft model.
    register("my_draft", DummyStandaloneARSpeculatorConfig)
    with pytest.raises(ValueError, match="without speculative model"):
        _custom_spec_config("my_draft")


def test_speculator_options(register):
    register("dummy", DummySpeculatorConfig)
    register("with_options", OptionsSpeculatorConfig)

    spec_config = _custom_spec_config("with_options", speculator_options={"seed": 1})
    assert spec_config.speculator_options == {"seed": 1}
    other_seed = _custom_spec_config("with_options", speculator_options={"seed": 2})
    assert hash_config(spec_config) != hash_config(other_seed)

    with pytest.raises(ValueError, match="unknown option"):
        _custom_spec_config("with_options", speculator_options={"nope": 1})
    # Only speculators that support options accept them.
    for method in ("dummy", "ngram"):
        with pytest.raises(ValueError, match="speculator_options is not supported"):
            _custom_spec_config(method, speculator_options={"seed": 1})


def test_register_speculative_method(register):
    register("dummy", DummySpeculatorConfig)
    # Registering the same config again (e.g. by another process) is fine.
    register("dummy", DummySpeculatorConfig)
    assert speculator_config_module.registered_speculative_methods() == ["dummy"]

    with pytest.raises(ValueError, match="already registered"):
        register("dummy", DummyNgramGPUSpeculatorConfig)
    for name in ("eagle3", "deepseek_mtp"):
        with pytest.raises(ValueError, match="built-in speculative method"):
            register(name, DummySpeculatorConfig)
    with pytest.raises(ValueError, match=r"Unknown speculative method 'nope'.*dummy"):
        _custom_spec_config("nope")


@pytest.mark.parametrize(
    ("config", "kwargs", "error", "match"),
    [
        (_qualname(DummySpeculator), {}, TypeError, "must be a subclass of"),
        (NoSpeculatorClassConfig, {}, ValueError, "must set speculator_class"),
        (DummySpeculatorConfig, {"dspark_draft_topk": 4}, ValueError, "not supported"),
    ],
)
def test_custom_speculator_validation(register, config, kwargs, error, match):
    register("dummy", config)
    with pytest.raises(error, match=match):
        _custom_spec_config(**kwargs)


@pytest.mark.parametrize(
    ("config", "refused"),
    [(DummySpeculatorConfig, False), (NoRequestLoRASpeculatorConfig, True)],
)
def test_request_lora_admission(register, config, refused: bool):
    """Request LoRA adapters are admitted by default; a speculator using LoRA
    for its own draft adapter can refuse them."""
    register("dummy", config)
    vllm_config = VllmConfig()
    vllm_config.model_config = SimpleNamespace(
        try_get_generation_config=dict,
        logits_processors=None,
        runner_type="generate",
        supports_multimodal_inputs=False,
    )
    vllm_config.lora_config = LoRAConfig()
    vllm_config.speculative_config = _custom_spec_config()
    renderer = MagicMock(
        spec=BaseRenderer, tokenizer=None, _executor=None, _mm_executor=None
    )
    processor = InputProcessor(vllm_config, renderer)
    lora_request = LoRARequest("adapter", 1, "/adapter")

    if refused:
        with pytest.raises(VLLMValidationError, match="request-specific LoRA"):
            processor._validate_lora(lora_request)
    else:
        processor._validate_lora(lora_request)


def test_load_model_gives_draft_speculator_the_lora_manager(monkeypatch):
    """A drafter sharing the target's LoRA layers gets the runner's LoRA
    manager once its draft model has loaded."""
    calls: list[Any] = []

    class RecordingSpeculator(DraftModelSpeculator):
        # CPU cannot build a draft model, its buffers or its CUDA graphs.
        def __init__(self):
            self.model = None

        def load_model(self, target_model) -> None:
            calls.append("load_model")

        def set_lora_manager(self, lora_manager) -> None:
            super().set_lora_manager(lora_manager)
            calls.append(lora_manager)

        def capture(self): ...

        def init_cudagraph_manager(self, cudagraph_mode): ...

        def load_draft_model(self, target_model, target_attn_layer_names): ...

        def propose(self, *args, **kwargs): ...

    monkeypatch.setattr(mrv2, "DeviceMemoryProfiler", FakeMemoryProfiler)
    monkeypatch.setattr(mrv2, "get_model_loader", lambda load_config: None)
    monkeypatch.setattr(mrv2.GPUModelRunner, "load_lora_model", lambda s, m, *_: m)
    monkeypatch.setattr(mrv2.GPUModelRunner, "_init_runtime_state", lambda s, **_: None)
    manager = object()
    runner = _make_runner(
        lora_config=LoRAConfig(),
        lora_manager=manager,
        speculator=RecordingSpeculator(),
        speculative_config=fake_speculative_config(
            method="draft_model",
            draft_model_config=SimpleNamespace(model="draft"),
            prefill_context_kv_only=False,
        ),
    )
    runner.parallel_config.enable_eplb = False

    mrv2.GPUModelRunner.load_model(runner, model=SimpleNamespace())

    assert calls == ["load_model", manager]


def _vllm_config(config_cls: type[SpeculatorConfig], method: str = "dummy") -> Any:
    return SimpleNamespace(
        speculative_config=fake_speculative_config(config_cls, method=method)
    )


def test_init_speculator():
    vllm_config = _vllm_config(DummySpeculatorConfig)
    req_states = object()

    speculator = init_speculator(vllm_config, torch.device("cpu"), req_states)

    assert type(speculator) is DummySpeculator
    assert speculator.vllm_config is vllm_config
    assert speculator.req_states is req_states
    # Defaults the model runner relies on for any speculator.
    assert speculator.draft_logits is None
    assert not speculator.supports_mm_inputs
    speculator.prepare_watermarking(sampler=None, idx_mapping=torch.empty(0))


@pytest.mark.parametrize(
    ("vllm_config", "error", "match"),
    [
        (_vllm_config(NotASpeculatorConfig), TypeError, "must be a subclass of"),
        (
            _vllm_config(NoSpeculatorClassConfig),
            NotImplementedError,
            "is not supported",
        ),
    ],
)
def test_init_speculator_rejects(vllm_config, error, match):
    with pytest.raises(error, match=match):
        init_speculator(vllm_config, torch.device("cpu"), req_states=object())


def test_speculator_configs_do_not_import_speculators():
    """Speculator configs are used in every process (e.g. the scheduler's), so
    importing them must not import any speculator or the model runner."""
    script = textwrap.dedent(
        """
        import importlib, pkgutil, sys

        import vllm.v1.worker.gpu.spec_decode as pkg

        for module in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            if module.name.endswith("config"):
                importlib.import_module(module.name)

        suffixes = (".speculator", ".model_runner", ".extract_hidden_states")
        heavy = [
            name
            for name in sys.modules
            if name.startswith("vllm.v1.worker.gpu.") and name.endswith(suffixes)
        ]
        assert not heavy, heavy
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True)


_SPEC = "vllm.v1.worker.gpu.spec_decode"
_DSPARK = f"{_SPEC}.dspark.config.DSparkSpeculatorConfig"
_LILICORR = f"{_SPEC}.lilicorr.config.LiLiCorrSpeculatorConfig"
_GEMMA4_MTP = f"{_SPEC}.gemma4.config.Gemma4MTPSpeculatorConfig"


def _checkpoint_spec(
    method: str | None, model: str, declared: str | None = None, model_type="llama"
) -> Any:
    return SimpleNamespace(
        method=method,
        custom_method=None,
        draft_model_config=SimpleNamespace(
            model=model,
            # The speculator config class declared by the draft model.
            speculator_config_class=declared,
            hf_config=SimpleNamespace(model_type=model_type),
        ),
        use_multi_module_mtp=lambda: False,
    )


@pytest.mark.parametrize(
    ("method", "model", "declared", "model_type", "expected"),
    [
        # No method configured: detected from the draft checkpoint.
        (None, "org/llama-draft", None, "llama", "draft_model"),
        (None, "yuhuili/EAGLE-LLaMA3-Instruct-8B", None, "llama", "eagle"),
        (None, "AngelSlim/Qwen3-8B_eagle3", None, "llama", "eagle3"),
        (None, "org/mtp", None, "deepseek_mtp", "mtp"),
        (None, "org/draft", _LILICORR, "x", "dflash"),
        # An explicitly configured method is never overridden.
        ("draft_model", "yuhuili/EAGLE-LLaMA3-Instruct-8B", None, "llama", None),
        ("mtp", "org/draft", _GEMMA4_MTP, "gemma4_mtp", None),
        # Only checkpoints declaring a speculator are checked.
        ("mtp", "yuhuili/EAGLE-LLaMA3-Instruct-8B", None, "llama", None),
        ("eagle", "eagle618/eagle-deepseek-v3-random", None, "deepseek_mtp", None),
        ("dspark", "org/draft", None, "deepseek_mtp", None),
    ],
)
def test_resolve_checkpoint_config_class(method, model, declared, model_type, expected):
    spec = _checkpoint_spec(method, model, declared, model_type)
    configured_cls = speculator_config_module.get_method_config_class(spec)

    resolved_cls = speculator_config_module._resolve_checkpoint_config_class(
        spec, configured_cls
    )

    assert resolved_cls.base_method == (expected or method)


@pytest.mark.parametrize(
    ("method", "model", "declared", "model_type", "match"),
    [
        ("draft_model", "org/draft", _DSPARK, "qwen3", "is a 'dspark'"),
        ("eagle", "org/draft", _DSPARK, "llama", "is a 'dspark'"),
        ("dflash", "org/draft", _GEMMA4_MTP, "gemma4_mtp", "is a 'mtp'"),
    ],
)
def test_resolve_checkpoint_config_class_rejects_mismatch(
    method, model, declared, model_type, match
):
    spec = _checkpoint_spec(method, model, declared, model_type)
    configured_cls = speculator_config_module.get_method_config_class(spec)

    with pytest.raises(ValueError, match=match):
        speculator_config_module._resolve_checkpoint_config_class(spec, configured_cls)


@pytest.mark.parametrize(
    ("method", "declared", "multi_module", "expected"),
    [
        ("dflash", None, False, "DFlashSpeculatorConfig"),
        ("dflash", _LILICORR, False, "LiLiCorrSpeculatorConfig"),
        # A declared config of another speculator than configured is ignored.
        ("eagle", _DSPARK, False, "EagleSpeculatorConfig"),
        ("mtp", _GEMMA4_MTP, False, "Gemma4MTPSpeculatorConfig"),
        ("mtp", None, True, "MultiModuleMTPSpeculatorConfig"),
    ],
)
def test_speculator_config_selection(method, declared, multi_module, expected):
    spec = _checkpoint_spec(method, "org/draft", declared)
    spec.use_multi_module_mtp = lambda: multi_module

    config_cls = speculator_config_module.get_speculator_config_class(spec)

    assert config_cls.__name__ == expected


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("MuseGlimmerAssistantModel", "DFlashSpeculatorConfig"),
        ("LiLiCorrDraftModel", "LiLiCorrSpeculatorConfig"),
        ("DFlashQwen3XPressModel", "XPressSpeculatorConfig"),
        ("MuseSparkDSparkModel", "DSparkSpeculatorConfig"),
        ("DFlash2DraftModel", "DFlash2SpeculatorConfig"),
        ("Qwen3OmniDSparkModel", "DSparkSpeculatorConfig"),
        ("DSparkMiniMaxDraftModel", "DSparkSpeculatorConfig"),
        ("Gemma4MTPModel", "Gemma4MTPSpeculatorConfig"),
        ("DeepSeekMTPModel", None),
    ],
)
def test_draft_models_declare_speculator(architecture, expected):
    model_info = ModelRegistry._try_inspect_model_cls(architecture)
    assert model_info is not None

    declared = model_info.speculator_config_class
    assert (declared and declared.rsplit(".", 1)[-1]) == expected
