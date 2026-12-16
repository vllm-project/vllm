# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import json

import pytest
from transformers import Qwen3_5Config

from vllm.config.compilation import CompilationConfig, CompilationMode
from vllm.config.vllm import default_breakable_cudagraph_architectures
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform


def test_qwen3_5_models_use_platform_specific_implementation():
    from vllm.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MTP

    # NVIDIA, XPU and ROCm variants drop torch.compile; other platforms
    # keep the previous torch.compile implementation in
    # vllm/model_executor/models/qwen3_5{,_mtp}.py.
    if current_platform.is_cuda():
        model_module = "vllm.models.qwen3_5.nvidia.model"
        mtp_module = "vllm.models.qwen3_5.nvidia.mtp"
    elif current_platform.is_xpu():
        model_module = "vllm.models.qwen3_5.xpu.model"
        mtp_module = "vllm.models.qwen3_5.xpu.mtp"
    elif current_platform.is_rocm():
        model_module = "vllm.models.qwen3_5.amd.model"
        mtp_module = "vllm.models.qwen3_5.amd.mtp"
    else:
        model_module = "vllm.model_executor.models.qwen3_5"
        mtp_module = "vllm.model_executor.models.qwen3_5_mtp"
    assert Qwen3_5ForCausalLM.__module__ == model_module
    assert Qwen3_5MTP.__module__ == mtp_module


@pytest.mark.parametrize("platform", ["nvidia", "xpu", "amd"])
def test_qwen3_5_platform_models_do_not_use_torch_compile_wrapper(platform: str):
    # Import the platform modules directly so the assertion is independent of
    # the platform this test runs on.
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    model_module = importlib.import_module(f"vllm.models.qwen3_5.{platform}.model")
    mtp_module = importlib.import_module(f"vllm.models.qwen3_5.{platform}.mtp")

    assert not issubclass(model_module.Qwen3_5Model, TorchCompileWithNoGuardsWrapper)
    assert not issubclass(
        mtp_module.Qwen3_5MultiTokenPredictor, TorchCompileWithNoGuardsWrapper
    )
    assert not issubclass(mtp_module.Qwen3_5MTP, TorchCompileWithNoGuardsWrapper)


def test_qwen3_5_legacy_models_keep_torch_compile_wrapper():
    # The legacy implementation in vllm/model_executor/models/ serves the
    # other platforms; it must keep the torch.compile wrapper.
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
    from vllm.model_executor.models import qwen3_5 as model_module
    from vllm.model_executor.models import qwen3_5_mtp as mtp_module

    assert issubclass(model_module.Qwen3_5Model, TorchCompileWithNoGuardsWrapper)
    assert issubclass(
        mtp_module.Qwen3_5MultiTokenPredictor, TorchCompileWithNoGuardsWrapper
    )
    assert issubclass(mtp_module.Qwen3_5MTP, TorchCompileWithNoGuardsWrapper)


def _make_clef_flash_vllm_config(tmp_path, **text_config):
    (tmp_path / "joint_head_config.json").write_text(
        json.dumps(
            {
                "hidden_size": 4096,
                "width": 1024,
                "routing_layers": 2,
                "layers": 4,
                "heads": 16,
                "feedforward": 4096,
            }
        )
    )
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=text_config,
    ).save_pretrained(tmp_path)
    return EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True
    ).create_engine_config()


def test_clef_flash_applies_qwen3_5_mamba_ssm_dtype(tmp_path):
    config = _make_clef_flash_vllm_config(tmp_path, mamba_ssm_dtype="float32")
    assert config.model_config.architecture == "ClefFlashForJointSchema"
    assert config.model_config.runner_type == "pooling"
    assert config.model_config.is_hybrid
    assert config.cache_config.mamba_ssm_cache_dtype == "float32"


@pytest.mark.parametrize("platform_check", ["is_cuda", "is_rocm", "is_xpu"])
def test_clef_flash_uses_breakable_cudagraph_by_default(
    tmp_path, monkeypatch, platform_check
):
    config = _make_clef_flash_vllm_config(tmp_path)
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    for name in ("is_cuda", "is_rocm", "is_xpu"):
        monkeypatch.setattr(current_platform, name, lambda n=name: n == platform_check)
    default_breakable_cudagraph_architectures.cache_clear()
    config.compilation_config = CompilationConfig()
    try:
        assert config._maybe_enable_breakable_cudagraph() is True
        assert config.compilation_config.use_breakable_cudagraph is True
        assert config.compilation_config.mode == CompilationMode.NONE
    finally:
        default_breakable_cudagraph_architectures.cache_clear()
