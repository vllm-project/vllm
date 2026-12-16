# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib

import pytest
from transformers import Qwen3_5Config, Qwen3_5TextConfig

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


def test_clef_flash_uses_checkpoint_ssm_dtype(tmp_path):
    (tmp_path / "joint_head_config.json").write_text("{}")
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={"mamba_ssm_dtype": "bfloat16"},
    ).save_pretrained(tmp_path)

    config = EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True
    ).create_engine_config()
    assert config.cache_config.mamba_ssm_cache_dtype == "bfloat16"


@pytest.mark.parametrize(
    "config_cls,architecture",
    [
        (Qwen3_5TextConfig, "Qwen3_5TextModel"),
        (Qwen3_5TextConfig, "Qwen3_5TextForSequenceClassification"),
        (Qwen3_5Config, "Qwen3_5Model"),
        (Qwen3_5Config, "Qwen3_5ForSequenceClassification"),
    ],
)
def test_qwen3_5_pooling_architectures_resolve_to_native(
    tmp_path, config_cls, architecture
):
    """Classification/embedding checkpoints must resolve to the native Qwen3.5
    model instead of the Transformers fallback, which cannot run its
    linear-attention layers."""
    from vllm.config import ModelConfig
    from vllm.model_executor.models.registry import ModelRegistry

    config = config_cls(architectures=[architecture])
    config.save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", skip_tokenizer_init=True
    )

    model_info, _ = ModelRegistry.inspect_model_cls(architecture, model_config)
    assert model_info.architecture == "Qwen3_5ForCausalLM"


@pytest.mark.parametrize(
    "model_module",
    [
        "vllm.models.qwen3_5.nvidia.model",
        "vllm.models.qwen3_5.xpu.model",
        "vllm.models.qwen3_5.amd.model",
        "vllm.model_executor.models.qwen3_5",
    ],
)
def test_qwen3_5_text_mapper_accepts_vl_checkpoint_layout(model_module):
    """Text-only Qwen3.5 checkpoints may carry the VL `language_model.`/
    `visual.` layout; the mapper must unwrap the language model and drop the
    unused vision tower instead of tripping AutoWeightsLoader."""
    mapper = importlib.import_module(model_module).Qwen3_5ForCausalLM.hf_to_vllm_mapper

    assert (
        mapper.map_name("model.language_model.layers.0.mlp.up_proj.weight")
        == "model.layers.0.mlp.up_proj.weight"
    )
    assert (
        mapper.map_name("language_model.layers.0.mlp.up_proj.weight")
        == "model.layers.0.mlp.up_proj.weight"
    )
    assert mapper.map_name("model.visual.patch_embed.proj.weight") is None
    assert mapper.map_name("visual.patch_embed.proj.weight") is None
    assert (
        mapper.map_name("model.layers.0.mlp.up_proj.weight")
        == "model.layers.0.mlp.up_proj.weight"
    )
    assert mapper.map_name("mtp.fc.weight") is None
