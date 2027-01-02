# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib

import pytest
from transformers import Qwen3_5Config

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
    "module",
    [
        "vllm.model_executor.models.qwen3_5",
        "vllm.models.qwen3_5.nvidia.model",
        "vllm.models.qwen3_5.xpu.model",
        "vllm.models.qwen3_5.amd.model",
    ],
)
def test_qwen3_5_text_only_mapper_accepts_vl_checkpoint(module: str):
    mapper = importlib.import_module(module).Qwen3_5ForCausalLM.hf_to_vllm_mapper

    assert mapper.apply_list(
        [
            "model.language_model.layers.0.mlp.up_proj.weight",
            "model.visual.patch_embed.proj.weight",
            # Bare `Qwen3_5Model`
            "language_model.embed_tokens.weight",
            "visual.merger.linear_fc1.weight",
            "score.weight",
        ]
    ) == [
        "model.layers.0.mlp.up_proj.weight",
        "model.embed_tokens.weight",
        "score.weight",
    ]


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({}, None),
        ({"mamba_ssm_cache_dtype": "float32", "mamba_cache_dtype": "bfloat16"}, None),
        ({"mamba_ssm_cache_dtype": "bfloat16"}, "--mamba-ssm-cache-dtype"),
        ({"mamba_cache_dtype": "float32"}, "--mamba-cache-dtype"),
    ],
)
def test_qwen35_gdn2_cache_contract(tmp_path, overrides, error):
    """The planner must match GDN-2's model-dtype convolution and FP32 state."""
    import torch

    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM
    from vllm.transformers_utils.configs.qwen35_gdn2 import Qwen35GDN2Config

    Qwen35GDN2Config(
        architectures=["Qwen35GDN2ForConditionalGeneration"],
        text_config={"mamba_ssm_dtype": "bfloat16"},
    ).save_pretrained(tmp_path)
    args = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        **overrides,
    )
    if error:
        with pytest.raises(ValueError, match=error):
            args.create_engine_config()
        return
    config = args.create_engine_config()
    assert config.model_config.multimodal_config is None
    assert Qwen3_5ForCausalLM.get_mamba_state_dtype_from_config(config) == (
        torch.bfloat16,
        torch.float32,
    )
