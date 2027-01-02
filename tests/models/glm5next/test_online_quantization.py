# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash checkpoints name their BF16 layers under `model.layers.N`; the
quant config must still match them under vLLM's module names."""

import sys
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.config.model import ModelConfig
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.glm_ocr import GlmOcrForConditionalGeneration
from vllm.model_executor.models.glm_ocr_mtp import GlmOcrMTP
from vllm.models.glm5next.common.model import (
    Glm5NextForCausalLM,
    Glm5NextForConditionalGeneration,
)
from vllm.models.glm5next.common.mtp import Glm5NextMTP

KDA = "language_model.model.layers.0.self_attn"
# As in zai-org/GLM-5.3-Flash's config.json.
NOT_CONVERTED = [
    f"model.layers.0.self_attn.{name}"
    for name in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")
    + ("o_proj",)
]


@pytest.mark.parametrize(
    ("prefix", "online", "method_cls"),
    [
        (f"{KDA}.o_proj", False, UnquantizedLinearMethod),
        (f"{KDA}.in_proj_qkvbfg_a", False, UnquantizedLinearMethod),
        (f"{KDA}.o_proj", True, Mxfp8OnlineLinearMethod),
        (
            "language_model.model.layers.3.mlp.shared_experts.down_proj",
            False,
            Fp8LinearMethod,
        ),
    ],
    ids=["o_proj", "fused-in_proj", "o_proj+online", "shared-expert"],
)
def test_fp8_checkpoint_keeps_kda_projections_bf16(
    default_vllm_config, dist_init, prefix, online, method_cls
):
    default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
    quant_config = Fp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": NOT_CONVERTED,
        }
    )
    if online:
        quant_config.online_quantization_config = OnlineQuantizationConfig(
            QuantizationConfigArgs(targets={f"re:.*{prefix}": "mxfp8"})
        )
    configure_quant_config(quant_config, Glm5NextForConditionalGeneration)

    layer = ColumnParallelLinear(
        input_size=256,
        output_size=256,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix=prefix,
        disable_tp=True,
    )

    assert type(layer.quant_method) is method_cls
    # Online quantization starts from the BF16 weight, not from an FP8 checkpoint.
    assert getattr(layer.quant_method, "requantization_source", None) is None


def _mtp_model_prefix(mtp_cls, multimodal: bool) -> str:
    """The prefix `mtp_cls` builds its draft layers under."""
    text_config = Mock()
    vllm_config = Mock()
    vllm_config.model_config.hf_text_config = text_config
    vllm_config.model_config.hf_config = (
        Mock(text_config=text_config) if multimodal else text_config
    )
    module = sys.modules[mtp_cls.__module__]
    predictor = {
        Glm5NextMTP: "Glm5NextMultiTokenPredictor",
        GlmOcrMTP: "GlmOcrMultiTokenPredictor",
    }[mtp_cls]
    with (
        patch.object(module, predictor) as mock_predictor,
        patch.object(Glm5NextMTP, "set_moe_parameters"),
        patch.object(
            sys.modules[Glm5NextMTP.__module__], "get_fused_shared_expert_layers"
        ),
    ):
        mock_predictor.return_value.layers = {}
        mtp_cls(vllm_config=vllm_config)
    return mock_predictor.call_args.kwargs["prefix"]


@pytest.mark.parametrize(
    ("target_cls", "mtp_cls", "layer_name"),
    [
        (
            Glm5NextForConditionalGeneration,
            Glm5NextMTP,
            "model.language_model.layers.45",
        ),
        (Glm5NextForConditionalGeneration, Glm5NextMTP, "model.layers.45"),
        (Glm5NextForCausalLM, Glm5NextMTP, "model.layers.45"),
        (GlmOcrForConditionalGeneration, GlmOcrMTP, "model.language_model.layers.16"),
    ],
    ids=["glm5next", "glm5next-text-names", "glm5next-text-only", "glm-ocr"],
)
def test_checkpoint_keeps_mtp_layer_bf16(
    default_vllm_config, dist_init, target_cls, mtp_cls, layer_name
):
    """The MTP draft shares the target's quant config, so the checkpoint's names
    for the MTP layer must match the draft's after the target's mapping."""
    default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
    quant_config = ModelOptNvFp4Config.from_config(
        {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": [f"{layer_name}*"],
        }
    )
    configure_quant_config(quant_config, target_cls)
    configure_quant_config(quant_config, mtp_cls)

    prefix = _mtp_model_prefix(mtp_cls, target_cls is not Glm5NextForCausalLM)
    layer_idx = layer_name.rsplit(".", 1)[-1]
    layer = ColumnParallelLinear(
        input_size=256,
        output_size=256,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix=f"{prefix}.layers.{layer_idx}.mlp.shared_experts.down_proj",
        disable_tp=True,
    )

    assert type(layer.quant_method) is UnquantizedLinearMethod
