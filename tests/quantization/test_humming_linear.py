# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from compressed_tensors.quantization import preset_name_to_scheme

from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.humming import HummingConfig
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming


@pytest.mark.skipif(
    not (current_platform.has_device_capability(80) and has_humming()),
    reason="requires Humming and CUDA SM80+ (BF16)",
)
@pytest.mark.parametrize(
    "config_cls,preset,quant_format",
    [
        (CompressedTensorsConfig, "NVFP4A16", "nvfp4-pack-quantized"),
        (CompressedTensorsConfig, "W4A16", "pack-quantized"),
        (CompressedTensorsConfig, "MXFP4A16", "mxfp4-pack-quantized"),
        (HummingConfig, "W4A16", "pack-quantized"),
        (HummingConfig, "MXFP4A16", "mxfp4-pack-quantized"),
    ],
)
@torch.inference_mode()
def test_output_width_not_multiple_of_8(
    dist_init, default_vllm_config, config_cls, preset, quant_format
):
    """Humming stores outputs in vectors of 8, so a 500-wide layer pads its
    channels: it must give the first 500 outputs of the 512-wide layer."""
    default_vllm_config.kernel_config.linear_backend = "humming"
    scheme = preset_name_to_scheme(preset, targets=["Linear"])
    quant_config = config_cls.from_config(
        {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": scheme.model_dump()},
            "format": quant_format,
        }
    )
    with torch.device("cuda"):
        full, cut = (
            ColumnParallelLinear(
                256,
                n,
                bias=True,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                disable_tp=True,
                prefix="proj",
            )
            for n in (512, 500)
        )
        for name, param in full.named_parameters():
            if "scale" in name:
                param.fill_(127 if param.dtype == torch.uint8 else 1.0)
            elif name == "weight_shape":
                param.copy_(torch.tensor([512, 256]))
            elif param.is_floating_point():
                param.copy_(torch.randn(param.shape, dtype=torch.float32))
            else:
                param.random_(0, 127)
        for name, param in cut.named_parameters():
            if name == "weight_shape":
                param.copy_(torch.tensor([500, 256]))
            else:
                param.copy_(full.get_parameter(name)[tuple(map(slice, param.shape))])
        for layer in (full, cut):
            layer.quant_method.process_weights_after_loading(layer)
        method = getattr(cut, "scheme", cut.quant_method)
        assert "Humming" in type(getattr(method, "kernel", method)).__name__
        x = torch.randn(8, 256, dtype=torch.bfloat16)
        expected, _ = full(x)
        actual, _ = cut(x)
    assert expected.abs().amax() > 0
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected[:, :500], rtol=0, atol=0)
