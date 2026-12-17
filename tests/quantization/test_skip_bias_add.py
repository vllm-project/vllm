# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from compressed_tensors.quantization import preset_name_to_scheme

from tests.models.utils import check_logprobs_close
from vllm.config import ModelConfig
from vllm.model_executor.kernels.linear import (
    HummingNvFp4LinearKernel,
    MarlinFp8LinearKernel,
    MarlinLinearKernel,
    MarlinMxfp8LinearKernel,
    MarlinNvFp4LinearKernel,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.humming import (
    HummingConfig,
    HummingLinearMethod,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(80)),
    reason="requires CUDA SM80+ (BF16)",
)
requires_humming = pytest.mark.skipif(not has_humming(), reason="requires Humming")
CT = CompressedTensorsConfig


@pytest.mark.parametrize(
    "linear_backend,config_cls,preset,quant_format,kernel_cls",
    [
        pytest.param(
            "humming",
            CT,
            "NVFP4A16",
            "nvfp4-pack-quantized",
            HummingNvFp4LinearKernel,
            marks=requires_humming,
        ),
        pytest.param(
            "humming",
            HummingConfig,
            "W4A16",
            "pack-quantized",
            HummingLinearMethod,
            marks=requires_humming,
        ),
        ("marlin", CT, "W4A16", "pack-quantized", MarlinLinearKernel),
        ("marlin", CT, "NVFP4A16", "nvfp4-pack-quantized", MarlinNvFp4LinearKernel),
        ("marlin", CT, "MXFP8A16", "mxfp8-quantized", MarlinMxfp8LinearKernel),
        ("marlin", CT, "FP8_DYNAMIC", "float-quantized", MarlinFp8LinearKernel),
    ],
)
@torch.inference_mode()
def test_returns_loaded_bias(
    dist_init,
    default_vllm_config,
    linear_backend,
    config_cls,
    preset,
    quant_format,
    kernel_cls,
):
    """With `skip_bias_add`, the layer returns its bias for the caller to add.
    It must be the loaded bias, not the padded and permuted kernel bias."""
    torch.manual_seed(0)
    default_vllm_config.kernel_config.linear_backend = linear_backend
    default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
    scheme = preset_name_to_scheme(preset, targets=["Linear"])
    quant_config = config_cls.from_config(
        {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": scheme.model_dump()},
            "format": quant_format,
        }
    )
    n, k = 264, 256
    with torch.device("cuda"):
        fused, deferred = (
            ColumnParallelLinear(
                k,
                n,
                bias=True,
                skip_bias_add=skip_bias_add,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                disable_tp=True,
                prefix="proj",
            )
            for skip_bias_add in (False, True)
        )
        for name, param in fused.named_parameters():
            if "scale" in name:
                param.fill_(127 if param.dtype == torch.uint8 else 1.0)
            elif name == "weight_shape":
                param.copy_(torch.tensor([n, k]))
            elif param.is_floating_point():
                param.copy_(torch.randn(param.shape, dtype=torch.float32))
            else:
                param.random_(0, 127)
        deferred.load_state_dict(fused.state_dict())
        bias = deferred.bias.clone()
        for layer in (fused, deferred):
            layer.quant_method.process_weights_after_loading(layer)
        method = getattr(deferred, "scheme", deferred.quant_method)
        assert any(isinstance(v, kernel_cls) for v in (method, *vars(method).values()))
        x = torch.randn(8, k, dtype=torch.bfloat16)
        expected, no_bias = fused(x)
        actual, output_bias = deferred(x)
    assert no_bias is None
    torch.testing.assert_close(output_bias, bias, rtol=0, atol=0)
    torch.testing.assert_close(actual + output_bias, expected)


@requires_humming
def test_humming_falcon_matches_bf16(vllm_runner, example_prompts, monkeypatch):
    """Falcon-RW returns every linear bias to the model (`skip_bias_add`).
    Online Humming INT8 weights must stay close to BF16."""
    model = "tiiuae/falcon-rw-1b"
    monkeypatch.setenv("VLLM_HUMMING_ONLINE_QUANT_CONFIG", '{"dtype":"int8"}')
    outputs = {}
    for quantization in (None, "humming"):
        with vllm_runner(
            model,
            dtype="bfloat16",
            quantization=quantization,
            max_model_len=512,
            enforce_eager=True,
        ) as llm:
            outputs[quantization] = llm.generate_greedy_logprobs(
                example_prompts, max_tokens=16, num_logprobs=5
            )
    check_logprobs_close(
        outputs_0_lst=outputs[None],
        outputs_1_lst=outputs["humming"],
        name_0="bf16",
        name_1="humming",
    )
