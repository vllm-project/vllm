# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the dense Hopper path with the original GLM projections and clamp."""

import pytest
import torch
from transformers import Glm5NextConfig

from vllm.config import ModelConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.models.glm5next.common.model import Glm5NextMLP
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported, per_block_cast_to_fp8
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability(90)
    or not is_deep_gemm_supported(),
    reason="Requires Hopper with DeepGEMM",
)


@pytest.mark.parametrize(
    "tokens,width,limit,cuda_activation,fused",
    [
        (512, 12288, 10.0, False, True),
        (1024, 6144, 10.0, True, True),
        (2049, 3072, 10.0, False, True),  # padded scale stride and partial M tile
        (4096, 1536, 10.0, False, True),
        (6144, 1536, 10.0, True, False),  # faster standalone CUDA activation
        (8192, 1536, 10.0, True, True),
        (128, 12288, 10.0, True, False),
        (2048, 2048, 10.0, False, False),  # shared expert
        (2048, 3072, 7.0, False, False),
    ],
)
@torch.inference_mode()
def test_dense_gate_up(
    default_vllm_config,
    dist_init,
    tmp_path,
    tokens,
    width,
    limit,
    cuda_activation,
    fused,
):
    torch.manual_seed(42)
    Glm5NextConfig(architectures=["Glm5NextForConditionalGeneration"]).save_pretrained(
        tmp_path
    )
    default_vllm_config.model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=8192,
    )
    if cuda_activation:
        default_vllm_config.compilation_config.custom_ops = ["all"]
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        mlp = Glm5NextMLP(
            4096,
            width,
            "silu",
            quant_config=Fp8Config(weight_block_size=[128, 128]),
            swiglu_limit=limit,
        )
        for proj in (mlp.gate_up_proj, mlp.down_proj):
            # Exercise both the clamped and unclamped parts of SwiGLU.
            w, scale = per_block_cast_to_fp8(torch.randn(proj.weight.shape) * 0.125)
            proj.weight.copy_(w)
            proj.weight_scale_inv.copy_(scale)
            proj.quant_method.process_weights_after_loading(proj)
        x = torch.randn(tokens, 4096)

    gate_up, _ = mlp.gate_up_proj(x)
    expected, _ = mlp.down_proj(mlp.act_fn(gate_up))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
        actual = mlp(x)
    ops = {e.key for e in p.key_averages()}
    assert ("_C::sm90_fp8_gate_up" in ops) == fused
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
