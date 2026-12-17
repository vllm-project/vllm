# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared-expert add folds into the latent up-projection's GEMM epilogue.

MoERunner hands the shared expert output to KimiRoutedOutputTransform as
`residual` only when the transform sets `accumulates_residual`; a missing
or wrong flag silently re-introduces the separate add, so the flag and the
folded arithmetic are pinned against the unfolded reference.
"""

import torch
import torch.nn.functional as F

from vllm.config import ModelConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.models.kimi_k3.nvidia.model import KimiRoutedOutputTransform
from vllm.platforms import current_platform

LATENT_SIZE = 512
HIDDEN_SIZE = 1024
EPS = 1e-5


def _transform() -> KimiRoutedOutputTransform:
    device = torch.device(current_platform.device_type)
    norm = RMSNorm(LATENT_SIZE, eps=EPS).to(device=device, dtype=torch.bfloat16)
    up_proj = ReplicatedLinear(
        LATENT_SIZE,
        HIDDEN_SIZE,
        bias=False,
        params_dtype=torch.bfloat16,
        prefix="routed_expert_up_proj",
    ).to(device=device)
    torch.manual_seed(0)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn_like(norm.weight))
        up_proj.weight.copy_(torch.randn_like(up_proj.weight) * LATENT_SIZE**-0.5)
    return KimiRoutedOutputTransform(norm, up_proj)


def test_unquantized_up_projection_accumulates_residual(default_vllm_config, dist_init):
    """The unquantized up-projection takes the shared output in its epilogue."""
    assert _transform().accumulates_residual


def test_quantized_up_projection_keeps_the_separate_add(default_vllm_config, dist_init):
    """A quantized up-projection cannot take the epilogue add, so the runner
    keeps its separate shared+routed add for quantized latent projections."""
    default_vllm_config.model_config = ModelConfig(
        model="facebook/opt-125m", dtype="bfloat16"
    )
    device = torch.device(current_platform.device_type)
    norm = RMSNorm(LATENT_SIZE, eps=EPS).to(device=device, dtype=torch.bfloat16)
    up_proj = ReplicatedLinear(
        LATENT_SIZE,
        HIDDEN_SIZE,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=Fp8Config(),
        prefix="routed_expert_up_proj",
    ).to(device=device)
    assert not KimiRoutedOutputTransform(norm, up_proj).accumulates_residual


def test_residual_folds_into_the_up_projection(default_vllm_config, dist_init):
    """Folding the shared output into the GEMM equals adding it afterwards."""
    device = torch.device(current_platform.device_type)
    transform = _transform()
    torch.manual_seed(1)
    latent = 0.1 * torch.randn(8, LATENT_SIZE, device=device, dtype=torch.bfloat16)
    shared = 0.1 * torch.randn(8, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)

    unfolded = F.linear(transform.norm(latent), transform.up_proj.weight) + shared
    folded = transform(latent, residual=shared.clone())

    # One vs two bf16 roundings of the same fp32 GEMM accumulator: the delta
    # is bounded by ulps of the output scale, like any GEMM reorder.
    ulp = torch.finfo(torch.bfloat16).eps * unfolded.abs().max().item()
    torch.testing.assert_close(folded, unfolded, atol=2 * ulp, rtol=1e-2)
