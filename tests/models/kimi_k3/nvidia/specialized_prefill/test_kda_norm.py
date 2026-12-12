# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ops/kda_norm.py (the KDA output gate norm of the `sm107_specialized` prefill
backend): bitwise FLA's `rms_norm_gated` (sigmoid, D = 128, in place) for every
TILES variant, with dense and row-strided (projection-view) gates."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA Triton kernels"
)


@pytest.mark.parametrize("tokens", [1, 2, 17, 1024, 16384])
@pytest.mark.parametrize("heads", [4, 12])
@pytest.mark.parametrize("gate_stride_pad", [0, 136])
def test_rmsnorm_gated_matches_fla(tokens, heads, gate_stride_pad):
    from vllm.models.kimi_k3.nvidia.ops import kda_norm
    from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated

    D = 128
    g = torch.Generator(device="cuda").manual_seed(tokens * 31 + heads)
    x = torch.randn(tokens, heads, D, generator=g, device="cuda") * 3
    x[0, 0, :4] = torch.tensor([0.0, -0.0, 3e4, -3e4])
    x = x.to(torch.bfloat16)
    proj = torch.randn(
        tokens, heads * D + gate_stride_pad, generator=g, device="cuda"
    ).to(torch.bfloat16)
    gate = proj[:, : heads * D].view(tokens, heads, D)
    w = (torch.rand(D, generator=g, device="cuda") + 0.5).to(torch.bfloat16)
    ref = x.clone()
    ref = rms_norm_gated(ref, gate, w, None, "sigmoid", eps=1e-6)
    ours = x.clone()
    kda_norm.rmsnorm_gated_(ours, gate, w, 1e-6)
    assert torch.equal(ours.view(torch.int16), ref.view(torch.int16))
