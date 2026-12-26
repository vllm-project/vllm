# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The indexer's one-GEMM projection (`wk`, `weights_proj`, kpool gate) against
the three separate GEMMs it replaces."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

HIDDEN, DIM, HEADS = 4096, 128, 32

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires a GPU"
)


@pytest.mark.parametrize("tokens", [1, 7, 64, 513])
def test_fused_projection_matches_separate_gemms(
    default_vllm_config, dist_init, tokens
):
    from vllm.model_executor.layers.layernorm import LayerNorm
    from vllm.models.glm5next.common.attention import Glm5NextIndexerWkWeightsLinear

    torch.manual_seed(tokens)
    with torch.device("cuda"):
        proj = Glm5NextIndexerWkWeightsLinear(
            HIDDEN, [DIM, HEADS], bias=False, disable_tp=True,
            params_dtype=torch.bfloat16,
        )  # fmt: skip
        proj.weight.copy_(torch.randn_like(proj.weight) * 0.02)
        kpool_gate = (torch.randn(DIM, HIDDEN) * 0.02).bfloat16()
        proj.fuse_kpool_gate(kpool_gate)
        norm = LayerNorm(DIM, eps=1e-6, dtype=torch.float32)
        norm.weight.data.copy_(1 + 0.1 * torch.randn(DIM))
        norm.bias.data.copy_(0.1 * torch.randn(DIM))
        norm_w, norm_b = norm.weight.data, norm.bias.data
        x = torch.randn(tokens, HIDDEN).bfloat16()

    k, weights, gate_score = proj(x)
    assert weights.dtype == torch.float32
    k, gate_score = norm(k.to(torch.bfloat16)), gate_score.to(torch.bfloat16)
    assert k.dtype == gate_score.dtype == torch.bfloat16

    # The separate GEMMs: BF16 k and gate score, FP32 head gate.
    wk, wp = proj.weight[:DIM], proj.weight[DIM:]
    k_ref = F.layer_norm(F.linear(x, wk).float(), (DIM,), norm_w, norm_b, 1e-6)
    weights_ref = torch.mm(x.float(), wp.float().t())
    gate_ref = F.linear(x, kpool_gate)
    exact = x.double() @ torch.cat([wk, wp, kpool_gate]).double().t()

    # The head gate stays FP32: both paths are within FP32 rounding of exact.
    torch.testing.assert_close(weights, exact[:, DIM : DIM + HEADS].float())
    torch.testing.assert_close(weights_ref, exact[:, DIM : DIM + HEADS].float())
    # BF16 outputs only differ where summation order flips a rounding.
    torch.testing.assert_close(gate_score, gate_ref, atol=2**-8, rtol=2**-7)
    torch.testing.assert_close(k, k_ref.bfloat16(), atol=2**-6, rtol=2**-7)


def test_loader_post_load_pass_accepts_projection(default_vllm_config, dist_init):
    """The loader's per-module post-load pass runs on the projection without error."""
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.glm5next.common.attention import Glm5NextIndexerWkWeightsLinear

    with torch.device("cuda"):
        proj = Glm5NextIndexerWkWeightsLinear(
            HIDDEN, [DIM, HEADS], bias=False, disable_tp=True,
            params_dtype=torch.bfloat16,
        )  # fmt: skip
    finalize_model_weights(torch.nn.Sequential(proj))
