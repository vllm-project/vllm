# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.models.deepencoder import deepencoder_rel_pos_attention
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="The DeepEncoder rel-pos attention kernel requires CUDA or ROCm.",
)

HEADS = 12
HEAD_DIM = 64


def _sdpa(q, k, v, rel_h, rel_w, dtype):
    # The bias is summed in the input dtype, as in the non-Triton path.
    batch, heads, tokens, _ = q.shape
    bias = (rel_h[..., :, None] + rel_w[..., None, :]).reshape(
        batch, heads, tokens, tokens
    )
    q, k, v, bias = (t.to(dtype) for t in (q, k, v, bias))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias_scale", [1, 4])
@pytest.mark.parametrize(
    "batch,height,width",
    # 1024 global view, 640 and 768 crops, and partial tiles.
    [(1, 64, 64), (2, 40, 40), (6, 48, 48), (3, 10, 13), (1, 5, 7)],
)
def test_as_accurate_as_sdpa(
    dtype: torch.dtype, bias_scale: int, batch: int, height: int, width: int
):
    torch.manual_seed(0)
    tokens = height * width
    shape = (batch, HEADS, tokens, HEAD_DIM)
    q, k, v = (torch.randn(shape, dtype=dtype, device="cuda") for _ in range(3))
    rel_h = bias_scale * torch.randn(
        batch, HEADS, tokens, height, dtype=dtype, device="cuda"
    )
    rel_w = bias_scale * torch.randn(
        batch, HEADS, tokens, width, dtype=dtype, device="cuda"
    )

    out = deepencoder_rel_pos_attention(q, k, v, rel_h, rel_w, width, HEAD_DIM**-0.5)

    expected = _sdpa(q, k, v, rel_h, rel_w, torch.float32)
    sdpa = _sdpa(q, k, v, rel_h, rel_w, dtype)
    error = (out - expected).abs().max().item()
    sdpa_error = (sdpa - expected).abs().max().item()
    assert error <= 2 * sdpa_error, (error, sdpa_error)
