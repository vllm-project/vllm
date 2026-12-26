# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's post-attention norm also quantizes the FP8 MoE input, bit for bit as the
separate `per_token_group_quant_fp8` launch it replaces."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")

HIDDEN = 2048


def _rand(g, *shape, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)


# Batches within the low-row experts' limit (24 rows by default) get FP8 rows
@pytest.mark.parametrize("num_tokens,max_rows", [(1, 24), (24, 24), (25, 24)])
def test_norm_quantizes_like_per_token_group_quant(num_tokens, max_rows):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )
    from vllm.models.zaya.nvidia import norm as zaya

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    f32 = torch.float32
    h, res = _rand(g, num_tokens, HIDDEN), _rand(g, num_tokens, HIDDEN, dtype=f32)
    # Bias and scale of hidden_states, then of the residual
    b, s, res_b, res_s = (1 + _rand(g, HIDDEN, scale=0.1, dtype=f32) for _ in range(4))
    args = (h, res, b, s, res_b, res_s)
    # Group maxima over many binades
    weight = 2.0 ** torch.randint(-30, 30, (HIDDEN,), generator=g, device="cuda")
    weight = (weight * (1 + _rand(g, HIDDEN, scale=0.1, dtype=f32))).bfloat16()
    out, res_out, q, scale = zaya._zaya_scaled_residual_rms_norm_fp8(
        *args, weight, 1e-6, max_rows
    )
    ref_out, ref_res = zaya._zaya_scaled_residual_rms_norm(*args, weight, 1e-6)
    ref_q, ref_scale = per_token_group_quant_fp8(ref_out, 128)
    assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))
    assert torch.equal(res_out.view(torch.int32), ref_res.view(torch.int32))
    if num_tokens > max_rows:
        return  # not quantized: the MoE quantizes the batch itself
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(scale.view(torch.int32), ref_scale.view(torch.int32))


@pytest.mark.parametrize("num_tokens,fp8_rows", [(1, 24), (24, 24), (25, 24)])
def test_router_fold_post_norm_quantizes_like_the_plain_norm(num_tokens, fp8_rows):
    """The folded post-attention norm writes the same FP8 rows, and its other
    outputs do not change when it does."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )
    from vllm.models.zaya.nvidia import router_fold as zaya

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    f32, rank = torch.float32, 256
    h = _rand(g, num_tokens, HIDDEN + 2 * rank)  # o_proj with its folded columns
    res = _rand(g, num_tokens, HIDDEN, dtype=f32)
    params = [1 + _rand(g, HIDDEN, scale=0.1, dtype=f32) for _ in range(4)]
    params.append(1 + _rand(g, HIDDEN, scale=0.1))
    fold = (
        _rand(g, num_tokens, 2 * rank),
        1 + _rand(g, num_tokens, scale=0.1, dtype=f32),
        _rand(g, rank, dtype=f32),
        _rand(g, rank, HIDDEN),
        _rand(g, rank),
    )
    out, res_out, hidden, q, scale = zaya._zaya_router_fold_post_norm(
        h, res, params, 1e-6, *fold, fp8_rows
    )
    ref = zaya._zaya_router_fold_post_norm(h, res, params, 1e-6, *fold, 0)
    assert ref[3].numel() == 0 and ref[4].numel() == 0
    assert torch.equal(out.view(torch.int16), ref[0].view(torch.int16))
    assert torch.equal(res_out.view(torch.int32), ref[1].view(torch.int32))
    assert torch.equal(hidden.view(torch.int16), ref[2].view(torch.int16))
    if num_tokens > fp8_rows:
        return
    ref_q, ref_scale = per_token_group_quant_fp8(out, 128)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(scale.view(torch.int32), ref_scale.view(torch.int32))
