# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.quant_utils import FP8_DTYPE, ref_dynamic_per_token_quant
from vllm.kernels.triton.vit_quant_fusion import (
    fused_add_layer_norm_fp8_token_quant,
    fused_vision_qkv_rope,
    gelu_tanh_fp8_token_quant,
)
from vllm.utils.torch_utils import set_random_seed

CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.accelerator.device_count() == 1 else 2)
]
HIDDEN_SIZES = [1024, 3072]
NUM_TOKENS = [1, 7]
SEEDS = [0]


def _fp8_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max ULP distance between two float8_e4m3fn tensors.

    The format is sign-magnitude, so negative encodings are mapped to negated
    magnitudes to get integers that are monotonic in value.
    """
    a_bits = a.view(torch.uint8).to(torch.int32)
    b_bits = b.view(torch.uint8).to(torch.int32)
    a_ord = torch.where(a_bits >= 0x80, 0x80 - a_bits, a_bits)
    b_ord = torch.where(b_bits >= 0x80, 0x80 - b_bits, b_bits)
    return (a_ord - b_ord).abs().max().item()


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_fused_add_layer_norm_fp8_token_quant(
    num_tokens: int, hidden_size: int, seed: int
) -> None:
    set_random_seed(seed)
    device = CUDA_DEVICES[0]
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=device) + 1.0
    bias = torch.randn(hidden_size, dtype=torch.bfloat16, device=device)
    eps = 1e-6

    q, scale, res_out = fused_add_layer_norm_fp8_token_quant(
        x, residual, weight, bias, eps
    )

    # Reference: eager residual add -> LayerNorm (fp32 reduction, bf16 output)
    # -> dynamic per-token FP8 quant.
    ref_res = (x.float() + residual.float()).to(torch.bfloat16)
    ref_norm = F.layer_norm(
        ref_res.float(), (hidden_size,), weight.float(), bias.float(), eps
    ).to(torch.bfloat16)
    ref_q, ref_scale = ref_dynamic_per_token_quant(ref_norm, FP8_DTYPE)

    assert q.dtype == torch.float8_e4m3fn
    assert scale.shape == (num_tokens, 1)
    torch.testing.assert_close(res_out, ref_res, atol=0, rtol=0)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-5, atol=1e-8)
    # Reduction order differs from the reference kernel at a few boundaries,
    # so allow a single FP8 ULP.
    assert _fp8_ulp_diff(q, ref_q) <= 1


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_gelu_tanh_fp8_token_quant(
    num_tokens: int, hidden_size: int, seed: int
) -> None:
    set_random_seed(seed)
    device = CUDA_DEVICES[0]
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device) * 2.0

    q, scale = gelu_tanh_fp8_token_quant(x)

    ref_act = F.gelu(x, approximate="tanh")
    ref_q, ref_scale = ref_dynamic_per_token_quant(ref_act, FP8_DTYPE)

    assert q.dtype == torch.float8_e4m3fn
    assert scale.shape == (num_tokens, 1)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-5, atol=1e-8)
    # The lookup table is exact for bf16 GELU(tanh); the reciprocal multiply
    # in the quant path may differ by one FP8 ULP on rare elements.
    assert _fp8_ulp_diff(q, ref_q) <= 1


@pytest.mark.parametrize(
    ("seq_len", "num_heads", "head_dim"),
    [
        (128, 8, 72),
        (64, 16, 64),
    ],
)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_fused_vision_qkv_rope(
    seq_len: int, num_heads: int, head_dim: int, seed: int
) -> None:
    set_random_seed(seed)
    device = CUDA_DEVICES[0]
    hidden = num_heads * head_dim
    x = torch.randn(seq_len, 1, 3 * hidden, dtype=torch.bfloat16, device=device)
    half = head_dim // 2
    angles = torch.randn(seq_len, half, dtype=torch.float32, device=device)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)

    q, k = fused_vision_qkv_rope(x, cos, sin, num_heads)

    # Reference: split q/k/v, make q/k contiguous, then apply NeoX-style RoPE.
    qkv = x.view(seq_len, 3, num_heads, head_dim).permute(1, 0, 2, 3)

    def _rope_ref(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.float().chunk(2, dim=-1)
        c = cos.float().unsqueeze(1)
        s = sin.float().unsqueeze(1)
        out = torch.cat((t1 * c - t2 * s, t1 * s + t2 * c), dim=-1)
        return out.to(torch.bfloat16).unsqueeze(0)

    ref_q = _rope_ref(qkv[0])
    ref_k = _rope_ref(qkv[1])

    assert q.shape == ref_q.shape
    assert k.shape == ref_k.shape
    torch.testing.assert_close(q, ref_q, atol=0, rtol=0)
    torch.testing.assert_close(k, ref_k, atol=0, rtol=0)
