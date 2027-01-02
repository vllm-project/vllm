# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.rotary_embedding import (
    MRotaryEmbedding,
    RotaryEmbedding,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

# Qwen3.6 TP=1 attention geometry.
HEAD_DIM = 256
ROTARY_DIM = 64
RMS_NORM_EPS = 1e-6
MAX_POSITION_EMBEDDINGS = 262144
ROPE_THETA = 10000000.0
DTYPE = torch.bfloat16
SEED = 13
MROPE_SECTION = (11, 11, 10)
ROPE_CASES = [
    pytest.param(24, 4, None, id="rope"),
    pytest.param(16, 2, MROPE_SECTION, id="interleaved-mrope"),
]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="fused_qk_rmsnorm_rope_gate Triton kernel requires CUDA/ROCm/XPU",
)
@pytest.mark.parametrize("num_q_heads,num_kv_heads,mrope_section", ROPE_CASES)
@pytest.mark.parametrize("num_tokens", [1, 4, 37])
@torch.inference_mode()
def test_fused_qk_norm_rope_gate_matches_reference(
    default_vllm_config,
    num_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    mrope_section: tuple[int, int, int] | None,
) -> None:
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    torch.set_default_device(device)
    set_random_seed(SEED)

    q_gate = torch.randn(
        num_tokens, num_q_heads * 2 * HEAD_DIM, dtype=DTYPE, device=device
    )
    k = torch.randn(num_tokens, num_kv_heads * HEAD_DIM, dtype=DTYPE, device=device)

    q_norm = GemmaRMSNorm(HEAD_DIM, eps=RMS_NORM_EPS).to(device, dtype=DTYPE)
    k_norm = GemmaRMSNorm(HEAD_DIM, eps=RMS_NORM_EPS).to(device, dtype=DTYPE)
    q_norm.weight.normal_(std=0.1)
    k_norm.weight.normal_(std=0.1)

    q_gate_heads = q_gate.view(num_tokens, num_q_heads, 2 * HEAD_DIM)
    q = q_gate_heads[..., :HEAD_DIM]
    gate_ref = q_gate_heads[..., HEAD_DIM:].reshape(num_tokens, num_q_heads * HEAD_DIM)
    q_ref = q_norm.forward_native(q)
    k_ref = k_norm.forward_native(k.view(num_tokens, num_kv_heads, HEAD_DIM))
    assert isinstance(q_ref, torch.Tensor)
    assert isinstance(k_ref, torch.Tensor)
    q_ref = q_ref.reshape(num_tokens, num_q_heads * HEAD_DIM)
    k_ref = k_ref.reshape(num_tokens, num_kv_heads * HEAD_DIM)

    if mrope_section is None:
        rope = RotaryEmbedding(
            HEAD_DIM,
            ROTARY_DIM,
            MAX_POSITION_EMBEDDINGS,
            ROPE_THETA,
            True,
            DTYPE,
        ).to(device)
        positions = torch.arange(num_tokens, dtype=torch.long, device=device)
    else:
        rope = MRotaryEmbedding(
            HEAD_DIM,
            ROTARY_DIM,
            MAX_POSITION_EMBEDDINGS,
            ROPE_THETA,
            True,
            DTYPE,
            mrope_section=list(mrope_section),
            mrope_interleaved=True,
        ).to(device)
        positions = torch.arange(3 * num_tokens, dtype=torch.long, device=device).view(
            3, num_tokens
        )
        assert torch.unique(positions[:, 0]).numel() == 3

    q_ref, k_ref = rope.forward_native(positions, q_ref, k_ref)
    assert k_ref is not None

    q_out, k_out, gate_out = fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_norm.weight,
        k_norm.weight,
        rope.cos_sin_cache,
        positions,
        RMS_NORM_EPS,
        num_q_heads,
        num_kv_heads,
        HEAD_DIM,
        ROTARY_DIM,
        mrope_section=mrope_section,
        norm_beta=1.0,
    )

    # The built-in reference performs RoPE in BF16, while the fused kernel
    # promotes the BF16-normalized values to FP32 for RoPE before storing BF16.
    torch.testing.assert_close(q_out, q_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out, k_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gate_out, gate_ref, atol=0, rtol=0)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="fused_qk_rmsnorm_rope_gate Triton kernel requires CUDA/ROCm/XPU",
)
@torch.inference_mode()
def test_fused_qk_norm_rope_gate_int64_row_offset(default_vllm_config) -> None:
    # q_gate and k are views into the packed qkv output, so a token's input
    # offset is token * row_stride. Rows from 2^31 // row_stride + 1 on
    # (149,797 here, 209,716 for Qwen3.5-9B) need int64 offsets.
    num_q_heads, num_kv_heads = 24, 4
    q_size = num_q_heads * HEAD_DIM
    kv_size = num_kv_heads * HEAD_DIM
    row_stride = 2 * q_size + 2 * kv_size
    num_tokens = 2**31 // row_stride + 8
    # packed qkv plus the q, k and gate outputs, all bf16.
    need = num_tokens * (row_stride + 2 * q_size + kv_size) * 2
    free, _ = current_platform.mem_get_info()
    if free < need + (1 << 30):
        pytest.skip("not enough free device memory")

    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    torch.set_default_device(device)
    set_random_seed(SEED)

    qkv = torch.randn(num_tokens, row_stride, dtype=DTYPE, device=device)
    q_gate, k, _ = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
    q_norm = GemmaRMSNorm(HEAD_DIM, eps=RMS_NORM_EPS).to(device, dtype=DTYPE)
    k_norm = GemmaRMSNorm(HEAD_DIM, eps=RMS_NORM_EPS).to(device, dtype=DTYPE)
    q_norm.weight.normal_(std=0.1)
    k_norm.weight.normal_(std=0.1)
    rope = RotaryEmbedding(
        HEAD_DIM,
        ROTARY_DIM,
        MAX_POSITION_EMBEDDINGS,
        ROPE_THETA,
        True,
        DTYPE,
    ).to(device)
    positions = torch.arange(num_tokens, dtype=torch.long, device=device)

    q_out, k_out, gate_out = fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_norm.weight,
        k_norm.weight,
        rope.cos_sin_cache,
        positions,
        RMS_NORM_EPS,
        num_q_heads,
        num_kv_heads,
        HEAD_DIM,
        ROTARY_DIM,
        norm_beta=1.0,
    )

    # Reference on the first row and the last rows, past the int32 boundary.
    rows = torch.tensor([0, *range(num_tokens - 8, num_tokens)], device=device)
    n = rows.numel()
    q_gate_heads = q_gate[rows].view(n, num_q_heads, 2 * HEAD_DIM)
    gate_ref = q_gate_heads[..., HEAD_DIM:].reshape(n, q_size)
    q_ref = q_norm.forward_native(q_gate_heads[..., :HEAD_DIM])
    k_ref = k_norm.forward_native(k[rows].view(n, num_kv_heads, HEAD_DIM))
    assert isinstance(q_ref, torch.Tensor)
    assert isinstance(k_ref, torch.Tensor)
    q_ref, k_ref = rope.forward_native(
        positions[rows], q_ref.reshape(n, q_size), k_ref.reshape(n, kv_size)
    )
    assert k_ref is not None

    torch.testing.assert_close(q_out[rows], q_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out[rows], k_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gate_out[rows], gate_ref, atol=0, rtol=0)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="fused_qk_rmsnorm_rope_gate Triton kernel requires CUDA/ROCm/XPU",
)
@pytest.mark.parametrize(
    "n_tokens,num_q_heads,num_kv_heads,head_dim,rotary_dim,mrope",
    [
        (257, 32, 8, 128, 64, False),
        (513, 12, 4, 128, 128, False),
        (300, 16, 4, 64, 64, True),
        (200, 6, 2, 256, 64, True),
        (128, 3, 1, 96, 48, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("norm_beta", [0.0, 1.0])
def test_fused_qk_rmsnorm_rope_gate_batched_heads(
    n_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope: bool,
    dtype: torch.dtype,
    norm_beta: float,
) -> None:
    torch.manual_seed(SEED)
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    q_gate = torch.randn(
        (n_tokens, num_q_heads * 2 * head_dim), dtype=dtype, device=device
    )
    k = torch.randn((n_tokens, num_kv_heads * head_dim), dtype=dtype, device=device)
    q_weight = torch.randn((head_dim,), dtype=dtype, device=device)
    k_weight = torch.randn((head_dim,), dtype=dtype, device=device)
    cos_sin_cache = torch.randn((4096, rotary_dim), dtype=dtype, device=device)
    if mrope:
        positions = torch.randint(
            0, 4096, (3, n_tokens), dtype=torch.int64, device=device
        )
        hr = rotary_dim // 2
        mrope_section = [hr // 3 + (hr % 3), hr // 3, hr // 3]
    else:
        positions = torch.randint(
            0, 4096, (n_tokens,), dtype=torch.int64, device=device
        )
        mrope_section = None

    q_out, k_out, gate_out = fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        RMS_NORM_EPS,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        mrope_section=mrope_section,
        norm_beta=norm_beta,
    )

    q_gate_3d = q_gate.view(n_tokens, num_q_heads, 2 * head_dim)
    gate_ref = q_gate_3d[:, :, head_dim:].contiguous().view(n_tokens, -1)
    q_3d = q_gate_3d[:, :, :head_dim]
    k_3d = k.view(n_tokens, num_kv_heads, head_dim)

    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS)
        return (xf * inv * (w.float() + norm_beta)).to(dtype).float()

    q_norm = _rms(q_3d, q_weight)
    k_norm = _rms(k_3d, k_weight)
    half = rotary_dim // 2
    if mrope:
        assert mrope_section is not None
        idx = torch.arange(half, device=device)
        is_h = (idx % 3 == 1) & (idx < 3 * mrope_section[1])
        is_w = (idx % 3 == 2) & (idx < 3 * mrope_section[2])
        pos = torch.where(
            is_h[None, :],
            positions[1][:, None],
            torch.where(is_w[None, :], positions[2][:, None], positions[0][:, None]),
        ).long()
        cos = cos_sin_cache[pos, idx[None, :]].float()
        sin = cos_sin_cache[pos, half + idx[None, :]].float()
    else:
        cs = cos_sin_cache[positions.long()].float()
        cos, sin = cs[:, :half], cs[:, half:rotary_dim]

    def _rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[:, :, :half], x[:, :, half:rotary_dim]
        o1 = x1 * cos[:, None, :] - x2 * sin[:, None, :]
        o2 = x2 * cos[:, None, :] + x1 * sin[:, None, :]
        if rotary_dim < head_dim:
            return torch.cat([o1, o2, x[:, :, rotary_dim:]], dim=-1).to(dtype)
        return torch.cat([o1, o2], dim=-1).to(dtype)

    ref_q = _rope(q_norm).view(n_tokens, -1)
    ref_k = _rope(k_norm).view(n_tokens, -1)
    assert torch.equal(gate_out, gate_ref)
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(q_out, ref_q, atol=tol, rtol=tol)
    torch.testing.assert_close(k_out, ref_k, atol=tol, rtol=tol)
