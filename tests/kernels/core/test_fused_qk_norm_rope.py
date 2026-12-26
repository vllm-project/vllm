# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.utils import opcheck
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DTYPES = [torch.bfloat16, torch.float16]
IS_NEOX = [True, False]
EPS_VALUES = [1e-5, 1e-6]
SEEDS = [13]
PARTIAL_ROPE = [True, False]
CUDA_DEVICES = ["cuda:0"]
# (num_heads, num_kv_heads, head_dim). head_dim 256 exercises the Gemma4
# geometry (32/16/256); 512 exercises the vecSize=8 packed-load path. Both were
# previously uncovered — only head_dim=128 was tested.
HEAD_CONFIGS = [
    (16, 4, 128),
    (32, 16, 256),
    (16, 4, 512),
]


def _apply_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    rope: RotaryEmbedding | None,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
) -> torch.Tensor:
    q_size = num_heads_q * head_dim
    kv_size = num_heads_kv * head_dim

    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

    q_by_head = q.view(*q.shape[:-1], q.shape[-1] // head_dim, head_dim)
    q_by_head = q_norm.forward_native(q_by_head)
    assert isinstance(q_by_head, torch.Tensor)
    q = q_by_head.view(q.shape)

    k_by_head = k.view(*k.shape[:-1], k.shape[-1] // head_dim, head_dim)
    k_by_head = k_norm.forward_native(k_by_head)
    assert isinstance(k_by_head, torch.Tensor)
    k = k_by_head.view(k.shape)

    if rope is not None:
        q, k = rope.forward_native(positions, q, k)
    return torch.cat([q, k, v], dim=-1)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fused_qk_norm_rope custom op requires cuda and rocm platform",
)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("is_neox", IS_NEOX)
@pytest.mark.parametrize("eps", EPS_VALUES)
@pytest.mark.parametrize("seed", SEEDS)
# rotary_ratio 0 is a NoPE layer: no cache or positions, norm only.
@pytest.mark.parametrize("rotary_ratio", [1.0, 0.5, 0.375, 0.25, 0.0])
@pytest.mark.parametrize("num_heads, num_kv_heads, head_dim", HEAD_CONFIGS)
@pytest.mark.parametrize("token_heads_per_warp", [1, 4])
@pytest.mark.parametrize("weight_fp32", [False, True])
@torch.inference_mode()
def test_fused_qk_norm_rope_matches_reference(
    default_vllm_config,
    device: str,
    dtype: torch.dtype,
    is_neox: bool,
    eps: float,
    seed: int,
    rotary_ratio: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    token_heads_per_warp: int,
    weight_fp32: bool,
):
    torch.set_default_device(device)
    set_random_seed(seed)
    num_tokens = 4

    total_dim = (num_heads + 2 * num_kv_heads) * head_dim
    qkv_base = torch.randn(num_tokens, total_dim, dtype=dtype, device=device)
    qkv_fused = qkv_base.clone()
    positions = torch.arange(num_tokens, dtype=torch.long, device=device)

    weight_dtype = torch.float32 if weight_fp32 else dtype
    q_norm = RMSNorm(head_dim, eps=eps).to(device=device, dtype=weight_dtype)
    k_norm = RMSNorm(head_dim, eps=eps).to(device=device, dtype=weight_dtype)
    q_norm.weight.data.normal_(mean=1.0, std=0.1)
    k_norm.weight.data.normal_(mean=1.0, std=0.1)
    q_weight = q_norm.weight.data
    k_weight = k_norm.weight.data
    rotary_dim = int(head_dim * rotary_ratio)
    rope = (
        RotaryEmbedding(
            head_size=head_dim,
            rotary_dim=rotary_dim,
            max_position_embeddings=4096,
            base=10000.0,
            is_neox_style=is_neox,
            dtype=dtype,
        ).to(device)
        if rotary_dim
        else None
    )
    cos_sin_cache = None if rope is None else rope.cos_sin_cache
    op_positions = None if rope is None else positions

    ref_result = _apply_qk_norm_rope(
        qkv=qkv_base,
        positions=positions,
        q_norm=q_norm,
        k_norm=k_norm,
        rope=rope,
        num_heads_q=num_heads,
        num_heads_kv=num_kv_heads,
        head_dim=head_dim,
    )

    opcheck(
        torch.ops._C.fused_qk_norm_rope,
        (
            qkv_fused.clone(),
            num_heads,
            num_kv_heads,
            num_kv_heads,
            head_dim,
            eps,
            q_weight,
            k_weight,
            cos_sin_cache,
            is_neox,
            op_positions,
        ),
    )

    torch.ops._C.fused_qk_norm_rope(
        qkv_fused,
        num_heads,
        num_kv_heads,
        num_kv_heads,
        head_dim,
        eps,
        q_weight,
        k_weight,
        cos_sin_cache,
        is_neox,
        op_positions,
        token_heads_per_warp,
    )

    if dtype == torch.float16:
        ATOL, RTOL = (2e-3, 2e-3)
    else:
        ATOL, RTOL = (1e-2, 1e-2)

    torch.testing.assert_close(
        qkv_fused,
        ref_result,
        atol=ATOL,
        rtol=RTOL,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fused_qk_norm_rope custom op requires cuda and rocm platform",
)
@pytest.mark.parametrize("token_heads_per_warp", [1, 8])
@torch.inference_mode()
def test_fused_qk_norm_rope_large_num_tokens(token_heads_per_warp: int):
    # 48 heads x 64 dims per row: token 699,051 starts past INT_MAX elements.
    num_heads, head_dim, num_tokens = 16, 64, 700_000
    if torch.accelerator.get_memory_info()[0] < 12 * 1024**3:
        pytest.skip("needs 12 GiB of free GPU memory")
    torch.set_default_device("cuda:0")
    set_random_seed(13)
    qkv = torch.randn(num_tokens, 3 * num_heads * head_dim, dtype=torch.bfloat16)
    weight = torch.rand(head_dim, dtype=torch.bfloat16) + 0.5
    cos_sin_cache = torch.randn(4096, head_dim)
    positions = torch.arange(num_tokens) % 4096

    def run(x, pos):
        torch.ops._C.fused_qk_norm_rope(
            x,
            num_heads,
            num_heads,
            num_heads,
            head_dim,
            1e-6,
            weight,
            weight,
            cos_sin_cache,
            True,
            pos,
            token_heads_per_warp,
        )

    rows = torch.tensor([0, 699_049, 699_050, 699_051, num_tokens - 1])
    expected = qkv[rows]
    run(expected, positions[rows])
    run(qkv, positions)
    torch.testing.assert_close(qkv[rows], expected, atol=0, rtol=0)
