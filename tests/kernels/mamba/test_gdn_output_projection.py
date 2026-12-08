# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shape contract for `QwenGatedDeltaNetAttention._output_projection`.

Every `forward_*` already allocates `core_attn_out` and `z` as
`(N, H, D)`. The helper now norms those tensors as-is and flattens once
for `out_proj`; it used to be rank-agnostic via `reshape(z_shape_og)`.
"""

from __future__ import annotations

import types

import pytest
import torch

from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize("dtype", [torch.float32])
@torch.inference_mode()
def test_output_projection_norms_per_head_and_flattens(
    default_vllm_config,
    dtype: torch.dtype,
) -> None:
    num_tokens, num_heads, head_dim = 3, 4, 8
    hidden = num_heads * head_dim

    layer = types.SimpleNamespace()
    layer.norm = RMSNormGated(
        head_dim,
        eps=1e-5,
        group_size=None,
        norm_before_gate=True,
        device="cpu",
        dtype=dtype,
    )
    layer.out_proj = lambda x: (x, None)
    layer._output_projection = types.MethodType(
        QwenGatedDeltaNetAttention._output_projection, layer
    )

    core_attn_out = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype)
    z = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype)
    out = layer._output_projection(core_attn_out, z)

    assert core_attn_out.shape == (num_tokens, num_heads, head_dim)
    assert z.shape == (num_tokens, num_heads, head_dim)
    assert out.shape == (num_tokens, hidden)
    assert out.dtype == dtype


@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "match_fla_tiling"),
    [(1, 4, False), (37, 4, False), (256, 32, True)],
)
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="the fused gated RMS norm Triton kernel requires CUDA or ROCm",
)
@torch.inference_mode()
def test_fused_gated_rms_norm_strided_z_bitwise(
    num_tokens: int,
    num_heads: int,
    match_fla_tiling: bool,
    norm_before_gate: bool,
    activation: str,
) -> None:
    """The Qwen3.5 fused gated RMS norm reads z from its packed strided view
    of the qkvz projection and matches `rmsnorm_fn` on the copied/reshaped
    z bitwise."""
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        rmsnorm_fn,
    )

    torch.manual_seed(0)
    dtype = torch.bfloat16
    head_dim = 128
    qkvz_row = 2 * 2 * 128 + 2 * num_heads * head_dim
    qkvz = torch.randn(num_tokens, qkvz_row, dtype=dtype, device="cuda")
    z_view = qkvz[:, qkvz_row - num_heads * head_dim :]
    x = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device="cuda")
    weight = torch.randn(head_dim, dtype=torch.float32, device="cuda")
    eps = 1e-6

    ref = rmsnorm_fn(
        x,
        weight,
        None,
        z=z_view.reshape(num_tokens, num_heads, head_dim),
        eps=eps,
        group_size=None,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )

    out = torch.empty(num_tokens, num_heads * head_dim, dtype=dtype, device="cuda")
    fused_gdn_gated_rms_norm(
        x=x.view(num_tokens, -1),
        z=z_view,
        weight=weight,
        out=out,
        eps=eps,
        num_v_heads=num_heads,
        head_v_dim=head_dim,
        norm_before_gate=norm_before_gate,
        activation=activation,
        match_fla_tiling=match_fla_tiling,
    )

    torch.testing.assert_close(
        out.view(num_tokens, num_heads, head_dim), ref, rtol=0, atol=0
    )


def _assert_fp8_matches(q: torch.Tensor, reference: torch.Tensor) -> None:
    # Compilation can change an occasional BF16 rounding decision. Allow
    # one FP8 step for those elements and treat +0 and -0 as equal.
    def codes(t: torch.Tensor) -> torch.Tensor:
        b = t.view(torch.uint8).int()
        return torch.where(b >= 128, -(b & 0x7F), b)

    dist = (codes(q) - codes(reference)).abs()
    assert torch.all(dist <= 1)
    assert (dist > 0).sum().item() <= dist.numel() * 1e-4


# 48/24/12 value heads per rank: TP1/2/4 of a 48-head model.
@pytest.mark.parametrize("num_heads", [48, 24, 12])
@pytest.mark.parametrize("num_tokens", [1, 37, 300])
@pytest.mark.skipif(
    not (
        (current_platform.is_cuda() and current_platform.has_device_capability(89))
        or (
            current_platform.is_rocm()
            and (
                current_platform.is_device_capability(95)
                or current_platform.is_device_capability(125)
            )
        )
    ),
    reason="the FP8 (e4m3fn) output of the fused gated RMS norm requires SM89+ "
    "or CDNA4+ (gfx950, gfx1250)",
)
@torch.inference_mode()
def test_fused_gated_rms_norm_fp8_matches_chain(
    num_tokens: int, num_heads: int
) -> None:
    """The FP8 output (fused out_proj input quant) equals the bf16 kernel
    followed by static scaled_fp8_quant."""
    from vllm import _custom_ops as ops
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    dtype = torch.bfloat16
    head_dim = 128
    qkvz_row = 2 * (num_heads // 3) * 128 + 2 * num_heads * head_dim
    qkvz = torch.randn(num_tokens, qkvz_row, generator=g, dtype=dtype, device="cuda")
    z_view = qkvz[:, qkvz_row - num_heads * head_dim :]
    x = torch.randn(
        num_tokens, num_heads * head_dim, generator=g, dtype=dtype, device="cuda"
    )
    weight = (torch.rand(head_dim, generator=g, device="cuda") + 0.5).to(dtype)
    # Small enough that the largest outputs saturate at +-448.
    scale = torch.tensor([0.004], device="cuda")
    kwargs = dict(
        z=z_view,
        weight=weight,
        eps=1e-6,
        num_v_heads=num_heads,
        head_v_dim=head_dim,
        norm_before_gate=True,
        activation="silu",
    )

    ref = torch.empty_like(x)
    fused_gdn_gated_rms_norm(x=x, out=ref, **kwargs)
    ref_q, _ = ops.scaled_fp8_quant(ref, scale, group_shape=(-1, -1))
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    fused_gdn_gated_rms_norm(x=x, out=q, scale=scale, **kwargs)

    assert ref_q.float().abs().max().item() == 448.0

    _assert_fp8_matches(q, ref_q)


@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 127, 256, 1024])
@pytest.mark.parametrize("num_heads", [8, 32])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(89)),
    reason="the pre-quantized group-128 FP8 consumer requires CUDA SM89+",
)
@torch.inference_mode()
def test_fused_gated_rms_norm_group128_matches_chain(
    num_tokens: int, num_heads: int, norm_before_gate: bool, activation: str
) -> None:
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    hidden = num_heads * 128
    dtype = torch.bfloat16
    packed = torch.randn(
        num_tokens, 3 * hidden, generator=g, dtype=dtype, device="cuda"
    )
    x = torch.randn(num_tokens, hidden, generator=g, dtype=dtype, device="cuda")
    if num_tokens:
        x[0, :128] = 0  # Exercise the scale floor for an all-zero group.
    kwargs = dict(
        z=packed[:, 2 * hidden :],
        weight=torch.rand(128, generator=g, dtype=dtype, device="cuda"),
        eps=1e-6,
        num_v_heads=num_heads,
        head_v_dim=128,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty(num_heads, num_tokens, device="cuda", dtype=torch.float32).t()
    fused_gdn_gated_rms_norm(x=x, out=q, group_scale_out=scale, **kwargs)

    ref = torch.empty_like(x)
    fused_gdn_gated_rms_norm(x=x, out=ref, **kwargs)
    ref_q, ref_scale = per_token_group_quant_fp8(
        ref, group_size=128, column_major_scales=True, use_ue8m0=False
    )
    assert scale.stride() == ref_scale.stride()
    torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=0)
    _assert_fp8_matches(q, ref_q)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(80)),
    reason="the batch-invariant BF16 test requires CUDA SM80+",
)
@torch.inference_mode()
def test_fused_gated_rms_norm_is_batch_invariant(monkeypatch) -> None:
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    num_tokens, num_heads, head_dim = 1024, 32, 128
    hidden = num_heads * head_dim
    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    dtype = torch.bfloat16
    packed = torch.randn(
        num_tokens, 3 * hidden, generator=g, dtype=dtype, device="cuda"
    )
    x = torch.randn(num_tokens, hidden, generator=g, dtype=dtype, device="cuda")
    z = packed[:, 2 * hidden :]
    kwargs = dict(
        weight=torch.rand(head_dim, generator=g, dtype=dtype, device="cuda"),
        eps=1e-6,
        num_v_heads=num_heads,
        head_v_dim=head_dim,
        norm_before_gate=True,
        activation="sigmoid",
    )

    whole = torch.empty_like(x)
    split = torch.empty_like(x)
    fused_gdn_gated_rms_norm(x=x, z=z, out=whole, **kwargs)
    for x_chunk, z_chunk, out_chunk in zip(
        x.split(128), z.split(128), split.split(128)
    ):
        fused_gdn_gated_rms_norm(x=x_chunk, z=z_chunk, out=out_chunk, **kwargs)

    torch.testing.assert_close(whole, split, rtol=0, atol=0)
