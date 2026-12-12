# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GDN post-convolution kernels.

The prefill tests cover preparation and the MTP tests cover recurrent state
updates plus output normalization and gating.
"""

import inspect

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
    fused_gdn_decode_post_conv_mtp_triton,
    gdn_decode_mtp_update_triton,
)
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (
    fused_post_conv_gating,
    fused_post_conv_prep,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    rmsnorm_fn,
)


def reference_post_conv(
    conv_output: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    H: int,
    K: int,
    V: int,
    apply_l2norm: bool = True,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
):
    """Reference implementation using individual ops."""
    L = conv_output.shape[0]
    HV = A_log.shape[0]

    # Split
    q_flat, k_flat, v_flat = torch.split(conv_output, [H * K, H * K, HV * V], dim=-1)

    # Rearrange + contiguous
    q = q_flat.view(L, H, K).contiguous()
    k = k_flat.view(L, H, K).contiguous()
    v = v_flat.view(L, HV, V).contiguous()

    # L2 norm
    if apply_l2norm:
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(conv_output.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(conv_output.dtype)

    # Gating
    x = a.float() + dt_bias.float()
    sp = F.softplus(x, beta=1.0, threshold=20.0)
    g = -torch.exp(A_log.float()) * sp

    if output_g_exp:
        g = torch.exp(g)

    beta_out = torch.sigmoid(b.float()) * beta_scale

    return q, k, v, g, beta_out


# Qwen3.5-35B config: H=16, HV=32, K=128, V=128
# Qwen3.5-397B config: H=16, HV=64, K=128, V=128
@pytest.mark.parametrize(
    "H, HV, K, V, beta_scale",
    [
        (16, 32, 128, 128, 1.0),  # 35B
        (16, 64, 128, 128, 1.0),  # 397B
        (4, 8, 64, 64, 1.0),  # small
        (30, 30, 96, 192, 2.0),  # OLMo Hybrid
    ],
)
@pytest.mark.parametrize("L", [1, 16, 128, 512, 2048])
@pytest.mark.parametrize("apply_l2norm", [True, False])
@pytest.mark.parametrize("output_g_exp", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fused_post_conv_correctness(
    H, HV, K, V, beta_scale, L, apply_l2norm, output_g_exp, dtype
):
    """Test fused kernel matches reference for all configs."""
    torch.manual_seed(42)
    device = "cuda"
    qkv_dim = 2 * H * K + HV * V

    conv_output = torch.randn(L, qkv_dim, dtype=dtype, device=device)
    a = torch.randn(L, HV, dtype=dtype, device=device)
    b = torch.randn(L, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, dtype=torch.float32, device=device) - 2.0
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.1

    # Reference
    ref_q, ref_k, ref_v, ref_g, ref_beta = reference_post_conv(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        H,
        K,
        V,
        apply_l2norm,
        output_g_exp,
        beta_scale,
    )

    # Fused kernel
    fused_q, fused_k, fused_v, fused_g, fused_beta = fused_post_conv_prep(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
        apply_l2norm=apply_l2norm,
        output_g_exp=output_g_exp,
        beta_scale=beta_scale,
    )

    # Check shapes
    assert fused_q.shape == (L, H, K), f"q shape: {fused_q.shape}"
    assert fused_k.shape == (L, H, K), f"k shape: {fused_k.shape}"
    assert fused_v.shape == (L, HV, V), f"v shape: {fused_v.shape}"
    assert fused_g.shape == (L, HV), f"g shape: {fused_g.shape}"
    assert fused_beta.shape == (L, HV), f"beta shape: {fused_beta.shape}"

    # Check dtypes
    assert fused_q.dtype == dtype
    assert fused_k.dtype == dtype
    assert fused_v.dtype == dtype
    assert fused_g.dtype == torch.float32
    assert fused_beta.dtype == torch.float32

    # Check contiguity
    assert fused_q.is_contiguous()
    assert fused_k.is_contiguous()
    assert fused_v.is_contiguous()

    # Check values
    atol_qkv = 1e-2 if apply_l2norm else 1e-3
    rtol_qkv = 1e-2 if apply_l2norm else 1e-3

    torch.testing.assert_close(fused_q, ref_q, atol=atol_qkv, rtol=rtol_qkv)
    torch.testing.assert_close(fused_k, ref_k, atol=atol_qkv, rtol=rtol_qkv)
    torch.testing.assert_close(fused_v, ref_v, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(fused_g, ref_g, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fused_beta, ref_beta, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("L", [1, 64, 256])
def test_fused_post_conv_sanity(L):
    """Sanity checks: no NaN, unit-norm q/k, beta in (0,1)."""
    torch.manual_seed(0)
    device = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V

    conv_output = torch.randn(L, qkv_dim, dtype=torch.bfloat16, device=device)
    a = torch.randn(L, HV, dtype=torch.bfloat16, device=device)
    b = torch.randn(L, HV, dtype=torch.bfloat16, device=device)
    A_log = torch.randn(HV, dtype=torch.float32, device=device) - 2.0
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device)

    q, k, v, g, beta = fused_post_conv_prep(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
    )

    # Basic sanity
    assert not torch.isnan(q).any(), "NaN in q"
    assert not torch.isnan(k).any(), "NaN in k"
    assert not torch.isnan(v).any(), "NaN in v"
    assert not torch.isnan(g).any(), "NaN in g"
    assert not torch.isnan(beta).any(), "NaN in beta"

    # L2 norm check: each head vector should have unit norm
    q_norms = torch.norm(q.float(), dim=-1)
    k_norms = torch.norm(k.float(), dim=-1)
    torch.testing.assert_close(q_norms, torch.ones_like(q_norms), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(k_norms, torch.ones_like(k_norms), atol=1e-3, rtol=1e-3)

    # Beta should be in (0, 1)
    assert (beta >= 0).all() and (beta <= 1).all(), "beta out of range"


def test_fused_post_conv_l0():
    """Test L=0 edge case."""
    device = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V

    conv_output = torch.empty(0, qkv_dim, dtype=torch.bfloat16, device=device)
    a = torch.empty(0, HV, dtype=torch.bfloat16, device=device)
    b = torch.empty(0, HV, dtype=torch.bfloat16, device=device)
    A_log = torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device)

    q, k, v, g, beta = fused_post_conv_prep(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
    )
    assert q.shape == (0, H, K)
    assert g.shape == (0, HV)


def test_fused_post_conv_int64_token_offset():
    """Rows past 2^31 // qkv_dim need int64 offsets."""
    device = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V
    L = 2**31 // qkv_dim + 16
    # conv_output plus the q, k and v outputs, all bf16.
    need = L * (qkv_dim + 2 * H * K + HV * V) * 2
    free, _ = current_platform.mem_get_info()
    if free < need + (1 << 30):
        pytest.skip("not enough free device memory")

    torch.manual_seed(0)
    conv_output = torch.randn(L, qkv_dim, dtype=torch.bfloat16, device=device)
    a = torch.randn(L, HV, dtype=torch.bfloat16, device=device)
    b = torch.randn(L, HV, dtype=torch.bfloat16, device=device)
    A_log = torch.randn(HV, dtype=torch.float32, device=device) - 2.0
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.1

    fused = fused_post_conv_prep(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
    )

    # Reference on the first row and the last rows, past the int32 boundary.
    rows = torch.tensor([0, *range(L - 16, L)], device=device)
    ref = reference_post_conv(
        conv_output[rows], a[rows], b[rows], A_log, dt_bias, H, K, V
    )
    for out, expected in zip(fused, ref):
        torch.testing.assert_close(out[rows], expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "head_ratio,tp_size,query_lengths,state_dtype,norm_dtype",
    [
        pytest.param(
            3, 1, (4, 2, 0), torch.float16, torch.bfloat16, id="ratio3-fp16-ragged"
        ),
        pytest.param(4, 4, (9,), torch.float16, torch.float32, id="ratio4-fp16-max"),
        pytest.param(8, 16, (4, 4), torch.bfloat16, torch.bfloat16, id="tp16-bf16"),
        pytest.param(8, 4, (4, 4), torch.float32, torch.float32, id="tp4-fp32"),
        pytest.param(8, 16, (4, 2, 0), torch.bfloat16, torch.float32, id="tp16-ragged"),
        pytest.param(8, 4, (4, 2, 0), torch.float32, torch.bfloat16, id="tp4-ragged"),
        pytest.param(8, 16, (9,), torch.float32, torch.bfloat16, id="tp16-max"),
        pytest.param(8, 4, (9,), torch.bfloat16, torch.float32, id="tp4-max"),
        pytest.param(
            1,
            1,
            (4, 4),
            torch.float32,
            torch.bfloat16,
            id="ratio1-tp1-fp32",
        ),
        pytest.param(
            2,
            1,
            (4, 2, 0),
            torch.bfloat16,
            torch.bfloat16,
            id="ratio2-tp1-ragged-bf16",
        ),
        pytest.param(
            2,
            4,
            (9,),
            torch.float32,
            torch.float32,
            id="ratio2-tp4-max-fp32",
        ),
        pytest.param(
            3,
            2,
            (4, 2, 0),
            torch.float32,
            torch.float32,
            id="ratio3-tp2-ragged-fp32",
        ),
        pytest.param(
            4,
            4,
            (9,),
            torch.float32,
            torch.bfloat16,
            id="ratio4-tp4-max-fp32",
        ),
        # More requests leave fewer idle SMs, so the CUDA kernel splits V less.
        pytest.param(
            2, 1, (9, 9, 4, 2), torch.float32, torch.bfloat16, id="ratio2-4reqs"
        ),
        pytest.param(
            2,
            1,
            (9,) * 14 + (3, 0),
            torch.bfloat16,
            torch.float32,
            id="ratio2-16reqs-ragged",
        ),
        # Enough requests for no V split: 16-bit state runs the separate kernel.
        pytest.param(
            3,
            1,
            (9,) + (4,) * 6 + (2, 0),
            torch.float16,
            torch.bfloat16,
            id="ratio3-9reqs-fp16",
        ),
        # Largest window. One request splits V on SM90+, 16 requests do not.
        pytest.param(2, 4, (16,), torch.float32, torch.bfloat16, id="tp4-t16-fp32"),
        pytest.param(4, 4, (16, 9), torch.float16, torch.float32, id="tp4-t16-fp16"),
        pytest.param(
            2,
            1,
            (16,) * 13 + (9, 3, 0),
            torch.float32,
            torch.float32,
            id="16reqs-t16-fp32",
        ),
        pytest.param(
            2,
            1,
            (16,) * 13 + (9, 3, 0),
            torch.bfloat16,
            torch.bfloat16,
            id="16reqs-t16-bf16",
        ),
        # >= 3 waves: exercises the 16-bit L2 prefetch path.
        pytest.param(
            2,
            1,
            (4,) * 64,
            torch.bfloat16,
            torch.bfloat16,
            id="ratio2-64reqs-bf16",
        ),
    ],
)
@pytest.mark.parametrize("output_gate_activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("impl", ["cuda", "triton"])
@torch.inference_mode()
def test_fused_gdn_decode_post_conv_mtp_head_ratios(
    head_ratio: int,
    tp_size: int,
    query_lengths: tuple[int, ...],
    state_dtype: torch.dtype,
    norm_dtype: torch.dtype,
    output_gate_activation: str,
    impl: str,
) -> None:
    if current_platform.is_cuda() and not current_platform.has_device_capability(80):
        pytest.skip("fused GDN decode MTP requires compute capability 8.0+")
    if impl == "cuda" and not hasattr(torch.ops._C, "fused_gdn_decode_post_conv_mtp"):
        pytest.skip("fused GDN decode MTP op is not built")
    fused_mtp_decode = (
        ops.fused_gdn_decode_post_conv_mtp
        if impl == "cuda"
        else fused_gdn_decode_post_conv_mtp_triton
    )

    torch.manual_seed(0)
    device = "cuda"
    H = 16 // tp_size
    HV = head_ratio * H
    K = V = 128
    num_reqs = len(query_lengths)
    state_width = max(query_lengths)
    num_tokens = sum(query_lengths)
    num_slots = num_reqs * state_width + 1
    scale = K**-0.5
    eps = 1e-6

    mixed_qkv = torch.randn(
        num_tokens,
        2 * H * K + HV * V,
        dtype=torch.bfloat16,
        device=device,
    )
    query, key, value = torch.split(
        mixed_qkv,
        [H * K, H * K, HV * V],
        dim=-1,
    )
    query = query.view(1, num_tokens, H, K)
    key = key.view(1, num_tokens, H, K)
    value = value.view(1, num_tokens, HV, V)
    ba = torch.randn(num_tokens, 2 * HV, dtype=torch.bfloat16, device=device)
    b, a = ba.chunk(2, dim=-1)
    assert not a.is_contiguous()
    assert not b.is_contiguous()
    A_log = 0.5 * torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = 0.1 * torch.randn(HV, dtype=torch.float32, device=device)
    output_gate = torch.randn(num_tokens, HV, V, dtype=torch.bfloat16, device=device)
    norm_weight = torch.randn(V, dtype=norm_dtype, device=device)
    state_ref = (
        0.01 * torch.randn(num_slots, HV, V, K, dtype=torch.float32, device=device)
    ).to(state_dtype)
    state_actual = state_ref.clone()
    state_indices = torch.arange(1, num_slots, dtype=torch.int32, device=device).view(
        num_reqs, state_width
    )
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(query_lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    num_accepted_tokens = torch.ones(num_reqs, dtype=torch.int32, device=device)
    if query_lengths[-1] == 0:
        state_indices[-1].zero_()

    output_rtol = 5e-4
    if impl == "cuda" and state_dtype == torch.float32 and norm_dtype == torch.bfloat16:
        output_rtol = 1e-3

    for step, accepted_tokens in enumerate((1, min(2, state_width), state_width)):
        num_accepted_tokens.fill_(accepted_tokens)
        if query_lengths[-1] == 0:
            num_accepted_tokens[-1] = 1
        raw_ref, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            q=query,
            k=key,
            v=value,
            initial_state=state_ref,
            inplace_final_state=True,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
        )
        expected = rmsnorm_fn(
            raw_ref.squeeze(0),
            norm_weight,
            None,
            z=output_gate,
            eps=eps,
            norm_before_gate=True,
            activation=output_gate_activation,
        )
        actual = fused_mtp_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=num_accepted_tokens,
            state=state_actual,
            output_gate=output_gate,
            norm_weight=norm_weight,
            out=torch.empty_like(output_gate),
            scale=scale,
            norm_eps=eps,
            output_gate_activation=output_gate_activation,
        )

        output_error = (actual.float() - expected.float()).norm()
        output_relative_l2 = output_error / expected.float().norm().clamp_min(1e-20)
        assert output_relative_l2 < output_rtol, (
            f"MTP output relative L2 mismatch at step {step}: "
            f"{output_relative_l2.item():.6g}"
        )

    torch.testing.assert_close(state_actual, state_ref, atol=3e-2, rtol=3e-2)


@torch.inference_mode()
def test_fused_post_conv_prep_strided_ba_bitwise() -> None:
    """Packed b/a chunk views (row stride 2*HV) must match contiguous inputs
    bitwise."""
    torch.manual_seed(0)
    dtype = torch.bfloat16
    device = "cuda"
    num_tokens = 33
    H, HV, K, V = 2, 4, 128, 128
    qkv_dim = 2 * H * K + HV * V

    conv_output = torch.randn(num_tokens, qkv_dim, dtype=dtype, device=device)
    ba = torch.randn(num_tokens, 2 * HV, dtype=dtype, device=device)
    b_view, a_view = ba.chunk(2, dim=-1)
    A_log = torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device)

    ref = fused_post_conv_prep(
        conv_output=conv_output,
        a=a_view.contiguous(),
        b=b_view.contiguous(),
        A_log=A_log,
        dt_bias=dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
        apply_l2norm=True,
        output_g_exp=False,
    )
    got = fused_post_conv_prep(
        conv_output=conv_output,
        a=a_view,
        b=b_view,
        A_log=A_log,
        dt_bias=dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
        apply_l2norm=True,
        output_g_exp=False,
    )
    for r, g in zip(ref, got, strict=True):
        torch.testing.assert_close(g, r, rtol=0, atol=0)


@pytest.mark.parametrize("num_reqs,state_width", [(1, 4), (5, 8), (3, 15)])
@pytest.mark.parametrize("fused_norm", [True, False])
@torch.inference_mode()
def test_fused_gdn_decode_post_conv_mtp_deferred_state(
    num_reqs: int, state_width: int, fused_norm: bool
) -> None:
    """Deferred spec states give the per-token outputs and post-first-token states.

    Every step drafts a random number of tokens per request and accepts a random
    prefix of the previous step's, and odd steps run only the first request, so the
    launch config changes between the step that writes the records and the one that
    replays them.
    """
    torch.manual_seed(0)
    device = "cuda"
    H, HV, K, V = 4, 12, 128, 128
    scale = K**-0.5
    num_slots = num_reqs * state_width + 1
    A_log = 0.5 * torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = 0.1 * torch.randn(HV, dtype=torch.float32, device=device)
    norm_weight = torch.randn(V, dtype=torch.bfloat16, device=device)
    state_ref = 0.01 * torch.randn(
        num_slots, HV, V, K, dtype=torch.float32, device=device
    )
    state_actual = state_ref.clone()
    state_indices = (
        torch.randperm(num_slots - 1, device=device).add(1).int().view(num_reqs, -1)
    )
    last_lengths = [1] * num_reqs

    def run(state, defer_spec_state, num_steps_reqs, inputs):
        mixed_qkv, ba, output_gate, cu_seqlens, num_accepted_tokens = inputs
        b, a = ba.chunk(2, dim=-1)
        args = dict(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices[:num_steps_reqs],
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=num_accepted_tokens,
            state=state,
            out=torch.empty_like(output_gate),
            scale=scale,
            defer_spec_state=defer_spec_state,
        )
        if not fused_norm:
            return gdn_decode_mtp_update_triton(**args)[0]
        return fused_gdn_decode_post_conv_mtp_triton(
            **args,
            output_gate=output_gate,
            norm_weight=norm_weight,
            norm_eps=1e-6,
            output_gate_activation="silu",
        )

    for step in range(8):
        step_reqs = 1 if step % 2 else num_reqs
        lengths = torch.randint(1, state_width + 1, (step_reqs,)).tolist()
        accepted = [
            int(torch.randint(1, last + 1, ())) for last in last_lengths[:step_reqs]
        ]
        last_lengths[:step_reqs] = lengths
        num_tokens = sum(lengths)
        inputs = (
            torch.randn(num_tokens, 2 * H * K + HV * V, device=device).bfloat16(),
            torch.randn(num_tokens, 2 * HV, device=device).bfloat16(),
            torch.randn(num_tokens, HV, V, device=device).bfloat16(),
            torch.tensor(
                [0, *torch.tensor(lengths).cumsum(0).tolist()],
                dtype=torch.int32,
                device=device,
            ),
            torch.tensor(accepted, dtype=torch.int32, device=device),
        )
        expected = run(state_ref, False, step_reqs, inputs)
        actual = run(state_actual, True, step_reqs, inputs)
        torch.testing.assert_close(
            actual, expected, atol=2e-2, rtol=2e-2, msg=f"step {step}"
        )

    first_slots = state_indices[:, 0].long()
    torch.testing.assert_close(
        state_actual[first_slots], state_ref[first_slots], atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("first_impl", ["fused", "triton"])
@pytest.mark.parametrize("num_reqs,state_width", [(1, 4), (3, 4), (16, 9)])
@torch.inference_mode()
def test_fused_gdn_decode_post_conv_mtp_deferred_state_cross_kernel(
    first_impl: str, num_reqs: int, state_width: int
) -> None:
    """A request may run the fused MTP port in one step and the Triton spec
    decode kernel in the next. Both read and write the same deferred records, so
    alternating them tracks the per-token outputs and post-first-token states."""
    if (
        "defer_spec_state"
        not in inspect.signature(fused_sigmoid_gating_delta_rule_update).parameters
    ):
        pytest.skip("fused_sigmoid_gating_delta_rule_update cannot defer states")
    torch.manual_seed(0)
    device = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    scale, eps = K**-0.5, 1e-6
    num_slots = num_reqs * state_width + 1
    A_log = 0.5 * torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = 0.1 * torch.randn(HV, dtype=torch.float32, device=device)
    norm_weight = torch.randn(V, dtype=torch.bfloat16, device=device)
    state_ref = 0.01 * torch.randn(
        num_slots, HV, V, K, dtype=torch.float32, device=device
    )
    state_actual = state_ref.clone()
    state_indices = (
        torch.randperm(num_slots - 1, device=device).add(1).int().view(num_reqs, -1)
    )

    def run(impl, state, defer, inputs):
        mixed_qkv, ba, output_gate, cu_seqlens, num_accepted_tokens = inputs
        b, a = ba.chunk(2, dim=-1)
        if impl == "fused":
            return fused_gdn_decode_post_conv_mtp_triton(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                state_indices=state_indices,
                cu_seqlens=cu_seqlens,
                num_accepted_tokens=num_accepted_tokens,
                state=state,
                output_gate=output_gate,
                norm_weight=norm_weight,
                out=torch.empty_like(output_gate),
                scale=scale,
                norm_eps=eps,
                output_gate_activation="silu",
                defer_spec_state=defer,
            )
        num_tokens = mixed_qkv.shape[0]
        q, k, v = torch.split(mixed_qkv, [H * K, H * K, HV * V], dim=-1)
        # defer_spec_state comes with #61434; the test is skipped without it.
        raw, _ = fused_sigmoid_gating_delta_rule_update(  # type: ignore[call-arg]
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            q=q.reshape(1, num_tokens, H, K),
            k=k.reshape(1, num_tokens, H, K),
            v=v.reshape(1, num_tokens, HV, V),
            initial_state=state,
            inplace_final_state=True,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            defer_spec_state=defer,  # ty: ignore[unknown-argument]
        )
        return rmsnorm_fn(
            raw.squeeze(0),
            norm_weight,
            None,
            z=output_gate,
            eps=eps,
            norm_before_gate=True,
            activation="silu",
        )

    impl, lengths = first_impl, [1] * num_reqs
    for step in range(8):
        accepted = [int(torch.randint(1, n + 1, ())) for n in lengths]
        lengths = torch.randint(1, state_width + 1, (num_reqs,)).tolist()
        num_tokens = sum(lengths)
        inputs = (
            torch.randn(num_tokens, 2 * H * K + HV * V, device=device).bfloat16(),
            torch.randn(num_tokens, 2 * HV, device=device).bfloat16(),
            torch.randn(num_tokens, HV, V, device=device).bfloat16(),
            torch.tensor(
                [0, *torch.tensor(lengths).cumsum(0).tolist()],
                dtype=torch.int32,
                device=device,
            ),
            torch.tensor(accepted, dtype=torch.int32, device=device),
        )
        expected = run("fused", state_ref, False, inputs)
        actual = run(impl, state_actual, True, inputs)
        error = (actual.float() - expected.float()).norm()
        relative = error / expected.float().norm().clamp_min(1e-20)
        assert relative < 2e-3, (
            f"step {step} ({impl}) relative L2 {relative.item():.3g} vs per-token"
        )
        impl = "triton" if impl == "fused" else "fused"

    first_slots = state_indices[:, 0].long()
    torch.testing.assert_close(
        state_actual[first_slots], state_ref[first_slots], atol=1e-4, rtol=1e-4
    )


@torch.inference_mode()
@pytest.mark.parametrize("beta_scale", [1.0, 2.0])
def test_fused_post_conv_gating_matches_prep_bitwise(beta_scale: float) -> None:
    """The gating-only kernel, used by prefill kernels that read q/k/v from
    the conv output, must give the g and beta of `fused_post_conv_prep`."""
    torch.manual_seed(0)
    device = "cuda"
    num_tokens = 200
    H, HV, K, V = 2, 6, 128, 128

    conv_output = torch.randn(
        num_tokens, 2 * H * K + HV * V, dtype=torch.bfloat16, device=device
    )
    ba = torch.randn(num_tokens, 2 * HV, dtype=torch.bfloat16, device=device)
    b, a = ba.chunk(2, dim=-1)
    A_log = torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device)

    *_, g_ref, beta_ref = fused_post_conv_prep(
        conv_output=conv_output,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
        beta_scale=beta_scale,
    )
    g, beta = fused_post_conv_gating(a, b, A_log, dt_bias, beta_scale=beta_scale)

    torch.testing.assert_close(g, g_ref, rtol=0, atol=0)
    torch.testing.assert_close(beta, beta_ref, rtol=0, atol=0)
