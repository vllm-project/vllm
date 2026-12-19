# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import random

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
    _silu_mul_fp8_quant_deep_gemm,
    persistent_masked_m_silu_mul_quant,
    scales_shape_stride_dtype,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    has_deep_gemm,
    transform_sf_into_required_layout,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import set_random_seed

fp8_dtype = current_platform.fp8_dtype()
DEVICE = current_platform.device_type

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="persistent_masked_m_silu_mul_quant requires a CUDA-alike or XPU device.",
)

CASES = [
    (1, 1, 128, fp8_dtype),
    (8, 1, 7168, fp8_dtype),
    (1, 4, 128 * 1, fp8_dtype),
    (2, 4, 128 * 2, fp8_dtype),
    (1, 4, 128 * 3, fp8_dtype),
    (8, 16, 128 * 4, fp8_dtype),
    (8, 16, 128 * 5, fp8_dtype),
    (8, 16, 128 * 6, fp8_dtype),
    (8, 16, 128 * 7, fp8_dtype),
    (8, 16, 128 * 8, fp8_dtype),
    (8, 16, 128 * 9, fp8_dtype),
    (8, 64, 7168, fp8_dtype),
    (8, 128, 128 * 33, fp8_dtype),
    (1, 4, 128 * 10, fp8_dtype),
    (8, 128, 7168, fp8_dtype),
    (8, 512, 7168, fp8_dtype),
    (8, 1024, 7168, fp8_dtype),
    (17, 31, 768, fp8_dtype),
    (32, 64, 256, fp8_dtype),
    (33, 4, 384, fp8_dtype),
    (32, 513, 384, fp8_dtype),
    (256, 8, 7168, fp8_dtype),
    (256, 32, 7168, fp8_dtype),
    (256, 64, 7168, fp8_dtype),
    # Only add a few fnuz tests to help with long CI times.
    (8, 512, 7168, torch.float8_e4m3fnuz),
    (8, 1024, 7168, torch.float8_e4m3fnuz),
]


def as_uint8(x) -> torch.Tensor:
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x).view(torch.uint8)
    )


def silu(x: torch.Tensor) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    act_f32 = x_f32 / (1.0 + torch.exp(-x_f32))
    if current_platform.is_cuda():
        # C++ kernel returns bf16
        return act_f32.to(torch.bfloat16)
    # Triton fallback stays in f32
    return act_f32


def do_quant(x: torch.Tensor, group_size: int, ceil_ue8m0: bool):
    fp8_min_val, fp8_max_val = get_fp8_min_max()
    eps_bf16 = torch.tensor([1e-10], device=x.device, dtype=torch.bfloat16)
    one_bf16 = torch.tensor([1.0], device=x.device, dtype=torch.bfloat16)
    fp8_max_bf16 = torch.tensor([fp8_max_val], device=x.device, dtype=torch.bfloat16)
    fp8_min_bf16 = torch.tensor([fp8_min_val], device=x.device, dtype=torch.bfloat16)
    fp8_max_inv = one_bf16 / fp8_max_bf16
    assert fp8_max_inv.dtype == torch.bfloat16

    assert x.size(-1) % group_size == 0
    num_groups = x.numel() // group_size
    x_og_shape = x.shape

    if current_platform.is_cuda():
        # C++ kernel computes entirely in bf16
        x = x.to(torch.bfloat16)
        x = x.view((-1, group_size))
        amax = x.abs().amax(dim=1).clamp(min=eps_bf16)
        assert amax.dtype == torch.bfloat16
        s = amax * fp8_max_inv

        if ceil_ue8m0:
            s = torch.exp2(
                torch.ceil(torch.log2(s).to(torch.bfloat16)).to(torch.bfloat16)
            ).to(torch.bfloat16)

        inv_s = one_bf16 / s
        inv_s = inv_s.view((num_groups, 1))
        xq = torch.clamp(
            x * inv_s, min=fp8_min_bf16.item(), max=fp8_max_bf16.item()
        ).to(fp8_dtype)
    else:
        # Triton fallback computes in f32. Use multiply-by-reciprocal
        # to match Triton's constexpr evaluation of 1.0/fp8_max.
        fp8_min_f, fp8_max_f = get_fp8_min_max()

        x = x.to(torch.float32).view((-1, group_size))
        amax = x.abs().amax(dim=1).clamp(min=1e-10)
        s = amax * (1.0 / fp8_max_f)
        if ceil_ue8m0:
            s = torch.exp2(torch.ceil(torch.log2(s)))
        inv_s = (1.0 / s).view((num_groups, 1))
        xq = torch.clamp(x * inv_s, min=fp8_min_f, max=fp8_max_f).to(fp8_dtype)

    xq = xq.view(x_og_shape)
    xs = s.view((-1, xq.size(-1) // group_size))
    return xq, xs


def silu_mul_quant(
    gate: torch.Tensor, up: torch.Tensor, group_size: int, ceil_ue8m0: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    assert gate.size(-1) % group_size == 0
    assert up.size(-1) % group_size == 0

    assert gate.dtype == torch.bfloat16
    assert up.dtype == torch.bfloat16

    act = silu(gate)

    # act & mul
    a_m = act * up

    q, s = do_quant(a_m, group_size, ceil_ue8m0)
    return q, s


def pack_scales(x: torch.Tensor, tokens_per_expert: torch.Tensor) -> torch.Tensor:
    """Pack float32 scales into a int32 tensor."""
    assert x.dtype == torch.float32
    E, T, G = x.size()

    # Add i32_padding here so we can view it as a i32 tensor later on.
    i32_padding = round_up(G, 4) - G
    ref_s_i8 = torch.zeros((E, T, G + i32_padding), dtype=torch.uint8, device=DEVICE)
    for e in range(E):
        nt = tokens_per_expert[e].item()
        ref_s_i8[e, :nt, :G] = x[e, :nt].view(torch.int32) >> 23

    ref_s_i32 = ref_s_i8.view(torch.int32)

    return ref_s_i32


def ref_with_scale_fmt(
    E: int,
    T: int,
    H: int,
    group_size: int,
    tokens_per_expert: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    scale_fmt: DeepGemmQuantScaleFMT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The precision types of the operations triggered by this function
    match closely with the kernel implementation so we compare more
    accurately.
    """
    scale_dtype = (
        torch.int32 if scale_fmt == DeepGemmQuantScaleFMT.UE8M0 else torch.float32
    )
    ceil_ue8m0 = scale_fmt in [
        DeepGemmQuantScaleFMT.UE8M0,
        DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0,
    ]

    ref_q = torch.empty((E, T, H), dtype=fp8_dtype, device=DEVICE)
    # Padding rows are packed too, so keep UE8M0 fp32 scales exponent-only.
    ref_s_f32 = torch.zeros(
        (E, T, cdiv(H, group_size)), dtype=torch.float32, device=DEVICE
    )

    for e in range(E):
        nt = tokens_per_expert[e].item()
        if nt == 0:
            continue
        ref_q[e, :nt], ref_s_f32[e, :nt] = silu_mul_quant(
            gate[e, :nt], up[e, :nt], group_size, ceil_ue8m0=ceil_ue8m0
        )

    if scale_dtype == torch.float32:
        return ref_q, ref_s_f32

    assert scale_dtype == torch.int32
    return ref_q, pack_scales(ref_s_f32, tokens_per_expert)


def token_random(E, T, H2, tokens_per_expert):
    """Initialize each token in a random range so we test a range of
    scale values.
    """
    y = torch.empty((E, T, H2), dtype=torch.bfloat16, device=DEVICE)
    for e in range(E):
        for t in range(tokens_per_expert[e].item()):
            exp = random.choice(range(1, 20))
            y[e, t].uniform_(-(2**exp), 2**exp)
    return y


@pytest.mark.parametrize("ceil_ue8m0", [False, True])
@pytest.mark.parametrize("clamp_limit", [0.5, 10.0, 10.1])
@torch.inference_mode()
def test_masked_triton_silu_quant_clamps_valid_tokens(
    ceil_ue8m0: bool, clamp_limit: float
):
    """The fallback applies the same limits as explicitly clamped inputs."""
    E, T, H = 10, 33, 2048
    set_random_seed(42)
    counts = torch.tensor(
        [0, 1, 2, 3, 15, 16, 17, 31, 32, T], dtype=torch.int32, device=DEVICE
    )
    y = torch.randn(E, T, 2 * H, dtype=torch.bfloat16, device=DEVICE) * 20
    clamped = torch.cat(
        (
            y[..., :H].clamp(max=clamp_limit),
            y[..., H:].clamp(-clamp_limit, clamp_limit),
        ),
        -1,
    )
    shape, strides, dtype = scales_shape_stride_dtype(
        E, T, H // 128, DeepGemmQuantScaleFMT.FLOAT32
    )
    results = []
    for values, limit in ((y, clamp_limit), (clamped, None)):
        q = torch.ones(E, T, H, dtype=fp8_dtype, device=DEVICE)
        s = torch.empty_strided(shape, strides, dtype=dtype, device=DEVICE)
        s.fill_(1)
        fp8_min, fp8_max = get_fp8_min_max()
        _silu_mul_fp8_quant_deep_gemm[(E * (H // 128),)](
            values,
            q,
            s,
            counts,
            H,
            128,
            *values.stride(),
            *q.stride(),
            *s.stride(),
            counts.stride(0),
            1e-10,
            fp8_min,
            fp8_max,
            ceil_ue8m0,
            False,
            limit,
            BLOCK=128,
            NUM_STAGES=4,
            num_warps=1,
        )
        valid = torch.arange(T, device=DEVICE)[None, :] < counts[:, None]
        assert torch.all(q.float()[~valid] == 1)
        assert torch.all(s[~valid] == 1)
        results.append((q, s))
    valid = torch.arange(T, device=DEVICE)[None, :] < counts[:, None]
    for actual, expected in zip(results[0], results[1]):
        torch.testing.assert_close(
            actual.float()[valid], expected.float()[valid], atol=0, rtol=0
        )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="Requires the native SM80+ masked activation kernel",
)
@pytest.mark.parametrize("H", [128, 384, 4096])
@pytest.mark.parametrize("scale_fmt", list(DeepGemmQuantScaleFMT))
@pytest.mark.parametrize("limit", [0.0, 0.5, 10.1])
@pytest.mark.parametrize("empty", [False, True])
def test_native_masked_clamp_matches_preclamped_input(H, scale_fmt, limit, empty):
    """Each native launch variant preserves BF16 clipping before quantization."""
    E, T = 3, 4
    set_random_seed(42)
    counts = torch.tensor([0, 1, T], dtype=torch.int32, device=DEVICE)
    if empty:
        counts.zero_()
    values = torch.randn(E, T, 2 * H, dtype=torch.bfloat16, device=DEVICE) * 20
    clamped = torch.cat(
        (values[..., :H].clamp(max=limit), values[..., H:].clamp(-limit, limit)),
        dim=-1,
    )
    shape, strides, scale_dtype = scales_shape_stride_dtype(E, T, H // 128, scale_fmt)
    results = []
    for x, clamp in ((values, limit), (clamped, None)):
        q = torch.ones(E, T, H, dtype=fp8_dtype, device=DEVICE)
        s = torch.empty_strided(shape, strides, dtype=scale_dtype, device=DEVICE)
        s.fill_(1)
        torch.ops._C.persistent_masked_m_silu_mul_quant(
            x, counts, q, s, scale_fmt != DeepGemmQuantScaleFMT.FLOAT32, clamp
        )
        if empty:
            assert torch.all(q.float() == 1)
            assert torch.all(s == 1)
        results.append((q, s))
    valid = torch.arange(T, device=DEVICE)[None, :] < counts[:, None]
    for actual, expected in zip(results[0], results[1]):
        if actual.is_floating_point():
            actual, expected = actual.float(), expected.float()
        torch.testing.assert_close(actual[valid], expected[valid], atol=0, rtol=0)


@pytest.mark.parametrize("E,T,H,fp8_type", CASES)
@pytest.mark.parametrize("clamp_limit", [None, 10.0])
@torch.inference_mode()
def test_silu_mul_fp8_quant_deep_gemm(
    E: int, T: int, H: int, fp8_type: torch.dtype, clamp_limit: float | None
):
    group_size = 128
    set_random_seed(42)

    tokens_per_expert = torch.randint(
        low=0,
        high=T,
        size=(E,),
        dtype=torch.int32,
        device=DEVICE,
    )
    tokens_per_expert[0] = T
    if E > 1:
        tokens_per_expert[1] = 0

    # Input tensor of shape (E, T, 2*H)
    y = token_random(E, T, 2 * H, tokens_per_expert)

    gate = y[..., :H].to(torch.bfloat16)
    up = y[..., H:].to(torch.bfloat16)
    if clamp_limit is not None:
        gate = gate.clamp(max=clamp_limit)
        up = up.clamp(-clamp_limit, clamp_limit)

    scale_fmts = [
        DeepGemmQuantScaleFMT.FLOAT32,
        DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0,
        DeepGemmQuantScaleFMT.UE8M0,
    ]

    # Run the SiLU V2 kernel
    for scale_fmt in scale_fmts:
        y_q, y_s = persistent_masked_m_silu_mul_quant(
            y,
            tokens_per_expert,
            group_size=group_size,
            quant_scale_fmt=scale_fmt,
            clamp_limit=clamp_limit,
        )

        ref_y_q, ref_y_s = ref_with_scale_fmt(
            E, T, H, group_size, tokens_per_expert, gate, up, scale_fmt=scale_fmt
        )

        # deepgemm scales transform
        dg_scales = None
        if (
            has_deep_gemm()
            and current_platform.has_device_capability(100)
            and scale_fmt == DeepGemmQuantScaleFMT.UE8M0
        ):
            _q, _s = ref_with_scale_fmt(
                E,
                T,
                H,
                group_size,
                tokens_per_expert,
                gate,
                up,
                scale_fmt=DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0,
            )
            dg_scales = transform_sf_into_required_layout(
                sf=_s,
                mn=_q.size(1),
                k=_q.size(2),
                recipe=(1, 128, 128),
                num_groups=_q.size(0),
                is_sfa=True,
            )

        expected_scale_dtype = (
            torch.int32 if scale_fmt == DeepGemmQuantScaleFMT.UE8M0 else torch.float32
        )
        assert y_s.dtype == expected_scale_dtype
        assert ref_y_s.dtype == expected_scale_dtype
        if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
            G = H // group_size
            packed_G = cdiv(G, 4)
            assert y_s.shape == (E, T, packed_G)
            assert y_s.stride() == (T * packed_G, 1, T)

        for e in range(E):
            nt = tokens_per_expert[e].item()

            if current_platform.is_rocm() or current_platform.is_xpu():
                # ROCm and XPU both run the Triton fallback kernel, whose f32
                # math intrinsics (tl.exp) may differ from PyTorch's torch.exp
                # by 1 ULP.  At FP8 quantization boundaries this can flip one
                # representable value.  Allow 1 FP8 quantum of tolerance.
                torch.testing.assert_close(
                    y_q[e, :nt].to(torch.float32),
                    ref_y_q[e, :nt].to(torch.float32),
                    atol=32.0,
                    rtol=0.2,
                )
            else:
                torch.testing.assert_close(
                    y_q[e, :nt].to(torch.float32),
                    ref_y_q[e, :nt].to(torch.float32),
                )

            if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
                y_s_sliced = as_uint8(y_s[e])
                ref_s_sliced = as_uint8(ref_y_s[e])
                torch.testing.assert_close(y_s_sliced, ref_s_sliced)
                if dg_scales is not None:
                    dg_sliced = as_uint8(dg_scales[e])
                    torch.testing.assert_close(y_s_sliced[:nt, :G], dg_sliced[:nt, :G])
            else:
                torch.testing.assert_close(
                    y_s[e, :nt],
                    ref_y_s[e, :nt],
                )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="Requires the native SM80+ masked activation kernel",
)
@pytest.mark.parametrize("H", [768, 2048, 4096])
@pytest.mark.parametrize("scale_fmt", list(DeepGemmQuantScaleFMT))
@torch.inference_mode()
def test_native_masked_strided_input_and_counts_views(H, scale_fmt):
    """Non-contiguous input views (stride_i_t > 2*stride_yq_t) and strided counts."""
    E, T = 40, 8
    set_random_seed(123)
    counts_backing = torch.zeros(2 * E, dtype=torch.int32, device=DEVICE)
    counts = counts_backing[::2]
    counts.copy_(torch.randint(2, T + 1, (E,), dtype=torch.int32, device=DEVICE))
    counts[0] = 0
    counts[33] = T  # E > 32 exercises second warp-scan iteration with stride_counts_e=2

    full_workspace = (
        torch.randn(E, T, 2 * H + 256, dtype=torch.bfloat16, device=DEVICE) * 5.0
    )
    strided_y = full_workspace[:, :, : 2 * H]
    contig_y = strided_y.contiguous()

    q_strided, s_strided = persistent_masked_m_silu_mul_quant(
        strided_y, counts, group_size=128, quant_scale_fmt=scale_fmt
    )
    q_contig, s_contig = persistent_masked_m_silu_mul_quant(
        contig_y, counts.contiguous(), group_size=128, quant_scale_fmt=scale_fmt
    )

    for e in range(E):
        nt = int(counts[e].item())
        torch.testing.assert_close(
            q_strided[e, :nt].float(), q_contig[e, :nt].float(), atol=0, rtol=0
        )
        if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
            torch.testing.assert_close(
                as_uint8(s_strided[e, :nt]),
                as_uint8(s_contig[e, :nt]),
                atol=0,
                rtol=0,
            )
        else:
            torch.testing.assert_close(
                s_strided[e, :nt], s_contig[e, :nt], atol=0, rtol=0
            )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="Requires the native SM80+ masked activation kernel",
)
@pytest.mark.parametrize("scale_fmt", list(DeepGemmQuantScaleFMT))
@torch.inference_mode()
def test_native_masked_cudagraph_dynamic_counts_and_boundaries(scale_fmt):
    """CUDA Graph replay with varying counts + E=0/T=0/single-expert edges."""
    E, T, H = 32, 16, 2048
    set_random_seed(7)
    y = torch.randn(E, T, 2 * H, dtype=torch.bfloat16, device=DEVICE) * 4.0
    counts_buf = torch.zeros(E, dtype=torch.int32, device=DEVICE)
    shape, strides, scale_dtype = scales_shape_stride_dtype(E, T, H // 128, scale_fmt)
    q_buf = torch.full((E, T, H), 1.0, dtype=fp8_dtype, device=DEVICE)
    s_buf = torch.empty_strided(shape, strides, dtype=scale_dtype, device=DEVICE)
    s_buf.fill_(1)
    cast_ue8m0 = scale_fmt != DeepGemmQuantScaleFMT.FLOAT32

    # Warmup & capture CUDA Graph once
    torch.ops._C.persistent_masked_m_silu_mul_quant(
        y, counts_buf, q_buf, s_buf, cast_ue8m0, None
    )
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops._C.persistent_masked_m_silu_mul_quant(
            y, counts_buf, q_buf, s_buf, cast_ue8m0, None
        )

    # Dynamic counts: all-0 -> single non-zero expert -> sparse -> full -> all-0
    single_nonzero = torch.zeros(E, dtype=torch.int32, device=DEVICE)
    single_nonzero[19] = 5
    sparse = torch.zeros(E, dtype=torch.int32, device=DEVICE)
    sparse[0], sparse[7], sparse[31] = 1, 9, T
    patterns = [
        torch.zeros(E, dtype=torch.int32, device=DEVICE),
        single_nonzero,
        sparse,
        torch.full((E,), T, dtype=torch.int32, device=DEVICE),
        torch.zeros(E, dtype=torch.int32, device=DEVICE),
    ]
    for pat in patterns:
        q_buf.fill_(1.0)
        s_buf.fill_(1)
        counts_buf.copy_(pat)
        graph.replay()
        torch.accelerator.synchronize()

        ref_q, ref_s = ref_with_scale_fmt(
            E, T, H, 128, pat, y[..., :H], y[..., H:], scale_fmt=scale_fmt
        )
        valid = torch.arange(T, device=DEVICE)[None, :] < pat[:, None]
        if (~valid).any():
            assert torch.all(q_buf.float()[~valid] == 1.0)
            assert torch.all(s_buf[~valid] == 1)
        for e in range(E):
            nt = int(pat[e].item())
            if nt == 0:
                continue
            torch.testing.assert_close(
                q_buf[e, :nt].float(), ref_q[e, :nt].float(), atol=0, rtol=0
            )
            if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
                torch.testing.assert_close(
                    as_uint8(s_buf[e, :nt]), as_uint8(ref_s[e, :nt]), atol=0, rtol=0
                )
            else:
                torch.testing.assert_close(s_buf[e, :nt], ref_s[e, :nt], atol=0, rtol=0)

    # Empty E=0 and T=0 boundaries must return cleanly without launch error.
    for e_dim, t_dim in [(0, 4), (4, 0)]:
        y_empty = torch.empty(e_dim, t_dim, 2 * H, dtype=torch.bfloat16, device=DEVICE)
        c_empty = torch.zeros(e_dim, dtype=torch.int32, device=DEVICE)
        q_empty = torch.empty(e_dim, t_dim, H, dtype=fp8_dtype, device=DEVICE)
        s_shape, s_strides, s_dtype = scales_shape_stride_dtype(
            e_dim, t_dim, H // 128, scale_fmt
        )
        s_empty = torch.empty_strided(s_shape, s_strides, dtype=s_dtype, device=DEVICE)
        torch.ops._C.persistent_masked_m_silu_mul_quant(
            y_empty, c_empty, q_empty, s_empty, cast_ue8m0, None
        )
    torch.accelerator.synchronize()
