# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import itertools

import pytest
import torch

import vllm._custom_ops as ops
from tests.kernels.utils import fp8_allclose, fp8_ulp_distance, opcheck
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_group_quant_int8,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

ON_GFX950 = False
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx950

    ON_GFX950 = on_gfx950()

DTYPES = [torch.bfloat16, torch.float]
QUANT_DTYPES = [torch.int8, current_platform.fp8_dtype()]
VEC_HIDDEN_SIZES = [1024, 1025, 1027, 1029]
# Avoid combinatorial explosion with full Cartesian product
NUM_TOKENS_HIDDEN_SIZES = [
    *[(1, i) for i in [1, 64, 128, *VEC_HIDDEN_SIZES, 5120, 5137]],
    *[(2048, i) for i in [1, 64, *VEC_HIDDEN_SIZES, 5137]],
    *[(4096, i) for i in [1, 64, 5137]],
]

ADD_RESIDUAL = [False, True]
SCALE_UBS = [True, False]
GROUP_SIZES = [[1, 64], [1, 128]]
TMA_ALIGNMENTS = [0, 4]
SEEDS = [0]
CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.accelerator.device_count() == 1 else 2)
]

EPS = 1e-6


def _is_valid_config(
    hidden_size: int,
    has_scale_ub: bool,
    quant_dtype: torch.dtype,
    group_size: list[int] | None,
    tma_alignment: int,
) -> bool:
    if group_size is not None and hidden_size % group_size[1] != 0:
        return False
    if group_size is not None and has_scale_ub:
        return False
    if (
        group_size is None or quant_dtype != current_platform.fp8_dtype()
    ) and tma_alignment != 0:
        return False
    if (
        group_size is not None
        and tma_alignment != 0
        and hidden_size // group_size[1] % tma_alignment == 0
    ):
        return False
    return not (has_scale_ub and quant_dtype != current_platform.fp8_dtype())


def _config_id(
    num_tokens: int,
    hidden_size: int,
    has_scale_ub: bool,
    quant_dtype: torch.dtype,
    group_size: list[int] | None,
    tma_alignment: int,
) -> str:
    quant = str(quant_dtype).removeprefix("torch.")
    group = "per-token" if group_size is None else f"group-{group_size[1]}"
    return (
        f"{num_tokens}x{hidden_size}-{quant}-{group}-"
        f"tma-{tma_alignment}-scale-ub-{has_scale_ub}"
    )


# Filter unsupported combinations during collection. Letting each case call
# pytest.skip still runs the global per-test teardown and dominates this suite.
RMS_NORM_CONFIGS = [
    pytest.param(
        num_tokens,
        hidden_size,
        has_scale_ub,
        quant_dtype,
        group_size,
        tma_alignment,
        id=_config_id(
            num_tokens,
            hidden_size,
            has_scale_ub,
            quant_dtype,
            group_size,
            tma_alignment,
        ),
    )
    for (
        (num_tokens, hidden_size),
        has_scale_ub,
        quant_dtype,
        (group_size, tma_alignment),
    ) in itertools.product(
        NUM_TOKENS_HIDDEN_SIZES,
        SCALE_UBS,
        QUANT_DTYPES,
        [(None, 0), *itertools.product(GROUP_SIZES, TMA_ALIGNMENTS)],
    )
    if _is_valid_config(
        hidden_size,
        has_scale_ub,
        quant_dtype,
        group_size,
        tma_alignment,
    )
]

## Helpers


def as_float32_tensor(x: float | torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def ref_rms_norm(
    rms_norm_layer: RMSNorm, x: torch.Tensor, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if residual is not None:
        residual = residual.clone()
        out, residual = rms_norm_layer.forward_native(x, residual)
    else:
        out = rms_norm_layer.forward_native(x)

    return out, residual


def ref_dynamic_per_token_or_block_quant(
    rms_norm_layer: RMSNorm,
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    residual: torch.Tensor | None,
    scale_ub: torch.Tensor | None,
    group_size: list[int] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if scale_ub is not None:
        assert quant_dtype == current_platform.fp8_dtype()

    # Norm
    torch_out, residual = ref_rms_norm(rms_norm_layer, x, residual)

    # Quant
    if group_size is not None:
        if quant_dtype == current_platform.fp8_dtype():
            torch_out, scales = per_token_group_quant_fp8(
                torch_out, group_size=group_size[1], use_ue8m0=False
            )
        else:
            assert quant_dtype == torch.int8
            torch_out, scales = per_token_group_quant_int8(
                torch_out, group_size=group_size[1]
            )
    else:
        if quant_dtype == current_platform.fp8_dtype():
            torch_out, scales = ops.scaled_fp8_quant(
                torch_out, scale_ub=scale_ub, use_per_token_if_dynamic=True
            )
        else:
            assert quant_dtype == torch.int8
            torch_out, scales, _ = ops.scaled_int8_quant(torch_out)

    return torch_out, scales, residual


def ref_impl(
    rms_norm_layer: RMSNorm,
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    residual: torch.Tensor | None,
    scale_ub: torch.Tensor | None,
    group_size: list[int] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return ref_dynamic_per_token_or_block_quant(
        rms_norm_layer, x, quant_dtype, residual, scale_ub, group_size
    )


def ops_dynamic_per_token_or_block_quant(
    weight: torch.Tensor,
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    residual: torch.Tensor | None,
    scale_ub: torch.Tensor | None,
    group_size: list[int] | None,
    tma_alignment: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if residual is not None:
        residual = residual.clone()
    if group_size is not None:
        out, scales = ops.rms_norm_per_block_quant(
            x,
            weight,
            EPS,
            quant_dtype,
            group_size,
            scale_ub,
            residual,
            True,
            tma_alignment,
        )
        scales = scales.contiguous()
    else:
        out, scales = ops.rms_norm_dynamic_per_token_quant(
            x, weight, EPS, quant_dtype, scale_ub, residual
        )
    return out, scales, residual


def ops_impl(
    weight: torch.Tensor,
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    residual: torch.Tensor | None,
    scale_ub: torch.Tensor | None,
    group_size: list[int] | None,
    tma_alignment: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return ops_dynamic_per_token_or_block_quant(
        weight, x, quant_dtype, residual, scale_ub, group_size, tma_alignment
    )


@pytest.mark.parametrize(
    (
        "num_tokens",
        "hidden_size",
        "has_scale_ub",
        "quant_dtype",
        "group_size",
        "tma_alignment",
    ),
    RMS_NORM_CONFIGS,
)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("strided_input", [False, True])
@torch.inference_mode()
def test_rms_norm(
    default_vllm_config,
    num_tokens: int,
    hidden_size: int,
    add_residual: bool,
    has_scale_ub: bool,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    group_size: list[int] | None,
    tma_alignment: int,
    seed: int,
    device: str,
    strided_input: bool,
) -> None:
    set_random_seed(seed)
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    layer = RMSNorm(hidden_size, EPS).to(dtype=dtype)

    # Make weights
    layer.weight.data.normal_(mean=1.0, std=0.1)

    # Make inputs: use a wider tensor and slice to create a non-contiguous
    # (strided) input when strided_input=True. The last dimension stride
    # remains 1, which the kernel requires.
    scale = 1 / (hidden_size)
    last_dim = 2 * hidden_size if strided_input else hidden_size
    x = torch.randn(num_tokens, last_dim, dtype=dtype) * scale
    x = x[:, :hidden_size]

    # dim 1 gets special-cased
    x_is_strided = strided_input and num_tokens != 1
    # check that the input is strided iff we expect it to be
    assert x.is_contiguous() != x_is_strided

    # Residual must still be contiguous
    residual = (
        torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
        if add_residual
        else None
    )
    if has_scale_ub:
        rms_x, _ = ref_rms_norm(layer, x, residual)
        scale_ub = torch.mean(rms_x).to(dtype=torch.float32, device="cuda")
    else:
        scale_ub = None

    ref_out, ref_scales, ref_residual = ref_impl(
        layer, x, quant_dtype, residual, scale_ub, group_size
    )
    ops_out, ops_scales, ops_residual = ops_impl(
        layer.weight, x, quant_dtype, residual, scale_ub, group_size, tma_alignment
    )

    assert ref_out.dtype == quant_dtype
    assert ops_out.dtype == quant_dtype

    # Per-block bf16 scales: allow a small relative tolerance for a few groups
    # whose abs-max flips by one ULP between the fused and reference paths. The
    # per-token and fp32 paths stay strict.
    # The same one-ULP group-scale flip also occurs on CUDA (H200), so extend
    # the block relaxation there too — the fused groupwise reduction rounds
    # differently than the reference for isolated groups.
    relax_block = (
        group_size is not None
        and dtype == torch.bfloat16
        and (current_platform.is_rocm() or current_platform.is_cuda())
    )
    use_gfx950_fp8_allclose = (
        current_platform.is_rocm()
        and ON_GFX950
        and group_size is None
        and dtype == torch.bfloat16
        and quant_dtype == current_platform.fp8_dtype()
    )
    allow_cuda_fp8_rounding_outliers = (
        current_platform.is_cuda()
        and group_size is None
        and dtype == torch.bfloat16
        and quant_dtype == current_platform.fp8_dtype()
    )

    def scales_close(rtol: float, atol: float) -> bool:
        if torch.allclose(ref_scales, ops_scales, rtol=rtol, atol=atol):
            return True
        return relax_block and torch.allclose(
            ref_scales, ops_scales, rtol=1e-2, atol=atol
        )

    if quant_dtype == torch.int8:
        assert scales_close(rtol=1e-5, atol=1e-6)
        # big atol to account for round-off errors.
        assert torch.allclose(ref_out, ops_out, atol=1)
    else:
        assert scales_close(rtol=1e-5, atol=1e-8)
        a = ref_out.to(dtype=torch.float32)
        b = ops_out.to(dtype=torch.float32)
        ok = torch.allclose(a, b, atol=1e-6)
        if not ok:
            if relax_block:
                # ULP-flipped group scale can cross an E4M3 tie; tolerate a
                # bounded count of isolated fp8 outliers.
                ulp = fp8_ulp_distance(ref_out, ops_out)
                max_outliers = ulp.numel() // 100_000 + 8
                ok = int((ulp > 0).sum().item()) <= max_outliers
            elif use_gfx950_fp8_allclose:
                # Valid gfx950 reduction trees can straddle an E4M3 boundary.
                ok = fp8_allclose(ops_out, ref_out, rtol=0.125, atol=2e-3)
                ok = ok and int(fp8_ulp_distance(ops_out, ref_out).max()) <= 1
            elif allow_cuda_fp8_rounding_outliers:
                # A valid BF16 reduction can cross an E4M3 boundary for
                # isolated values.
                ulp = fp8_ulp_distance(ref_out, ops_out)
                max_outliers = ulp.numel() // 100_000 + 8
                ok = int(ulp.max()) <= 1
                ok = ok and int((ulp > 0).sum().item()) <= max_outliers
            else:
                # Compare dequantized values with relaxed tolerance.
                if group_size is None:
                    a_deq = a * ref_scales.view(-1, 1)
                    b_deq = b * ops_scales.view(-1, 1)
                else:
                    a_deq = a * ref_scales.repeat_interleave(group_size[1], dim=1)
                    b_deq = b * ops_scales.repeat_interleave(group_size[1], dim=1)
                # NOTE: It is possible that some future test cases trigger this
                # max diff due to precision issues. If such an error is
                # encountered, it's recommended to inspect the differences between
                # all corresponding elements from each tensor (e.g. by looping over
                # them) and checking how many the max diff error shows up on (just
                # a few bad elements should still be considered acceptable).
                ok = torch.allclose(a_deq, b_deq, rtol=5e-2, atol=5e-2)
        assert ok
    if add_residual:
        assert torch.allclose(ref_residual, ops_residual)

    output = torch.empty(x.shape, dtype=quant_dtype, device=x.device)
    if group_size is None:
        scales = torch.empty(
            (x.numel() // x.shape[-1], 1), device=x.device, dtype=torch.float32
        )
        opcheck(
            torch.ops._C.rms_norm_dynamic_per_token_quant,
            (output, x, layer.weight, scales, 1e-5, scale_ub, residual),
        )
    else:
        assert hidden_size % group_size[1] == 0
        num_groups = hidden_size // group_size[1]
        scales = torch.empty(
            (num_groups, num_tokens),
            device=x.device,
            dtype=torch.float32,
        ).transpose(0, 1)
        opcheck(
            torch.ops._C.rms_norm_per_block_quant,
            (
                output,
                x,
                layer.weight,
                scales,
                1e-5,
                scale_ub,
                residual,
                group_size[1],
                True,  # is_scale_transposed
            ),
        )


@pytest.mark.parametrize(
    ("num_tokens", "hidden_size"),
    [
        (0, 4096),
        (16, 2048),
        (16, 4096),
        (260, 4096),
        (9, 4224),
        (16, 5120),
        (16, 7168),
        (16, 8192),
        (8, 12288),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("group_size", [None, [1, 64], [1, 128]])
@torch.inference_mode()
def test_rms_norm_quant_register_resident_tiers(
    default_vllm_config,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    add_residual: bool,
    group_size: list[int] | None,
) -> None:
    """Exercise every register-resident block schedule tier (including partial
    tail warps at H=4224/7168, H=4096 decode/prefill split, and M=0 empty)."""
    set_random_seed(0)
    torch.set_default_device("cuda")
    quant_dtype = current_platform.fp8_dtype()
    layer = RMSNorm(hidden_size, EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)
    scale = 1.0 / hidden_size
    x = torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
    residual = (
        torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
        if add_residual
        else None
    )

    if num_tokens == 0:
        ops_out, ops_scales, ops_residual = ops_impl(
            layer.weight, x, quant_dtype, residual, None, group_size, 0
        )
        assert ops_out.shape == (0, hidden_size)
        return

    ref_out, ref_scales, ref_residual = ref_impl(
        layer, x, quant_dtype, residual, None, group_size
    )
    ops_out, ops_scales, ops_residual = ops_impl(
        layer.weight, x, quant_dtype, residual, None, group_size, 0
    )

    assert torch.allclose(ref_scales, ops_scales, rtol=1e-2, atol=1e-8)
    ulp = fp8_ulp_distance(ref_out, ops_out)
    max_outliers = ulp.numel() // 100_000 + 8
    assert int(ulp.max()) <= 1
    assert int((ulp > 0).sum().item()) <= max_outliers
    if add_residual:
        assert torch.allclose(ref_residual, ops_residual)


@pytest.mark.parametrize("group_size", [None, [1, 128]])
@pytest.mark.parametrize("add_residual", [False, True])
@torch.inference_mode()
def test_rms_norm_quant_unaligned_and_cuda_graph(
    default_vllm_config,
    group_size: list[int] | None,
    add_residual: bool,
) -> None:
    """Verify fallback on unaligned pointers and bit-exact CUDA Graph replay."""
    set_random_seed(0)
    torch.set_default_device("cuda")
    quant_dtype = current_platform.fp8_dtype()
    hidden_size = 4096
    layer = RMSNorm(hidden_size, EPS).to(dtype=torch.bfloat16)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    # 8-byte-aligned but not 16-byte-aligned base pointer offset (and non-8-elem
    # stride) must safely fall back to the existing vec4/scalar path.
    offset = 4 if group_size is not None else 1
    pad = 4 if group_size is not None else 1
    x_buf_u = torch.randn(8, hidden_size + pad, dtype=torch.bfloat16) / hidden_size
    x_unaligned = x_buf_u[:, offset : offset + hidden_size]
    assert x_unaligned.data_ptr() % 16 != 0
    residual_u = (
        torch.randn(8, hidden_size, dtype=torch.bfloat16) / hidden_size
        if add_residual
        else None
    )
    ref_out, ref_scales, ref_res = ref_impl(
        layer, x_unaligned, quant_dtype, residual_u, None, group_size
    )
    ops_out, ops_scales, ops_res = ops_impl(
        layer.weight, x_unaligned, quant_dtype, residual_u, None, group_size, 0
    )
    assert torch.allclose(ref_scales, ops_scales, rtol=1e-2, atol=1e-8)
    assert int(fp8_ulp_distance(ref_out, ops_out).max()) <= 1
    if add_residual:
        assert torch.allclose(ref_res, ops_res)

    # CUDA Graph capture & replay with mutated inputs.
    if not current_platform.is_cuda():
        return
    m = 16
    x_buf = torch.randn(m, hidden_size, dtype=torch.bfloat16) / hidden_size
    r_buf = (
        torch.randn(m, hidden_size, dtype=torch.bfloat16) / hidden_size
        if add_residual
        else None
    )
    out_buf = torch.empty(m, hidden_size, dtype=quant_dtype)
    sc_buf = torch.empty(
        (m, hidden_size // group_size[1] if group_size is not None else 1),
        dtype=torch.float32,
    )

    def run_op(out_t, x_t, sc_t, r_t):
        if group_size is not None:
            torch.ops._C.rms_norm_per_block_quant(
                out_t,
                x_t,
                layer.weight,
                sc_t,
                EPS,
                None,
                r_t,
                group_size[1],
                False,
            )
        else:
            torch.ops._C.rms_norm_dynamic_per_token_quant(
                out_t, x_t, layer.weight, sc_t, EPS, None, r_t
            )

    run_op(out_buf, x_buf, sc_buf, r_buf)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_op(out_buf, x_buf, sc_buf, r_buf)

    for _ in range(5):
        new_x = torch.randn(m, hidden_size, dtype=torch.bfloat16) / hidden_size
        new_r = (
            torch.randn(m, hidden_size, dtype=torch.bfloat16) / hidden_size
            if add_residual
            else None
        )
        x_buf.copy_(new_x)
        if r_buf is not None:
            r_buf.copy_(new_r)
        graph.replay()

        out_ref = torch.empty_like(out_buf)
        sc_ref = torch.empty_like(sc_buf)
        r_ref = new_r.clone() if new_r is not None else None
        run_op(out_ref, new_x, sc_ref, r_ref)
        assert torch.equal(out_buf.view(torch.uint8), out_ref.view(torch.uint8))
        assert torch.equal(sc_buf, sc_ref)
        if r_buf is not None:
            assert torch.equal(r_buf, r_ref)
