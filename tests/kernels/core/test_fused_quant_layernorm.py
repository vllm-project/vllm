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


MISALIGNED_DTYPES = [torch.bfloat16, torch.float16]
MISALIGNED_LAYOUTS = ["column_slice", "contiguous_offset"]
MISALIGNED_GROUP_SIZES = [None, [1, 128]]
MISALIGNED_NUM_TOKENS = 4
MISALIGNED_HIDDEN = 128


def _vec_alignment(dtype: torch.dtype) -> int:
    return 4 * torch.empty((), dtype=dtype).element_size()


def _assert_misaligned(tensor: torch.Tensor, alignment: int) -> None:
    assert tensor.data_ptr() % alignment != 0, (
        f"expected data_ptr {tensor.data_ptr()} to be misaligned to {alignment}"
    )


def _column_sliced_view(rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    buf = torch.randn(rows, cols + 4, dtype=dtype)
    view = buf[:, 1 : 1 + cols]
    assert view.stride(-1) == 1
    assert view.stride(0) % 4 == 0
    assert not view.is_contiguous()
    _assert_misaligned(view, _vec_alignment(dtype))
    return view


def _contiguous_offset_view(rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    flat = torch.randn(rows * cols + 1, dtype=dtype)
    view = flat[1:].view(rows, cols)
    assert view.is_contiguous()
    assert view.stride(-1) == 1
    assert view.stride(0) % 4 == 0
    _assert_misaligned(view, _vec_alignment(dtype))
    return view


def _make_misaligned_input(
    layout: str, rows: int, cols: int, dtype: torch.dtype
) -> torch.Tensor:
    if layout == "column_slice":
        return _column_sliced_view(rows, cols, dtype)
    assert layout == "contiguous_offset"
    return _contiguous_offset_view(rows, cols, dtype)


def _assert_quant_matches_aligned(
    aligned_out: torch.Tensor,
    aligned_scales: torch.Tensor,
    out: torch.Tensor,
    scales: torch.Tensor,
    quant_dtype: torch.dtype,
    dtype: torch.dtype,
    group_size: list[int] | None,
    aligned_residual: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> None:
    relax_block = group_size is not None and dtype == torch.bfloat16
    if torch.allclose(aligned_scales, scales, rtol=1e-5, atol=1e-6):
        scales_ok = True
    else:
        scales_ok = relax_block and torch.allclose(
            aligned_scales, scales, rtol=1e-2, atol=1e-6
        )
    assert scales_ok

    if quant_dtype == torch.int8:
        assert torch.allclose(aligned_out, out, atol=1)
    else:
        a = aligned_out.to(dtype=torch.float32)
        b = out.to(dtype=torch.float32)
        ok = torch.allclose(a, b, atol=1e-6)
        if not ok:
            ulp = fp8_ulp_distance(aligned_out, out)
            max_outliers = ulp.numel() // 100_000 + 8
            ok = int(ulp.max()) <= 1
            ok = ok and int((ulp > 0).sum().item()) <= max_outliers
        assert ok

    if aligned_residual is not None:
        assert residual is not None
        assert torch.allclose(aligned_residual, residual)


def _run_fused_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    quant_dtype: torch.dtype,
    residual: torch.Tensor | None,
    group_size: list[int] | None,
    out: torch.Tensor | None = None,
    clone_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if residual is not None and clone_residual:
        residual = residual.clone()
    if out is None:
        return ops_impl(weight, x, quant_dtype, residual, None, group_size, 0)

    num_tokens = x.numel() // x.shape[-1]
    if group_size is None:
        scales = torch.empty((num_tokens, 1), device=x.device, dtype=torch.float32)
        torch.ops._C.rms_norm_dynamic_per_token_quant(
            out, x, weight, scales, EPS, None, residual
        )
    else:
        num_groups = x.shape[-1] // group_size[1]
        scales = torch.empty(
            (num_tokens, num_groups), device=x.device, dtype=torch.float32
        )
        torch.ops._C.rms_norm_per_block_quant(
            out,
            x,
            weight,
            scales,
            EPS,
            None,
            residual,
            group_size[1],
            False,
        )
    return out, scales, residual


@pytest.mark.parametrize("layout", MISALIGNED_LAYOUTS)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", MISALIGNED_DTYPES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("group_size", MISALIGNED_GROUP_SIZES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_rms_norm_quant_misaligned_input(
    default_vllm_config,
    layout: str,
    add_residual: bool,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    group_size: list[int] | None,
    device: str,
) -> None:
    set_random_seed(0)
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    x = _make_misaligned_input(layout, MISALIGNED_NUM_TOKENS, MISALIGNED_HIDDEN, dtype)
    weight = torch.randn(MISALIGNED_HIDDEN, dtype=dtype)
    residual = (
        torch.randn(MISALIGNED_NUM_TOKENS, MISALIGNED_HIDDEN, dtype=dtype)
        if add_residual
        else None
    )

    aligned_out, aligned_scales, aligned_residual = _run_fused_quant(
        x.clone(), weight, quant_dtype, residual, group_size
    )
    out, scales, out_residual = _run_fused_quant(
        x, weight, quant_dtype, residual, group_size
    )
    _assert_quant_matches_aligned(
        aligned_out,
        aligned_scales,
        out,
        scales,
        quant_dtype,
        dtype,
        group_size,
        aligned_residual,
        out_residual,
    )


@pytest.mark.parametrize("misaligned_arg", ["weight", "residual", "out"])
@pytest.mark.parametrize("dtype", MISALIGNED_DTYPES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("group_size", MISALIGNED_GROUP_SIZES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_rms_norm_quant_misaligned_weight_residual_out(
    default_vllm_config,
    misaligned_arg: str,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    group_size: list[int] | None,
    device: str,
) -> None:
    set_random_seed(0)
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    x = torch.randn(MISALIGNED_NUM_TOKENS, MISALIGNED_HIDDEN, dtype=dtype)
    weight = torch.randn(MISALIGNED_HIDDEN, dtype=dtype)
    residual = None
    out = None

    if misaligned_arg == "weight":
        weight_buf = torch.randn(MISALIGNED_HIDDEN + 1, dtype=dtype)
        weight = weight_buf[1:]
        assert weight.is_contiguous()
        _assert_misaligned(weight, _vec_alignment(dtype))
    elif misaligned_arg == "residual":
        residual = _contiguous_offset_view(
            MISALIGNED_NUM_TOKENS, MISALIGNED_HIDDEN, dtype
        )
        assert residual.stride(0) % 4 == 0
    else:
        out_alignment = _vec_alignment(quant_dtype)
        out_buf = torch.empty(
            MISALIGNED_NUM_TOKENS * MISALIGNED_HIDDEN + 1, dtype=quant_dtype
        )
        out = out_buf[1:].view(MISALIGNED_NUM_TOKENS, MISALIGNED_HIDDEN)
        assert out.is_contiguous()
        assert out.stride(0) % 4 == 0
        _assert_misaligned(out, out_alignment)

    aligned_weight = weight.clone()
    aligned_residual_in = residual.clone() if residual is not None else None
    aligned_out_buf = (
        torch.empty_like(x, dtype=quant_dtype) if out is not None else None
    )
    # Keep the original residual view so the kernel sees the misaligned pointer.
    clone_residual = misaligned_arg != "residual"

    aligned_out, aligned_scales, aligned_residual = _run_fused_quant(
        x,
        aligned_weight,
        quant_dtype,
        aligned_residual_in,
        group_size,
        aligned_out_buf,
        clone_residual=clone_residual,
    )
    out_result, scales, out_residual = _run_fused_quant(
        x,
        weight,
        quant_dtype,
        residual,
        group_size,
        out,
        clone_residual=clone_residual,
    )
    _assert_quant_matches_aligned(
        aligned_out,
        aligned_scales,
        out_result,
        scales,
        quant_dtype,
        dtype,
        group_size,
        aligned_residual,
        out_residual,
    )
