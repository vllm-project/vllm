# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm._custom_ops as ops
from tests.kernels.quant_utils import (
    FP8_DTYPE,
    ref_dynamic_per_tensor_fp8_quant,
    ref_dynamic_per_token_quant,
)
from tests.kernels.utils import opcheck
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    get_fp8_min_max,
    scaled_quantize,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DTYPES = [torch.bfloat16, torch.float]
HIDDEN_SIZES = [17, 1024, 1025, 1026, 5137, 8193]
NUM_TOKENS = [1, 7, 4096]
SCALE_UBS = [True, False]
SEEDS = [0]


def opcheck_fp8_quant(
    output,
    input,
    scale=None,
    scale_ub=None,
    use_per_token_if_dynamic=False,
    group_shape=None,
):
    if scale is not None:
        opcheck(
            torch.ops._C.static_scaled_fp8_quant,
            (output, input, scale, group_shape),
        )
    elif use_per_token_if_dynamic:
        scale = torch.empty(
            (input.shape[0], 1), device=input.device, dtype=torch.float32
        )
        opcheck(
            torch.ops._C.dynamic_per_token_scaled_fp8_quant,
            (output, input, scale, scale_ub),
        )
    else:
        scale = torch.empty(
            (input.numel() // input.shape[-1], 1),
            device=input.device,
            dtype=torch.float32,
        )
        opcheck(torch.ops._C.dynamic_scaled_fp8_quant, (output, input, scale))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("do_scale_ub", SCALE_UBS)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_dynamic_per_token_fp8_quant(
    num_tokens: int, hidden_size: int, dtype: torch.dtype, do_scale_ub: bool, seed: int
) -> None:
    set_random_seed(seed)

    x = (
        torch.rand(num_tokens, hidden_size, dtype=dtype, device="cuda") + 1e-6
    )  # avoid nans

    scale_ub = (
        torch.mean(x).to(dtype=torch.float32, device="cuda") if do_scale_ub else None
    )
    ref_out, ref_scales = ref_dynamic_per_token_quant(x, FP8_DTYPE, scale_ub)
    ops_out, ops_scales = ops.scaled_fp8_quant(
        x, scale_ub=scale_ub, use_per_token_if_dynamic=True
    )

    torch.testing.assert_close(ref_scales, ops_scales)
    torch.testing.assert_close(
        ref_out.to(dtype=torch.float32), ops_out.to(dtype=torch.float32)
    )

    opcheck_fp8_quant(ops_out, x, None, scale_ub, use_per_token_if_dynamic=True)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant(
    num_tokens: int, hidden_size: int, dtype: torch.dtype, seed: int
) -> None:
    set_random_seed(seed)

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="cuda")

    ref_out, ref_scale = ref_dynamic_per_tensor_fp8_quant(x)
    ops_out, ops_scale = ops.scaled_fp8_quant(x)

    torch.testing.assert_close(ref_scale, ops_scale)
    torch.testing.assert_close(
        ref_out.to(dtype=torch.float32), ops_out.to(dtype=torch.float32)
    )

    opcheck_fp8_quant(ops_out, x)


@pytest.mark.parametrize("pad", [8, 16])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant_strided_input(
    pad: int, dtype: torch.dtype, seed: int
) -> None:
    """Non-contiguous rows take the strided abs-max kernel; contiguous rows take
    the flat one. Both must produce exactly the same scale and bytes.

    pad=8 (16 B for bf16) leaves rows misaligned for 32 B vector loads, pad=16
    keeps them aligned but non-contiguous.
    """
    set_random_seed(seed)
    num_tokens, hidden_size = 64, 4096

    full = torch.rand(num_tokens, hidden_size + pad, dtype=dtype, device="cuda")
    x = full[:, :hidden_size]
    assert not x.is_contiguous()

    ops_out, ops_scale = ops.scaled_fp8_quant(x)
    flat_out, flat_scale = ops.scaled_fp8_quant(x.contiguous())
    assert torch.equal(ops_scale, flat_scale)
    assert torch.equal(ops_out.view(torch.uint8), flat_out.view(torch.uint8))

    ref_out, ref_scale = ref_dynamic_per_tensor_fp8_quant(x)
    assert torch.equal(ref_scale, ops_scale)
    assert torch.equal(ref_out.view(torch.uint8), ops_out.view(torch.uint8))


@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant_all_zero(dtype: torch.dtype) -> None:
    """An all-zero input has a zero scale, which must not turn into NaN."""
    x = torch.zeros(7, 1024, dtype=dtype, device="cuda")
    out, scale = ops.scaled_fp8_quant(x)
    assert torch.count_nonzero(out.view(torch.uint8)) == 0
    assert torch.count_nonzero(out.float() * scale) == 0


@pytest.mark.parametrize("backend", ["native", "cuda"])
@torch.inference_mode()
def test_quantfp8_per_tensor_ignores_padding_rows(default_vllm_config, backend) -> None:
    """Undefined CUDA graph padding rows must not set the scale of the real rows."""
    x = torch.ones(8, 1024, dtype=torch.bfloat16, device="cuda")
    x[:3] = float("inf")
    is_padding = torch.arange(8, device="cuda") < 3

    quant = QuantFP8(static=False, group_shape=GroupShape.PER_TENSOR)
    forward = getattr(quant, f"forward_{backend}")
    with set_forward_context(None, default_vllm_config, is_padding=is_padding):
        _, scale = forward(x)
        # The mask describes other rows than these, so it must not hide them.
        _, unmasked_scale = forward(x[3:6])

    expected = pytest.approx(1 / get_fp8_min_max()[1])
    assert scale.item() == expected
    assert unmasked_scale.item() == expected


# Regression test for a case with large activations where an int32 index cannot
# represent the number of elements.
@torch.inference_mode()
@pytest.mark.parametrize("seed", SEEDS)
def test_fp8_quant_large(seed: int) -> None:
    set_random_seed(seed)

    num_tokens = 1024000  # Mistral-Nemo's max_position_embeddings
    hidden_size = 1152  # Smallest hidden_size to reproduce the error
    dtype = torch.bfloat16

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="cuda")
    ref_out, scale = ref_dynamic_per_tensor_fp8_quant(x)
    ops_out, _ = ops.scaled_fp8_quant(x, scale)

    # Minimize memory footprint in this test by freeing x and upconverting
    # the outputs in place. (torch.allclose does not support fp8)
    del x
    ref_out = ref_out.to(dtype=dtype)
    ops_out = ops_out.to(dtype=dtype)

    torch.testing.assert_close(ref_out, ops_out)


# Test static FP8 quantization with 2D group scales
GROUP_SHAPES_2D = [
    (-1, -1),  # Per-tensor
    (-1, 1),  # Per-channel
    (1, -1),  # Per-token
    (-1, 128),  # Per-head quantization
    (1, 128),  # DeepSeek-style per-token-per-group (group_m=1, group_n=128)
    (128, 128),  # DeepSeek-style block quantization
    (1, 64),  # Smaller group size
    (1, 16),  # Small group (scalar path in kernel)
    (4, 256),  # Non-trivial both dimensions
]
# Use sizes divisible by all group shapes
NUM_TOKENS_GROUP = [128, 512]
HIDDEN_SIZES_GROUP = [256, 1024, 2048]


@pytest.mark.parametrize("num_tokens", NUM_TOKENS_GROUP)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES_GROUP)
@pytest.mark.parametrize("group_shape", GROUP_SHAPES_2D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_static_fp8_quant_group_2d(
    num_tokens: int,
    hidden_size: int,
    group_shape: tuple[int, int],
    dtype: torch.dtype,
    seed: int,
) -> None:
    """Test static FP8 quantization with 2D group scales using scaled_quantize."""
    # Normalize group_shape (-1 means full extent)
    norm_group_m = num_tokens if group_shape[0] == -1 else group_shape[0]
    norm_group_n = hidden_size if group_shape[1] == -1 else group_shape[1]

    # Skip if sizes are not divisible by group shape
    if num_tokens % norm_group_m != 0 or hidden_size % norm_group_n != 0:
        pytest.skip(
            f"Skipping: ({num_tokens}, {hidden_size}) not divisible by "
            f"group_shape ({group_shape[0]}, {group_shape[1]})"
        )

    set_random_seed(seed)

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="cuda")
    ref_out, scale = scaled_quantize(
        x,
        GroupShape(*group_shape),
        current_platform.fp8_dtype(),
        compute_dtype=torch.float32,
    )
    ops_out, ops_scale = ops.scaled_fp8_quant(x, scale=scale, group_shape=group_shape)

    torch.testing.assert_close(scale, ops_scale)
    torch.testing.assert_close(ref_out.float(), ops_out.float(), rtol=1.2e-1, atol=1e-5)

    opcheck_fp8_quant(ops_out, x, scale=scale)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS_GROUP)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES_GROUP)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("group_shape", [(1, -1), (-1, 1)])  # per-token, per-channel
@torch.inference_mode()
def test_static_fp8_quant_1d_scale(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    seed: int,
    group_shape: tuple[int, int],
) -> None:
    """Test static FP8 quantization with 1D scale (per-token or per-channel)."""
    set_random_seed(seed)

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="cuda")
    ref_out, scale_2d = scaled_quantize(
        x, GroupShape(*group_shape), FP8_DTYPE, compute_dtype=torch.float32
    )

    # Flatten scale to 1D for testing 1D scale path
    scale_1d = scale_2d.flatten()
    ops_out, ops_scale = ops.scaled_fp8_quant(
        x, scale=scale_1d, group_shape=group_shape
    )

    torch.testing.assert_close(scale_1d, ops_scale)
    torch.testing.assert_close(ref_out.float(), ops_out.float(), rtol=0.12, atol=0.0)

    opcheck_fp8_quant(ops_out, x, scale=scale_1d, group_shape=group_shape)


@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_scaled_fp8_quant_empty_batch(dtype: torch.dtype) -> None:
    """Empty (0-token) batches must not launch zero-sized grids or poison CUDA."""
    x = torch.empty((0, 128), dtype=dtype, device="cuda")

    # Dynamic per-tensor (contiguous flat path, strided path, and scale zeroing)
    out, scale = ops.scaled_fp8_quant(x)
    assert out.shape == (0, 128)
    assert out.dtype == FP8_DTYPE
    assert scale.shape == (1,)
    assert torch.equal(scale, torch.zeros_like(scale))

    dirty_scale = torch.full((1,), 42.0, dtype=torch.float32, device="cuda")
    torch.ops._C.dynamic_scaled_fp8_quant(out, x, dirty_scale)
    assert torch.equal(dirty_scale, torch.zeros_like(dirty_scale))

    strided_buf = torch.empty((0, 144), dtype=dtype, device="cuda")
    x_strided = strided_buf[:, :128]
    out_s, scale_s = ops.scaled_fp8_quant(x_strided)
    assert out_s.shape == (0, 128)
    assert torch.equal(scale_s, torch.zeros_like(scale_s))

    # Dynamic per-token (with and without scale_ub)
    scale_ub = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    for ub in (None, scale_ub):
        out_pt, scales_pt = ops.scaled_fp8_quant(
            x, scale_ub=ub, use_per_token_if_dynamic=True
        )
        assert out_pt.shape == (0, 128)
        assert scales_pt.shape == (0, 1)

    # Static per-tensor, 1D per-token, 1D per-channel, and 2D group scales
    static_cases = [
        (torch.tensor([1.0], dtype=torch.float32, device="cuda"), None),
        (torch.empty((0,), dtype=torch.float32, device="cuda"), (1, -1)),
        (torch.ones((128,), dtype=torch.float32, device="cuda"), (-1, 1)),
        (torch.empty((0, 1), dtype=torch.float32, device="cuda"), (1, 128)),
    ]
    for s, group_shape in static_cases:
        out_st, _ = ops.scaled_fp8_quant(x, scale=s, group_shape=group_shape)
        assert out_st.shape == (0, 128)
        assert out_st.dtype == FP8_DTYPE

    # Verify the CUDA stream is not poisoned by a zero-grid launch.
    torch.randn((4, 4), device="cuda")
    torch.accelerator.synchronize()
