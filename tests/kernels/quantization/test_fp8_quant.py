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


@pytest.mark.parametrize("hidden_size", [64, 128, 512, 2048, 4096, 7168, 12288, 24576])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("do_scale_ub", SCALE_UBS)
@torch.inference_mode()
def test_dynamic_per_token_fp8_quant_fast_paths(
    hidden_size: int, dtype: torch.dtype, do_scale_ub: bool
) -> None:
    """Cover sub-warp (<=512), single-pass register (<=16384), and streaming
    (>16384) fast paths against exact PyTorch reference."""
    set_random_seed(0)
    num_tokens = 33 if hidden_size <= 8192 else 7
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")
    scale_ub = (
        torch.tensor(0.5, dtype=torch.float32, device="cuda") if do_scale_ub else None
    )
    ref_out, ref_scales = ref_dynamic_per_token_quant(x, FP8_DTYPE, scale_ub)
    ops_out, ops_scales = ops.scaled_fp8_quant(
        x, scale_ub=scale_ub, use_per_token_if_dynamic=True
    )
    torch.testing.assert_close(ref_scales, ops_scales)
    torch.testing.assert_close(ref_out.float(), ops_out.float())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_dynamic_per_token_fp8_quant_edge_cases(dtype: torch.dtype) -> None:
    """Verify non-contiguous strided inputs, all-zero rows, and empty M=0."""
    set_random_seed(0)
    for pad in (8, 16):
        full = torch.randn(19, 512 + pad, dtype=dtype, device="cuda")
        x = full[:, :512]
        assert not x.is_contiguous()
        ops_out, ops_scales = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        contig_out, contig_scales = ops.scaled_fp8_quant(
            x.contiguous(), use_per_token_if_dynamic=True
        )
        assert torch.equal(ops_scales, contig_scales)
        assert torch.equal(ops_out.view(torch.uint8), contig_out.view(torch.uint8))

    # All-zero tokens must produce finite scales and zero bytes (no NaNs).
    xz = torch.zeros(17, 4096, dtype=dtype, device="cuda")
    qz, sz = ops.scaled_fp8_quant(xz, use_per_token_if_dynamic=True)
    assert torch.count_nonzero(qz.view(torch.uint8)) == 0
    assert torch.isfinite(sz).all()

    # Empty M=0 batch must return cleanly across all three entry points.
    x0 = torch.empty((0, 128), dtype=dtype, device="cuda")
    q0_tok, s0_tok = ops.scaled_fp8_quant(x0, use_per_token_if_dynamic=True)
    assert q0_tok.shape == (0, 128) and s0_tok.shape == (0, 1)
    q0_stat, _ = ops.scaled_fp8_quant(
        x0, scale=torch.tensor([1.0], dtype=torch.float32, device="cuda")
    )
    assert q0_stat.shape == (0, 128)
    q0_ten, s0_ten = ops.scaled_fp8_quant(x0)
    assert q0_ten.shape == (0, 128) and s0_ten.item() == 0.0


@pytest.mark.parametrize("hidden_size", [128, 4096, 7168])
@torch.inference_mode()
def test_dynamic_per_token_fp8_quant_cudagraph_and_batch_invariance(
    hidden_size: int,
) -> None:
    """Verify CUDA Graph replay determinism and batch-size invariance."""
    set_random_seed(0)
    x = torch.randn(128, hidden_size, dtype=torch.bfloat16, device="cuda")
    ref_out, ref_scales = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)

    for m in (1, 16):
        sub_out, sub_scales = ops.scaled_fp8_quant(
            x[:m].clone(), use_per_token_if_dynamic=True
        )
        assert torch.equal(sub_scales, ref_scales[:m])
        assert torch.equal(sub_out.view(torch.uint8), ref_out[:m].view(torch.uint8))

    out_g = torch.empty_like(ref_out)
    scales_g = torch.empty_like(ref_scales)
    # Warmup before capture
    torch.ops._C.dynamic_per_token_scaled_fp8_quant(out_g, x, scales_g, None)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops._C.dynamic_per_token_scaled_fp8_quant(out_g, x, scales_g, None)
    for _ in range(10):
        out_g.zero_()
        scales_g.zero_()
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(scales_g, ref_scales)
        assert torch.equal(out_g.view(torch.uint8), ref_out.view(torch.uint8))
