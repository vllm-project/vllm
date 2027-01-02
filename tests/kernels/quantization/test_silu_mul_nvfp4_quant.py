# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from tests.kernels.quantization.nvfp4_utils import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    dequantize_nvfp4_to_dtype,
)
from vllm._custom_ops import scaled_fp4_quant
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_random_seed

if not current_platform.has_device_capability(100):
    pytest.skip(
        reason="Nvfp4 Requires compute capability of 10 or above.",
        allow_module_level=True,
    )

FP4_DTYPE = torch.uint8
FP8_DTYPE = current_platform.fp8_dtype()

DTYPES = [torch.float16, torch.bfloat16]
# (M, 2 * K). K = 48, 80 and 3696 (Qwen2.5-72B down_proj at TP=8) are 16 mod 32, so
# the NVFP4 linear pads K.
SHAPES = [
    (128, 256),
    (128, 128),
    (256, 256),
    (256, 128),
    (1, 256),
    (64, 256),
    (1, 96),
    (5, 96),
    (130, 96),
    (130, 160),
    (2, 7392),
]
BLOCK_SIZE = 16


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@torch.inference_mode()
def test_silu_mul_nvfp4_quant(
    default_vllm_config,
    dtype: torch.dtype,
    shape: tuple[int, int],
) -> None:
    set_random_seed(42)
    device = "cuda:0"
    torch.set_default_device(device)

    x = torch.randn(shape, dtype=dtype)

    # ref op, rounded once from fp32 like the kernel, and quantized into the K-padded
    # buffer that the CUTLASS NVFP4 linear uses
    ref_output = SiluAndMul().forward_native(x.float()).to(dtype)
    k = ref_output.shape[1]
    ref_global_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / torch.abs(
        ref_output
    ).max().to(torch.float32)
    ref_output_quant, ref_block_scale = scaled_fp4_quant(
        ref_output, ref_global_scale, padded_n=round_up(k, 32)
    )

    # fused op, into an output holding stale bytes as under torch.compile buffer reuse
    fused_output_quant = torch.full_like(ref_output_quant, 0xFF)
    fused_block_scale = torch.empty_like(ref_block_scale)
    torch.ops._C.silu_and_mul_nvfp4_quant(
        fused_output_quant, fused_block_scale, x, ref_global_scale
    )

    # check dtype
    assert ref_output_quant.dtype == FP4_DTYPE
    assert fused_output_quant.dtype == FP4_DTYPE
    assert ref_output_quant.shape == fused_output_quant.shape

    assert ref_block_scale.dtype == FP8_DTYPE
    assert fused_block_scale.dtype == FP8_DTYPE
    assert ref_block_scale.shape == fused_block_scale.shape

    # check K padding: zero data beyond K
    assert not fused_output_quant[:, k // 2 :].any()

    # check dequantized output
    ref_output_dequant = dequantize_nvfp4_to_dtype(
        ref_output_quant, ref_block_scale, ref_global_scale, dtype, device
    )
    fused_output_dequant = dequantize_nvfp4_to_dtype(
        fused_output_quant, fused_block_scale, ref_global_scale, dtype, device
    )

    atol, rtol = 3e-1, 3e-1
    torch.testing.assert_close(
        ref_output_dequant, fused_output_dequant, atol=atol, rtol=rtol
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(90, 160), (1, 160), (130, 96), (128, 256)])
@torch.inference_mode()
def test_silu_mul_nvfp4_quant_scale_padding_initialized(
    default_vllm_config,
    dtype: torch.dtype,
    shape: tuple[int, int],
) -> None:
    """The kernel must overwrite dirty scale padding (rows and columns)
    without relying on a zero-initialized allocation."""
    set_random_seed(42)
    device = "cuda:0"
    torch.set_default_device(device)

    m, two_d = shape
    d = two_d // 2
    round_up = lambda x, y: (x + y - 1) // y * y
    rounded_m = round_up(m, 128)
    rounded_scale_n = round_up(d // BLOCK_SIZE, 4)

    x = torch.randn(shape, dtype=dtype)
    global_scale = torch.tensor(1.0, dtype=torch.float32)

    out = torch.empty((m, d // 2), dtype=FP4_DTYPE)
    out_scale = torch.full(
        (rounded_m, rounded_scale_n // 4), 0x7F7F7F7F, dtype=torch.int32
    )
    torch.ops._C.silu_and_mul_nvfp4_quant(out, out_scale, x, global_scale)

    tmp = out_scale.view(FP8_DTYPE).reshape(
        1, rounded_m // 128, rounded_scale_n // 4, 32, 4, 4
    )
    full_scale = tmp.permute(0, 1, 4, 3, 2, 5).reshape(rounded_m, rounded_scale_n)
    full_scale = full_scale.to(torch.float32)

    assert torch.count_nonzero(full_scale[m:, :]) == 0
    assert torch.count_nonzero(full_scale[:m, d // BLOCK_SIZE :]) == 0
    # Valid entries must have been written (no leftover 0x7F == NaN fill).
    assert not torch.isnan(full_scale[:m, : d // BLOCK_SIZE]).any()


@torch.inference_mode()
def test_silu_mul_nvfp4_quant_rejects_oversized_grid_y(default_vllm_config) -> None:
    """Widths requiring grid.y > 65535 must fail with a host shape guard."""
    k = 1 << 29  # 33,554,432 packs / 512 threads = 65,536 blocks
    free, _ = torch.accelerator.get_memory_info()
    if free < 4 * (1024**3):
        pytest.skip("not enough free device memory")

    device = "cuda:0"
    x = torch.empty((1, 2 * k), dtype=torch.bfloat16, device=device)
    out = torch.empty((1, k // 2), dtype=FP4_DTYPE, device=device)
    sf = torch.empty((128, 1), dtype=torch.int32, device=device).view(FP8_DTYPE)
    gscale = torch.ones((1,), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match=r"grid\.y"):
        torch.ops._C.silu_and_mul_nvfp4_quant(out, sf, x, gscale)
