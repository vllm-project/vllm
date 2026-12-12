# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native gfx950 MXFP6 W6A16 linear (`RocmMxfp6LinearKernel`) against the
emulation path it replaces (`dequant_mxfp6` + `F.linear`)."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx942

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm()
    or not (current_platform.supports_mx() or on_gfx942()),
    reason="native MXFP6 linear requires gfx942 or gfx95x",
)

from vllm.model_executor.kernels.linear.mxfp6 import (  # noqa: E402
    MxFp6LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp6.rocm_native import (  # noqa: E402
    RocmMxfp6LinearKernel,
    _dequant,
    repack_mxfp6_weight,
)
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import (  # noqa: E402
    dequant_mxfp6,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
)

FORMATS = [
    (kMxfp6E2M3Static, "fp6_e2m3", "e2m3"),
    (kMxfp6E3M2Static, "fp6_e3m2", "e3m2"),
]


def _pack(codes: torch.Tensor) -> torch.Tensor:
    """[n, k] FP6 codes -> [n, 3k/4] bytes, four codes per three bytes."""
    n, k = codes.shape
    codes = codes.view(n, k // 4, 4)
    word = codes[..., 0] | codes[..., 1] << 6 | codes[..., 2] << 12
    word |= codes[..., 3] << 18
    packed = torch.stack([word & 0xFF, word >> 8 & 0xFF, word >> 16], dim=-1)
    return packed.to(torch.uint8).reshape(n, k // 4 * 3)


def _random_mxfp6(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every FP6 code, packed four per three bytes, and E8M0 scales."""
    codes = torch.randint(0, 64, (n, k), dtype=torch.int32, device="cuda")
    scale = torch.randint(118, 130, (n, k // 32), dtype=torch.uint8, device="cuda")
    return _pack(codes), scale


@pytest.mark.parametrize("quant_key,quant_dtype,fmt", FORMATS)
def test_dequant_bit_exact(quant_key, quant_dtype, fmt):
    """The repacked tiles dequantize to exactly the emulation's weight."""
    weight, scale = _random_mxfp6(1000, 1056)
    w, s = repack_mxfp6_weight(weight, scale)
    ref = dequant_mxfp6(weight, scale, torch.bfloat16, quant_dtype)
    torch.testing.assert_close(_dequant(w, s, 1000, 1056, fmt), ref, atol=0, rtol=0)


@pytest.mark.parametrize("quant_key,quant_dtype,fmt", FORMATS)
def test_dequant_every_code_and_scale(quant_key, quant_dtype, fmt):
    """Row s holds every FP6 code under E8M0 s, for every finite scale
    (2^-127 to 2^127; 255 encodes NaN)."""
    codes = torch.arange(64, dtype=torch.int32, device="cuda").repeat(255, 4)
    scale = torch.arange(255, device="cuda").to(torch.uint8)[:, None].repeat(1, 8)
    weight = _pack(codes)
    w, s = repack_mxfp6_weight(weight, scale)
    ref = dequant_mxfp6(weight, scale, torch.bfloat16, quant_dtype)
    torch.testing.assert_close(_dequant(w, s, 255, 256, fmt), ref, atol=0, rtol=0)


@pytest.mark.parametrize("quant_key,quant_dtype,fmt", FORMATS)
@pytest.mark.parametrize("m", [1, 16, 20, 32, 33, 64, 65, 128, 200, 256, 257])
@pytest.mark.parametrize(
    "n,k",
    [(1000, 512), (1000, 1056), (1000, 5120), (1000, 8192)]
    + [(6144, 512), (6144, 768), (16384, 512)],
)
def test_linear_matches_emulation(quant_key, quant_dtype, fmt, m, n, k):
    """The shapes reach each branch of `_mfma_cfg` (including its KW
    reduction) with full and partial M tiles, plus the dequant + GEMM path
    (M > 256), ragged N, and K padded to the 256-wide tile."""
    weight, scale = _random_mxfp6(n, k)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    w_ref = dequant_mxfp6(weight, scale, torch.bfloat16, quant_dtype).float()

    kernel = RocmMxfp6LinearKernel(MxFp6LinearLayerConfig(weight_quant_key=quant_key))
    kernel.process_weights_after_loading(layer)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    out = kernel.apply_weights(layer, x)
    ref = (x.float() @ w_ref.T).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
