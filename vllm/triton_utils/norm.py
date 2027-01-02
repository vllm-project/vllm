# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.triton_utils import tl, triton


@triton.jit
def rms_norm_stats(x, size, eps):
    """Return scaled inputs, their epsilon-adjusted mean square, and the scale."""
    IS_FP16: tl.constexpr = x.dtype == tl.float16
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / size + eps
    scale = 1.0
    if not IS_FP16 and mean_sq == float("inf"):
        # Leave headroom for the sum of squares even at the FP32 limit.
        scale = 2.0**-80
        x = x * scale
        mean_sq = tl.sum(x * x, axis=0) / size + (eps * scale) * scale
    return x, mean_sq, scale


@triton.jit
def rms_normalize(x, size, eps, DIVIDE_BY_RMS: tl.constexpr = False):
    x, mean_sq, _ = rms_norm_stats(x, size, eps)
    return x / tl.sqrt(mean_sq) if DIVIDE_BY_RMS else x * tl.rsqrt(mean_sq)
