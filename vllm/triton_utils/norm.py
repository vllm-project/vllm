# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.triton_utils import tl, triton


@triton.jit
def rms_normalize(x, size, eps, DIVIDE_BY_RMS: tl.constexpr = False):
    IS_FP16: tl.constexpr = x.dtype == tl.float16
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / size + eps
    if not IS_FP16 and mean_sq == float("inf"):
        # Leave headroom for the sum of squares even at the FP32 limit.
        SCALE: tl.constexpr = 2.0**-80
        x = x * SCALE
        mean_sq = tl.sum(x * x, axis=0) / size + (eps * SCALE) * SCALE
    return x / tl.sqrt(mean_sq) if DIVIDE_BY_RMS else x * tl.rsqrt(mean_sq)
