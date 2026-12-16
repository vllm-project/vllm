# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-token FP8 GEMM with packed NVFP4 weights and 128x4 swizzled scales."""

from vllm._custom_ops import scaled_fp8_quant
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .base import NvFp4LinearKernel


@triton.jit
def _w4a8(
    X,
    W,
    XS,
    WS,
    GS,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for g in range(K // 16):
        # FP8 MMA needs K=32. Mask the second half for each 16-weight scale.
        lane = tl.arange(0, 32)
        k = g * 16 + lane % 16
        x = tl.load(X + (m[:, None] % M) * K + k[None, :])
        packed = tl.load(W + n[:, None] * STRIDE_W + k[None, :] // 2, n[:, None] < N, 0)
        # Expand E2M1 to E4M3 exactly, including the subnormal 0.5.
        code = (packed >> ((k[None, :] % 2) * 4)) & 15
        mag = code & 7
        bits = tl.where(mag < 2, mag * 48, 48 + mag * 4) | ((code & 8) << 4)
        w = (
            tl.where(lane[None, :] < 16, bits, 0)
            .to(tl.uint8)
            .to(tl.float8e4nv, bitcast=True)
        )
        offset = (
            (n // 128 * tl.cdiv(STRIDE_W, 32) + g // 4) * 512
            + n % 32 * 16
            + n % 128 // 32 * 4
            + g % 4
        )
        scale = tl.load(WS + offset).to(tl.float32)
        acc += tl.dot(x, tl.trans(w)) * scale[None, :]
    scale_x = tl.load(XS + m, m < M, 0) * tl.load(GS)
    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc * scale_x[:, None],
        (m[:, None] < M) & (n[None, :] < N),
    )


class TritonNvFp4FP8LinearKernel(NvFp4LinearKernel):
    """Prefill using the decode kernel's packed NVFP4 weights."""

    @classmethod
    def is_supported(cls, compute_capability=None):
        return current_platform.is_cuda() and current_platform.has_device_capability(
            89
        ), "requires CUDA SM89+"

    @classmethod
    def can_implement(cls, config):
        return True, None

    def process_weights_after_loading(self, layer):
        pass

    def apply_weights(self, layer, x, bias=None):
        x8, scales = scaled_fp8_quant(x.contiguous(), use_per_token_if_dynamic=True)
        m, k = x.shape
        n = layer.output_size_per_partition
        out = x.new_empty((m, n))
        _w4a8[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
            x8,
            layer.weight,
            scales,
            layer.weight_scale,
            layer.weight_global_scale,
            out,
            m,
            n,
            k,
            layer.weight.stride(0),
            64,
            64,
        )
        return out if bias is None else out + bias
