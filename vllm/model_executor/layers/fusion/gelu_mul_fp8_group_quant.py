# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GeluAndMul (erf GELU) fused with dynamic 1x128 group FP8 quantization.

On ROCm the native ``GeluAndMul`` computes the erf GELU (``approximate="tanh"``
falls back to ``"none"`` there), and Inductor compiles it into a kernel that
writes ``gelu(gate) * up`` as BF16. An FP8 block-scaled linear with dynamic
1x128 activation groups then reads that tensor back and quantizes it (AITER's
``per_1x128``). This kernel reads ``gate_up`` once and writes the FP8 tensor and
its scales: ``2N + N + N / 32`` bytes per row instead of
``2N + 2N + 2N + N + N / 32``.

It follows the unfused path operation for operation:

- the GELU is ``(0.5 * a) * (erf(a * 0.7071067811865476) + 1)`` in fp32 from the
  BF16 inputs, as Inductor computes ``F.gelu(a) * b``;
- the product is rounded to BF16 before the group amax, as the quant kernel
  reads it;
- the quant takes the group's amax with a floor of 1e-10, the scale
  ``amax * (1 / fp8_max)``, and converts ``value * (1 / scale)`` with
  round-to-nearest-even.

On gfx942 (``float8_e4m3fnuz``) the FP8 bytes and the scales are identical to
the two kernels it replaces. The scales are row-major, ``(M, N // 128)``
contiguous: the layout AITER's block-scaled GEMMs read.
"""

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op

GROUP_SIZE = 128

# (rows up to, (BLOCK_M, BLOCK_N, num_warps)): the fastest launch per row
# count on MI300X, M from 1 to 16,384 at N = 21,504.
_CONFIGS: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (64, (1, 512, 4)),
    (1024, (1, 1024, 4)),
    (1 << 62, (1, 1024, 1)),
)


@triton.jit
def _gelu_mul_fp8_group_quant_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    N,
    stride_xm,
    stride_qm,
    stride_sm,
    FP8_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    NG: tl.constexpr = BLOCK_N // GROUP

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < M
    mask = row_ok[:, None] & (cols[None, :] < N)
    rows64 = rows.to(tl.int64)

    x_offs = rows64[:, None] * stride_xm + cols[None, :]
    a = tl.load(x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + x_offs + N, mask=mask, other=0.0).to(tl.float32)

    # Inductor's expression for F.gelu(a) * b (libdevice erf), operation for
    # operation, stored as BF16 like the unfused kernel.
    g = (a * 0.5) * (tldevice.erf(a * 0.7071067811865476) + 1.0)
    y = (g * b).to(tl.bfloat16).to(tl.float32)

    y3 = tl.reshape(y, (BLOCK_M, NG, GROUP))
    amax = tl.maximum(tl.max(tl.abs(y3), axis=2), 1e-10)
    scale = amax * (1.0 / FP8_MAX)
    inv = 1.0 / scale
    q3 = y3 * inv[:, :, None]
    q = tl.reshape(q3, (BLOCK_M, BLOCK_N)).to(q_ptr.dtype.element_ty)

    q_offs = rows64[:, None] * stride_qm + cols[None, :]
    tl.store(q_ptr + q_offs, q, mask=mask)

    gcols = pid_n * NG + tl.arange(0, NG)
    s_offs = rows64[:, None] * stride_sm + gcols[None, :]
    s_mask = row_ok[:, None] & (gcols[None, :] < tl.cdiv(N, GROUP))
    tl.store(s_ptr + s_offs, scale, mask=s_mask)


def _config(m: int) -> tuple[int, int, int]:
    for limit, cfg in _CONFIGS:
        if m <= limit:
            return cfg
    return _CONFIGS[-1][1]


def _gelu_mul_fp8_group_quant_impl(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.dtype == torch.bfloat16 and x.stride(1) == 1
    M, N2 = x.shape
    N = N2 // 2
    assert N % GROUP_SIZE == 0
    fp8_dtype = current_platform.fp8_dtype()
    q = torch.empty((M, N), dtype=fp8_dtype, device=x.device)
    s = torch.empty((M, N // GROUP_SIZE), dtype=torch.float32, device=x.device)
    if M == 0:
        return q, s
    block_m, block_n, num_warps = _config(M)
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m))
    _gelu_mul_fp8_group_quant_kernel[grid](
        x,
        q,
        s,
        M,
        N,
        x.stride(0),
        q.stride(0),
        s.stride(0),
        FP8_MAX=float(torch.finfo(fp8_dtype).max),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        GROUP=GROUP_SIZE,
        num_warps=num_warps,
    )
    return q, s


def _gelu_mul_fp8_group_quant_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N2 = x.shape
    N = N2 // 2
    return (
        torch.empty((M, N), dtype=current_platform.fp8_dtype(), device=x.device),
        torch.empty((M, N // GROUP_SIZE), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    op_name="gelu_mul_fp8_group_quant",
    op_func=_gelu_mul_fp8_group_quant_impl,
    mutates_args=[],
    fake_impl=_gelu_mul_fp8_group_quant_fake,
)


def gelu_mul_fp8_group128_quant(x: torch.Tensor, linear) -> QuantizedActivation:
    """gelu(x[..., :d]) * x[..., d:] (erf GELU) quantized to FP8 with dynamic
    1x128 group scales, row-major."""
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    q, scale = torch.ops.vllm.gelu_mul_fp8_group_quant(x.view(-1, x.shape[-1]))
    return QuantizedActivation(
        data=q.view(out_shape),
        scale=scale.view(out_shape[:-1] + (d // GROUP_SIZE,)),
        orig_dtype=x.dtype,
        orig_shape=torch.Size(out_shape),
        quant_key=kFp8Dynamic128Sym,
    )
