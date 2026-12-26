# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def query_quant_backend(linears: list[torch.nn.Module]) -> str | None:
    if not current_platform.is_cuda():
        return None
    from vllm.model_executor.kernels.linear.fp8.deep_gemm import (
        DeepGemmFp8BlockLinearKernel,
    )
    from vllm.model_executor.kernels.linear.fp8.flashinfer import (
        FlashInferFp8DeepGemmDynamicBlockLinearKernel,
    )

    if any(get_input_quant_key(linear) != kFp8Dynamic128Sym for linear in linears):
        return None
    kernels = {
        type(getattr(getattr(linear, "quant_method", None), "fp8_linear", None))
        for linear in linears
    }
    if kernels == {DeepGemmFp8BlockLinearKernel}:
        return "deep_gemm"
    if kernels == {FlashInferFp8DeepGemmDynamicBlockLinearKernel}:
        return "flashinfer"
    return None


@triton.jit
def _q_kv_norm_quant_kernel(
    q,
    kv,
    qw,
    kvw,
    qo,
    kvo,
    scales,
    q_stride,
    kv_stride,
    scale_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    PACKED: tl.constexpr,
    PDL: tl.constexpr,
    FLASHINFER: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    if tl.program_id(1) == 0:
        size = Q_SIZE
        x_ptr, w_ptr = q + row * q_stride, qw
    else:
        size = KV_SIZE
        x_ptr, w_ptr = kv + row * kv_stride, kvw
    weight = tl.load(w_ptr + cols, cols < size, 0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + cols, cols < size, 0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, 0) / size + eps)
    y = x * rrms * weight
    if tl.program_id(1) == 0:
        # Match the materialized BF16/FP16 normalization before quantization.
        y = y.to(q.dtype.element_ty).to(tl.float32)
        grouped = tl.reshape(y, (BLOCK // 128, 128))
        amax = tl.max(tl.abs(grouped), 1)
        if FLASHINFER:
            inv_scale = 448.0 / tl.maximum(amax, 1e-10)
            scale = 1.0 / inv_scale
        else:
            amax = tl.maximum(amax, 1e-10)
            scale = tl.div_rn(amax, 448.0)
            if USE_UE8M0:
                scale = tl.maximum(scale, 1e-10)
                bits = scale.to(tl.uint32, bitcast=True)
                exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
                scale = (exponent << 23).to(tl.float32, bitcast=True)
            inv_scale = tl.div_rn(1.0, scale)
        quantized = tl.clamp(grouped * inv_scale[:, None], -448.0, 448.0)
        tl.store(
            qo + row * Q_SIZE + cols, tl.reshape(quantized, (BLOCK,)), cols < Q_SIZE
        )
        if PACKED:
            groups = tl.arange(0, BLOCK // 128)
            exponent = tl.where(groups < Q_SIZE // 128, exponent, 0)
            packed = tl.reshape(exponent, (BLOCK // 512, 4))
            shifts = tl.arange(0, 4) * 8
            packed = tl.sum(packed << shifts[None, :], 1)
            packs = tl.arange(0, BLOCK // 512)
            tl.store(
                scales + row + packs * scale_stride,
                packed,
                packs < triton.cdiv(Q_SIZE, 512),
            )
        else:
            groups = tl.arange(0, BLOCK // 128)
            tl.store(
                scales + row + groups * scale_stride, scale, groups < Q_SIZE // 128
            )
    else:
        tl.store(kvo + row * KV_SIZE + cols, y, cols < KV_SIZE)


def fused_q_kv_rmsnorm_quant(
    qr: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    *,
    use_ue8m0: bool,
    packed: bool,
    flashinfer: bool = False,
) -> tuple[QuantizedActivation, torch.Tensor]:
    """Normalize Q/KV and emit one group-128 Q for both DeepGEMM projections."""
    assert qr.ndim == kv.ndim == 2 and qr.shape[0] == kv.shape[0]
    assert qr.stride(-1) == kv.stride(-1) == 1
    assert q_weight.is_contiguous() and kv_weight.is_contiguous()
    assert qr.shape[1] % 128 == 0
    assert not packed or use_ue8m0
    assert not flashinfer or not (packed or use_ue8m0)
    tokens, q_size = qr.shape
    kv_size = kv.shape[1]
    qo = torch.empty(qr.shape, device=qr.device, dtype=torch.float8_e4m3fn)
    kvo = torch.empty(kv.shape, device=kv.device, dtype=kv.dtype)
    groups = triton.cdiv(q_size, 512) if packed else q_size // 128
    scale_stride = triton.cdiv(tokens, 4) * 4
    scales = torch.empty_strided(
        (tokens, groups),
        (1, scale_stride),
        device=qr.device,
        dtype=torch.int32 if packed else torch.float32,
    )
    if tokens:
        block = triton.next_power_of_2(max(q_size, kv_size, 512))
        pdl = current_platform.is_arch_support_pdl()
        _q_kv_norm_quant_kernel[(tokens, 2)](
            qr,
            kv,
            q_weight,
            kv_weight,
            qo,
            kvo,
            scales,
            qr.stride(0),
            kv.stride(0),
            scale_stride,
            eps,
            q_size,
            kv_size,
            block,
            use_ue8m0,
            packed,
            pdl,
            flashinfer,
            num_warps=8 if block >= 2048 else 4,
            launch_pdl=pdl,
        )
    return QuantizedActivation(qo, scales, qr.dtype, qr.shape, kFp8Dynamic128Sym), kvo
