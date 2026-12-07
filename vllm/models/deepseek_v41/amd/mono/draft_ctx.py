# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused kernels for the DSpark draft's context step and tail (`dspark.py`).

Provides `norm_quant` (main_norm + MXFP8 quantization), `stacked_kv` (the three
layers' kv projections as one GEMM), `finish_plain` (kv_norm + RoPE + fp8_e4m3
insert for three layers) and `tail` (mHC post + collapse + RMSNorm). Outputs
match vLLM's path except for a rare last bf16 bit from fp32 sum order.
"""

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.triton import mhc_post_collapse_rms_norm_triton
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


def shared_mxfp8_input(
    linears: list[nn.Module],
    x: torch.Tensor,
    quantized: QuantizedActivation | None = None,
) -> torch.Tensor | QuantizedActivation:
    """`x` quantized to MXFP8 once for all `linears` when each takes a quantized
    input, else `x`. `quantized`: an existing quantization of `x`."""
    if (
        not x.is_contiguous()
        or x.dim() != 2
        or not all(map(takes_rocm_mxfp8_input, linears))
    ):
        return x
    if quantized is not None and quantized.orig_shape == x.shape:
        return quantized
    values, scales = mxfp8_e4m3_quantize(x)
    return QuantizedActivation(values, scales, x.dtype, x.shape, kMxfp8Dynamic)


def tail(
    norm: nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
) -> torch.Tensor:
    """The head hidden after the last draft layer: mHC post, hc collapse and
    `norm` in one kernel."""
    _, normed = mhc_post_collapse_rms_norm_triton(
        residual, x, post_mix, res_mix, pre_mix, norm.weight, norm.variance_epsilon
    )
    return normed


# ------------------------------------------------ norm + RoPE + insert, 3 layers
KV_DIM, NOPE = 512, 448


@triton.jit
def _finish_row(
    row, qkv, qkv_stride, koff, norm_w, cache, page, slots, pos_ptr, cos_sin,
    block, eps,
):  # fmt: skip
    """One context row of one layer: kv_norm, RoPE and unit-scale e4m3 insert.
    Keeps the rounding points of RMSNorm and `fused_deepseek_v4_kv_rope_insert`."""
    slot = tl.load(slots + row)
    pair = tl.arange(0, 256)
    col = pair * 2
    xa = tl.load(qkv + row * qkv_stride + koff + col).to(tl.float32)
    xb = tl.load(qkv + row * qkv_stride + koff + col + 1).to(tl.float32)
    ss = tl.sum(xa * xa + xb * xb, axis=0)
    rk = tl.math.rsqrt(ss * (1.0 / 512) + eps)
    a = ((xa * rk) * tl.load(norm_w + col).to(tl.float32)).to(tl.bfloat16)
    b = ((xb * rk) * tl.load(norm_w + col + 1).to(tl.float32)).to(tl.bfloat16)
    a, b = a.to(tl.float32), b.to(tl.float32)
    jj = pair - 224
    rope = jj >= 0
    pos = tl.load(pos_ptr + row)
    cs = tl.load(cos_sin + pos * 64 + jj, mask=rope, other=1.0)
    sn = tl.load(cos_sin + pos * 64 + 32 + jj, mask=rope, other=0.0)
    q0 = tl.fma(a, cs, b * sn * -1.0)
    q1 = tl.fma(b, cs, a * sn)
    q0 = tl.minimum(tl.maximum(q0, -448.0), 448.0).to(tl.float8e4nv)
    q1 = tl.minimum(tl.maximum(q1, -448.0), 448.0).to(tl.float8e4nv)
    dst = cache + (slot // block) * page + (slot % block) * 512 + col
    tl.store(dst, q0, mask=slot >= 0)
    tl.store(dst + 1, q1, mask=slot >= 0)


@triton.jit
def _finish_plain_kernel(
    qkv0, qkv1, qkv2, qkv_stride0, qkv_stride1, qkv_stride2, koff0, koff1, koff2,
    w0, w1, w2, cache0, cache1, cache2, page0, page1, page2,
    slots0, slots1, slots2, pos_ptr, cs0, cs1, cs2, block, eps,
):  # fmt: skip
    row = tl.program_id(0)
    layer = tl.program_id(1)
    if layer == 0:
        _finish_row(
            row, qkv0, qkv_stride0, koff0, w0, cache0, page0, slots0, pos_ptr, cs0,
            block, eps,
        )  # fmt: skip
    elif layer == 1:
        _finish_row(
            row, qkv1, qkv_stride1, koff1, w1, cache1, page1, slots1, pos_ptr, cs1,
            block, eps,
        )  # fmt: skip
    else:
        _finish_row(
            row, qkv2, qkv_stride2, koff2, w2, cache2, page2, slots2, pos_ptr, cs2,
            block, eps,
        )  # fmt: skip


def _plain_layer(attn: nn.Module) -> bool:
    """Whether `attn`'s SWA cache is per-tensor fp8_e4m3 at unit scale (cached
    on the module)."""
    ok = getattr(attn, "_draft_ctx_plain", None)
    if ok is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        cache = attn.swa_cache_layer.kv_cache
        ok = bool(
            cache.dtype == torch.float8_e4m3fn
            and cache.shape[-1] == KV_DIM
            and attn.head_dim == KV_DIM
            and attn.kv_norm.weight.dtype == torch.bfloat16
            and attn.rotary_emb.cos_sin_cache.dtype == torch.float32
            and attn.rotary_emb.cos_sin_cache.shape[-1] == 64
            and float(attn._flashinfer_fp8_kv_scale) == 1.0
        )
        attn._draft_ctx_plain = ok
    return ok


def finish_plain(
    attns: list[nn.Module],
    qr_kvs: list[torch.Tensor],
    positions: torch.Tensor,
    slot_mappings: list[torch.Tensor],
    koffs: list[int] | None = None,
) -> bool:
    """kv_norm + RoPE + e4m3 insert of the context rows of three draft layers in
    one launch. `qr_kvs[i]` holds layer i's kv in its last 512 columns (or from
    `koffs[i]`). Returns False, having done nothing, if not applicable."""
    if len(attns) != 3 or not all(_plain_layer(a) for a in attns):
        return False
    n = slot_mappings[0].shape[0]
    caches = [
        a.swa_cache_layer.kv_cache.view(-1, a.swa_cache_layer.block_size, KV_DIM)
        for a in attns
    ]
    blocks = {a.swa_cache_layer.block_size for a in attns}
    eps = {a.kv_norm.variance_epsilon for a in attns}
    if (
        len(blocks) != 1
        or len(eps) != 1
        or any(s.shape[0] != n for s in slot_mappings)
        or positions.shape[0] < n
        or any(q.stride(-1) != 1 or q.dtype != torch.bfloat16 for q in qr_kvs)
    ):
        return False
    logger.info_once("DSpark draft context: kv_norm + RoPE + insert in one launch")
    if n:
        _finish_plain_kernel[(n, 3)](
            *qr_kvs,
            *(q.stride(0) for q in qr_kvs),
            *(koffs or [q.shape[-1] - KV_DIM for q in qr_kvs]),
            *(a.kv_norm.weight for a in attns),
            *caches,
            *(c.stride(0) for c in caches),
            *slot_mappings,
            positions,
            *(a.rotary_emb.cos_sin_cache for a in attns),
            blocks.pop(),
            eps.pop(),
            num_warps=4,
        )
    return True


# ------------------------------------------------ main_norm + quantization
@triton.jit
def _norm_quant_kernel(
    x_ptr, w_ptr, h_ptr, xq_ptr, s_ptr, eps, TINY, FP8_MAX,
    K: tl.constexpr, GP: tl.constexpr,
):  # fmt: skip
    """One row: RMSNorm (bf16) into `h`, then `_mxfp8_quant_triton_kernel`'s
    quantization of that row."""
    row = tl.program_id(0)
    g = tl.arange(0, GP)[:, None]
    offs = g * 32 + tl.arange(0, 32)[None, :]
    live = g < K // 32
    x = tl.load(x_ptr + row * K + offs, mask=live, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(tl.sum(x * x, axis=1), axis=0) / K + eps)
    w = tl.load(w_ptr + offs, mask=live, other=0.0).to(tl.float32)
    y = ((x * rstd) * w).to(tl.bfloat16)
    tl.store(h_ptr + row * K + offs, y, mask=live)
    y = y.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), TINY)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / FP8_MAX)) + 127.0, 0.0), 254.0)
    xq = (y * tl.exp2(127.0 - sb)[:, None]).to(xq_ptr.dtype.element_ty)
    tl.store(xq_ptr + row * K + offs, xq, mask=live)
    gs = tl.arange(0, GP)
    tl.store(s_ptr + row * (K // 32) + gs, sb.to(tl.uint8), mask=gs < K // 32)


def norm_quant(
    norm: nn.Module, x: torch.Tensor, out: torch.Tensor
) -> QuantizedActivation | None:
    """`out = norm(x)` and `mxfp8_e4m3_quantize(out)` in one kernel, or None if
    not applicable. `out` may differ from `norm(x)` in a rare last bf16 bit."""
    k = x.shape[-1]
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or x.stride() != (k, 1)
        or out.stride() != (k, 1)
        or out.shape != x.shape
        or k % 32
        or norm.weight.dtype != torch.bfloat16
        or not norm.weight.is_contiguous()
        or getattr(norm, "has_weight", True) is False
    ):
        return None
    logger.info_once("DSpark draft context: main_norm + MXFP8 quantization, one launch")
    n = x.shape[0]
    xq = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty(n, k // 32, dtype=torch.uint8, device=x.device)
    _norm_quant_kernel[(n,)](
        x,
        norm.weight,
        out,
        xq,
        xs,
        norm.variance_epsilon,
        float(torch.finfo(torch.float32).tiny),
        float(torch.finfo(torch.float8_e4m3fn).max),
        K=k,
        GP=triton.next_power_of_2(k // 32),
        num_warps=8,
    )
    return QuantizedActivation(xq, xs, x.dtype, x.shape, kMxfp8Dynamic)


# ------------------------------------------------ the layers' wkv as one GEMM
_STACKS: dict[int, tuple] = {}


def plain_layers(attns: list[nn.Module]) -> bool:
    """Whether `finish_plain` takes these layers (three per-tensor fp8_e4m3)."""
    return len(attns) == 3 and all(_plain_layer(a) for a in attns)


def _kv_stack(linears: list[nn.Module]):
    """The layers' kv weight rows and scales stacked into one [N, K] weight of
    the layers' own shape (3 * 512 kv rows, then padding), or None if the layers
    are not preshuffled MXFP8 `RocmDotScaledMxfp8LinearKernel` linears. Cached;
    rebuilt when a weight moves."""
    key = tuple(
        (m.weight_preshuffled.data_ptr(), m.weight_scale.data_ptr())
        if getattr(m, "weight_preshuffled", None) is not None
        else None
        for m in linears
    )
    cached = _STACKS.get(id(linears[0]))
    if cached is not None and cached[0] == key:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    stack = None
    if None not in key:
        n, k = linears[0].weight_preshuffled.shape
        q_lora_rank, pad = n - KV_DIM, n - 3 * KV_DIM
        ok = pad >= 0 and q_lora_rank % 32 == 0 and pad % 32 == 0 and k % 32 == 0
        ok = ok and all(
            type(getattr(getattr(m, "quant_method", None), "kernel", None)).__name__
            == "RocmDotScaledMxfp8LinearKernel"
            and m.weight_preshuffled.dtype == torch.float8_e4m3fn
            and m.weight_preshuffled.shape == (n, k)
            and m.weight_preshuffled.is_contiguous()
            and m.weight_scale.shape == (n // 32, k // 32)
            and m.weight_scale.dtype == linears[0].weight_scale.dtype
            and m.weight_scale.is_contiguous()
            for m in linears
        )
        if ok:
            w = [m.weight_preshuffled.data.view(n // 16, 16 * k) for m in linears]
            ws = [m.weight_scale.data for m in linears]
            stack = (
                torch.cat(
                    [x[q_lora_rank // 16 :] for x in w] + [w[0][: pad // 16]]
                ).view(n, k),
                torch.cat([x[q_lora_rank // 32 :] for x in ws] + [ws[0][: pad // 32]]),
            )
    if stack is None:
        logger.info_once("DSpark draft context: the layers' wkv stay separate GEMMs")
    _STACKS[id(linears[0])] = (key, stack)
    return stack


def stacked_kv(linears: list[nn.Module], x: QuantizedActivation) -> torch.Tensor | None:
    """The layers' kv projections of `x` as one GEMM ([rows, N], layer i's kv at
    columns 512 * i), bit-identical to the per-layer GEMMs; None if not stackable."""
    from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import (
        rocm_mxfp8_block32_gemm,
    )

    stack = _kv_stack(linears)
    if stack is None:
        return None
    logger.info_once("DSpark draft context: the layers' wkv as one GEMM")
    return rocm_mxfp8_block32_gemm(
        x.data.reshape(-1, x.orig_shape[-1]),
        x.scale,
        stack[0],
        stack[1],
        x.orig_dtype,
        stack[0],
    )
