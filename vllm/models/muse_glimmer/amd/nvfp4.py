# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's mixed NVFP4 checkpoint and W4A16 assistant on CDNA4."""

from copy import copy

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import _get_linear_backend
from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
    _FP8_MAX,
    _TINY,
    _quant_mxfp8_tile,
)
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
)
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.modelopt import (
    ACT,
    WEIGHT,
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4Config,
    Shapes,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static
from vllm.model_executor.utils import replace_parameter
from vllm.models.muse_glimmer.amd import decode_gemm
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _dot_pair(weight, x, acc, sel: tl.constexpr):
    # CDNA4's scaled conversion takes an exponent. Keep the full E4M3
    # significand by converting at unity and applying the scale separately.
    pair = tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_bf16_fp4 $0, $1, 1.0 op_sel:" + sel,
        constraints="=v,v",
        args=[weight],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return tl.inline_asm_elementwise(
        "v_dot2_f32_bf16 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[pair, tl.broadcast_to(x[None, :], weight.shape), acc],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gemv(X, W, S, G, Y, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN, BK // 8), tl.float32)
    # Each 32-bit word contains eight weights or two BF16 activations.
    for i in range(tl.cdiv(K, BK)):
        k = i * (BK // 8) + tl.arange(0, BK // 8)
        w = tl.load(W + row[:, None] * (K // 8) + k[None, :], k[None, :] < K // 8, 0)
        g = i * (BK // 16) + tl.arange(0, BK // 16)
        s = tl.load(S + row[:, None] * (K // 16) + g[None, :], g[None, :] < K // 16, 0)
        s = s.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        x0 = tl.load(X + 4 * k, k < K // 8, 0)
        x1 = tl.load(X + 4 * k + 1, k < K // 8, 0)
        x2 = tl.load(X + 4 * k + 2, k < K // 8, 0)
        x3 = tl.load(X + 4 * k + 3, k < K // 8, 0)
        dot = tl.full(w.shape, 0, tl.float32)
        dot = _dot_pair(w, x0, dot, "[0,0,0]")
        dot = _dot_pair(w, x1, dot, "[1,0,0]")
        dot = _dot_pair(w, x2, dot, "[0,1,0]")
        dot = _dot_pair(w, x3, dot, "[1,1,0]")
        scales = tl.broadcast_to(s[:, :, None], (BN, BK // 16, 2))
        acc += dot * scales.reshape(BN, BK // 8)
    tl.store(Y + row, tl.sum(acc, axis=1) * tl.load(G))


@triton.jit
def _decode_pair(w, sel: tl.constexpr):
    return tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp4 $0, $1, 1.0 op_sel:" + sel,
        constraints="=v,v",
        args=[w],
        dtype=tl.uint64,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _decode(w):
    a = _decode_pair(w, "[0,0,0]")
    b = _decode_pair(w, "[1,0,0]")
    c = _decode_pair(w, "[0,1,0]")
    d = _decode_pair(w, "[1,1,0]")
    pairs = tl.interleave(tl.interleave(a, c), tl.interleave(b, d))
    return tl.interleave(
        pairs.to(tl.uint32).to(tl.float32, bitcast=True),
        (pairs >> 32).to(tl.uint32).to(tl.float32, bitcast=True),
    )


@triton.jit
def _unpack(W, S, Y, size: tl.constexpr, T: tl.constexpr):
    start = tl.program_id(0).to(tl.int64)
    t = start * (T // 8) + tl.arange(0, T // 8)
    b = start * (T // 16) + tl.arange(0, T // 16)
    w = tl.load(W + t, t < size // 8, 0)
    scale = tl.load(S + b, b < size // 16, 0)
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    vals = _decode(w[None, :]).reshape(T // 16, 16) * scale[:, None]
    dst = start * T + tl.arange(0, T)
    tl.store(Y + dst, vals.reshape(T), dst < size)


@triton.jit
def _load_packed(W, S, tile, j, K: tl.constexpr):
    # 16 rows by 128 values of a weight in decode_gemm.pack's order, before the
    # global scale.
    w = tl.load(W + tile * (2 * K) + j * 256 + tl.arange(0, 256))
    w = tl.permute(w.reshape(4, 16, 4), (1, 0, 2)).reshape(16, 16)
    n = tile * 16 + tl.arange(0, 16)[:, None]
    scale = tl.load(S + n * (K // 16) + j * 8 + tl.arange(0, 8)[None, :])
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return (_decode(w).reshape(16, 8, 16) * scale[:, :, None]).reshape(16, 128)


@triton.jit
def _unpack_packed(W, S, Y, K: tl.constexpr):
    # `_unpack` for a weight in decode_gemm.pack's order. A program takes 16
    # rows by 512 values of K.
    tile = tl.program_id(0).to(tl.int64)
    n = tile * 16 + tl.arange(0, 16)[:, None]
    for i in tl.static_range(4):
        j = tl.program_id(1) * 4 + i
        dst = Y + n * K + j * 128 + tl.arange(0, 128)[None, :]
        tl.store(dst, _load_packed(W, S, tile, j, K))


@triton.jit
def _to_mxfp8(
    W, S, G, Y, YS, K: tl.constexpr, FP8_MAX: tl.constexpr, TINY: tl.constexpr
):
    # The weight in AITER's 16 x 16 order and its row-major scales, as
    # mxfp8_e4m3_quantize makes them of the BF16 weight.
    tile = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    vals = (_load_packed(W, S, tile, j, K) * tl.load(G)).to(tl.bfloat16)
    q, scale = _quant_mxfp8_tile(vals, FP8_MAX, TINY)
    q = tl.permute(q.reshape(16, 8, 16), (1, 0, 2)).reshape(2048)
    tl.store(Y + tile * 16 * K + j * 2048 + tl.arange(0, 2048), q)
    n = tile * 16 + tl.arange(0, 16)[:, None]
    tl.store(YS + n * (K // 32) + j * 4 + tl.arange(0, 4)[None, :], scale)


@triton.jit
def _word(n, word, K: tl.constexpr, PACKED: tl.constexpr):
    # Offset of a row's 32-bit word of 8 weights. decode_gemm.pack's order: for
    # each 16 rows and 16 words, 4 runs of 4 words, each run row by row.
    if PACKED:
        tile = (n // 16) * (2 * K) + (word // 16) * 256
        return tile + ((word // 4) % 4) * 64 + (n % 16) * 4 + word % 4
    return n * (K // 8) + word


@triton.jit(do_not_specialize=["M"])
def _gemm(
    X,
    W,
    S,
    G,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    PACKED: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    split = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK * SK)):
        offset = (split + i * SK) * BK
        word = offset // 8 + tl.arange(0, BK // 8)
        block = offset // 16 + tl.arange(0, BK // 16)
        k = offset + tl.arange(0, BK)
        w = tl.load(
            W + _word(n[:, None], word[None, :], K, PACKED),
            (n[:, None] < N) & (word[None, :] < K // 8),
            0,
        )
        s = tl.load(
            S + n[:, None] * (K // 16) + block[None, :],
            (n[:, None] < N) & (block[None, :] < K // 16),
            0,
        )
        a = tl.load(
            X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0.0
        )
        # E2M1 times E4M3 is exact in BF16. Keep the tensor scale
        # outside the reduction, as in a block-scaled matrix product.
        scale = s.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        b = _decode(w).reshape(BN, BK // 16, 16) * scale[:, :, None]
        b = b.to(tl.bfloat16).reshape(BN, BK)
        acc = tl.dot(a, tl.trans(b), acc)
    if SK == 1:
        acc *= tl.load(G)
    tl.store(
        Y + (m[:, None] + split * M) * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit(do_not_specialize=["size"])
def _reduce(T, Y, G, size, SK: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(SK):
        acc += tl.load(T + j + i * size, j < size, 0.0)
    tl.store(Y + j, acc * tl.load(G), j < size)


def _linear(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    packed_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """`g * x @ weight.T`. With `packed_scales`, `w` is in decode_gemm.pack's
    order; `s` is the checkpoint's in either case."""
    n = w.size(0)
    m, k = x.shape
    if not m or not n:
        return x.new_empty((m, n))
    assert w.shape == (n, k // 2) and k % 16 == 0
    assert s.shape == (n, k // 16) and g.numel() == 1
    if w.storage_offset() % 4:
        weight = dequantize_to_dtype(w, s, g, x.dtype, swizzle=False)
        return F.linear(x, weight)
    packed = packed_scales is not None
    # A compiled region cannot trace the HIP launch, which takes raw pointers.
    if packed and decode_gemm.supports(m, n, k) and not torch.compiler.is_compiling():
        return decode_gemm.decode_gemm(x, w, packed_scales, g)
    y = x.new_empty((m, n))
    scales = s.view(torch.uint8)
    if m > 512 or (n <= 8192 and m > 384):
        weight = x.new_empty((n, k))
        if packed:
            _unpack_packed[(n // 16, k // 512)](
                w.view(torch.int32), scales, weight, k, num_warps=1
            )
        else:
            _unpack[(triton.cdiv(n * k, 2048),)](
                w.view(torch.int32), scales, weight, n * k, 2048, num_warps=2
            )
        accum = torch.mm(x, weight.T, out_dtype=torch.float32)
        _reduce[(triton.cdiv(m * n, 1024),)](accum, y, g, m * n, 1, 1024)
        return y
    if m == 1 and not packed and n % 16 == 0 and not x.storage_offset() % 2:
        # Match the tile to the long side of the matrix. The down projection
        # has a wide contraction, the gate/up and vocabulary projections do not.
        bn, bk, warps = 8, 2048, 4
        if n >= 16384:
            bn, bk, warps = 16, 1024, 2
        elif k >= 16384:
            bn, bk, warps = 16, 4096, 8
        _gemv[(n // bn,)](
            x.view(torch.int32),
            w.view(torch.int32),
            scales,
            g,
            y,
            k,
            bn,
            bk,
            num_warps=warps,
            num_stages=2,
        )
        return y

    bm = min(128, max(16, triton.next_power_of_2(m)))
    bn, bk = (128, 64) if bm == 128 else (64, 128)
    sk, warps, stages = 1, 4, 2
    instr = 16 if bm in (32, 128) else 0
    if n == 8704 and k == 6656:
        # The merged Q/K/V and output gate has 52 K tiles of 128 elements.
        # Split into 13 groups of four to fill the device for short drafts.
        if m <= 32:
            sk, instr, stages = 13, 16, 1
        elif m <= 64:
            sk, instr = 4, 16
        else:
            sk = 4 if m <= 384 else 2
    elif n > 8192:
        if bm == 16 and n <= 65536:
            bn, warps = 32, 2
        elif m >= 256 and n > 65536:
            bm, bn = 256, 64
    else:
        # Narrow outputs need more independent tiles to fill the device.
        sk = 4
        if m <= 32:
            sk = 16 if k >= 16384 else 8
            instr, stages = 16, 1
            if k < 16384 and (bm == 16 or 4096 < n < 6000):
                bn, warps = 32, 2
        elif 64 < m <= 128:
            if n < 6000:
                bm, bn, bk, instr = 64, 64, 128, 0
            else:
                bk, warps, instr = 128, 8, 32
        elif m == 256 and n >= 6000:
            bm, warps = 256, 8
            if k >= 16384:
                instr = 32
    tmp = x.new_empty((sk, m, n), dtype=torch.float32) if sk > 1 else y
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), sk)
    _gemm[grid](
        x,
        w.view(torch.int32),
        scales,
        g,
        tmp,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        sk,
        packed,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=instr,
    )
    if sk > 1:
        _reduce[(triton.cdiv(m * n, 512),)](tmp, y, g, m * n, sk, 512)
    return y


# Calls of this many rows run in MXFP8. On MI355X a layer's four linears take
# less time than in BF16 from here, and more at 2,048 rows.
_MXFP8_ROWS = 3072
_warmed: set[tuple[torch.device, int, int, bool]] = set()


def _mxfp8_linear(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """`_linear` for long prefills, with `w` in decode_gemm.pack's order: the
    weight is converted to MXFP8 for this call only, so no second copy stays."""
    n, k = w.shape[0], x.shape[1]
    xq, xs = mxfp8_e4m3_quantize(x)
    wq = torch.empty((n, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    ws = torch.empty((n, k // 32), dtype=MXFP8_SCALE_DTYPE, device=x.device)
    _to_mxfp8[(n // 16, k // 128)](
        w.view(torch.int32),
        s.view(torch.uint8),
        g,
        wq,
        ws,
        k,
        _FP8_MAX,
        _TINY,
        num_warps=1,
    )
    e8m0 = torch.float8_e8m0fnu
    return rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        xq, wq, xs.view(e8m0), ws.view(e8m0), torch.bfloat16
    )


class _GlimmerNvFp4Kernel(EmulationNvFp4LinearKernel):
    def __init__(
        self, config: NvFp4LinearLayerConfig, mxfp8_prefill: bool = False
    ) -> None:
        super().__init__(config)
        self.mxfp8_prefill = mxfp8_prefill
        # Post-load processing would pack a weight twice that an update leaves
        # out: one that level 2 sleep preserves, or one of the DFlash draft,
        # whose updates are not checked for completeness.
        self.pack = True
        if (current := get_current_vllm_config_or_none()) is not None:
            model = current.model_config
            kept = getattr(model, "sleep_preserve_parameter_names", None)
            self.pack = not (current.weight_transfer_config or kept)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w, s = layer.weight.data, layer.weight_scale.data
        n, k = w.shape[0], 2 * w.shape[1]
        if (
            not self.pack
            or envs.VLLM_BATCH_INVARIANT
            or self.config.act_dtype != torch.bfloat16
            or (n, k) not in decode_gemm.SHAPES
            or w.device.type != "cuda"
            or w.dtype != torch.uint8
            or not w.is_contiguous()
            or w.storage_offset() % 4
            or not s.is_contiguous()
            or s.dtype not in (torch.float8_e4m3fn, torch.uint8)
            or not decode_gemm.available()
        ):
            layer.weight_scale_packed = None
            if self.mxfp8_prefill:
                logger.warning_once(
                    "Muse Glimmer's %d x %d linears stay in NVFP4 for long "
                    "prefills: MXFP8 needs the decode kernel's weight order, "
                    "which this server does not use for them.",
                    n,
                    k,
                )
            return
        decode_gemm.warm(n, k, w.device)
        packed_scales = decode_gemm.pack_scales(s.view(torch.uint8))
        # A parameter, so that a reload in the kernels' format sends it too
        replace_parameter(layer, "weight_scale_packed", packed_scales)
        replace_parameter(layer, "weight", decode_gemm.pack(w))
        key = (w.device, n, k, layer.is_w4a16_nvfp4)
        if self.mxfp8_prefill and key not in _warmed:
            # Build the kernels now, not in a request or in a graph capture: the
            # startup's longest batch runs in MXFP8 and leaves out the BF16 path
            # of the prefills under _MXFP8_ROWS.
            x = torch.zeros((_MXFP8_ROWS, k), dtype=torch.bfloat16, device=w.device)
            self.apply_weights(layer, x)
            self.apply_weights(layer, x[:513])
            _warmed.add(key)

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        packed_scales = getattr(layer, "weight_scale_packed", None)
        if (
            envs.VLLM_BATCH_INVARIANT
            or x.dtype != torch.bfloat16
            or layer.weight.dtype != torch.uint8
            or not layer.weight.is_contiguous()
            or not layer.weight_scale.is_contiguous()
            or layer.weight_scale.dtype not in (torch.float8_e4m3fn, torch.uint8)
        ):
            assert packed_scales is None
            if not layer.is_w4a16_nvfp4:
                return super().apply_weights(layer, x, bias)
            weight = dequantize_to_dtype(
                layer.weight,
                layer.weight_scale,
                layer.weight_global_scale,
                x.dtype,
                swizzle=False,
            )
            return F.linear(x, weight, bias)
        a = x.reshape(-1, x.shape[-1]).contiguous()
        w, s, g = layer.weight, layer.weight_scale, layer.weight_global_scale
        if (
            packed_scales is not None
            and self.mxfp8_prefill
            and a.size(0) >= _MXFP8_ROWS
            and not torch.compiler.is_compiling()
        ):
            # In place of the FP4 rounding of the activations, not after it.
            y = _mxfp8_linear(a, w, s, g)
        else:
            if not layer.is_w4a16_nvfp4:
                a = ref_nvfp4_quant_dequant(a, layer.input_global_scale_inv, 16)
            y = _linear(a, w, s, g, packed_scales)
        if bias is not None:
            y = y + bias
        return y.view(*x.shape[:-1], y.size(-1))


@register_weight_loader_v2_supported_method
class ModelOptGlimmerLinearMethod(ModelOptLinearMethod):
    """Use the ModelOpt parameter formats and loader with the local CDNA4 kernel."""

    mxfp8_prefill = False  # run long prefills on AITER's MXFP8 GEMM

    def create_weights(
        self,
        layer,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = sum(output_partition_sizes)
        shapes = Shapes(output_partition_sizes, input_size_per_partition, params_dtype)
        self.wkey.create_weights(layer, WEIGHT, self.ctx, shapes, weight_loader)
        if self.akey:
            self.akey.create_weights(layer, ACT, self.ctx, shapes, weight_loader)
        self.fmt.extra_weights(layer, shapes, self.ctx, weight_loader)
        self.kernel = _GlimmerNvFp4Kernel(
            NvFp4LinearLayerConfig(act_dtype=params_dtype), self.mxfp8_prefill
        )
        layer.fp8_weight_only = False


def _glimmer_method(method, decoder: bool = False):
    if (
        type(method) is ModelOptLinearMethod
        and method.spec.weight == kNvfp4Static
        and method.ctx.group_size == 16
    ):
        recipe = "nvfp4_w4a16" if method.akey is None else "nvfp4_w4a4"
        backend = _get_linear_backend(quantization=recipe)
        if backend in ("auto", "aiter"):
            local = ModelOptGlimmerLinearMethod(method.spec, method.ctx, method.fmt)
            if backend == "aiter" and decoder:
                if not rocm_aiter_ops.is_linear_enabled():
                    raise ValueError(
                        f"The linear backend 'aiter' for {recipe} requires setting "
                        "`VLLM_ROCM_USE_AITER=1` and `VLLM_ROCM_USE_AITER_LINEAR=1`."
                    )
                local.mxfp8_prefill = True
            return local
    return method


class _GlimmerMixedConfig(ModelOptMixedPrecisionConfig):
    def get_quant_method(self, layer, prefix):
        # The vision encoder's blocks are under ".transformer."
        decoder = ".layers." in prefix
        return _glimmer_method(super().get_quant_method(layer, prefix), decoder)


_DRAFT_QUANT = "muse_glimmer_dflash2_nvfp4"


class _GlimmerAssistantConfig(ModelOptNvFp4Config):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        # Never auto-detect this config for other checkpoints.
        return None

    def get_quant_method(self, layer, prefix):
        return _glimmer_method(super().get_quant_method(layer, prefix))


def with_glimmer_nvfp4(config: VllmConfig) -> VllmConfig:
    """Specialize only Glimmer's model and its own weight-only assistant."""
    if not current_platform.is_rocm():
        return config
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return config
    spec = config.speculative_config
    if spec is not None and spec.method == "dflash":
        draft = spec.draft_model_config
        if draft and draft.quantization == "modelopt_fp4":
            hf = draft.hf_config
            quant = getattr(hf, "quantization_config", None) or {}
            if (
                "DFlash2DraftModel" in hf.architectures
                and quant.get("quant_algo") == "W4A16_NVFP4"
                and quant.get("group_size") == 16
            ):
                # Draft loading resolves the quantization config separately.
                register_quantization_config(_DRAFT_QUANT)(_GlimmerAssistantConfig)
                draft.quantization = _DRAFT_QUANT
    q = config.quant_config
    if type(q) is not ModelOptMixedPrecisionConfig:
        return config
    local = _GlimmerMixedConfig(
        q.kv_cache_quant_method,
        q.exclude_modules,
        q.quantized_layers,
        q.fp8_config,
        q.nvfp4_config,
        q.w4a16_nvfp4_config,
        q.mxfp8_config,
    )
    local.packed_modules_mapping = q.packed_modules_mapping
    local.online_quantization_config = q.online_quantization_config
    config = copy(config)
    config.quant_config = local
    return config
