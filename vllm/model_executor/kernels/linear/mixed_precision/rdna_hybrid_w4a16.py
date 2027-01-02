# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid W4A16 kernel: Triton for prefill, HIP skinny for decode.

Routes based on the activation shape:
  M <= _max_skinny_batch_size() and K*M <= MEDIUM_SKINNY_LIMIT_ELEMENTS:
      HIP skinny GEMM (wvSplitK_int4_g)
  M >= MIN_DENSE_M[dtype]:  dense GEMM on a cached dequantized copy, when
      `KernelConfig.rdna_hybrid_w4a16_prefill_dequant` is "enable"
  M >= MIN_FP8_M (gfx12x):  on-the-fly W4->FP8 dequant into a single shared
      scratch buffer + dynamic per-token FP8 `torch._scaled_mm`, when
      `KernelConfig.rdna_hybrid_w4a16_prefill_dequant` is "fp8"
  otherwise: Triton W4A16 fused dequant GEMM

Stores the weights ONCE as int8 [N, K//2] (ExLlama shuffle packed). Both
paths read this single buffer: the HIP skinny kernel uses it directly, and
the triton kernel reinterprets it as int32 [N, K//8] via a view (and
transposes tiles in-register). No dual weight storage unless
`rdna_hybrid_w4a16_prefill_dequant` caches the dense prefill copy.
"""

from contextlib import AbstractContextManager, nullcontext

import torch

from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    unpack_quantized_values_into_int32,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.parameter import (
    permute_param_layout_,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

SUPPORTED_GROUP_SIZES = [32, 64, 128]

logger = init_logger(__name__)


def _on_gfx12x() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx12x

    return on_gfx12x()


def _on_gfx1x() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1x

    return on_gfx1x()


def _on_gfx1151() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1151

    return on_gfx1151()


def _on_gfx115x() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx115x

    return on_gfx115x()


def _profile_scope(name: str) -> AbstractContextManager:
    # record_function is not torch.compile-safe.
    if torch.compiler.is_compiling():
        return nullcontext()
    return torch.profiler.record_function(name)


# Maximum activation rows routed to HIP skinny (Python M maps to C++ N_in),
# except on gfx1151, which uses MAX_SKINNY_BATCH_SIZE_GFX1151.
# When K*M exceeds regular LDS capacity, the C++ medium kernel caches the
# prefix in LDS and reads the remaining activation elements from global memory.
# On gfx115x the K*M term is dropped entirely: deep-K shapes stage every
# activation row in LDS one K chunk at a time, and only when N is not a
# multiple of the kernel's row tile does the medium kernel fall back to reading
# the rows that do not fit from global memory.
MAX_SKINNY_BATCH_SIZE = 5
# On gfx1151 HIP beats Triton up to 8 rows and is level with it by 16. Other
# gfx115x are untested and keep 5.
MAX_SKINNY_BATCH_SIZE_GFX1151 = 8
# 64 KiB per-workgroup LDS limit expressed in fp16 elements.
# (AMD RDNA has 128 KiB total LDS per CU, but 64 KiB per workgroup.)
LDS_CAPACITY_ELEMENTS = 64 * 1024 // 2  # 32768 fp16 elements
MEDIUM_SKINNY_LIMIT_ELEMENTS = int(LDS_CAPACITY_ELEMENTS * 1.2)
# M counts tokens in the forward pass, not requests: one long prefill qualifies.
# The dense copy reads 4x the weight bytes of int4, so it only pays off once
# the Triton GEMM is compute bound. On gfx1151 that happens much earlier for
# bf16, which dequantizes in scalar ALU (no packed bf16 FMA on RDNA3).
MIN_DENSE_M = {torch.float16: 256, torch.bfloat16: 65}
# Minimum prefill batch size for on-the-fly W4->FP8 dequant + torch._scaled_mm
# on gfx12x (RDNA4). Below this threshold the kernel is weight-bandwidth bound,
# so fusing dequant inside the Triton W4A16 GEMM avoids writing the FP8 scratch.
MIN_FP8_M = 768
_FP8_MAX = 448.0


# ---------------------------------------------------------------------------
# Triton kernel for the prefill path (reads skinny-format weights [N, K//8])
# ---------------------------------------------------------------------------


@triton.jit
def _int4_pair_to_fp16x2(x):
    """Unpack two packed int4 nibbles into a uint32 holding two fp16 lanes,
    each equal to 1024 + nibble, with one `v_and_or_b32`
    (`(x & 0x000F000F) | 0x64006400`).

    OR-ing a 4-bit nibble into the low mantissa of fp16 1024.0 (0x6400)
    bitcasts to exactly 1024+n. Doing it on a full 32-bit lane dequants two
    nibbles per instruction, vs the scalar v_and_b16 + v_or_b16 pair Triton
    emits from the elementwise form.
    """
    mask = tl.full(x.shape, 0x000F000F, tl.int32)
    return tl.inline_asm_elementwise(
        asm="v_and_or_b32 $0, $1, $2, 0x64006400",
        constraints="=v,v,v",
        args=[x, mask],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _triton_w4a16_skinny_fmt_kernel(
    # Pointers
    a_ptr,  # [M, K]  fp16/bf16 activations
    b_ptr,  # [N, K//8]  int32 packed (ExLlama shuffle, K is packed dim)
    scales_ptr,  # [N, K//G]  fp16/bf16 scales (skinny layout)
    zp_ptr,  # [N//8, K//G]  int32 zero-points (when HAS_ZP=True)
    scale_zp_carrier_ptr,  # [N, K//G]  int32 fp16 scale/bias carrier
    c_ptr,  # [M, N]  fp16/bf16 output
    # Dimensions
    M,
    N,
    K,
    K8,  # K // 8
    num_groups,  # K // group_size
    stride_sn,  # row stride of scales_ptr and zp_ptr, in groups
    stride_bn,  # b_ptr row stride; >= K8, the rows may be padded
    stride_am,  # a_ptr row stride in elements; >= K, rows may be padded
    # Quantization parameters
    group_size,
    ZP_BIAS: tl.constexpr,
    HAS_ZP: tl.constexpr,
    PACKED_DEQUANT: tl.constexpr,
    HAS_SCALE_ZP_CARRIER: tl.constexpr,
    # Block sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused W4A16 GEMM reading weights from skinny format [N, K//8].

    B is stored as [N, K//8] int32 using ExLlama shuffle packing:
      each int32 packs 8 K-values with interleave [0,2,4,6,1,3,5,7]:
        packed = val[0] | (val[2]<<4) | (val[4]<<8) | (val[6]<<12)
               | (val[1]<<16) | (val[3]<<20) | (val[5]<<24) | (val[7]<<28)

    Scales are [N, K//G] (skinny layout, NOT transposed).
    When HAS_ZP=True, zp_ptr holds [N//8, K//G] int32 with row n's raw
    zero-point at word[n//8] bits 4*(n%8), and dequant is
    (nibble - zp_raw) * scale.
    When HAS_ZP=False, only the constant ZP_BIAS is subtracted (symmetric).
    With HAS_SCALE_ZP_CARRIER (asymmetric, PACKED_DEQUANT only), scale and
    bias_eff = -zp * scale come from one int32 per (n, group) in
    scale_zp_carrier_ptr instead (see `pack_scale_zp_carrier`), and scales_ptr
    and zp_ptr are not read.

    With PACKED_DEQUANT the nibble arrives as `b_raw` = 1024 + nibble (the
    magic-constant unpack), so the subtrahend absorbs the 1024: the arithmetic
    is unchanged and every intermediate stays exact, since fp16 represents every
    integer below 2048.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # int64 rows: offs_m * stride_am and offs_m * N pass 2**31 for large M
    offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # ExLlama unshuffle shifts: shift[j] = (j//2)*4 + (j%2)*16
    # For 8 values: [0, 16, 4, 20, 8, 24, 12, 28]
    exllama_shifts_row = (tl.arange(0, 8) // 2) * 4 + (tl.arange(0, 8) % 2) * 16
    shifts_1d = tl.reshape(
        tl.broadcast_to(exllama_shifts_row[None, :], (BLOCK_K // 8, 8)),
        (BLOCK_K,),
    )
    shifts_full = tl.broadcast_to(shifts_1d[None, :], (BLOCK_N, BLOCK_K))

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
        mask_a = (offs_m[:, None] < M) & mask_k[None, :]
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)

        offs_k8 = k_start * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
        b_ptrs = b_ptr + offs_n[:, None] * stride_bn + offs_k8[None, :]
        mask_b = (offs_n[:, None] < N) & (offs_k8[None, :] < K8)
        b_packed = tl.load(b_ptrs, mask=mask_b, other=0)

        if PACKED_DEQUANT:
            # Dequants two nibbles per instruction instead of one; the dequant
            # loop is VALU-issue-bound on gfx11.
            #
            # Each ExLlama int32 holds 4 nibble pairs: pair p is val[2p] at bits
            # [4p, 4p+4) and val[2p+1] at bits [16+4p, 20+4p). Shifting right by
            # 4p moves pair p to bits [0, 4) and [16, 20). The sign fill of the
            # signed shift lands above bit 20 and is masked off below.
            shifts4 = (tl.arange(0, 4) * 4)[None, None, :]
            # [BLOCK_N, BLOCK_K // 8, 4] -> [BLOCK_N, BLOCK_K // 2]: one int32
            # per nibble pair, in K order.
            bp_shift = tl.reshape(
                b_packed[:, :, None] >> shifts4, (BLOCK_N, BLOCK_K // 2)
            )
            # One v_and_or_b32 per pair: two fp16 lanes, each 1024 + nibble.
            packed_hl = _int4_pair_to_fp16x2(bp_shift)
            # Split the lanes: lo = val[2p], hi = val[2p+1].
            lo = (packed_hl & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
            hi = (packed_hl >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
            # Back to K order, [BLOCK_N, BLOCK_K] fp16 of 1024 + nibble. Adjacent
            # pairs let the affine below pack into v_pk_fma_f16.
            b_raw = tl.interleave(lo, hi)
        else:
            b = tl.interleave(b_packed, b_packed)
            b = tl.interleave(b, b)
            b = tl.interleave(b, b)
            b = (b >> shifts_full) & 0xF

        group_idx = (k_start * BLOCK_K) // group_size
        scale_mask = offs_n < N

        if HAS_SCALE_ZP_CARRIER:
            # low16 = fp16 scale bits; high16 = fp16 bias_eff bits.
            scale_zp_carrier = tl.load(
                scale_zp_carrier_ptr + offs_n * num_groups + group_idx,
                mask=scale_mask,
                other=0,
            )
            scales = (
                (scale_zp_carrier & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
            )
            bias_eff = ((scale_zp_carrier >> 16) & 0xFFFF).to(tl.uint16)
            bias_eff = bias_eff.to(tl.float16, bitcast=True)
        else:
            scale_ptrs = scales_ptr + offs_n * stride_sn + group_idx
            scales = tl.load(scale_ptrs, mask=scale_mask, other=1.0)

            if HAS_ZP:
                zp_ptrs = zp_ptr + (offs_n // 8) * stride_sn + group_idx
                zp_word = tl.load(zp_ptrs, mask=scale_mask, other=0)
                zp_raw = (zp_word >> (4 * (offs_n % 8))) & 0xF

        if PACKED_DEQUANT:
            # b_raw is 1024 + nibble, so subtract 1024 along with the zero point.
            c1024 = tl.full((), 1024.0, tl.float16)
            if HAS_SCALE_ZP_CARRIER:
                # bias_eff = -zp * scale, so the affine is one v_pk_fma_f16.
                b_fp = (b_raw - c1024) * scales[:, None] + bias_eff[:, None]
            elif HAS_ZP:
                # 1024 + zp is one fp16 per row, not per element.
                zp_off = (c1024 + zp_raw.to(tl.float16))[:, None]
                # b_raw - (1024 + zp) == nibble - zp exactly: every value is an
                # integer below 2048, which fp16 represents exactly. Only the
                # multiply by the scale rounds, as in the scalar path.
                b_fp = (b_raw - zp_off) * scales[:, None]
            else:
                # Same with the constant ZP_BIAS in place of the zero point.
                b_fp = (b_raw - (c1024 + ZP_BIAS)) * scales[:, None]
        else:
            if HAS_ZP:
                b_fp = (b - zp_raw[:, None]).to(scales.dtype) * scales[:, None]
            else:
                b_fp = (b - ZP_BIAS).to(scales.dtype) * scales[:, None]

        b_fp_t = tl.trans(b_fp)
        accumulator += tl.dot(a, b_fp_t, out_dtype=tl.float32)

    c = accumulator.to(c_ptr.type.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=mask_c)


# Per-shape (group_size, K, N) -> (BLOCK_M, BLOCK_N, BLOCK_K, num_warps,
# num_stages) tile-config overrides for prefill and selected decode-sized
# batches (M <= 128). bf16 gfx1151 batches with 9 <= M <= 64 bypass these
# overrides and use the decode tile selector.
# Picked by sweeping benchmarks/kernels/benchmark_rdna_hybrid_w4a16_gemm.py + a
# per-config sweep script; only added when better than the generic heuristic
# by > 20% at M=128. Re-run benchmarks after edits.
_GFX1151_PREFILL_OVERRIDES: dict[
    tuple[int, int, int], tuple[int, int, int, int, int]
] = {
    # SmolLM2-1.7B-Instruct-AWQ (gs=32, K=2048; gs forces BLOCK_K to 32 so
    # widen BLOCK_M and let Triton pipeline 4 stages to amortize the small
    # K-tile).
    (32, 2048, 6144): (128, 32, 32, 4, 4),  # qkv_proj
    (32, 2048, 2048): (128, 32, 32, 4, 4),  # o_proj
    (32, 2048, 16384): (128, 32, 32, 4, 4),  # gate_up_proj
    (32, 8192, 2048): (128, 64, 32, 8, 2),  # down_proj
    # Qwen3-8B-quantized.w4a16 (gs=128, K=4096 / 12288). For these K's a
    # full BLOCK_K=group_size with no software pipelining beats the generic
    # 64x64x64 — single-stage keeps register pressure down.
    (128, 4096, 6144): (128, 64, 128, 8, 1),  # qkv_proj
    (128, 4096, 4096): (128, 32, 128, 4, 1),  # o_proj
    (128, 4096, 24576): (64, 32, 128, 2, 1),  # gate_up_proj
    (128, 12288, 4096): (128, 64, 128, 8, 1),  # down_proj
}


def _gfx1151_bf16_decode_tile(
    M: int, N: int, K: int, group_size: int
) -> tuple[int, int, int, int] | None:
    """bf16 (BLOCK_M, BLOCK_N, BLOCK_K, num_warps) for 9 <= M <= 128 (decode
    batches, speculative-decoding verify) where it beats the ladder below;
    None keeps the ladder.

    Swept on gfx1151 over 25 Qwen3, Qwen3.8 and SmolLM2 shapes at group sizes
    32, 64 and 128. At 33..64 the ladder's (64, 64, 32, 4) falls to about
    30 GB/s on wide-N layers.
    """
    if M <= 8 or M > 128:
        return None
    tall = K >= 2 * N
    if M <= 16:
        return (16, 32, 128, 2) if group_size >= 128 else None
    if M <= 32:
        return None
    if M <= 64:
        if group_size == 32:
            return (64, 32, 32, 4) if not tall and N >= 2 * K else None
        return (64, 64, 64, 4) if tall else (64, 32, 64, 2)
    if group_size == 32:
        return (128, 128, 32, 8) if tall else (128, 64, 32, 8)
    return (128, 64, 64, 8) if tall else None


def _select_skinny_gfx1151_config(
    M: int,
    N: int,
    K: int,
    group_size: int,
    dtype: torch.dtype,
    has_zp: bool = False,
    has_scale_zp_carrier: bool = False,
) -> tuple[int, int, int, int, int | None, bool]:
    """Return (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages,
    packed_dequant) for gfx1151.

    The packed fp16 dequant and the scalar bf16 dequant want different tiles,
    so selection is dtype-aware. bf16 uses the scalar-tuned ladder except where
    gfx1151 decode tiles provide a better configuration.

    num_stages None means "leave Triton's default pipeline depth alone".
    Re-run benchmarks/kernels/benchmark_rdna_hybrid_w4a16_gemm.py after edits.
    """
    num_stages: int | None = None
    if dtype != torch.float16:
        use_packed_ladder = False
    elif has_scale_zp_carrier:
        # Below M = 192 the carrier pays off only for very wide N, where the
        # scalar ladder also uses BLOCK_M = 128.
        use_packed_ladder = M > 192 or (M > 128 and N >= 4 * K)
    elif has_zp:
        # The zero-point gather breaks even at a larger M.
        use_packed_ladder = M > 256
    else:
        # Up to M = 128 the packed fp16 path is slower.
        use_packed_ladder = M > 128
    if use_packed_ladder:
        # Tuned together with these tiles
        num_stages = 1
        packed_dequant = True
        if M <= 256:
            block_m, block_n, block_k, num_warps = 128, 128, 32, 8
        elif M < 2048:  # 257..2047 (mostly 512, 1024): wide distilled tile
            block_m, block_n, block_k, num_warps = 128, 256, 32, 8
        else:  # M >= 2048 (deep prefill)
            if N <= 2048 and K >= 4096:  # narrow + deep: halved BM saturates
                block_m, block_n, block_k, num_warps = 64, 256, 32, 8
            else:
                block_m, block_n, block_k, num_warps = 128, 256, 32, 8
        # Very narrow N at small/mid M: a wide BLOCK_N leaves too few N-tiles to
        # fill the CUs, so clamp it. At M>=1024 the M-tiles already saturate.
        if N <= 1024 and M <= 512:
            block_n = min(block_n, 32)
    else:
        packed_dequant = dtype == torch.float16 and not has_zp
        key = (group_size, K, N)
        override = _GFX1151_PREFILL_OVERRIDES.get(key) if M <= 128 else None
        if dtype == torch.bfloat16 and 8 < M <= 64:
            # Tuned at M=128; 2-4x slower than the ladder at 9..64.
            override = None
        bf16_tile = (
            _gfx1151_bf16_decode_tile(M, N, K, group_size)
            if dtype == torch.bfloat16 and override is None
            else None
        )
        if bf16_tile is not None:
            block_m, block_n, block_k, num_warps = bf16_tile
        elif override is not None:
            block_m, block_n, block_k, num_warps, num_stages = override
        elif M <= 32:
            block_m, block_n, block_k, num_warps = 32, 32, 128, 4
        elif M <= 64:
            block_m, block_n, block_k, num_warps = 64, 64, 32, 4
        elif M <= 128:
            if K >= 2 * N:  # tall K (e.g. down_proj)
                block_m, block_n, block_k, num_warps = 64, 16, 64, 1
            elif N > K:  # wide N (e.g. qkv_proj, gate_up_proj)
                block_m, block_n, block_k, num_warps = 64, 64, 64, 4
            else:  # N ~= K (e.g. o_proj)
                block_m, block_n, block_k, num_warps = 64, 32, 64, 4
        elif M <= 1024:
            if K >= 2 * N:  # tall K (e.g. down_proj)
                block_m, block_n, block_k, num_warps = 64, 64, 64, 4
            elif N >= 4 * K:  # very wide N (e.g. gate_up_proj)
                block_m, block_n, block_k, num_warps = 128, 64, 64, 8
            else:
                block_m, block_n, block_k, num_warps = 64, 128, 32, 4
        else:
            if K >= 2 * N:  # tall K (e.g. down_proj)
                block_m, block_n, block_k, num_warps = 128, 512, 32, 16
            else:
                block_m, block_n, block_k, num_warps = 128, 64, 64, 8
    return block_m, block_n, block_k, num_warps, num_stages, packed_dequant


def triton_w4a16_skinny_fmt_gemm(
    a: torch.Tensor,  # [M, K] fp16/bf16
    b_q: torch.Tensor,  # [N, K//8] int32 (ExLlama shuffle packed)
    scales: torch.Tensor,  # [N, K//G] fp16/bf16
    group_size: int,
    zp_bias: int = 8,
    zp: torch.Tensor | None = None,  # [N//8, K//G] int32 zero-points
    scale_zp_carrier: torch.Tensor | None = None,  # [N, K//G] int32 fp16 carrier
) -> torch.Tensor:
    """Fused W4A16 GEMM reading from skinny weight format [N, K//8].

    Args:
        a:          Activation matrix [M, K], float16 or bfloat16.
        b_q:        Packed weight matrix [N, K//8], int32 (ExLlama shuffle).
        scales:     Per-group scales [N, K//G], same dtype as a.
        group_size: Quantization group size (resolved from -1 to K by caller).
        zp_bias:    Constant zero bias (default 8 for unsigned int4).
        zp:         Raw per-group zero-points [N//8, K//G] int32, row n at
                    word[n//8] bits 4*(n%8) (asymmetric). When provided,
                    dequant is (nibble - zp_raw) * scale.
        scale_zp_carrier: fp16 scale/bias carrier from
                    `pack_scale_zp_carrier` (asymmetric only). Read by the
                    packed fp16 dequant in place of scales and zp, and lets it
                    be selected at a smaller M. Ignored otherwise.

    Returns:
        Output matrix [M, N], same dtype as a.

    """
    assert a.stride(1) == 1, "Activation rows must be contiguous"
    assert b_q.stride(1) == 1, "Weight rows must be contiguous"
    assert scales.stride(1) == 1, "Scale rows must be contiguous"
    stride_sn = scales.stride(0)

    M, K = a.shape
    N = b_q.shape[0]
    K8 = K // 8
    num_groups = K // group_size
    stride_bn = b_q.stride(0)
    stride_am = a.stride(0)

    assert b_q.shape == (N, K8), f"b_q shape mismatch: {b_q.shape} vs ({N}, {K8})"
    assert scales.shape == (N, num_groups), (
        f"scales shape mismatch: {scales.shape} vs ({N}, {num_groups})"
    )
    if zp is not None:
        assert zp.stride(1) == 1, "Zero-point rows must be contiguous"
        assert zp.stride(0) == stride_sn, (
            f"zp row stride {zp.stride(0)} must match scales {stride_sn}"
        )
        assert N % 8 == 0, f"N must be divisible by 8 for packed zp, got {N}"
        assert zp.shape == (N // 8, num_groups), (
            f"zp shape mismatch: {zp.shape} vs ({N // 8}, {num_groups})"
        )
    has_zp = zp is not None
    if scale_zp_carrier is not None:
        assert has_zp, "scale_zp_carrier is only built for asymmetric layers"
        assert a.dtype == torch.float16, "scale_zp_carrier is only built for fp16"
        assert (
            scale_zp_carrier.dtype == torch.int32 and scale_zp_carrier.is_contiguous()
        )
        assert scale_zp_carrier.shape == (N, num_groups), (
            f"scale_zp_carrier shape mismatch: "
            f"{scale_zp_carrier.shape} vs ({N}, {num_groups})"
        )

    c = torch.empty((M, N), dtype=a.dtype, device=a.device)

    # num_stages stays None unless the tile table sets it, so the generic
    # heuristics fall back to Triton's default pipeline depth.
    num_stages: int | None = None
    packed_dequant = False
    if _on_gfx12x():
        # Tuned on gfx1201 (Radeon AI PRO R9700, 32 CUs, 32-wide wavefronts)
        # using Llama-3.1-8B AWQ weight shapes with group_size=128.
        if M <= 32:
            BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 16, 16, 128, 4
        elif M <= 64:
            if K >= 2 * N:  # tall K (e.g. down_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 64, 32, 128, 8
            elif N > K:  # wide N (e.g. qkv_proj, gate_up_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 64, 32, 64, 8
            else:  # N ~= K (e.g. o_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 32, 64, 128, 4
        elif M <= 128:
            if K >= 2 * N:  # tall K (e.g. down_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 64, 16, 64, 1
            elif N >= 2 * K:  # very wide N (e.g. gate_up_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 64, 128, 64, 8
            else:  # N ~= K (e.g. o_proj, qkv_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 64, 64, 64, 8
        elif M <= 512:
            if K >= 2 * N:  # tall K (e.g. down_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 128, 64, 64, 8
            elif N >= 4 * K:  # very wide N (e.g. gate_up_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 128, 128, 64, 8
            else:
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 64, 128, 64, 8
        else:
            if K >= 2 * N:  # tall K (e.g. down_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 128, 64, 64, 8
            elif N >= 4 * K:  # very wide N (e.g. gate_up_proj)
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 256, 64, 64, 8
            else:
                BLOCK_M, BLOCK_N, BLOCK_K, num_warps = 128, 128, 32, 8
    elif _on_gfx1151():
        BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, packed_dequant = (
            _select_skinny_gfx1151_config(
                M, N, K, group_size, a.dtype, has_zp, scale_zp_carrier is not None
            )
        )
    else:
        num_warps = 4
        if M <= 32:
            BLOCK_M, BLOCK_N, BLOCK_K = 32, 64, 32
        elif M <= 64:
            BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
        else:
            BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32

    # The kernel loads one scale per BLOCK_K tile, so BLOCK_K must not
    # exceed group_size — otherwise elements in the tile that belong to
    # a different group would get the wrong scale.
    BLOCK_K = min(BLOCK_K, group_size)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    extra_kwargs = {} if num_stages is None else {"num_stages": num_stages}
    _triton_w4a16_skinny_fmt_kernel[grid](
        a,
        b_q,
        scales,
        zp if has_zp else scales,  # dummy pointer when no zp (unused)
        scale_zp_carrier
        if scale_zp_carrier is not None
        else scales,  # dummy when unused
        c,
        M,
        N,
        K,
        K8,
        num_groups,
        stride_sn,
        stride_bn,
        stride_am,
        group_size=group_size,
        ZP_BIAS=zp_bias,
        HAS_ZP=has_zp,
        PACKED_DEQUANT=packed_dequant,
        HAS_SCALE_ZP_CARRIER=packed_dequant and scale_zp_carrier is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=num_warps,
        **extra_kwargs,
    )
    return c


# ---------------------------------------------------------------------------
# Weight packing
# ---------------------------------------------------------------------------


def pack_int4_exllama_shuffle(w_uint4: torch.Tensor) -> torch.Tensor:
    """Pack uint4 values into ExLlama shuffle format: [N, K] -> [N, K//8] int32.

    Each int32 packs 8 K-values with interleave order [0,2,4,6,1,3,5,7].
    """
    N_dim, K_dim = w_uint4.shape
    assert K_dim % 8 == 0
    g = w_uint4.to(torch.uint8).view(N_dim, K_dim // 8, 8).to(torch.int32)
    return (
        g[:, :, 0]
        | (g[:, :, 2] << 4)
        | (g[:, :, 4] << 8)
        | (g[:, :, 6] << 12)
        | (g[:, :, 1] << 16)
        | (g[:, :, 3] << 20)
        | (g[:, :, 5] << 24)
        | (g[:, :, 7] << 28)
    )


# gfx11 row strides alias in the vector caches when they land on a power-of-two
# multiple.
_WEIGHT_CLIFF_BYTES = 1024  # packed weight row, K/2 B
_ACT_CLIFF_BYTES = 2048  # activation row, K*2 B
_STRIDE_PAD_BYTES = 128  # one cache line


def _weight_pad_bytes(row_bytes: int) -> int:
    """Bytes to add to a packed weight row stride to move it off the cliff.

    Only strides that are a multiple of `_WEIGHT_CLIFF_BYTES` are moved, and
    only by one cache line; padding a stride that is already off the cliff
    costs memory and measures slower.
    """
    if row_bytes % _WEIGHT_CLIFF_BYTES:
        return 0
    return _STRIDE_PAD_BYTES


def _act_pad_bytes(row_bytes: int) -> int:
    """Bytes to add to an activation row stride to move it off the cliff."""
    if row_bytes % _ACT_CLIFF_BYTES:
        return 0
    return _STRIDE_PAD_BYTES


def _to_skinny_int4(shuffled: torch.Tensor) -> torch.Tensor:
    """View shuffled [N, K//8] int32 weights as int8, padding gfx1151 rows."""
    n_rows, k8 = shuffled.shape
    pad_int32 = _weight_pad_bytes(k8 * 4) // 4
    if not (pad_int32 and _on_gfx1151()):
        return shuffled.contiguous().view(torch.int8)
    padded = torch.empty(
        (n_rows, k8 + pad_int32), dtype=torch.int32, device=shuffled.device
    )
    padded[:, :k8].copy_(shuffled)
    # The int8 view keeps stride(0) = 4 * (k8 + pad_int32) bytes, and
    # .view(torch.int32) at apply time recovers the [N, K//8] int32 view.
    return padded.view(torch.int8)[:, : k8 * 4]


def dequantize_w4a16(
    unpacked: torch.Tensor,
    scales: torch.Tensor,
    zp: torch.Tensor | None,
    group_size: int,
    zp_bias: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize [N, K] int32 uint4 values (natural K order) to [N, K] dtype.

    `scales` and `zp` are [N, K//G]; without `zp` the constant
    `zp_bias` is subtracted.
    """
    N_dim, K_dim = unpacked.shape
    w = unpacked.view(N_dim, K_dim // group_size, group_size).to(dtype)
    # q - zp is a small exact integer, so a single rounding in `dtype` is
    # bit-identical to fp32 math and avoids [N, K] fp32 temporaries.
    w.sub_(zp[..., None] if zp is not None else zp_bias).mul_(scales[..., None])
    return w.view(N_dim, K_dim)


def pack_scale_zp_carrier(scales: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    """Fold fp16 per-group scales and packed zero-points into one int32 each.

    Lets the packed fp16 Triton prefill dequant replace its scale and
    zero-point loads with one. The low 16 bits hold the scale and the high 16
    bits `bias_eff = -zp * scale`, so dequant is a single FMA on the
    magic-constant unpack.

    Args:
        scales: [N, K//G] fp16 per-group scales.
        zp: [N//8, K//G] int32 zero-points, row n at word[n//8] bits 4*(n%8).

    Returns:
        [N, K//G] int32 carrier.

    """
    assert scales.dtype == torch.float16, "the carrier is fp16 only"
    n_rows, num_groups = scales.shape
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=zp.device)
    zp_raw = ((zp[:, None, :] >> shifts[None, :, None]) & 0xF).reshape(
        n_rows, num_groups
    )
    bias_eff = -(zp_raw.to(torch.float32) * scales.to(torch.float32))
    hi = bias_eff.to(torch.float16).view(torch.int16).to(torch.int32)
    lo = scales.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return ((hi << 16) | lo).contiguous()


# ---------------------------------------------------------------------------
# RDNA4 (gfx12x) on-the-fly W4->FP8 prefill kernels + shared scratch pool
# ---------------------------------------------------------------------------


@triton.jit
def _row_amax_w4_kernel(
    b_ptr,
    s_ptr,
    zp_ptr,
    amax_ptr,
    N,
    K8,
    num_groups,
    stride_bn,
    stride_sn,
    ZP_BIAS: tl.constexpr,
    HAS_ZP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute per-output-channel abs-max of ExLlama-packed int4 weights."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    NUM_G: tl.constexpr = BLOCK_K // GROUP_SIZE
    exllama_shifts = (tl.arange(0, 8) // 2) * 4 + (tl.arange(0, 8) % 2) * 16
    acc = tl.full((BLOCK_N,), 1e-12, dtype=tl.float32)

    for k0 in range(0, K8, BLOCK_K // 8):
        offs_k8 = k0 + tl.arange(0, BLOCK_K // 8)
        mask_k8 = offs_k8 < K8
        bp = tl.load(
            b_ptr + offs_n[:, None] * stride_bn + offs_k8[None, :],
            mask=mask_n[:, None] & mask_k8[None, :],
            other=0,
        )
        b = ((bp[:, :, None] >> exllama_shifts[None, None, :]) & 0xF).to(tl.float16)
        b = tl.reshape(b, (BLOCK_N, NUM_G, GROUP_SIZE))
        g0 = (k0 * 8) // GROUP_SIZE
        offs_g = g0 + tl.arange(0, NUM_G)
        mask_g = offs_g < num_groups
        s = tl.load(
            s_ptr + offs_n[:, None] * stride_sn + offs_g[None, :],
            mask=mask_n[:, None] & mask_g[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_ZP:
            zp_w = tl.load(
                zp_ptr + (offs_n[:, None] // 8) * stride_sn + offs_g[None, :],
                mask=mask_n[:, None] & mask_g[None, :],
                other=0,
            )
            zp = ((zp_w >> (4 * (offs_n[:, None] % 8))) & 0xF).to(tl.float32)
            val = (b.to(tl.float32) - zp[:, :, None]) * s[:, :, None]
        else:
            val = (b.to(tl.float32) - ZP_BIAS) * s[:, :, None]
        val = tl.reshape(val, (BLOCK_N, BLOCK_K))
        acc = tl.maximum(acc, tl.max(tl.abs(val), axis=1))

    tl.store(amax_ptr + offs_n, acc, mask=mask_n)


@triton.jit
def _dequant_w4_to_fp8_packed_kernel(
    b_ptr,
    s_ptr,
    zp_ptr,
    out_ptr,
    inv_rs_ptr,
    N,
    K,
    K8,
    num_groups,
    stride_bn,
    stride_sn,
    ZP_BIAS: tl.constexpr,
    HAS_ZP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Dequantize ExLlama-packed int4 weights directly to float8_e4m3fn using
    packed `v_and_or_b32` unpacking and pre-folded per-channel inverse scales."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    NUM_G: tl.constexpr = BLOCK_K // GROUP_SIZE

    offs_k8 = pid_k * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
    mask_k8 = offs_k8 < K8
    bp = tl.load(
        b_ptr + offs_n[:, None] * stride_bn + offs_k8[None, :],
        mask=mask_n[:, None] & mask_k8[None, :],
        other=0,
    )
    shifts4 = (tl.arange(0, 4) * 4)[None, None, :]
    bp_shift = tl.reshape(bp[:, :, None] >> shifts4, (BLOCK_N, BLOCK_K // 2))
    packed_hl = _int4_pair_to_fp16x2(bp_shift)
    lo = (packed_hl & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (packed_hl >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    b_raw = tl.reshape(tl.interleave(lo, hi), (BLOCK_N, NUM_G, GROUP_SIZE))

    offs_g = pid_k * NUM_G + tl.arange(0, NUM_G)
    mask_g = offs_g < num_groups
    s = tl.load(
        s_ptr + offs_n[:, None] * stride_sn + offs_g[None, :],
        mask=mask_n[:, None] & mask_g[None, :],
        other=1.0,
    ).to(tl.float32)

    inv_rs = tl.load(inv_rs_ptr + offs_n, mask=mask_n, other=1.0)
    s_eff = (s * inv_rs[:, None]).to(tl.float16)

    c1024 = tl.full((), 1024.0, tl.float16)
    if HAS_ZP:
        zp_w = tl.load(
            zp_ptr + (offs_n[:, None] // 8) * stride_sn + offs_g[None, :],
            mask=mask_n[:, None] & mask_g[None, :],
            other=0,
        )
        zp_off = c1024 + ((zp_w >> (4 * (offs_n[:, None] % 8))) & 0xF).to(tl.float16)
        val = (b_raw - zp_off[:, :, None]) * s_eff[:, :, None]
    else:
        val = (b_raw - (c1024 + ZP_BIAS)) * s_eff[:, :, None]

    val = tl.clamp(tl.reshape(val, (BLOCK_N, BLOCK_K)), -448.0, 448.0)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    out_ptrs = out_ptr + offs_n.to(tl.int64)[:, None] * K + offs_k[None, :]
    tl.store(
        out_ptrs,
        val.to(out_ptr.type.element_ty),
        mask=mask_n[:, None] & (offs_k[None, :] < K),
    )


@triton.jit
def _quant_act_rowwise_fp8_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    K,
    stride_am,
    BLOCK_K: tl.constexpr,
):
    """Dynamic per-token quantization to float8_e4m3fn."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    amax = tl.full((), 1e-12, dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs
        v = tl.load(x_ptr + row * stride_am + k, mask=k < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    sc = amax / 448.0
    inv_sc = 448.0 / amax
    tl.store(scale_ptr + row, sc)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs
        v = tl.load(x_ptr + row * stride_am + k, mask=k < K, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_sc, -448.0, 448.0)
        tl.store(
            out_ptr + row * K + k,
            q.to(out_ptr.type.element_ty),
            mask=k < K,
        )


class _Fp8ScratchPool:
    """Single per-device scratch pool shared across all W4->FP8 prefill layers."""

    def __init__(self, device: torch.device):
        self.device = device
        self.w_buf = torch.empty((0,), dtype=torch.float8_e4m3fn, device=device)
        self.x_buf = torch.empty((0,), dtype=torch.float8_e4m3fn, device=device)
        self.sa_buf = torch.empty((0,), dtype=torch.float32, device=device)

    def ensure_w(self, elems: int) -> torch.Tensor:
        if self.w_buf.numel() < elems:
            if torch.cuda.is_current_stream_capturing():
                return torch.empty(
                    (elems,), dtype=torch.float8_e4m3fn, device=self.device
                )
            self.w_buf = torch.empty(
                (elems,), dtype=torch.float8_e4m3fn, device=self.device
            )
        return self.w_buf[:elems]

    def ensure_x(self, elems: int, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        capturing = torch.cuda.is_current_stream_capturing()
        if self.x_buf.numel() < elems:
            if capturing:
                x_out = torch.empty(
                    (elems,), dtype=torch.float8_e4m3fn, device=self.device
                )
            else:
                self.x_buf = torch.empty(
                    (elems,), dtype=torch.float8_e4m3fn, device=self.device
                )
                x_out = self.x_buf[:elems]
        else:
            x_out = self.x_buf[:elems]

        if self.sa_buf.numel() < rows:
            if capturing:
                sa_out = torch.empty((rows,), dtype=torch.float32, device=self.device)
            else:
                self.sa_buf = torch.empty(
                    (rows,), dtype=torch.float32, device=self.device
                )
                sa_out = self.sa_buf[:rows]
        else:
            sa_out = self.sa_buf[:rows]
        return x_out, sa_out


_FP8_SCRATCH_POOLS: dict[torch.device, _Fp8ScratchPool] = {}


def _get_fp8_scratch_pool(device: torch.device) -> _Fp8ScratchPool:
    pool = _FP8_SCRATCH_POOLS.get(device)
    if pool is None:
        pool = _Fp8ScratchPool(device)
        _FP8_SCRATCH_POOLS[device] = pool
    return pool


def compute_w4_fp8_row_scales(
    w_q_i32: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
    group_size: int,
    zp_bias: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-output-channel FP8 scales `(row_scale [1, N], inv_row_scale [N])`
    for an ExLlama-packed int4 weight `[N, K//8]`."""
    N, K8 = w_q_i32.shape
    K = K8 * 8
    num_groups = K // group_size
    bk = (
        256
        if (K % 256 == 0 and group_size <= 128)
        else (128 if (K % 128 == 0 and group_size <= 128) else group_size)
    )
    amax = torch.empty((N,), dtype=torch.float32, device=w_q_i32.device)
    _row_amax_w4_kernel[(triton.cdiv(N, 32),)](
        w_q_i32,
        w_s,
        w_zp if w_zp is not None else w_s,
        amax,
        N,
        K8,
        num_groups,
        w_q_i32.stride(0),
        w_s.stride(0),
        ZP_BIAS=zp_bias,
        HAS_ZP=w_zp is not None,
        GROUP_SIZE=group_size,
        BLOCK_N=32,
        BLOCK_K=bk,
        num_warps=4,
    )
    row_scale = (amax / _FP8_MAX).clamp(min=1e-12).view(1, N).contiguous()
    inv_row_scale = (1.0 / row_scale.view(N)).contiguous()
    return row_scale, inv_row_scale


def rdna4_w4a16_fp8_prefill_gemm(
    x_2d: torch.Tensor,
    w_q_i32: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
    w_fp8_scale: torch.Tensor,
    w_fp8_inv_scale: torch.Tensor,
    group_size: int,
    zp_bias: int = 8,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """On-the-fly W4->FP8 packed dequant into shared scratch + dynamic per-token
    FP8 `torch._scaled_mm` for gfx12x prefill."""
    M, K = x_2d.shape
    N, K8 = w_q_i32.shape
    num_groups = K // group_size

    pool = _get_fp8_scratch_pool(x_2d.device)
    w_buf = pool.ensure_w(N * K).view(N, K)
    x_buf_flat, sa_flat = pool.ensure_x(M * K, M)
    x_buf = x_buf_flat.view(M, K)
    sa = sa_flat.view(M, 1)

    if K % 512 == 0:
        bn, bk = 4, 512
    elif K % 256 == 0:
        bn, bk = 8, 256
    elif K % 128 == 0:
        bn, bk = 8, 128
    else:
        bn, bk = 8, group_size
    grid_dq = (triton.cdiv(N, bn), triton.cdiv(K, bk))
    _dequant_w4_to_fp8_packed_kernel[grid_dq](
        w_q_i32,
        w_s,
        w_zp if w_zp is not None else w_s,
        w_buf,
        w_fp8_inv_scale,
        N,
        K,
        K8,
        num_groups,
        w_q_i32.stride(0),
        w_s.stride(0),
        ZP_BIAS=zp_bias,
        HAS_ZP=w_zp is not None,
        GROUP_SIZE=group_size,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=4,
    )

    _quant_act_rowwise_fp8_kernel[(M,)](
        x_2d,
        x_buf,
        sa,
        K,
        x_2d.stride(0),
        BLOCK_K=1024,
        num_warps=4,
    )
    # hipBLASLt rowwise _scaled_mm requires bfloat16 output on ROCm; cast back
    # only when the caller's activation dtype is float16.
    out = torch._scaled_mm(
        x_buf,
        w_buf.t(),
        scale_a=sa,
        scale_b=w_fp8_scale,
        out_dtype=torch.bfloat16,
    )
    if x_2d.dtype != torch.bfloat16:
        out = out.to(x_2d.dtype)
    if bias is not None:
        out.add_(bias)
    return out


# ---------------------------------------------------------------------------
# Hybrid dispatch logic
# ---------------------------------------------------------------------------


def _max_skinny_batch_size() -> int:
    if _on_gfx1151():
        return MAX_SKINNY_BATCH_SIZE_GFX1151
    return MAX_SKINNY_BATCH_SIZE


def _pad_activation_rows(x_2d: torch.Tensor) -> torch.Tensor:
    """Copy `x_2d` into a row-padded buffer when its row stride is on the cliff.

    The packed weight is padded once at load time, but activations are produced
    fresh every step, so this materialises a padded copy.
    """
    pad_bytes = _act_pad_bytes(x_2d.shape[1] * x_2d.element_size())
    if not (pad_bytes and _on_gfx1151()):
        return x_2d
    pad_elems = pad_bytes // x_2d.element_size()
    buf = torch.empty(
        (x_2d.shape[0], x_2d.shape[1] + pad_elems),
        dtype=x_2d.dtype,
        device=x_2d.device,
    )
    padded = buf[:, : x_2d.shape[1]]
    padded.copy_(x_2d)
    return padded


def _rdna_hybrid_w4a16_apply_impl(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
    bias: torch.Tensor | None,
    cu_count: int,
    group_size: int,
    w_dequant: torch.Tensor | None = None,
    w_scale_zp_carrier: torch.Tensor | None = None,
    w_fp8_scale: torch.Tensor | None = None,
    w_fp8_inv_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch between skinny GEMM and Triton based on batch size M.

    `w_zp` is [N//8, K//G] int32 for asymmetric layers, None for symmetric.
    `w_dequant` is the optional dense [N, K] copy used for prefill.
    `w_scale_zp_carrier` is the optional `pack_scale_zp_carrier` output for
    the packed fp16 Triton path.
    `w_fp8_scale` and `w_fp8_inv_scale` are the optional per-channel FP8
    weight scales for on-the-fly W4->FP8 prefill on gfx12x.
    """
    import vllm._custom_ops as ops

    M = x_2d.shape[0]
    K = x_2d.shape[1]
    N = w_q.shape[0]

    symmetry = "asym" if w_zp is not None else "sym"

    if _max_skinny_batch_size() >= M and (
        K * M <= MEDIUM_SKINNY_LIMIT_ELEMENTS or _on_gfx115x()
    ):
        with _profile_scope(f"wvsplitk_int4 {M}x{N}x{K} g={group_size} {symmetry}"):
            return ops.wvSplitK_int4_g(w_q, x_2d, w_s, cu_count, group_size, w_zp, bias)

    if w_dequant is not None and MIN_DENSE_M[x_2d.dtype] <= M:
        with _profile_scope(f"hybrid_dequant_w4a16 {M}x{N}x{K}"):
            return rocm_unquantized_gemm_impl(x_2d, w_dequant, bias)

    if (
        w_fp8_scale is not None
        and w_fp8_inv_scale is not None
        and MIN_FP8_M <= M
        and N % 16 == 0
        and K % 16 == 0
        and _on_gfx12x()
    ):
        with _profile_scope(
            f"hybrid_fp8_w4a16 {M}x{N}x{K} g={group_size} {symmetry}"
        ):
            return rdna4_w4a16_fp8_prefill_gemm(
                x_2d=x_2d,
                w_q_i32=w_q.view(torch.int32),
                w_s=w_s,
                w_zp=w_zp,
                w_fp8_scale=w_fp8_scale,
                w_fp8_inv_scale=w_fp8_inv_scale,
                group_size=group_size,
                bias=bias,
            )

    with _profile_scope(f"hybrid_triton_w4a16 {M}x{N}x{K} g={group_size} {symmetry}"):
        output = triton_w4a16_skinny_fmt_gemm(
            a=_pad_activation_rows(x_2d),
            b_q=w_q.view(torch.int32),
            scales=w_s,
            group_size=group_size,
            zp=w_zp,
            scale_zp_carrier=w_scale_zp_carrier,
        )
        if bias is not None:
            output.add_(bias)
    return output


def _rdna_hybrid_w4a16_apply_fake(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
    bias: torch.Tensor | None,
    cu_count: int,
    group_size: int,
    w_dequant: torch.Tensor | None = None,
    w_scale_zp_carrier: torch.Tensor | None = None,
    w_fp8_scale: torch.Tensor | None = None,
    w_fp8_inv_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    M = x_2d.size(0)
    N = w_q.size(0)
    return torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device)


direct_register_custom_op(
    op_name="rdna_hybrid_w4a16_apply",
    op_func=_rdna_hybrid_w4a16_apply_impl,
    mutates_args=[],
    fake_impl=_rdna_hybrid_w4a16_apply_fake,
)


class RDNAHybridW4A16LinearKernel(MPLinearKernel):
    """Hybrid W4A16 kernel: HIP skinny for decode, Triton for prefill.

    Stores the weights once as int8 [N, K//2] (ExLlama shuffle packed). The
    HIP skinny kernel reads it directly; the triton kernel reinterprets the
    same buffer as int32 [N, K//8] via a view, so there is no dual weight
    storage unless `rdna_hybrid_w4a16_prefill_dequant` caches a dense prefill
    copy.
    """

    SUPPORTED_QUANT_TYPES = [
        scalar_types.uint4b8,  # symmetric GPTQ (bias=8)
        scalar_types.uint4,  # asymmetric (zero_points)
    ]

    DEQUANT_WEIGHT_NAME = "_rdna_hybrid_w4a16_prefill_dequant"
    FP8_SCALE_NAME = "_rdna_hybrid_w4a16_fp8_row_scale"
    FP8_INV_SCALE_NAME = "_rdna_hybrid_w4a16_fp8_inv_row_scale"

    @classmethod
    def get_min_capability(cls) -> int:
        # Arch filtering is handled by can_implement (_on_gfx1x check)
        return 0

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "RDNAHybridW4A16LinearKernel only targets ROCm"

        if not _on_gfx1x():
            return False, "RDNAHybridW4A16LinearKernel only targets gfx11/gfx12"

        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                (
                    f"Quant type {c.weight_type} not supported; "
                    f"supported: {cls.SUPPORTED_QUANT_TYPES}"
                ),
            )

        if c.act_type not in (torch.float16, torch.bfloat16):
            return False, "requires float16 or bfloat16 activations"

        gs = c.group_size
        if gs not in SUPPORTED_GROUP_SIZES:
            return (
                False,
                f"Group size {gs} not supported; supported: {SUPPORTED_GROUP_SIZES}",
            )

        K = c.partition_weight_shape[0]
        if K % 16 != 0:
            return False, f"K={K} must be divisible by 16"

        if K % gs != 0:
            return (
                False,
                f"K={K} must be divisible by group_size={gs}",
            )

        return True, None

    def _cache_dequant_weight(
        self,
        layer: torch.nn.Module,
        unpacked: torch.Tensor,
        w_s: torch.Tensor,
        w_zp: torch.Tensor | None,
    ) -> None:
        c = self.config
        logger.info_once(
            "Caching dense %s copies of W4A16 weights for prefill "
            "(kernel_config.rdna_hybrid_w4a16_prefill_dequant). Each copy "
            "is 4x its int4 weight and is reported in the model loading memory, "
            "at the expense of KV cache.",
            c.act_type,
        )

        zp = (
            unpack_quantized_values_into_int32(w_zp, c.weight_type, packed_dim=0)
            if w_zp is not None
            else None
        )
        w_dequant = dequantize_w4a16(
            unpacked, w_s, zp, c.group_size, c.weight_type.bias, c.act_type
        )
        # Let UnquantizedLinearMethod apply its dense-weight layout (e.g. gfx11
        # row-stride padding) so the copy matches what an fp16 checkpoint gets.
        dense = torch.nn.Module()
        dense.weight = torch.nn.Parameter(w_dequant, requires_grad=False)
        UnquantizedLinearMethod().process_weights_after_loading(dense)
        # Derived from the int4 weight, so keep it out of state_dict.
        layer.register_buffer(
            self.DEQUANT_WEIGHT_NAME, dense.weight.data, persistent=False
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        c = self.config

        w_q_raw = getattr(layer, self.w_q_name)

        kernel_config = get_current_vllm_config().kernel_config
        prefill_mode = kernel_config.rdna_hybrid_w4a16_prefill_dequant
        cache_dequant = prefill_mode == "enable"
        use_fp8_prefill = prefill_mode == "fp8"
        if use_fp8_prefill and not _on_gfx12x():
            logger.warning_once(
                "kernel_config.rdna_hybrid_w4a16_prefill_dequant='fp8' "
                "requires gfx12x (RDNA4); falling back to Triton W4A16 prefill."
            )
            use_fp8_prefill = False
        if cache_dequant:
            unpacked = unpack_quantized_values_into_int32(
                w_q_raw.data, c.weight_type, packed_dim=w_q_raw.packed_dim
            )
            if getattr(w_q_raw, "output_dim", 0) != 0:
                unpacked = unpacked.t().contiguous()

        packed = w_q_raw.data
        if w_q_raw.packed_dim != 0:
            packed = packed.t()
        # GPTQ shuffle mutates a contiguous [K//8, N] tensor.
        packed = packed.clone(memory_format=torch.contiguous_format)
        ops.gptq_shuffle(packed, 4)
        w_q_skinny = _to_skinny_int4(packed.t())

        # Permute via `_transform_param`, so the loader params keep their dims.
        if c.zero_points:
            assert self.w_zp_name is not None
            self._transform_param(
                layer,
                self.w_zp_name,
                lambda x: permute_param_layout_(
                    x, input_dim=1, output_dim=0, packed_dim=0
                ).data.contiguous(),
            )

        self._transform_param(layer, self.w_q_name, lambda x: w_q_skinny)
        self._transform_param(
            layer,
            self.w_s_name,
            lambda x: permute_param_layout_(
                x, input_dim=1, output_dim=0
            ).data.contiguous(),
        )

        if cache_dequant:
            _, w_s, w_zp = self._get_weight_params(layer)
            self._cache_dequant_weight(
                layer, unpacked, w_s.data, w_zp.data if w_zp is not None else None
            )
        elif use_fp8_prefill:
            w_q_param, w_s_param, w_zp_param = self._get_weight_params(layer)
            w_q_i32 = w_q_param.data.view(torch.int32)
            N_dim, K8_dim = w_q_i32.shape
            K_dim = K8_dim * 8
            if N_dim % 16 == 0 and K_dim % 16 == 0:
                logger.info_once(
                    "Using on-the-fly W4->FP8 prefill dequant + torch._scaled_mm "
                    "on gfx12x (kernel_config.rdna_hybrid_w4a16_prefill_dequant='fp8') "
                    "with a single shared FP8 scratch buffer."
                )
                zp_bias = c.weight_type.bias if c.weight_type.bias is not None else 8
                row_scale, inv_row_scale = compute_w4_fp8_row_scales(
                    w_q_i32,
                    w_s_param.data,
                    w_zp_param.data if w_zp_param is not None else None,
                    c.group_size,
                    zp_bias=zp_bias,
                )
                layer.register_buffer(
                    self.FP8_SCALE_NAME, row_scale, persistent=False
                )
                layer.register_buffer(
                    self.FP8_INV_SCALE_NAME, inv_row_scale, persistent=False
                )
                # Pre-size the shared scratch pool so graph capture never reallocates.
                _get_fp8_scratch_pool(w_q_i32.device).ensure_w(N_dim * K_dim)

        # Only the packed fp16 dequant, gfx1151-only, reads the carrier. At g32
        # it is no faster than the zero-point gather from M = 257 and costs 25%
        # of the weight bytes.
        w_s = getattr(layer, self.w_s_name).data
        if (
            c.zero_points
            and c.group_size >= 64
            and w_s.dtype == torch.float16
            and _on_gfx1151()
        ):
            assert self.w_zp_name is not None
            replace_parameter(
                layer,
                "_hybrid_w_scale_zp_carrier",
                pack_scale_zp_carrier(w_s, getattr(layer, self.w_zp_name).data),
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.utils.platform_utils import num_compute_units

        c = self.config
        w_q, w_s, w_zp = self._get_weight_params(layer)

        x_2d = x.reshape(-1, x.shape[-1])
        N = w_q.shape[0]
        out_shape = x.shape[:-1] + (N,)

        cu_count = num_compute_units()
        output = torch.ops.vllm.rdna_hybrid_w4a16_apply(
            x_2d,
            w_q,
            w_s,
            w_zp,
            bias,
            cu_count,
            c.group_size,
            getattr(layer, self.DEQUANT_WEIGHT_NAME, None),
            getattr(layer, "_hybrid_w_scale_zp_carrier", None),
            getattr(layer, self.FP8_SCALE_NAME, None),
            getattr(layer, self.FP8_INV_SCALE_NAME, None),
        )
        return output.reshape(out_shape)
