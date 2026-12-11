# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 quantization of the KDA core output inside KdaSplitPS.

The o_proj after the KDA core is an MXFP8 GEMM whose activation quantizer
(FlashInfer's `mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)`) reads the
core's BF16 output back from memory. KdaSplitPS stages each item's BF16 outputs
in shared memory and writes the E4M3 codes and E8M0 scales itself, per 32-value
block:

    amax  = max |v| over the block
    e     = float_to_ue8m0(amax * fp32(1 / 448))
    inv   = ue8m0_to_inv_scale(e)
    code  = cvt.rn.satfinite.e4m3(clamp(v * inv, +-448))

the reference quantizer's operations per value, so codes and scales are bitwise
the reference's. The scales use FlashInfer's 128x4-swizzled layout (rows padded
to 128, scale columns to 4), which the MXFP8 linear consumes."""

from cutlass import Float32, Uint32

from ..common.primitives import asm


@asm((Uint32, Float32), pure=True)
def mx_scale(amax: Float32):
    """(E8M0 exponent, inverse scale) of a block maximum."""
    code = "{ .reg .pred kz, km, ke, kt, ko, ki; .reg .u32 kb, kx, kn, ku, kr, kv; "
    code += ".reg .s32 kne; .reg .f32 kf; "
    code += "mul.f32 kf, $2, 0f3B124925; "
    code += "setp.le.f32 kz, kf, 0f00000000; mov.b32 kb, kf; "
    code += "shr.b32 kx, kb, 23; and.b32 kx, kx, 255; and.b32 kn, kb, 0x7FFFFF; "
    code += "setp.ne.u32 km, kn, 0; selp.u32 ku, 1, 0, km; "
    code += "setp.eq.u32 ke, kx, 0; setp.le.u32 kt, kn, 0x400000; "
    code += "and.pred kt, ke, kt; @kt mov.u32 ku, 0; add.u32 kr, kx, ku; "
    code += "setp.gt.u32 ko, kr, 254; selp.u32 kr, 254, kr, ko; "
    code += "selp.u32 kr, 0, kr, kz; mov.b32 $0, kr; "
    code += "setp.eq.u32 ki, kr, 0; sub.s32 kne, 254, kr; max.s32 kne, kne, 0; "
    code += "shl.b32 kv, kne, 23; mov.b32 $1, kv; @ki mov.b32 $1, 0; }"
    return code, "=r,=f,f", (amax,)


@asm(Uint32, pure=True)
def bf16x2_e4m3x2(word, inv: Float32):
    """The two BF16 halves of `word` (low first) times inv, clamped to +-448,
    cvt.rn.satfinite.e4m3x2: the code pair in the low 16 bits."""
    code = "{ .reg .b32 klo, khi; .reg .f32 kf0, kf1; .reg .b16 kp; "
    code += "and.b32 klo, $1, 0xFFFF; shr.b32 khi, $1, 16; shl.b32 klo, klo, 16; "
    code += "shl.b32 khi, khi, 16; mov.b32 kf0, klo; mov.b32 kf1, khi; "
    code += "mul.f32 kf0, kf0, $2; mul.f32 kf1, kf1, $2; "
    code += "min.f32 kf0, kf0, 0f43E00000; max.f32 kf0, kf0, 0fC3E00000; "
    code += "min.f32 kf1, kf1, 0f43E00000; max.f32 kf1, kf1, 0fC3E00000; "
    code += "cvt.rn.satfinite.e4m3x2.f32 kp, kf1, kf0; cvt.u32.u16 $0, kp; }"
    return code, "=r,r,f", (Uint32(word), inv)


@asm()
def store_global_u32x2(pointer, a, b):
    return (
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        (pointer, Uint32(a), Uint32(b)),
    )


def padded_cols(dim):
    """Scale columns of a `dim`-wide row (padded to 4)."""
    return (dim // 32 + 3) // 4 * 4


def scale_index(row, col, cols):
    """Byte offset of scale (row, col) in the 128x4-swizzled layout of `cols`
    (padded) scale columns."""
    return (
        (col % 4)
        + (col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * (128 * cols)
    )


def scale_bytes(rows, dim):
    """Size of the swizzled scales of `rows` rows of `dim` values."""
    return (rows + 127) // 128 * 128 * padded_cols(dim)
