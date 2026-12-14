# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The few inline-PTX helpers the ZAYA experts need beyond Kimi K3's
`common.primitives` (imported, not copied): MXFP8 block-scaled tcgen05 MMAs,
SiLU-and-mul on the accumulators, `cp.async` completion and byte pointers."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Uint32, Uint64

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
)


def bytes_of(tensor):
    """`tensor`'s base as a byte pointer: arithmetic on a typed CuTe pointer counts
    elements, so every byte offset goes through this."""
    return cute.recast_ptr(tensor.iterator, dtype=cutlass.Uint8)


@asm()
def wait_copies():
    """Wait for every `cp.async` this thread issued."""
    return "cp.async.wait_all;", "~{memory}", ()


@asm(Float32, pure=True)
def silu_mul(gate: Float32, up: Float32):
    """SiLU(gate) * up from the FP32 accumulators: gate * rcp(1 + ex2(-gate log2 e)) *
    up, the sigmoid as K3's `situ` takes it (ex2.approx, rcp.approx)."""
    code = "{ .reg .f32 z,e,r; mul.rn.f32 z,$1,0fbfb8aa3b; ex2.approx.ftz.f32 e,z; "
    code += "add.rn.f32 e,e,0f3f800000; rcp.approx.ftz.f32 r,e; mul.rn.f32 z,$1,r; "
    code += "mul.rn.f32 $0,z,$2; }"
    return code, "=f,f,f", (Float32(gate), Float32(up))


def mx_instruction(tokens):
    """tcgen05 `kind::mxf8f6f4.block_scale` descriptor: M = 128 E4M3 weight rows (A),
    N = `tokens` E4M3 activations (B, a multiple of 16), FP32 D, E8M0 scales; the
    scale-factor ids of the K32 step are or-ed in by `stage_mma`."""
    return Uint32(8 << 24 | 1 << 23) | (Uint32(tokens) >> 3) << 17


@asm()
def stage_mma(d, a, b, instruction, sfa, sfa_src, sfb, sfb_src, flags, empty, done):
    """One K128 stage of one weight box: the elected lane copies the weight scales
    (and, flag bit 0, the activation scales) from shared memory into TMEM and issues
    the four K32 block-scaled MMAs into `d` (flag bit 1: accumulate). Flag bit 2
    commits `empty` (the weight slot) and bit 3 `done` (the accumulator)."""
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    mma = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
    arrive = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    code = [
        "{ .reg .pred e,p0,pt,pc,pe,pd; .reg .b32 f,i<4>; .reg .b64 xa<4>,xb<4>;",
        "elect.sync _|e,0xffffffff; setp.eq.b32 pt,0,0;",
        "and.b32 f,$8,1; setp.ne.b32 pc,f,0; and.pred pc,pc,e;",
        "and.b32 f,$8,2; setp.ne.b32 p0,f,0;",
        "and.b32 f,$8,4; setp.ne.b32 pe,f,0; and.pred pe,pe,e;",
        "and.b32 f,$8,8; setp.ne.b32 pd,f,0; and.pred pd,pd,e;",
        "mov.b32 i0,$3; or.b32 i1,i0,536870928; or.b32 i2,i0,1073741856;",
        "or.b32 i3,i0,1610612784;",
        f"@pc {cp} [$6],$7;",
        f"@e {cp} [$4],$5;",
    ]
    for k in range(4):
        code.append(f"add.s64 xa{k},$1,{2 * k}; add.s64 xb{k},$2,{2 * k};")
    for k in range(4):
        code.append(f"@e {mma} [$0],xa{k},xb{k},i{k},[$4],[$6],{'pt' if k else 'p0'};")
    code.append(f"@pe {arrive} [$9]; @pd {arrive} [$10]; }}")
    kinds = "rllrrlrlrrr"
    operands = (d, a, b, instruction, sfa, sfa_src, sfb, sfb_src, flags, empty, done)
    values = [(Uint64 if k == "l" else Uint32)(v) for k, v in zip(kinds, operands)]
    return "\n".join(code), ",".join(kinds) + ",~{memory}", values
