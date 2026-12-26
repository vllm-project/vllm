# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""K7 BF16 split-K with the MegaMoE NVFP4 x stage in its epilogue (DEP decode MoE front).

The DEP MoE latent down projection (`latent = x @ W_down^T`, [T, 3584] BF16) is consumed only by MegaMoE's input
staging (`prepare_megamoe_nvfp4_inputs(stage="x")`: static input scale 1.0, E2M1 values with one E4M3 scale per 16
values, packed into the symmetric buffer's `x` [T, 1792] uint8 and `x_sf` [T, 56] int32). That stage is a separate
312-CTA launch that waits for SMs behind the front's GEMMs (about 7.6 us in a served DEP32 step for about 1 us of
work).

Here the subtile owner, after its K7 reduction and BF16 rounding (the same BF16 latent as K7SplitKGemm), quantizes the
values it holds and stores the codes and scales directly. In swap-AB each epilogue thread holds one latent feature for
32 tokens, so one NVFP4 group (16 consecutive features of one token) is one half-warp: the group max is a 4-step
butterfly over lanes, each lane computes its code, codes pair into bytes across lanes, four bytes into a word.
Per value, as the Triton stage: block_scale = clamp(amax * fp32(1/6), 2^-9, 448) -> E4M3 (RN); code = RNE of
|v / scale| (div.rn) on {0, .5, 1, 1.5, 2, 3, 4, 6} with the stage's thresholds; sign bit if v < 0 and code != 0.
The BF16 latent is still stored (cheap; the codes can be checked against the Triton stage on it). Bitwise equal to
the Triton stage."""

from functools import cache

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Int64, Uint32
from cutlass.cute import experimental as cute_ext
from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import _store_shared_remote_v4

from ..common.primitives import asm
from .k7_bf import K7SplitKGemm
from .splitk import _fence_tcgen05, _smem, _wait_cluster

__all__ = ["K7SplitKGemmQ"]


_GROUP_PTX = "{ .reg .f32 v<16>, a, bs, scf, m, t<7>; .reg .b16 p, h, h2; .reg .b32 sc, c<16>, x, u; .reg .pred pr, ng; shl.b32 x, $3, 16; mov.b32 v0, x; and.b32 x, $3, 0xFFFF0000; mov.b32 v1, x; shl.b32 x, $4, 16; mov.b32 v2, x; and.b32 x, $4, 0xFFFF0000; mov.b32 v3, x; shl.b32 x, $5, 16; mov.b32 v4, x; and.b32 x, $5, 0xFFFF0000; mov.b32 v5, x; shl.b32 x, $6, 16; mov.b32 v6, x; and.b32 x, $6, 0xFFFF0000; mov.b32 v7, x; shl.b32 x, $7, 16; mov.b32 v8, x; and.b32 x, $7, 0xFFFF0000; mov.b32 v9, x; shl.b32 x, $8, 16; mov.b32 v10, x; and.b32 x, $8, 0xFFFF0000; mov.b32 v11, x; shl.b32 x, $9, 16; mov.b32 v12, x; and.b32 x, $9, 0xFFFF0000; mov.b32 v13, x; shl.b32 x, $10, 16; mov.b32 v14, x; and.b32 x, $10, 0xFFFF0000; mov.b32 v15, x; abs.f32 a, v0; abs.f32 m, v1; max.f32 a, a, m; abs.f32 m, v2; max.f32 a, a, m; abs.f32 m, v3; max.f32 a, a, m; abs.f32 m, v4; max.f32 a, a, m; abs.f32 m, v5; max.f32 a, a, m; abs.f32 m, v6; max.f32 a, a, m; abs.f32 m, v7; max.f32 a, a, m; abs.f32 m, v8; max.f32 a, a, m; abs.f32 m, v9; max.f32 a, a, m; abs.f32 m, v10; max.f32 a, a, m; abs.f32 m, v11; max.f32 a, a, m; abs.f32 m, v12; max.f32 a, a, m; abs.f32 m, v13; max.f32 a, a, m; abs.f32 m, v14; max.f32 a, a, m; abs.f32 m, v15; max.f32 a, a, m; mul.rn.f32 bs, a, 0f3E2AAAAB; max.f32 bs, bs, 0f3B000000; min.f32 bs, bs, 0f43E00000; cvt.rn.satfinite.e4m3x2.f32 p, 0f00000000, bs; cvt.u32.u16 sc, p; and.b32 $2, sc, 0xff; cvt.rn.f16x2.e4m3x2 x, p; mov.b32 {h, h2}, x; cvt.f32.f16 scf, h; mul.rn.f32 t0, scf, 0f3E800000; mul.rn.f32 t1, scf, 0f3F400000; mul.rn.f32 t2, scf, 0f3FA00000; mul.rn.f32 t3, scf, 0f3FE00000; mul.rn.f32 t4, scf, 0f40200000; mul.rn.f32 t5, scf, 0f40600000; mul.rn.f32 t6, scf, 0f40A00000; abs.f32 m, v0; mov.u32 c0, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c0, c0, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c0, c0, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c0, c0, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c0, c0, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c0, c0, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c0, c0, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c0, c0, x; setp.lt.f32 ng, v0, 0f00000000; setp.ne.u32 pr, c0, 0; and.pred ng, ng, pr; @ng or.b32 c0, c0, 8; abs.f32 m, v1; mov.u32 c1, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c1, c1, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c1, c1, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c1, c1, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c1, c1, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c1, c1, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c1, c1, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c1, c1, x; setp.lt.f32 ng, v1, 0f00000000; setp.ne.u32 pr, c1, 0; and.pred ng, ng, pr; @ng or.b32 c1, c1, 8; abs.f32 m, v2; mov.u32 c2, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c2, c2, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c2, c2, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c2, c2, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c2, c2, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c2, c2, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c2, c2, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c2, c2, x; setp.lt.f32 ng, v2, 0f00000000; setp.ne.u32 pr, c2, 0; and.pred ng, ng, pr; @ng or.b32 c2, c2, 8; abs.f32 m, v3; mov.u32 c3, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c3, c3, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c3, c3, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c3, c3, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c3, c3, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c3, c3, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c3, c3, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c3, c3, x; setp.lt.f32 ng, v3, 0f00000000; setp.ne.u32 pr, c3, 0; and.pred ng, ng, pr; @ng or.b32 c3, c3, 8; abs.f32 m, v4; mov.u32 c4, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c4, c4, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c4, c4, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c4, c4, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c4, c4, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c4, c4, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c4, c4, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c4, c4, x; setp.lt.f32 ng, v4, 0f00000000; setp.ne.u32 pr, c4, 0; and.pred ng, ng, pr; @ng or.b32 c4, c4, 8; abs.f32 m, v5; mov.u32 c5, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c5, c5, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c5, c5, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c5, c5, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c5, c5, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c5, c5, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c5, c5, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c5, c5, x; setp.lt.f32 ng, v5, 0f00000000; setp.ne.u32 pr, c5, 0; and.pred ng, ng, pr; @ng or.b32 c5, c5, 8; abs.f32 m, v6; mov.u32 c6, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c6, c6, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c6, c6, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c6, c6, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c6, c6, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c6, c6, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c6, c6, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c6, c6, x; setp.lt.f32 ng, v6, 0f00000000; setp.ne.u32 pr, c6, 0; and.pred ng, ng, pr; @ng or.b32 c6, c6, 8; abs.f32 m, v7; mov.u32 c7, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c7, c7, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c7, c7, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c7, c7, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c7, c7, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c7, c7, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c7, c7, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c7, c7, x; setp.lt.f32 ng, v7, 0f00000000; setp.ne.u32 pr, c7, 0; and.pred ng, ng, pr; @ng or.b32 c7, c7, 8; abs.f32 m, v8; mov.u32 c8, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c8, c8, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c8, c8, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c8, c8, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c8, c8, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c8, c8, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c8, c8, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c8, c8, x; setp.lt.f32 ng, v8, 0f00000000; setp.ne.u32 pr, c8, 0; and.pred ng, ng, pr; @ng or.b32 c8, c8, 8; abs.f32 m, v9; mov.u32 c9, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c9, c9, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c9, c9, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c9, c9, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c9, c9, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c9, c9, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c9, c9, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c9, c9, x; setp.lt.f32 ng, v9, 0f00000000; setp.ne.u32 pr, c9, 0; and.pred ng, ng, pr; @ng or.b32 c9, c9, 8; abs.f32 m, v10; mov.u32 c10, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c10, c10, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c10, c10, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c10, c10, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c10, c10, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c10, c10, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c10, c10, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c10, c10, x; setp.lt.f32 ng, v10, 0f00000000; setp.ne.u32 pr, c10, 0; and.pred ng, ng, pr; @ng or.b32 c10, c10, 8; abs.f32 m, v11; mov.u32 c11, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c11, c11, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c11, c11, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c11, c11, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c11, c11, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c11, c11, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c11, c11, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c11, c11, x; setp.lt.f32 ng, v11, 0f00000000; setp.ne.u32 pr, c11, 0; and.pred ng, ng, pr; @ng or.b32 c11, c11, 8; abs.f32 m, v12; mov.u32 c12, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c12, c12, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c12, c12, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c12, c12, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c12, c12, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c12, c12, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c12, c12, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c12, c12, x; setp.lt.f32 ng, v12, 0f00000000; setp.ne.u32 pr, c12, 0; and.pred ng, ng, pr; @ng or.b32 c12, c12, 8; abs.f32 m, v13; mov.u32 c13, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c13, c13, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c13, c13, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c13, c13, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c13, c13, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c13, c13, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c13, c13, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c13, c13, x; setp.lt.f32 ng, v13, 0f00000000; setp.ne.u32 pr, c13, 0; and.pred ng, ng, pr; @ng or.b32 c13, c13, 8; abs.f32 m, v14; mov.u32 c14, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c14, c14, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c14, c14, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c14, c14, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c14, c14, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c14, c14, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c14, c14, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c14, c14, x; setp.lt.f32 ng, v14, 0f00000000; setp.ne.u32 pr, c14, 0; and.pred ng, ng, pr; @ng or.b32 c14, c14, 8; abs.f32 m, v15; mov.u32 c15, 0; setp.gt.f32 pr, m, t0; selp.u32 x, 1, 0, pr; add.u32 c15, c15, x; setp.ge.f32 pr, m, t1; selp.u32 x, 1, 0, pr; add.u32 c15, c15, x; setp.gt.f32 pr, m, t2; selp.u32 x, 1, 0, pr; add.u32 c15, c15, x; setp.ge.f32 pr, m, t3; selp.u32 x, 1, 0, pr; add.u32 c15, c15, x; setp.gt.f32 pr, m, t4; selp.u32 x, 1, 0, pr; add.u32 c15, c15, x; setp.ge.f32 pr, m, t5; selp.u32 x, 1, 0, pr; add.u32 c15, c15, x; setp.gt.f32 pr, m, t6; selp.u32 x, 1, 0, pr; add.u32 c15, c15, x; setp.lt.f32 ng, v15, 0f00000000; setp.ne.u32 pr, c15, 0; and.pred ng, ng, pr; @ng or.b32 c15, c15, 8; mov.u32 u, 0; shl.b32 x, c0, 0; or.b32 u, u, x; shl.b32 x, c1, 4; or.b32 u, u, x; shl.b32 x, c2, 8; or.b32 u, u, x; shl.b32 x, c3, 12; or.b32 u, u, x; shl.b32 x, c4, 16; or.b32 u, u, x; shl.b32 x, c5, 20; or.b32 u, u, x; shl.b32 x, c6, 24; or.b32 u, u, x; shl.b32 x, c7, 28; or.b32 u, u, x; mov.b32 $0, u; mov.u32 u, 0; shl.b32 x, c8, 0; or.b32 u, u, x; shl.b32 x, c9, 4; or.b32 u, u, x; shl.b32 x, c10, 8; or.b32 u, u, x; shl.b32 x, c11, 12; or.b32 u, u, x; shl.b32 x, c12, 16; or.b32 u, u, x; shl.b32 x, c13, 20; or.b32 u, u, x; shl.b32 x, c14, 24; or.b32 u, u, x; shl.b32 x, c15, 28; or.b32 u, u, x; mov.b32 $1, u; }"


@asm((Uint32, Uint32, Uint32), pure=True)
def _nvfp4_group(w0, w1, w2, w3, w4, w5, w6, w7):
    """NVFP4 of 16 consecutive BF16 (8 words, address order) as the Triton x stage (static scale 1): two words of
    E2M1 codes (value 2k in the low nibble of byte k) and the E4M3 block scale byte
    (clamp(amax * fp32(1/6), 2^-9, 448) -> e4m3 RN). The stage compares RN(v / s) with the RNE thresholds
    {.25, .75, 1.25, 1.75, 2.5, 3.5, 5}; here |v| is compared with threshold * s (exact: <= 7 significant bits).
    Equivalent: v (8-bit significand) / s (4-bit) is either exactly a threshold or >= ~5e-5 relative away from it,
    far outside the RN interval (2^-24), so RN never moves the quotient across a threshold; v < 0 <=> RN(v/s) < 0
    (no underflow: |v / s| >= 2^-142). Bitwise equal to the Triton stage."""
    return (
        _GROUP_PTX,
        "=r,=r,=r," + ",".join(["r"] * 8),
        tuple(Uint32(w) for w in (w0, w1, w2, w3, w4, w5, w6, w7)),
    )


@asm(tuple([Uint32] * 4))
def _ldg_v4(address):
    return (
        "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        (address,),
    )


@asm()
def _stg_v4(address, a, b, c, d):
    return (
        "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
        (address, Uint32(a), Uint32(b), Uint32(c), Uint32(d)),
    )


@asm()
def _st_u16(address, value):
    return (
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.global.u16 [$0], h; }",
        "l,r,~{memory}",
        (address, Uint32(value)),
    )


@asm()
def _bar_epi():
    """Named barrier 1 over the 128 epilogue threads (orders their global stores before the readback)."""
    return "bar.sync 1, 128;", "~{memory}", ()


class K7SplitKGemmQ(K7SplitKGemm):
    """K7SplitKGemm (BF16 out) + the NVFP4 x stage of its output: `xq` / `xsf` are the byte addresses of the
    symmetric buffer's x [T, K/2] uint8 and x_sf [T, K/64] int32 rows (`xq_stride` / `xsf_stride` bytes per row);
    only rows < `ntok` are stored. No early PDL trigger: a PDL-launched MegaMoE starts at this kernel's end instead
    of occupying SMs (idle in its griddepcontrol.wait) that the side stream's shared expert needs."""

    pdl_trigger = False

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
        a_map: cutlass.Int64, xq: cutlass.Int64, xsf: cutlass.Int64, xq_stride: cutlass.Int32,
        xsf_stride: cutlass.Int32, ntok: cutlass.Int32, yq: cutlass.Int64, y_stride: cutlass.Int32,
        stream: _cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            a, b, c, bias, a_map, xq, xsf, xq_stride, xsf_stride, ntok, yq, y_stride
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
        a_map: cutlass.Int64, xq: cutlass.Int64, xsf: cutlass.Int64, xq_stride: cutlass.Int32,
        xsf_stride: cutlass.Int32, ntok: cutlass.Int32, yq: cutlass.Int64, y_stride: cutlass.Int32,
    ):  # fmt: skip
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
            self.mma_tiler_mn,
        )  # fmt: skip

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        bar_full = _smem(cutlass.Int64, stages, 8).iterator
        bar_empty = _smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = _smem(cutlass.Int64, 1, 8).iterator
        bar_mma_epilog = _smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = _smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = _smem(cutlass.Int32, 1, 4).iterator
        mailbox, bar_reduce, bar_free = sA, bar_mma_epilog, bar_mma_epilog
        if cutlass.const_expr(self.split_k > 1):
            if cutlass.const_expr(self.alias):
                bar_free = _smem(cutlass.Int64, 1, 8).iterator  # K7 alias
            else:
                mailbox = _smem(cutlass.Float32, self.mailbox_elements, 128)
            bar_reduce = _smem(cutlass.Int64, self.subtiles, 8).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    for j in range(self.subtiles):
                        cute.arch.mbarrier_init(bar_reduce + j, 1)
                    if cutlass.const_expr(self.alias):
                        cute.arch.mbarrier_init(bar_free, self.split_k)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        k_tiles = cute.size(mA, mode=[1]) // self.cta_k
        k_tile_start = (split_rank * k_tiles) // self.split_k
        k_tile_count = ((split_rank + 1) * k_tiles) // self.split_k - k_tile_start

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            self.weight_warp(bar_full, bar_empty, sA, a_map, bidx * self.cta_m, *tiles)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                tmem_base_ptr, acc_layout, k_blocks, k_tile_count,
            )  # fmt: skip
        elif warp_idx >= 4:
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            rtile = cute.local_tile(
                mBias, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx)
            )
            self.epilog_warp_q(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile, rtile,
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank,
                xq, xsf, xq_stride, xsf_stride, ntok, bidx * self.cta_m, n_idx * self.cta_n, yq, y_stride,
                sB, bar_free,
            )  # fmt: skip

    @cute.experimental.jit
    def quant_store(self, epi_tid: cutlass.Int32, yq: cutlass.Int64, y_stride: cutlass.Int32, xq: cutlass.Int64,
                    xsf: cutlass.Int64, xq_stride: cutlass.Int32, xsf_stride: cutlass.Int32, ntok: cutlass.Int32,
                    feat0: cutlass.Int32, tok0: cutlass.Int32):  # fmt: skip
        """NVFP4 of the BF16 subtile just stored (features feat0 .. +127, tokens tok0 .. +31), read back from global:
        thread i takes token tok0 + i % 32 and features feat0 + 32 (i // 32) .. +31 (two NVFP4 groups)."""
        _bar_epi()
        tok = tok0 + epi_tid % 32
        f = feat0 + (epi_tid // 32) * 32
        if tok < ntok:
            src = yq + (Int64(tok) * Int64(y_stride) + Int64(f)) * Int64(2)
            a0, a1, a2, a3 = _ldg_v4(src)
            b0, b1, b2, b3 = _ldg_v4(src + Int64(16))
            c0, c1, c2, c3 = _ldg_v4(src + Int64(32))
            d0, d1, d2, d3 = _ldg_v4(src + Int64(48))
            q0, q1, s0 = _nvfp4_group(a0, a1, a2, a3, b0, b1, b2, b3)
            q2, q3, s1 = _nvfp4_group(c0, c1, c2, c3, d0, d1, d2, d3)
            _stg_v4(xq + Int64(tok) * Int64(xq_stride) + Int64(f // 2), q0, q1, q2, q3)
            _st_u16(
                xsf + Int64(tok) * Int64(xsf_stride) + Int64(f // 16),
                s0 | (s1 << Uint32(8)),
            )

    @cute.experimental.jit
    def epilog_warp_q(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, gD_tile: cute.Tensor, gR_tile: cute.Tensor,
        epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr,
        mailbox, bar_reduce, split_rank: cutlass.Int32,
        xq: cutlass.Int64, xsf: cutlass.Int64, xq_stride: cutlass.Int32, xsf_stride: cutlass.Int32,
        ntok: cutlass.Int32, feat0: cutlass.Int32, tok0: cutlass.Int32, yq: cutlass.Int64, y_stride: cutlass.Int32,
        sB=None, bar_free=None,
    ):  # fmt: skip
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _fence_tcgen05()
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.epi_n)
        load_op = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype,
            epi_tile, False,
        )  # fmt: skip
        acc_epi = cute.flat_divide(acc_view, epi_tile)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            load_op, acc_epi[None, None, 0, 0]
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rmem = cute.AddressSpace.rmem
        rAcc = cute_ext.allocate(self.acc_dtype, rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _fence_tcgen05()
        mbase = self.alias_free(epi_tid, mailbox, sB, bar_free)
        vpt, vpp = self.vpt, self.vpp
        blk, nsub = self.owned, self.subtiles
        rot = ((split_rank + Int32(1)) * blk) % nsub
        if cutlass.const_expr(self.dyn_epi):
            # K7 dyn_epi: one copy of the peer / owner (+ NVFP4 quant) code, runtime
            # subtile loop in the unrolled loop's order
            for jj in cutlass.range(nsub, unroll=1):
                j = (jj + rot) % nsub
                cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
                if jj == nsub - 1:
                    cute.arch.fence_view_async_tmem_load()
                    _fence_tcgen05(before=True)
                    cute.arch.mbarrier_arrive(bar_tmem_alloc)
                owner = j // blk
                base = (j - owner * blk) * (self.split_k - 1) * vpp
                if split_rank != owner:
                    peer = split_rank
                    if split_rank > owner:
                        peer = split_rank - Int32(1)
                    self.send_partial(
                        rAcc, mailbox, mbase, base, peer, epi_tid, bar_reduce + j, owner
                    )
                else:
                    self.owner_reduce(rAcc, mailbox, mbase, base, epi_tid, bar_reduce + j)
                    rD.store(rAcc.load().to(c_dtype))
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
                    self.quant_store(
                        epi_tid, yq, y_stride, xq, xsf, xq_stride, xsf_stride, ntok,
                        feat0, tok0 + j * self.epi_n,
                    )  # fmt: skip
        for jj in cutlass.range_constexpr(0 if self.dyn_epi else nsub):
            j = jj
            if cutlass.const_expr(self.split_k > 1):
                j = (Int32(jj) + rot) % nsub
            cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
            if cutlass.const_expr(jj == nsub - 1):
                cute.arch.fence_view_async_tmem_load()
                _fence_tcgen05(before=True)
                cute.arch.mbarrier_arrive(bar_tmem_alloc)
            if cutlass.const_expr(self.split_k > 1):
                owner = j // blk
                base = (j - owner * blk) * (self.split_k - 1) * vpp
                if split_rank != owner:
                    peer = split_rank
                    if split_rank > owner:
                        peer = split_rank - Int32(1)
                    if cutlass.const_expr(self.alias):
                        self.send_partial(
                            rAcc, mailbox, mbase, base, peer, epi_tid, bar_reduce + j,
                            owner,
                        )  # fmt: skip
                    else:
                        for i in cutlass.range_constexpr(0, vpt, 4):
                            words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
                            slot = (
                                mailbox.iterator
                                + base
                                + peer * vpp
                                + (i // 4) * (4 * self.epilog_threads)
                            )
                            slot = slot + epi_tid * 4
                            _store_shared_remote_v4(*words, slot, bar_reduce + j, owner)
                else:
                    if cutlass.const_expr(self.alias):
                        self.owner_reduce(
                            rAcc, mailbox, mbase, base, epi_tid, bar_reduce + j
                        )
                    else:
                        if epi_tid == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_reduce + j, self.subtile_bytes
                            )
                        _wait_cluster(bar_reduce + j, Int32(0))
                        for p in cutlass.range_constexpr(self.split_k - 1):
                            for i in cutlass.range_constexpr(vpt):
                                chunk = (
                                    base
                                    + p * vpp
                                    + (i // 4) * (4 * self.epilog_threads)
                                    + i % 4
                                )
                                rAcc[i] = rAcc[i] + mailbox[chunk + epi_tid * 4]
                    rD.store(rAcc.load().to(c_dtype))
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
                    self.quant_store(
                        epi_tid,
                        yq,
                        y_stride,
                        xq,
                        xsf,
                        xq_stride,
                        xsf_stride,
                        ntok,
                        feat0,
                        tok0 + j * self.epi_n,
                    )
            else:
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
                self.quant_store(
                    epi_tid,
                    yq,
                    y_stride,
                    xq,
                    xsf,
                    xq_stride,
                    xsf_stride,
                    ntok,
                    feat0,
                    tok0 + j * self.epi_n,
                )


@cache
def compile_bfq(tactic, arch):
    """Code-only cache (as compile_bf): one compile per (tactic, arch), shared by every layer."""
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.BFloat16)
    kernel = K7SplitKGemmQ(tactic=tactic)
    args = (
        fake(1),
        fake(1),
        y,
        y,
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        make_fake_stream(),
    )
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class K7BfQProjection:
    """`out = x @ weight^T` (BF16) on K7 + the NVFP4 x stage of `out` into (xq, xsf), one tactic per row count."""

    def __init__(self, weight, tactics):
        from .projection import PreparedProjection

        self.base = PreparedProjection(weight, {})
        self.tactics = dict(tactics)
        self.kernels = {}

    def prepare(self):
        import torch

        from ..common.host import architecture

        b = self.base
        with torch.accelerator.device_index(b.device.index):
            for rows, t in self.tactics.items():
                assert t.mma_m == 128 and t.epi_n == 32, (
                    "needs 128-row tiles, 32-token subtiles (32 values per thread)"
                )
                self.kernels[rows] = (
                    compile_bfq(t, architecture(b.device)),
                    b.weight_map(t.mma_m),
                )
        return self

    def serves(self, rows):
        return rows in self.kernels

    def run(self, x, out, xq, xsf):
        """Run on x [T, K] BF16; out [T, N] BF16; xq [>=T, N/2] uint8 and xsf [>=T, N/64] int32 (row-major, same device)."""
        from ..common.host import stream as current_stream
        from .projection import matrix_view

        b = self.base
        t = x.shape[0]
        code, extra = self.kernels[t]
        y = matrix_view(out, output=True)
        code(
            b.weight_view,
            matrix_view(x),
            y,
            y,
            *extra,
            cutlass.Int64(xq.data_ptr()),
            cutlass.Int64(xsf.data_ptr()),
            cutlass.Int32(xq.stride(0) * xq.element_size()),
            cutlass.Int32(xsf.stride(0) * xsf.element_size()),
            cutlass.Int32(t),
            cutlass.Int64(out.data_ptr()),
            cutlass.Int32(out.stride(0)),
            current_stream(b.device),
        )
        return out
