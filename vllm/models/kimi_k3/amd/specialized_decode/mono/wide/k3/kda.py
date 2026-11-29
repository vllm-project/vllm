# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from sgl-project/sgl-amd-mono at a04ceab (Apache-2.0):
# sgl_amd_mono/kimi_k3/gfx950/attention/kda.py (the shapes and loads the wide
# launch reads)
"""Kimi-K3's KDA layout at TP8: the in_proj rows a rank holds and the loads the
wide KDA stage shares with K1."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.common.ops import (
    hw_exp2,
    rsrc,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.k3.dims import (
    HD,
    HIDDEN,
    LOG2E,
    NH,
    PROJ,
)

__all__ = ["HD", "HIDDEN", "NH", "PROJ"]

QKV = 3 * PROJ
G2_0 = QKV
FA_0 = G2_0 + PROJ  # 6144
BETA_0 = FA_0 + HD  # 6272
NPROJ = 6288  # in_proj rows a rank holds (6284 + 4 pad)
VCH = 16  # state rows a K1 KDA task
NVCH = HD // VCH  # 8
CONV_W = 4


def ld_bf(ptr, i, cm=0):
    return fx.Float32(
        fx.BFloat16(
            bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.bf16, cache_modifier=cm)
        )
    )


def ld_f32(ptr, i):
    return fx.Float32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.f32))


def sigmoid(z):
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))
