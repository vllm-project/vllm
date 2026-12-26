# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx942 (MI300X) replacements for the gfx950 instructions the mono kernel
uses (`mfma_bf16_k32` as in vLLM's DeepSeek-V4.1 mono decode,
`vllm/models/deepseek_v41/amd/mono/common/gfx942.py`)."""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T


def mfma_bf16_k32(a, b, c):
    """The 16x16x32 bf16 product of gfx950's `mfma_f32_16x16x32_bf16` as two
    16x16x16 bf16 MFMAs: lane l holds K 8 (l // 16) .. + 8 in `a` and
    `b` (8 bf16 each). The first MFMA takes elements 0 .. 3 of every lane,
    the second elements 4 .. 7, so together they cover all 32 K."""
    a16 = fx.Vector(a).bitcast(fx.Int16)
    b16 = fx.Vector(b).bitcast(fx.Int16)
    for h in range(2):
        ah = fx.Vector.from_elements([a16[4 * h + i] for i in range(4)], fx.Int16)
        bh = fx.Vector.from_elements([b16[4 * h + i] for i in range(4)], fx.Int16)
        c = fx.Vector(
            rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [ah, bh, c, 0, 0, 0])
        )
    return c
