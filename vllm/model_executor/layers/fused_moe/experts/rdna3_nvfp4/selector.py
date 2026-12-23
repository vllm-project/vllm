# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .config import Config

# Inclusive token limits in order of increasing batch size. Only specialize
# measured shapes. Other RDNA 3/3.5 devices use the original top-8 policy.
_DEFAULT = (3, 12, 128, 512, 1536)
_GFX1151_LIMITS = {
    # (hidden, intermediate, experts, top_k)
    (2048, 512, 256, 2): (3, 48, 128, 1024, 1536),
    (2048, 512, 256, 16): (3, 12, 96, 256, 1536),
    (2048, 512, 512, 8): (3, 12, 128, 640, 1536),
}


def select_config(
    tokens: int, topk: int, experts: int, hidden: int, intermediate: int, gfx1151: bool
) -> Config:
    limits = _DEFAULT
    if gfx1151:
        limits = _GFX1151_LIMITS.get((hidden, intermediate, experts, topk), limits)
    for upper, schedule in zip(limits, Config):
        if tokens <= upper:
            return schedule
    return Config.LONG
