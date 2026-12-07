# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/moe_plan.py
"""Every per-step decision of which MoE ug flags (UGF) and intermediate rows
(MID) the ug stage writes and the down stage reads, defined once.

The route table (`stage_route`) gives each expert with picks a slot of U, its
picks a run from `slot_first`, and, past one token tile, its picks tiles of
`TILE` from `tile_first` (each tile's slot `tile_slot`). An ug task covers
a unit -- a slot, or past one token tile a pick tile -- and one of `ug_parts` parts
of the intermediate; its flag is `ug_flag`. A down round polls each of its
slots' flags (`polled_tile` its tiles) before it reads their MID rows. Called
by the kernel on traced Int32 and by the CPU property test on Python ints.
"""

import os

from vllm.models.deepseek_v41.amd.mono.common.arch import GFX942
from vllm.models.deepseek_v41.amd.mono.common.plan import cdiv, imin

# The picks a pick tile takes: a token tile's (``stages.gemv.TILE``), whose x
# rows the ug task of the tile gathers into LDS. 6 on gfx942, 16 elsewhere.
TILE = 6 if GFX942 else 16


def pick_tiles(count):
    """A slot's pick tiles: its `count` picks, `TILE` a tile."""
    return cdiv(count, TILE)


def ug_parts(groups, ug_groups):
    """A unit's ug parts: the expert's `groups` FP4 groups of its real width,
    `ug_groups` a part. A part wholly in the padding is not run: MID's padded
    columns stay the step's zeros, against zero weights in down."""
    return cdiv(groups, ug_groups)


def ug_flag(unit, part, ug_parts):
    """The UGF pair of ug task (`unit`, `part`), `ug_parts` parts a unit."""
    return unit * ug_parts + part


def ug_tasks(units, ug_parts):
    """A step's ug tasks: every part of each of its `units`."""
    return units * ug_parts


def tile_pick0(slot_first, tile, tile_first):
    """Pick tile `tile`'s first pick, its slot's picks from `slot_first` and
    tiles from `tile_first`."""
    return slot_first + (tile - tile_first) * TILE


def polled_tile(tile_first, tiles, j):
    """The pick tile a down round polls as a slot's `j`-th, the slot's
    `tiles` tiles from `tile_first`: the last past them."""
    return tile_first + imin(j, tiles - 1)


def down_y(tp, tokens, experts):
    """Whether a build's down stage runs by queue units (`moe.run_down_y`): the
    MID rows and each pick's bf16 contribution as tagged pairs, units of (slot,
    hidden block) from a queue, no UGF flags. gfx950 only (the gfx942 stages
    keep their contributions in LDS). VLLM_DSV41_MONO_DOWN_Y=0 / 1 forces it
    off / on for A/B runs. Otherwise by the layer bench's (graph of 16 layers, merged
    K2 + K1 launches and tuned paths of the integrated tree) result, us a
    layer, down_y on against off:
      target  TP2: every width -1..-7% (measured before the tuned TP4 / TP8 paths)
              TP4: 6 rows -4.8, 12 -2.4, 18 -0.4, 24 +-0.5, 30 +0.6..+3.4,
                   36 -0.3..+1.2, 48 +4.3..+5.6 (on the tuned paths the gain is
                   gone above 24 rows)
              TP8: 6 rows -1.7, 12 rows -0.9 (plain) / +0.5 (merged), 24 rows +1.7
      draft (128 experts)  TP2: -2..-5% to 20 rows, 40 rows +-0.1%
              TP4: 5 / 10 / 20 / 40 rows -2.7 / -2.1 / -0.2 / +0.1 us
              TP8: 5 rows +5%, 20 rows +1%, 40 rows +3% (before the tuned paths)
      draft on the tuned paths  TP8: 5 / 10 / 20 rows +2.4 / -2.2 / +0.6 us"""
    if GFX942:
        return False
    force = os.environ.get("VLLM_DSV41_MONO_DOWN_Y", "auto")
    if force in ("0", "1"):
        return force == "1"
    if experts > 128:
        return tp < 4 or tokens <= (24 if tp == 4 else 12)
    return (tp < 8 and tokens <= 20) or (tp == 8 and tokens == 10)
