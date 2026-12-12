# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Peer-buffer regions of the o_proj all-reduce (AR#1)."""

from .comm import Region, W

GRID, THREADS, OW = 256, 256, 4
NT_RS = 32 * 32  # RS region: atoms a key (source rank): 32 tiles x 32 atoms
NT_AG = 32  # AG region: atoms a key (tile b)


def regions(off_rs, off_ag):
    return Region(off_rs, W, NT_RS), Region(off_ag, GRID, NT_AG)


def region_dwords():
    return Region.dwords(W, NT_RS), Region.dwords(GRID, NT_AG)
