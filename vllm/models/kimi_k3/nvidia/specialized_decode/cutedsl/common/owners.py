# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Owner layout of the hidden / latent / router-sliced stages (k31-gb300 WIDE-7, "O32").

At TP <= 32 every rank owns 1/TP of each sliced width (the served layout, unchanged).
Above 32 ranks (TP48) the widths do not divide (7168/48, 3584/48, 896/48), so the first
32 ranks keep TP32's ownership (224 hidden / 112 latent / 28 router rows) and ranks
32.. own none: reductions sum every rank's partial (TP sources), gathers read the 32
owners. Same summands, same rank order, no added rounding."""

OWNER_CAP = 32


def owners(tp: int) -> int:
    """Ranks that own a slice of a sliced width."""
    return min(tp, OWNER_CAP)


def shard(tp: int, width: int) -> int:
    """Owned rows/columns of `width` per owner rank."""
    n = owners(tp)
    assert width % n == 0, (width, tp)
    return width // n


def owns(tp: int, rank: int) -> bool:
    return rank < owners(tp)
