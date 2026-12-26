# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

# FlyDSL specializes on (activation, gate beta, up beta). Down is ungated.
DOWN = ("down", 0.0, 0.0)
SCALE_CODES = 256
PALETTE_WORDS = 4
MAX_LOCAL_ROUTES = 1024
WAVE = 32
THREADS = 128
MMA = 16
GROUP_K = 16
DOT_ROWS = 4
DOT_LIMIT = 4
BLOCK_M = 3 * MMA
BLOCK = 64
TAIL_ROWS = 2 * MMA


def situ_config_error(beta: float | None, linear_beta: float | None) -> str | None:
    if beta is None or not math.isfinite(beta) or beta <= 0:
        return "SiTU requires a positive finite activation_situ_beta"
    if linear_beta is not None and not math.isfinite(linear_beta):
        return "SiTU requires a finite activation_situ_linear_beta when provided"
    return None


def dot_layout(k: int, pair: bool, steps: int) -> tuple[int, int]:
    # A power-of-two lane group must partition the complete K windows.
    if k % (steps * GROUP_K):
        steps = 1
    chunks = k // (GROUP_K * steps)
    return steps, min(WAVE if pair else 8, chunks & -chunks)


def wave_layout(k: int) -> tuple[int, int]:
    """K16 groups per lane and half-waves sharing a packed WMMA window."""
    if k % 256 == 0:
        return 8, 2
    if k % 128 == 0:
        return 4, 2
    if k % 64 == 0:
        return 4, 1
    return 1, 1
