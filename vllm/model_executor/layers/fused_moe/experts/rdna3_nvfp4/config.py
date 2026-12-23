# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from enum import Enum, auto

SCALE_CODES = 256
PALETTE_WORDS = 4
MAX_LOCAL_ROUTES = 1024
WAVE = 32
THREADS = 128
MMA = 16
GROUP_K = 16
DOT_ROWS = 4
DOT_LIMIT = 4
BLOCK_M = 2 * MMA
BLOCK = 64
GATE_M = 96
TAIL_ROWS = 2 * MMA


class Config(Enum):
    DIRECT = auto()
    STRIPS = auto()
    BATCHED = auto()
    MIXED = auto()
    MEDIUM = auto()
    LONG = auto()
