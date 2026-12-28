# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Weight panels and WMMA schedules measured on Radeon 8060S."""

from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import lru_cache


@dataclass(frozen=True, slots=True)
class Tile:
    """One launch with a static reduction and a dynamic token count."""

    block_m: int
    block_n: int
    stage_k: int
    waves_m: int
    waves_n: int
    split: int = 1
    stages: int = 1
    overlap: bool = True
    stagger: bool = False
    group: int = 1
    mode: str = "swizzle"
    order: str = "even"
    unroll: int = 1
    prefetch: str = "none"
    operand_path: str = "shared"
    weight_cache: int = 0
    accumulation_k: int = 0
    # First column and smaller tile dimensions in the final workgroups.
    edge: tuple[int, int, int] = (0, 0, 0)


def _registers(m, n, split, **options):
    return Tile(
        m,
        n,
        32,
        1,
        1,
        split=split,
        stages=0,
        overlap=False,
        mode="none",
        operand_path="registers",
        **options,
    )


# fmt: off
_TILES = (
    Tile(16, 16, 64, 1, 1, overlap=False),  # 0
    Tile(16, 16, 64, 1, 1, overlap=False, weight_cache=7),  # 1
    Tile(16, 16, 64, 1, 1, overlap=False, weight_cache=7, accumulation_k=512),  # 2
    Tile(16, 16, 64, 1, 1, split=2, overlap=False),  # 3
    Tile(16, 16, 64, 1, 1, split=4, overlap=False),  # 4
    Tile(16, 16, 64, 1, 1, split=8, overlap=False),  # 5
    Tile(16, 16, 64, 1, 1, split=8, overlap=False, weight_cache=7),  # 6
    Tile(16, 32, 64, 1, 1, split=2, overlap=False, weight_cache=7,
        accumulation_k=512),  # 7
    _registers(32, 16, 2),  # 8
    _registers(32, 16, 2, weight_cache=7),  # 9
    _registers(32, 16, 4),  # 10
    Tile(32, 16, 64, 1, 1, overlap=False),  # 11
    Tile(32, 16, 64, 1, 1, overlap=False, weight_cache=7),  # 12
    Tile(32, 16, 64, 1, 1, overlap=False, weight_cache=7, accumulation_k=512),  # 13
    Tile(32, 16, 64, 1, 1, split=4, overlap=False),  # 14
    Tile(32, 16, 64, 1, 1, split=4, overlap=False, weight_cache=7),  # 15
    Tile(32, 16, 64, 1, 1, split=8, overlap=False),  # 16
    Tile(32, 32, 64, 1, 2, split=4, overlap=False, weight_cache=7,
        accumulation_k=256),  # 17
    _registers(48, 16, 2),  # 18
    _registers(48, 16, 4),  # 19
    _registers(48, 32, 2, weight_cache=6),  # 20
    Tile(48, 32, 64, 1, 1, split=4, overlap=False),  # 21
    Tile(48, 32, 64, 1, 1, split=4, overlap=False, weight_cache=6),  # 22
    Tile(48, 32, 64, 1, 1, weight_cache=7, accumulation_k=1024),  # 23
    Tile(48, 32, 64, 1, 2),  # 24
    Tile(48, 48, 64, 3, 1, stages=2, stagger=True, order='mid', unroll=4,
        prefetch='b', operand_path='a_registers', weight_cache=7),  # 25
    Tile(48, 64, 128, 1, 2),  # 26
    Tile(48, 64, 64, 1, 4, stagger=True),  # 27
    _registers(64, 16, 2),  # 28
    _registers(64, 32, 4),  # 29
    Tile(64, 32, 128, 2, 2, stagger=True),  # 30
    Tile(64, 32, 64, 2, 1, prefetch='both', weight_cache=6),  # 31
    Tile(64, 32, 64, 2, 1, stagger=True),  # 32
    Tile(64, 32, 64, 2, 2),  # 33
    Tile(64, 32, 64, 2, 2, weight_cache=7, accumulation_k=256),  # 34
    Tile(64, 32, 64, 2, 2, weight_cache=7, accumulation_k=512),  # 35
    Tile(64, 32, 64, 4, 1, unroll=2, operand_path='a_registers', weight_cache=6),  # 36
    Tile(64, 64, 64, 2, 2),  # 37
    Tile(64, 128, 64, 2, 2, stagger=True),  # 38
    Tile(64, 128, 64, 2, 4, stagger=True),  # 39
    Tile(64, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both',
        weight_cache=7),  # 40
    Tile(64, 256, 64, 2, 4),  # 41
    Tile(96, 32, 64, 2, 2),  # 42
    Tile(96, 48, 64, 6, 1, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=6),  # 43
    Tile(96, 64, 128, 2, 2),  # 44
    Tile(96, 64, 128, 2, 2, order='late'),  # 45
    Tile(96, 64, 64, 2, 2),  # 46
    Tile(96, 64, 64, 2, 2, order='mid', prefetch='both', weight_cache=4,
        edge=(5120, 32, 64)),  # 47
    Tile(96, 64, 64, 2, 2, order='mid', prefetch='both', weight_cache=6),  # 48
    Tile(96, 64, 64, 2, 2, unroll=2, prefetch='both', weight_cache=4,
        accumulation_k=512),  # 49
    Tile(96, 128, 64, 2, 2, stages=2, stagger=True, unroll=2),  # 50
    Tile(96, 128, 64, 2, 2, stagger=True),  # 51
    Tile(96, 128, 64, 2, 4),  # 52
    Tile(96, 128, 64, 2, 4, stages=2),  # 53
    Tile(128, 32, 64, 4, 1, prefetch='both', weight_cache=5),  # 54
    Tile(128, 32, 64, 4, 1, stages=2, order='word', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7, edge=(2560, 64, 32)),  # 55
    Tile(128, 32, 64, 4, 1, stagger=True),  # 56
    Tile(128, 64, 64, 4, 1),  # 57
    Tile(128, 64, 64, 4, 1, group=2),  # 58
    Tile(128, 64, 64, 4, 1, stagger=True),  # 59
    Tile(128, 64, 64, 4, 1, stagger=True, group=2),  # 60
    Tile(128, 64, 64, 4, 1, unroll=2, prefetch='both'),  # 61
    Tile(128, 128, 128, 2, 4),  # 62
    Tile(128, 128, 128, 4, 2),  # 63
    Tile(128, 128, 128, 4, 2, stagger=True),  # 64
    Tile(128, 128, 128, 4, 2, stagger=True, group=2),  # 65
    Tile(128, 128, 128, 4, 2, stagger=True, group=4),  # 66
    Tile(128, 128, 64, 2, 4, stagger=True),  # 67
    Tile(128, 128, 64, 4, 2, weight_cache=4, accumulation_k=512),  # 68
    Tile(128, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both',
        weight_cache=6),  # 69
    Tile(128, 144, 64, 4, 3, unroll=2, prefetch='both'),  # 70
    Tile(128, 256, 64, 2, 4),  # 71
    Tile(128, 256, 64, 2, 4, group=4),  # 72
    Tile(128, 256, 64, 2, 4, stagger=True),  # 73
    Tile(128, 256, 64, 2, 8, stagger=True, group=3, unroll=2, prefetch='both',
        weight_cache=4, accumulation_k=512),  # 74
    Tile(192, 48, 64, 4, 1, unroll=2, prefetch='both', weight_cache=7),  # 75
    Tile(192, 64, 128, 4, 2),  # 76
    Tile(192, 64, 64, 4, 2, stagger=True, unroll=2, prefetch='both',
        weight_cache=4),  # 77
    Tile(192, 128, 64, 4, 2),  # 78
    Tile(192, 128, 64, 4, 2, weight_cache=4),  # 79
    Tile(192, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both',
        weight_cache=4),  # 80
    Tile(192, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both',
        weight_cache=7),  # 81
    Tile(192, 144, 64, 4, 3, unroll=2, prefetch='both'),  # 82
    Tile(192, 256, 64, 4, 4),  # 83
    Tile(192, 256, 64, 4, 4, stagger=True),  # 84
    Tile(256, 48, 64, 8, 1, order='mid', prefetch='both', weight_cache=4),  # 85
    Tile(256, 48, 64, 8, 1, unroll=2, prefetch='both'),  # 86
    Tile(256, 64, 64, 4, 2),  # 87
    Tile(256, 64, 64, 4, 2, prefetch='b', weight_cache=4),  # 88
    Tile(256, 64, 64, 4, 2, stagger=True),  # 89
    Tile(256, 128, 64, 4, 2),  # 90
    Tile(256, 128, 64, 4, 2, stagger=True),  # 91
    Tile(256, 128, 64, 4, 2, stagger=True, group=2),  # 92
    Tile(256, 128, 64, 4, 2, stagger=True, group=4),  # 93
    Tile(256, 128, 64, 4, 2, weight_cache=4),  # 94
    Tile(256, 128, 64, 4, 4, accumulation_k=1024),  # 95
    Tile(256, 144, 64, 4, 3, unroll=2),  # 96
    Tile(256, 144, 64, 4, 3, unroll=2, weight_cache=4),  # 97
)

_LIMITS = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192)

# (N, K) -> packed rows per K32 panel, then tile IDs for each M ceiling.
_PROFILES = {
    (2816, 2112):    (256, (1, 9, 25, 40, 43, 55, 75, 85, 82, 86, 82, 70, 59, 93, 93)),
    (2816, 4096):    ( 64, (3, 10, 19, 30, 44, 56, 41, 60, 71, 59, 91, 93, 93, 93, 93)),
    (2816, 8192):    ( 64, (3, 10, 19, 30, 44, 56, 41, 58, 71, 59, 91, 93, 93, 93, 93)),
    (4096, 4096):    ( 64, (5, 11, 18, 28, 53, 62, 84, 90, 57, 91, 91, 93, 93, 93, 93)),
    (4096, 12288):   ( 64, (5, 8, 18, 33, 53, 62, 84, 90, 57, 91, 91, 93, 93, 93, 93)),
    (4096, 32768):   ( 64, (0, 11, 26, 33, 53, 62, 84, 90, 57, 91, 91, 93, 93, 93, 93)),
    (4224, 2816):    ( 64, (0, 8, 18, 33, 42, 63, 76, 90, 57, 89, 65, 66, 66, 66, 66)),
    (5120, 6144):    ( 64, (4, 8, 24, 33, 53, 62, 84, 91, 83, 91, 91, 93, 93, 93, 93)),
    (5120, 17408):   ( 64, (7, 17, 23, 35, 49, 68, 76, 94, 74, 91, 91, 95, 90, 93, 93)),
    (5376, 8192):    (128, (1, 12, 20, 36, 47, 69, 80, 97, 80, 97, 82, 96, 96, 90, 72)),
    (5376, 16384):   ( 64, (4, 11, 24, 33, 46, 59, 78, 65, 71, 89, 91, 93, 93, 93, 93)),
    (5376, 21504):   ( 64, (2, 13, 23, 34, 49, 61, 81, 97, 82, 97, 96, 96, 90, 93, 93)),
    (6144, 4096):    ( 64, (3, 11, 18, 32, 51, 59, 78, 60, 71, 59, 91, 93, 93, 93, 93)),
    (8192, 2816):    ( 64, (0, 8, 27, 37, 51, 67, 76, 87, 57, 89, 91, 93, 93, 93, 93)),
    (10240, 2816):   ( 64, (3, 14, 27, 39, 52, 67, 76, 90, 71, 91, 91, 93, 93, 93, 93)),
    (10240, 4096):   ( 64, (5, 16, 27, 38, 52, 71, 84, 90, 71, 91, 91, 93, 93, 93, 93)),
    (14336, 5120):   ( 64, (5, 16, 24, 33, 46, 64, 76, 90, 57, 91, 91, 93, 93, 93, 93)),
    (16384, 5120):   ( 64, (6, 15, 22, 31, 48, 54, 77, 88, 79, 91, 91, 93, 91, 93, 93)),
    (16384, 5376):   ( 64, (4, 14, 21, 29, 45, 63, 78, 87, 78, 92, 91, 93, 93, 93, 93)),
    (20480, 5376):   ( 64, (4, 14, 21, 29, 52, 71, 76, 90, 71, 91, 91, 93, 93, 93, 93)),
    (24576, 4096):   ( 64, (5, 16, 21, 39, 46, 63, 78, 91, 78, 91, 91, 93, 93, 93, 93)),
    (34816, 5120):   ( 64, (5, 16, 21, 38, 50, 62, 76, 91, 78, 92, 91, 93, 93, 93, 93)),
    (43008, 5376):   ( 64, (4, 14, 21, 32, 46, 62, 76, 90, 73, 92, 91, 93, 93, 93, 93)),
    (65536, 4096):   ( 64, (5, 16, 21, 39, 46, 64, 78, 91, 73, 91, 91, 93, 93, 93, 93)),
}
# fmt: on

PANEL_ROWS = {shape: values[0] for shape, values in _PROFILES.items()}


@lru_cache(maxsize=2048)
def select_tile(m: int, n: int, k: int) -> Tile:
    """Reuse the packed weight across all M, including partially filled groups."""
    _, choices = _PROFILES[n, k]
    tile = _TILES[choices[bisect_left(_LIMITS, m)]]
    if ((m + tile.block_m - 1) // tile.block_m) % tile.group:
        return replace(tile, group=1)
    return tile
