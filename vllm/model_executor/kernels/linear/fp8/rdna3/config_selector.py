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
    _registers(16, 16, 3, weight_cache=7),  # 0
    _registers(16, 16, 4, weight_cache=7),  # 1
    Tile(16, 16, 64, 1, 1, overlap=False, weight_cache=7),  # 2
    Tile(16, 16, 64, 1, 1, overlap=False, weight_cache=7, accumulation_k=512),  # 3
    Tile(16, 16, 64, 1, 1, split=2, overlap=False, weight_cache=7),  # 4
    Tile(16, 16, 64, 1, 1, split=4, overlap=False, weight_cache=7),  # 5
    Tile(16, 16, 64, 1, 1, split=8, overlap=False, weight_cache=7),  # 6
    Tile(16, 32, 64, 1, 1, split=2, overlap=False, weight_cache=4),  # 7
    Tile(16, 32, 64, 1, 1, split=2, overlap=False, weight_cache=7,
        accumulation_k=512),  # 8
    _registers(32, 16, 2, weight_cache=7),  # 9
    Tile(32, 16, 64, 1, 1, overlap=False, weight_cache=4),  # 10
    Tile(32, 16, 64, 1, 1, overlap=False, weight_cache=4, accumulation_k=256),  # 11
    Tile(32, 16, 64, 1, 1, overlap=False, weight_cache=7),  # 12
    Tile(32, 16, 64, 1, 1, overlap=False, weight_cache=7, accumulation_k=256),  # 13
    Tile(32, 16, 64, 1, 1, split=2, weight_cache=7),  # 14
    Tile(32, 16, 64, 1, 1, split=4, overlap=False, weight_cache=7),  # 15
    Tile(32, 16, 64, 1, 1, split=4, weight_cache=7),  # 16
    Tile(32, 16, 64, 1, 1, split=8, overlap=False, weight_cache=7),  # 17
    Tile(32, 16, 64, 2, 1, unroll=2, operand_path='a_registers', weight_cache=7),  # 18
    Tile(32, 32, 64, 1, 2, split=4, overlap=False, weight_cache=7,
        accumulation_k=256),  # 19
    Tile(32, 32, 64, 2, 2, stages=2, unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7),  # 20
    Tile(32, 32, 64, 2, 2, unroll=2, operand_path='a_registers', weight_cache=4),  # 21
    Tile(32, 32, 64, 2, 2, unroll=2, prefetch='b', operand_path='a_registers',
        weight_cache=7),  # 22
    _registers(48, 32, 2, weight_cache=4),  # 23
    Tile(48, 32, 64, 1, 1, overlap=False, weight_cache=7),  # 24
    Tile(48, 32, 64, 1, 1, split=4, overlap=False, weight_cache=7),  # 25
    Tile(48, 32, 64, 1, 1, weight_cache=7, accumulation_k=512),  # 26
    Tile(48, 32, 64, 1, 2, stagger=True, order='mid', prefetch='both',
        weight_cache=7, accumulation_k=1024),  # 27
    Tile(48, 32, 64, 1, 2, stagger=True, weight_cache=7),  # 28
    Tile(48, 48, 64, 3, 1, stages=2, order='mid', unroll=4, prefetch='both',
        operand_path='a_registers', weight_cache=7),  # 29
    Tile(48, 48, 64, 3, 1, stages=2, order='mid', unroll=4, prefetch='both',
        operand_path='a_registers', weight_cache=7, accumulation_k=512),  # 30
    Tile(48, 48, 64, 3, 1, stages=2, stagger=True, order='mid', unroll=4,
        prefetch='b', operand_path='a_registers', weight_cache=7),  # 31
    Tile(48, 48, 64, 3, 1, unroll=2, prefetch='b', operand_path='a_registers',
        weight_cache=7),  # 32
    Tile(48, 64, 64, 1, 4, stagger=True, weight_cache=7),  # 33
    Tile(48, 64, 64, 1, 4, weight_cache=7),  # 34
    Tile(64, 32, 64, 2, 1, prefetch='both', weight_cache=6),  # 35
    Tile(64, 32, 64, 2, 1, weight_cache=7),  # 36
    Tile(64, 32, 64, 2, 2, stagger=True, unroll=2, prefetch='both',
        weight_cache=7, accumulation_k=512),  # 37
    Tile(64, 32, 64, 2, 2, unroll=2, prefetch='both', weight_cache=4),  # 38
    Tile(64, 32, 64, 2, 2, weight_cache=4, accumulation_k=1024),  # 39
    Tile(64, 32, 64, 2, 2, weight_cache=7, accumulation_k=1024),  # 40
    Tile(64, 32, 64, 4, 1, stages=2, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7),  # 41
    Tile(64, 32, 64, 4, 1, stages=2, order='mid', unroll=4, prefetch='both',
        operand_path='a_registers', weight_cache=7),  # 42
    Tile(64, 32, 64, 4, 1, unroll=2, operand_path='a_registers', weight_cache=7),  # 43
    Tile(64, 48, 64, 4, 1, order='mid', prefetch='both', weight_cache=7),  # 44
    Tile(64, 128, 64, 2, 2),  # 45
    Tile(64, 128, 64, 2, 2, stages=2, stagger=True, weight_cache=7),  # 46
    Tile(64, 128, 64, 2, 2, stagger=True),  # 47
    Tile(64, 128, 64, 2, 4, stagger=True, weight_cache=4),  # 48
    Tile(64, 128, 64, 2, 4, weight_cache=7),  # 49
    Tile(64, 144, 64, 4, 3, order='mid', unroll=2, prefetch='both',
        weight_cache=7),  # 50
    Tile(64, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both',
        weight_cache=7),  # 51
    Tile(64, 208, 64, 1, 13, unroll=2, prefetch='both', weight_cache=7,
        accumulation_k=512),  # 52
    Tile(64, 240, 64, 2, 5, weight_cache=4),  # 53
    Tile(96, 48, 32, 3, 1, stages=2, unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7),  # 54
    Tile(96, 48, 64, 3, 1, stages=2, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7, edge=(3840, 96, 16)),  # 55
    Tile(96, 48, 64, 6, 1, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=6),  # 56
    Tile(96, 48, 64, 6, 1, stages=2, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7),  # 57
    Tile(96, 64, 64, 2, 2, order='mid', prefetch='both', weight_cache=4),  # 58
    Tile(96, 64, 64, 2, 2, order='mid', prefetch='both', weight_cache=4,
        edge=(5120, 32, 64)),  # 59
    Tile(96, 64, 64, 2, 2, order='mid', prefetch='both', weight_cache=7),  # 60
    Tile(96, 64, 64, 2, 2, order='mid', unroll=4, prefetch='both',
        weight_cache=4, accumulation_k=512, edge=(3840, 32, 64)),  # 61
    Tile(96, 64, 64, 2, 2, unroll=2, prefetch='both', weight_cache=4,
        accumulation_k=512),  # 62
    Tile(96, 128, 64, 2, 4, order='mid', prefetch='both', weight_cache=7),  # 63
    Tile(96, 144, 64, 2, 3, stagger=True, order='late', unroll=4,
        prefetch='both', weight_cache=4),  # 64
    Tile(128, 32, 64, 4, 1, stages=2, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7),  # 65
    Tile(128, 32, 64, 4, 1, stages=2, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7, edge=(2560, 64, 32)),  # 66
    Tile(128, 32, 64, 4, 1, stages=2, order='mid', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7, edge=(3840, 64, 32)),  # 67
    Tile(128, 32, 64, 4, 1, stages=2, order='word', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=4, edge=(7680, 64, 32)),  # 68
    Tile(128, 32, 64, 4, 1, stages=2, order='word', unroll=2, prefetch='b',
        operand_path='a_registers', weight_cache=7, edge=(2560, 64, 32)),  # 69
    Tile(128, 48, 64, 4, 1, order='late', unroll=2, prefetch='both',
        weight_cache=4),  # 70
    Tile(128, 64, 64, 4, 1),  # 71
    Tile(128, 64, 64, 4, 1, order='mid', unroll=2, prefetch='both', edge=(3840,
        128, 32)),  # 72
    Tile(128, 64, 64, 4, 1, prefetch='b', weight_cache=4),  # 73
    Tile(128, 64, 64, 4, 1, stagger=True),  # 74
    Tile(128, 64, 64, 4, 1, stagger=True, group=4),  # 75
    Tile(128, 64, 64, 4, 1, unroll=2, prefetch='both', weight_cache=7),  # 76
    Tile(128, 64, 64, 4, 1, weight_cache=4),  # 77
    Tile(128, 64, 64, 4, 1, weight_cache=7),  # 78
    Tile(128, 64, 64, 4, 1, weight_cache=7, accumulation_k=512, edge=(3840,
        128, 32)),  # 79
    Tile(128, 128, 128, 2, 4),  # 80
    Tile(128, 128, 128, 2, 4, stagger=True),  # 81
    Tile(128, 128, 128, 2, 4, stagger=True, group=2),  # 82
    Tile(128, 128, 128, 2, 4, stagger=True, group=3),  # 83
    Tile(128, 128, 128, 2, 4, weight_cache=4),  # 84
    Tile(128, 128, 128, 2, 4, weight_cache=7),  # 85
    Tile(128, 128, 64, 2, 4, stagger=True, unroll=2, prefetch='b'),  # 86
    Tile(128, 144, 64, 4, 3, group=4, unroll=2, prefetch='both'),  # 87
    Tile(128, 144, 64, 4, 3, group=4, unroll=2, prefetch='both',
        accumulation_k=512),  # 88
    Tile(128, 144, 64, 4, 3, order='mid', unroll=2, prefetch='both',
        weight_cache=4),  # 89
    Tile(128, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both'),  # 90
    Tile(128, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both',
        weight_cache=4, accumulation_k=512),  # 91
    Tile(128, 144, 64, 4, 3, unroll=2, prefetch='both'),  # 92
    Tile(128, 256, 64, 2, 4),  # 93
    Tile(128, 256, 64, 2, 4, stagger=True),  # 94
    Tile(128, 256, 64, 2, 4, stagger=True, group=2),  # 95
    Tile(128, 256, 64, 2, 4, stagger=True, group=3, weight_cache=4),  # 96
    Tile(128, 256, 64, 2, 4, stagger=True, weight_cache=4),  # 97
    Tile(128, 256, 64, 2, 4, weight_cache=4),  # 98
    Tile(128, 256, 64, 2, 8, group=2, unroll=2, prefetch='both',
        accumulation_k=512),  # 99
    Tile(128, 256, 64, 2, 8, group=3, unroll=2, prefetch='both',
        accumulation_k=512),  # 100
    Tile(128, 256, 64, 2, 8, stagger=True, group=2, unroll=2, prefetch='both',
        accumulation_k=512),  # 101
    Tile(128, 256, 64, 2, 8, stagger=True, group=3, unroll=2, prefetch='both',
        accumulation_k=512),  # 102
    Tile(128, 256, 64, 2, 8, unroll=2, prefetch='both', accumulation_k=512),  # 103
    Tile(128, 288, 64, 2, 6, group=2, unroll=2, prefetch='both', weight_cache=4),  # 104
    Tile(128, 288, 64, 2, 6, unroll=2, prefetch='both', weight_cache=4),  # 105
    Tile(144, 256, 64, 3, 8, unroll=2, prefetch='both', accumulation_k=1024),  # 106
    Tile(160, 128, 64, 2, 4),  # 107
    Tile(160, 128, 64, 5, 2, unroll=2, prefetch='both'),  # 108
    Tile(160, 256, 64, 5, 4, unroll=2, prefetch='both'),  # 109
    Tile(160, 256, 64, 5, 4, unroll=2, prefetch='both', accumulation_k=512),  # 110
    Tile(192, 48, 64, 4, 1, unroll=2, prefetch='both', weight_cache=4),  # 111
    Tile(192, 64, 128, 4, 2),  # 112
    Tile(192, 64, 128, 4, 2, weight_cache=4),  # 113
    Tile(192, 64, 128, 4, 2, weight_cache=7),  # 114
    Tile(192, 64, 64, 4, 2, stagger=True, unroll=2, prefetch='both',
        weight_cache=4),  # 115
    Tile(192, 128, 64, 3, 4, order='mid', unroll=2, prefetch='both',
        weight_cache=4),  # 116
    Tile(192, 128, 64, 4, 2),  # 117
    Tile(192, 128, 64, 4, 2, group=2),  # 118
    Tile(192, 128, 64, 4, 2, stagger=True),  # 119
    Tile(192, 128, 64, 4, 2, stagger=True, group=2),  # 120
    Tile(192, 128, 64, 4, 2, stagger=True, weight_cache=4),  # 121
    Tile(192, 128, 64, 4, 2, weight_cache=4),  # 122
    Tile(192, 128, 64, 6, 2, stagger=True, accumulation_k=1024),  # 123
    Tile(192, 144, 64, 4, 3, group=2, unroll=2, prefetch='both', weight_cache=4),  # 124
    Tile(192, 144, 64, 4, 3, stagger=True, group=2, unroll=2, prefetch='both'),  # 125
    Tile(192, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both'),  # 126
    Tile(192, 144, 64, 4, 3, stagger=True, unroll=2, prefetch='both',
        weight_cache=4),  # 127
    Tile(192, 144, 64, 4, 3, unroll=2, prefetch='both'),  # 128
    Tile(192, 224, 64, 4, 7, stagger=True, group=2, order='mid', unroll=2,
        prefetch='both', weight_cache=4, accumulation_k=1024),  # 129
    Tile(192, 224, 64, 4, 7, stagger=True, group=2, weight_cache=4),  # 130
    Tile(192, 224, 64, 4, 7, stagger=True, order='mid', unroll=4,
        prefetch='both', weight_cache=4, accumulation_k=1024),  # 131
    Tile(192, 224, 64, 4, 7, stagger=True, weight_cache=4),  # 132
    Tile(192, 224, 64, 4, 7, stagger=True, weight_cache=7),  # 133
    Tile(192, 256, 64, 4, 4),  # 134
    Tile(192, 256, 64, 4, 4, stagger=True),  # 135
    Tile(192, 256, 64, 4, 4, weight_cache=4),  # 136
    Tile(192, 320, 64, 2, 10, unroll=2, prefetch='both', weight_cache=4),  # 137
    Tile(224, 128, 64, 2, 4, stagger=True),  # 138
    Tile(256, 48, 64, 8, 1, order='mid', prefetch='both', weight_cache=7),  # 139
    Tile(256, 64, 64, 4, 2),  # 140
    Tile(256, 64, 64, 4, 2, accumulation_k=1024),  # 141
    Tile(256, 64, 64, 4, 2, prefetch='b'),  # 142
    Tile(256, 64, 64, 4, 2, prefetch='b', weight_cache=4),  # 143
    Tile(256, 64, 64, 4, 2, weight_cache=4),  # 144
    Tile(256, 128, 64, 4, 2),  # 145
    Tile(256, 128, 64, 4, 2, group=2),  # 146
    Tile(256, 128, 64, 4, 2, stagger=True),  # 147
    Tile(256, 128, 64, 4, 2, stagger=True, group=2),  # 148
    Tile(256, 128, 64, 4, 2, stagger=True, group=4),  # 149
    Tile(256, 128, 64, 4, 2, weight_cache=4),  # 150
    Tile(256, 144, 64, 4, 3, unroll=2),  # 151
    Tile(256, 144, 64, 4, 3, unroll=2, weight_cache=4),  # 152
    Tile(256, 160, 64, 4, 5, stagger=True, unroll=2, prefetch='both',
        weight_cache=4),  # 153
    Tile(256, 208, 64, 2, 13, unroll=2, prefetch='both'),  # 154
    Tile(256, 208, 64, 2, 13, weight_cache=4, accumulation_k=1024),  # 155
    Tile(256, 224, 64, 4, 7, stagger=True, unroll=2, prefetch='both',
        weight_cache=7),  # 156
    Tile(256, 224, 64, 4, 7, unroll=2, prefetch='both'),  # 157
    Tile(256, 224, 64, 4, 7, unroll=2, prefetch='both', weight_cache=4),  # 158
    Tile(256, 224, 64, 4, 7, weight_cache=4),  # 159
)

_LIMITS = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 800, 832, 896, 960,
    1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048, 4096, 8192)

# (N, K) -> packed rows per K32 panel, then tile IDs for each M ceiling.
_PROFILES = {
    (2816, 2112):    (256, (
        0, 18, 31, 51, 56, 69, 111, 139, 128, 87, 74, 128, 107, 93,
        93, 117, 87, 128, 145, 74, 128, 74, 145, 128, 74, 149, 149,
    )),
    (2816, 4096):    (256, (
        1, 20, 29, 50, 57, 66, 127, 104, 125, 90, 47, 126, 109, 94,
        94, 135, 90, 125, 90, 81, 125, 94, 94, 125, 90, 94, 145,
    )),
    (2816, 8192):    (128, (
        2, 20, 32, 44, 57, 70, 127, 105, 124, 92, 80, 126, 109, 94,
        94, 135, 92, 128, 94, 94, 128, 94, 93, 126, 92, 93, 145,
    )),
    (4096, 4096):    (256, (
        2, 21, 24, 44, 55, 67, 132, 156, 72, 154, 94, 82, 109, 47,
        94, 109, 154, 93, 94, 81, 94, 81, 93, 94, 94, 93, 94,
    )),
    (4096, 12288):   (128, (
        2, 13, 24, 52, 55, 65, 133, 156, 130, 158, 93, 83, 109, 93,
        93, 135, 157, 93, 93, 80, 147, 147, 147, 93, 147, 147, 147,
    )),
    (4096, 32768):   ( 64, (
        3, 11, 27, 37, 61, 79, 131, 155, 129, 88, 103, 102, 110, 106,
        103, 123, 101, 103, 99, 103, 99, 103, 99, 102, 103, 103, 103,
    )),
    (4224, 2816):    (128, (
        2, 22, 24, 43, 55, 65, 133, 159, 71, 142, 74, 140, 107, 47,
        74, 107, 71, 119, 74, 74, 146, 147, 145, 74, 145, 145, 145,
    )),
    (5120, 6144):    ( 64, (
        7, 12, 24, 36, 58, 76, 116, 147, 85, 147, 81, 147, 109, 45,
        138, 109, 147, 135, 147, 147, 147, 147, 147, 147, 147, 149, 149,
    )),
    (5120, 17408):   ( 64, (
        8, 19, 26, 39, 60, 103, 112, 147, 100, 147, 103, 145, 109, 103,
        138, 109, 149, 102, 147, 103, 148, 147, 147, 147, 145, 149, 149,
    )),
    (5376, 8192):    (128, (
        2, 10, 23, 43, 59, 89, 127, 152, 127, 152, 93, 151, 109, 94,
        94, 128, 151, 128, 151, 93, 151, 93, 151, 93, 151, 93, 145,
    )),
    (5376, 16384):   ( 64, (
        3, 13, 30, 39, 64, 91, 127, 152, 127, 152, 93, 151, 94, 93,
        93, 128, 151, 93, 151, 93, 151, 93, 151, 93, 151, 145, 145,
    )),
    (5376, 21504):   ( 64, (
        3, 13, 30, 40, 62, 76, 128, 152, 128, 152, 74, 151, 108, 93,
        93, 128, 151, 93, 141, 93, 151, 93, 151, 93, 151, 149, 149,
    )),
    (6144, 4096):    ( 64, (
        4, 12, 23, 43, 58, 76, 137, 153, 96, 80, 93, 147, 109, 47,
        81, 134, 95, 94, 147, 94, 147, 94, 147, 94, 147, 94, 94,
    )),
    (8192, 2816):    (128, (
        2, 9, 34, 53, 54, 68, 133, 159, 78, 75, 93, 145, 107, 47,
        93, 107, 82, 119, 145, 94, 147, 94, 145, 94, 145, 149, 149,
    )),
    (10240, 2816):   ( 64, (
        5, 15, 33, 42, 63, 98, 113, 150, 93, 147, 93, 147, 109, 94,
        93, 117, 147, 94, 147, 94, 147, 94, 147, 94, 145, 149, 149,
    )),
    (10240, 4096):   ( 64, (
        6, 17, 33, 49, 63, 98, 136, 145, 98, 147, 94, 147, 109, 94,
        94, 134, 145, 94, 145, 94, 147, 94, 147, 94, 145, 149, 149,
    )),
    (14336, 5120):   ( 64, (
        5, 17, 28, 38, 58, 80, 121, 145, 77, 148, 94, 147, 109, 93,
        94, 134, 145, 94, 145, 94, 145, 94, 145, 94, 145, 149, 149,
    )),
    (16384, 5120):   ( 64, (
        5, 17, 25, 35, 58, 73, 115, 143, 122, 147, 94, 147, 107, 94,
        138, 119, 147, 119, 147, 93, 147, 94, 147, 94, 147, 149, 149,
    )),
    (16384, 5376):   ( 64, (
        5, 15, 25, 41, 58, 86, 121, 144, 118, 148, 94, 145, 107, 81,
        80, 119, 145, 119, 147, 94, 145, 94, 145, 94, 145, 149, 149,
    )),
    (20480, 5376):   ( 64, (
        5, 14, 25, 43, 58, 98, 113, 150, 93, 145, 94, 145, 109, 94,
        93, 147, 145, 94, 145, 94, 145, 94, 145, 94, 145, 149, 149,
    )),
    (24576, 4096):   ( 64, (
        5, 17, 25, 49, 58, 76, 121, 150, 120, 147, 94, 145, 107, 94,
        93, 107, 145, 94, 145, 94, 147, 94, 147, 94, 145, 149, 149,
    )),
    (34816, 5120):   ( 64, (
        5, 17, 25, 46, 58, 76, 114, 145, 118, 148, 94, 147, 107, 94,
        138, 119, 145, 94, 145, 94, 145, 94, 145, 94, 145, 149, 149,
    )),
    (43008, 5376):   ( 64, (
        5, 16, 25, 36, 58, 76, 113, 145, 97, 147, 94, 145, 109, 94,
        94, 119, 149, 94, 145, 94, 148, 94, 147, 94, 145, 149, 149,
    )),
    (65536, 4096):   ( 64, (
        6, 17, 25, 48, 58, 84, 117, 147, 120, 147, 94, 147, 107, 94,
        94, 117, 147, 94, 145, 94, 147, 94, 147, 94, 147, 149, 149,
    )),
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
