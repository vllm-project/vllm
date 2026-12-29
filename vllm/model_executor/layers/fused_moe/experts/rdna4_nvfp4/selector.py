# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Full-layer schedules for the routed experts on gfx1201.

A dot layout assigns a subgroup to one channel. Split-K shares a K64 packet
across waves. In a panel, (bm, bn, bk) describes a workgroup and (gm, gn) a
wave. Both projections always read the original K16 checkpoint layout.
"""

from typing import NamedTuple

MAX_TOKENS = 8192


class Dot(NamedTuple):
    """Convert BF16 activations and compute one or more output channels per subgroup."""

    vec: int
    lanes: int
    strip: int = 0
    compact: bool = False
    channels: int = 1
    packed_peak: bool = False
    adjacent: bool = False
    weight_policy: int = 0
    grid_2d: bool = False
    local_fence: bool = False
    encoding: int = 0
    rescale: int = 0


class Panel(NamedTuple):
    """Workgroup tile, wave tile and placement of each operand."""

    bm: int
    bn: int
    bk: int
    gm: int
    gn: int
    masked: bool = False
    tie: int = 0
    lane_scale: bool = False
    sorted_rows: bool = False
    stripe: int = 0
    windows: int = 1
    input_policy: int = 0
    weight_policy: int = 0
    scale_policy: int = 0
    unroll: int = 1
    double: bool = False
    reciprocal: bool = False
    rne: bool = False
    fixed_stride: bool = False
    grid_2d: bool = False
    gather: bool = False
    shift: bool = False
    short_store: bool = False
    skip: int = 0
    trim: int = 0
    transfer: int = 0
    fetch: int = 0
    whole: bool = False
    cache_scales: bool = False
    ahead: int = 0
    metadata: bool = False
    stagger: int = 0
    store_policy: int = 0
    wave_map: int = 0
    bank: bool = False
    issue: int = 0
    min_waves: int = 0
    paired_scales: bool = False
    encoding: int = 0
    vector: int = 0
    rescale: int = 0
    visit: int = 0
    slab: int = 0
    fold: int = 0
    scalar_offset: int = 0
    short_k: int = 0
    complete: int = 0
    distribution: int = 0
    fixed_loop: int = 0
    read_order: int = 0


class SplitK(NamedTuple):
    """Share K64 chunks among waves and combine the partial sums locally."""

    bm: int
    mode: int
    split: int
    wide: bool = False
    buffer: bool = False
    adaptive: bool = False
    unrolling: int = 0
    encoding: int = 0


class Direct(NamedTuple):
    gate: Dot
    down: Dot


class Routing(NamedTuple):
    threads: int
    retain: bool
    # Bits 3 and 4 select the FP8 copy order, higher bits select the worklist.
    style: int


class Grouped(NamedTuple):
    gate: SplitK | Panel
    down: Panel
    route: Routing
    # Threads, shuffle and vector flags, optionally followed by cache policies.
    # A six-field encoding packs multiple small rows per workgroup.
    encode: tuple[int, ...] | None = None
    # Channels per lane, threads, buffer use and reduction variant.
    reduce: tuple[int, int, bool, int] | None = None


# Keys are (hidden width, intermediate width per rank, local experts, top-k).
# Each tuple holds the measured plans for M=1,2,4,...,8192 in that order.
# fmt: off
SCHEDULES: dict[tuple[int, int, int, int], tuple[Direct | Grouped, ...]] = {
    (2048, 512, 256, 8): (  # Qwen4
        Direct(  # M = 1
            Dot(1, 32, channels=2, weight_policy=3, grid_2d=True),
            Dot(
                1, 16, channels=2, weight_policy=3, grid_2d=True,
                local_fence=True, encoding=1, rescale=3,
            ),
        ),
        Direct(  # M = 2
            Dot(1, 32, channels=2, weight_policy=3, grid_2d=True),
            Dot(
                1, 16, channels=2, weight_policy=3, grid_2d=True,
                local_fence=True, encoding=1, rescale=3,
            ),
        ),
        Direct(  # M = 4
            Dot(1, 32, channels=2, weight_policy=3, grid_2d=True),
            Dot(2, 16, channels=2, weight_policy=3, rescale=4),
        ),
        Direct(  # M = 8
            Dot(2, 32, strip=8, weight_policy=5, encoding=1, rescale=1),
            Dot(2, 16, channels=2, weight_policy=3, rescale=2),
        ),
        Grouped(  # M = 16
            Panel(
                64, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=11, store_policy=3, encoding=1, visit=21,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True,
                weight_policy=5, short_store=True, fetch=2, store_policy=3, vector=2,
                rescale=2,
            ),
            Routing(512, True, 296), encode=(64, True, False),
            reduce=(2, 32, True, 7),
        ),
        Grouped(  # M = 32
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=12, store_policy=3, encoding=2,
            ),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=7, rescale=3,
            ),
            Routing(512, True, 328), encode=(64, True, False),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 64
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=12, store_policy=7, encoding=1, visit=1,
            ),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                weight_policy=5, gather=True, short_store=True, stagger=9,
                store_policy=7, rescale=3,
            ),
            Routing(512, False, 488), encode=(64, True, False, 7, 1),
            reduce=(4, 32, True, 4),
        ),
        Grouped(  # M = 128
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                input_policy=2, weight_policy=5, reciprocal=True, rne=True,
                fixed_stride=True, short_store=True, stagger=12, store_policy=7,
                encoding=2, visit=9, scalar_offset=7,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, gather=True, short_store=True, store_policy=3,
                rescale=2, scalar_offset=12,
            ),
            Routing(512, True, 320), encode=(32, False, False, 4, 8, False),
            reduce=(2, 128, True, 19),
        ),
        Grouped(  # M = 256
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                input_policy=2, weight_policy=5, reciprocal=True, rne=True,
                fixed_stride=True, short_store=True, stagger=15, store_policy=7,
                encoding=2, visit=9, scalar_offset=7,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, lane_scale=True, input_policy=6,
                weight_policy=5, fixed_stride=True, grid_2d=True, gather=True,
                short_store=True, skip=1, trim=3, store_policy=7, encoding=1,
                rescale=2, scalar_offset=7,
            ),
            Routing(512, True, 448), encode=(64, True, False, 6, 4),
            reduce=(2, 64, True, 26),
        ),
        Grouped(  # M = 512
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                input_policy=2, weight_policy=5, reciprocal=True, rne=True,
                fixed_stride=True, short_store=True, stagger=15, store_policy=3,
                scalar_offset=7,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, lane_scale=True, input_policy=6,
                weight_policy=5, fixed_stride=True, grid_2d=True, gather=True,
                short_store=True, skip=1, trim=3, store_policy=7, encoding=1,
                rescale=2, scalar_offset=7,
            ),
            Routing(512, True, 296), encode=(64, False, False, 4, 8),
            reduce=(2, 32, True, 24),
        ),
        Grouped(  # M = 1024
            Panel(
                48, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, unroll=2, reciprocal=True, rne=True, grid_2d=True,
                gather=True, short_store=True, cache_scales=True, stagger=16,
                store_policy=7,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, input_policy=5, weight_policy=5, gather=True,
                fetch=2, store_policy=7,
            ),
            Routing(512, True, 0), encode=(32, False, False, 4, 1),
            reduce=(2, 64, True, 7),
        ),
        Grouped(  # M = 2048
            Panel(
                96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=198,
            ),
            Panel(
                96, 128, 128, 32, 32, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, fixed_stride=True, gather=True, short_store=True,
                trim=2, fetch=2, encoding=6, complete=8, read_order=201,
            ),
            Routing(512, True, 0),
        ),
        Grouped(  # M = 4096
            Panel(
                192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=197,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=197,
            ),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 8192
            Panel(
                128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=197,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=197,
            ),
            Routing(1024, False, 8),
        ),
    ),
    (2048, 768, 128, 8): (  # Qwen3
        Direct(  # M = 1
            Dot(
                1, 32, channels=2, packed_peak=True, weight_policy=1,
                encoding=1, rescale=1,
            ),
            Dot(1, 16, weight_policy=3),
        ),
        Direct(  # M = 2
            Dot(1, 32, channels=2, packed_peak=True, weight_policy=1),
            Dot(1, 16, weight_policy=3, encoding=1),
        ),
        Direct(  # M = 4
            Dot(
                1, 32, channels=2, packed_peak=True, weight_policy=1,
                encoding=1,
            ),
            Dot(1, 16, weight_policy=3, encoding=1),
        ),
        Grouped(  # M = 8
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=12, store_policy=7, encoding=2,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, lane_scale=True, sorted_rows=True,
                input_policy=6, weight_policy=5, fixed_stride=True, grid_2d=True,
                gather=True, short_store=True, skip=1, trim=3, store_policy=7,
                encoding=1, rescale=2,
            ),
            Routing(512, True, 488), encode=(96, False, False),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 16
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=12, store_policy=3, encoding=2,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, lane_scale=True, sorted_rows=True,
                input_policy=6, weight_policy=5, fixed_stride=True, grid_2d=True,
                gather=True, short_store=True, skip=1, trim=3, store_policy=7,
                encoding=1, rescale=2,
            ),
            Routing(512, True, 392), encode=(96, False, False),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 32
            Panel(
                64, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=11, store_policy=3, encoding=1, visit=21,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 488), encode=(96, False, False),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 64
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=12, store_policy=3, encoding=2, visit=9,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 168), encode=(96, False, False, 7, 1),
            reduce=(4, 32, True, 7),
        ),
        Grouped(  # M = 128
            Panel(
                64, 64, 128, 16, 16, masked=True, weight_policy=5, reciprocal=True,
                rne=True, fixed_stride=True, grid_2d=True, gather=True, skip=1,
                trim=1, stagger=12, store_policy=7,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                input_policy=6, weight_policy=5, gather=True, short_store=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 488), encode=(96, False, False, 3, 4),
            reduce=(2, 128, True, 19),
        ),
        Grouped(  # M = 256
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                input_policy=6, weight_policy=5, reciprocal=True, rne=True,
                fixed_stride=True, short_store=True, stagger=12, store_policy=7,
                encoding=1, visit=1, scalar_offset=7,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, lane_scale=True, input_policy=6,
                weight_policy=5, fixed_stride=True, grid_2d=True, gather=True,
                short_store=True, skip=1, trim=3, stagger=2, store_policy=7,
                encoding=1, rescale=2, scalar_offset=12,
            ),
            Routing(512, True, 488), encode=(96, False, False, 3, 4),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 512
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, stagger=12, store_policy=3, encoding=2,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True,
                input_policy=5, weight_policy=5, short_store=True, fetch=2,
                store_policy=7, vector=2, rescale=2,
            ),
            Routing(512, True, 392), encode=(96, False, False, 3, 2),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 1024
            Panel(
                96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=198,
            ),
            Panel(
                96, 128, 128, 32, 32, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, fixed_stride=True, gather=True, short_store=True,
                trim=2, fetch=2, encoding=6, complete=8, read_order=198,
            ),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 2048
            Panel(
                192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=198,
            ),
            Panel(
                128, 128, 128, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=198,
            ),
            Routing(512, True, 8),
        ),
        Grouped(  # M = 4096
            Panel(
                128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=198,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=197,
            ),
            Routing(1024, False, 8),
        ),
        Grouped(  # M = 8192
            Panel(
                192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=197,
            ),
            Panel(
                128, 128, 128, 64, 32, masked=True, tie=8, lane_scale=True,
                stripe=256, fixed_stride=True, short_store=True, fetch=2, issue=18,
                encoding=2, complete=11,
            ),
            Routing(512, False, 0),
        ),
    ),
    (2560, 640, 512, 10): (  # Qwen3.8
        Direct(  # M = 1
            Dot(
                1, 32, channels=2, adjacent=True, weight_policy=3,
                encoding=1, rescale=1,
            ),
            Dot(
                1, 16, compact=True, channels=2, adjacent=True,
                weight_policy=3,
            ),
        ),
        Direct(  # M = 2
            Dot(
                1, 32, channels=2, adjacent=True, weight_policy=3,
                encoding=1, rescale=1,
            ),
            Dot(
                1, 16, compact=True, channels=2, adjacent=True,
                weight_policy=3,
            ),
        ),
        Direct(  # M = 4
            Dot(
                1, 32, channels=2, adjacent=True, weight_policy=3,
                encoding=1, rescale=1,
            ),
            Dot(
                1, 16, compact=True, channels=2, adjacent=True,
                weight_policy=3, rescale=4,
            ),
        ),
        Direct(  # M = 8
            Dot(
                1, 32, channels=2, adjacent=True, weight_policy=3,
                encoding=1, rescale=1,
            ),
            Dot(
                1, 16, compact=True, channels=2, adjacent=True,
                weight_policy=3, rescale=4,
            ),
        ),
        Grouped(  # M = 16
            SplitK(
                16, 2, 8, buffer=True, encoding=1),
            Panel(
                32, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=3, encoding=1, rescale=1,
            ),
            Routing(1024, True, 232), encode=(96, True, False),
            reduce=(8, 64, True, 7),
        ),
        Grouped(  # M = 32
            SplitK(
                32, 1, 4, wide=True, adaptive=True,
                unrolling=1, encoding=1),
            Panel(
                32, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                weight_policy=5, gather=True, short_store=True, store_policy=3,
                encoding=1, rescale=3,
            ),
            Routing(1024, True, 248), encode=(96, True, False),
            reduce=(4, 64, True, 7),
        ),
        Grouped(  # M = 64
            SplitK(
                32, 1, 4, wide=True, adaptive=True,
                unrolling=1, encoding=1),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                weight_policy=5, gather=True, short_store=True, store_policy=3,
                short_k=6,
            ),
            Routing(1024, False, 344), encode=(96, True, False, 6, 1),
            reduce=(4, 32, True, 16),
        ),
        Grouped(  # M = 128
            SplitK(
                32, 1, 4, wide=True, adaptive=True,
                unrolling=1, encoding=3),
            Panel(
                32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, windows=2,
                weight_policy=5, fixed_stride=True, short_store=True, fetch=2,
                store_policy=3, issue=6, rescale=2, slab=12,
            ),
            Routing(1024, False, 344), encode=(96, False, False),
            reduce=(2, 32, True, 15),
        ),
        Grouped(  # M = 256
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, scale_policy=5, reciprocal=True, rne=True,
                fixed_stride=True, short_store=True, transfer=1, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=1, visit=14,
            ),
            Panel(
                32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True, windows=2,
                input_policy=2, weight_policy=5, fixed_stride=True, short_store=True,
                fetch=2, store_policy=7, issue=6, rescale=2, slab=12,
            ),
            Routing(512, True, 264), encode=(96, False, False),
            reduce=(2, 32, True, 15),
        ),
        Grouped(  # M = 512
            Panel(
                96, 64, 128, 32, 16, masked=True, lane_scale=True, input_policy=6,
                weight_policy=5, scale_policy=5, unroll=2, reciprocal=True, rne=True,
                grid_2d=True, shift=True, trim=1, fetch=1, cache_scales=True,
                ahead=3, stagger=14, store_policy=7,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, input_policy=2, weight_policy=5,
                scale_policy=5, fetch=2, stagger=14, store_policy=7, encoding=2,
            ),
            Routing(512, True, 264), encode=(96, False, False, 7, 8),
            reduce=(2, 32, True, 26),
        ),
        Grouped(  # M = 1024
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, scale_policy=5, reciprocal=True, rne=True,
                fixed_stride=True, short_store=True, transfer=1, fetch=2,
                store_policy=3, bank=True, encoding=2, rescale=1, visit=14,
            ),
            Panel(
                32, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, windows=2,
                input_policy=2, weight_policy=5, scale_policy=5, fixed_stride=True,
                short_store=True, transfer=7, fetch=2, store_policy=7, bank=True,
                encoding=3, slab=11,
            ),
            Routing(1024, False, 8), encode=(96, True, False),
            reduce=(4, 32, True, 16),
        ),
        Grouped(  # M = 2048
            Panel(
                48, 64, 128, 16, 16, tie=8, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, transfer=1, fetch=2, bank=True, encoding=2,
                rescale=1, visit=14,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True, windows=4,
                weight_policy=5, fixed_stride=True, short_store=True, fetch=2,
                store_policy=7, issue=4, encoding=1, rescale=4, slab=12,
            ),
            Routing(1024, False, 8), encode=(96, False, False),
            reduce=(4, 32, True, 26),
        ),
        Grouped(  # M = 4096
            Panel(
                96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=194,
            ),
            Panel(
                96, 128, 128, 48, 32, masked=True, tie=8, lane_scale=True, windows=5,
                weight_policy=5, scale_policy=5, fixed_stride=True, short_store=True,
                transfer=4, fetch=2, bank=True, encoding=1,
            ),
            Routing(1024, False, 8), encode=None,
            reduce=(4, 32, True, 0),
        ),
        Grouped(  # M = 8192
            Panel(
                192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=197,
            ),
            Panel(
                64, 128, 64, 32, 32, masked=True, tie=8, lane_scale=True, stripe=256,
                weight_policy=5, fixed_stride=True, short_store=True, fetch=2,
                store_policy=2, bank=True, encoding=5, complete=11,
            ),
            Routing(512, False, 8),
        ),
    ),
    (2304, 1152, 128, 8): (  # Inkling
        Direct(  # M = 1
            Dot(
                1, 32, channels=2, packed_peak=True, adjacent=True,
                weight_policy=3, encoding=1,
            ),
            Dot(2, 16, weight_policy=3, rescale=2),
        ),
        Direct(  # M = 2
            Dot(
                1, 32, channels=2, packed_peak=True, adjacent=True,
                weight_policy=3, encoding=1, rescale=2,
            ),
            Dot(
                2, 16, channels=2, packed_peak=True, adjacent=True,
                weight_policy=3, encoding=1, rescale=3,
            ),
        ),
        Direct(  # M = 4
            Dot(
                1, 32, channels=2, packed_peak=True, adjacent=True,
                weight_policy=5, encoding=1, rescale=2,
            ),
            Dot(
                2, 16, channels=2, packed_peak=True, adjacent=True,
                weight_policy=3, encoding=1,
            ),
        ),
        Grouped(  # M = 8
            Panel(
                64, 64, 128, 16, 16, tie=8, lane_scale=True, weight_policy=5,
                reciprocal=True, rne=True, fixed_stride=True, short_store=True,
                fetch=2, issue=1, encoding=2, rescale=3,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=3,
            ),
            Routing(512, False, 0), encode=(160, False, False),
            reduce=(2, 32, False, 0),
        ),
        Grouped(  # M = 16
            Panel(
                64, 64, 128, 16, 16, masked=True, lane_scale=True, input_policy=2,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, shift=True, short_store=True, trim=1, store_policy=3,
                encoding=1, rescale=2,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 0), encode=(160, False, False),
            reduce=(2, 32, False, 0),
        ),
        Grouped(  # M = 32
            Panel(
                64, 64, 128, 16, 16, masked=True, lane_scale=True, input_policy=2,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, shift=True, short_store=True, trim=1, store_policy=3,
                encoding=1, rescale=2,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 384), encode=(160, False, False),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 64
            Panel(
                64, 64, 128, 16, 16, masked=True, lane_scale=True, input_policy=2,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, shift=True, short_store=True, trim=1, stagger=16,
                store_policy=3, encoding=1, rescale=2,
            ),
            Panel(
                48, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=3, short_k=1,
            ),
            Routing(512, True, 384), encode=(160, False, False, 7, 0),
            reduce=(8, 64, True, 25),
        ),
        Grouped(  # M = 128
            Panel(
                64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
                reciprocal=True, rne=True, fixed_stride=True, grid_2d=True,
                shift=True, short_store=True, stagger=12, store_policy=7, encoding=1,
                rescale=2,
            ),
            Panel(
                48, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=7, short_k=1,
            ),
            Routing(512, True, 384), encode=(160, False, False, 6, 7),
            reduce=(8, 64, True, 25),
        ),
        Grouped(  # M = 256
            Panel(
                64, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, scale_policy=5, unroll=2, reciprocal=True, rne=True,
                fixed_stride=True, grid_2d=True, gather=True, shift=True,
                short_store=True, cache_scales=True, ahead=3, store_policy=3,
                paired_scales=True, rescale=3, scalar_offset=1,
            ),
            Panel(
                32, 64, 256, 16, 16, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, input_policy=2, weight_policy=5, gather=True,
                short_store=True, metadata=True, store_policy=7, fold=3,
            ),
            Routing(512, True, 352), encode=(160, False, False, 7, 8),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 512
            Panel(
                64, 64, 128, 16, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, shift=True, short_store=True, trim=1, store_policy=7,
                encoding=2, rescale=2, visit=13, scalar_offset=10,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, input_policy=2, weight_policy=5, gather=True,
                metadata=True, stagger=2, store_policy=7, wave_map=2, encoding=1,
                fold=2, scalar_offset=10,
            ),
            Routing(512, True, 8), encode=(160, False, False, 3, 8),
            reduce=(2, 32, True, 26),
        ),
        Grouped(  # M = 1024
            Panel(
                96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=201,
            ),
            Panel(
                96, 128, 128, 32, 32, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, fixed_stride=True, gather=True, short_store=True,
                trim=2, fetch=2, encoding=6, complete=8, read_order=201,
            ),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 2048
            Panel(
                192, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=197,
            ),
            Panel(
                192, 128, 128, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=197,
            ),
            Routing(512, True, 8),
        ),
        Grouped(  # M = 4096
            Panel(
                128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=197,
            ),
            Panel(
                128, 128, 128, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=198,
            ),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 8192
            Panel(
                128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=197,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, tie=8, lane_scale=True,
                stripe=256, weight_policy=5, scale_policy=5, fixed_stride=True,
                short_store=True, transfer=3, fetch=2, bank=True, encoding=5,
                complete=11,
            ),
            Routing(1024, False, 8),
        ),
    ),
    (2816, 704, 128, 8): (  # Gemma4
        Direct(  # M = 1
            Dot(2, 32, packed_peak=True, weight_policy=3, rescale=4),
            Dot(1, 16, weight_policy=3, encoding=2, rescale=2),
        ),
        Direct(  # M = 2
            Dot(2, 32, packed_peak=True, weight_policy=3, rescale=4),
            Dot(1, 16, channels=2, adjacent=True, weight_policy=3),
        ),
        Direct(  # M = 4
            Dot(
                2, 32, strip=8, packed_peak=True, weight_policy=3,
                rescale=3,
            ),
            Dot(
                1, 16, channels=2, adjacent=True, weight_policy=3,
                encoding=3, rescale=1,
            ),
        ),
        Grouped(  # M = 8
            Panel(
                64, 64, 128, 16, 16, masked=True, tie=4, input_policy=2,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, store_policy=7, encoding=1, rescale=3,
            ),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=7, rescale=3,
            ),
            Routing(512, True, 264), encode=(96, True, False),
            reduce=(8, 64, True, 7),
        ),
        Grouped(  # M = 16
            Panel(
                64, 64, 128, 16, 16, masked=True, tie=4, input_policy=2,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, store_policy=7, encoding=1, rescale=3,
            ),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, weight_policy=5, gather=True, short_store=True,
                store_policy=7, rescale=3,
            ),
            Routing(512, True, 264), encode=(96, True, False),
            reduce=(8, 64, True, 7),
        ),
        Grouped(  # M = 32
            Panel(
                32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, transfer=4, fetch=2, store_policy=7, bank=True,
                encoding=2, rescale=5,
            ),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                weight_policy=5, gather=True, short_store=True, store_policy=7,
                rescale=3,
            ),
            Routing(512, True, 424), encode=(96, True, False),
            reduce=(4, 128, True, 20),
        ),
        Grouped(  # M = 64
            Panel(
                32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, transfer=4, fetch=2, store_policy=7, bank=True,
                encoding=2, rescale=5,
            ),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                weight_policy=5, gather=True, short_store=True, store_policy=7,
                rescale=3,
            ),
            Routing(512, True, 424), encode=(96, True, False, 3, 3),
            reduce=(4, 128, True, 20),
        ),
        Grouped(  # M = 128
            Panel(
                32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, transfer=4, fetch=2, store_policy=7, bank=True,
                encoding=2, rescale=5,
            ),
            Panel(
                16, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True,
                input_policy=2, weight_policy=5, gather=True, short_store=True,
                store_policy=3, rescale=3,
            ),
            Routing(512, True, 264), encode=(96, True, False, 3, 4),
            reduce=(4, 32, True, 16),
        ),
        Grouped(  # M = 256
            Panel(
                32, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                short_store=True, transfer=4, fetch=2, store_policy=7, bank=True,
                encoding=2, rescale=5,
            ),
            Panel(
                32, 128, 256, 16, 32, masked=True, tie=8, lane_scale=True, windows=2,
                input_policy=6, weight_policy=5, gather=True, short_store=True,
                metadata=True, store_policy=7, encoding=2, visit=25, fold=1,
            ),
            Routing(512, True, 8), encode=(96, False, False, 7, 8),
            reduce=(2, 64, True, 23),
        ),
        Grouped(  # M = 512
            Panel(
                48, 64, 128, 16, 16, masked=True, tie=8, lane_scale=True,
                weight_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                gather=True, short_store=True, stagger=6, store_policy=7, encoding=1,
                rescale=3,
            ),
            Panel(
                48, 128, 128, 16, 32, masked=True, tie=8, lane_scale=True,
                sorted_rows=True, windows=2, weight_policy=5, scale_policy=5,
                fixed_stride=True, grid_2d=True, metadata=True, store_policy=7,
                min_waves=14, encoding=2, fold=3,
            ),
            Routing(512, True, 296), encode=(96, False, False, 3, 2),
            reduce=(2, 32, True, 4),
        ),
        Grouped(  # M = 1024
            Panel(
                96, 64, 128, 32, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=201,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, fixed_stride=True, gather=True, short_store=True,
                trim=2, fetch=2, encoding=6, complete=8, read_order=197,
            ),
            Routing(512, True, 8),
        ),
        Grouped(  # M = 2048
            Panel(
                144, 64, 128, 48, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, fetch=2,
                encoding=6, complete=5, distribution=5, read_order=194,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=198,
            ),
            Routing(512, True, 0),
        ),
        Grouped(  # M = 4096
            Panel(
                128, 64, 128, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=2,
                fetch=2, encoding=6, complete=5, read_order=198,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, lane_scale=True, stripe=128,
                weight_policy=5, scale_policy=5, fixed_stride=True, gather=True,
                short_store=True, trim=2, fetch=2, encoding=6, complete=12,
                read_order=197,
            ),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 8192
            Panel(
                128, 64, 64, 64, 16, masked=True, lane_scale=True, weight_policy=5,
                scale_policy=5, reciprocal=True, rne=True, fixed_stride=True,
                grid_2d=True, gather=True, shift=True, short_store=True, trim=3,
                fetch=2, encoding=6, complete=5, fixed_loop=6, read_order=197,
            ),
            Panel(
                128, 128, 64, 64, 32, masked=True, tie=8, stripe=256, unroll=2,
                double=True, gather=True, fetch=2, whole=True, store_policy=6,
                encoding=6, complete=11,
            ),
            Routing(512, False, 0),
        ),
    ),
}
# fmt: on


# Sharding changes local worklist bounds but preserves both projection widths.
EP_SIZES = (2, 4)
_LOCAL_SCHEDULES = {
    (h, i, e // size, k): plans
    for (h, i, e, k), plans in SCHEDULES.items()
    for size in (1, *EP_SIZES)
}
assert len(_LOCAL_SCHEDULES) == len(SCHEDULES) * (1 + len(EP_SIZES))


def select(tokens: int, geometry: tuple[int, int, int, int]) -> Direct | Grouped:
    """Select the nearest power of two in log space without reading device data."""
    if not 1 <= tokens <= MAX_TOKENS:
        raise ValueError("Expected a nonempty chunk of at most 8192 rows")
    index = tokens.bit_length() - 1
    index += tokens * tokens >= 2 << (2 * index)
    return _LOCAL_SCHEDULES[geometry][index]
