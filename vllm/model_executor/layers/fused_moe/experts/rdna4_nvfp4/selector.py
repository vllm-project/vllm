# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Full-layer schedules for the routed experts on gfx1201.

A dot layout assigns a subgroup to one channel. Split-K shares a K64 packet
across waves. In a panel, (bm, bn, bk) describes a workgroup and (gm, gn) a
wave. Both projections always read the original K16 checkpoint layout.
"""

from bisect import bisect_left
from functools import partial
from itertools import repeat
from math import isqrt
from typing import NamedTuple

MAX_TOKENS = 8192
# The log-space midpoint between 2**p and 2**(p+1) is sqrt(2 * 4**p).
BUCKET_ENDS = (
    *(isqrt(2 << (2 * p)) for p in range(MAX_TOKENS.bit_length() - 1)),
    MAX_TOKENS,
)


class Dot(NamedTuple):
    """Convert BF16 activations and compute one or more output channels per subgroup."""

    vec: int
    lanes: int
    strip: int = 0
    compact: bool = False
    channels: int = 1
    packed_peak: bool = False
    adjacent: bool = False
    weight_policy: int = 3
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
    masked: bool = True
    tie: int = 0
    lane_scale: bool = True
    sorted_rows: bool = False
    stripe: int = 0
    windows: int = 1
    input_policy: int = 0
    weight_policy: int = 5
    scale_policy: int = 0
    unroll: int = 1
    double: bool = False
    fixed_stride: bool = False
    grid_2d: bool = False
    gather: bool = False
    shift: bool = False
    short_store: bool = True
    skip: int = 0
    trim: int = 0
    transfer: int = 0
    fetch: int = 0
    whole: bool = False
    cache_scales: bool = False
    ahead: int = 0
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


def max_tiles(routes: int, experts: int, height: int) -> int:
    # One short tile per active expert, then only whole tiles.
    active = min(experts, routes)
    return active + (routes - active) // height


class Routing(NamedTuple):
    threads: int
    retain: bool
    # Bits 3 and 4 select the FP8 copy order, higher bits select the worklist.
    style: int

    def scan_config(
        self, capacity: int, experts: int, gate_m: int, down_m: int
    ) -> tuple[int, int, int]:
        """Return the retained group count and packed row and gate bit widths."""
        groups = (capacity + self.threads - 1) // self.threads
        if not self.retain or groups > 32:
            groups = 0
        if self.style & 32:
            rows = capacity.bit_length()
            gate = max_tiles(capacity, experts, gate_m).bit_length()
            down = 0
            if gate_m != down_m:
                down = max_tiles(capacity, experts, down_m).bit_length()
            # Keep the packed prefix sum within a signed int32.
            if rows + gate + down <= 31:
                return groups, rows, gate
        return groups, 0, 0


class Encode(NamedTuple):
    """FP8 row conversion with optional buffer hints for reads and writes."""

    threads: int
    shuffle: bool = False
    read_hint: int = 0
    write_hint: int = 0
    rows: int = 1


class Reduce(NamedTuple):
    """Combine a token's slots after the down projection."""

    width: int
    threads: int
    policy: int = 0
    buffer: bool = True
    uniform_row: bool = False
    check_full: bool = False
    mask_oob: bool = False


class Grouped(NamedTuple):
    gate: SplitK | Panel
    down: Panel
    route: Routing
    encode: Encode | None = None
    reduce: Reduce | None = None


# Fused prefill panels with an explicit LDS read order share the same
# encoding and operand placement. Gate panels also requantize the result.
_fused_panel = partial(
    Panel, scale_policy=5, fixed_stride=True, gather=True, trim=2, fetch=2, encoding=6
)
_fused_gate = partial(_fused_panel, grid_2d=True, shift=True, complete=5)


# fmt: off
_qwen4_gate = Panel(
    48, 64, 128, 16, 16, tie=8, input_policy=2, fixed_stride=True,
    stagger=15, store_policy=7, encoding=2, visit=9, scalar_offset=7,
)


# Keys are (hidden width, intermediate width per rank, global experts, top-k).
# Each tuple holds the measured plans for M=1,2,4,...,8192 in that order.
SCHEDULES: dict[tuple[int, int, int, int], tuple[Direct | Grouped, ...]] = {
    (2048, 512, 256, 8): (  # Qwen4
        *repeat(  # M = 1, 2
            Direct(
                Dot(1, 32, channels=2, grid_2d=True),
                Dot(
                    1, 16, channels=2, grid_2d=True, local_fence=True, encoding=1,
                    rescale=3,
                ),
            ),
            2,
        ),
        Direct(  # M = 4
            Dot(1, 32, channels=2, grid_2d=True),
            Dot(2, 16, channels=2, rescale=4),
        ),
        Direct(  # M = 8
            Dot(2, 32, strip=8, weight_policy=5, encoding=1, rescale=1),
            Dot(2, 16, channels=2, rescale=2),
        ),
        Grouped(  # M = 16
            Panel(
                64, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=11,
                store_policy=3, encoding=1, visit=21,
            ),
            Panel(
                48, 128, 128, 16, 32, tie=8, fetch=2, store_policy=3, vector=2,
                rescale=2,
            ),
            Routing(512, True, 296), encode=Encode(64, shuffle=True),
            reduce=Reduce(2, 32, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 32
            Panel(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=3, encoding=2,
            ),
            Panel(
                16, 128, 256, 16, 32, tie=8, sorted_rows=True, gather=True,
                store_policy=7, rescale=3,
            ),
            Routing(512, True, 328), encode=Encode(64, shuffle=True),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 64
            Panel(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=7, encoding=1, visit=1,
            ),
            Panel(
                16, 128, 256, 16, 32, tie=8, gather=True, stagger=9, store_policy=7,
                rescale=3,
            ),
            Routing(512, False, 488),
            encode=Encode(64, shuffle=True, read_hint=7, write_hint=1),
            reduce=Reduce(4, 32, policy=2),
        ),
        Grouped(  # M = 128
            _qwen4_gate,
            Panel(
                32, 64, 256, 16, 16, tie=8, gather=True, store_policy=3, rescale=2,
                scalar_offset=12,
            ),
            Routing(512, True, 320),
            encode=Encode(32, read_hint=7, write_hint=1, rows=4),
            reduce=Reduce(2, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 256
            _qwen4_gate,
            Panel(
                48, 128, 128, 16, 32, input_policy=6, fixed_stride=True, grid_2d=True,
                gather=True, skip=1, trim=3, store_policy=7, encoding=1, rescale=2,
                scalar_offset=7,
            ),
            Routing(512, True, 448),
            encode=Encode(64, shuffle=True, read_hint=6, write_hint=4),
            reduce=Reduce(2, 64, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 512
            Panel(
                48, 64, 128, 16, 16, tie=8, input_policy=2, fixed_stride=True,
                stagger=15, store_policy=3, scalar_offset=7,
            ),
            Panel(
                48, 128, 128, 16, 32, input_policy=6, fixed_stride=True, grid_2d=True,
                gather=True, skip=1, trim=3, store_policy=7, encoding=1, rescale=2,
                scalar_offset=7,
            ),
            Routing(512, True, 296), encode=Encode(64, read_hint=4, write_hint=8),
            reduce=Reduce(2, 32, policy=5, mask_oob=True),
        ),
        Grouped(  # M = 1024
            Panel(
                48, 64, 128, 16, 16, scale_policy=5, unroll=2, grid_2d=True,
                gather=True, cache_scales=True, stagger=16, store_policy=7,
            ),
            Panel(
                48, 128, 128, 16, 32, tie=8, sorted_rows=True, input_policy=5,
                gather=True, short_store=False, fetch=2, store_policy=7,
            ),
            Routing(512, True, 0), encode=Encode(32, read_hint=4, write_hint=1),
            reduce=Reduce(2, 64, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 2048
            _fused_gate(96, 64, 128, 32, 16, read_order=198),
            _fused_panel(96, 128, 128, 32, 32, complete=8, read_order=201),
            Routing(512, True, 0),
        ),
        Grouped(  # M = 4096
            _fused_gate(192, 64, 128, 64, 16, read_order=197),
            _fused_panel(128, 128, 64, 64, 32, stripe=128, complete=12, read_order=197),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 8192
            _fused_gate(128, 64, 64, 64, 16, read_order=197),
            _fused_panel(128, 128, 64, 64, 32, stripe=128, complete=12, read_order=197),
            Routing(1024, False, 8),
        ),
    ),
    (2048, 768, 128, 8): (  # Qwen3
        Direct(  # M = 1
            Dot(
                1, 32, channels=2, packed_peak=True, weight_policy=1, encoding=1,
                rescale=1,
            ),
            Dot(1, 16),
        ),
        Direct(  # M = 2
            Dot(1, 32, channels=2, packed_peak=True, weight_policy=1),
            Dot(1, 16, encoding=1),
        ),
        Direct(  # M = 4
            Dot(1, 32, channels=2, packed_peak=True, weight_policy=1, encoding=1),
            Dot(1, 16, encoding=1),
        ),
        Grouped(  # M = 8
            Panel(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=7, encoding=2,
            ),
            Panel(
                48, 128, 128, 16, 32, sorted_rows=True, input_policy=6,
                fixed_stride=True, grid_2d=True, gather=True, skip=1, trim=3,
                store_policy=7, encoding=1, rescale=2,
            ),
            Routing(512, True, 488), encode=Encode(96),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 16
            Panel(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=3, encoding=2,
            ),
            Panel(
                48, 128, 128, 16, 32, sorted_rows=True, input_policy=6,
                fixed_stride=True, grid_2d=True, gather=True, skip=1, trim=3,
                store_policy=7, encoding=1, rescale=2,
            ),
            Routing(512, True, 392), encode=Encode(96),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 32
            Panel(
                64, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=11,
                store_policy=3, encoding=1, visit=21,
            ),
            Panel(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 488), encode=Encode(96),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 64
            Panel(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=3, encoding=2, visit=9,
            ),
            Panel(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 168), encode=Encode(96, read_hint=7, write_hint=1),
            reduce=Reduce(4, 32, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 128
            Panel(
                64, 64, 128, 16, 16, lane_scale=False, fixed_stride=True, grid_2d=True,
                gather=True, short_store=False, skip=1, trim=1, stagger=12,
                store_policy=7,
            ),
            Panel(
                32, 64, 256, 16, 16, tie=8, input_policy=6, gather=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 488), encode=Encode(96, read_hint=3, write_hint=4),
            reduce=Reduce(2, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 256
            Panel(
                48, 64, 128, 16, 16, tie=8, input_policy=6, fixed_stride=True,
                stagger=12, store_policy=7, encoding=1, visit=1, scalar_offset=7,
            ),
            Panel(
                48, 128, 128, 16, 32, input_policy=6, fixed_stride=True, grid_2d=True,
                gather=True, skip=1, trim=3, stagger=2, store_policy=7, encoding=1,
                rescale=2, scalar_offset=12,
            ),
            Routing(512, True, 488), encode=Encode(96, read_hint=3, write_hint=4),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 512
            Panel(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=3, encoding=2,
            ),
            Panel(
                48, 128, 128, 16, 32, tie=8, input_policy=5, fetch=2, store_policy=7,
                vector=2, rescale=2,
            ),
            Routing(512, True, 392), encode=Encode(96, read_hint=3, write_hint=2),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 1024
            _fused_gate(96, 64, 128, 32, 16, read_order=198),
            _fused_panel(96, 128, 128, 32, 32, complete=8, read_order=198),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 2048
            _fused_gate(192, 64, 128, 64, 16, read_order=198),
            _fused_panel(
                128, 128, 128, 64, 32, stripe=128, complete=12, read_order=198
            ),
            Routing(512, True, 8),
        ),
        Grouped(  # M = 4096
            _fused_gate(128, 64, 64, 64, 16, read_order=198),
            _fused_panel(128, 128, 64, 64, 32, stripe=128, complete=12, read_order=197),
            Routing(1024, False, 8),
        ),
        Grouped(  # M = 8192
            _fused_gate(192, 64, 128, 64, 16, read_order=197),
            Panel(
                128, 128, 128, 64, 32, tie=8, stripe=256, weight_policy=0,
                fixed_stride=True, fetch=2, issue=18, encoding=2, complete=11,
            ),
            Routing(512, False, 0),
        ),
    ),
    (2560, 640, 512, 10): (  # Qwen3.8
        *repeat(  # M = 1, 2
            Direct(
                Dot(1, 32, channels=2, adjacent=True, encoding=1, rescale=1),
                Dot(1, 16, compact=True, channels=2, adjacent=True),
            ),
            2,
        ),
        *repeat(  # M = 4, 8
            Direct(
                Dot(1, 32, channels=2, adjacent=True, encoding=1, rescale=1),
                Dot(1, 16, compact=True, channels=2, adjacent=True, rescale=4),
            ),
            2,
        ),
        Grouped(  # M = 16
            SplitK(16, 2, 8, buffer=True, encoding=1),
            Panel(
                32, 128, 256, 16, 32, tie=8, sorted_rows=True, gather=True,
                store_policy=3, encoding=1, rescale=1,
            ),
            Routing(1024, True, 232), encode=Encode(96, shuffle=True),
            reduce=Reduce(8, 64, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 32
            SplitK(32, 1, 4, wide=True, adaptive=True, unrolling=1, encoding=1),
            Panel(
                32, 128, 256, 16, 32, tie=8, gather=True, store_policy=3, encoding=1,
                rescale=3,
            ),
            Routing(1024, True, 248), encode=Encode(96, shuffle=True),
            reduce=Reduce(4, 64, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 64
            SplitK(32, 1, 4, wide=True, adaptive=True, unrolling=1, encoding=1),
            Panel(16, 128, 256, 16, 32, tie=8, gather=True, store_policy=3, short_k=6),
            Routing(1024, False, 344),
            encode=Encode(96, shuffle=True, read_hint=6, write_hint=1),
            reduce=Reduce(4, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 128
            SplitK(32, 1, 4, wide=True, adaptive=True, unrolling=1, encoding=3),
            Panel(
                32, 64, 128, 16, 16, tie=8, windows=2, fixed_stride=True, fetch=2,
                store_policy=3, issue=6, rescale=2, slab=12,
            ),
            Routing(1024, False, 344), encode=Encode(96),
            reduce=Reduce(2, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 256
            Panel(
                48, 64, 128, 16, 16, tie=8, scale_policy=5, fixed_stride=True,
                transfer=1, fetch=2, store_policy=7, bank=True, encoding=2, rescale=1,
                visit=14,
            ),
            Panel(
                32, 64, 128, 16, 16, tie=8, windows=2, input_policy=2,
                fixed_stride=True, fetch=2, store_policy=7, issue=6, rescale=2,
                slab=12,
            ),
            Routing(512, True, 264), encode=Encode(96),
            reduce=Reduce(2, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 512
            Panel(
                96, 64, 128, 32, 16, input_policy=6, scale_policy=5, unroll=2,
                grid_2d=True, shift=True, short_store=False, trim=1, fetch=1,
                cache_scales=True, ahead=3, stagger=14, store_policy=7,
            ),
            Panel(
                48, 128, 128, 16, 32, lane_scale=False, input_policy=2, scale_policy=5,
                short_store=False, fetch=2, stagger=14, store_policy=7, encoding=2,
            ),
            Routing(512, True, 264), encode=Encode(96, read_hint=7, write_hint=8),
            reduce=Reduce(2, 32, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 1024
            Panel(
                48, 64, 128, 16, 16, tie=8, scale_policy=5, fixed_stride=True,
                transfer=1, fetch=2, store_policy=3, bank=True, encoding=2, rescale=1,
                visit=14,
            ),
            Panel(
                32, 128, 128, 16, 32, tie=8, windows=2, input_policy=2, scale_policy=5,
                fixed_stride=True, transfer=7, fetch=2, store_policy=7, bank=True,
                encoding=3, slab=11,
            ),
            Routing(1024, False, 8), encode=Encode(96, shuffle=True),
            reduce=Reduce(4, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 2048
            Panel(
                48, 64, 128, 16, 16, masked=False, tie=8, scale_policy=5,
                fixed_stride=True, transfer=1, fetch=2, bank=True, encoding=2,
                rescale=1, visit=14,
            ),
            Panel(
                48, 128, 128, 16, 32, tie=8, windows=4, fixed_stride=True, fetch=2,
                store_policy=7, issue=4, encoding=1, rescale=4, slab=12,
            ),
            Routing(1024, False, 8), encode=Encode(96),
            reduce=Reduce(4, 32, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 4096
            _fused_gate(96, 64, 128, 32, 16, read_order=194),
            Panel(
                96, 128, 128, 48, 32, tie=8, windows=5, scale_policy=5,
                fixed_stride=True, transfer=4, fetch=2, bank=True, encoding=1,
            ),
            Routing(1024, False, 8),
            reduce=Reduce(4, 32),
        ),
        Grouped(  # M = 8192
            _fused_gate(192, 64, 128, 64, 16, read_order=197),
            Panel(
                64, 128, 64, 32, 32, tie=8, stripe=256, fixed_stride=True, fetch=2,
                store_policy=2, bank=True, encoding=5, complete=11,
            ),
            Routing(512, False, 8),
        ),
    ),
    (2304, 1152, 128, 8): (  # Inkling
        Direct(  # M = 1
            Dot(1, 32, channels=2, packed_peak=True, adjacent=True, encoding=1),
            Dot(2, 16, rescale=2),
        ),
        Direct(  # M = 2
            Dot(
                1, 32, channels=2, packed_peak=True, adjacent=True, encoding=1,
                rescale=2,
            ),
            Dot(
                2, 16, channels=2, packed_peak=True, adjacent=True, encoding=1,
                rescale=3,
            ),
        ),
        Direct(  # M = 4
            Dot(
                1, 32, channels=2, packed_peak=True, adjacent=True, weight_policy=5,
                encoding=1, rescale=2,
            ),
            Dot(2, 16, channels=2, packed_peak=True, adjacent=True, encoding=1),
        ),
        Grouped(  # M = 8
            Panel(
                64, 64, 128, 16, 16, masked=False, tie=8, fixed_stride=True, fetch=2,
                issue=1, encoding=2, rescale=3,
            ),
            Panel(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3,
            ),
            Routing(512, False, 0), encode=Encode(160),
            reduce=Reduce(2, 32, buffer=False),
        ),
        Grouped(  # M = 16
            Panel(
                64, 64, 128, 16, 16, input_policy=2, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, store_policy=3, encoding=1, rescale=2,
            ),
            Panel(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 0), encode=Encode(160),
            reduce=Reduce(2, 32, buffer=False),
        ),
        Grouped(  # M = 32
            Panel(
                64, 64, 128, 16, 16, input_policy=2, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, store_policy=3, encoding=1, rescale=2,
            ),
            Panel(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            Routing(512, True, 384), encode=Encode(160),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 64
            Panel(
                64, 64, 128, 16, 16, input_policy=2, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, stagger=16, store_policy=3, encoding=1, rescale=2,
            ),
            Panel(
                48, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, short_k=1,
            ),
            Routing(512, True, 384), encode=Encode(160, read_hint=7),
            reduce=Reduce(8, 64, policy=1, mask_oob=True),
        ),
        Grouped(  # M = 128
            Panel(
                64, 64, 128, 16, 16, fixed_stride=True, grid_2d=True, shift=True,
                stagger=12, store_policy=7, encoding=1, rescale=2,
            ),
            Panel(
                48, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=7, short_k=1,
            ),
            Routing(512, True, 384), encode=Encode(160, read_hint=6, write_hint=7),
            reduce=Reduce(8, 64, policy=1, mask_oob=True),
        ),
        Grouped(  # M = 256
            Panel(
                64, 64, 128, 16, 16, tie=8, scale_policy=5, unroll=2,
                fixed_stride=True, grid_2d=True, gather=True, shift=True,
                cache_scales=True, ahead=3, store_policy=3, paired_scales=True,
                rescale=3, scalar_offset=1,
            ),
            Panel(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, input_policy=2,
                gather=True, store_policy=7, fold=3,
            ),
            Routing(512, True, 352), encode=Encode(160, read_hint=7, write_hint=8),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 512
            Panel(
                64, 64, 128, 16, 16, scale_policy=5, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, store_policy=7, encoding=2, rescale=2, visit=13,
                scalar_offset=10,
            ),
            Panel(
                48, 128, 128, 16, 32, tie=8, sorted_rows=True, input_policy=2,
                gather=True, short_store=False, stagger=2, store_policy=7, wave_map=2,
                encoding=1, fold=2, scalar_offset=10,
            ),
            Routing(512, True, 8), encode=Encode(160, read_hint=3, write_hint=8),
            reduce=Reduce(2, 32, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 1024
            _fused_gate(96, 64, 128, 32, 16, read_order=201),
            _fused_panel(96, 128, 128, 32, 32, complete=8, read_order=201),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 2048
            _fused_gate(192, 64, 128, 64, 16, read_order=197),
            _fused_panel(
                192, 128, 128, 64, 32, stripe=128, complete=12, read_order=197
            ),
            Routing(512, True, 8),
        ),
        Grouped(  # M = 4096
            _fused_gate(128, 64, 64, 64, 16, read_order=197),
            _fused_panel(
                128, 128, 128, 64, 32, stripe=128, complete=12, read_order=198
            ),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 8192
            _fused_gate(128, 64, 64, 64, 16, read_order=197),
            Panel(
                128, 128, 64, 64, 32, tie=8, stripe=256, scale_policy=5,
                fixed_stride=True, transfer=3, fetch=2, bank=True, encoding=5,
                complete=11,
            ),
            Routing(1024, False, 8),
        ),
    ),
    (2816, 704, 128, 8): (  # Gemma4
        Direct(  # M = 1
            Dot(2, 32, packed_peak=True, rescale=4),
            Dot(1, 16, encoding=2, rescale=2),
        ),
        Direct(  # M = 2
            Dot(2, 32, packed_peak=True, rescale=4),
            Dot(1, 16, channels=2, adjacent=True),
        ),
        Direct(  # M = 4
            Dot(2, 32, strip=8, packed_peak=True, rescale=3),
            Dot(1, 16, channels=2, adjacent=True, encoding=3, rescale=1),
        ),
        *repeat(  # M = 8, 16
            Grouped(
                Panel(
                    64, 64, 128, 16, 16, tie=4, lane_scale=False, input_policy=2,
                    fixed_stride=True, grid_2d=True, gather=True, short_store=False,
                    store_policy=7, encoding=1, rescale=3,
                ),
                Panel(
                    16, 128, 256, 16, 32, tie=8, sorted_rows=True, gather=True,
                    store_policy=7, rescale=3,
                ),
                Routing(512, True, 264), encode=Encode(96, shuffle=True),
                reduce=Reduce(8, 64, policy=2, uniform_row=True),
            ),
            2,
        ),
        Grouped(  # M = 32
            Panel(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            Panel(16, 128, 256, 16, 32, tie=8, gather=True, store_policy=7, rescale=3),
            Routing(512, True, 424), encode=Encode(96, shuffle=True),
            reduce=Reduce(4, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 64
            Panel(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            Panel(16, 128, 256, 16, 32, tie=8, gather=True, store_policy=7, rescale=3),
            Routing(512, True, 424),
            encode=Encode(96, shuffle=True, read_hint=3, write_hint=3),
            reduce=Reduce(4, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 128
            Panel(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            Panel(
                16, 128, 256, 16, 32, tie=8, input_policy=2, gather=True,
                store_policy=3, rescale=3,
            ),
            Routing(512, True, 264),
            encode=Encode(96, shuffle=True, read_hint=3, write_hint=4),
            reduce=Reduce(4, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 256
            Panel(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            Panel(
                32, 128, 256, 16, 32, tie=8, windows=2, input_policy=6, gather=True,
                store_policy=7, encoding=2, visit=25, fold=1,
            ),
            Routing(512, True, 8), encode=Encode(96, read_hint=7, write_hint=8),
            reduce=Reduce(2, 64, policy=2, mask_oob=True),
        ),
        Grouped(  # M = 512
            Panel(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, gather=True, stagger=6,
                store_policy=7, encoding=1, rescale=3,
            ),
            Panel(
                48, 128, 128, 16, 32, tie=8, sorted_rows=True, windows=2,
                scale_policy=5, fixed_stride=True, grid_2d=True, short_store=False,
                store_policy=7, min_waves=14, encoding=2, fold=3,
            ),
            Routing(512, True, 296), encode=Encode(96, read_hint=3, write_hint=2),
            reduce=Reduce(2, 32, policy=2),
        ),
        Grouped(  # M = 1024
            _fused_gate(96, 64, 128, 32, 16, read_order=201),
            _fused_panel(128, 128, 64, 64, 32, complete=8, read_order=197),
            Routing(512, True, 8),
        ),
        Grouped(  # M = 2048
            _fused_gate(144, 64, 128, 48, 16, distribution=5, read_order=194, trim=0),
            _fused_panel(128, 128, 64, 64, 32, stripe=128, complete=12, read_order=198),
            Routing(512, True, 0),
        ),
        Grouped(  # M = 4096
            _fused_gate(128, 64, 128, 64, 16, read_order=198),
            _fused_panel(128, 128, 64, 64, 32, stripe=128, complete=12, read_order=197),
            Routing(512, False, 0),
        ),
        Grouped(  # M = 8192
            _fused_gate(128, 64, 64, 64, 16, trim=3, fixed_loop=6, read_order=197),
            Panel(
                128, 128, 64, 64, 32, tie=8, lane_scale=False, stripe=256,
                weight_policy=0, unroll=2, double=True, gather=True, short_store=False,
                fetch=2, whole=True, store_policy=6, encoding=6, complete=11,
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
    return _LOCAL_SCHEDULES[geometry][bisect_left(BUCKET_ENDS, tokens)]
