# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Kernel configurations and full-layer plans for gfx1201.

A dot layout assigns a subgroup to one channel. Split-K shares a K64 packet
across waves. In a panel, (bm, bn, bk) describes a workgroup and (gm, gn) a
wave. Both projections always read the original K16 checkpoint layout.
"""

from dataclasses import dataclass
from typing import NamedTuple

from .common import Rdna4Nvfp4W4a8Config, max_tiles


@dataclass(frozen=True)
class DecodeDotConfig(Rdna4Nvfp4W4a8Config):
    """Project small decode batches directly, one or more channels per subgroup."""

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


# Nonzero schedules explicitly interleave LDS reads with WMMA instructions.
LDS_PAIRED = 1
LDS_SHORT = 2
LDS_PAIRED_SHORT = 3
LDS_AFTER_WAIT = 4


@dataclass(frozen=True)
class GroupedWmmaConfig(Rdna4Nvfp4W4a8Config):
    """WMMA tiles shared by batched decode and prefill."""

    bm: int
    bn: int
    bk: int
    gm: int
    gn: int
    # The launcher reads these first seven fields to construct the grid.
    grid_2d: bool = False
    stripe: int = 0
    masked: bool = True
    tie: int = 0
    lane_scale: bool = True
    sorted_rows: bool = False
    windows: int = 1
    input_policy: int = 0
    weight_policy: int = 5
    scale_policy: int = 0
    unroll: int = 1
    double: bool = False
    fixed_stride: bool = False
    gather: bool = False
    shift: bool = False
    short_store: bool = True
    skip_padding: bool = False
    trim: int = 0
    transfer: int = 0
    fetch: int = 0
    whole: bool = False
    cache_scales: bool = False
    prefetch: bool = False
    stagger: int = 0
    store_policy: int = 0
    reverse_waves: bool = False
    bank: bool = False
    # Instruction counts per scheduling group (LDS reads, VALU, WMMA).
    issue: tuple[int, int, int] = (0, 0, 0)
    min_waves: int = 0
    paired_scales: bool = False
    encoding: int = 0
    transpose_store: bool = False
    rescale: int = 0
    visit: int = 0
    slab_width: int = 0
    fold: int = 0
    scalar_offset: int = 0
    tail_scale_width: int = 4
    compact_tail: bool = False
    split_bands: bool = False
    fixed_loop: bool = False
    read_order: int = 0


@dataclass(frozen=True)
class GroupedSplitKConfig(Rdna4Nvfp4W4a8Config):
    """Share K64 chunks among waves and combine the partial sums locally."""

    bm: int
    split: int
    # Load A in 16-byte chunks with 4-byte weight reads, or use 8-byte A
    # reads with 16-byte weight reads and a half-wave exchange.
    wide_activations: bool = False
    unroll: int = 1
    encoding: int = 0


@dataclass(frozen=True)
class ExpertRoutingConfig(Rdna4Nvfp4W4a8Config):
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


@dataclass(frozen=True)
class Fp8QuantConfig(Rdna4Nvfp4W4a8Config):
    """FP8 row conversion with optional buffer hints for reads and writes."""

    threads: int
    shuffle: bool = False
    read_hint: int = 0
    write_hint: int = 0
    rows: int = 1


@dataclass(frozen=True)
class TopKReduceConfig(Rdna4Nvfp4W4a8Config):
    """Combine a token's slots after the down projection."""

    width: int
    threads: int
    policy: int = 0
    buffer: bool = True
    uniform_row: bool = False
    check_full: bool = False
    mask_oob: bool = False


class Direct(NamedTuple):
    """Run both projections directly on token slots."""

    gate: DecodeDotConfig
    down: DecodeDotConfig


class Grouped(NamedTuple):
    """Group routes by expert and fuse omitted stages into WMMA projections.

    With no encode pass the last gate tile quantizes the intermediate row.
    With no reduce pass the last down tile combines the token's top-k slots.
    """

    gate: GroupedSplitKConfig | GroupedWmmaConfig
    down: GroupedWmmaConfig
    route: ExpertRoutingConfig
    encode: Fp8QuantConfig | None = None
    reduce: TopKReduceConfig | None = None
