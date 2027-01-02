# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tuned RDNA 4 schedules indexed by global expert geometry.

Decode and prefill describe the intended workload. Dispatch uses the number
of tokens, so batched decode can share a grouped WMMA schedule with prefill.
"""

from functools import partial
from itertools import repeat

from .common import Geometry
from .config import (
    LDS_AFTER_WAIT,
    LDS_PAIRED,
    LDS_PAIRED_SHORT,
    LDS_SHORT,
    Direct,
    Grouped,
)
from .config import DecodeDotConfig as DecodeDot
from .config import ExpertRoutingConfig as ExpertRouting
from .config import Fp8QuantConfig as Fp8Quant
from .config import GroupedSplitKConfig as GroupedSplitK
from .config import GroupedWmmaConfig as GroupedWmma
from .config import TopKReduceConfig as TopKReduce

# Fused prefill panels with an explicit LDS read order share the same
# encoding and operand placement. Gate panels also requantize the result.
_prefill_wmma = partial(
    GroupedWmma,
    scale_policy=5,
    fixed_stride=True,
    gather=True,
    trim=2,
    fetch=2,
    encoding=6,
)
_prefill_gate = partial(_prefill_wmma, grid_2d=True, shift=True)


# fmt: off
_qwen4_gate = GroupedWmma(
    48, 64, 128, 16, 16, tie=8, input_policy=2, fixed_stride=True,
    stagger=15, store_policy=7, encoding=2, visit=9, scalar_offset=7,
)


# Keys are (hidden width, intermediate width per rank, global experts, top-k).
# Each tuple holds the measured plans for M=1,2,4,...,8192 in that order.
SCHEDULES: dict[Geometry, tuple[Direct | Grouped, ...]] = {
    (2048, 512, 256, 8): (  # Qwen4
        *repeat(  # M = 1, 2
            Direct(
                DecodeDot(1, 32, channels=2, grid_2d=True),
                DecodeDot(
                    1, 16, channels=2, grid_2d=True, local_fence=True, encoding=1,
                    rescale=3,
                ),
            ),
            2,
        ),
        Direct(  # M = 4
            DecodeDot(1, 32, channels=2, grid_2d=True),
            DecodeDot(2, 16, channels=2, rescale=4),
        ),
        Direct(  # M = 8
            DecodeDot(2, 32, strip=8, weight_policy=5, encoding=1, rescale=1),
            DecodeDot(2, 16, channels=2, rescale=2),
        ),
        Grouped(  # M = 16
            GroupedWmma(
                64, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=11,
                store_policy=3, encoding=1, visit=21,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, tie=8, fetch=2, store_policy=3,
                transpose_store=True,
                rescale=2,
            ),
            ExpertRouting(512, True, 296),
            encode=Fp8Quant(64, shuffle=True),
            reduce=TopKReduce(2, 32, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 32
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=3, encoding=2,
            ),
            GroupedWmma(
                16, 128, 256, 16, 32, tie=8, sorted_rows=True, gather=True,
                store_policy=7, rescale=3,
            ),
            ExpertRouting(512, True, 328),
            encode=Fp8Quant(64, shuffle=True),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 64
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=7, encoding=1, visit=1,
            ),
            GroupedWmma(
                16, 128, 256, 16, 32, tie=8, gather=True, stagger=9, store_policy=7,
                rescale=3,
            ),
            ExpertRouting(512, False, 488),
            encode=Fp8Quant(64, shuffle=True, read_hint=7, write_hint=1),
            reduce=TopKReduce(4, 32, policy=2),
        ),
        Grouped(  # M = 128
            _qwen4_gate,
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, gather=True, store_policy=3, rescale=2,
                scalar_offset=12,
            ),
            ExpertRouting(512, True, 320),
            encode=Fp8Quant(32, read_hint=7, write_hint=1, rows=4),
            reduce=TopKReduce(2, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 256
            _qwen4_gate,
            GroupedWmma(
                48, 128, 128, 16, 32, input_policy=6, fixed_stride=True, grid_2d=True,
                gather=True, skip_padding=True, trim=3, store_policy=7,
                encoding=1, rescale=2,
                scalar_offset=7,
            ),
            ExpertRouting(512, True, 448),
            encode=Fp8Quant(64, shuffle=True, read_hint=6, write_hint=4),
            reduce=TopKReduce(2, 64, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 512
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, input_policy=2, fixed_stride=True,
                stagger=15, store_policy=3, scalar_offset=7,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, input_policy=6, fixed_stride=True, grid_2d=True,
                gather=True, skip_padding=True, trim=3, store_policy=7,
                encoding=1, rescale=2,
                scalar_offset=7,
            ),
            ExpertRouting(512, True, 296),
            encode=Fp8Quant(64, read_hint=4, write_hint=8),
            reduce=TopKReduce(2, 32, policy=5, mask_oob=True),
        ),
        Grouped(  # M = 1024
            GroupedWmma(
                48, 64, 128, 16, 16, scale_policy=5, unroll=2, grid_2d=True,
                gather=True, cache_scales=True, stagger=16, store_policy=7,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, tie=8, sorted_rows=True, input_policy=5,
                gather=True, short_store=False, fetch=2, store_policy=7,
            ),
            ExpertRouting(512, True, 0),
            encode=Fp8Quant(32, read_hint=4, write_hint=1),
            reduce=TopKReduce(2, 64, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 2048
            _prefill_gate(96, 64, 128, 32, 16, read_order=LDS_PAIRED_SHORT),
            _prefill_wmma(96, 128, 128, 32, 32, read_order=LDS_AFTER_WAIT),
            ExpertRouting(512, True, 0),
        ),
        Grouped(  # M = 4096
            _prefill_gate(192, 64, 128, 64, 16, read_order=LDS_SHORT),
            _prefill_wmma(
                128, 128, 64, 64, 32, stripe=128, read_order=LDS_SHORT
            ),
            ExpertRouting(512, False, 0),
        ),
        Grouped(  # M = 8192
            _prefill_gate(128, 64, 64, 64, 16, read_order=LDS_SHORT),
            _prefill_wmma(
                128, 128, 64, 64, 32, stripe=128, read_order=LDS_SHORT
            ),
            ExpertRouting(1024, False, 8),
        ),
    ),
    (2048, 768, 128, 8): (  # Qwen3
        Direct(  # M = 1
            DecodeDot(
                1, 32, channels=2, packed_peak=True, weight_policy=1, encoding=1,
                rescale=1,
            ),
            DecodeDot(1, 16),
        ),
        Direct(  # M = 2
            DecodeDot(1, 32, channels=2, packed_peak=True, weight_policy=1),
            DecodeDot(1, 16, encoding=1),
        ),
        Direct(  # M = 4
            DecodeDot(1, 32, channels=2, packed_peak=True, weight_policy=1, encoding=1),
            DecodeDot(1, 16, encoding=1),
        ),
        Grouped(  # M = 8
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=7, encoding=2,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, sorted_rows=True, input_policy=6,
                fixed_stride=True, grid_2d=True, gather=True, skip_padding=True, trim=3,
                store_policy=7, encoding=1, rescale=2,
            ),
            ExpertRouting(512, True, 488),
            encode=Fp8Quant(96),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 16
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=4,
                store_policy=3, encoding=2,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, sorted_rows=True, input_policy=6,
                fixed_stride=True, grid_2d=True, gather=True, skip_padding=True, trim=3,
                store_policy=7, encoding=1, rescale=2,
            ),
            ExpertRouting(512, True, 392),
            encode=Fp8Quant(96),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 32
            GroupedWmma(
                64, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=11,
                store_policy=3, encoding=1, visit=21,
            ),
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            ExpertRouting(512, True, 488),
            encode=Fp8Quant(96),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 64
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=3, encoding=2, visit=9,
            ),
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            ExpertRouting(512, True, 168),
            encode=Fp8Quant(96, read_hint=7, write_hint=1),
            reduce=TopKReduce(4, 32, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 128
            GroupedWmma(
                64, 64, 128, 16, 16, lane_scale=False, fixed_stride=True, grid_2d=True,
                gather=True, short_store=False, skip_padding=True, trim=1, stagger=12,
                store_policy=7,
            ),
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, input_policy=6, gather=True,
                store_policy=3, rescale=2,
            ),
            ExpertRouting(512, True, 488),
            encode=Fp8Quant(96, read_hint=3, write_hint=4),
            reduce=TopKReduce(2, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 256
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, input_policy=6, fixed_stride=True,
                stagger=12, store_policy=7, encoding=1, visit=1, scalar_offset=7,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, input_policy=6, fixed_stride=True, grid_2d=True,
                gather=True, skip_padding=True, trim=3, stagger=2,
                store_policy=7, encoding=1,
                rescale=2, scalar_offset=12,
            ),
            ExpertRouting(512, True, 488),
            encode=Fp8Quant(96, read_hint=3, write_hint=4),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 512
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, stagger=12,
                store_policy=3, encoding=2,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, tie=8, input_policy=5, fetch=2, store_policy=7,
                transpose_store=True, rescale=2,
            ),
            ExpertRouting(512, True, 392),
            encode=Fp8Quant(96, read_hint=3, write_hint=2),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 1024
            _prefill_gate(96, 64, 128, 32, 16, read_order=LDS_PAIRED_SHORT),
            _prefill_wmma(96, 128, 128, 32, 32, read_order=LDS_PAIRED_SHORT),
            ExpertRouting(512, False, 0),
        ),
        Grouped(  # M = 2048
            _prefill_gate(192, 64, 128, 64, 16, read_order=LDS_PAIRED_SHORT),
            _prefill_wmma(
                128, 128, 128, 64, 32, stripe=128, read_order=LDS_PAIRED_SHORT
            ),
            ExpertRouting(512, True, 8),
        ),
        Grouped(  # M = 4096
            _prefill_gate(128, 64, 64, 64, 16, read_order=LDS_PAIRED_SHORT),
            _prefill_wmma(
                128, 128, 64, 64, 32, stripe=128, read_order=LDS_SHORT
            ),
            ExpertRouting(1024, False, 8),
        ),
        Grouped(  # M = 8192
            _prefill_gate(192, 64, 128, 64, 16, read_order=LDS_SHORT),
            GroupedWmma(
                128, 128, 128, 64, 32, tie=8, stripe=256, weight_policy=0,
                fixed_stride=True, fetch=2, issue=(2, 16, 2), encoding=2,
            ),
            ExpertRouting(512, False, 0),
        ),
    ),
    (2560, 640, 512, 10): (  # Qwen3.8
        *repeat(  # M = 1, 2
            Direct(
                DecodeDot(1, 32, channels=2, adjacent=True, encoding=1, rescale=1),
                DecodeDot(1, 16, compact=True, channels=2, adjacent=True),
            ),
            2,
        ),
        *repeat(  # M = 4, 8
            Direct(
                DecodeDot(1, 32, channels=2, adjacent=True, encoding=1, rescale=1),
                DecodeDot(1, 16, compact=True, channels=2, adjacent=True, rescale=4),
            ),
            2,
        ),
        Grouped(  # M = 16
            GroupedSplitK(16, split=8, encoding=1),
            GroupedWmma(
                32, 128, 256, 16, 32, tie=8, sorted_rows=True, gather=True,
                store_policy=3, encoding=1, rescale=1,
            ),
            ExpertRouting(1024, True, 232),
            encode=Fp8Quant(96, shuffle=True),
            reduce=TopKReduce(8, 64, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 32
            GroupedSplitK(32, split=4, wide_activations=True, unroll=2, encoding=1),
            GroupedWmma(
                32, 128, 256, 16, 32, tie=8, gather=True, store_policy=3, encoding=1,
                rescale=3,
            ),
            ExpertRouting(1024, True, 248),
            encode=Fp8Quant(96, shuffle=True),
            reduce=TopKReduce(4, 64, policy=2, uniform_row=True),
        ),
        Grouped(  # M = 64
            GroupedSplitK(32, split=4, wide_activations=True, unroll=2, encoding=1),
            GroupedWmma(
                16, 128, 256, 16, 32, tie=8, gather=True, store_policy=3,
                compact_tail=True
            ),
            ExpertRouting(1024, False, 344),
            encode=Fp8Quant(96, shuffle=True, read_hint=6, write_hint=1),
            reduce=TopKReduce(4, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 128
            GroupedSplitK(32, split=4, wide_activations=True, unroll=2, encoding=3),
            GroupedWmma(
                32, 64, 128, 16, 16, tie=8, windows=2, fixed_stride=True, fetch=2,
                store_policy=3, issue=(0, 16, 2), rescale=2, slab_width=128,
            ),
            ExpertRouting(1024, False, 344),
            encode=Fp8Quant(96),
            reduce=TopKReduce(2, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 256
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, scale_policy=5, fixed_stride=True,
                transfer=1, fetch=2, store_policy=7, bank=True, encoding=2, rescale=1,
                visit=14,
            ),
            GroupedWmma(
                32, 64, 128, 16, 16, tie=8, windows=2, input_policy=2,
                fixed_stride=True, fetch=2, store_policy=7, issue=(0, 16, 2), rescale=2,
                slab_width=128,
            ),
            ExpertRouting(512, True, 264),
            encode=Fp8Quant(96),
            reduce=TopKReduce(2, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 512
            GroupedWmma(
                96, 64, 128, 32, 16, input_policy=6, scale_policy=5, unroll=2,
                grid_2d=True, shift=True, short_store=False, trim=1, fetch=1,
                cache_scales=True, prefetch=True, stagger=14, store_policy=7,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, lane_scale=False, input_policy=2, scale_policy=5,
                short_store=False, fetch=2, stagger=14, store_policy=7, encoding=2,
            ),
            ExpertRouting(512, True, 264),
            encode=Fp8Quant(96, read_hint=7, write_hint=8),
            reduce=TopKReduce(2, 32, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 1024
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, scale_policy=5, fixed_stride=True,
                transfer=1, fetch=2, store_policy=3, bank=True, encoding=2, rescale=1,
                visit=14,
            ),
            GroupedWmma(
                32, 128, 128, 16, 32, tie=8, windows=2, input_policy=2, scale_policy=5,
                fixed_stride=True, transfer=7, fetch=2, store_policy=7, bank=True,
                encoding=3, slab_width=64,
            ),
            ExpertRouting(1024, False, 8),
            encode=Fp8Quant(96, shuffle=True),
            reduce=TopKReduce(4, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 2048
            GroupedWmma(
                48, 64, 128, 16, 16, masked=False, tie=8, scale_policy=5,
                fixed_stride=True, transfer=1, fetch=2, bank=True, encoding=2,
                rescale=1, visit=14,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, tie=8, windows=4, fixed_stride=True, fetch=2,
                store_policy=7, issue=(0, 32, 8), encoding=1, rescale=4, slab_width=128,
            ),
            ExpertRouting(1024, False, 8),
            encode=Fp8Quant(96),
            reduce=TopKReduce(4, 32, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 4096
            _prefill_gate(96, 64, 128, 32, 16, read_order=LDS_PAIRED),
            GroupedWmma(
                96, 128, 128, 48, 32, tie=8, windows=5, scale_policy=5,
                fixed_stride=True, transfer=4, fetch=2, bank=True, encoding=1,
            ),
            ExpertRouting(1024, False, 8),
            reduce=TopKReduce(4, 32),
        ),
        Grouped(  # M = 8192
            _prefill_gate(192, 64, 128, 64, 16, read_order=LDS_SHORT),
            GroupedWmma(
                64, 128, 64, 32, 32, tie=8, stripe=256, fixed_stride=True, fetch=2,
                store_policy=2, bank=True, encoding=5,
            ),
            ExpertRouting(512, False, 8),
        ),
    ),
    (2304, 1152, 128, 8): (  # Inkling
        Direct(  # M = 1
            DecodeDot(1, 32, channels=2, packed_peak=True, adjacent=True, encoding=1),
            DecodeDot(2, 16, rescale=2),
        ),
        Direct(  # M = 2
            DecodeDot(
                1, 32, channels=2, packed_peak=True, adjacent=True, encoding=1,
                rescale=2,
            ),
            DecodeDot(
                2, 16, channels=2, packed_peak=True, adjacent=True, encoding=1,
                rescale=3,
            ),
        ),
        Direct(  # M = 4
            DecodeDot(
                1, 32, channels=2, packed_peak=True, adjacent=True, weight_policy=5,
                encoding=1, rescale=2,
            ),
            DecodeDot(2, 16, channels=2, packed_peak=True, adjacent=True, encoding=1),
        ),
        Grouped(  # M = 8
            GroupedWmma(
                64, 64, 128, 16, 16, masked=False, tie=8, fixed_stride=True, fetch=2,
                issue=(0, 4, 1), encoding=2, rescale=3,
            ),
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3,
            ),
            ExpertRouting(512, False, 0),
            encode=Fp8Quant(160),
            reduce=TopKReduce(2, 32, buffer=False),
        ),
        Grouped(  # M = 16
            GroupedWmma(
                64, 64, 128, 16, 16, input_policy=2, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, store_policy=3, encoding=1, rescale=2,
            ),
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            ExpertRouting(512, True, 0),
            encode=Fp8Quant(160),
            reduce=TopKReduce(2, 32, buffer=False),
        ),
        Grouped(  # M = 32
            GroupedWmma(
                64, 64, 128, 16, 16, input_policy=2, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, store_policy=3, encoding=1, rescale=2,
            ),
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, rescale=2,
            ),
            ExpertRouting(512, True, 384),
            encode=Fp8Quant(160),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 64
            GroupedWmma(
                64, 64, 128, 16, 16, input_policy=2, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, stagger=16, store_policy=3, encoding=1, rescale=2,
            ),
            GroupedWmma(
                48, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=3, tail_scale_width=8,
            ),
            ExpertRouting(512, True, 384),
            encode=Fp8Quant(160, read_hint=7),
            reduce=TopKReduce(8, 64, policy=1, mask_oob=True),
        ),
        Grouped(  # M = 128
            GroupedWmma(
                64, 64, 128, 16, 16, fixed_stride=True, grid_2d=True, shift=True,
                stagger=12, store_policy=7, encoding=1, rescale=2,
            ),
            GroupedWmma(
                48, 64, 256, 16, 16, tie=8, sorted_rows=True, gather=True,
                store_policy=7, tail_scale_width=8,
            ),
            ExpertRouting(512, True, 384),
            encode=Fp8Quant(160, read_hint=6, write_hint=7),
            reduce=TopKReduce(8, 64, policy=1, mask_oob=True),
        ),
        Grouped(  # M = 256
            GroupedWmma(
                64, 64, 128, 16, 16, tie=8, scale_policy=5, unroll=2,
                fixed_stride=True, grid_2d=True, gather=True, shift=True,
                cache_scales=True, prefetch=True, store_policy=3, paired_scales=True,
                rescale=3, scalar_offset=1,
            ),
            GroupedWmma(
                32, 64, 256, 16, 16, tie=8, sorted_rows=True, input_policy=2,
                gather=True, store_policy=7, fold=3,
            ),
            ExpertRouting(512, True, 352),
            encode=Fp8Quant(160, read_hint=7, write_hint=8),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 512
            GroupedWmma(
                64, 64, 128, 16, 16, scale_policy=5, fixed_stride=True, grid_2d=True,
                shift=True, trim=1, store_policy=7, encoding=2, rescale=2, visit=13,
                scalar_offset=10,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, tie=8, sorted_rows=True, input_policy=2,
                gather=True, short_store=False, stagger=2, store_policy=7,
                reverse_waves=True,
                encoding=1, fold=2, scalar_offset=10,
            ),
            ExpertRouting(512, True, 8),
            encode=Fp8Quant(160, read_hint=3, write_hint=8),
            reduce=TopKReduce(2, 32, policy=2, uniform_row=True, mask_oob=True),
        ),
        Grouped(  # M = 1024
            _prefill_gate(96, 64, 128, 32, 16, read_order=LDS_AFTER_WAIT),
            _prefill_wmma(96, 128, 128, 32, 32, read_order=LDS_AFTER_WAIT),
            ExpertRouting(512, False, 0),
        ),
        Grouped(  # M = 2048
            _prefill_gate(192, 64, 128, 64, 16, read_order=LDS_SHORT),
            _prefill_wmma(
                192, 128, 128, 64, 32, stripe=128, read_order=LDS_SHORT
            ),
            ExpertRouting(512, True, 8),
        ),
        Grouped(  # M = 4096
            _prefill_gate(128, 64, 64, 64, 16, read_order=LDS_SHORT),
            _prefill_wmma(
                128, 128, 128, 64, 32, stripe=128, read_order=LDS_PAIRED_SHORT
            ),
            ExpertRouting(512, False, 0),
        ),
        Grouped(  # M = 8192
            _prefill_gate(128, 64, 64, 64, 16, read_order=LDS_SHORT),
            GroupedWmma(
                128, 128, 64, 64, 32, tie=8, stripe=256, scale_policy=5,
                fixed_stride=True, transfer=3, fetch=2, bank=True, encoding=5,
            ),
            ExpertRouting(1024, False, 8),
        ),
    ),
    (2816, 704, 128, 8): (  # Gemma4
        Direct(  # M = 1
            DecodeDot(2, 32, packed_peak=True, rescale=4),
            DecodeDot(1, 16, encoding=2, rescale=2),
        ),
        Direct(  # M = 2
            DecodeDot(2, 32, packed_peak=True, rescale=4),
            DecodeDot(1, 16, channels=2, adjacent=True),
        ),
        Direct(  # M = 4
            DecodeDot(2, 32, strip=8, packed_peak=True, rescale=3),
            DecodeDot(1, 16, channels=2, adjacent=True, encoding=3, rescale=1),
        ),
        *repeat(  # M = 8, 16
            Grouped(
                GroupedWmma(
                    64, 64, 128, 16, 16, tie=4, lane_scale=False, input_policy=2,
                    fixed_stride=True, grid_2d=True, gather=True, short_store=False,
                    store_policy=7, encoding=1, rescale=3,
                ),
                GroupedWmma(
                    16, 128, 256, 16, 32, tie=8, sorted_rows=True, gather=True,
                    store_policy=7, rescale=3,
                ),
                ExpertRouting(512, True, 264),
                encode=Fp8Quant(96, shuffle=True),
                reduce=TopKReduce(8, 64, policy=2, uniform_row=True),
            ),
            2,
        ),
        Grouped(  # M = 32
            GroupedWmma(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            GroupedWmma(
                16, 128, 256, 16, 32, tie=8, gather=True, store_policy=7, rescale=3
            ),
            ExpertRouting(512, True, 424),
            encode=Fp8Quant(96, shuffle=True),
            reduce=TopKReduce(4, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 64
            GroupedWmma(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            GroupedWmma(
                16, 128, 256, 16, 32, tie=8, gather=True, store_policy=7, rescale=3
            ),
            ExpertRouting(512, True, 424),
            encode=Fp8Quant(96, shuffle=True, read_hint=3, write_hint=3),
            reduce=TopKReduce(4, 128, policy=2, uniform_row=True, check_full=True),
        ),
        Grouped(  # M = 128
            GroupedWmma(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            GroupedWmma(
                16, 128, 256, 16, 32, tie=8, input_policy=2, gather=True,
                store_policy=3, rescale=3,
            ),
            ExpertRouting(512, True, 264),
            encode=Fp8Quant(96, shuffle=True, read_hint=3, write_hint=4),
            reduce=TopKReduce(4, 32, policy=2, check_full=True),
        ),
        Grouped(  # M = 256
            GroupedWmma(
                32, 64, 128, 16, 16, tie=8, fixed_stride=True, transfer=4, fetch=2,
                store_policy=7, bank=True, encoding=2, rescale=5,
            ),
            GroupedWmma(
                32, 128, 256, 16, 32, tie=8, windows=2, input_policy=6, gather=True,
                store_policy=7, encoding=2, visit=25, fold=1,
            ),
            ExpertRouting(512, True, 8),
            encode=Fp8Quant(96, read_hint=7, write_hint=8),
            reduce=TopKReduce(2, 64, policy=2, mask_oob=True),
        ),
        Grouped(  # M = 512
            GroupedWmma(
                48, 64, 128, 16, 16, tie=8, fixed_stride=True, gather=True, stagger=6,
                store_policy=7, encoding=1, rescale=3,
            ),
            GroupedWmma(
                48, 128, 128, 16, 32, tie=8, sorted_rows=True, windows=2,
                scale_policy=5, fixed_stride=True, grid_2d=True, short_store=False,
                store_policy=7, min_waves=14, encoding=2, fold=3,
            ),
            ExpertRouting(512, True, 296),
            encode=Fp8Quant(96, read_hint=3, write_hint=2),
            reduce=TopKReduce(2, 32, policy=2),
        ),
        Grouped(  # M = 1024
            _prefill_gate(96, 64, 128, 32, 16, read_order=LDS_AFTER_WAIT),
            _prefill_wmma(128, 128, 64, 64, 32, read_order=LDS_SHORT),
            ExpertRouting(512, True, 8),
        ),
        Grouped(  # M = 2048
            _prefill_gate(
                144, 64, 128, 48, 16, split_bands=True, read_order=LDS_PAIRED, trim=0
            ),
            _prefill_wmma(
                128, 128, 64, 64, 32, stripe=128, read_order=LDS_PAIRED_SHORT
            ),
            ExpertRouting(512, True, 0),
        ),
        Grouped(  # M = 4096
            _prefill_gate(128, 64, 128, 64, 16, read_order=LDS_PAIRED_SHORT),
            _prefill_wmma(
                128, 128, 64, 64, 32, stripe=128, read_order=LDS_SHORT
            ),
            ExpertRouting(512, False, 0),
        ),
        Grouped(  # M = 8192
            _prefill_gate(
                128, 64, 64, 64, 16, trim=3, fixed_loop=True, read_order=LDS_SHORT
            ),
            GroupedWmma(
                128, 128, 64, 64, 32, tie=8, lane_scale=False, stripe=256,
                weight_policy=0, unroll=2, double=True, gather=True, short_store=False,
                fetch=2, whole=True, store_policy=6, encoding=6,
            ),
            ExpertRouting(512, False, 0),
        ),
    ),
}
# fmt: on
