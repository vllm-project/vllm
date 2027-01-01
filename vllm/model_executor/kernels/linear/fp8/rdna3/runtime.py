# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile each static weight shape and schedule with a dynamic token axis."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .config_selector import PANEL_ROWS, Tile
from .kernel import launch


def compile_tile(n: int, k: int, scale_count: int, tile: Tile):
    """Build a callable with meta tensors so warmup never launches a GEMM."""
    p = PANEL_ROWS[n, k]
    with torch.device("meta"):
        x = torch.empty(tile.block_m, k, dtype=torch.bfloat16)
        w = torch.empty(n // p, k // 32, p, 32, dtype=torch.uint8)
        scales = torch.empty(scale_count, dtype=torch.float32)
        out = torch.empty(tile.block_m, n, dtype=torch.bfloat16)

    a, b, s, c = (
        flyc.from_torch_tensor(t, use_32bit_stride=True) for t in (x, w, scales, out)
    )
    a.mark_shape_dynamic(0)
    c.mark_shape_dynamic(0)
    return flyc.compile(
        launch,
        a,
        b,
        s,
        c,
        fx.Stream(None),
        BLOCK_M=tile.block_m,
        BLOCK_N=tile.block_n,
        STAGE_K=tile.stage_k,
        RIGHT_CACHE_MODIFIER=tile.weight_cache,
        K_UNROLL=tile.unroll,
        ACCUMULATION_K=tile.accumulation_k,
        WAVES_M=tile.waves_m,
        WAVES_N=tile.waves_n,
        OPERAND_PATH=tile.operand_path,
        PREFETCH=tile.prefetch,
        SPLIT_K=tile.split,
        GROUP_M=tile.group,
        LDS_BUFFER_STAGES=tile.stages,
        LDS_MODE=tile.mode,
        OVERLAP=tile.overlap,
        DECODE_ORDER=tile.order,
        STAGGER_K=tile.stage_k if tile.stagger else 0,
        EDGE_START=tile.edge[0],
        EDGE_M=tile.edge[1],
        EDGE_N=tile.edge[2],
    )
