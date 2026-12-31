# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import flydsl.expr as fx
import torch

from .types import Iu8KSplitConfig, PrefillWeightLdsConfig
from .w4a8_iu8_common import (
    GROUP,
    _run_compiled,
    _stream,
    _strix_seg_parts,
)


def _effective_split_k(cfg: Iu8KSplitConfig, k: int, seg_parts: int) -> int:
    """Resolve effective split_k preserving zero-spill / <=48 KiB LDS invariants."""
    if seg_parts != 4 or (k // GROUP) < 4:
        return 1
    if cfg.split_k > 1:
        return cfg.split_k
    cells = cfg.tiles_m * cfg.tiles_n * 8
    if cells < 64:
        return 1
    waves = cfg.waves_m * cfg.waves_n
    base_lds = 2 * cfg.bm * cfg.k_stage
    tot_lds = waves * cells * 128
    if base_lds + tot_lds > 48 * 1024:
        return 4
    return 1


def iu8_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: Iu8KSplitConfig | PrefillWeightLdsConfig,
) -> torch.Tensor:
    m, k = qx.shape
    n = ws.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=qx.device)
    cfg = config
    # Large prefill uses one FP32 chain, including narrow output projections.
    if isinstance(cfg, Iu8KSplitConfig):
        sp = 1 if cfg.single_segment else _strix_seg_parts(n)
        sk = _effective_split_k(cfg, k, sp)
        from .w4a8_iu8_ks import _get_iu8_ks_w4a8_launcher

        launch, _ = _get_iu8_ks_w4a8_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            sk,
            cfg.group_n,
            sp,
            cfg.w_hint,
            w_depth=cfg.w_depth,
        )
    else:
        from .w4a8_tiled_prefill_wlds import _get_prefill_w4a8_wlds_launcher

        sp = sk = 1
        launch, _ = _get_prefill_w4a8_wlds_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            sp,
            cfg.w_hint,
        )

    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    ckey = ("iu8_w4a8", qx.device, k, cfg, sk, sp)
    out = (
        torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
        if sk == 1
        else torch.empty((4, m, n), dtype=torch.float32, device=qx.device)
    )
    _run_compiled(
        ckey,
        launch,
        (qx, xs, sx, qw, ws, off, out),
        (
            fx.Int32(m),
            fx.Int32(n),
            fx.Int32(blocks_m),
            fx.Int32(blocks_n),
            fx.Int32(blocks_m * blocks_n),
            fx.Int32(0),
            _stream(qx),
        ),
    )
    if sk == 1:
        return out

    from .w4a8_iu8_reduce import strix_midm_iu8_sk4_reduce

    return strix_midm_iu8_sk4_reduce(out, xs)
