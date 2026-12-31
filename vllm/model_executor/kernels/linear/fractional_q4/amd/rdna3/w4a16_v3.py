# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import torch

from .types import DrafterW4A16V3Config
from .w4a16_v3_common import (
    _prepare_bf16_x,
    _seg_parts_for_n,
    _strix_extra_smem,
)


def w4a16_drafter_v3(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_strix: bool = False,
    config: DrafterW4A16V3Config,
) -> torch.Tensor:
    """Run Native FlyDSL 0.5.5 Ultra-BW W4A16 Drafter v3 (`M = 1..128+`)."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out

    cfg = config
    assert cfg is not None, f"Unsupported W4A16 shape (m={m}, n={n}, k={k})"

    seg_parts = _seg_parts_for_n(n)
    x_flat = _prepare_bf16_x(x)
    qw_u32 = qw.view(-1).view(torch.int32)
    ws_u32 = ws.view(-1).view(torch.int32)
    of_u32 = off.view(-1).view(torch.int32)
    y_flat = out.view(-1)
    stream = torch.cuda.current_stream()

    if cfg.family == "m16":
        from .w4a16_v3_m16 import _build_m16

        runner, static_lds = _build_m16(
            x.device,
            k,
            cfg.waves_n,
            seg_parts,
            cfg.depth,
            cfg.w_hint,
        )
    elif cfg.family == "m32":
        from .w4a16_v3_m32 import _build_m32

        runner, static_lds = _build_m32(
            x.device,
            k,
            cfg.waves_n,
            seg_parts,
            cfg.w_hint,
        )
    elif cfg.family == "midm":
        from .w4a16_v3_midm import _build_midm

        runner, static_lds = _build_midm(
            x.device,
            k,
            cfg.tm,
            cfg.tn,
            cfg.waves_m,
            cfg.waves_n,
            seg_parts,
            cfg.w_hint,
        )
    else:
        raise ValueError(f"Unknown DrafterW4A16V3Config family: {cfg.family!r}")

    extra_smem = _strix_extra_smem(static_lds, cfg.lds_cap_kb) if is_strix else 0
    grid_n = (n + cfg.bn - 1) // cfg.bn
    grid_m = (m + cfg.bm - 1) // cfg.bm

    runner(
        x_flat,
        qw_u32,
        ws_u32,
        of_u32,
        y_flat,
        m,
        n,
        grid_n,
        grid_m,
        extra_smem,
        stream,
    )
    return out
