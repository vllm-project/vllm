# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import torch

from .common import (
    _stream,
)
from .types import StrixDrafterW4A16Config
from .w4a16_drafter_common import (
    _prepare_bf16_x,
    _run_compiled,
    _strix_extra_smem,
)


def w4a16_drafter_v2(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixDrafterW4A16Config,
    lds_cap_kb: int | None = None,
) -> torch.Tensor:
    """Run the small-row W4A16 drafter kernel."""
    m, k = x.shape
    n = ws.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    x = _prepare_bf16_x(x)
    cfg = config
    if cfg is None:
        raise ValueError(
            f"Unsupported Strix Drafter W4A16 v2 shape: M={m}, N={n}, K={k}"
        )
    eff_cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
    sp = 1 if n > 16384 else 4
    if cfg.tiles_m == 1:
        from .w4a16_drafter_m16 import _get_strix_drafter_w4a16_m16_launcher

        launch, static_lds = _get_strix_drafter_w4a16_m16_launcher(
            k, cfg.waves_n, sp, cfg.w_hint
        )
        ckey = (
            "strix_drafter_w4a16_m16",
            x.device,
            k,
            cfg.waves_n,
            sp,
            cfg.w_hint,
        )
    else:
        from .w4a16_drafter_m32 import _get_strix_drafter_w4a16_m32_launcher

        launch, static_lds = _get_strix_drafter_w4a16_m32_launcher(
            k, cfg.waves_n, sp, cfg.w_hint
        )
        ckey = (
            "strix_drafter_w4a16_m32",
            x.device,
            k,
            cfg.waves_n,
            sp,
            cfg.w_hint,
        )
    extra_smem = _strix_extra_smem(static_lds, eff_cap)
    grid_n = (n // 16 + cfg.waves_n - 1) // cfg.waves_n
    grid_m = (m + cfg.bm - 1) // cfg.bm
    tensors = (
        x.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (m, n, grid_n, grid_m, extra_smem, _stream(x)),
    )
    return y
