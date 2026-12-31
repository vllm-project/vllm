# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import torch

from ..common import _stream
from ..types import BurstW4A16Config
from .burst_ops import (
    _prepare_bf16_x,
    _run_compiled,
    _strix_extra_smem,
)


def launch_burst(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: BurstW4A16Config,
) -> torch.Tensor:
    """Run the small-row W4A16 drafter kernel."""
    m, k = x.shape
    n = ws.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    x = _prepare_bf16_x(x)
    if config.tiles_m == 1:
        from .burst_m16 import _build_burst_m16 as build
    else:
        from .burst_m32 import _build_burst_m32 as build

    segments = 1 if n > 16384 else 4
    launch, static_lds = build(k, config.waves_n, segments, config.w_hint)
    ckey = (build, x.device, k, config.waves_n, segments, config.w_hint)
    extra_smem = _strix_extra_smem(static_lds, config.lds_cap_kb)
    grid_n = (n // 16 + config.waves_n - 1) // config.waves_n
    grid_m = (m + config.bm - 1) // config.bm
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
