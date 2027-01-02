# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: E501
"""Host wrapper of the routed MoE GEMM2 + tail + k5 one-shot all-reduce + residual + RMSNorm + MXFP8 launch
(`kernels/moe_tail_ar_gfx1250.py`): what production runs as the grouped GEMM2 launch followed by
`CustomAllreduce.k5_fused_ar_rms_tail(..., gemma_norm=True, fp8_out=True)`, with the same bits.

Call (every rank of the TP group, same order and shapes: it is a collective):
    g2 = Gemm2Call(...)                       # the operands production passes to its GEMM2 launch
    out, res_out, scale = flydsl_moe_tail_ar(g2, topk_ids, topids_to_rows, gather_w, addend, addend_scale,
                                             residual, norm.weight, eps, inbox, ctr, slot, rank)
`inbox` / `ctr` / `slot` / `rank`: production's k5 context (`ca_comm._k5_ctx` words: the four ranks'
inbox addresses as this process maps them, the counter address, `max_rows * 768`, the rank).
"""

from __future__ import annotations

import dataclasses

import torch
from aiter.ops.flydsl.kernels.tensor_shim import (
    _preload_compiled,
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)

from . import moe_tail_ar_layout as LY

# Ported from ROCm/ATOM atom/models/minimax_m3/mono/gfx1250/moe_tail_ar.py (branch
# xiaobingsuper/m31-c4-gfx1250-opt, d62f6646b). vLLM calls `flydsl_moe_tail_ar` directly (`routed.py`); ATOM's
# deferred-tail wiring (keep_gemm2 / fused_tail / register_deferred_tail_launch, which need
# aiter.ops.flydsl.moe_deferred_tail) and its diagnostics are left out.

ROWS = 8
MAXIT = 20_000_000  # k5's own bound
# GEMM2 tile inside the launch: 16 x 512 x 256 on 8 waves (the receiver's 256 threads), 2 ring buffers
TILE_N, N_WARP, TILE_K, NUM_BUFFERS, WAVES_PER_TENSOR_TDM = 512, 8, 256, 2, 2
PROBE = 16
_SYNCED: set = set()
_STATE = {"c_stores": 0}
# Shared down inside the launch (optional, unused by vLLM's wiring, which keeps the shared expert in the
# MoE-front launch): (h E4M3 [8, 768], hs E8M0 [8, 24], down weight, its scales) -> its table.
_SD: dict = {}  # (device, h, hs, dw, ds addresses) -> (table int64 [5], shared-output buffer bf16 [8, 6144], armed 0xffff)


def _sd_key(h, hs, dw, ds):
    return (h.device.index, h.data_ptr(), hs.data_ptr(), dw.data_ptr(), ds.data_ptr())


def shared_down_table(h, hs, dw, ds):
    """The shared-down table of one layer and its shared-output buffer (armed once, outside any capture)."""
    key = _sd_key(h, hs, dw, ds)
    t = _SD.get(key)
    if t is None:
        assert (
            h.dtype == torch.uint8
            and tuple(h.shape) == (ROWS, 768)
            and h.is_contiguous()
        )
        assert (
            hs.dtype == torch.uint8
            and tuple(hs.shape) == (ROWS, 24)
            and hs.is_contiguous()
        )
        assert dw.numel() == LY.HIDDEN * 768 and ds.numel() == LY.HIDDEN * 24
        sf = torch.empty((ROWS, LY.HIDDEN), dtype=torch.bfloat16, device=h.device)
        sf.view(torch.int16).fill_(-1)
        tab = torch.tensor(
            [h.data_ptr(), hs.data_ptr(), dw.data_ptr(), ds.data_ptr(), sf.data_ptr()],
            dtype=torch.int64,
            device=h.device,
        )
        t = _SD[key] = (tab, sf)
    return t


@dataclasses.dataclass
class Gemm2Call:
    """The routed GEMM2's operands, as `flydsl_grouped_gemm_a8w4_masked` takes them."""

    out: (
        torch.Tensor
    )  # bf16 [1, contiguous_m, N] grouped output (not written: the launch has its own)
    a: torch.Tensor  # MXFP4 activations (GEMM1's output)
    w: torch.Tensor  # uint8 view of the preshuffled MXFP4 weights
    a_scales: torch.Tensor
    w_scales: torch.Tensor  # int32 view
    m_tile_map: torch.Tensor  # psum
    n_experts: int
    contiguous_m: int
    N: int
    K: int
    a_is_fp4: int = 1
    a_preshuffled: int = 0
    tdm_b_th: int = 0
    lds_soa_load_interleave: int = 0
    rolled_drain: int = 0


def supported(g2: Gemm2Call, tokens: int, has_addend: bool) -> str | None:
    """None when the launch can take this call, else why not (shapes and dtypes only)."""
    if tokens != ROWS:
        return f"{tokens} rows"
    if g2.N != LY.HIDDEN or g2.K % 128:
        return f"N {g2.N} K {g2.K}"
    if (
        g2.contiguous_m != LY.MAX_M_TILES * LY.TILE_M
        or g2.out.numel() != g2.contiguous_m * g2.N
    ):
        return f"grouped rows {g2.contiguous_m}"
    if g2.out.dtype != torch.bfloat16:
        return "grouped output dtype"
    if not 0 < g2.n_experts <= 4096:
        return f"{g2.n_experts} experts"
    return None


_G: dict = {}


def _scratch_key(device, rows: int):
    return (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index(),
        rows,
    )


def grouped_scratch(device, rows: int = LY.MAX_M_TILES * LY.TILE_M) -> torch.Tensor:
    """The launch's own scratch, one a device: the grouped GEMM2 output bf16 [rows, 6144] followed by this rank's
    gathered rows [ROWS, 6144]; armed 0xffff once here (not inside a graph capture: the warm-up call makes it),
    re-armed by every launch for the packs it read."""
    key = _scratch_key(device, rows)
    g = _G.get(key)
    if g is None:
        g = torch.empty((rows + ROWS, LY.HIDDEN), dtype=torch.bfloat16, device=device)
        g.view(torch.int16).fill_(-1)
        _G[key] = g
    return g


def flydsl_moe_tail_ar(
    g2: Gemm2Call,
    topk_ids: torch.Tensor,  # int32 [8, 4]
    topids_to_rows: torch.Tensor,  # int32 [8, 4]
    gather_w: torch.Tensor,  # fp32 [8, 4]
    addend: torch.Tensor | None,  # bf16 [8, N]
    addend_scale: float,
    res: torch.Tensor,  # bf16 [8, N]
    norm_w: torch.Tensor,  # bf16 [N] (Gemma: the kernel adds 1)
    eps: float,
    inbox: list[int],
    ctr: int,
    slot: int,
    rank: int,
    *,
    maxit: int = MAXIT,
    max_rows: int = 256,
    out: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    res_out: torch.Tensor | None = None,
    timeline: torch.Tensor | None = None,
    stream=None,
    tile_n: int | None = None,
    num_buffers: int | None = None,
    waves_per_tensor_tdm: int | None = None,
    probe: int | None = None,
    grouped: torch.Tensor | None = None,
    fp8_out: bool = True,
    sync: bool = True,
    shared_down=None,
):
    """Returns (out E4M3 [8, N], res_out bf16 [8, N], scale E8M0 [8, N / 32]), or with `fp8_out` False (out bf16
    [8, N], res_out): what `k5_fused_ar_rms_tail(..., gemma_norm=True, fp8_out=...)` returns after production's
    GEMM2 launch."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.utility.dtypes import fp8, fp8_e8m0

    from .kernels.moe_tail_ar import flagged_c_stores, launch_moe_tail_ar

    tokens, n = res.shape
    why = supported(g2, tokens, addend is not None)
    assert why is None, f"moe_tail_ar: {why}"
    assert len(inbox) == 4 and slot == max_rows * LY.ROW_PACKS and tokens <= max_rows
    for t_, dt, shp in ((topk_ids, torch.int32, (tokens, 4)), (topids_to_rows, torch.int32, (tokens, 4)),
                        (gather_w, torch.float32, (tokens, 4))):  # fmt: skip
        assert (
            t_.dtype == dt
            and tuple(t_.shape) == shp
            and t_.is_contiguous()
            and t_.data_ptr() % 16 == 0
        )
    assert (
        res.dtype == torch.bfloat16 and res.is_contiguous() and res.data_ptr() % 16 == 0
    )
    assert (
        norm_w.dtype == torch.bfloat16
        and norm_w.numel() == n
        and norm_w.data_ptr() % 16 == 0
    )
    if addend is not None:
        assert (
            addend.dtype == torch.bfloat16
            and addend.shape == res.shape
            and addend.is_contiguous()
        )
        assert addend.data_ptr() % 16 == 0
    dev = res.device
    if grouped is None:
        grouped = grouped_scratch(dev, g2.contiguous_m)
    assert grouped.dtype == torch.bfloat16 and tuple(grouped.shape) == (
        g2.contiguous_m + tokens,
        n,
    )
    assert grouped.is_contiguous() and grouped.data_ptr() % 16 == 0
    if out is None:
        out = torch.empty(
            (tokens, n), dtype=fp8 if fp8_out else torch.bfloat16, device=dev
        )
    if out_scale is None and fp8_out:
        out_scale = torch.empty((tokens, n // 32), dtype=fp8_e8m0, device=dev)
    if res_out is None:
        res_out = torch.empty((tokens, n), dtype=torch.bfloat16, device=dev)
    if stream is None:
        stream = current_stream_arg()
    has_add = int(addend is not None)
    has_scale = int(has_add and float(addend_scale) != 1.0)
    tl = 0 if timeline is None else 1
    spec = (
        g2.K, TILE_N if tile_n is None else tile_n, TILE_K, N_WARP, NUM_BUFFERS if num_buffers is None else num_buffers,
        int(g2.a_is_fp4), int(g2.n_experts),
        WAVES_PER_TENSOR_TDM if waves_per_tensor_tdm is None else waves_per_tensor_tdm, int(g2.tdm_b_th),
        int(g2.lds_soa_load_interleave), int(g2.rolled_drain), int(g2.a_preshuffled), tokens, has_add, has_scale,
        max_rows, PROBE if probe is None else probe, int(bool(fp8_out)), tl, int(shared_down is not None),
    )  # fmt: skip
    sdt = None
    if shared_down is not None:
        assert addend is not None and timeline is None
        sdt = shared_down_table(*shared_down)[0]
    ctr_ptr = flyc.from_c_void_p(fx.Int32, int(ctr))
    args = (
        ptr_arg(grouped, fx.BFloat16), ptr_arg(g2.a), ptr_arg(g2.w), ptr_arg(g2.a_scales, fx.Int32),
        ptr_arg(g2.w_scales, fx.Int32), ptr_arg(g2.m_tile_map),
        ptr_arg(topk_ids, fx.Int32), ptr_arg(topids_to_rows, fx.Int32), ptr_arg(gather_w, fx.Float32),
        ptr_arg(addend if addend is not None else res, fx.BFloat16),
        ptr_arg(res, fx.BFloat16), ptr_arg(norm_w, fx.BFloat16), ptr_arg(out), ptr_arg(out_scale if fp8_out else out),
        ptr_arg(res_out, fx.BFloat16), ctr_ptr,
        ptr_arg(timeline, fx.Int32) if timeline is not None else ctr_ptr,
        int(inbox[0]), int(inbox[1]), int(inbox[2]), int(inbox[3]),
        int(g2.contiguous_m), int(slot), int(rank), int(maxit),
        float(addend_scale) if has_scale else 1.0, float(eps),
        stream,
        *spec,
        ptr_arg(sdt if sdt is not None else res, fx.Int64),
    )  # fmt: skip
    key = ("moe_tail_ar", dev.index) + spec
    if key not in _SYNCED:
        # first launch of this build: compile without launching, then barrier the TP group, so the peers' bounded
        # all-reduce polls never wait out a slower rank's JIT compile (no barrier inside a graph capture)
        before = _STATE["c_stores"]
        with flagged_c_stores(_STATE):
            _preload_compiled(launch_moe_tail_ar, *args)
            if (
                sync
                and torch.distributed.is_initialized()
                and not torch.cuda.is_current_stream_capturing()
            ):
                torch.distributed.barrier()
            _run_compiled(launch_moe_tail_ar, *args, specialization_key=key)
        _STATE.setdefault("traced", {})[key] = _STATE["c_stores"] - before
        _SYNCED.add(key)
    else:
        _run_compiled(launch_moe_tail_ar, *args, specialization_key=key)
    return (out, res_out, out_scale) if fp8_out else (out, res_out)
