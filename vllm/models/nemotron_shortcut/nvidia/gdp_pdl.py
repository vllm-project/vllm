# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill launch overlap.

A served mixed step runs each GDP layer's prefill branch eagerly between two
piecewise CUDA graphs. An eager launch that is not a programmatic dependent
launch (PDL) leaves about 2 us of GPU idle before its kernel even when the host
is milliseconds ahead; the conv and chunked prefill kernels, which launch with
PDL, start back to back. Where the platform supports PDL, the branch's other
launches become PDL launches too:

* the split-norm, gates and split gather / scatter kernels launch with PDL
  (`griddepcontrol.wait` first; the rest of each kernel is unchanged);
* the initial-state gather and zero fill (`ssm_state[idx]` + `masked_fill_`:
  an index conversion, a gather and a fill) is one PDL copy kernel;
* each final-state scatter (`ssm_state[idx] = s`: an index conversion and an
  `index_put_`) and the split's phase-2 initial-state gather are one PDL copy
  kernel each;
* the checkpoint export of a series prefill (gdp_series.py) reads the states
  out of the series through the exporter's `recurrent_rows` instead of an
  `index_select` copy.

The copies move the same 4-byte words, and a PDL launch only lets a kernel
start while its predecessor drains: every kernel waits on
`griddepcontrol.wait` before it touches memory. Bit-identical.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _rows_gather_kernel(
        src,
        idx,
        keep,
        dst,
        s_src,
        n_src,
        ROW: tl.constexpr,
        BLOCK: tl.constexpr,
        MASKED: tl.constexpr,
    ):
        # dst[i] = src[idx[i]] (rows where keep[i] is False: zeros), as words.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        i = tl.program_id(1).to(tl.int64)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < ROW
        j = tl.load(idx + i).to(tl.int64)
        j = tl.where(j < 0, j + n_src, j)
        if MASKED:  # noqa: SIM108 (a constexpr branch)
            m_src = m & tl.load(keep + i).to(tl.int1)
        else:
            m_src = m
        v = tl.load(src + j * s_src + offs, mask=m_src, other=0)
        tl.store(dst + i * ROW + offs, v, mask=m)

    @triton.jit
    def _rows_scatter_kernel(
        dst,
        idx,
        src,
        s_dst,
        s_src,
        n_dst,
        ROW: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # dst[idx[i]] = src[i], as words.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        i = tl.program_id(1).to(tl.int64)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < ROW
        j = tl.load(idx + i).to(tl.int64)
        j = tl.where(j < 0, j + n_dst, j)
        v = tl.load(src + i * s_src + offs, mask=m)
        tl.store(dst + j * s_dst + offs, v, mask=m)

    HAVE_KERNELS = True
except Exception:  # noqa: BLE001
    HAVE_KERNELS = False

_SUPPORTED: list = [None]


def supported() -> bool:
    """PDL launches are available (Hopper or newer) and the kernels build."""
    if _SUPPORTED[0] is None:
        ok = HAVE_KERNELS
        try:
            from vllm.platforms import current_platform

            ok = ok and bool(current_platform.is_arch_support_pdl())
            if ok:
                # A Triton without griddepcontrol fails to build the kernels,
                # before anything is launched.
                rows = torch.zeros((1, 4), dtype=torch.float32, device="cuda")
                index = torch.zeros(1, dtype=torch.int32, device="cuda")
                ok = scatter_rows(rows, index, gather_rows(rows, index))
        except Exception as e:  # noqa: BLE001
            logger.warning("GDP prefill PDL launches unavailable: %r", e)
            ok = False
        _SUPPORTED[0] = ok
        logger.info(
            "GDP prefill PDL launches: %s", "available" if ok else "unavailable"
        )
    return _SUPPORTED[0]


def _dense_rows(t: torch.Tensor) -> bool:
    return (
        t.dim() >= 2
        and t.element_size() == 4
        and t.size(0) > 0
        and t.stride(-1) == 1
        and t[0].is_contiguous()
    )


def _index_ok(idx: torch.Tensor, n: int) -> bool:
    return (
        idx.dim() == 1
        and idx.numel() == n
        and idx.dtype in (torch.int32, torch.int64)
        and idx.is_contiguous()
    )


def _block(row: int) -> tuple[int, int]:
    block = min(1024, triton.next_power_of_2(row))
    return block, triton.cdiv(row, block)


def _words(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32)


def gather_rows(
    src: torch.Tensor, idx: torch.Tensor, keep: torch.Tensor | None = None
) -> torch.Tensor | None:
    """`src[idx]` as a new contiguous tensor, with the rows where `keep` is
    False zeroed (`keep` None: none), in one PDL launch; None (nothing
    launched) when the operands do not qualify."""
    n = idx.numel() if idx.dim() == 1 else 0
    if not (
        HAVE_KERNELS
        and n > 0
        and _dense_rows(src)
        and _index_ok(idx, n)
        and idx.device == src.device
        and (
            keep is None
            or (
                keep.dtype == torch.bool
                and keep.dim() == 1
                and keep.numel() == n
                and keep.is_contiguous()
            )
        )
    ):
        return None
    out = torch.empty((n, *src.shape[1:]), dtype=src.dtype, device=src.device)
    row = out[0].numel()
    block, nblk = _block(row)
    _rows_gather_kernel[(nblk, n)](
        _words(src),
        idx,
        idx if keep is None else keep,
        _words(out),
        src.stride(0),
        src.size(0),
        ROW=row,
        BLOCK=block,
        MASKED=keep is not None,
        num_warps=4,
        launch_pdl=True,
    )
    return out


def scatter_rows(dst: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> bool:
    """`dst[idx] = src` (same dtype and row shape; `idx` rows unique) in one
    PDL launch; False (nothing launched) when the operands do not qualify."""
    n = src.size(0) if src.dim() >= 2 else 0
    if not (
        HAVE_KERNELS
        and n > 0
        and src.dtype == dst.dtype
        and src.shape[1:] == dst.shape[1:]
        and _dense_rows(src)
        and _dense_rows(dst)
        and _index_ok(idx, n)
        and idx.device == dst.device == src.device
    ):
        return False
    row = src[0].numel()
    block, nblk = _block(row)
    _rows_scatter_kernel[(nblk, n)](
        _words(dst),
        idx,
        _words(src),
        dst.stride(0),
        src.stride(0),
        dst.size(0),
        ROW=row,
        BLOCK=block,
        num_warps=4,
        launch_pdl=True,
    )
    return True
