# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skinny FP8 GEMM for Muse Spark's decode batches (ROCm gfx950).

`_rocm_C.muse_skinny_gemm` (csrc/muse_spark/skinny_fp8_gemm_rocm.cuh) runs a
per-token x per-channel FP8 GEMM on one workgroup per CU for M of one to two
hundred rows, where the GEMM streams its weight once and the rows of all
workgroups share one L2-resident activation. Its tile and K-split map put the
splits of a tile on one XCD, whose L2 holds their partials.

`TABLE` holds the tuned tile configuration per weight shape and M bucket; other
shapes and row counts keep the layer's own FP8 GEMM.
"""

import functools
from typing import NamedTuple

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.v1.worker.ubatching import dbo_enabled

logger = init_logger(__name__)

XCDS = 8


class Config(NamedTuple):
    """A workgroup multiplies `nt` weight rows by `kt` K bytes, for up to `mb`
    16-row blocks of X; `sx` / `sw` LDS ring slots of 128 K bytes for X / W;
    `wm` x `wn` waves split the M blocks and the N rows."""

    nt: int
    kt: int
    mb: int
    sx: int
    sw: int
    wm: int
    wn: int


# [N, K] FP8 weight -> ((min M, max M, config), ...), tuned on MI355X.
TABLE: dict[tuple[int, int], tuple[tuple[int, int, Config], ...]] = {
    # MoE pooler
    (4096, 8192): (
        (65, 96, Config(64, 2048, 6, 4, 6, 2, 2)),
        (97, 128, Config(64, 2048, 8, 4, 5, 4, 2)),
        (129, 192, Config(64, 2048, 12, 4, 5, 4, 2)),
    ),
    # MoE unpooler
    (8192, 4096): (
        (65, 96, Config(64, 2048, 6, 4, 6, 2, 2)),
        (97, 128, Config(64, 2048, 8, 4, 5, 4, 2)),
        (129, 192, Config(32, 4096, 12, 5, 6, 4, 1)),
    ),
}


@functools.cache
def xcd_local_splits(device: int) -> bool:
    """Whether workgroups g and g + 8 of a launch run on the same XCD of
    `device`, which the split-K hand-offs of the skinny GEMMs (this one and
    `qkvg_gemm`) need: their partials meet in one XCD's L2. Probed once (a launch
    and a sync), so make the first call before any CUDA graph capture."""
    if not hasattr(torch.ops._rocm_C, "muse_xcc_ids"):
        return False
    ids = torch.empty(32 * XCDS, dtype=torch.int32, device=f"cuda:{device}")
    ops.muse_xcc_ids(ids)
    ids = ids.view(-1, XCDS).cpu()
    ok = bool((ids >= 0).all() and (ids == ids[0]).all())
    if not ok:
        logger.warning(
            "Muse Spark skinny FP8 GEMMs off: workgroups are not placed on XCDs "
            "round robin on device %d.",
            device,
        )
    return ok


def device_index(t: torch.Tensor) -> int:
    index = t.device.index
    return torch.accelerator.current_device_index() if index is None else index


def config(weight: torch.Tensor, m: int) -> Config | None:
    """The tile configuration for `m` rows of the `[N, K]` FP8 `weight`; None:
    not covered."""
    rows = TABLE.get(tuple(weight.shape), ())
    # Off under micro-batching, as `qkvg_gemm`: the micro-batches' calls would
    # share the workspace's tickets.
    if not rows or dbo_enabled() or not xcd_local_splits(device_index(weight)):
        return None
    for lo, hi, cfg in rows:
        if lo <= m <= hi:
            return cfg
    return None


def _workspace_bytes(n: int, k: int, cfg: Config) -> int:
    splits, tiles = k // cfg.kt, n // cfg.nt
    # MAX_TILES ticket lines of 128 bytes, then the partials.
    return 0 if splits == 1 else 256 * 128 + tiles * splits * cfg.mb * cfg.nt * 32


@functools.cache
def _workspace(device: torch.device) -> torch.Tensor:
    """Split-K tickets and partials, shared by every call on `device`: the calls
    run one at a time on one stream, and each leaves the tickets zeroed."""
    size = max(
        _workspace_bytes(n, k, cfg)
        for (n, k), rows in TABLE.items()
        for _, _, cfg in rows
    )
    return torch.zeros(size // 4, dtype=torch.int32, device=device)


def gemm(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    cfg: Config,
) -> torch.Tensor:
    """`(x * x_scale) @ (weight * weight_scale)^T` in bf16 for per-token FP8 rows
    `x` `[M, K]` and the per-channel FP8 `weight` `[N, K]`."""
    logger.info_once(
        "Muse Spark skinny FP8 GEMM active for the [%d, %d] weight.",
        *weight.shape,
        scope="local",
    )
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    ops.muse_skinny_gemm(
        out,
        x,
        x_scale.view(-1),
        weight,
        weight_scale.view(-1),
        _workspace(x.device),
        list(cfg),
    )
    return out


def prefetch_tiles(
    weight: torch.Tensor, m: int
) -> tuple[int, int, int, int, int] | None:
    """How the GEMM of `m` rows reads `weight`, for the fused all-reduce's L2
    prefetch: `(tile_rows, splits, n_tiles, workgroups, xcd_major)` (see
    `L2Prefetch` in csrc/muse_spark/fused_allreduce_rocm.h); None: the skinny
    GEMM does not run it."""
    cfg = config(weight, m)
    if cfg is None:
        return None
    n, k = weight.shape
    splits, n_tiles = k // cfg.kt, n // cfg.nt
    return cfg.nt, splits, n_tiles, splits * n_tiles, 1
