# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's FP8 qkv(+o-gate) GEMM with the QK-norm / RoPE / KV insert in its
epilogue, for decode batches on ROCm gfx950.

`_rocm_C.muse_qkvg_gemm` (csrc/muse_spark/qkvg_gemm_rocm.cuh) gives the result
of the layer's per-token FP8 GEMM followed by
`fused_muse_spark_qknorm_rope_kv_insert` in one launch, on a skinny FP8 GEMM
main loop (csrc/muse_spark/skinny_fp8_gemm_rocm.cuh): one 64-row head per tile,
K split over exactly one workgroup per CU, and the last split of a head runs the
epilogue. It covers FP8 KV caches and full-width RoPE (or none); `TABLE` holds
the tuned tile configuration per weight shape and M bucket, and other shapes and
row counts keep the unfused path.
"""

import functools
from typing import NamedTuple

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.models.muse_spark.amd import fp8_dense
from vllm.platforms import current_platform

logger = init_logger(__name__)

HEAD_DIM = 64
XCDS = 8
_FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")


@functools.cache
def xcd_local_splits(device: int) -> bool:
    """Whether workgroups g and g + 8 of a launch run on the same XCD of
    `device`, which the split-K hand-offs of this kernel need (their partials
    meet in one XCD's L2). Probed once (a launch and a sync)."""
    ids = torch.empty(32 * XCDS, dtype=torch.int32, device=f"cuda:{device}")
    ops.muse_xcc_ids(ids)
    ids = ids.view(-1, XCDS).cpu()
    ok = bool((ids >= 0).all() and (ids == ids[0]).all())
    if not ok:
        logger.warning(
            "Muse Spark fused qkv GEMM off: workgroups are not placed on XCDs "
            "round robin on device %d.",
            device,
        )
    return ok


def available(micro_batched: bool) -> bool:
    """Whether the kernel can serve this process's qkv layers; probes the
    workgroup placement, so call it before any CUDA graph capture. Off under
    micro-batching: concurrent calls would share the workspace's tickets."""
    if micro_batched:
        logger.info_once(
            "Muse Spark fused qkv GEMM off: micro-batches would share its workspace."
        )
        return False
    return (
        current_platform.is_rocm()
        and hasattr(torch.ops._rocm_C, "muse_qkvg_gemm")
        and xcd_local_splits(torch.accelerator.current_device_index())
    )


class Config(NamedTuple):
    """Up to `mb` 16-row blocks of X; `sx` / `sw` LDS ring slots of 128 K bytes
    for X / W; `wm` x `wn` waves split the M blocks and the head's 64 rows."""

    mb: int
    sx: int
    sw: int
    wm: int
    wn: int


# [N, K] FP8 weight -> ((min M, max M, config), ...), tuned on MI355X.
TABLE: dict[tuple[int, int], tuple[tuple[int, int, Config], ...]] = {
    # TP4 qkv + o-gate
    (4608, 8192): (
        (1, 16, Config(1, 6, 8, 1, 2)),
        (17, 32, Config(2, 6, 8, 2, 2)),
        (33, 64, Config(4, 6, 8, 2, 2)),
        (65, 96, Config(6, 6, 8, 2, 2)),
        (97, 128, Config(8, 4, 5, 4, 2)),
    ),
    # TP8 qkv + o-gate
    (2304, 8192): (
        (1, 16, Config(1, 6, 8, 1, 2)),
        (17, 32, Config(2, 6, 8, 2, 2)),
        (33, 64, Config(4, 6, 8, 4, 2)),
    ),
}


def config(weight: torch.Tensor, m: int) -> Config | None:
    for lo, hi, cfg in TABLE.get(tuple(weight.shape), ()):
        if lo <= m <= hi:
            return cfg
    return None


def split_plan(n: int, k: int) -> tuple[int, int]:
    """`(most K stages of a split, most splits of a head)` for an `[N, K]`
    weight (see `split_plan` in csrc/muse_spark/qkvg_gemm_rocm.cu)."""
    heads, stages = n // HEAD_DIM, k // 128
    min_splits = 32 // -(-heads // 8)
    return -(-stages // min_splits), -(-32 // (heads // 8))


@functools.cache
def _workspace(device: torch.device) -> torch.Tensor:
    """Tickets and FP32 partials, shared by every call on `device`: the calls
    run one at a time on one stream, and each leaves the tickets zeroed."""
    size = 0
    for (n, k), rows in TABLE.items():
        heads, (_, skmax) = n // HEAD_DIM, split_plan(n, k)
        for _, _, cfg in rows:
            size = max(size, heads * skmax * cfg.mb * 4 * 1024)
    # 256 ticket lines of 128 bytes (MAX_TILES), then the partials.
    return torch.zeros((256 * 128 + size) // 4, dtype=torch.int32, device=device)


def qkvg_norm_rope_kv(
    xq: torch.Tensor,
    xs: torch.Tensor,
    qkv_proj: torch.nn.Module,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    layer_name: str,
    num_heads: int,
    num_kv_heads: int,
    eps: float,
) -> torch.Tensor | None:
    """The `[q | k | v | o_gate]` rows of `qkv_proj` on per-token FP8 rows `xq`
    and scales `xs`, Q and K normed and rotated, K and V written to the layer's
    KV cache, as `qkv_proj` then `fused_muse_spark_qknorm_rope_kv_insert`; None
    where the caller keeps that unfused path. Only for layers `available`
    allows."""
    weight = fp8_dense.triton_gemm_weight(qkv_proj)
    if weight is None or weight.shape[0] < (num_heads + 2 * num_kv_heads) * HEAD_DIM:
        return None
    cfg = config(weight, xq.shape[0])
    if cfg is None:
        return None
    _, attn_layer, kv_cache, slot_mapping = get_attention_context(layer_name)
    if (
        slot_mapping is None
        or kv_cache.numel() == 0
        or attn_layer.kv_cache_dtype not in _FP8_KV_CACHE_DTYPES
        # [blocks, num_kv_heads, block_size, K | V]
        or kv_cache.dim() != 4
        or kv_cache.size(1) != num_kv_heads
        or kv_cache.size(3) != 2 * HEAD_DIM
        or kv_cache.stride(3) != 1
    ):
        return None
    if cos_sin_cache is not None and (
        cos_sin_cache.dtype != torch.float32 or cos_sin_cache.shape[1] != HEAD_DIM
    ):
        return None
    logger.info_once(
        "Muse Spark qkv GEMM with the QK-norm / RoPE / KV-insert epilogue active.",
        scope="local",
    )
    return gemm(
        xq,
        xs,
        weight,
        qkv_proj.weight_scale,
        positions,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        attn_layer._k_scale,
        attn_layer._v_scale,
        num_heads,
        num_kv_heads,
        eps,
        cfg,
    )


def gemm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    eps: float,
    cfg: Config,
) -> torch.Tensor:
    """The kernel on per-token FP8 rows `xq` / `xs` and the per-channel FP8
    `weight` `[N, K]`, with an FP8 `kv_cache` `[blocks, num_kv_heads,
    block_size, 2 * 64]`."""
    out = torch.empty(
        (xq.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=xq.device
    )
    ops.muse_qkvg_gemm(
        out,
        xq.contiguous(),
        xs.contiguous().view(-1),
        weight,
        weight_scale.view(-1),
        _workspace(xq.device),
        positions,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        k_scale,
        v_scale,
        num_heads,
        num_kv_heads,
        eps,
        list(cfg),
    )
    return out
