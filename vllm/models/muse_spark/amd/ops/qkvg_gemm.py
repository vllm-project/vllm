# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's FP8 qkv(+o-gate) GEMM with the QK-norm / RoPE / KV insert in its
epilogue, for decode batches on ROCm gfx950.

`_rocm_C.muse_qkvg_gemm` (csrc/muse_spark/qkvg_gemm_rocm.cuh) gives the result
of the layer's per-token FP8 GEMM followed by
`fused_muse_spark_qknorm_rope_kv_insert` in one launch, on a skinny FP8 GEMM
main loop (csrc/muse_spark/skinny_fp8_gemm_rocm.cuh): one 64-row head per tile,
K split over exactly one workgroup per CU, and the last split of a head runs the
epilogue. Row counts above what one such launch holds run a Triton kernel with
the same epilogue (`TritonTile`), one program per head and M tile. It covers FP8
KV caches and full-width RoPE (or none); `TABLE` holds the tuned tile
configuration per weight shape and M bucket, and other shapes and row counts
keep the unfused path.
"""

import functools
from typing import NamedTuple

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.models.muse_spark.amd import fp8_dense
from vllm.models.muse_spark.amd.ops import skinny_gemm
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

HEAD_DIM = 64
_FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")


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
        and skinny_gemm.xcd_local_splits(torch.accelerator.current_device_index())
    )


class Config(NamedTuple):
    """Up to `mb` 16-row blocks of X; `sx` / `sw` LDS ring slots of 128 K bytes
    for X / W; `wm` x `wn` waves split the M blocks and the head's 64 rows."""

    mb: int
    sx: int
    sw: int
    wm: int
    wn: int


class TritonTile(NamedTuple):
    """`_triton_kernel` tile: `bm` rows of X per program, K in steps of `bk`."""

    bm: int
    bk: int
    warps: int
    stages: int


# [N, K] FP8 weight -> ((min M, max M, config), ...), tuned on MI355X.
TABLE: dict[tuple[int, int], tuple[tuple[int, int, Config | TritonTile], ...]] = {
    # TP4 qkv + o-gate
    (4608, 8192): (
        (1, 16, Config(1, 6, 8, 1, 2)),
        (17, 32, Config(2, 6, 8, 2, 2)),
        (33, 64, Config(4, 6, 8, 2, 2)),
        (65, 96, Config(6, 6, 8, 2, 2)),
        (97, 128, Config(8, 4, 5, 4, 2)),
        (129, 192, Config(12, 4, 5, 4, 2)),
        (321, 384, TritonTile(128, 256, 8, 3)),
    ),
    # TP8 qkv + o-gate
    (2304, 8192): (
        (1, 16, Config(1, 6, 8, 1, 2)),
        (17, 32, Config(2, 6, 8, 2, 2)),
        (33, 64, Config(4, 6, 8, 4, 2)),
    ),
}


def config(weight: torch.Tensor, m: int) -> Config | TritonTile | None:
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
            if isinstance(cfg, Config):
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
    if isinstance(cfg, TritonTile):
        logger.info_once(
            "Muse Spark qkv GEMM epilogue: Triton tile active (rows above the HIP "
            "kernel's).",
            scope="local",
        )
    else:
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
    cfg: Config | TritonTile,
) -> torch.Tensor:
    """The kernel on per-token FP8 rows `xq` / `xs` and the per-channel FP8
    `weight` `[N, K]`, with an FP8 `kv_cache` `[blocks, num_kv_heads,
    block_size, 2 * 64]`."""
    m, k = xq.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    xq, xs = xq.contiguous(), xs.contiguous().view(-1)
    if isinstance(cfg, TritonTile):
        cache = kv_cache.view(torch.float8_e4m3fn)
        _triton_kernel[(n // HEAD_DIM, triton.cdiv(m, cfg.bm))](
            xq,
            xs,
            weight,
            weight_scale.view(-1),
            out,
            m,
            n,
            k,
            cfg.bm,
            cfg.bk,
            positions,
            cos_sin_cache if cos_sin_cache is not None else positions,
            slot_mapping,
            cache,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            cache.shape[2],
            k_scale,
            v_scale,
            eps,
            num_heads,
            num_kv_heads,
            HEAD_DIM,
            cos_sin_cache is not None,
            num_warps=cfg.warps,
            num_stages=cfg.stages,
            matrix_instr_nonkdim=16,
        )
        return out
    ops.muse_qkvg_gemm(
        out,
        xq,
        xs,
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


@triton.jit
def _triton_kernel(
    X,
    XS,
    W,
    WS,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    POS,
    COSSIN,
    SLOT,
    KV,
    kv_s_block,
    kv_s_head,
    kv_s_tok,
    block_size,
    K_SCALE,
    V_SCALE,
    eps,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    DO_ROPE: tl.constexpr,
):
    """Program (head, m tile): the head's even and odd dimensions are two
    accumulators fed from interleaved weight rows, so the QK-norm is two row sums
    and the GPT-J rotation is elementwise between them. The GEMM output is
    rounded to BF16 before the norm, Q / K are rounded once after it, and the
    cache takes the FP8 of the rounded K / V, as the unfused kernels do."""
    H2: tl.constexpr = HD // 2
    head = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    mmask = m < M
    j = tl.arange(0, H2)
    ne = head * HD + 2 * j
    kk = tl.arange(0, BK)
    bp = W + ne[None, :].to(tl.int64) * K + kk[:, None]
    ap = X + m[:, None].to(tl.int64) * K + kk[None, :]
    a0 = tl.zeros((BM, H2), tl.float32)
    a1 = tl.zeros((BM, H2), tl.float32)
    for _ in range(K // BK):
        a = tl.load(ap, mask=mmask[:, None], other=0.0)
        a0 = tl.dot(a, tl.load(bp, cache_modifier=".cg"), a0)
        a1 = tl.dot(a, tl.load(bp + K, cache_modifier=".cg"), a1)
        ap += BK
        bp += BK
    xs = tl.load(XS + m, mask=mmask, other=0.0)[:, None]
    y0 = (a0 * tl.load(WS + ne)[None, :] * xs).to(tl.bfloat16).to(tl.float32)
    y1 = (a1 * tl.load(WS + ne + 1)[None, :] * xs).to(tl.bfloat16).to(tl.float32)
    if head < NQ + NKV:
        rr = tl.rsqrt((tl.sum(y0 * y0, axis=1) + tl.sum(y1 * y1, axis=1)) / HD + eps)
        y0 = y0 * rr[:, None]
        y1 = y1 * rr[:, None]
        if DO_ROPE:
            pos = tl.load(POS + m, mask=mmask, other=0)
            cbase = COSSIN + pos[:, None] * HD + j[None, :]
            cos = tl.load(cbase, mask=mmask[:, None], other=1.0)
            sin = tl.load(cbase + H2, mask=mmask[:, None], other=0.0)
            y0, y1 = y0 * cos - y1 * sin, y0 * sin + y1 * cos
    o0 = y0.to(tl.bfloat16)
    o1 = y1.to(tl.bfloat16)
    d = tl.arange(0, HD)
    tl.store(
        Y + m[:, None].to(tl.int64) * N + head * HD + d[None, :],
        tl.reshape(tl.join(o0, o1), (BM, HD)),
        mask=mmask[:, None],
    )
    if (head >= NQ) & (head < NQ + 2 * NKV):
        slot = tl.load(SLOT + m, mask=mmask, other=-1)
        ok = mmask & (slot >= 0)
        blk = tl.where(ok, slot // block_size, 0)
        tok = tl.where(ok, slot % block_size, 0)
        if head < NQ + NKV:
            kv_head = head - NQ
            dbase = 0
            inv = 1.0 / tl.load(K_SCALE)
        else:
            kv_head = head - NQ - NKV
            dbase = HD
            inv = 1.0 / tl.load(V_SCALE)
        # Saturated like the cache-insert kernels.
        v0 = tl.minimum(tl.maximum(o0.to(tl.float32) * inv, -448.0), 448.0)
        v1 = tl.minimum(tl.maximum(o1.to(tl.float32) * inv, -448.0), 448.0)
        row = KV + blk[:, None] * kv_s_block + kv_head * kv_s_head
        tl.store(
            row + tok[:, None] * kv_s_tok + dbase + d[None, :],
            tl.reshape(tl.join(v0, v1), (BM, HD)).to(KV.dtype.element_ty),
            mask=ok[:, None],
        )
