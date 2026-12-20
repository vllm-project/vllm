# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated SM90a QKV-front hook for ErgoAttention (`ERGO_SM90_QKV_FRONT=1`).

Fuses `wqkv` BF16 projection + per-head QK RMSNorm + interleaved RoPE (SWA
layers) + paged FP8/BF16 KV-cache insert into a single CuTeDSL split-K cluster
kernel (`specialized_decode/qkv_front.py`) for low-batch decode (`1 <= M <= 64`),
eliminating 192 kernel launches and full QKV HBM round-trips per decode step on
BOTH EP8 and Pure TP8 while keeping queries 100% BF16.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context

logger = init_logger(__name__)

_PREPARED_DEVICES: set[int] = set()
_FAILED_DEVICES: set[int] = set()


def sm90_qkv_front_enabled() -> bool:
    return os.environ.get("ERGO_SM90_QKV_FRONT", "0") == "1"


def _min_rows() -> int:
    return max(1, int(os.environ.get("ERGO_SM90_QKV_FRONT_MIN_M", "1")))


def _max_rows() -> int:
    return min(64, int(os.environ.get("ERGO_SM90_QKV_FRONT_MAX_M", "64")))


def prepare_sm90_qkv_front(device: int | None = None) -> bool:
    """Pre-compile QKV-front tile variants on this worker BEFORE graph capture."""
    if not sm90_qkv_front_enabled() or not torch.cuda.is_available():
        return False
    idx = torch.accelerator.current_device_index() if device is None else device
    if idx in _PREPARED_DEVICES:
        return True
    if idx in _FAILED_DEVICES or torch.cuda.is_current_stream_capturing():
        return False
    major, _ = torch.cuda.get_device_capability(idx)
    if major < 9:
        _FAILED_DEVICES.add(idx)
        return False
    try:
        from ...specialized_decode import qkv_front as qf

        max_m = _max_rows()
        # One representative row per 8-row tile covers every M in 1..max_m.
        rows = tuple(range(8, ((max_m + 7) // 8) * 8 + 1, 8))
        qf.prepare(kinds=("fp8", "bf16"), rows=rows)
        _PREPARED_DEVICES.add(idx)
        logger.info_once(
            "ERGO_SM90_QKV_FRONT enabled on SM%d (prepared tiles for M<=%d)",
            major * 10,
            max_m,
        )
        return True
    except Exception as exc:
        _FAILED_DEVICES.add(idx)
        logger.warning_once(
            "ERGO_SM90_QKV_FRONT disabled after compile failure: %s",
            repr(exc),
        )
        return False


def try_sm90_qkv_front(
    ergo_attn,
    x: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor | None:
    """Run fused QKV front if eligible; returns BF16 `q [M, q_size]` or None."""
    if not sm90_qkv_front_enabled():
        return None
    m = x.shape[0]
    if (
        m < _min_rows()
        or m > _max_rows()
        or not ergo_attn.fuse_kv_insert
        or ergo_attn.fp8_query
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or positions.dtype != torch.int64
        or not positions.is_contiguous()
    ):
        return None

    dev = x.get_device()
    if dev not in _PREPARED_DEVICES and not prepare_sm90_qkv_front(dev):
        return None

    attn = ergo_attn.attn
    if attn.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
        return None
    _, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
    if (
        slot_mapping is None
        or kv_cache.numel() == 0
        or slot_mapping.dtype != torch.int64
        or not slot_mapping.is_contiguous()
    ):
        return None

    # With TP=8, hkv=1 and PyTorch may keep stride[1]=row instead of page*row
    # on a size-1 dim; normalize via zero-copy view so qkv_front.unsupported passes.
    if (
        kv_cache.dim() == 4
        and kv_cache.shape[1] == 1
        and kv_cache.stride()[2:] == (kv_cache.shape[3], 1)
        and kv_cache.stride(1) != kv_cache.shape[2] * kv_cache.shape[3]
    ):
        kv_cache = kv_cache.as_strided(
            kv_cache.shape,
            (
                kv_cache.stride(0),
                kv_cache.shape[2] * kv_cache.shape[3],
                kv_cache.shape[3],
                1,
            ),
        )

    from ...specialized_decode import qkv_front as qf

    rope = ergo_attn.rotary_emb
    cos_sin = None if rope is None else rope.cos_sin_cache

    ok = getattr(ergo_attn, "_sm90_qkv_front_ok", None)
    if ok is None:
        reason = qf.unsupported(ergo_attn.wqkv.weight, kv_cache, cos_sin)
        ok = reason is None
        ergo_attn._sm90_qkv_front_ok = ok
        if not ok:
            logger.info_once(
                "ERGO_SM90_QKV_FRONT skipped layer %s: %s",
                attn.layer_name,
                reason,
            )
        else:
            logger.info_once(
                "ERGO_SM90_QKV_FRONT LIVE on %s (kv=%s %s stride=%s)",
                attn.layer_name,
                str(kv_cache.dtype),
                repr(tuple(kv_cache.shape)),
                repr(kv_cache.stride()),
            )
    if not ok:
        return None

    if kv_cache.dtype == torch.bfloat16:
        inv_scales = (1.0, 1.0)
    else:
        from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common import (
            host,
        )

        one = host.fp32(1.0)
        inv_scales = (
            host.fp32(one / host.fp32(attn._k_scale_float)),
            host.fp32(one / host.fp32(attn._v_scale_float)),
        )

    q_out = x.new_empty((m, ergo_attn.q_size))
    return qf.qkv_front(
        x,
        ergo_attn.wqkv.weight,
        ergo_attn.q_norm.weight,
        ergo_attn.k_norm.weight,
        positions,
        cos_sin,
        slot_mapping,
        kv_cache,
        q_out,
        ergo_attn.eps,
        inv_scales=inv_scales,
    )
