# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Kimi K3 `sm107_specialized` prefill backend's MLA attention hooks.

`plugin.py` installs them into the generic registration slots
(`vllm/v1/specialized_backend/slots.py`):

- `bind_prefill_sparse_mla`, FlashInferMLASparseBackend's prefill slot: called
  once per FLASHINFER_MLA_SPARSE layer; for a layer the specialized prefill
  sparse MLA covers (`sparse_mla.supported`: 96 heads at DCP 1 without ShardQ,
  the per-tensor FP8 MLA cache, D 512 + 64, sm_107, not prims_ts) it returns a
  `PrefillSparseMla` that the layer keeps as `prefill_sparse_mla`; else None (the
  layer runs the stock kernels). The layer then hands every call of at least
  `MIN_ROWS` query rows to it, on the indexer's request-relative top-k (the block
  table remap fused into the kernel's gather) or on physical slots.
  Option (`additional_config` key, read only when the backend is selected):
  `kimi_k3_prefill_sparse_mla_sink_first` (bool, default False) runs the
  request-relative top-k calls in the sink-first key order (the dev branch's
  `K31_SMLA_FORM=g3sf`; not bitwise, see `sparse_mla._SINK_FIRST_KNOBS`).
- `fused_uk_query`, MLAAttention's fused W_UK query slot: the prefill-sized calls
  of such a layer build their FP8 query with `uk_query` (W_UK absorption, RoPE
  concat and static quant in one GEMM pass, bitwise the stock passes).

Every other layer, shape and dtype keeps the stock path; nothing here is
imported when the backend is not selected.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

# Shape of the kernel (sparse_mla.H / D_NOPE / ROW / MIN_ROWS), checked here
# before the CuTe DSL kernel module is imported.
HEADS = 96
KV_LORA_RANK = 512
ROPE_DIM = 64
MIN_ROWS = 1024
FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")
# additional_config key of `PrefillSparseMla.sink_first` (opt-in, default False).
SINK_FIRST_KEY = "kimi_k3_prefill_sparse_mla_sink_first"


def sink_first(vllm_config: Any) -> bool:
    """Whether the deployment asks for the sink-first key order (`SINK_FIRST_KEY`,
    default off)."""
    extra = getattr(vllm_config, "additional_config", None)
    value = extra.get(SINK_FIRST_KEY) if isinstance(extra, Mapping) else None
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(
            f"additional_config {SINK_FIRST_KEY}={value!r} is not a boolean"
        )
    return bool(value)


def layer_supported(layer_impl: Any) -> bool:
    """Whether the specialized prefill sparse MLA runs this layer's prefill-sized
    calls: DCP 1 without ShardQ (the DEP / TP1 prefill: all 96 heads on the rank),
    not prims_ts, the per-tensor FP8 MLA cache, D 512 + 64, on sm_107."""
    from vllm.platforms import current_platform

    if (
        getattr(layer_impl, "use_prims_ts", False)
        or getattr(layer_impl, "dcp_world_size", 1) != 1
        or getattr(layer_impl, "use_shardq", False)
        or getattr(layer_impl, "num_heads", 0) != HEADS
        or getattr(layer_impl, "kv_cache_dtype", None) not in FP8_KV_CACHE_DTYPES
        or getattr(layer_impl, "kv_lora_rank", 0) != KV_LORA_RANK
        or getattr(layer_impl, "qk_rope_head_dim", 0) != ROPE_DIM
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability(107)
    ):
        return False
    from vllm.models.kimi_k3.nvidia.specialized_prefill import sparse_mla

    return sparse_mla.supported(
        layer_impl.num_heads,
        layer_impl.kv_cache_dtype,
        layer_impl.kv_lora_rank,
        layer_impl.qk_rope_head_dim,
    )


class PrefillSparseMla:
    """One FLASHINFER_MLA_SPARSE layer's specialized prefill sparse MLA.

    The layer calls `forward_logical` / `forward_physical` for calls of at least
    `min_rows` query rows (`covers`); both return None for inputs the kernel does
    not take (the layer then runs its stock kernel). `sink_first` selects the
    sink-first key order on the request-relative top-k calls (`SINK_FIRST_KEY`)."""

    min_rows = MIN_ROWS
    heads = HEADS

    def __init__(self, sink_first: bool = False) -> None:
        self.sink_first = sink_first

    def covers(self, num_rows: int) -> bool:
        return num_rows >= self.min_rows

    def query(self, q: torch.Tensor) -> torch.Tensor | None:
        """The kernel's FP8 query [T, 96, 576] (contiguous) of `q`, or None."""
        if q.dtype != torch.float8_e4m3fn or q.dim() != 3:
            return None
        if q.shape[1] < self.heads or q.shape[2] != KV_LORA_RANK + ROPE_DIM:
            return None
        if q.shape[1] != self.heads or not q.is_contiguous():
            q = q[:, : self.heads].contiguous()
        return q

    def forward_logical(
        self,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        topk_indices: torch.Tensor,
        req_ids: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        block_stride_rows: int,
        scale: float,
        out_scale: float,
    ) -> torch.Tensor | None:
        """The latent [T, 96, 512] BF16 of the request-relative `topk_indices`
        [T, K] (< 0 invalid), remapped through `block_table` in the gather."""
        q8 = self.query(q)
        width = topk_indices.shape[1]
        if (
            q8 is None
            or not self.covers(q8.shape[0])
            or width % 64
            or not 128 <= width <= 2048
            or topk_indices.dtype != torch.int32
            or topk_indices.stride(1) != 1
            or topk_indices.stride(0) % 4
            or topk_indices.data_ptr() % 16
            or topk_indices.shape[0] < q8.shape[0]
            or req_ids.dtype != torch.int32
            or block_table.dtype != torch.int32
            or block_table.stride(1) != 1
            or block_size & (block_size - 1)
            or block_size > block_stride_rows
        ):
            return None
        from vllm.models.kimi_k3.nvidia.specialized_prefill import sparse_mla

        return sparse_mla.sparse_mla_prefill_logical(
            q8,
            kv_rows,
            topk_indices,
            req_ids.contiguous(),
            block_table,
            block_size,
            block_stride_rows,
            scale,
            out_scale,
            sink_first=self.sink_first,
        )

    def forward_physical(
        self,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        scale: float,
        out_scale: float,
    ) -> torch.Tensor | None:
        """The latent [T, 96, 512] BF16 of the flat-row `slots` [T, W] (valid
        entries first, `lengths` [T] of them)."""
        q8 = self.query(q)
        if (
            q8 is None
            or not self.covers(q8.shape[0])
            or slots.dtype != torch.int32
            or slots.stride(1) != 1
            or lengths.dtype != torch.int32
        ):
            return None
        from vllm.models.kimi_k3.nvidia.specialized_prefill import sparse_mla

        # Physical slots are flat rows of kv_rows (block stride included).
        return sparse_mla.sparse_mla_prefill(
            q8, kv_rows, 64, slots, lengths, scale, out_scale
        )


def bind_prefill_sparse_mla(layer_impl: Any, vllm_config: Any) -> Any | None:
    """The `flashinfer_mla_sparse.prefill` slot implementation (see module
    docstring): a `PrefillSparseMla` for a covered layer, else None."""
    if not layer_supported(layer_impl):
        return None
    from vllm.logger import init_logger

    order = sink_first(vllm_config)
    init_logger(__name__).info_once(
        "Kimi K3.1 specialized prefill: sm_107 sparse MLA (96 heads) on "
        "prefill-sized calls of %d rows and more%s",
        MIN_ROWS,
        ", sink-first key order" if order else "",
    )
    return PrefillSparseMla(sink_first=order)


def fused_uk_query(
    layer_impl: Any,
    q: torch.Tensor,
    w_uk_t: torch.Tensor,
    q_scale: torch.Tensor,
) -> torch.Tensor | None:
    """The `mla_attention.fused_uk_query` slot implementation: the FP8 MQA query
    [T, H, L + R] of a prefill-sized call of a layer that runs the specialized
    prefill sparse MLA (`uk_query.fused_query`), or None (the layer's stock
    bmm / concat / quant)."""
    psm = getattr(layer_impl, "prefill_sparse_mla", None)
    if psm is None or not psm.covers(q.shape[0]):
        return None
    from vllm.models.kimi_k3.nvidia.specialized_prefill import uk_query

    return uk_query.fused_query(q, w_uk_t, q_scale)
