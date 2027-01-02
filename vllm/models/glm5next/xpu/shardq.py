# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SP ShardQ sparse MLA path for GLM-5.3 on XPU.

Follows the DeepSeek-V4 XPU SP ShardQ design (`sparse_mla_shard_q` with
`sparse_mla_shard_q_mode == "fuse_sp"`): on eager-SP prefill steps where every
TP rank owns at least one token row, each rank runs all attention heads for
its own contiguous SP token chunk `[start, end)` instead of all-gathering
hidden states and running 1/TP of the heads:

* `q_b_proj`, `kv_b_proj` and `o_proj` are loaded replicated (`disable_tp`).
  Head-parallel steps (decode, small batches, or non-SP fallback) run the MLA
  wrapper on this rank's TP weight views (`TPHeadView`), so no rank holds a
  second copy and every GEMM uses its linear layer's kernel.
* `fused_qkv_a_proj`, q / kv norm, and the indexer K / head weights / kpool
  gate run on this rank's own SP rows only.
* Only the compact per-token cache payload (KV latent, index K, kpool gate)
  is all-gathered across TP so every rank writes the KV, index-K and tail
  caches identically to the head-parallel path.
* With `indexer.k_cache.use_shardq = True` and `use_q_proj_pcp = True`, the
  indexer metadata builder partitions prefill scoring chunks to this rank's
  contiguous SP rows directly, writing `topk_indices_buffer[start:end]` with
  no extra top-k all-gather.
* `o_proj` directly produces this rank's SP output shard, removing the
  attention reduce-scatter.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from transformers import Glm5NextTextConfig as Glm5NextConfig

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import get_forward_context
from vllm.models.common.ops import fused_q_kv_rmsnorm
from vllm.models.common.xpu.tp_sharded_mlp import (
    DIM_IN,
    DIM_OUT,
    make_tp_shard_proj,
)
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )
    from vllm.v1.attention.backends.mla.xpu_mla_sparse import XPUMLASparseMetadata

_SHARD_ATTRS = frozenset(
    {
        "weight",
        "weight_scale",
        "weight_scale_inv",
        "input_size_per_partition",
        "output_size_per_partition",
    }
)


@dataclass(frozen=True)
class _AbsorbWeights:
    """Full-head W_UK / W_UV of `kv_b_proj` for SP ShardQ MQA."""

    w_uk_t: torch.Tensor  # (n_heads, qk_nope_head_dim, kv_lora_rank)
    w_uv: torch.Tensor  # (n_heads, kv_lora_rank, v_head_dim)


class TPHeadView:
    """This rank's TP head slice of a replicated (`disable_tp`) projection.

    Stands in for the TP-sharded linear layer in the head-parallel MLA path
    (steps that skip SP ShardQ): it is called like one and exposes the sliced
    parameters, but runs the replicated layer's own kernel on views of its
    weights (`make_tp_shard_proj`), so no rank holds a second copy. Until
    `freeze` (after quant finalize) the views are rebuilt on every use, so
    they follow the layout the kernel settles on.
    """

    def __init__(self, proj: nn.Module, dim: int, start: int, size: int) -> None:
        self.__dict__.update(_proj=proj, _dim=dim, _start=start, _size=size)
        self.__dict__["_shard"] = None

    def _view(self):
        if self._shard is not None:
            return self._shard
        shard = make_tp_shard_proj(self._proj, self._dim, self._start, self._size)
        if shard is None:
            raise NotImplementedError(
                f"{self._proj.prefix}: {type(self._proj.quant_method).__name__} "
                "weights cannot be sliced into views; SP ShardQ MLA needs them."
            )
        return shard

    def freeze(self) -> None:
        self.__dict__["_shard"] = None
        self.__dict__["_shard"] = self._view()

    def __getattr__(self, name: str):
        if name in _SHARD_ATTRS:
            return getattr(self._view(), name)
        return getattr(self._proj, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._proj, name, value)

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self._view()(x), None


def supports_sp_shardq(config: Glm5NextConfig, q_lora_rank: int | None) -> bool:
    """Whether an MLA layer of this config supports the SP ShardQ path."""
    return (
        get_tensor_model_parallel_world_size() > 1
        and q_lora_rank is not None
        and config.qk_rope_head_dim == 0
        and config.index_topk is not None
    )


def head_views(attn) -> tuple[TPHeadView, TPHeadView, TPHeadView]:
    """TP views of the replicated q_b / kv_b / o_proj for the MLA wrapper."""
    rank = get_tensor_model_parallel_rank()
    heads = attn.num_local_heads
    q_size = heads * attn.qk_head_dim
    kv_size = heads * (attn.qk_nope_head_dim + attn.v_head_dim)
    o_size = heads * attn.v_head_dim
    return (
        TPHeadView(attn.q_b_proj, DIM_OUT, rank * q_size, q_size),
        TPHeadView(attn.kv_b_proj, DIM_OUT, rank * kv_size, kv_size),
        TPHeadView(attn.o_proj, DIM_IN, rank * o_size, o_size),
    )


def build_weight_views(attn) -> None:
    """Freeze the head-parallel TP views and build full-head W_UK / W_UV.

    Call once at load time, after per-layer quant finalize and before memory
    profiling.
    """
    for view in attn.tp_head_views:
        view.freeze()
    n, p, v = attn.num_heads, attn.qk_nope_head_dim, attn.v_head_dim
    kv_b = attn.kv_b_proj.weight.data.view(n, p + v, attn.kv_lora_rank)
    attn._shardq_absorb = _AbsorbWeights(
        w_uk_t=kv_b[:, :p].contiguous(),
        w_uv=kv_b[:, p:].transpose(1, 2).contiguous(),
    )


def _absorb_weights(attn) -> _AbsorbWeights:
    weights = attn._shardq_absorb
    assert weights is not None, "build_weight_views was not called"
    return weights


def _attn_metadata(attn) -> "XPUMLASparseMetadata | None":
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict):
        return None
    layer = attn.mla_attn.mla_attn
    return cast("XPUMLASparseMetadata | None", md.get(layer.layer_name))


def _indexer_metadata(attn) -> "DeepseekV32IndexerMetadata | None":
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict) or attn.indexer is None:
        return None
    return cast(
        "DeepseekV32IndexerMetadata | None", md.get(attn.indexer.k_cache.prefix)
    )


def _has_indexer_sp_split(attn) -> bool:
    idx_md = _indexer_metadata(attn)
    if idx_md is None or idx_md.prefill is None:
        return False
    split = idx_md.prefill.shardq_split
    return split is not None and split.q_proj_pcp


def has_prefills(attn) -> bool:
    """Whether the current step can run through the SP ShardQ path."""
    if attn._shardq_absorb is None:
        return False
    layer = attn.mla_attn.mla_attn
    if getattr(layer, "hisparse_cache", None) is not None or not hasattr(
        layer.impl, "forward_mqa_rows"
    ):
        return False
    fwd_ctx = get_forward_context()
    if not isinstance(fwd_ctx.attn_metadata, dict) or not isinstance(
        fwd_ctx.slot_mapping, dict
    ):
        return False
    attn_md = _attn_metadata(attn)
    idx_md = _indexer_metadata(attn)
    if attn_md is None or idx_md is None or attn_md.num_prefills <= 0:
        return False
    num_tokens = attn_md.num_actual_tokens
    world = get_tensor_model_parallel_world_size()
    if cdiv(num_tokens, world) * (world - 1) >= num_tokens:
        return False
    split = idx_md.prefill.shardq_split if idx_md.prefill is not None else None
    if split is not None:
        return split.q_proj_pcp
    return attn_md.num_decode_tokens == 0


def gather_shardq_topk(
    topk_indices_buffer: torch.Tensor,
    prefill_metadata: "DeepseekV32IndexerPrefillMetadata",
    topk_tokens: int,
    num_tokens: int,
) -> None:
    """All-gather per-rank ShardQ top-k indices into `topk_indices_buffer`."""
    split = prefill_metadata.shardq_split
    if split is None:
        return
    tp_rank = get_tensor_model_parallel_rank()
    counts = list(split.num_tokens_per_rank)
    max_per_rank = max(counts)
    local_count = counts[tp_rank]
    start = split.num_decode_tokens
    local_out = topk_indices_buffer[start : start + local_count, :topk_tokens]
    if local_count < max_per_rank:
        padded = topk_indices_buffer.new_full((max_per_rank, topk_tokens), -1)
        padded[:local_count] = local_out
    else:
        padded = local_out
    gathered = tensor_model_parallel_all_gather(padded, dim=0)
    if split.q_proj_pcp:
        world = get_tensor_model_parallel_world_size()
        rows_per_rank = cdiv(num_tokens, world)
        for rank, count in enumerate(counts):
            if count > 0:
                src_off = rank * max_per_rank
                dst_off = rank * rows_per_rank
                topk_indices_buffer[dst_off : dst_off + count, :topk_tokens] = gathered[
                    src_off : src_off + count
                ]
        return
    offsets = split.rank_offsets
    rows = split.token_ids
    topk_indices_buffer[start + rows, :topk_tokens] = gathered[offsets]


def forward_sp_shardq(attn, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """MLA with all heads for this rank's SP token shard.

    `x` is the local SP shard (`rows` rows); returns the shard's output, so
    no reduce-scatter follows.
    """
    weights = _absorb_weights(attn)
    indexer = attn.indexer
    layer = attn.mla_attn.mla_attn
    fwd_ctx = get_forward_context()
    assert isinstance(fwd_ctx.attn_metadata, dict)
    assert isinstance(fwd_ctx.slot_mapping, dict)
    attn_md = cast("XPUMLASparseMetadata", fwd_ctx.attn_metadata[layer.layer_name])
    num_tokens = positions.shape[0]
    rows = x.shape[0]
    start = get_tensor_model_parallel_rank() * rows
    end = min(start + rows, num_tokens, attn_md.num_actual_tokens)
    n = end - start
    x_own = x[:n]

    qkv = attn.fused_qkv_a_proj(x_own)[0]
    q_c, kv_c = qkv.split([attn.q_lora_rank, attn.kv_lora_rank], dim=-1)
    q_c, kv_c_normed = fused_q_kv_rmsnorm(
        q_c,
        kv_c,
        attn.q_a_layernorm.weight.data,
        attn.kv_a_layernorm.weight.data,
        attn.q_a_layernorm.variance_epsilon,
    )
    idx_k, idx_weights, gate = indexer.project_k(x_own)

    lat, hd = attn.kv_lora_rank, indexer.head_dim
    payload = kv_c_normed.new_empty((rows, lat + 2 * hd))
    payload[:n, :lat] = kv_c_normed
    payload[:n, lat : lat + hd] = idx_k
    payload[:n, lat + hd :] = gate
    gathered = get_tp_group().all_gather(payload, dim=0)[:num_tokens]
    kv_full = gathered[:, :lat].contiguous()
    k_full = gathered[:, lat : lat + hd].contiguous()
    gate_full = gathered[:, lat + hd :].contiguous()

    layer.prepare_kv_cache_update(attn_md)
    layer.update_kv_cache(
        kv_full,
        kv_full.new_empty((num_tokens, 1, 0)),
        layer.kv_cache,
        fwd_ctx.slot_mapping.get(layer.layer_name),
        attn_md,
        layer.kv_cache_dtype,
        layer._k_scale,
    )

    row_slice = None if _has_indexer_sp_split(attn) else (start, end)
    indexer.forward_sp_shardq(
        q_c,
        idx_weights,
        k_full,
        gate_full,
        positions,
        row_slice=row_slice,
    )

    heads = attn.num_heads
    q_nope = attn.q_b_proj(q_c)[0].view(n, heads, attn.qk_nope_head_dim)
    mqa_q = q_nope.new_empty((n, heads, lat))
    torch.bmm(q_nope.transpose(0, 1), weights.w_uk_t, out=mqa_q.transpose(0, 1))
    attn_out = layer.impl.forward_mqa_rows(mqa_q, layer.kv_cache, attn_md, start)

    v = attn_out.new_empty((n, heads * attn.v_head_dim))
    torch.bmm(
        attn_out.reshape(n, heads, lat).transpose(0, 1),
        weights.w_uv,
        out=v.view(n, heads, attn.v_head_dim).transpose(0, 1),
    )
    out = attn.o_proj(v)[0]
    if n < rows:
        out = torch.nn.functional.pad(out, (0, 0, 0, rows - n))
    return out
