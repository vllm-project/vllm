# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SP-fused ShardQ for DeepSeek V4 prefill on XPU.

On mixed steps, decode tokens remain head-parallel while prefill tokens run
token-parallel across each rank's contiguous SP chunk.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    xpu_mxfp8_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.common.xpu.tp_sharded_mlp import (
    DIM_IN,
    DIM_OUT,
    make_tp_shard_proj,
)
from vllm.models.deepseek_v4.common.ops import combine_topk_swa_indices
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)


def _xpu_ops():
    from vllm._xpu_ops import xpu_ops

    return xpu_ops


def is_enabled(vllm_config: VllmConfig) -> bool:
    """Whether SP ShardQ runs on the DeepSeek V4 decoder layers."""
    attention_config = vllm_config.attention_config
    parallel_config = vllm_config.parallel_config
    enabled = (
        attention_config.sparse_mla_shard_q
        and attention_config.sparse_mla_shard_q_mode == "fuse_sp"
        and get_tensor_model_parallel_world_size() > 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and attention_config.hisparse_config is None
    )
    if not enabled:
        return False
    if not _xpu_ops().has_qnorm_rope_kv_quant_insert():
        logger.warning_once(
            "sparse_mla_shard_q_mode='fuse_sp' on XPU requires DeepKLOX "
            "qnorm_rope_kv_quant_insert; disabling SP ShardQ."
        )
        return False
    return True


def _mxfp8(data: torch.Tensor, scale: torch.Tensor) -> QuantizedActivation:
    return QuantizedActivation(data, scale, torch.bfloat16, data.shape, kMxfp8Dynamic)


@dataclass
class _TokenShard:
    chunk_start: int
    start: int
    end: int
    rows_per_rank: int
    num_decode_tokens: int = 0
    q_is_shard_local: bool = False
    indexer_sp_split: bool = False
    indexer_ran: bool = False

    @property
    def num_own_decode(self) -> int:
        return max(
            min(self.chunk_start + self.rows_per_rank, self.num_decode_tokens)
            - self.chunk_start,
            0,
        )


@dataclass
class _DecodeRows:
    q: torch.Tensor | None = None
    output: torch.Tensor | None = None


@dataclass(frozen=True)
class TPWeightViews:
    """Head-parallel views over replicated attention weights."""

    wq_b: nn.Module
    wo_a_weight: torch.Tensor
    wo_a_scale: torch.Tensor
    wo_b: nn.Module
    attn_sink: torch.Tensor
    wqa: nn.Module
    wkv: nn.Module


def _shard_proj(proj: nn.Module, dim: int, start: int, size: int) -> nn.Module:
    shard = make_tp_shard_proj(proj, dim, start, size)
    if shard is None:
        raise NotImplementedError(
            f"{proj.prefix}: {type(proj.quant_method).__name__} weights cannot "
            "be sliced into views; SP ShardQ needs them."
        )
    return shard


def build_weight_views(attn) -> None:
    """Build the normal head-parallel views after quantization finalizes."""
    rank = get_tensor_model_parallel_rank()
    heads, groups = attn.n_local_heads, attn.n_local_groups
    q_size = heads * attn.head_dim
    o_size = groups * attn.o_lora_rank
    g0 = rank * groups
    attn.tp_weights = TPWeightViews(
        wq_b=_shard_proj(attn.wq_b, DIM_OUT, rank * q_size, q_size),
        wo_a_weight=attn.wo_a.bmm_weight[g0 : g0 + groups],
        wo_a_scale=attn.wo_a.bmm_scale[g0 : g0 + groups],
        wo_b=_shard_proj(attn.wo_b, DIM_IN, rank * o_size, o_size),
        attn_sink=attn.attn_sink.data[rank * heads : (rank + 1) * heads],
        wqa=_shard_proj(attn.fused_wqa_wkv, DIM_OUT, 0, attn.q_lora_rank),
        wkv=_shard_proj(attn.fused_wqa_wkv, DIM_OUT, attn.q_lora_rank, attn.head_dim),
    )


def _swa_metadata(attn):
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    return metadata.get(attn.swa_cache_layer.prefix)


def has_prefills(attn) -> bool:
    metadata = _swa_metadata(attn)
    if metadata is None or metadata.num_prefills <= 0:
        return False
    num_tokens = metadata.num_decode_tokens + metadata.num_prefill_tokens
    world = get_tensor_model_parallel_world_size()
    return cdiv(num_tokens, world) * (world - 1) < num_tokens


def _token_shard(
    num_tokens: int,
    num_decode_tokens: int,
    q_is_shard_local: bool = False,
    indexer_sp_split: bool = False,
) -> _TokenShard:
    rows_per_rank = cdiv(num_tokens, get_tensor_model_parallel_world_size())
    chunk_start = get_tensor_model_parallel_rank() * rows_per_rank
    end = min(chunk_start + rows_per_rank, num_tokens)
    start = min(max(chunk_start, num_decode_tokens), end)
    return _TokenShard(
        chunk_start,
        start,
        end,
        rows_per_rank,
        num_decode_tokens,
        q_is_shard_local,
        indexer_sp_split,
    )


def _alloc_attn_output(attn, shard: _TokenShard, device) -> torch.Tensor:
    output = torch.empty(
        (shard.rows_per_rank, attn.n_heads, attn.head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    metadata = _swa_metadata(attn)
    num_scheduled = metadata.slot_mapping.shape[0] if metadata is not None else 0
    start = max(shard.start - shard.chunk_start, 0)
    end = max(min(shard.end, num_scheduled) - shard.chunk_start, start)
    if start > 0:
        output[:start].zero_()
    if end < shard.rows_per_rank:
        output[end:].zero_()
    return output


def _rows(value, start: int, end: int):
    if isinstance(value, QuantizedActivation):
        return QuantizedActivation(
            value.data[start:end],
            value.scale[start:end].contiguous(),
            value.orig_dtype,
            (end - start, value.data.shape[1]),
            value.quant_key,
        )
    return value[start:end].contiguous()


@triton.jit
def _q_kv_rmsnorm_kernel(
    q_ptr,
    q_out_ptr,
    q_weight_ptr,
    q_in_stride,
    q_out_stride,
    q_tokens,
    kv_ptr,
    kv_out_ptr,
    kv_weight_ptr,
    kv_in_stride,
    kv_out_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid < q_tokens:
        token_idx = pid
        SIZE = Q_SIZE
        row_in = q_ptr + token_idx * q_in_stride
        weight_ptr = q_weight_ptr
        row_out = q_out_ptr + token_idx * q_out_stride
    else:
        token_idx = pid - q_tokens
        SIZE = KV_SIZE
        row_in = kv_ptr + token_idx * kv_in_stride
        weight_ptr = kv_weight_ptr
        row_out = kv_out_ptr + token_idx * kv_out_stride
    block = tl.arange(0, BLOCK_SIZE)
    mask = block < SIZE
    weight = tl.load(weight_ptr + block, mask=mask, other=0.0).to(tl.float32)
    value = tl.load(row_in + block, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(value * value, axis=0) / SIZE
    output = value * tl.rsqrt(variance + eps) * weight
    tl.store(row_out + block, output.to(row_out.dtype.element_ty), mask=mask)


def _q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps):
    q_out = torch.empty_like(q)
    kv_out = torch.empty_like(kv)
    q_tokens, kv_tokens = q.shape[0], kv.shape[0]
    if q_tokens + kv_tokens > 0:
        _q_kv_rmsnorm_kernel[(q_tokens + kv_tokens,)](
            q,
            q_out,
            q_weight,
            q.stride(0),
            q_out.stride(0),
            q_tokens,
            kv,
            kv_out,
            kv_weight,
            kv.stride(0),
            kv_out.stride(0),
            eps,
            Q_SIZE=q.shape[1],
            KV_SIZE=kv.shape[1],
            BLOCK_SIZE=2048,
            num_warps=8,
        )
    return q_out, kv_out


def _indexer_prefill_metadata(attn, attn_metadata=None):
    indexer = attn.indexer
    if indexer is None:
        return None
    if attn_metadata is None:
        attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return None
    indexer_metadata = attn_metadata.get(indexer.k_cache.prefix)
    if not isinstance(indexer_metadata, DeepseekV32IndexerMetadata):
        return None
    return indexer_metadata.prefill


def _has_indexer_sp_split(attn) -> bool:
    prefill = _indexer_prefill_metadata(attn)
    split = getattr(prefill, "shardq_split", None)
    return split is not None and split.q_proj_pcp


def _gather_shardq_topk(attn, attn_metadata, num_tokens: int) -> None:
    prefill = _indexer_prefill_metadata(attn, attn_metadata)
    split = getattr(prefill, "shardq_split", None)
    if split is None:
        return
    topk_buffer = attn.topk_indices_buffer
    topk_tokens = attn.indexer.topk_tokens
    group = get_tp_group()
    if split.q_proj_pcp:
        rows_per_rank = cdiv(num_tokens, group.world_size)
        own_len = int(split.num_tokens_per_rank[group.rank_in_group])
        own = topk_buffer.new_full((rows_per_rank, topk_tokens), -1)
        if own_len > 0:
            own[:own_len] = topk_buffer[:own_len, :topk_tokens]
        gathered = group.all_gather(own, dim=0)
        topk_buffer[:num_tokens, :topk_tokens] = gathered[:num_tokens]
        return
    start = split.num_decode_tokens
    sizes = list(split.num_tokens_per_rank)
    local = topk_buffer[start : start + sizes[group.rank_in_group], :topk_tokens]
    gathered = group.all_gatherv(local.contiguous(), dim=0, sizes=sizes)
    if (rows := prefill.shardq_rows) is None:
        rows = torch.as_tensor(
            split.token_ids, dtype=torch.long, device=topk_buffer.device
        )
        prefill.shardq_rows = rows
    topk_buffer[start + rows, :topk_tokens] = gathered


def _own_rows_input_projections(attn, hidden_states, shard):
    weights = attn.tp_weights
    assert weights is not None
    start, end = shard.start, shard.end

    indexer = attn.indexer
    full_hidden_states = hidden_states
    if get_input_quant_key(attn.fused_wqa_wkv) == kMxfp8Dynamic:
        hidden_data, hidden_scale = xpu_mxfp8_quantize(full_hidden_states)
        q_a = weights.wqa(
            _mxfp8(hidden_data[start:end], hidden_scale[start:end].contiguous())
        )
        kv = weights.wkv(_mxfp8(hidden_data, hidden_scale))
    else:
        q_a = weights.wqa(full_hidden_states[start:end])
        kv = weights.wkv(full_hidden_states)
    kv_score = (
        attn.compressor.fused_wkv_wgate(full_hidden_states)
        if attn.compressor is not None
        else None
    )
    indexer_kv_score = (
        indexer.compressor.fused_wkv_wgate(full_hidden_states)
        if indexer is not None
        else None
    )

    indexer_weights = (
        indexer.weights_proj(full_hidden_states[start:end])[0]
        if indexer is not None
        else None
    )
    q_a, kv = _q_kv_rmsnorm(
        q_a,
        kv,
        attn.q_norm.weight.data,
        attn.kv_norm.weight.data,
        attn.eps,
    )
    return (
        full_hidden_states,
        q_a,
        kv,
        kv_score,
        indexer_kv_score,
        indexer_weights,
    )


def forward_sp_shardq(attn, positions, hidden_states):
    """Run all attention heads for this rank's SP token shard."""
    num_tokens = positions.shape[0]
    metadata = _swa_metadata(attn)
    assert metadata is not None
    num_decode_tokens = metadata.num_decode_tokens
    indexer_sp_split = _has_indexer_sp_split(attn)
    own_rows = num_decode_tokens == 0 and (attn.indexer is None or indexer_sp_split)
    if own_rows:
        logger.info_once(
            "DeepSeek V4 SP ShardQ own-row projections active (indexer=%s)",
            attn.indexer is not None,
        )
    shard = _token_shard(num_tokens, num_decode_tokens, own_rows, indexer_sp_split)
    if own_rows:
        (
            full_hidden_states,
            qr,
            kv,
            kv_score,
            indexer_kv_score,
            indexer_weights,
        ) = _own_rows_input_projections(attn, hidden_states, shard)
        qr_scale = None
    else:
        full_hidden_states = hidden_states
        qr_kv, kv_score, indexer_kv_score, indexer_weights = (
            attn._run_parallel_input_projections(hidden_states)
        )
        qr, qr_scale, kv = attn._split_qkv_and_norm(qr_kv)
    if attn.indexer is not None:
        attn.indexer._shardq_shard = shard
    output = _alloc_attn_output(attn, shard, kv.device)
    decode = _DecodeRows() if num_decode_tokens > 0 else None
    attn._shardq_shard = shard
    attn._shardq_decode = decode
    try:
        attn._prepare_and_attn(
            full_hidden_states,
            qr,
            kv,
            qr_scale,
            kv_score,
            indexer_kv_score,
            indexer_weights,
            positions,
            output,
        )
    finally:
        attn._shardq_shard = None
        attn._shardq_decode = None
        if attn.indexer is not None:
            attn.indexer._shardq_shard = None

    chunk_positions = positions[
        shard.chunk_start : shard.chunk_start + shard.rows_per_rank
    ]
    if chunk_positions.shape[0] < shard.rows_per_rank:
        chunk_positions = F.pad(
            chunk_positions, (0, shard.rows_per_rank - chunk_positions.shape[0])
        )
    result = _output_projection(attn, output, chunk_positions)
    if decode is not None:
        assert decode.output is not None
        decode_output = tensor_model_parallel_all_reduce(
            attn._o_proj(decode.output, positions[:num_decode_tokens])
        )
        if shard.num_own_decode > 0:
            result[: shard.num_own_decode] = decode_output[
                shard.chunk_start : shard.chunk_start + shard.num_own_decode
            ]
    return result


def _output_projection(attn, output, positions):
    wo_a_scale = attn.wo_a.bmm_scale
    output_fp8, output_scale = _xpu_ops().deepseek_inv_rope_fp8_quant(
        output,
        positions,
        attn.rotary_emb.cos_sin_cache,
        n_groups=attn.n_groups,
        heads_per_group=attn.n_heads // attn.n_groups,
        nope_dim=attn.nope_head_dim,
        rope_dim=attn.rope_head_dim,
        use_mxfp8=wo_a_scale.dtype == torch.float8_e8m0fnu,
    )
    projected = torch.ops.vllm.xpu_fp8_bmm(
        output_fp8,
        attn.wo_a.bmm_weight,
        torch.bfloat16,
        output_scale,
        wo_a_scale,
        None,
    )
    return attn.wo_b(projected.transpose(0, 1).flatten(1).contiguous())


def wq_b_proj(attn, qr, qr_scale=None) -> torch.Tensor:
    shard = attn._shardq_shard
    decode = attn._shardq_decode
    if decode is not None:
        decode.q = attn.tp_weights.wq_b(_rows(qr, 0, shard.num_decode_tokens))
    if shard.end <= shard.start:
        return torch.empty(
            (0, attn.n_heads * attn.head_dim),
            dtype=torch.bfloat16,
            device=attn.attn_sink.device,
        )
    if not shard.q_is_shard_local:
        qr = _rows(qr, shard.start, shard.end)
    return attn.wq_b(qr)


def slice_indexer_qr(indexer, qr):
    shard = getattr(indexer, "_shardq_shard", None)
    if shard is not None:
        shard.indexer_ran = True
        if shard.indexer_sp_split:
            start, end = shard.chunk_start, shard.end
            num_own_rows = end - start
            if isinstance(qr, QuantizedActivation):
                if qr.data.shape[0] != num_own_rows:
                    return QuantizedActivation(
                        qr.data[start:end],
                        qr.scale[start:end].contiguous(),
                        qr.orig_dtype,
                        (num_own_rows, qr.data.shape[1]),
                        qr.quant_key,
                    )
            elif qr.shape[0] != num_own_rows:
                return qr[start:end].contiguous()
    return qr


def slice_indexer_q_inputs(indexer, positions, indexer_weights):
    shard = getattr(indexer, "_shardq_shard", None)
    if shard is not None and shard.indexer_sp_split:
        start, end = shard.chunk_start, shard.end
        num_own_rows = end - start
        if positions.shape[0] != num_own_rows:
            positions = positions[start:end]
        if indexer_weights.shape[0] != num_own_rows:
            indexer_weights = indexer_weights[start:end]
    return positions, indexer_weights


def qnorm_rope_kv_insert(attn, q, kv, positions, attn_metadata) -> torch.Tensor:
    """Insert every KV row and prepare prefill and decode query rows."""
    shard = attn._shardq_shard
    start, end, num_decode_tokens = (
        shard.start,
        shard.end,
        shard.num_decode_tokens,
    )
    q = q.reshape(-1, attn.n_heads, attn.head_dim)
    swa = attn_metadata.get(attn.swa_cache_layer.prefix)
    cache = attn.swa_cache_layer.kv_cache
    cache_2d = cache.view(cache.shape[0], -1)
    slot_mapping = swa.slot_mapping
    num_tokens = slot_mapping.shape[0]
    xpu_ops = _xpu_ops()

    def insert(q_rows, row_start: int, row_end: int, num_heads: int, apply_q_norm):
        return xpu_ops.qnorm_rope_kv_quant_insert(
            q_rows,
            kv[row_start:row_end],
            cache_2d,
            slot_mapping[row_start:row_end],
            positions[row_start:row_end],
            attn.rotary_emb.cos_sin_cache,
            num_heads,
            attn.eps,
            swa.block_size,
            apply_q_norm=apply_q_norm,
            kv_mxfp8=False,
        )

    if num_tokens > num_decode_tokens:
        insert(
            kv.new_empty((num_tokens - num_decode_tokens, 1, attn.head_dim)),
            num_decode_tokens,
            num_tokens,
            1,
            False,
        )
    decode = attn._shardq_decode
    if decode is not None:
        assert decode.q is not None
        decode.q = insert(
            decode.q.view(num_decode_tokens, attn.n_local_heads, attn.head_dim),
            0,
            num_decode_tokens,
            attn.n_local_heads,
            True,
        )
    end = min(end, num_tokens)
    if end <= start:
        return q
    return insert(q[: end - start], start, end, attn.n_heads, True)


def forward_mqa(attn, q, output, attn_metadata) -> None:
    swa_metadata = attn_metadata.get(attn.swa_cache_layer.prefix)
    flashmla_metadata = attn_metadata.get(attn.prefix)
    shard = attn._shardq_shard
    if shard.indexer_ran:
        _gather_shardq_topk(
            attn,
            attn_metadata,
            swa_metadata.num_decode_tokens + swa_metadata.num_prefill_tokens,
        )
    swa_only = attn.compress_ratio <= 1
    kv_cache = None if swa_only else attn.kv_cache
    _sparse_prefill(
        attn,
        q,
        kv_cache,
        output,
        flashmla_metadata,
        swa_metadata,
        swa_only,
        shard,
    )
    decode = attn._shardq_decode
    if decode is not None:
        assert decode.q is not None
        decode.output = decode.q.new_empty(decode.q.shape)
        attn._forward_decode(
            q=decode.q,
            kv_cache=kv_cache,
            swa_metadata=swa_metadata,
            attn_metadata=flashmla_metadata,
            swa_only=swa_only,
            output=decode.output,
        )


def _sparse_prefill(
    attn, q, kv_cache, output, attn_metadata, swa_metadata, swa_only, shard
):
    """Run DeepSeek V4 sparse prefill for this rank's query rows."""
    from .xpu_sparse import _dequantize_and_gather_k_cache_xpu

    num_decodes = swa_metadata.num_decodes
    num_decode_tokens = swa_metadata.num_decode_tokens
    num_prefill_tokens = swa_metadata.num_prefill_tokens
    seq_lens = swa_metadata.prefill_seq_lens
    gather_lens = swa_metadata.prefill_gather_lens
    query_start_loc = swa_metadata.query_start_loc
    query_start_loc_cpu = swa_metadata.query_start_loc_cpu
    prefill_token_base = int(query_start_loc_cpu[num_decodes])
    shard_start = shard.start - prefill_token_base
    shard_end = shard.end - prefill_token_base
    output_base = shard.chunk_start - prefill_token_base

    if not swa_only:
        if attn.compress_ratio == 4:
            topk_indices = attn.topk_indices_buffer[
                num_decode_tokens : num_decode_tokens + num_prefill_tokens
            ]
        else:
            topk_indices = attn_metadata.c128a_prefill_topk_indices
        top_k = topk_indices.shape[-1]
        max_compressed = cdiv(attn.max_model_len, attn.compress_ratio)
    else:
        topk_indices = attn.topk_indices_buffer[
            num_decode_tokens : num_decode_tokens + num_prefill_tokens
        ]
        top_k = 0
        max_compressed = 0

    max_gather = max_compressed + attn.window_size + attn.max_num_batched_tokens
    chunk_size = attn.PREFILL_CHUNK_SIZE
    kv_workspace = current_workspace_manager().get_simultaneous(
        ((chunk_size, max_gather, q.shape[-1]), torch.bfloat16),
    )[0]
    num_chunks = cdiv(swa_metadata.num_prefills, chunk_size)
    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min(chunk_start + chunk_size, swa_metadata.num_prefills)
        request_slice = slice(num_decodes + chunk_start, num_decodes + chunk_end)
        query_start = int(query_start_loc_cpu[request_slice.start] - prefill_token_base)
        query_end = int(query_start_loc_cpu[request_slice.stop] - prefill_token_base)
        start, end = max(query_start, shard_start), min(query_end, shard_end)
        if start >= end:
            continue
        current_chunk_size = chunk_end - chunk_start
        if not swa_only:
            _dequantize_and_gather_k_cache_xpu(
                kv_workspace[:current_chunk_size],
                kv_cache,
                seq_lens[chunk_start:chunk_end] // attn.compress_ratio,
                None,
                attn_metadata.block_table[request_slice],
                attn_metadata.block_size // attn.compress_ratio,
                0,
            )
        _dequantize_and_gather_k_cache_xpu(
            kv_workspace[:current_chunk_size],
            attn.swa_cache_layer.kv_cache,
            seq_lens[chunk_start:chunk_end],
            gather_lens[chunk_start:chunk_end],
            swa_metadata.block_table[request_slice],
            swa_metadata.block_size,
            max_compressed,
        )
        combined_indices, combined_lens = combine_topk_swa_indices(
            topk_indices[query_start:query_end],
            query_start_loc[request_slice.start : request_slice.stop + 1],
            seq_lens[chunk_start:chunk_end],
            gather_lens[chunk_start:chunk_end],
            attn.window_size,
            attn.compress_ratio,
            top_k,
            max_gather,
            max_compressed,
        )
        _xpu_ops().sparse_mla_prefill(
            q=q[start - shard_start : end - shard_start],
            kv=kv_workspace[:current_chunk_size].reshape(-1, 1, q.shape[-1]),
            indices=combined_indices[start - query_start : end - query_start].unsqueeze(
                1
            ),
            sm_scale=attn.scale,
            d_v=q.shape[-1],
            topk_length=combined_lens[start - query_start : end - query_start],
            output=output[start - output_base : end - output_base],
            attn_sink=attn.attn_sink,
        )
