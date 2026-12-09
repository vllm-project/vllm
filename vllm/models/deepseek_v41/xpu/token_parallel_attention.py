# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-parallel attention for DeepSeek-V4.1 eager-SP prefill on XPU.

Enabled with ``--enable-eager-sp-token-parallel-attn`` and used for eager-SP
steps with prefills (other steps keep head-parallel attention). The
head-parallel eager-SP attention all-gathers the hidden state, runs 1/TP of the
heads for every token and reduce-scatters the output. Here every rank instead
runs *all* heads for the prefill tokens of its own SP token chunk -- context
parallelism inside the TP group, on the same token layout as eager SP:

* ``wq_b``, ``wo_a``, ``wo_b`` and ``attn_sink`` are loaded replicated (the
  attention is built with ``replicate_heads``), the rule eager SP uses for the
  shared experts: the other steps run head-parallel on TP views of them
  (``build_weight_views``), so no rank holds a second copy. Every GEMM runs
  through its linear layer's kernel, in the layout that kernel chose.
* The KV of every token is still inserted into the KV cache on every rank, so
  the cache layout is unchanged.
* ``wo_b`` directly yields this rank's output chunk, so the attention
  reduce-scatter disappears.
* On mixed steps the decode tokens (first in the batch) stay head-parallel on
  the TP views: decode kernel, then an all-reduce of their small ``wo_b``
  partial, from which each rank keeps the decode rows of its chunk.
* On prefill-only steps where every rank has rows (and, on indexer layers, the
  indexer splits the same rows across ranks), q_a, q_norm and the indexer query
  / weights projections are computed only for the rank's own rows. The indexer
  scores only its rank's prefill rows and all-gathers the top-k indices
  (``SparseAttnIndexer.tp_row_split``), on mixed steps too.

``DeepseekV41XPUAttention`` calls into this module while ``attn._tpa_shard`` is
set; the decoder layer enters through ``token_parallel_forward``.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from vllm._xpu_ops import xpu_ops
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    xpu_mxfp8_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.common.xpu.tp_sharded_mlp import (
    DIM_IN,
    DIM_OUT,
    make_tp_shard_proj,
)
from vllm.models.deepseek_v41.common.ops import (
    combine_topk_swa_indices,
    dequantize_and_gather_k_cache,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)


@dataclass(frozen=True)
class _TokenShard:
    """This rank's SP chunk of ``rows_per_rank`` rows from ``chunk_start``, and
    the prefill rows ``[start, end)`` of it that run token-parallel.

    Decode tokens come first in the batch, so on a mixed step the chunk may
    open with ``num_own_decode`` decode rows, which run head-parallel.
    """

    chunk_start: int
    start: int
    end: int
    rows_per_rank: int
    num_decode_tokens: int = 0
    # True when q / qr were already computed for the shard rows only.
    q_is_shard_local: bool = False

    @property
    def num_own_decode(self) -> int:
        return max(
            min(self.chunk_start + self.rows_per_rank, self.num_decode_tokens)
            - self.chunk_start,
            0,
        )


@dataclass
class _DecodeRows:
    """The head-parallel decode tokens ``[0, num_decode_tokens)`` of a mixed
    step: their local-head query, then the attention output."""

    q: torch.Tensor | None = None
    out: torch.Tensor | None = None


@dataclass(frozen=True)
class TPWeightViews:
    """This rank's head slice of the replicated attention weights, for the
    head-parallel (non token-parallel) steps."""

    wq_b: nn.Module
    wo_a_weight: torch.Tensor  # (local groups, K, N / groups) bmm layout
    wo_a_scale: torch.Tensor
    wo_b: nn.Module
    attn_sink: torch.Tensor  # (n_local_heads,)
    # fused_wqa_wkv split into its q_a and wkv rows (own-rows projections).
    wqa: nn.Module
    wkv: nn.Module


def _shard_proj(proj: nn.Module, dim: int, start: int, size: int) -> nn.Module:
    shard = make_tp_shard_proj(proj, dim, start, size)
    if shard is None:
        raise NotImplementedError(
            f"{proj.prefix}: {type(proj.quant_method).__name__} weights cannot "
            "be sliced into views; token-parallel attention needs them."
        )
    return shard


def build_weight_views(attn) -> None:
    """Build ``attn.tp_weights`` from the replicated weights.

    Call once at load time, after the per-layer quant finalize (the views
    follow the layout the kernels settled on).
    """
    rank = get_tensor_model_parallel_rank()
    heads, groups = attn.n_local_heads, attn.n_local_groups
    q_size = heads * attn.head_dim
    o_size = groups * attn.o_lora_rank
    g0 = rank * groups
    wo_b = _shard_proj(attn.wo_b, DIM_IN, rank * o_size, o_size)
    # A K-slice of the [N, K] weight keeps the full row pitch, which the
    # SYCL-TLA MXFP8 GEMM re-copies on every decode call; densify it once.
    if not wo_b.weight.is_contiguous():
        wo_b.weight = wo_b.weight.contiguous()
    attn.tp_weights = TPWeightViews(
        wq_b=_shard_proj(attn.wq_b, DIM_OUT, rank * q_size, q_size),
        wo_a_weight=attn.wo_a.bmm_weight[g0 : g0 + groups],
        wo_a_scale=attn.wo_a.bmm_scale[g0 : g0 + groups],
        wo_b=wo_b,
        attn_sink=attn.attn_sink.data[rank * heads : (rank + 1) * heads],
        wqa=_shard_proj(attn.fused_wqa_wkv, DIM_OUT, 0, attn.q_lora_rank),
        wkv=_shard_proj(attn.fused_wqa_wkv, DIM_OUT, attn.q_lora_rank, attn.head_dim),
    )


def _mxfp8(xq: torch.Tensor, xs: torch.Tensor) -> QuantizedActivation:
    return QuantizedActivation(xq, xs, torch.bfloat16, xq.shape, kMxfp8Dynamic)


def _swa_metadata(attn):
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict):
        return None
    return md.get(attn.swa_cache_layer.prefix)


def _token_shard(
    num_tokens: int, num_decode_tokens: int, own_rows: bool = False
) -> _TokenShard:
    world = get_tensor_model_parallel_world_size()
    rows_per_rank = cdiv(num_tokens, world)
    chunk_start = get_tensor_model_parallel_rank() * rows_per_rank
    end = min(chunk_start + rows_per_rank, num_tokens)
    start = min(max(chunk_start, num_decode_tokens), end)
    return _TokenShard(
        chunk_start, start, end, rows_per_rank, num_decode_tokens, own_rows
    )


def _alloc_attn_output(attn, shard: _TokenShard, device) -> torch.Tensor:
    """Full-head output of the chunk rows; the prefill kernel writes
    ``[start, end)``."""
    shape = (shard.rows_per_rank, attn.n_heads, attn.head_dim)
    out = torch.empty(shape, dtype=torch.bfloat16, device=device)
    # Zero the rest: own decode rows (replaced after the projection) and rows
    # past the scheduled tokens.
    swa = _swa_metadata(attn)
    num_scheduled = swa.slot_mapping.shape[0] if swa is not None else 0
    lo = max(shard.start - shard.chunk_start, 0)
    hi = max(min(shard.end, num_scheduled) - shard.chunk_start, lo)
    if lo > 0:
        out[:lo].zero_()
    if hi < shard.rows_per_rank:
        out[hi:].zero_()
    return out


def _rows(x, a: int, b: int):
    if isinstance(x, QuantizedActivation):
        return _mxfp8(x.data[a:b], x.scale[a:b].contiguous())
    return x[a:b].contiguous()


# ---------------------------------------------------------------------------
# Own-rows input projections
# ---------------------------------------------------------------------------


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
    """RMSNorm of q rows [0, q_tokens) and kv rows in a single launch."""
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
    w = tl.load(weight_ptr + block, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(row_in + block, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / SIZE
    rrms = tl.rsqrt(variance + eps)
    y = x * rrms * w
    tl.store(row_out + block, y.to(row_out.dtype.element_ty), mask=mask)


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


def _can_project_own_rows(attn, num_tokens: int) -> bool:
    """Whether OWNROWS applies: every rank has rows and, if the layer has an
    indexer, the indexer will split the same rows across ranks."""
    world = get_tensor_model_parallel_world_size()
    if world <= 1:
        return False
    rows_per_rank = cdiv(num_tokens, world)
    if (world - 1) * rows_per_rank >= num_tokens:
        return False
    indexer = attn.indexer
    if indexer is None:
        return True
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict):
        return False
    idx_md = md.get(indexer.k_cache.prefix)
    if not isinstance(idx_md, DeepseekV32IndexerMetadata):
        return False
    # Short contexts bypass the indexer top-k entirely.
    if (
        idx_md.max_seq_len // indexer.compress_ratio <= indexer.topk_tokens
        and not torch.cuda.is_current_stream_capturing()
    ):
        return True
    op = indexer.indexer_op
    prefill = getattr(idx_md, "prefill", None)
    chunks = getattr(prefill, "chunks", None) if prefill is not None else None
    if not (
        getattr(op, "tp_row_split", False)
        and idx_md.num_decodes == 0
        and idx_md.num_prefills > 0
        and chunks
        and getattr(op, "dcp_world_size", 1) == 1
        and not getattr(op, "use_pcp", False)
        and all(c.pcp_deinterleave_idx is None for c in chunks)
    ):
        return False
    start, end = chunks[0].token_start, chunks[-1].token_end
    return (
        start == 0
        and end <= num_tokens
        and end >= 2 * world
        and cdiv(end, world) == rows_per_rank
    )


def _own_rows_input_projections(attn, x, shard: _TokenShard):
    """q_a for the shard rows and wkv for all rows, then q_norm / kv_norm."""
    weights = attn.tp_weights
    a, b = shard.start, shard.end
    kv_score = None
    indexer_weights = None
    hs = x
    if attn.compressor is not None:
        kv_score = torch.mm(
            hs, attn.compressor.fused_wkv_wgate.weight.T, out_dtype=torch.float32
        )
    if attn.indexer is not None:
        indexer_weights, _ = attn.indexer.weights_proj(hs[a:b])
    xq, xs = xpu_mxfp8_quantize(hs)
    q_a = weights.wqa(_mxfp8(xq[a:b], xs[a:b].contiguous()))
    kv_raw = weights.wkv(_mxfp8(xq, xs))

    qr, kv = _q_kv_rmsnorm(
        q_a, kv_raw, attn.q_norm.weight.data, attn.kv_norm.weight.data, attn.eps
    )
    qr_xq, qr_xs = xpu_mxfp8_quantize(qr)
    qr = QuantizedActivation(qr_xq, qr_xs, qr.dtype, qr.shape, kMxfp8Dynamic)
    return hs, qr, kv, None, kv_score, indexer_weights


# ---------------------------------------------------------------------------
# Patched attention methods
# ---------------------------------------------------------------------------


def token_parallel_forward(attn, positions, x):
    """Attention for this rank's token shard; returns (rows_per_rank, hidden)."""
    num_tokens = positions.shape[0]
    num_decode_tokens = _swa_metadata(attn).num_decode_tokens
    # Own-rows projections would skip the decode rows' qr.
    own_rows = num_decode_tokens == 0 and _can_project_own_rows(attn, num_tokens)
    shard = _token_shard(num_tokens, num_decode_tokens, own_rows)
    if own_rows:
        hs, qr, kv, qr_scale, kv_score, indexer_weights = _own_rows_input_projections(
            attn, x, shard
        )
    else:
        hs = x
        qr_kv, kv_score, indexer_weights = attn._run_parallel_input_projections(x)
        qr, qr_scale, kv = attn._split_qkv_and_norm(qr_kv)

    out = _alloc_attn_output(attn, shard, kv.device)
    decode = _DecodeRows() if num_decode_tokens > 0 else None
    attn._tpa_shard = shard
    attn._tpa_decode = decode
    if own_rows and attn.indexer is not None:
        attn.indexer._tpa_shard = shard
    try:
        attn._prepare_and_attn(
            hs, qr, kv, qr_scale, kv_score, indexer_weights, positions, out
        )
    finally:
        attn._tpa_shard = None
        attn._tpa_decode = None
        if attn.indexer is not None:
            attn.indexer._tpa_shard = None

    rows = shard.rows_per_rank
    chunk_positions = positions[shard.chunk_start : shard.chunk_start + rows]
    if chunk_positions.shape[0] < rows:
        chunk_positions = F.pad(chunk_positions, (0, rows - chunk_positions.shape[0]))
    y = _output_projection(attn, out, chunk_positions)
    if decode is not None:
        assert decode.out is not None
        # Head-parallel partial of every decode row; keep this chunk's rows.
        y_decode = tensor_model_parallel_all_reduce(
            attn._o_proj(decode.out, positions[:num_decode_tokens])
        )
        own = shard.num_own_decode
        if own > 0:
            y[:own] = y_decode[shard.chunk_start : shard.chunk_start + own]
    return y


def _output_projection(attn, o, positions):
    """Full-head inverse RoPE + wo_a + wo_b for the shard rows."""
    groups = attn.n_groups
    o_fp8, o_scale = xpu_ops.deepseek_inv_rope_fp8_quant(
        o,
        positions,
        attn.rotary_emb.cos_sin_cache,
        n_groups=groups,
        heads_per_group=attn.n_heads // groups,
        nope_dim=attn.nope_head_dim,
        rope_dim=attn.rope_head_dim,
        use_mxfp8=True,
    )
    z = torch.ops.vllm.xpu_fp8_bmm(
        o_fp8,
        attn.wo_a.bmm_weight,
        torch.bfloat16,
        o_scale,
        attn.wo_a.bmm_scale,
        None,
    )
    return attn.wo_b(z.transpose(0, 1).flatten(1).contiguous())


def wq_b_proj(attn, qr, qr_scale=None) -> torch.Tensor:
    """Full-head wq_b for the shard rows (``attn._tpa_shard`` is set); on a
    mixed step also the local-head wq_b of the decode rows."""
    shard = attn._tpa_shard
    decode = attn._tpa_decode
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


def qnorm_rope_kv_insert(attn, q, kv, positions, attn_metadata) -> torch.Tensor:
    """Insert the KV of all tokens; RoPE q only for the shard rows (and, on a
    mixed step, the decode rows' local-head q)."""
    shard = attn._tpa_shard
    a, b, d = shard.start, shard.end, shard.num_decode_tokens
    q = q.reshape(-1, attn.n_heads, attn.head_dim)
    swa = attn_metadata.get(attn.swa_cache_layer.prefix)
    cache = attn.swa_cache_layer.kv_cache
    cache2d = cache.view(cache.shape[0], -1)
    slot = swa.slot_mapping
    n = slot.shape[0]
    cos_sin = attn.rotary_emb.cos_sin_cache

    def insert(q_rows, s, e, num_heads):
        return xpu_ops.qnorm_rope_kv_quant_insert(
            q_rows,
            kv[s:e],
            cache2d,
            slot[s:e],
            positions[s:e],
            cos_sin,
            num_heads,
            attn.eps,
            swa.block_size,
            apply_q_norm=False,
            kv_mxfp8=attn.kv_mxfp8,
        )

    # The decode rows' KV goes in with their q below.
    if n > d:
        insert(kv.new_empty((n - d, 1, attn.head_dim)), d, n, 1)
    decode = attn._tpa_decode
    if decode is not None:
        assert decode.q is not None
        decode.q = insert(
            decode.q.view(d, attn.n_local_heads, attn.head_dim),
            0,
            d,
            attn.n_local_heads,
        )
    e = min(b, n)
    if e <= a:
        return q
    return insert(q[: e - a], a, e, attn.n_heads)


def forward_mqa(attn, q, output, attn_metadata) -> None:
    """Sparse MLA prefill for the shard rows; head-parallel decode for the
    decode rows of a mixed step."""
    compressed_md = (
        attn_metadata.get(attn.compressed_cache_prefix)
        if attn.compressed_cache_prefix is not None
        else None
    )
    swa_md = attn_metadata.get(attn.swa_cache_layer.prefix)
    swa_only = attn.compress_ratio == 0
    kv_cache = None if swa_only else attn._compressed_kv_cache()
    _sparse_prefill(
        attn, q, kv_cache, output, compressed_md, swa_md, swa_only, attn._tpa_shard
    )
    decode = attn._tpa_decode
    if decode is not None:
        assert decode.q is not None
        decode.out = decode.q.new_empty(decode.q.shape)
        attn._forward_decode(
            decode.q, kv_cache, decode.out, compressed_md, swa_md, swa_only
        )


def _sparse_prefill(
    attn, q, kv_cache, output, attn_metadata, swa_metadata, swa_only, shard: _TokenShard
):
    """Prefill sparse MLA for query rows ``[shard.start, shard.end)`` only.

    Same chunk plan and KV gather as the default prefill; ``q`` is indexed
    relative to ``shard.start`` and ``output`` to ``shard.chunk_start``.
    """
    num_decodes = swa_metadata.num_decodes
    num_decode_tokens = swa_metadata.num_decode_tokens
    num_prefill_tokens = swa_metadata.num_prefill_tokens
    seq_lens = swa_metadata.prefill_seq_lens
    gather_lens = swa_metadata.prefill_gather_lens
    query_start_loc = swa_metadata.query_start_loc
    query_start_loc_cpu = swa_metadata.query_start_loc_cpu
    prefill_token_base = int(query_start_loc_cpu[num_decodes])
    # Shard rows relative to the first prefill token, like qs / qe below.
    a, b = shard.start - prefill_token_base, shard.end - prefill_token_base
    out_base = shard.chunk_start - prefill_token_base
    topk_indices = attn.topk_indices_buffer[
        num_decode_tokens : num_decode_tokens + num_prefill_tokens
    ]
    top_k = 0 if swa_only else topk_indices.shape[-1]
    chunk_plan = swa_metadata.get_prefill_chunk_plan(
        compress_ratio=attn.compress_ratio,
        prefill_chunk_size=attn.PREFILL_CHUNK_SIZE,
        has_compressed=not swa_only,
    )
    swa_k_cache = attn.swa_cache_layer.kv_cache
    workspace = current_workspace_manager()
    attn_sink = attn.attn_sink
    for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
        chunk_size = chunk_end - chunk_start
        req_slice = slice(num_decodes + chunk_start, num_decodes + chunk_end)
        qs = int(query_start_loc_cpu[req_slice.start] - prefill_token_base)
        qe = int(query_start_loc_cpu[req_slice.stop] - prefill_token_base)
        s, e = max(qs, a), min(qe, b)
        if s >= e:
            continue
        kv_buf, ci_out, cl_out = workspace.get_simultaneous(
            ((chunk_size, chunk_M, q.shape[-1]), torch.bfloat16),
            *attn._combined_index_workspace(top_k),
        )
        if not swa_only:
            dequantize_and_gather_k_cache(
                kv_buf,
                kv_cache,
                seq_lens=seq_lens[chunk_start:chunk_end] // attn.compress_ratio,
                gather_lens=None,
                block_table=attn_metadata.block_table[req_slice],
                block_size=attn_metadata.block_size // attn.compress_ratio,
                offset=0,
            )
        dequantize_and_gather_k_cache(
            kv_buf,
            swa_k_cache,
            seq_lens=seq_lens[chunk_start:chunk_end],
            gather_lens=gather_lens[chunk_start:chunk_end],
            block_table=swa_metadata.block_table[req_slice],
            block_size=swa_metadata.block_size,
            offset=chunk_N,
        )
        combined_indices, combined_lens = combine_topk_swa_indices(
            topk_indices[qs:qe],
            query_start_loc[req_slice.start : req_slice.stop + 1],
            seq_lens[chunk_start:chunk_end],
            gather_lens[chunk_start:chunk_end],
            attn.window_size,
            attn.compress_ratio,
            top_k,
            chunk_M,
            chunk_N,
            out=(ci_out[: qe - qs], cl_out[: qe - qs]),
        )
        xpu_ops.sparse_mla_prefill(
            q=q[s - a : e - a],
            kv=kv_buf.view(-1, 1, q.shape[-1]),
            indices=combined_indices[s - qs : e - qs].unsqueeze(1),
            sm_scale=attn.scale,
            d_v=q.shape[-1],
            topk_length=combined_lens[s - qs : e - qs],
            output=output[s - out_base : e - out_base],
            attn_sink=attn_sink,
        )


def indexer_forward_q_own_rows(indexer, original_forward_q):
    """Wrap one indexer instance's ``forward_q`` so that, while
    ``indexer._tpa_shard`` is set, it projects only the shard rows."""

    def forward_q(qr, qr_scale, indexer_weights, positions, rotary_emb):
        shard = getattr(indexer, "_tpa_shard", None)
        if shard is not None:
            a, b = shard.start, shard.end
            num_own = b - a
            if isinstance(qr, QuantizedActivation):
                if qr.data.shape[0] != num_own:
                    qr = QuantizedActivation(
                        qr.data[a:b],
                        qr.scale[a:b].contiguous(),
                        qr.orig_dtype,
                        (num_own, qr.data.shape[1]),
                        qr.quant_key,
                    )
            elif qr.shape[0] != num_own:
                qr = qr[a:b].contiguous()
            if indexer_weights.shape[0] != num_own:
                indexer_weights = indexer_weights[a:b]
            if positions.shape[0] != num_own:
                positions = positions[a:b]
        return original_forward_q(qr, qr_scale, indexer_weights, positions, rotary_emb)

    return forward_q


def has_prefills(attn) -> bool:
    """Token-parallel attention runs on steps with prefills."""
    swa = _swa_metadata(attn)
    return swa is not None and swa.num_prefills > 0
