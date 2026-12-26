# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom Sparse Attention Indexer layers."""

import math
import os
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn

import vllm.envs as envs
from vllm import _cpu_ops as cpu_ops
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CUDAGraphMode,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask as _apply_candidate_mask,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks as _select_candidate_blocks,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    sparse_candidate_topk,
)
from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
    fused_mqa_topk_chunk,
    fused_mqa_topk_key_scales,
    fused_mqa_topk_prefill,
    get_fused_mqa_topk_workspaces,
    use_fused_mqa_topk,
)
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.model_executor.layers.indexer_topk import (
    RADIX_TOPK_WORKSPACE_SIZE,
    deep_select_topk,
    get_indexer_topk,
)
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.dequant_linear import bf16_linear
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
    get_fp8_min_max,
)
from vllm.model_executor.utils import storage_view
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    get_mqa_logits_metadata,
    get_paged_mqa_logits_metadata,
    has_deep_gemm,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.import_utils import has_cutedsl, mayiuse_deepklox
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    dense_logits_rows,
)
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.attention.ops import k31_idx_dx as _k31_idx_dx
from vllm.v1.attention.ops import k31_idx_gather as _k31_idx_gather
from vllm.v1.attention.ops import k31_idx_rs as _k31_idx_rs
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_direct import (
        DirectDCPTopKWorkspace,
    )
    from vllm.v1.attention.ops.dcp_shardq.context import DcpShardQContext

if current_platform.is_xpu():
    from vllm._xpu_ops import xpu_ops

logger = init_logger(__name__)


# [Kimi K3] begin pf lane: PF-IDX.
# Cost-balanced DeepGEMM schedule for the dense prefill
# logits calls: bit-identical logits; removes the one-Q-block-per-SM wave
# quantization and the per-call floor of short tail calls (1 GPU GB300:
# -13.8..-14.0% logits time at 131k / 262k x 2048 rows). Gate:
# VLLM_K31_IDX_SCHED=1 / 0 wins, default ON for K31P_POOL_ROLE=prefill only
# (vllm/k31_pool.py), and only where the SM100 MX-scale MQA logits kernel runs
# (mqa_logits_use_mx_scales(): FP8 and MXFP4 indexer caches alike). Their
# same-server toggle file (vllm.k31_toggles) is not ported.
def _k31_idx_sched_on() -> bool:
    from vllm import k31_pool

    v = os.environ.get("VLLM_K31_IDX_SCHED")
    if v is None or v == "":
        return k31_pool.PREFILL_POOL
    return v == "1"


def _k31_idx_schedule(chunk, sub, rows_ks, rows_ke, num_kv_tokens, num_heads):
    """The chunk's sub-call schedule, built once per step and shared by every
    DSA layer (the chunk metadata is rebuilt each step; same ks / ke / keys)."""
    if not (_k31_idx_sched_on() and mqa_logits_use_mx_scales()):
        return None
    key = (sub, int(rows_ks.shape[0]), int(num_kv_tokens))
    cache = chunk.k31_idx_sched
    if cache is None:
        cache = chunk.k31_idx_sched = {}
    if key in cache:
        return cache[key]
    meta = get_mqa_logits_metadata(rows_ks, rows_ke, num_kv_tokens, num_heads)
    if not torch.cuda.is_current_stream_capturing():
        cache[key] = meta
    return meta


# [Kimi K3] end pf lane



# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.
MXFP4_BLOCK_SIZE = 32


def _assert_cutedsl_dcp_merge_supported(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    k: int,
) -> None:
    # The DCP merge only supports the CuteDSL path (Triton pack kernel + CuteDSL
    # stable-topk selector); there is no PyTorch fallback. The first cut targets
    # Blackwell/Hopper with index_topk in (512, 1024, 2048) (the selector's radix
    # sizing); the Triton pack itself has no shape/topk constraints.
    if not has_cutedsl():
        raise RuntimeError(
            "DCP sparse-indexer merge requires CuteDSL; install it or disable DCP."
        )
    if logits.device.type != "cuda":
        raise RuntimeError("DCP sparse-indexer merge requires CUDA tensors.")
    if logits.dtype != torch.float32 or topk_indices.dtype != torch.int32:
        raise RuntimeError(
            "DCP sparse-indexer merge requires fp32 logits and int32 indices."
        )
    if k not in (512, 1024, 2048):
        raise RuntimeError(
            f"DCP sparse-indexer merge requires index_topk in (512, 1024, 2048); "
            f"got {k}."
        )


def _get_direct_dcp_topk_workspace(
    device: torch.device, max_rows: int, topk_tokens: int
) -> "DirectDCPTopKWorkspace | None":
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_direct import (
        get_direct_dcp_topk_workspace,
    )

    # Follows the direct A2A combine it is paired with.
    return get_direct_dcp_topk_workspace(
        get_dcp_group(),
        device,
        max_rows,
        topk_tokens,
        envs.VLLM_USE_DIRECT_DCP_A2A,
    )


def _merge_dcp_topk_global(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
    logits_dtype: torch.dtype = torch.float32,
    num_positions: int | None = None,
    direct_max_rows: int = 0,
) -> None:
    """Merge each DCP rank's local top-K into the global top-K.

    `topk_indices` are this rank's local top-K positions into its 1/N KV
    shard. A token in the global top-K must also be in its owning rank's local
    top-K (at most `topk_tokens - 1` tokens rank globally above it, hence at
    most that many on its own rank), so exchanging only the per-rank local
    candidates is exact -- equivalent to all-gathering the full logit matrix,
    but it ships `dcp_world_size * topk_tokens` candidates instead of the whole
    score row. Overwrites `topk_indices` with global token ids (`-1` for
    padding); the attention backend localizes them back to physical slots per
    rank.
    The selector keys only the score bits that `logits_dtype` (the dtype the
    MQA logits were computed in, before the FP32 upcast) carries and the id
    bits that positions below `num_positions` use.

    Batches of at most `direct_max_rows` rows exchange the candidates over
    symmetric memory instead of an NCCL all-gather (the workspace was created
    by `SparseAttnIndexer`).
    """
    if dcp_world_size <= 1:
        return

    if current_platform.is_rocm():
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
            pack_dcp_candidates,
            select_dcp_candidates,
        )

        packed = pack_dcp_candidates(
            logits, topk_indices, dcp_rank, dcp_world_size, cp_interleave, row_starts
        )
        gathered = get_dcp_group().all_gather(packed, dim=1)
        select_dcp_candidates(gathered, topk_indices)
        return

    # CuteDSL-only path (no PyTorch fallback): Triton-pack each rank's
    # (score, global_id) candidates on-device, all-gather, then the CuteDSL
    # stable-topk selector.
    _assert_cutedsl_dcp_merge_supported(logits, topk_indices, topk_tokens)
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        dcp_topk_score_bits,
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    score_bits = dcp_topk_score_bits(logits_dtype)
    id_bits = 32 if num_positions is None else dcp_topk_id_bits(num_positions)
    if 0 < topk_indices.shape[0] <= direct_max_rows:
        workspace = _get_direct_dcp_topk_workspace(
            topk_indices.device, direct_max_rows, topk_tokens
        )
        assert workspace is not None
        workspace.merge(
            logits, topk_indices, cp_interleave, row_starts, score_bits, id_bits
        )
        return

    packed = torch.empty(
        (*topk_indices.shape, 2),
        dtype=torch.float32,
        device=topk_indices.device,
    )
    pack_dcp_topk_candidates_cutedsl(
        logits,
        topk_indices,
        packed,
        dcp_rank,
        dcp_world_size,
        cp_interleave,
        row_starts,
    )
    # Gather along dim 0 and let the selector read the rank-major
    # [world_size, rows, topk, 2] result: a dim-1 gather would reorder it into
    # [rows, world_size * topk, 2] with a full extra copy.
    gathered = get_dcp_group().all_gather(packed, dim=0)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered.view(dcp_world_size, *packed.shape),
        topk_tokens,
        out=topk_indices,
        score_bits=score_bits,
        id_bits=id_bits,
    )


def dcp_gather_kv_rows(
    local_padded: torch.Tensor,
    deinterleave_idx: torch.Tensor,
    gathered_buf: torch.Tensor,
    out_buf: torch.Tensor,
) -> torch.Tensor:
    """All-gather this rank's KV shard and return it in global token order."""
    gathered = gathered_buf[: get_dcp_group().world_size * local_padded.shape[0]]
    dist.all_gather_into_tensor(
        gathered, local_padded.contiguous(), group=get_dcp_group().device_group
    )
    return torch.index_select(
        gathered, 0, deinterleave_idx, out=out_buf[: deinterleave_idx.shape[0]]
    )


@triton.jit
def _fused_indexer_q_rope_quant_kernel(
    positions,
    q,
    q_s0,
    q_s1,
    cos_sin_cache,
    cos_sin_s0,
    q_fp8,
    q_fp8_s0,
    q_fp8_s1,
    weights,
    weights_s0,
    weights_s1,
    weights_out,
    weights_out_s0,
    weights_out_s1,
    softmax_scale,
    head_scale,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    is_neox: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    offs32 = tl.arange(0, 32)
    offs64 = tl.arange(0, 64)

    pos = tl.load(positions + token)
    cos = tl.load(cos_sin_cache + pos * cos_sin_s0 + offs32).to(tl.float32)
    sin = tl.load(cos_sin_cache + pos * cos_sin_s0 + 32 + offs32).to(tl.float32)
    q_base = q + token * q_s0 + head * q_s1
    out_base = q_fp8 + token * q_fp8_s0 + head * q_fp8_s1

    if is_neox:
        # NeoX layout, x0 = q[0:32], x1 = q[32:64]
        x0 = tl.load(q_base + offs32).to(tl.float32)
        x1 = tl.load(q_base + 32 + offs32).to(tl.float32)
    else:
        # interleaved layout
        # x0 = q[0, 2, 4, ...], x1 = q[1, 3, 5, ...]
        x0 = tl.load(q_base + offs32 * 2).to(tl.float32)
        x1 = tl.load(q_base + offs32 * 2 + 1).to(tl.float32)
    r0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(r0)), tl.max(tl.abs(r1)))

    q_nope = tl.load(q_base + 64 + offs64).to(tl.float32)
    amax = tl.maximum(amax, tl.max(tl.abs(q_nope)))
    scale_raw = tl.maximum(amax, 1e-10) * (1.0 / fp8_max)
    # e8m0 format
    q_scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

    if is_neox:
        tl.store(
            out_base + offs32,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + 32 + offs32,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    else:
        tl.store(
            out_base + offs32 * 2,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + offs32 * 2 + 1,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    tl.store(
        out_base + 64 + offs64,
        tl.clamp(q_nope / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
    )

    weight = tl.load(weights + token * weights_s0 + head * weights_s1).to(tl.float32)
    tl.store(
        weights_out + token * weights_out_s0 + head * weights_out_s1,
        weight * q_scale * softmax_scale * head_scale,
    )


def fused_indexer_q_rope_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
    is_neox: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert current_platform.is_cuda()
    assert q.dtype == torch.bfloat16
    assert q.shape[-1] == 128
    assert cos_sin_cache.shape[-1] == 64
    assert weights.shape == q.shape[:2]

    q_fp8 = torch.empty_like(q, dtype=current_platform.fp8_dtype())
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    fp8_min, fp8_max = get_fp8_min_max()
    _fused_indexer_q_rope_quant_kernel[(q.shape[0], q.shape[1])](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weights.stride(1),
        weights_out,
        weights_out.stride(0),
        weights_out.stride(1),
        softmax_scale,
        head_scale,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        is_neox=is_neox,
        num_warps=1,
    )
    return q_fp8, weights_out


@triton.jit
def _upcast_logits_kernel(src_ptr, dst_ptr, row_ends_ptr, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    end = tl.load(row_ends_ptr + row)
    src_ptr += row.to(tl.int64) * stride
    dst_ptr += row.to(tl.int64) * stride
    for start in range(tl.program_id(1) * BLOCK, end, tl.num_programs(1) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < end
        vals = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offs, vals.to(tl.float32), mask=mask)


def as_fp32_logits(logits: torch.Tensor, row_ends: torch.Tensor) -> torch.Tensor:
    """Upcast BF16 MQA logits for the FP32 top-k kernels.

    Only columns below `row_ends` (int32, one per row) are converted, the
    span the consumers read; DeepGEMM's aligned row stride is kept, with
    storage for whole rows (gvr_2 reads the logits as [rows, stride]).
    """
    if logits.dtype == torch.float32:
        return logits
    num_rows, width = logits.shape
    assert logits.stride(1) == 1
    out = torch.empty(
        (num_rows, max(logits.stride(0), width)),
        dtype=torch.float32,
        device=logits.device,
    )[:, :width]
    if num_rows == 0 or width == 0:
        return out
    assert row_ends.numel() == num_rows and row_ends.dtype == torch.int32
    # About two 8-warp CTAs per SM.
    block = 1024
    ctas = 2 * num_compute_units(logits.device.index)
    splits = min(triton.cdiv(width, block), max(1, ctas // num_rows))
    _upcast_logits_kernel[(num_rows, splits)](
        logits, out, row_ends.contiguous(), logits.stride(0), BLOCK=block, num_warps=8
    )
    return out


def _decode_chunk_ranges(
    rows: int, width: int, budget: int, itemsize: int
) -> list[tuple[int, int]]:
    """Partition independent Q rows under a payload budget of logits whose
    elements take `itemsize` bytes."""
    if budget < 0:
        raise ValueError("Decode logits budget must be nonnegative")
    if not rows or not budget or rows * width * itemsize <= budget:
        return []
    limit = budget // (itemsize * width) // 16 * 16
    if limit < 16:
        raise ValueError("Decode logits budget must fit at least 16 logits rows")
    units = (rows + 15) // 16
    count = (units + limit // 16 - 1) // (limit // 16)
    base, extra = divmod(units, count)
    ranges = []
    start = 0
    # Allocate the largest scratch first so later graph nodes can reuse it.
    for i in range(count):
        end = min(rows, start + 16 * (base + (i < extra)))
        ranges.append((start, end))
        start = end
    return ranges


def _varlen_decode_rows(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    decode: DeepSeekV32IndexerDecodeMetadata,
    max_model_len: int,
    max_seq_len: int,
    topk_backend: str,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    logits_dtype: torch.dtype,
    start: int,
    end: int,
) -> None:
    """The varlen (SM100) decode logits, candidate selection and top-k of rows
    `[start, end)`, with the slice's own DeepGEMM schedule."""
    assert decode.indices is not None
    seq_lens = decode.seq_lens[start:end]
    indices = decode.indices[start:end]
    schedule = decode.schedule_metadata
    if end - start < decode.seq_lens.shape[0]:
        schedule = get_paged_mqa_logits_metadata(
            seq_lens, kv_cache.shape[1], schedule.shape[0] - 1, indices=indices
        )
    logits = fp8_fp4_paged_mqa_logits(
        (q[start:end], q_scale[start:end] if q_scale is not None else None),
        kv_cache,
        weights[start:end],
        seq_lens,
        decode.block_table[start:end],
        schedule,
        max_model_len=max_model_len,
        logits_dtype=logits_dtype,
        indices=indices,
    )
    row_ends = seq_lens.view(-1)
    selector = get_indexer_topk(topk_backend)
    if not selector.takes_bf16_logits(logits, topk_tokens, end - start):
        logits = as_fp32_logits(logits, row_ends)
    if candidate_blocks is not None:
        candidates = candidate_blocks[start:end]
        if candidate_write:
            _select_candidate_blocks(
                logits,
                None,
                row_ends,
                candidates.shape[1],
                candidate_block_size,
                candidates,
                1,
                score_dtype=(
                    torch.float32 if topk_backend in ("auto", "persistent") else None
                ),
            )
        else:
            _apply_candidate_mask(
                logits, None, row_ends, candidates, candidate_block_size, 1
            )
    selector(
        logits,
        seq_lens,
        1,
        topk_indices_buffer[start:end, :topk_tokens],
        topk_tokens,
        max_seq_len,
    )


def _gather_workspace_shapes(
    total_seq_lens: int,
    head_dim: int,
    fp8_dtype: torch.dtype,
    use_fp4_cache: bool,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace. FP8 path: (T, head_dim) fp8 + (T, 4) uint8 fp32
    scales. MXFP4 path: (T, head_dim // 2) uint8 packed mxfp4 +
    (T, head_dim // MXFP4_BLOCK_SIZE) uint8 ue8m0 scales."""
    if use_fp4_cache:
        return (
            ((total_seq_lens, head_dim // 2), torch.uint8),
            ((total_seq_lens, head_dim // MXFP4_BLOCK_SIZE), torch.uint8),
        )
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def dcp_decode_logits_width(
    max_model_len: int, dcp_world_size: int, cp_kv_cache_interleave_size: int
) -> int:
    """Logits columns a decode row can use on one rank.

    Under DCP each rank scores only the KV it holds, so its decode context
    lengths are local (`get_dcp_local_seq_lens`): at most
    `cdiv(max_model_len, dcp_world_size * interleave) * interleave` tokens.
    """
    if dcp_world_size <= 1:
        return max_model_len
    interleave = cp_kv_cache_interleave_size
    return cdiv(max_model_len, dcp_world_size * interleave) * interleave


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D `[num_blocks, block_size, 1, head_width]` view expected by
    DeepGEMM, from the 3D indexer kv-cache allocation."""
    if use_fp4_cache:
        assert kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8
        num_blocks, block_size, _ = kv_cache.shape
        page_bytes = int(kv_cache.stride(0))
        fp4_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
        return torch.as_strided(
            kv_cache,
            size=(num_blocks, block_size, 1, fp4_bytes),
            stride=(page_bytes, fp4_bytes, fp4_bytes, 1),
        )
    return kv_cache.unsqueeze(-2)


def dcp_shardq_context(
    forward_context, k_cache_prefix: str
) -> "tuple[str, DcpShardQContext] | None":
    """The MLA layer and gathered context of a DCP ShardQ step whose MLA
    layer this indexer cache follows (`shardq_layer_name`), or None."""
    k_cache = forward_context.no_compile_layers.get(k_cache_prefix)
    mla_layer_name = getattr(k_cache, "shardq_layer_name", "")
    if not mla_layer_name:
        return None
    mla_metadata = forward_context.attn_metadata[mla_layer_name]
    assert isinstance(mla_metadata, MLACommonMetadata)
    gathered_context = mla_metadata.dcp_gathered_context
    if gathered_context is None:
        return None
    return mla_layer_name, gathered_context


def should_skip_indexer_scoring(
    mla_metadata: object, cudagraph_runtime_mode: CUDAGraphMode
) -> bool:
    """Whether the indexer can skip scoring because the main MLA runs a pure
    prefill on dense MHA, which does not read the top-k indices.

    The indexer and main MLA may classify the same short extend differently
    because they use independent decode thresholds, so this takes the main MLA
    metadata. The indexer K cache must still be written.
    """
    prefill = getattr(mla_metadata, "prefill", None)
    return (
        cudagraph_runtime_mode != CUDAGraphMode.FULL
        and getattr(prefill, "route", None) is SparseMLAPrefillRoute.DENSE_MHA
        and getattr(mla_metadata, "num_decode_tokens", -1) == 0
        and not torch.cuda.is_current_stream_capturing()
    )


# [Kimi K3] begin pf lane: IDX-RS / IDX-DX / DX-M (PF-IDX2, IDX-DEV,
# DX-M; vllm/v1/attention/ops/k31_idx_rs.py, k31_idx_dx.py)
class _K31RsLayer:
    """One DSA layer's IDX-RS state (PF-IDX2; vllm/v1/attention/ops/k31_idx_rs.py)."""

    def __init__(self, plan):
        self.plan = plan
        self.slabs = {}
        self.recv = {}
        self.donation = plan.my_donation()
        self.rows = None  # donor: donated batch rows [r0, r1)
        self.local = False  # donor could not ship: it scores every row itself and discards the returns
        self.epoch = 0  # IDX-DX
        self.ev = None
        self.recv = None
        self.merge = None  # DX-M (k31_idx_dx.Merge): this helper's donated rows ride its own fused call
        self.don_min = None  # host lower bound on this helper's donated rows' visible keys (TOPK-RACE guard)

    def skip(self, chunk) -> tuple[int, int] | None:
        """Chunk-relative rows [a, b) this donor leaves to its helpers."""
        if self.rows is None or self.local:
            return None
        a = max(self.rows[0], chunk.token_start)
        b = min(self.rows[1], chunk.token_end)
        if a >= b:
            return None
        return a - chunk.token_start, b - chunk.token_start


def _k31_rows_ends(chunks, r0: int, r1: int) -> torch.Tensor | None:
    """Visible-key ends (relative to the row's first key) of batch rows [r0, r1), from the chunk metadata."""
    parts = []
    r = r0
    for ch in chunks:
        a, b = max(r, ch.token_start), min(r1, ch.token_end)
        if a < b and a == r:
            i0, i1 = a - ch.token_start, b - ch.token_start
            parts.append(ch.cu_seqlen_ke[i0:i1] - ch.cu_seqlen_ks[i0:i1])
            r = b
    if r != r1:
        return None
    return parts[0].contiguous() if len(parts) == 1 else torch.cat(parts)


def _k31_rs_begin(plan, prefill_metadata, kv_cache, q_quant, weights, fused_ok: bool) -> _K31RsLayer:
    """IDX-RS phase A (IDX-DX device exchange when the plan says so, else v1.6's NCCL broadcast)."""
    if plan.dx:
        return _k31_dx_begin(plan, prefill_metadata, kv_cache, q_quant, weights, fused_ok)
    return _k31_rs_begin_nccl(plan, prefill_metadata, kv_cache, q_quant, weights, fused_ok)


def _k31_rs_end(st: _K31RsLayer | None, topk_indices_buffer: torch.Tensor, topk_tokens: int) -> None:
    if st is not None and st.plan.dx:
        _k31_dx_end(st, topk_indices_buffer, topk_tokens)
    else:
        _k31_rs_end_nccl(st, topk_indices_buffer, topk_tokens)


def _k31_takes_fused(c, topk: int) -> bool:
    """Whether the chunk loop scores prefill chunk `c` with the fused kernel."""
    return fused_mqa_topk_chunk(
        c.max_seqlen_k,
        c.max_local_total_seq_lens,
        topk,
        c.token_end - c.token_start,
        dense_logits_rows(c.max_seqlen_k),
    )


def _k31_donor_chunk(plan, dn, prefill_metadata, fused_ok: bool, topk: int):
    """The donor request's prefill chunk and its index there, or (None, -1) (local
    fallback). A chunk that takes the dense path stays local: helpers score with the
    fused kernel, whose fp24 ranking can break ties differently."""
    if prefill_metadata is None or not fused_ok:
        return None, -1
    for c in prefill_metadata.chunks:
        if c.req_start <= dn.batch_idx < c.req_stop and c.seq_lens_cpu is not None:
            j = dn.batch_idx - c.req_start
            if (
                c.seq_lens_cpu[j] == dn.keys
                and c.q_starts_cpu[j + 1] - c.q_starts_cpu[j] == dn.n
                and _k31_takes_fused(c, topk)
            ):
                return c, j
            return None, -1
    return None, -1


def _k31_dx_begin(plan, prefill_metadata, kv_cache, q_quant, weights, fused_ok: bool) -> _K31RsLayer:
    """IDX-DX (IDX-DEV; vllm/v1/attention/ops/k31_idx_dx.py) phase A, no c10d: the donor gathers its request's
    keys into its symmetric SEND slab, packs the donated rows and writes KEYS = epoch into each helper (stream memops);
    a helper starts its side-stream copy-engine pull (overlaps its own rows). Bystanders do nothing."""
    dx = _k31_idx_rs.DX
    st = _K31RsLayer(plan)
    st.epoch = plan.next_epoch()
    dn = st.donation
    mine = plan.my_parts()
    if dn is None and not mine:
        return st
    if dn is not None:
        K = dn.keys
        keys, scales, rows = dx.send_views(K, dn.parts)
        ch, j = _k31_donor_chunk(plan, dn, prefill_metadata, fused_ok, dx.topk)
        if ch is not None:
            tok0 = ch.q_starts_cpu[j]
            plan.donor_token_start = tok0
            st.rows = (tok0 + dn.t_first, tok0 + dn.n)
            if plan.ends_cache is None:  # once per step: the rows' key ends are the same in every DSA layer
                cache = {}
                for _, t0, t1 in dn.parts:
                    e = _k31_rows_ends(prefill_metadata.chunks, tok0 + t0, tok0 + t1)
                    if e is None:
                        cache = None
                        break
                    cache[t0] = e
                plan.ends_cache = cache if cache is not None else {}
            st.local = len(plan.ends_cache) != len(dn.parts)
        else:
            st.local = True
        if not st.local:
            s8 = torch.empty(K, 4, dtype=torch.uint8, device=q_quant.device)
            cu = torch.zeros(2, dtype=torch.int32, device=q_quant.device)  # [0, K] without a host copy
            cu[1:].fill_(K)
            ops.cp_gather_indexer_k_quant_cache(kv_cache, keys, s8, ch.block_table[j : j + 1], cu)
            scales.copy_(fused_mqa_topk_key_scales(s8))
            for _, t0, t1 in dn.parts:
                qq, ww, ee = rows[t0]
                r0 = tok0 + t0
                qq.copy_(q_quant[r0 : r0 + (t1 - t0)].view(qq.shape))
                ww.copy_(weights[r0 : r0 + (t1 - t0)].view(ww.shape))
                ee.copy_(plan.ends_cache[t0])
        else:
            # Helpers still pull and score (stale SEND bytes, in bounds); the donor scores every row itself and
            # drops the returns. The epochs stay agreed, so nothing waits on a flag that never comes.
            logger.warning_once("IDX-DX: donor request not in a fused prefill chunk; scoring locally")
        dx.donor_signal(st.epoch, dn.parts)
    if mine:
        dons = [(d.donor, d.keys, d.parts, d.t_first) for d in plan.donations
                if any(p[0] == plan.rank for p in d.parts)]
        mr = _k31_idx_dx.dxm_min_rows()
        ch = (_k31_dxm_chunk(prefill_metadata, fused_ok, dx.topk)
              if mr and sum(t1 - t0 for _, t0, t1 in mine) >= mr else None)
        # donated row t of a request with c computed tokens sees c + t + 1 keys (TOPK-RACE split guard bound)
        st.don_min = min(d.c + t0 + 1 for d in plan.donations for h, t0, _ in d.parts if h == plan.rank)
        if ch is not None and _k31_idx_dx.merge_fits(ch.max_local_total_seq_lens, ch.token_end - ch.token_start, dons,
                                                       plan.rank):
            # DX-M: pull straight into the merged buffers; the chunk loop runs one call over [donated | own] rows
            st.merge = _k31_idx_dx.Merge(dx, st.epoch, dons, ch.max_local_total_seq_lens,
                                         ch.token_end - ch.token_start, ch,
                                         own_min=getattr(ch, "min_seqlen_k", 0) or None, don_min=st.don_min)
            _k31_idx_rs.STATS["dxm"] = _k31_idx_rs.STATS.get("dxm", 0) + 1
        else:
            st.ev, st.recv = dx.helper_pull(st.epoch, dons)
            _k31_idx_rs.STATS["dxsep"] = _k31_idx_rs.STATS.get("dxsep", 0) + 1
    return st


def _k31_dxm_chunk(prefill_metadata, fused_ok: bool, topk: int):
    """DX-M: the helper's merge chunk = its last prefill chunk that takes the fused kernel (the pull then has the
    earlier chunks to hide under), or None (no fused chunk: IDX-DX's separate donated call)."""
    if prefill_metadata is None or not fused_ok:
        return None
    for c in reversed(prefill_metadata.chunks):
        rows = c.token_end - c.token_start
        if c.local_total_seq_lens <= 0 or rows <= 0 or c.pcp_deinterleave_idx is not None:
            continue
        if _k31_takes_fused(c, topk):
            return c
    return None


def _k31_dx_end(st: _K31RsLayer, topk_indices_buffer: torch.Tensor, topk_tokens: int) -> None:
    """IDX-DX phase B: a helper scores the donated rows (output = the donor's IDX rows, remote stores) and writes
    IDX = epoch into the donor; a donor waits for every helper, then copies its IDX rows into its top-k buffer."""
    dx = _k31_idx_rs.DX
    plan = st.plan
    mine = plan.my_parts()
    if st.merge is not None:
        # DX-M: the merge chunk's call already scored, pushed and signalled; else score the donated rows alone now
        assert topk_tokens == dx.topk, (topk_tokens, dx.topk)
        if st.merge.finish(fused_mqa_topk_prefill):
            _k31_idx_rs.STATS["dxm_fb"] = _k31_idx_rs.STATS.get("dxm_fb", 0) + 1
        st.merge = None
        # DX-M pushed the donated rows and wrote IDX = epoch at each donor from the SIDE stream, with a
        # 1-CTA signal kernel (k31_idx_dx._dx_signal: cross-node fabric flags cannot take cuStreamWriteValue64).
        # Join it here, before this layer's attention / MegaMoE: otherwise the main stream can launch the MoE, a
        # persistent all-SM kernel that spins until the donor (its EP peer) arrives, before the signal kernel gets
        # an SM. The donor then waits for IDX forever (stream memop) and never reaches the MoE: a cross-rank
        # deadlock (maxt issue 5, PP4xDEP2 smoke P stall). Same work, stream order only: bit-exact.
        if _k31_idx_dx.side_join():
            torch.cuda.current_stream(dx.device).wait_stream(dx.side)
    elif mine:
        assert topk_tokens == dx.topk, (topk_tokens, dx.topk)
        torch.cuda.current_stream().wait_event(st.ev)
        for dn, t0, t1 in mine:
            keys, scales, rows = st.recv[dn.donor]
            qq, ww, ee = rows[t0]
            stz = torch.zeros(t1 - t0, dtype=torch.int32, device=qq.device)
            o = dx.helper_out(dn.donor, t0 - dn.t_first, t1 - t0)
            o[:, 0].fill_(-1)  # TOPK-RACE census: unwritten rows keep slot 0 = -1
            _k31_idx_dx.fused_call(fused_mqa_topk_prefill, qq, keys, scales, ww, stz, ee, o, min_visible=dn.c + t0 + 1)
        dx.helper_signal(st.epoch, [dn.donor for dn, _, _ in mine])
    dn = st.donation
    if dn is not None:
        m = dn.n - dn.t_first
        dst = None
        tmp = None
        if not st.local:
            r0 = plan.donor_token_start + dn.t_first
            dst = topk_indices_buffer[r0 : r0 + m, :topk_tokens]
            if not dst.is_contiguous():
                tmp, dst = dst, torch.empty(m, topk_tokens, dtype=torch.int32, device=dst.device)
        dx.donor_collect(st.epoch, dn.parts, dst)
        if tmp is not None:
            tmp.copy_(dst)


def _k31_rs_begin_nccl(plan, prefill_metadata, kv_cache, q_quant, weights, fused_ok: bool) -> _K31RsLayer:
    """IDX-RS phase A: donors gather + broadcast their request's keys; donated rows' q / weights / ends to helpers."""
    st = _K31RsLayer(plan)
    dn = st.donation
    my_keys = None
    ends = {}
    device = q_quant.device
    if dn is not None:
        K = dn.keys
        # [keys | scales | donated rows' q / w / ends]: phase A fills the tail (local: never read)
        buf = torch.empty(_k31_idx_rs.donor_bytes(dn, q_quant, weights), dtype=torch.uint8, device=device)
        ch = None
        if prefill_metadata is not None and fused_ok:
            for c in prefill_metadata.chunks:
                if c.req_start <= dn.batch_idx < c.req_stop and c.seq_lens_cpu is not None:
                    ch = c
                    break
        j = dn.batch_idx - ch.req_start if ch is not None else -1
        if ch is not None and ch.seq_lens_cpu[j] == K and (
            ch.q_starts_cpu[j + 1] - ch.q_starts_cpu[j] == dn.n
        ):
            tok0 = ch.q_starts_cpu[j]
            plan.donor_token_start = tok0
            st.rows = (tok0 + dn.t_first, tok0 + dn.n)
            if plan.ends_cache is None:  # once per step: the rows' key ends are the same in every DSA layer
                cache = {}
                for _, t0, t1 in dn.parts:
                    e = _k31_rows_ends(prefill_metadata.chunks, tok0 + t0, tok0 + t1)
                    if e is None:
                        cache = None
                        break
                    cache[t0] = e
                plan.ends_cache = cache if cache is not None else {}
            if len(plan.ends_cache) != len(dn.parts):
                st.local = True
            ends = plan.ends_cache
            if not st.local:
                k8 = buf[: K * 128].view(torch.float8_e4m3fn).view(K, 128)
                s8 = torch.empty(K, 4, dtype=torch.uint8, device=device)
                cu = torch.zeros(2, dtype=torch.int32, device=device)  # [0, K] without a host copy
                cu[1:].fill_(K)
                ops.cp_gather_indexer_k_quant_cache(kv_cache, k8, s8, ch.block_table[j : j + 1], cu)
                buf[K * 128 : K * 132].view(torch.float32).copy_(fused_mqa_topk_key_scales(s8))
        else:
            st.local = True
        if st.local:
            # Keep the collectives' shapes: ship zeros, score every row here, drop the returns.
            plan.donor_token_start = 0
            logger.warning_once("IDX-RS: donor request not found in the prefill chunks; scoring locally")
        my_keys = {"buf": buf}

    def ends_fn(t0, t1):
        if st.local:
            return torch.zeros(t1 - t0, dtype=torch.int32, device=device)
        return ends[t0]

    st.slabs, st.recv = _k31_idx_rs.phase_a(plan, my_keys, q_quant, weights, ends_fn, device)
    return st


def _k31_rs_end_nccl(st: _K31RsLayer | None, topk_indices_buffer: torch.Tensor, topk_tokens: int) -> None:
    """IDX-RS: helpers score the donated rows, then phase B returns the indices to the donors."""
    if st is None:
        return
    plan = st.plan
    outs = _k31_idx_rs.helper_score(plan, st.slabs, st.recv, topk_tokens, fused_mqa_topk_prefill)
    dn = st.donation
    copies = []

    def dst(t0, t1):
        m = t1 - t0
        if st.local:
            return torch.empty(m, topk_tokens, dtype=torch.int32, device=topk_indices_buffer.device)
        r0 = plan.donor_token_start + t0
        view = topk_indices_buffer[r0 : r0 + m, :topk_tokens]
        if view.is_contiguous():
            return view
        tmp = torch.empty(m, topk_tokens, dtype=torch.int32, device=view.device)
        copies.append((view, tmp))
        return tmp

    _k31_idx_rs.phase_b(plan, outs, dst)
    for view, tmp in copies:
        view.copy_(tmp)


def _k31_fused_keep(q, k, scales, w, ks, ke, out, a: int, b: int, mv: int | None = None) -> None:
    """The fused prefill top-k over every row of the chunk except [a, b) (left to IDX-RS helpers). mv: the chunk's
    host lower bound on visible keys (TOPK-RACE split guard; None = unknown)."""
    R = q.shape[0]
    f = lambda *x: _k31_idx_dx.fused_call(fused_mqa_topk_prefill, *x, min_visible=mv)  # noqa: E731
    if a > 0 and b >= R:
        f(q[:a], k, scales, w[:a], ks[:a], ke[:a], out[:a])
    elif a <= 0 and b < R:
        f(q[b:], k, scales, w[b:], ks[b:], ke[b:], out[b:])
    elif a > 0:
        cat = lambda t: torch.cat([t[:a], t[b:]])  # noqa: E731
        o = torch.empty(R - (b - a), out.shape[1], dtype=out.dtype, device=out.device)
        o[:, 0].fill_(-1)
        f(cat(q), k, scales, cat(w), cat(ks), cat(ke), o)
        out[:a].copy_(o[:a])
        out[b:].copy_(o[a:])


# [Kimi K3] end pf lane: IDX-RS


@eager_break_during_capture
def sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    fp4_dtype = torch.uint8 if current_platform.is_xpu() else torch.int8
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    xpu_sparse_consumer = (
        candidate_blocks is not None
        and not candidate_write
        and use_fp4_cache
        and current_platform.is_xpu()
        and xpu_ops.has_deepklox_sparse_mqa_logits()
    )

    fused_mqa_topk = use_fused_mqa_topk(
        query_shape=q_quant.shape[1:],
        topk=topk_tokens,
        fp4_cache=use_fp4_cache,
        full_context=use_pcp or dcp_world_size == 1,
        candidate_selection=candidate_blocks is not None,
    )

    # DeepSelect ranks BF16 decode logits directly; other top-k backends and
    # the DCP merge read an FP32 copy.
    fp32_decode_logits = topk_backend != "deep_select" or dcp_world_size != 1

    decode_budget = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * 1024 * 1024
    chunk_decode = (
        decode_budget > 0
        and current_platform.is_device_capability_family(100)
        and not use_pcp
        and dcp_world_size == 1
        and topk_backend in ("auto", "persistent")
        and topk_tokens in (512, 1024, 2048)
    )

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        if _k31_idx_rs.PLAN is not None:
            # IDX-RS: a dummy-batch rank joins every exchange (as a
            # helper when planned, else a bystander).
            k31_rs = _k31_rs_begin(
                _k31_idx_rs.PLAN, None, kv_cache, q_quant, weights, False
            )
            _k31_rs_end(k31_rs, topk_indices_buffer, topk_tokens)
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        profile_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        ]
        if use_pcp and dcp_world_size > 1:
            # The PCP+DCP path takes an all-gather destination and a
            # de-interleaved result.
            gather_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
            )
            profile_specs.extend(gather_spec * 2)
        current_workspace_manager().get_simultaneous(*profile_specs)
        if fused_mqa_topk:
            # Allocate the largest fused_mqa_topk workspaces so they are
            # accounted for (freed again, they overlap the dense logits below).
            get_fused_mqa_topk_workspaces(q_quant.device, q_quant.shape[0])

        # Decode rows per step: each decode is padded to 1 + speculative tokens.
        # The profiling run sets the vLLM config; other dummy runs may not.
        max_decode_tokens = 0
        if (cfg := get_current_vllm_config_or_none()) is not None:
            max_decode_tokens = min(
                cfg.scheduler_config.max_num_seqs,
                cfg.scheduler_config.max_num_batched_tokens,
            ) * (1 + cfg.num_speculative_tokens)

        # Needed with the fused kernel too: chunks fused_mqa_topk_chunk keeps
        # dense take this path (row-split to stay within the budget).
        # Dummy allocation for the peak logits memory during inference: a
        # prefill chunk's, or the decode logits, which eager and piecewise
        # steps allocate outside the CUDA graph pools. DeepGEMM emits them in
        # `logits_dtype`, each row holding whole KV splits at a 1024-byte
        # stride; an FP32 copy of BF16 logits keeps that stride. The chunk
        # splitter caps prefill logits at the budget in FP32. DeepSelect ranks
        # BF16 logits without the copy, but the bound keeps it for chunks that
        # DeepSelect does not take (e.g. under DCP).
        split_kv = 384 if current_platform.is_device_capability_family(100) else 256
        row_align = math.lcm(split_kv, 1024 // logits_dtype.itemsize)
        copy_bytes = 0 if logits_dtype == torch.float32 else torch.float32.itemsize
        decode_copy_bytes = copy_bytes if fp32_decode_logits else 0
        if chunk_decode:
            # A decode chunk holds at most the budget, read in place by top-k.
            max_decode_tokens = min(
                max_decode_tokens,
                decode_budget // (logits_dtype.itemsize * max_model_len),
            )
            decode_copy_bytes = 0
        decode_width = max_model_len
        if not use_pcp:
            # Decode rows score only this rank's KV shard, as below.
            decode_width = dcp_decode_logits_width(
                max_model_len, dcp_world_size, cp_kv_cache_interleave_size
            )
        prefill_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        max_logits_bytes = max(
            prefill_budget
            // torch.float32.itemsize
            * (logits_dtype.itemsize + copy_bytes),
            max_decode_tokens
            * round_up(decode_width, row_align)
            * (logits_dtype.itemsize + decode_copy_bytes),
        )
        _ = torch.empty(
            max_logits_bytes, dtype=torch.uint8, device=hidden_states.device
        )

        return sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_pcp,
            pcp_shard_decode_requests,
            dense_mha_metadata_layer_name,
            use_fp4_cache,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
        )
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    prefill_metadata = attn_metadata_narrowed.prefill
    # If all prefills are shorter than the compression ratio, chunks are empty:
    # there are no compressed KV entries to score or select with top-k.
    # Skip prefill workspace setup, which calls max() on the chunks and would
    # raise ValueError for an empty list.
    has_prefill = prefill_metadata is not None and bool(prefill_metadata.chunks)
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
    pcp_partitioned = attn_metadata_narrowed.pcp_partitioned

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    # Keep PCP padding so every rank contributes the same all-gather shape.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        # A partitioned slot mapping covers every PCP rank's rows.
        if pcp_partitioned:
            num_tokens //= get_pcp_group().world_size
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        assert k is not None
        k, slot_mapping_for_cache = maybe_gather_indexer_k(
            k,
            slot_mapping,
            num_decode_tokens,
            pcp_partitioned,
            pcp_shard_decode_requests=pcp_shard_decode_requests,
        )
        # scale_fmt can be None, but the function expects str
        assert scale_fmt is not None
        assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
        ops.indexer_k_quant_and_cache(
            k,
            kv_cache,
            slot_mapping_for_cache,
            quant_block_size,
            "mxfp8" if mqa_logits_use_mx_scales() else scale_fmt,
        )
    k31_rs = None
    if _k31_idx_rs.PLAN is not None:
        # IDX-RS phase A (every rank of the DP group, same order).
        # Donations need the fused prefill top-k on a plain (no DCP / PCP /
        # ShardQ) prefill; otherwise the donor scores its rows locally.
        k31_rs = _k31_rs_begin(
            _k31_idx_rs.PLAN,
            prefill_metadata if has_prefill else None,
            kv_cache,
            q_quant,
            weights,
            fused_mqa_topk
            and dcp_world_size == 1
            and not use_pcp
            and has_prefill
            and prefill_metadata.shardq_gather_indices is None,
        )
    dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
    if dense_mha_layer and should_skip_indexer_scoring(
        attn_metadata.get(dense_mha_layer), forward_context.cudagraph_runtime_mode
    ):
        # Deliberately leave the buffer untouched; clearing it would be
        # unnecessary work.
        _k31_rs_end(k31_rs, topk_indices_buffer, topk_tokens)
        return topk_indices_buffer

    # The buffer must be pre-filled with -1 (the "no token" sentinel) before the
    # top-k kernels scatter valid indices into it. On the fused deepseek_v32
    # nvidia path, _fused_norm_rope_kernel already cleared the same
    # [:num_tokens, :topk] region earlier in this forward, so skip the redundant
    # fill.
    if not skip_topk_buffer_clear:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None
        prefill_chunks = prefill_metadata.chunks
        prefill_kv_cache = kv_cache
        prefill_dcp_world_size = dcp_world_size
        indices = prefill_metadata.shardq_gather_indices
        if dcp_world_size > 1 and (
            dcp_shardq := dcp_shardq_context(forward_context, k_cache_prefix)
        ):
            # A DCP ShardQ step scores its prefill tokens over a gathered copy
            # of their keys, as a non-DCP ShardQ step does: no top-k merge
            # across ranks. Its decode tokens keep the DCP decode path.
            mla_layer_name, gathered_context = dcp_shardq
            assert num_decode_tokens == gathered_context.num_decode_tokens
            prefill_kv_cache = gathered_context.gather(
                forward_context.no_compile_layers[mla_layer_name].kv_cache,
                attn_metadata[mla_layer_name].block_table,  # type: ignore[attr-defined]
                kv_cache,
                attn_metadata_narrowed.block_table,
            )
            prefill_chunks = gathered_context.indexer_chunks
            prefill_dcp_world_size = 1
            indices = gathered_context.gather_indices

        # Get the shared workspace buffers once, sized for this batch's largest
        # chunk rather than the profiled bound (total_seq_lens), so the scratch
        # stays at the workspace head and leaves retained tail spans intact.
        # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
        # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
        # scales) based on use_fp4_cache.
        workspace_manager = current_workspace_manager()
        values_spec, scales_spec = _gather_workspace_shapes(
            max(c.max_local_total_seq_lens for c in prefill_chunks),
            head_dim,
            fp8_dtype,
            use_fp4_cache,
        )
        # PCP + DCP needs two more pairs: the rank-major all-gather destination
        # and the de-interleaved result.
        pcp_chunks = [
            (c, c.pcp_deinterleave_idx)
            for c in prefill_chunks
            if c.pcp_deinterleave_idx is not None
        ]
        gather_specs: list[tuple[tuple[int, int], torch.dtype]] = []
        if pcp_chunks:
            gathered_rows = max(
                dcp_world_size * c.local_total_seq_lens for c, _ in pcp_chunks
            )
            deinterleaved_rows = max(idx.shape[0] for _, idx in pcp_chunks)
            for rows in (gathered_rows, deinterleaved_rows):
                gather_specs.extend(
                    _gather_workspace_shapes(rows, head_dim, fp8_dtype, use_fp4_cache)
                )
        k_quant_full, k_scale_full, *gather_bufs = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
            *gather_specs,
        )
        # Under ShardQ the chunks index the shardq_gather_indices tokens. The
        # caller may have computed the query and weights of just those.
        prefill_q, prefill_q_scale, prefill_weights = q_quant, q_scale, weights
        assert indices is None or candidate_blocks is None
        if indices is not None and q_quant.shape[0] != indices.shape[0]:
            prefill_q, prefill_weights = q_quant[indices], weights[indices]
            if q_scale is not None:
                prefill_q_scale = q_scale[indices]
        for chunk in prefill_chunks:
            cu_seqlen_ks = chunk.cu_seqlen_ks
            cu_seqlen_ke = chunk.cu_seqlen_ke
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                if _k31_idx_gather.ENABLED and _k31_idx_gather.supported(
                    prefill_kv_cache, k_quant, k_scale
                ):
                    # PF-TAIL (K31_PF_IDXG=1): same bytes, 16-B vector copy
                    _k31_idx_gather.gather(
                        prefill_kv_cache,
                        k_quant,
                        k_scale,
                        chunk.block_table,
                        chunk.local_cu_seq_lens,
                    )
                else:
                    ops.cp_gather_indexer_k_quant_cache(
                        prefill_kv_cache,
                        k_quant,
                        k_scale,
                        chunk.block_table,
                        chunk.local_cu_seq_lens,
                    )

            row_start, row_end = chunk.token_start, chunk.token_end

            # PCP + DCP KV all-gather.
            deinterleave_idx = chunk.pcp_deinterleave_idx
            if deinterleave_idx is not None:
                # local_total_seq_lens is the PCP-padded extent here, so every
                # rank contributes an identically shaped shard.
                gathered_values, gathered_scales, out_values, out_scales = gather_bufs
                shard = k_quant[: chunk.local_total_seq_lens]
                k_quant = dcp_gather_kv_rows(
                    shard, deinterleave_idx, gathered_values, out_values
                )
                k_scale = dcp_gather_kv_rows(
                    k_scale[: chunk.local_total_seq_lens],
                    deinterleave_idx,
                    gathered_scales,
                    out_scales,
                )

            q_slice = prefill_q[row_start:row_end]
            q_scale_slice = (
                prefill_q_scale[row_start:row_end]
                if prefill_q_scale is not None
                else None
            )
            topk_indices = topk_indices_buffer[row_start:row_end, :topk_tokens]

            # DeepGEMM returns compressed logits: row i starts at K position
            # cu_seqlen_ks[i]. None means every row starts at column zero.
            row_starts: torch.Tensor | None = None
            # Rows per dense logits call under the logits budget.
            dense_rows = dense_logits_rows(chunk.max_seqlen_k)
            use_deep_select = False
            if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
                topk_indices.fill_(-1)
            elif xpu_sparse_consumer:
                assert candidate_blocks is not None and q_scale_slice is not None
                chunk_candidates = candidate_blocks[row_start:row_end]
                shifted = chunk_candidates + (
                    cu_seqlen_ks // candidate_block_size
                ).unsqueeze(1)
                sparse_metadata = xpu_ops.get_sparse_mqa_logits_metadata(
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    k_quant.shape[0],
                    shifted.clamp_min_(0).to(torch.int32),
                    fp4_dtype,
                    candidate_block_size,
                    True,
                )
                logits = xpu_ops.fp8_fp4_sparse_mqa_logits(
                    q_slice.view(fp4_dtype),
                    q_scale_slice,
                    k_quant.view(fp4_dtype),
                    k_scale.view(torch.int32).squeeze(-1),
                    prefill_weights[row_start:row_end].to(torch.bfloat16),
                    sparse_metadata,
                    chunk_candidates.shape[1],
                    candidate_block_size,
                    True,
                )
                sparse_candidate_topk(
                    logits,
                    cu_seqlen_ke - cu_seqlen_ks,
                    chunk_candidates,
                    candidate_block_size,
                    topk_indices,
                )
            elif fused_mqa_topk and fused_mqa_topk_chunk(
                chunk.max_seqlen_k,
                k_quant.shape[0],
                topk_tokens,
                q_slice.shape[0],
                dense_rows,
            ):
                k31_skip = k31_rs.skip(chunk) if k31_rs is not None else None
                if (
                    k31_rs is not None
                    and k31_rs.merge is not None
                    and k31_rs.merge.chunk is chunk
                ):
                    # DX-M: [donated | own] rows in one fused call
                    k31_rs.merge.own(
                        fused_mqa_topk_prefill,
                        k_quant,
                        fused_mqa_topk_key_scales(k_scale),
                        q_slice,
                        prefill_weights[row_start:row_end],
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                        topk_indices,
                    )
                elif k31_skip is not None:
                    # IDX-RS donor: rows [a, b) go to the helpers
                    _k31_fused_keep(
                        q_slice,
                        k_quant,
                        fused_mqa_topk_key_scales(k_scale),
                        prefill_weights[row_start:row_end],
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                        topk_indices,
                        *k31_skip,
                        mv=chunk.min_seqlen_k or None,
                    )
                else:
                    fused_mqa_topk_prefill(
                        q_slice,
                        k_quant,
                        fused_mqa_topk_key_scales(k_scale),
                        prefill_weights[row_start:row_end],
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                        topk_indices,
                        min_visible_keys=chunk.min_seqlen_k,
                    )
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
            else:
                # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
                # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
                if use_fp4_cache:
                    q_slice_cast = q_slice.view(fp4_dtype)
                    k_quant_cast = k_quant.view(fp4_dtype)
                    k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
                else:
                    q_slice_cast = q_slice
                    k_quant_cast = k_quant
                    k_scale_cast = k_scale.view(
                        torch.int32 if mqa_logits_use_mx_scales() else torch.float32
                    ).squeeze(-1)
                # Chunks planned for fused_mqa_topk are not bounded by the logits
                # budget: split their rows (budget-planned chunks, the only ones
                # under pure DCP, are one window, so the merge below sees all
                # the rows).
                for sub in range(0, q_slice.shape[0], dense_rows):
                    if sub:
                        # Startup reserves logits for one window at a time.
                        del logits
                    rows = slice(sub, min(sub + dense_rows, q_slice.shape[0]))
                    tokens = slice(row_start + rows.start, row_start + rows.stop)
                    if current_platform.is_xpu():
                        if mayiuse_deepklox():
                            logits = xpu_ops.fp8_fp4_mqa_logits(
                                q_slice_cast[rows],
                                q_scale_slice[rows]
                                if q_scale_slice is not None
                                else None,
                                k_quant_cast,
                                k_scale_cast,
                                prefill_weights[tokens],
                                cu_seqlen_ks[rows],
                                cu_seqlen_ke[rows],
                                clean_logits=False,
                            )
                        else:
                            if q_scale_slice is not None:
                                raise RuntimeError(
                                    "XPU non-paged MXFP4 logits require deepklox"
                                )
                            logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                                q_slice_cast[rows],
                                k_quant_cast,
                                k_scale_cast,
                                prefill_weights[tokens],
                                cu_seqlen_ks[rows],
                                cu_seqlen_ke[rows],
                            )
                        row_starts = cu_seqlen_ks[rows]
                        row_ends = cu_seqlen_ke[rows]
                    else:
                        q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                            q_slice_cast[rows],
                            q_scale_slice[rows] if q_scale_slice is not None else None,
                            prefill_weights[tokens],
                            logits_dtype,
                        )
                        row_ends = cu_seqlen_ke[rows] - cu_seqlen_ks[rows]
                        logits = fp8_fp4_mqa_logits(
                            (q_slice_cast[rows], q_scale_rows),
                            (k_quant_cast, k_scale_cast),
                            chunk_weights,
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                            chunk.max_seqlen_k,
                            logits_dtype=logits_dtype,
                            # PF-IDX (VLLM_K31_IDX_SCHED)
                            schedule_meta=_k31_idx_schedule(
                                chunk,
                                sub,
                                cu_seqlen_ks[rows],
                                cu_seqlen_ke[rows],
                                k_quant_cast.shape[0],
                                q_slice_cast.shape[1],
                            ),
                        )
                        # DeepSelect ranks the bf16 logits in place of their exact
                        # fp32 copy; fp32 logits keep the per-row top-k.
                        use_deep_select = get_indexer_topk(
                            topk_backend
                        ).prefill_takes_bf16_logits(
                            logits, topk_tokens, prefill_dcp_world_size
                        )
                        if not use_deep_select:
                            logits = as_fp32_logits(logits, row_ends)
                    num_rows = logits.shape[0]
                    if candidate_blocks is not None:
                        # Two-level selection (v4.1): the candidate source
                        # publishes its top blocks; later indexers mask their
                        # scores to them. Both before the row top-k.
                        chunk_candidates = candidate_blocks[tokens]
                        if candidate_write:
                            _select_candidate_blocks(
                                logits,
                                row_starts,
                                row_ends,
                                chunk_candidates.shape[1],
                                candidate_block_size,
                                chunk_candidates,
                            )
                        else:
                            _apply_candidate_mask(
                                logits,
                                row_starts,
                                row_ends,
                                chunk_candidates,
                                candidate_block_size,
                            )
                    if use_deep_select:
                        deep_select_topk(
                            logits,
                            topk_tokens,
                            end=row_ends,
                            output_idx=topk_indices[rows],
                            mask_out_of_range=True,
                        )
                    else:
                        get_indexer_topk(topk_backend).forward_prefill(
                            logits,
                            row_starts,
                            row_ends,
                            topk_indices[rows],
                            topk_tokens,
                        )

            if deinterleave_idx is None:
                # Under the PCP path the top-k already ran over the whole
                # context.
                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    prefill_dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts=row_starts,
                    logits_dtype=logits_dtype,
                    num_positions=max_model_len,
                    direct_max_rows=dcp_direct_topk_max_rows,
                )
            # Free this chunk's logits before the next chunk allocates its own.
            del logits

    # IDX-RS: helpers score the donated rows; phase B returns them.
    _k31_rs_end(k31_rs, topk_indices_buffer, topk_tokens)

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)
        decode_lens = decode_metadata.decode_lens
        # requires_padding can be computed False for ragged warmup/mixed
        # batches (seen on SM120 TP=2: 8 tokens over 6 seqs -> uniform
        # reshape below would crash). The token-count/batch-size divisibility
        # check is a necessary-but-not-sufficient proxy for "uniform batch"
        # (e.g. decode_lens=[1, 2, 3] divides evenly by 3 but isn't uniform);
        # it catches the specific case seen in practice without requiring a
        # device sync to inspect decode_lens directly, which would break
        # CUDA-graph-capture safety on this path. Shared by both the pack
        # branch below and the matching unpack branch further down — they
        # must agree on which path was taken.
        needs_padded_path = decode_metadata.requires_padding or (
            num_decode_tokens % decode_lens.shape[0] != 0
        )
        if num_decode_tokens == 0:
            padded_q_quant_decode_tokens = q_quant[:1].reshape(1, 1, *q_quant.shape[1:])
            padded_q_scale = (
                q_scale[:1].reshape(1, 1, *q_scale.shape[1:])
                if q_scale is not None
                else None
            )
        elif needs_padded_path:
            # pad in edge case where we have short chunked prefill length <
            # decode_threshold since we unstrictly split
            # prefill and decode by decode_threshold
            # (currently set to 1 + speculative tokens).
            # FP8 Q is float8_e4m3fn (pack_seq_triton's fp32 pad path is OK —
            # downstream context_lens masks stale slots). MXFP4 Q is two
            # uint8 tensors (values + ue8m0 scales) — use the dedicated uint8
            # packer with pad_byte=0 so padded slots dequantize to 0 and
            # can't produce NaN/Inf in the logits kernel.
            if q_scale is not None:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens, pad_value=0
                )
                padded_q_scale = pack_seq_triton(
                    q_scale[:num_decode_tokens], decode_lens, pad_value=0
                )
            else:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens
                )
                padded_q_scale = None
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            if q_scale is not None:
                padded_q_scale = q_scale[:num_decode_tokens].reshape(
                    decode_lens.shape[0], -1, *q_scale.shape[1:]
                )
            else:
                padded_q_scale = None
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        # seq_lens is always 2D: (B, next_n) for native spec decode, (B, 1)
        # otherwise. deep_gemm fp8_fp4_paged_mqa_logits requires 2D context_lens;
        # the downstream topk kernels accept both 1D and 2D.
        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(fp4_dtype)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        if chunk_decode:
            assert decode_metadata.indices is not None
            assert decode_metadata.global_seq_lens is None
            assert not needs_padded_path
            ranges = _decode_chunk_ranges(
                num_padded_tokens,
                max_model_len,
                decode_budget,
                logits_dtype.itemsize,
            )
            if ranges:
                padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                    padded_q_quant_cast,
                    padded_q_scale,
                    weights[:num_padded_tokens],
                    logits_dtype,
                )
                for start, end in ranges:
                    _varlen_decode_rows(
                        padded_q_quant_cast,
                        padded_q_scale,
                        decode_weights,
                        kv_cache,
                        decode_metadata,
                        max_model_len,
                        attn_metadata_narrowed.max_seq_len,
                        topk_backend,
                        topk_tokens,
                        topk_indices_buffer,
                        candidate_blocks,
                        candidate_block_size,
                        candidate_write,
                        logits_dtype,
                        start,
                        end,
                    )
                return topk_indices_buffer
        # With localized (DCP) seq_lens a row scores only this rank's KV
        # shard: size its logits by that, not by the whole model length.
        decode_width = max_model_len
        if decode_metadata.global_seq_lens is not None:
            decode_width = dcp_decode_logits_width(
                max_model_len, dcp_world_size, cp_kv_cache_interleave_size
            )
        if current_platform.is_xpu():
            seq_lens_xpu = (
                seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
            )
            if xpu_sparse_consumer and next_n == 1:
                assert candidate_blocks is not None and padded_q_scale is not None
                decode_candidates = candidate_blocks[:num_padded_tokens]
                sparse_metadata = xpu_ops.get_paged_sparse_mqa_logits_metadata(
                    seq_lens_xpu,
                    decode_metadata.block_table,
                    seq_lens_xpu,
                    kv_cache.shape[1],
                    decode_candidates,
                    fp4_dtype,
                    candidate_block_size,
                )
                logits = xpu_ops.fp8_fp4_paged_sparse_mqa_logits(
                    padded_q_quant_cast,
                    padded_q_scale,
                    kv_cache,
                    weights[:num_padded_tokens].to(torch.bfloat16),
                    sparse_metadata,
                    decode_candidates.shape[1],
                    candidate_block_size,
                )
                sparse_candidate_topk(
                    logits,
                    seq_lens_xpu,
                    decode_candidates,
                    candidate_block_size,
                    topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                )
                return topk_indices_buffer
            if mayiuse_deepklox():
                logits = xpu_ops.fp8_fp4_paged_mqa_logits(
                    padded_q_quant_cast,
                    padded_q_scale,
                    kv_cache,
                    weights[:num_padded_tokens],
                    seq_lens_xpu,
                    decode_metadata.block_table,
                    decode_metadata.schedule_metadata,
                    decode_width,
                    clean_logits=False,
                )
            else:
                if padded_q_scale is not None:
                    raise RuntimeError(
                        "XPU fp8_paged_mqa_logits requires deepklox for FP4 Q"
                    )
                logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
                    padded_q_quant_cast,
                    kv_cache,
                    weights[:num_padded_tokens],
                    seq_lens_xpu,
                    decode_metadata.block_table,
                    decode_metadata.schedule_metadata,
                    decode_width,
                )
        else:
            padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                padded_q_quant_cast,
                padded_q_scale,
                weights[:num_padded_tokens],
                logits_dtype,
            )
            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),
                kv_cache,
                decode_weights,
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len=decode_width,
                logits_dtype=logits_dtype,
                indices=decode_metadata.indices,
            )
            # Keeping bf16 halves top-k/candidate reads. SM100 decode is varlen:
            # one context length per row.
            if dcp_world_size != 1 or not get_indexer_topk(
                topk_backend
            ).takes_bf16_logits(logits, topk_tokens, logits.shape[0]):
                logits = as_fp32_logits(logits, seq_lens.view(-1))
        num_rows = logits.shape[0]
        if candidate_blocks is not None:
            # Two-level selection (v4.1) on the decode logits; columns are
            # request-local compressed positions. seq_lens is (B, next_n)
            # for native spec decode (per-row effective lens) and (B, 1)
            # otherwise.
            vis = seq_lens.reshape(-1)
            row_repeat = next_n if vis.numel() != num_rows else 1
            vis = vis[:num_rows]
            decode_candidates = candidate_blocks[:num_rows]
            if candidate_write:
                _select_candidate_blocks(
                    logits,
                    None,
                    vis,
                    decode_candidates.shape[1],
                    candidate_block_size,
                    decode_candidates,
                    row_repeat,
                    score_dtype=(
                        torch.float32
                        if topk_backend in ("auto", "cooperative", "persistent")
                        else None
                    ),
                )
            else:
                _apply_candidate_mask(
                    logits,
                    None,
                    vis,
                    decode_candidates,
                    candidate_block_size,
                    row_repeat,
                )
        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]

        # The backend comes from the layer (config is only readable at model
        # construction); dispatchers are cached per backend.
        get_indexer_topk(topk_backend)(
            logits,
            seq_lens,
            next_n,
            topk_indices,
            topk_tokens,
            attn_metadata_narrowed.max_seq_len,
        )

        if decode_metadata.global_seq_lens is not None:
            _merge_dcp_topk_global(
                logits,
                topk_indices,
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
                logits_dtype=logits_dtype,
                num_positions=max_model_len,
                direct_max_rows=dcp_direct_topk_max_rows,
            )

        if needs_padded_path:
            # if padded, we need to unpack
            # the topk indices removing padded tokens
            topk_indices = unpack_seq_triton(
                topk_indices.reshape(batch_size, -1, topk_indices.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[: topk_indices.shape[0], : topk_indices.shape[-1]] = (
                topk_indices
            )

    return topk_indices_buffer


def sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="sparse_attn_indexer",
    op_func=sparse_attn_indexer,
    mutates_args=["topk_indices_buffer", "candidate_blocks"],
    fake_impl=sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


@CustomOp.register("sparse_attn_indexer")
class SparseAttnIndexer(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        cache_layout: str | None = None,
        skip_topk_buffer_clear: bool = False,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        # Set when the caller already filled topk_indices_buffer[:num_tokens]
        # with -1 earlier in the forward.
        self.skip_topk_buffer_clear = skip_topk_buffer_clear
        self.use_fp4_cache = use_fp4_cache
        self.compress_ratio = compress_ratio
        # Physical layout override for the insert/gather kernels ("NORMAL" =
        # block-flat), for caches whose layout cannot be inferred from the
        # tensor alone, e.g. a strided section view of a larger allocation.
        # None keeps the wrappers' block-size-based auto-selection.
        self.cache_layout = cache_layout
        # v4.1 two-level selection: the candidate source indexer writes the
        # top candidate blocks here; later indexers mask their scores with it.
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_write = candidate_write
        self.dense_mha_metadata_layer_name = ""
        # DCP scalars are constant for the run; resolve them here (config is set
        # during model construction) and pass them into the custom op, rather
        # than threading them through per-step metadata.
        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        self.topk_backend = vllm_config.kernel_config.sparse_indexer_topk_backend
        get_indexer_topk(self.topk_backend)
        self.logits_dtype = STR_DTYPE_TO_TORCH_DTYPE[
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32")
        ]
        self._parallel_config = parallel_config
        self.dcp_world_size = parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_world_size > 1 else 0
        self.use_pcp = parallel_config.prefill_context_parallel_size > 1
        self.pcp_shard_decode_requests = parallel_config.pcp_shard_decode_requests
        self.dcp_direct_topk_max_rows = 0
        if (
            self.dcp_world_size > 1
            and not self.use_pcp
            and parallel_config.dcp_comm_backend == "a2a"
            and not parallel_config.use_ubatching
            and current_platform.is_cuda()
            and has_cutedsl()
        ):
            from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

            # Rendezvous now, while every rank is constructing the model.
            max_rows = get_dcp_workspace_max_num_tokens(vllm_config)
            workspace = _get_direct_dcp_topk_workspace(
                topk_indices_buffer.device, max_rows, topk_tokens
            )
            if workspace is not None:
                self.dcp_direct_topk_max_rows = max_rows
        if current_platform.is_cuda() and not has_deep_gemm():
            raise RuntimeError(
                "Sparse Attention Indexer CUDA op requires DeepGEMM support in "
                "the current vLLM environment."
            )

        if vllm_config.kernel_config.enable_jit_warmup:
            from vllm.v1.attention.ops.common import (
                _PACK_SEQ_TRITON_KERNEL,
                _UNPACK_SEQ_TRITON_KERNEL,
            )

            pack_dtype = torch.uint8 if use_fp4_cache else current_platform.fp8_dtype()
            _PACK_SEQ_TRITON_KERNEL.register_warmup(
                dtype=pack_dtype,
                pad_value=0 if use_fp4_cache else -float("inf"),
            )
            _UNPACK_SEQ_TRITON_KERNEL.register_warmup()

            if current_platform.is_rocm():
                from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                    _GFX942_FLYDSL_DECODE_TOP_K_KERNEL,
                    _max_decode_logits_rows,
                )

                _GFX942_FLYDSL_DECODE_TOP_K_KERNEL.register_warmup(
                    topk_tokens=topk_tokens,
                    compress_ratio=compress_ratio,
                    width=dcp_decode_logits_width(
                        max_model_len,
                        self.dcp_world_size,
                        parallel_config.cp_kv_cache_interleave_size,
                    ),
                    max_rows=_max_decode_logits_rows(
                        vllm_config.scheduler_config.max_num_batched_tokens
                    ),
                )

            if self.dcp_world_size > 1 and current_platform.is_cuda() and has_cutedsl():
                from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (  # noqa: E501
                    _PACK_DCP_TOPK_CANDIDATES_KERNEL,
                    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL,
                )

                _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        if current_platform.is_cuda() or current_platform.is_xpu():
            return self.forward_cuda(hidden_states, q_quant, k, weights)
        elif current_platform.is_rocm():
            return self.forward_hip(hidden_states, q_quant, k, weights)
        elif current_platform.is_cpu():
            return self.forward_cpu(hidden_states, q_quant, k, weights)
        else:
            raise NotImplementedError(
                "SparseAttnIndexer native forward is only implemented for "
                "CUDA, ROCm, XPU and CPU platforms."
            )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        # FP8 path: single tensor (per-token scale is folded into `weights`).
        # FP4 path: (values, scales) tuple with scales required by the kernel.
        if isinstance(q_quant, tuple):
            q_values, q_scale = q_quant
        else:
            q_values, q_scale = q_quant, None
        return torch.ops.vllm.sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_values,
            q_scale,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_pcp,
            self.pcp_shard_decode_requests,
            _encode_layer_name(self.dense_mha_metadata_layer_name),
            self.use_fp4_cache,
            self.dcp_rank,
            self.dcp_world_size,
            self._parallel_config.cp_kv_cache_interleave_size,
            self.skip_topk_buffer_clear,
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            candidate_write=self.candidate_write,
            topk_backend=self.topk_backend,
            logits_dtype=self.logits_dtype,
            dcp_direct_topk_max_rows=self.dcp_direct_topk_max_rows,
        )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        return self.forward_cuda(hidden_states, q_fp8, k, weights)

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        from vllm.platforms.rocm import on_gfx950

        if (
            rocm_aiter_ops.is_enabled()
            or rocm_aiter_ops.is_rdna_aiter_enabled()
            # The so-called AITER sparse indexer op has a native gfx950 path:
            # its cache insert, MQA logits, and top-k fallbacks are implemented
            # by local Triton/C++ kernels and do not require the aiter package.
            or on_gfx950()
        ):
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=self.skip_k_cache_insert,
                compress_ratio=self.compress_ratio,
                candidate_blocks=self.candidate_blocks,
                candidate_block_size=self.candidate_block_size,
                candidate_write=self.candidate_write,
                use_pcp=self.use_pcp,
                pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                cache_layout=self.cache_layout,
                dcp_rank=self.dcp_rank,
                dcp_world_size=self.dcp_world_size,
                cp_interleave=self._parallel_config.cp_kv_cache_interleave_size,
            )
        raise RuntimeError(
            "Sparse attention indexer ROCm path requires AITER or a supported "
            "native architecture (gfx950)."
        )

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        """CPU sparse attention indexer: cache write stays eager Python glue
        (own K-cache layout, not shared with the main attention cache
        write). PREFILL and DECODE both call the ported
        `paged_mqa_logits_cpu`/`topk_transform_512_cpu` kernels,
        which read the paged K-cache directly via `page_table` -- no
        eager gather step, no per-request Python loop.

        `prefill_metadata.chunks` always has exactly one entry here:
        `DeepseekV4CPUIndexerMetadataBuilder` overrides the base chunk
        split to always return the whole step's prefill batch as one
        chunk, since the base chunking only bounds CUDA/XPU's dense M*N
        logits tensor and flat K-gather workspace, neither of which this
        paged kernel allocates.
        """
        assert not self.use_fp4_cache, (
            "CPU sparse indexer doesn't support fp4 cache yet"
        )
        assert isinstance(q_quant, torch.Tensor), (
            "CPU sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        assert self.dcp_world_size <= 1 and not self.use_pcp, (
            "CPU sparse indexer doesn't support decode/prefill context parallelism yet."
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        attn_metadata_narrowed: DeepseekV32IndexerMetadata | None = None
        if isinstance(attn_metadata, dict):
            metadata = attn_metadata[self.k_cache.prefix]
            assert isinstance(metadata, DeepseekV32IndexerMetadata)
            attn_metadata_narrowed = metadata
        if attn_metadata_narrowed is None:
            # Profiling/dummy run: no real metadata to act on.
            return self.topk_indices_buffer

        kv_cache = self.k_cache.kv_cache
        topk_tokens = self.topk_tokens
        topk_indices_buffer = self.topk_indices_buffer
        slot_mapping = attn_metadata_narrowed.slot_mapping
        has_decode = attn_metadata_narrowed.num_decodes > 0
        has_prefill = attn_metadata_narrowed.num_prefills > 0
        num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

        num_tokens = slot_mapping.shape[0]
        if k is not None:
            k = k[:num_tokens]

        if not self.skip_k_cache_insert:
            # Only reachable via DeepseekV32Attention with
            # prefill_context_parallel_size > 1 on CPU -- set_k_cpu/set_s_cpu
            # (the kernels this used to call) have been removed as unused/
            # untested (csrc/cpu/sgl-kernels/store_cache.cpp).
            raise NotImplementedError(
                "SparseAttnIndexer.forward_cpu: skip_k_cache_insert=False "
                "(prefill context parallel on CPU) is not supported."
            )

        topk_indices_buffer[: hidden_states.shape[0]] = -1

        if has_prefill:
            assert topk_tokens == 512, (
                "topk_transform_512_cpu only supports index_topk == 512."
            )
            prefill_metadata = attn_metadata_narrowed.prefill
            assert prefill_metadata is not None
            assert len(prefill_metadata.chunks) == 1, (
                "forward_cpu expects the prefill metadata builder to always "
                "produce a single chunk -- see "
                "DeepseekV4CPUIndexerMetadataBuilder._split_indexer_prefill_chunks."
            )
            chunk = prefill_metadata.chunks[0]
            # kv_cache is a per-layer view into vLLM's shared multi-layer
            # cache allocation, so its block stride generally exceeds
            # block_size * page_width; paged_mqa_logits_cpu reads
            # kv_view.stride(0) explicitly, so no copy is needed here.
            kv_view = kv_cache.view(kv_cache.shape[0], -1)
            block_size = kv_cache.shape[1]
            q_slice = q_quant[chunk.token_start : chunk.token_end]
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]
            if chunk.local_total_seq_lens == 0:
                topk_indices.fill_(-1)
            else:
                assert chunk.local_cu_seq_lens is not None
                # Each token's own (per-request, DCP-local) causal length.
                local_seq_lens = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
                # Recover each token's owning request from its row-start
                # tag. Ties (from zero-length requests) are harmless: those
                # tokens have local length 0 and never dereference
                # page_table.
                req_idx = (
                    torch.searchsorted(
                        chunk.local_cu_seq_lens, chunk.cu_seqlen_ks, right=True
                    )
                    - 1
                )
                page_table = chunk.block_table[req_idx]
                # The true max over this chunk's own rows, NOT
                # chunk.max_local_total_seq_lens (that field sums every
                # request's length in the chunk, bounding the old
                # flat-gather buffer this paged path no longer allocates).
                max_seq_len = int(local_seq_lens.max().item())

                logits = cpu_ops.paged_mqa_logits_cpu(
                    q_slice,
                    kv_view,
                    weights[chunk.token_start : chunk.token_end],
                    local_seq_lens,
                    page_table,
                    block_size,
                    max_seq_len,
                )
                out_page_scratch = torch.empty(
                    (q_slice.shape[0], topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    local_seq_lens,
                    page_table,
                    out_page_scratch,
                    block_size,
                    topk_indices,
                )

        if has_decode:
            decode_metadata = attn_metadata_narrowed.decode
            assert decode_metadata is not None
            assert not decode_metadata.requires_padding, (
                "CPU sparse indexer decode path does not support speculative "
                "decoding (native MTP) yet."
            )
            batch_size = decode_metadata.decode_lens.shape[0]
            if batch_size > 0:
                # No native MTP on CPU (asserted above) => exactly one
                # query token per decode request, so the flat slice below
                # is already the batch-major layout
                # paged_mqa_logits_cpu wants.
                assert num_decode_tokens == batch_size, (
                    "CPU sparse indexer decode path expects exactly one query "
                    "token per decode request."
                )
                assert topk_tokens == 512, (
                    "topk_transform_512_cpu only supports index_topk == 512."
                )
                seq_lens = decode_metadata.seq_lens
                seq_lens = (
                    seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
                )
                block_table = decode_metadata.block_table[:batch_size]
                block_size = kv_cache.shape[1]
                kv_view = kv_cache.view(kv_cache.shape[0], -1)

                logits = cpu_ops.paged_mqa_logits_cpu(
                    q_quant[:num_decode_tokens],
                    kv_view,
                    weights[:num_decode_tokens],
                    seq_lens,
                    block_table,
                    block_size,
                    attn_metadata_narrowed.max_seq_len,
                )

                # out_page_indices is a required kernel output but unused:
                # the indexer's topk output must stay local/compressed-
                # context positions (resolved later by
                # DeepseekV4CPUAttention.forward_mqa via
                # map_local_to_global_slots_cpu).
                out_page_scratch = torch.empty(
                    (batch_size, topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    seq_lens,
                    block_table,
                    out_page_scratch,
                    block_size,
                    topk_indices_buffer[:num_decode_tokens, :topk_tokens],
                )

        return topk_indices_buffer


def init_indexer_wk_weights_proj(
    indexer: nn.Module,
    hidden_size: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
    *,
    fused_linear_cls: type[MergedColumnParallelLinear] = MergedColumnParallelLinear,
) -> None:
    """Build the indexer's checkpoint layers `wk` (BF16, or FP8 as the
    checkpoint stores it and run in BF16: `bf16_linear`) and
    `weights_proj` (BF16), and `wk_weights_proj`, the BF16 linear that runs
    both as one GEMM. Its weight is not a parameter: it holds `wk` and
    `weights_proj`'s rows and is refilled after every load and every in-place
    reload of the runtime weights (`fuse_indexer_wk_weights_proj` from the
    indexer's post-load hook)."""
    # wk stays exact (e.g. under online quantization): the fused GEMM is BF16
    indexer.wk = bf16_linear(
        partial(
            ReplicatedLinear,
            hidden_size,
            indexer.head_dim,
            bias=False,
            prefix=f"{prefix}.wk",
        ),
        quant_config,
    )
    indexer.refresh_derived_weights = indexer.process_weights_after_loading
    indexer.weights_proj = ReplicatedLinear(
        hidden_size, indexer.n_head, bias=False, prefix=f"{prefix}.weights_proj"
    )
    fused = fused_linear_cls(
        hidden_size,
        [indexer.head_dim, indexer.n_head],
        bias=False,
        disable_tp=True,
        prefix=f"{prefix}.wk_weights_proj",
    )
    weight = fused.weight.data
    del fused.weight
    fused.weight = weight  # a plain attribute: loaders and reloads skip it
    indexer.wk_weights_proj = fused
    # wk and weights_proj own no storage: their weights are views of the fused
    # one. weights_proj's is its rows after wk's. wk's starts at offset 0 in
    # the dtype it loads: FP8 bytes occupy the first half of wk's rows until
    # post-load processing dequantizes them (through a temporary) into those
    # rows; a direct reload views them back to FP8 at the same address.
    indexer.weights_proj.weight.data = weight[indexer.head_dim :]
    wk_weight = indexer.wk.weight
    indexer.wk.weight.data = storage_view(
        weight.untyped_storage(),
        0,
        wk_weight.shape,
        wk_weight.stride(),
        wk_weight.dtype,
    )


def fuse_indexer_wk_weights_proj(indexer: nn.Module) -> None:
    """Fill the fused BF16 `wk_weights_proj` weight in place (captured CUDA
    graphs keep its address) from `wk` and `weights_proj`, copying only a
    part that is not already a view of its rows (e.g. dots3's own
    `weights_proj`)."""
    proj = indexer.wk_weights_proj
    if proj.weight.is_meta:  # weight cache IPC load: only parameters arrive
        proj.weight = torch.empty_like(proj.weight, device=indexer.wk.weight.device)
    row = 0
    for layer in (indexer.wk, indexer.weights_proj):
        part = get_and_maybe_dequant_weights(layer, out_dtype=proj.weight.dtype)
        rows = proj.weight[row : row + part.shape[0]]
        row += part.shape[0]
        if part.data_ptr() != rows.data_ptr() or part.stride() != rows.stride():
            rows.copy_(part)
