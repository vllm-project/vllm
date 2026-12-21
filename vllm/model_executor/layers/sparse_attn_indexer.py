# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom Sparse Attention Indexer layers."""

import math

import numpy as np
import torch
import torch.distributed as dist

import vllm.envs as envs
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
    get_tensor_model_parallel_world_size,
    get_tp_group,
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
from vllm.model_executor.layers.indexer_topk import (
    RADIX_TOPK_WORKSPACE_SIZE,
    SparseIndexerTopk,
    deep_select_topk,
    get_indexer_topk,
    is_deep_select_available,
    is_deep_select_supported,
    trtllm_gvr2_host,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    get_mqa_logits_metadata,
    has_deep_gemm,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.attention.ops.dcp_topk_merge import (
    dcp_topk_merge_fits,
    init_dcp_topk_merge,
    packed_row_words,
)
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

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
    if logits.dtype not in (torch.float32, torch.bfloat16) or (
        topk_indices.dtype != torch.int32
    ):
        raise RuntimeError(
            "DCP sparse-indexer merge requires fp32 or bf16 logits and int32 indices."
        )
    if k not in (512, 1024, 2048):
        raise RuntimeError(
            f"DCP sparse-indexer merge requires index_topk in (512, 1024, 2048); "
            f"got {k}."
        )


# Model-provided DCP decode top-k, per indexer layer (k_cache prefix):
# ``(active(rows) -> bool, run(logits, decode_metadata, out) -> bool)``. ``run`` writes
# this rank's selected KV *slots* (not global ids) and their counts, which the sparse
# MLA layer then reads through ``dcp_local_topk_counts``; ``active`` decides from the
# step metadata alone, so the indexer and the attention agree (Kimi K3.1 DcpExchange).
DCP_DECODE_TOPK_HOOKS: dict[str, tuple] = {}


def _use_dcp_decode_topk_merge(
    dcp_local_topk: int,
    has_global_seq_lens: bool,
    cp_interleave: int,
    has_candidate_blocks: bool,
    num_rows: int,
    topk_tokens: int,
) -> bool:
    """Whether a decode step merges the DCP top-k in one round from each
    rank's packed local top-``dcp_local_topk``. The packed ids decode as
    ``local * W + rank``, which needs interleave 1, and the exact merge's
    rescue workspace bounds the rows of one call (same on every DCP rank;
    larger steps take the generic merge)."""
    if not (
        dcp_local_topk > 0
        and has_global_seq_lens
        and cp_interleave == 1
        and not has_candidate_blocks
    ):
        return False
    return dcp_topk_merge_fits(num_rows, topk_tokens, dcp_local_topk)


def _dcp_topk_merge_reads_logits(logits: torch.Tensor, dcp_local_topk: int) -> bool:
    """Whether the packed merge's DeepSelect can read these decode logits
    directly (SM100's bf16), which skips their FP32 copy."""
    return logits.dtype == torch.bfloat16 and is_deep_select_supported(
        logits, dcp_local_topk
    )


def _check_dcp_decode_topk_merge(
    layer_name: str,
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    seq_lens: torch.Tensor,
    next_n: int,
    merged: torch.Tensor,
    dcp_local_topk: int,
    topk_backend: str,
    fp32_decode_logits: bool,
    max_seq_len: int,
    max_model_len: int,
    dcp_rank: int,
    dcp_world_size: int,
    score_bits: int,
    sat_word: torch.Tensor | None = None,
) -> None:
    """VLLM_DSA_BPRIME_CHECK: the generic merge of the same decode logits next
    to the one-round merge's ``merged`` ids, compared on the device
    (vllm.v1.attention.ops.dcp_topk_merge.check). ``sat_word``: the merge's
    saturation words per row (default: its rescue workspace's). Collective over
    the DCP group."""
    from vllm.v1.attention.ops.dcp_topk_merge.check import check_dcp_topk_merge
    from vllm.v1.attention.ops.dcp_topk_merge.kernels import (
        get_dcp_topk_rescue_workspace,
    )

    topk_tokens = merged.shape[1]
    reference = torch.full_like(merged, -1)
    reference_logits = (
        as_fp32_logits(logits, seq_lens.view(-1)) if fp32_decode_logits else logits
    )
    get_indexer_topk(topk_backend)(
        reference_logits, seq_lens, next_n, reference, topk_tokens, max_seq_len
    )
    _merge_dcp_topk_global(
        reference_logits,
        reference,
        topk_tokens,
        dcp_rank,
        dcp_world_size,
        1,
        score_bits=score_bits,
        num_positions=max_model_len,
    )
    if sat_word is None:
        workspace = get_dcp_topk_rescue_workspace(topk_tokens, dcp_local_topk)
        assert workspace is not None
        sat_word = workspace.sat_word
    check_dcp_topk_merge(
        layer_name,
        logits[:, : cdiv(max_model_len, dcp_world_size)],
        row_ends,
        merged,
        reference,
        sat_word,
        dcp_rank,
        dcp_world_size,
    )


def _decode_logits_profile_bytes(
    num_rows: int,
    max_model_len: int,
    logits_dtype: torch.dtype,
    row_align: int,
    fp32_decode_logits: bool,
    dcp_local_topk: int,
    dcp_world_size: int,
) -> int:
    """Peak bytes a decode step's top-k inputs hold: DeepGEMM's
    ``[num_rows, max_model_len]`` logits at a ``row_align``-padded stride,
    plus either their FP32 copy (``fp32_decode_logits``) or, when the packed
    DCP merge runs (``dcp_local_topk > 0``), its packed rows and their
    all-gather (the local top-N ids are freed once packed)."""
    stride = round_up(max_model_len, row_align)
    logits_bytes = num_rows * stride * logits_dtype.itemsize
    if dcp_local_topk > 0 and _dcp_topk_merge_reads_logits(
        torch.empty_strided(
            (num_rows, max_model_len), (stride, 1), dtype=logits_dtype, device="meta"
        ),
        dcp_local_topk,
    ):
        packed_bytes = (
            num_rows * packed_row_words(dcp_local_topk) * torch.int32.itemsize
        )
        return logits_bytes + packed_bytes * (1 + dcp_world_size)
    if fp32_decode_logits and logits_dtype != torch.float32:
        return logits_bytes + num_rows * stride * torch.float32.itemsize
    return logits_bytes


def max_decode_rows(vllm_config) -> int:
    """Most rows one decode step can hold: every sequence padded to
    1 + num_speculative_tokens, within the step's token budget."""
    sched = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    k = spec.num_speculative_tokens if spec is not None else 0
    return min(sched.max_num_seqs * (1 + k), sched.max_num_batched_tokens)


def decode_logits_reserve_bytes(
    num_rows: int,
    max_model_len: int,
    topk_backend: str,
    topk_tokens: int,
    dcp_local_topk: int,
    dcp_world_size: int,
    cp_interleave: int,
    has_candidate_blocks: bool,
) -> int:
    """Peak bytes of a ``num_rows`` decode step's eager top-k inputs, as a
    decode step allocates them: DeepGEMM's logits plus the FP32 copy or the
    packed DCP merge (``_decode_logits_profile_bytes``), with the same backend
    and merge gates as the step. The merge gate passes for fewer rows when it
    passes for ``num_rows``, and its bytes are below the FP32 copy's, so the
    value at the most rows is the peak over all row counts."""
    logits_dtype, split_kv = _prefill_logits_dtype()
    row_align = math.lcm(split_kv, 1024 // logits_dtype.itemsize)
    fp32_decode_logits = _decode_topk_backend(topk_backend, dcp_world_size) not in (
        "deep_select",
        "balanced",
        "trtllm_gvr2",
    )
    use_merge = _use_dcp_decode_topk_merge(
        dcp_local_topk,
        dcp_world_size > 1,
        cp_interleave,
        has_candidate_blocks,
        num_rows,
        topk_tokens,
    )
    return _decode_logits_profile_bytes(
        num_rows,
        max_model_len,
        logits_dtype,
        row_align,
        fp32_decode_logits,
        dcp_local_topk if use_merge else 0,
        dcp_world_size,
    )


def register_decode_logits_workspace(
    vllm_config,
    max_model_len: int,
    topk_backend: str,
    topk_tokens: int,
    dcp_local_topk: int,
    dcp_world_size: int,
    cp_interleave: int,
    has_candidate_blocks: bool,
) -> int:
    """Register the decode paged-MQA logits peak with the extensible KV
    sizing, which keeps it free: decode steps allocate these logits eagerly
    (graph break) at [rows, max_model_len], a size warmup never reaches.
    Called by every indexer module that drives the sparse_attn_indexer op
    (SparseAttnIndexer, Kimi K3's DSA indexer). Returns the bytes."""
    from vllm.v1.worker.extensible_kv_cache import register_unprofiled_workspace

    num_bytes = decode_logits_reserve_bytes(
        max_decode_rows(vllm_config),
        max_model_len,
        topk_backend,
        topk_tokens,
        dcp_local_topk,
        dcp_world_size,
        cp_interleave,
        has_candidate_blocks,
    )
    register_unprofiled_workspace("sparse_indexer_decode_logits", num_bytes)
    return num_bytes


def _merge_dcp_topk_global(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
    score_bits: int = 32,
    num_positions: int | None = None,
) -> None:
    """Merge each DCP rank's local top-K into the global top-K.

    ``topk_indices`` are this rank's local top-K positions into its 1/N KV
    shard. A token in the global top-K must also be in its owning rank's local
    top-K (at most ``topk_tokens - 1`` tokens rank globally above it, hence at
    most that many on its own rank), so exchanging only the per-rank local
    candidates is exact -- equivalent to all-gathering the full logit matrix,
    but it ships ``dcp_world_size * topk_tokens`` candidates instead of the whole
    score row. Overwrites ``topk_indices`` with global token ids (``-1`` for
    padding); the attention backend localizes them back to physical slots per
    rank.
    The selector ranks only the high ``score_bits`` of the scores (16 for BF16
    logits, upcast or not) and the id bits that positions below
    ``num_positions`` use.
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
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )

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
    gathered = get_dcp_group().all_gather(packed, dim=1)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered,
        topk_tokens,
        out=topk_indices,
        score_bits=score_bits,
        id_bits=32 if num_positions is None else dcp_topk_id_bits(num_positions),
    )


def _uses_dcp_prefill_hist_merge(
    tie_words: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
) -> bool:
    """Whether a prefill chunk merges its DCP top-k by histogram exchange
    (Kimi K3.1 opts in with a nonzero tie-bitmap width) instead of all-gathering
    every candidate. The exchange needs interleave 1 and rows that start at
    column zero."""
    return (
        tie_words > 0
        and dcp_world_size > 1
        and cp_interleave == 1
        and row_starts is None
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
    """Upcast SM100's BF16 MQA logits for the FP32 top-k kernels.

    Only columns below ``row_ends`` (int32, one per row) are converted, the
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


def _decode_topk_backend(topk_backend: str, dcp_world_size: int) -> str:
    """The decode top-k backend for the configured one.

    "trtllm_gvr2" ranks the decode rows with DeepSelect, as it does the prefill
    rows (``_use_deep_select_prefill``): the 16-bit GVR V2 decode engine emits
    each row through atomic cursors, so it writes every row in a different
    order on every call and resolves ties at the top-k cutoff to a different
    column set. The sparse MLA is order-sensitive, so a P step classified as a
    decode (at most 1 + num_speculative_tokens new tokens over a cached prefix)
    was not reproducible. DeepSelect selects the same exact top-k
    with a fixed set and order on every call; it raises on logits it cannot
    rank (no fallback). The model checks its constraints at load
    (``warm_prefill_indexer``).

    "trtllm_gvr2_nondet" ranks them with that GVR V2 decode engine (exact by
    value, not bitwise reproducible); under DCP > 1, where it is not validated
    with the DCP top-k merge, with DeepSelect.

    "balanced" becomes "auto" under DCP > 1: it is validated at DCP1 only, and
    its BF16 local logits would feed the DCP top-k merge untested."""
    if topk_backend == "trtllm_gvr2":
        return "deep_select"
    if topk_backend == "trtllm_gvr2_nondet":
        if dcp_world_size > 1:
            logger.warning_once(
                "sparse_indexer_topk_backend='trtllm_gvr2_nondet' ranks the decode "
                "rows with DeepSelect under decode context parallelism (DCP=%d)",
                dcp_world_size,
            )
            return "deep_select"
        return "trtllm_gvr2"
    if topk_backend == "balanced" and dcp_world_size > 1:
        logger.warning_once(
            "sparse_indexer_topk_backend='%s' is not supported with decode "
            "context parallelism (DCP=%d) in decode; using 'auto'",
            topk_backend,
            dcp_world_size,
        )
        return "auto"
    return topk_backend


def _use_deep_select_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    topk_tokens: int,
    topk_backend: str,
) -> bool:
    """Whether DeepSelect ranks these prefill logits: SM100's BF16 logits under
    the "auto" and "deep_select" top-k backends, with or without DCP.

    "balanced" is a decode-only top-k, and "trtllm_gvr2" ranks decode rows
    only: its 16-bit prefill engine resolves ties at the top-k cutoff to a
    different column set and emits each row in a different order on every call
    (its deterministic mode is FP32-only). BF16 logits tie at the cutoff on
    almost every long-context row, and the sparse MLA is order-sensitive, so a
    prefill step was not reproducible (TP8 + DCP8 96K prefix: rel. RMS 0.24
    between identical passes). DeepSelect selects the same exact
    top-k deterministically (set and order), so their prefill follows "auto"."""
    return (
        topk_backend in ("auto", "deep_select", "balanced", "trtllm_gvr2")
        and logits.dtype == torch.bfloat16
        and row_starts is None
        and is_deep_select_available(logits, topk_tokens)
    )


def _prefill_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    topk_backend: str,
) -> None:
    """Write each prefill row's top-k columns into ``topk_indices``.

    DeepSelect reads SM100's BF16 logits directly (``_use_deep_select_prefill``);
    otherwise the logits are upcast for the selected top-k backend. Both select
    the exact top-k; only ties at the cutoff may resolve to different columns.
    """
    if _use_deep_select_prefill(logits, row_starts, topk_tokens, topk_backend):
        deep_select_topk(logits, topk_tokens, end=row_ends, output_idx=topk_indices)
        return
    if topk_backend == "trtllm_gvr2_nondet":
        # The 16-bit GVR V2 prefill engine (the FP32 kernels where it cannot
        # launch).
        get_indexer_topk(topk_backend).forward_prefill(
            logits, row_starts, row_ends, topk_indices, topk_tokens
        )
        return
    if topk_backend == "trtllm_gvr2":
        # No silent fallback: its own prefill engine and the FP32 kernels are
        # not deterministic on tied BF16 logits. The model checks at load that
        # DeepSelect takes every prefill chunk (deep_select_prefill_unsupported).
        raise RuntimeError(
            "sparse_indexer_topk_backend='trtllm_gvr2': DeepSelect cannot rank "
            f"these prefill logits (dtype={logits.dtype}, shape="
            f"{tuple(logits.shape)}, stride={tuple(logits.stride())}, row_starts "
            f"{'set' if row_starts is not None else 'None'}, topk={topk_tokens})"
        )
    logits = as_fp32_logits(logits, row_ends)
    get_indexer_topk(topk_backend).forward_prefill(
        logits, row_starts, row_ends, topk_indices, topk_tokens
    )


def _prefill_logits_dtype() -> tuple[torch.dtype, int]:
    """DeepGEMM's prefill logits dtype and KV split: BF16 on SM100, FP32
    elsewhere."""
    if current_platform.is_device_capability_family(100):
        return torch.bfloat16, 384
    return torch.float32, 256


def prefill_logits_reserved_bytes() -> int:
    """Bytes the memory profile reserves for one prefill chunk's logits.

    ``VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`` budgets FP32 logits; with 16-bit
    DeepGEMM logits the reservation also holds their FP32 copy for the top-k.
    """
    logits_dtype, _ = _prefill_logits_dtype()
    copy_bytes = 0 if logits_dtype == torch.float32 else torch.float32.itemsize
    budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    return budget // torch.float32.itemsize * (logits_dtype.itemsize + copy_bytes)


def prefill_logits_budget_elems(topk_backend: str) -> int:
    """Logits elements one prefill chunk may hold within that reservation.

    The trtllm_gvr2 top-k ranks the 16-bit logits in place (no FP32 copy), so
    its chunks spend the whole reservation on logits; the other backends keep
    the FP32 budget.
    """
    logits_dtype, _ = _prefill_logits_dtype()
    per_elem = logits_dtype.itemsize
    keeps_16bit = (
        logits_dtype != torch.float32
        and topk_backend in ("trtllm_gvr2", "trtllm_gvr2_nondet")
        and trtllm_gvr2_host() is not None
    )
    if logits_dtype != torch.float32 and not keeps_16bit:
        per_elem += torch.float32.itemsize
    return prefill_logits_reserved_bytes() // per_elem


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


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D ``[num_blocks, block_size, 1, head_width]`` view expected by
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


def _shardq_chunk_rows(
    chunk: DeepseekV32IndexerPrefillChunkMetadata,
    shardq,
    q_compact: bool,
) -> tuple[slice, slice | torch.Tensor, torch.Tensor, torch.Tensor]:
    """This rank's rows of a ShardQ prefill chunk: (top-k buffer rows, query
    rows, their K starts, their K ends).

    They depend only on the step's metadata, so the first DSA layer of a step
    builds them (two index gathers) and every later layer reuses them.
    """
    key = ("shardq_rows", q_compact)
    rows = chunk.logits_inputs.get(key)
    if rows is None:
        lo, hi = np.searchsorted(
            shardq.indexer_rows_cpu, (chunk.token_start, chunk.token_end)
        )
        topk_rows = slice(int(lo), int(hi))
        chunk_rows = shardq.indexer_rows[lo:hi] - chunk.token_start
        # A compact query holds only the indexer rows, in their order.
        q_rows = topk_rows if q_compact else shardq.indexer_rows[lo:hi]
        rows = (
            topk_rows,
            q_rows,
            chunk.cu_seqlen_ks[chunk_rows],
            chunk.cu_seqlen_ke[chunk_rows],
        )
        chunk.logits_inputs[key] = rows
    return rows


def _tp_split_enabled(
    dcp_world_size: int, use_pcp: bool, shardq, candidate_blocks
) -> int:
    """TP size to split the prefill scoring over, or 0 (TP-only attention).

    Without DCP every TP rank holds the whole indexer K cache of its DP rank and
    receives identical rows, so each rank scores a contiguous 1/TP of every
    prefill chunk's rows and the ranks all-gather the top-k. Decided on config
    values only (identical on all ranks of the TP group). The replicated-DSA
    fallback for TP layouts that DSA-DP (models/kimi_k3/nvidia/ops/dsa_dp.py)
    does not cover."""
    from vllm.models.kimi_k3.nvidia.ops import dsa_dp

    # DSA-DP: the owner card scores its own requests' rows alone.
    if dsa_dp.ENABLED:
        return 0
    if dcp_world_size != 1 or use_pcp or shardq is not None:
        return 0
    if candidate_blocks is not None:
        return 0
    tp = get_tensor_model_parallel_world_size()
    return tp if tp > 1 else 0


def _tp_split_rows(n: int, tp: int, rank: int) -> tuple[int, int]:
    """This rank's contiguous share [lo, hi) of n rows (the first n % tp get one
    more)."""
    base, extra = divmod(n, tp)
    lo = rank * base + min(rank, extra)
    return lo, lo + base + (1 if rank < extra else 0)


def _tp_split_gather_topk(
    topk_indices_buffer: torch.Tensor,
    token_start: int,
    token_end: int,
    topk_tokens: int,
    tp: int,
) -> None:
    """All-gather each rank's scored rows of one prefill chunk into every rank's
    top-k buffer (rows [token_start, token_end), first topk_tokens columns)."""
    n = token_end - token_start
    if n == 0:
        return
    group = get_tp_group()
    rank = group.rank_in_group
    per = (n + tp - 1) // tp
    lo, hi = _tp_split_rows(n, tp, rank)
    send = topk_indices_buffer.new_full((per, topk_tokens), -1)
    send[: hi - lo] = topk_indices_buffer[
        token_start + lo : token_start + hi, :topk_tokens
    ]
    recv = topk_indices_buffer.new_empty((tp * per, topk_tokens))
    dist.all_gather_into_tensor(recv, send, group=group.device_group)
    for r in range(tp):
        rlo, rhi = _tp_split_rows(n, tp, r)
        if r != rank and rhi > rlo:
            topk_indices_buffer[token_start + rlo : token_start + rhi, :topk_tokens] = (
                recv[r * per : r * per + (rhi - rlo)]
            )


def _chunk_logits_schedule(
    chunk: DeepseekV32IndexerPrefillChunkMetadata,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    num_kv_tokens: int,
    num_heads: int,
    shardq_rows: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """A prefill chunk's row lengths and DeepGEMM logits schedule, built by
    the step's first DSA layer and reused by the others (same rows, same keys
    per row: only the key values differ per layer)."""
    key = ("schedule", shardq_rows, num_kv_tokens, num_heads)
    cached = chunk.logits_inputs.get(key)
    if cached is None:
        schedule_meta = (
            get_mqa_logits_metadata(cu_seqlen_ks, cu_seqlen_ke, num_kv_tokens, num_heads)
            if envs.VLLM_SPARSE_INDEXER_PREFILL_LOGITS_SCHEDULE
            and mqa_logits_use_mx_scales()
            else None
        )
        cached = (cu_seqlen_ke - cu_seqlen_ks, schedule_meta)
        chunk.logits_inputs[key] = cached
    return cached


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
    shardq_layer_name: str = "",
    dcp_local_topk: int = 0,
    dcp_prefill_merge_tie_words: int = 0,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    decode_topk_backend = _decode_topk_backend(topk_backend, dcp_world_size)

    # DeepSelect (also the decode top-k of "trtllm_gvr2"), the balanced top-k
    # and the GVR V2 engine ("trtllm_gvr2_nondet") rank SM100's BF16 decode
    # logits directly (DeepSelect also under DCP, whose merge reads them as
    # well); the other top-k backends read an FP32 copy.
    fp32_decode_logits = decode_topk_backend not in (
        "deep_select",
        "balanced",
        "trtllm_gvr2",
    )

    # assert isinstance(attn_metadata, dict)
    # kv_cache is an empty placeholder until bind_kv_cache runs after memory
    # profiling; a cudagraph memory-profiling capture arrives with real
    # (dict) metadata but the placeholder cache, and must only reserve
    # workspace -- exactly like a dummy run.
    if not isinstance(attn_metadata, dict) or kv_cache.numel() == 0:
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

        # Decode rows per step: each decode is padded to 1 + speculative tokens.
        # The profiling run sets the vLLM config; other dummy runs may not.
        max_decode_tokens = 0
        if (cfg := get_current_vllm_config_or_none()) is not None:
            max_decode_tokens = min(
                cfg.scheduler_config.max_num_seqs,
                cfg.scheduler_config.max_num_batched_tokens,
            ) * (1 + cfg.num_speculative_tokens)

        # Dummy allocation for the peak logits memory during inference: a
        # prefill chunk's, or the decode logits, which eager and piecewise
        # steps allocate outside the CUDA graph pools. DeepGEMM emits them in
        # BF16 on SM100 and FP32 elsewhere, each row holding whole KV splits at
        # a 1024-byte stride; the FP32 copy keeps that stride. The chunk
        # splitters cap a prefill chunk at prefill_logits_budget_elems.
        logits_dtype, split_kv = _prefill_logits_dtype()
        row_align = math.lcm(split_kv, 1024 // logits_dtype.itemsize)
        # Same gate as a decode step: the packed DCP merge reads the bf16
        # logits, so its steps hold no FP32 copy.
        use_dcp_topk_merge = _use_dcp_decode_topk_merge(
            dcp_local_topk,
            dcp_world_size > 1,
            cp_kv_cache_interleave_size,
            candidate_blocks is not None,
            max_decode_tokens,
            topk_tokens,
        )
        max_logits_bytes = max(
            prefill_logits_reserved_bytes(),
            _decode_logits_profile_bytes(
                max_decode_tokens,
                max_model_len,
                logits_dtype,
                row_align,
                fp32_decode_logits,
                dcp_local_topk if use_dcp_topk_merge else 0,
                dcp_world_size,
            ),
        )
        if (
            use_fp4_cache
            and topk_tokens == 2048
            and dcp_world_size == 1
            and current_platform.is_device_capability((10, 7))
        ):
            # Kimi K3.1 sm_107 selective prefill indexer: its per-layer scratch
            from vllm.models.kimi_k3.nvidia.specialized_prefill import indexer_step

            max_logits_bytes = max(max_logits_bytes, indexer_step.reserved_bytes())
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
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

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
        # MTP draft decodes are replicated and use an unexpanded slot mapping.
        if use_pcp and num_tokens > k.shape[0]:
            num_tokens //= get_pcp_group().world_size
        k = k[:num_tokens]

    if not skip_k_cache_insert and kv_cache.numel() > 0:
        # kv_cache is an empty placeholder during CUDA-graph memory profiling
        # (before the real cache is allocated); there is nothing to write into.
        assert k is not None
        k, slot_mapping_for_cache = maybe_gather_indexer_k(
            k,
            slot_mapping,
            num_decode_tokens,
            use_pcp,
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
    # The indexer and main MLA may classify the same short extend differently
    # because they use independent decode thresholds. Only the main MLA route
    # can determine whether the top-k indices will be consumed.
    if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
        if dense_mha_layer:
            mla_metadata = attn_metadata.get(dense_mha_layer)
            prefill_metadata = getattr(mla_metadata, "prefill", None)
            if (
                getattr(prefill_metadata, "use_dense_mha", False)
                and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Deliberately leave the buffer untouched. Dense MHA does not
                # consume top-k indices for this batch; clearing it would be
                # unnecessary work.
                return topk_indices_buffer

    # The main MLA layer owns the ShardQ decision; follow its split so both
    # sides agree on which top-k rows exist.
    shardq = None
    prefill_chunks = None
    prefill_chunk_iter = None
    prefill_kv_cache = kv_cache
    prefill_dcp_world_size = dcp_world_size
    if shardq_layer_name:
        mla_shardq = getattr(attn_metadata.get(shardq_layer_name), "shardq", None)
        if mla_shardq is not None:
            shardq = mla_shardq
            # The MLA decode threshold is at least the indexer's, so rows the
            # indexer treats as prefill may be MLA decodes; those stay in place.
            assert num_decode_tokens <= shardq.num_decode_tokens
        if shardq is not None and shardq.gathered_context is not None:
            # A DCP ShardQ step scores its prefill rows over a gathered copy
            # of their keys, as a non-DCP step does: no top-k merge across
            # ranks. Its decode rows keep the DCP decode path.
            assert num_decode_tokens == shardq.num_decode_tokens
            mla_layer = forward_context.no_compile_layers[shardq_layer_name]
            # Each request group of the step is gathered right before its
            # chunks run (one group, gathered once, for almost every step).
            prefill_chunk_iter = shardq.gathered_context.gathered_indexer_chunks(
                mla_layer.kv_cache,
                attn_metadata[shardq_layer_name].block_table,
                kv_cache,
                attn_metadata_narrowed.block_table,
            )
            prefill_chunks = shardq.gathered_context.indexer_chunks
            prefill_dcp_world_size = 1

    # The caller may have computed the query (and weights) of the indexer rows
    # only (ShardQ.indexer_rows): decode rows first, so those keep their index.
    q_compact = (
        shardq is not None
        and q_quant.shape[0] == shardq.indexer_rows_cpu.shape[0]
        and q_quant.shape[0] < hidden_states.shape[0]
    )

    # The buffer must be pre-filled with -1 (the "no token" sentinel) before the
    # top-k kernels scatter valid indices into it. On the fused deepseek_v32
    # nvidia path, _fused_norm_rope_kernel already cleared the same
    # [:num_tokens, :topk] region earlier in this forward, so skip the redundant
    # fill. Neither does a decode-only step into a topk_tokens-wide buffer: the
    # decode top-k writes each row in full, -1 past a short row.
    decode_fills_all = (
        not has_prefill
        and num_decode_tokens == hidden_states.shape[0]
        and topk_indices_buffer.shape[1] == topk_tokens
    )
    if not (skip_topk_buffer_clear or decode_fills_all):
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill and prefill_chunks is None:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None
        prefill_chunks = prefill_metadata.chunks
    # A DCP ShardQ rank owning none of the step's prefill rows (a prefill of
    # fewer tokens than 2 x the DCP size can leave a rank no fold rows) has
    # no chunks: it scores nothing and only takes part in the group gathers
    # (the elif below), like every other rank.
    if has_prefill and prefill_chunks:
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
        assert shardq is None or candidate_blocks is None
        # SM100's logits kernels take BF16 weights: convert once per layer
        # rather than once per chunk (mqa_logits_mx_inputs then keeps them).
        prefill_weights = (
            weights.to(torch.bfloat16)
            if mqa_logits_use_mx_scales() and not current_platform.is_xpu()
            else weights
        )
        tp_split = _tp_split_enabled(dcp_world_size, use_pcp, shardq, candidate_blocks)
        tp_split_rank = get_tp_group().rank_in_group if tp_split else 0
        tp_split_chunks: list[tuple[int, int]] = []
        if (
            not tp_split
            and prefill_chunk_iter is None
            and use_fp4_cache
            and current_platform.is_device_capability_family(100)
        ):
            # Kimi K3.1 sm_107 selective prefill indexer (exact): the whole layer
            from vllm.models.kimi_k3.nvidia.specialized_prefill import indexer_step

            if indexer_step.applicable(
                use_fp4_cache, topk_tokens, q_quant, q_scale, dcp_world_size,
                shardq is not None, candidate_blocks is not None, prefill_chunks,
            ):
                indexer_step.layer_topk(
                    prefill_chunks, prefill_kv_cache, q_quant, q_scale,
                    prefill_weights, topk_indices_buffer,
                )
                prefill_chunks = ()
        if prefill_chunk_iter is None:
            prefill_chunk_iter = ((chunk, prefill_kv_cache) for chunk in prefill_chunks)
        for chunk, prefill_kv_cache in prefill_chunk_iter:
            cu_seqlen_ks = chunk.cu_seqlen_ks
            cu_seqlen_ke = chunk.cu_seqlen_ke
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                ops.cp_gather_indexer_k_quant_cache(
                    prefill_kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )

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

            q_rows: slice | torch.Tensor = slice(chunk.token_start, chunk.token_end)
            topk_rows = q_rows
            if shardq is not None:
                # Score MLA decode rows and this rank's prefill tokens. KV
                # gathers above stay unconditional for continuation chunks
                # that reuse the workspace. The top-k is written compactly, in
                # token order, for the token-sharded attention.
                topk_rows, q_rows, cu_seqlen_ks, cu_seqlen_ke = _shardq_chunk_rows(
                    chunk, shardq, q_compact
                )
            if tp_split:
                # TP-only attention: score this rank's 1/TP of the chunk rows;
                # the top-k is all-gathered over the TP group after the loop.
                lo, hi = _tp_split_rows(
                    chunk.token_end - chunk.token_start, tp_split, tp_split_rank
                )
                q_rows = slice(chunk.token_start + lo, chunk.token_start + hi)
                topk_rows = q_rows
                cu_seqlen_ks = cu_seqlen_ks[lo:hi]
                cu_seqlen_ke = cu_seqlen_ke[lo:hi]
                tp_split_chunks.append((chunk.token_start, chunk.token_end))
            q_slice = q_quant[q_rows]
            q_scale_slice = q_scale[q_rows] if q_scale is not None else None
            chunk_weights = prefill_weights[q_rows]
            topk_indices = topk_indices_buffer[topk_rows, :topk_tokens]

            # DeepGEMM returns compressed logits: row i starts at K position
            # cu_seqlen_ks[i]. None means every row starts at column zero.
            row_starts: torch.Tensor | None = None
            # The histogram merge reads the bf16 logits, also when the top-k
            # reads their fp32 copy (its path must be the same on every rank).
            bf16_logits: torch.Tensor | None = None
            # Empty chunks have no logits; match the other ranks and the warm-up.
            score_bits = 16 if mqa_logits_use_mx_scales() else 32
            if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
                topk_indices.fill_(-1)
            else:
                # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
                # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
                if use_fp4_cache:
                    q_slice_cast = q_slice.view(torch.int8)
                    k_quant_cast = k_quant.view(torch.int8)
                    k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
                else:
                    q_slice_cast = q_slice
                    k_quant_cast = k_quant
                    k_scale_cast = k_scale.view(
                        torch.int32 if mqa_logits_use_mx_scales() else torch.float32
                    ).squeeze(-1)
                if current_platform.is_xpu():
                    if q_scale_slice is not None:
                        raise RuntimeError("XPU fp8_mqa_logits does not support FP4 Q")
                    logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                        q_slice_cast,
                        k_quant_cast,
                        k_scale_cast,
                        chunk_weights,
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                    )
                    row_starts = cu_seqlen_ks
                    row_ends = cu_seqlen_ke
                else:
                    q_scale_slice, chunk_weights = mqa_logits_mx_inputs(
                        q_slice_cast, q_scale_slice, chunk_weights
                    )
                    # Round-robin 4-token Q blocks leave SMs idle when a chunk
                    # has few rows or uneven KV; the cost-balanced schedule
                    # splits the KV work evenly over the SMs.
                    row_ends, schedule_meta = _chunk_logits_schedule(
                        chunk,
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                        k_quant_cast.shape[0],
                        q_slice_cast.shape[1],
                        shardq is not None or bool(tp_split),
                    )
                    logits = fp8_fp4_mqa_logits(
                        (q_slice_cast, q_scale_slice),
                        (k_quant_cast, k_scale_cast),
                        chunk_weights,
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                        chunk.max_seqlen_k,
                        schedule_meta=schedule_meta,
                    )
                    score_bits = 16 if logits.dtype == torch.bfloat16 else 32
                    if dcp_prefill_merge_tie_words:
                        bf16_logits = logits
                    # DeepSelect ranks the bf16 logits in place of their exact fp32
                    # copy, also under DCP (whose merge below reads them as well);
                    # fp32 logits go to the selected top-k backend.
                    # trtllm_gvr2(_nondet) rank the 16-bit logits natively too.
                    keeps_16bit = topk_backend in (
                        "trtllm_gvr2",
                        "trtllm_gvr2_nondet",
                    ) or (
                        _use_deep_select_prefill(
                            logits, row_starts, topk_tokens, topk_backend
                        )
                    )
                    if not keeps_16bit:
                        logits = as_fp32_logits(logits, row_ends)
                if candidate_blocks is not None:
                    # Two-level selection (v4.1): the candidate source
                    # publishes its top blocks; later indexers mask their
                    # scores to them. Both before the row top-k.
                    chunk_candidates = candidate_blocks[
                        chunk.token_start : chunk.token_end
                    ]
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
                # The DCP merge below scores from these logits as well.
                _prefill_topk(
                    logits,
                    row_starts,
                    row_ends,
                    topk_indices,
                    topk_tokens,
                    topk_backend,
                )

            if deinterleave_idx is None:
                # Under the PCP path the top-k already ran over the whole
                # context.
                if _uses_dcp_prefill_hist_merge(
                    dcp_prefill_merge_tie_words,
                    prefill_dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts,
                ):
                    from vllm.models.kimi_k3.nvidia.dsa_kernels.dcp_prefill_topk_merge.hist_merge import (  # noqa: E501
                        dcp_prefill_topk_merge,
                    )

                    dcp_prefill_topk_merge(
                        logits if bf16_logits is None else bf16_logits,
                        topk_indices,
                        dcp_prefill_merge_tie_words,
                    )
                else:
                    _merge_dcp_topk_global(
                        logits,
                        topk_indices,
                        topk_tokens,
                        dcp_rank,
                        prefill_dcp_world_size,
                        cp_kv_cache_interleave_size,
                        row_starts=row_starts,
                        score_bits=score_bits,
                        num_positions=max_model_len,
                    )
            # Free this chunk's logits before the next chunk allocates its own:
            # the profile run has one chunk, so two live chunks would exceed
            # the logits budget it reserved.
            del logits, bf16_logits
        for token_start, token_end in tp_split_chunks:
            _tp_split_gather_topk(
                topk_indices_buffer, token_start, token_end, topk_tokens, tp_split
            )
    elif prefill_chunk_iter is not None:
        # The MLA layer attends the gathered context whether or not this
        # indexer (or this rank) scored prefill rows: gather every group as
        # before. The gathers are collective, so every rank runs them.
        for _ in prefill_chunk_iter:
            pass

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
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        score_bits = 32
        dcp_hook = DCP_DECODE_TOPK_HOOKS.get(k_cache_prefix)
        if dcp_hook is not None and not dcp_hook[0](num_padded_tokens):
            dcp_hook = None
        # ``active`` is the one predicate both sides use (the attention layer reads
        # slots whenever it holds); it must exclude these steps itself.
        if dcp_hook is not None and (needs_padded_path or candidate_blocks is not None):
            raise RuntimeError(
                "DCP decode top-k hook admitted a padded or candidate-block step"
            )
        use_dcp_topk_merge = _use_dcp_decode_topk_merge(
            dcp_local_topk,
            decode_metadata.global_seq_lens is not None,
            cp_kv_cache_interleave_size,
            candidate_blocks is not None,
            num_padded_tokens,
            topk_tokens,
        )
        if current_platform.is_xpu():
            if padded_q_scale is not None:
                raise RuntimeError("XPU fp8_paged_mqa_logits does not support FP4 Q")
            seq_lens_xpu = (
                seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
            )
            logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
                padded_q_quant_cast,
                kv_cache,
                weights[:num_padded_tokens],
                seq_lens_xpu,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len,
            )
        else:
            padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                padded_q_quant_cast, padded_q_scale, weights[:num_padded_tokens]
            )
            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),
                kv_cache,
                decode_weights,
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len=max_model_len,
                indices=decode_metadata.indices,
            )
            if logits.dtype == torch.bfloat16:
                score_bits = 16
            use_dcp_topk_merge = use_dcp_topk_merge and _dcp_topk_merge_reads_logits(
                logits, dcp_local_topk
            )
            # Keeping bf16 halves top-k/candidate reads. SM100 decode is varlen:
            # one context length per row.
            if fp32_decode_logits and not use_dcp_topk_merge and dcp_hook is None:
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

        if dcp_hook is not None and dcp_hook[1](
            logits, decode_metadata, topk_indices_buffer[:num_padded_tokens]
        ):
            pass
        elif use_dcp_topk_merge:
            from vllm.v1.attention.ops.dcp_topk_merge.check import (
                dcp_topk_merge_check_enabled,
            )
            from vllm.v1.attention.ops.dcp_topk_merge.kernels import (
                dcp_topk_merge,
            )

            decode_row_ends = SparseIndexerTopk._row_ends(
                seq_lens, next_n, num_rows
            ).contiguous()
            # Interleave 1: local lengths are at most cdiv(max_model_len, W).
            dcp_topk_merge(
                logits,
                decode_row_ends,
                topk_indices,
                dcp_local_topk,
                max_local_len=cdiv(max_model_len, dcp_world_size),
            )
            if dcp_topk_merge_check_enabled():
                _check_dcp_decode_topk_merge(
                    k_cache_prefix,
                    logits,
                    decode_row_ends,
                    seq_lens,
                    next_n,
                    topk_indices,
                    dcp_local_topk,
                    decode_topk_backend,
                    fp32_decode_logits,
                    attn_metadata_narrowed.max_seq_len,
                    max_model_len,
                    dcp_rank,
                    dcp_world_size,
                    score_bits,
                )
        else:
            # The backend comes from the layer (config is only readable at
            # model construction); dispatchers are cached per backend.
            get_indexer_topk(decode_topk_backend)(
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
                    score_bits=score_bits,
                    num_positions=max_model_len,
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
    shardq_layer_name: str = "",
    dcp_local_topk: int = 0,
    dcp_prefill_merge_tie_words: int = 0,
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
        self._parallel_config = parallel_config
        self.dcp_world_size = parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_world_size > 1 else 0
        self.use_pcp = parallel_config.prefill_context_parallel_size > 1
        self.pcp_shard_decode_requests = parallel_config.pcp_shard_decode_requests
        # Decode merges each rank's packed local top-N in one exchange (exact;
        # 0 keeps the generic merge). Collective over the DCP group.
        self.dcp_local_topk = init_dcp_topk_merge(vllm_config, topk_tokens)
        register_decode_logits_workspace(
            vllm_config,
            max_model_len,
            self.topk_backend,
            topk_tokens,
            self.dcp_local_topk,
            self.dcp_world_size,
            parallel_config.cp_kv_cache_interleave_size,
            candidate_blocks is not None,
        )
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

            if self.dcp_world_size > 1 and current_platform.is_cuda() and has_cutedsl():
                from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (  # noqa: E501
                    register_dcp_candidate_merge_warmup,
                )

                register_dcp_candidate_merge_warmup()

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
            if self.use_pcp and self.dcp_world_size > 1:
                raise NotImplementedError(
                    "The ROCm sparse-indexer path does not support PCP+DCP."
                )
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
            False,
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            candidate_write=self.candidate_write,
            topk_backend=self.topk_backend,
            dcp_local_topk=self.dcp_local_topk,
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
        ``fp8_paged_mqa_logits_cpu``/``topk_transform_512_cpu`` kernels,
        which read the paged K-cache directly via ``page_table`` -- no
        eager gather step, no per-request Python loop.

        ``prefill_metadata.chunks`` always has exactly one entry here:
        ``DeepseekV4CPUIndexerMetadataBuilder`` overrides the base chunk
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
            # block_size * page_width; fp8_paged_mqa_logits_cpu reads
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

                logits = ops.fp8_paged_mqa_logits_cpu(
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
                ops.topk_transform_512_cpu(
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
                # fp8_paged_mqa_logits_cpu wants.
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

                logits = ops.fp8_paged_mqa_logits_cpu(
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
                ops.topk_transform_512_cpu(
                    logits,
                    seq_lens,
                    block_table,
                    out_page_scratch,
                    block_size,
                    topk_indices_buffer[:num_decode_tokens, :topk_tokens],
                )

        return topk_indices_buffer
