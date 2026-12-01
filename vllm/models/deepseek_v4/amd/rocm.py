# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import torch

from vllm import envs
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    kv_connector_may_load_foreign_kv,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_paged_mxfp4_indexer import RocmSparseAttnIndexer
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    refill_derived,
    replace_parameter,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.models.deepseek_v4.amd.seq_parallel_seam import (
    SP_COMPRESSOR_SHARD_LABEL,
    CacheRows,
    CompressorShardPlan,
    SeqParallelStep,
    fp8_1x128_dequant,
    fp8_1x128_quant_pack,
    sp_all_gather_rows,
    sp_config_disable_reasons,
    sp_fp8_form,
    sp_fp8_handoff_check,
    sp_fp8_handoff_clear,
    sp_self_check_enabled,
)
from vllm.models.deepseek_v4.attention import (
    DeepseekV4Attention,
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v4.common.ops import dequantize_and_gather_k_cache
from vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache import (
    _pick_compress_num_splits,
    compress_norm_rope_store_triton,
    compress_norm_rope_store_two_stage_triton,
)
from vllm.models.deepseek_v4.common.ops.save_partial_states import (
    _SAVE_PARTIAL_STATES_KERNEL,
)
from vllm.models.deepseek_v4.compressor import CompressorMetadata, DeepseekCompressor
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import _ON_GFX950, on_gfx1250, on_rdna
from vllm.triton_utils import tl, triton
from vllm.utils.multi_stream_utils import execute_in_parallel
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.indexer import dsa_indexer_uses_fp4
from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import (
    DeepseekV4RocmMxfp4IndexerBackend,
)
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    build_prefill_topk_ragged_indices,
    build_ragged_indices_from_dense,
    rocm_inv_rope_einsum,
    rocm_inverse_rope_rows_,
    rocm_sparse_attn_decode,
    rocm_sparse_attn_prefill,
)
from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import (
    rocm_mxfp4_indexer_k_store,
    rocm_mxfp4_indexer_q_quant,
)
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)


def _wo_a_block_scale_to_e8m0(scale: torch.Tensor) -> torch.Tensor | None:
    """Normalize checkpoint WO_A scales to raw OCP MX E8M0 bytes.

    E8M0 is an unsigned exponent-only scale format with bias 127. A finite
    encoded byte `b` in `[0, 254]` represents `2 ** (b - 127)`;
    `0xFF` is reserved for NaN. This is the vendor-neutral OCP encoding used
    by AMD AITER/OPUS, not an NVIDIA-specific convention. Reference: OCP
    Microscaling Formats (MX) Specification, section 5.4.1:
    https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf

    Loaders may preserve the encoded byte as `float8_e8m0fnu`/`uint8`,
    or decode it to a floating-point power of two. Floating-point inputs are
    accepted only when the original E8M0 byte can be recovered losslessly.
    This function does not quantize or round arbitrary scales.
    """
    if scale.dtype == torch.float8_e8m0fnu:
        # Reinterpret the native E8M0 storage. ``to(uint8)`` would perform a
        # numeric conversion instead of preserving the encoded exponent byte.
        return scale.view(torch.uint8).contiguous()
    if scale.dtype == torch.uint8:
        # The checkpoint loader already exposed the E8M0 wire representation.
        return scale.contiguous()
    if not scale.dtype.is_floating_point:
        return None

    scale_f32 = scale.detach().float()
    if not bool(torch.isfinite(scale_f32).all()) or bool((scale_f32 <= 0).any()):
        return None

    # With no mantissa, E8M0 can represent only exact powers of two. Rebuild
    # the value before encoding so this adapter never silently quantizes a
    # general floating-point checkpoint scale.
    exponent = torch.round(torch.log2(scale_f32))
    if not torch.equal(torch.exp2(exponent), scale_f32):
        return None

    encoded = exponent.to(torch.int32) + 127
    # 0xFF is NaN in OCP E8M0, not a finite exponent.
    if int(encoded.min()) < 0 or int(encoded.max()) > 254:
        return None
    return encoded.to(torch.uint8).contiguous()


def _trust_dsv4_extra_cache_nan_free(
    kv_cache_dtype: str,
    has_kv_transfer: bool,
    has_extra_cache: bool,
) -> bool:
    return (
        _ON_GFX950
        and kv_cache_dtype == "fp8_ds_mla"
        and not has_kv_transfer
        and has_extra_cache
    )


def _indexer_shardq_enabled(vllm_config: VllmConfig) -> bool:
    parallel = vllm_config.parallel_config
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
    return (
        vllm_config.attention_config.sparse_mla_shard_q
        and parallel.tensor_parallel_size > 1
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and cudagraph_mode.mixed_mode() != CUDAGraphMode.FULL
    )


def _aiter_sparse_mla_enabled(has_kv_transfer: bool) -> bool:
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_triton_sparse_mla_enabled():
        return False
    # The aiter kernel does not scrub NaNs, so like the trust check above it
    # needs a cache only the canonical writer has touched.
    if has_kv_transfer:
        logger.warning_once(
            "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA is ignored with a KV "
            "connector that may load non-canonical KV; DeepSeek V4 keeps the "
            "Triton sparse attention."
        )
        return False
    return True


# aiter's sparse MLA prefill is slower than gather + OPUS at 128 heads per
# rank, so prefill takes it only up to 64; decode takes it at any head count.
# A plain fp8 cache takes it at any head count too: gather + OPUS only decodes
# the packed fp8_ds_mla record.
_AITER_SPARSE_MLA_PREFILL_MAX_HEADS = 64


def _aiter_sparse_mla_prefill_enabled(
    num_heads: int, has_kv_transfer: bool, plain_fp8_kv: bool
) -> bool:
    return _aiter_sparse_mla_enabled(has_kv_transfer) and (
        plain_fp8_kv or num_heads <= _AITER_SPARSE_MLA_PREFILL_MAX_HEADS
    )


def _register_plain_fp8_kv_scales(layer: torch.nn.Module, use_aiter: bool) -> None:
    """Unit q / KV scales for a per-tensor fp8 cache. Same buffer names as
    FlashInfer's, so the shared SWA insert, compressor and DSpark find them."""
    if not (use_aiter and _ON_GFX950):
        raise ValueError(
            "--kv-cache-dtype fp8_e4m3 needs gfx950 and the aiter sparse MLA "
            "kernel (VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1), which is off "
            "with a KV connector"
        )
    for name in (
        "_flashinfer_fp8_q_scale",
        "_flashinfer_fp8_q_scale_inv",
        "_flashinfer_fp8_kv_scale",
    ):
        layer.register_buffer(
            name, torch.ones(1, dtype=torch.float32), persistent=False
        )


def _plain_fp8_sparse_mla(
    layer: Any,
    q: torch.Tensor,
    output: torch.Tensor | None,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_indptr: torch.Tensor,
    compressed_k_cache: torch.Tensor | None,
    topk_indices: torch.Tensor | None,
    topk_indptr: torch.Tensor | None,
    positions: torch.Tensor | None = None,
    output_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Sparse MLA through aiter on per-tensor fp8 rows, with fp8 dots. RoPE
    lives inside the 512-wide row, so it runs the rope-free geometry. Both
    caches share one KV scale. The store can apply inverse RoPE and MXFP8."""
    from vllm._aiter_ops import rocm_aiter_ops

    assert output_mxfp8 is None or positions is not None
    rocm_aiter_ops.triton_sparse_mla_fwd(
        q,
        swa_k_cache,
        output,
        layer.scale,
        swa_indptr,
        swa_indices,
        kv_lora_rank=layer.head_dim,
        qk_rope_head_dim=0,
        q_scale=layer._flashinfer_fp8_q_scale,
        kv_scale=layer._flashinfer_fp8_kv_scale,
        attn_sink=layer.attn_sink[: q.shape[1]],
        extra_kv_buffer=compressed_k_cache,
        extra_kv_indptr=topk_indptr,
        extra_kv_indices=topk_indices,
        # The ragged builders remove padding from each live index range.
        has_invalid=False,
        dot_precision="fp8",
        inv_rope_positions=positions,
        inv_rope_cos_sin_cache=(
            None if positions is None else layer.rotary_emb.cos_sin_cache
        ),
        out_mxfp8=output_mxfp8,
    )


def _build_indptr_from_lengths(lengths: torch.Tensor) -> torch.Tensor:
    lengths = lengths.to(dtype=torch.int32).contiguous()
    indptr = torch.zeros(lengths.shape[0] + 1, dtype=torch.int32, device=lengths.device)
    torch.cumsum(lengths, dim=0, out=indptr[1:])
    return indptr


def apply_pre_quantized_block_scaled_mm(
    linear: torch.nn.Module,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
) -> torch.Tensor:
    """Block-scaled fp8 GEMM on pre-quantized activations.

    The fused q/kv norm kernel writes fp8 qr + per-1x128 scales; this
    drives the linear's block-scaled GEMM directly with them, bypassing
    apply_weights which would re-quantize the fp8 input. Only valid for
    the wq_b-style column/replicated linears: their output is the local
    TP shard, so no all-reduce is needed.
    """
    from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
        FP8BlockParams,
    )

    params = FP8BlockParams.from_layer(linear)
    weight_scale = (
        params.weight_scale
        if params.weight_scale_inv is None
        else params.weight_scale_inv
    )
    kernel = linear.quant_method.fp8_linear
    out = kernel.apply_block_scaled_mm(
        A=x_fp8, B=params.weight, As=x_scale, Bs=weight_scale
    )
    return out.to(dtype=kernel.config.out_dtype)


# ROCm sparse prefill keeps this dense combine local so AMD-specific SWA changes
# do not touch the shared DeepSeek V4 cache utilities.
_SPARSE_PREFILL_TOPK_ALIGNMENT = 128


def _default_first_token_threshold() -> int:
    """Max tokens at which the CSA/HCA fork enqueues the default chain first.

    At small batches starting the long default chain first shortens the step
    tail; larger batches saturate the device and aux-first is faster. Only
    tuned on gfx950 (24 tokens = conc 8 with MTP=2); 0 disables elsewhere.
    """
    return 24 if _ON_GFX950 else 0


@triton.jit
def _combine_topk_swa_indices_kernel(
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    left_visible_ptr,
    right_visible_ptr,
    M,
    N,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    SWA_WIDTH: tl.constexpr,
    TOPK_WIDTH: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
    PADDED_SWA_WIDTH: tl.constexpr,
    HAS_IMAGE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    base = tl.load(query_start_loc_ptr)
    query_start = tl.load(query_start_loc_ptr + batch_idx) - base
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1) - base
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    gather_len = tl.load(gather_lens_ptr + batch_idx)
    start_pos = seq_len - query_len
    gather_start = seq_len - gather_len

    for token_idx in range(query_start + worker_id, query_end, num_workers):
        token_idx_in_query = token_idx - query_start
        pos = start_pos + token_idx_in_query
        topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)
        if HAS_IMAGE:
            left = tl.load(left_visible_ptr + token_idx)
            right = tl.load(right_visible_ptr + token_idx)
        else:
            left = 0
            right = 0
        left_add = tl.maximum(left - (WINDOW_SIZE - 1), 0)
        # Prefix caching can resume inside an image span. Do not generate
        # indices outside the SWA rows present in the gathered workspace.
        swa_start = tl.maximum(
            tl.maximum(pos - (WINDOW_SIZE - 1) - left_add, 0), gather_start
        )
        swa_end = tl.minimum(pos + right + 1, seq_len)
        swa_len = tl.maximum(swa_end - swa_start, 0)

        topk_offset = tl.arange(0, PADDED_TOP_K)
        topk_mask = topk_offset < topk_len
        safe_topk_offset = tl.where(topk_offset < TOPK_WIDTH, topk_offset, 0)
        topk_indices = tl.load(
            topk_indices_ptr + token_idx * topk_indices_stride + safe_topk_offset,
            mask=topk_mask,
            other=-1,
        )
        valid_topk = (topk_indices >= 0) & (topk_indices < N)
        topk_indices = tl.where(valid_topk, topk_indices + M * batch_idx, -1)
        tl.store(
            combined_indices_ptr + token_idx * combined_indices_stride + topk_offset,
            topk_indices,
            mask=topk_mask,
        )

        swa_offset = tl.arange(0, PADDED_SWA_WIDTH)
        tl.store(
            combined_indices_ptr
            + token_idx * combined_indices_stride
            + topk_len
            + swa_offset,
            M * batch_idx + N + swa_offset + swa_start - gather_start,
            mask=(swa_offset < swa_len) & (swa_offset < SWA_WIDTH),
        )

        tl.store(combined_lens_ptr + token_idx, topk_len + swa_len)


def combine_topk_swa_indices(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
    max_image_tokens: int = 0,
    left_visible: torch.Tensor | None = None,
    right_visible: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (left_visible is None) != (right_visible is None):
        raise ValueError("left_visible and right_visible must be provided together")
    topk_indices = topk_indices.reshape(topk_indices.shape[0], -1).contiguous()
    num_tokens = topk_indices.shape[0]
    num_reqs = seq_lens.shape[0]
    has_image = left_visible is not None
    # Keep the row shape fixed for a vision model even when a particular batch
    # has no image.
    swa_width = window_size + max_image_tokens
    combined_topk = (
        (topk + swa_width + _SPARSE_PREFILL_TOPK_ALIGNMENT - 1)
        // _SPARSE_PREFILL_TOPK_ALIGNMENT
        * _SPARSE_PREFILL_TOPK_ALIGNMENT
    )
    combined_indices = torch.full(
        (num_tokens, combined_topk),
        fill_value=-1,
        dtype=torch.int32,
        device=topk_indices.device,
    )
    combined_lens = torch.empty(
        num_tokens, dtype=torch.int32, device=topk_indices.device
    )

    num_workers = 128
    _combine_topk_swa_indices_kernel[(num_reqs, num_workers)](
        combined_indices,
        combined_indices.stride(0),
        combined_lens,
        topk_indices,
        topk_indices.stride(0),
        query_start_loc,
        seq_lens,
        gather_lens,
        left_visible if left_visible is not None else topk_indices,
        right_visible if right_visible is not None else topk_indices,
        M,
        N,
        TOP_K=topk,
        COMPRESS_RATIO=compress_ratio,
        WINDOW_SIZE=window_size,
        SWA_WIDTH=swa_width,
        TOPK_WIDTH=topk_indices.shape[-1],
        PADDED_TOP_K=triton.next_power_of_2(topk_indices.shape[-1]),
        PADDED_SWA_WIDTH=triton.next_power_of_2(swa_width),
        HAS_IMAGE=has_image,
    )
    return combined_indices, combined_lens


@triton.jit
def _compute_topk_lens_kernel(
    topk_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    topk,
    is_valid_token_ptr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    is_valid_token = tl.load(is_valid_token_ptr + token_idx)

    count = tl.zeros((), dtype=tl.int32)
    for i in range(0, topk, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        mask = offset < topk
        local_idx = tl.load(
            topk_indices_ptr + token_idx * topk_indices_stride + offset,
            mask=mask,
            other=-1,
        )
        count += tl.sum((local_idx >= 0).to(tl.int32), axis=0)

    tl.store(topk_lens_ptr + token_idx, tl.where(is_valid_token, count, 0))


@triton.jit
def _pack_global_topk_ragged_kernel(
    global_topk_ragged_ptr,
    topk_indptr_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    token_to_req_indices_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    topk,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    out_start = tl.load(topk_indptr_ptr + token_idx)
    out_end = tl.load(topk_indptr_ptr + token_idx + 1)
    out_len = out_end - out_start
    if out_len == 0:
        return

    req_idx = tl.load(token_to_req_indices_ptr + token_idx)
    written = 0
    for start in range(0, topk, BLOCK_SIZE):
        offset = start + tl.arange(0, BLOCK_SIZE)
        local_idx = tl.load(
            topk_indices_ptr + token_idx * topk_indices_stride + offset,
            mask=offset < topk,
            other=-1,
        )
        valid = (offset < topk) & (local_idx >= 0)
        block_numbers = tl.load(
            block_table_ptr + req_idx * block_table_stride + local_idx // block_size,
            mask=valid,
            other=0,
        )
        slot_ids = block_numbers * block_size + local_idx % block_size
        rank = tl.cumsum(valid.to(tl.int32), axis=0) - 1
        tl.store(
            global_topk_ragged_ptr + out_start + written + rank, slot_ids, mask=valid
        )
        written += tl.sum(valid.to(tl.int32), axis=0)


# The strides and the state block size depend on the KV cache layout; keeping
# them out of the compile key lets one warmup variant serve every deployment.
@triton.jit(
    do_not_specialize=[
        "state_cache_stride0",
        "state_cache_stride1",
        "block_table_stride",
        "block_size",
        "pooled_k_stride",
    ]
)
def _compress_pool_kernel(
    state_cache_ptr,
    state_cache_stride0,
    state_cache_stride1,
    token_to_req_indices_ptr,
    positions_ptr,
    kv_slot_mapping_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    pooled_k_ptr,
    pooled_k_stride,
    HEAD_SIZE: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
):
    """The softmax-gated pooling of `_fused_kv_compress_norm_rope_insert_*`,
    stopping before the norm: one bf16 row per boundary token."""
    token_idx = tl.program_id(0)
    # Pool exactly the rows aiter's writer stores; it skips the same tokens.
    if tl.load(kv_slot_mapping_ptr + token_idx) < 0:
        return
    position = tl.load(positions_ptr + token_idx)
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    req_idx = tl.load(token_to_req_indices_ptr + token_idx)

    start = position - (1 + OVERLAP) * COMPRESS_RATIO + 1
    tokens = tl.arange(0, (1 + OVERLAP) * COMPRESS_RATIO)
    pos = start + tokens
    mask_pos = pos >= 0
    block_numbers = tl.load(
        block_table_ptr + req_idx * block_table_stride + pos // block_size,
        mask=mask_pos,
        other=0,
    )
    head_offset = (tokens >= COMPRESS_RATIO).to(tl.int32) * HEAD_SIZE
    row_base = (
        state_cache_ptr
        + block_numbers.to(tl.int64) * state_cache_stride0
        + (pos % block_size) * state_cache_stride1
        + head_offset
    )

    block = tl.arange(0, HEAD_SIZE)
    score = tl.load(
        row_base[:, None] + STATE_WIDTH + block[None, :],
        mask=mask_pos[:, None],
        other=float("-inf"),
    )
    score = tl.softmax(score, dim=0)
    kv = tl.load(row_base[:, None] + block[None, :], mask=mask_pos[:, None], other=0.0)
    compressed_kv = tl.sum(kv * score, axis=0)
    tl.store(
        pooled_k_ptr + token_idx.to(tl.int64) * pooled_k_stride + block,
        compressed_kv.to(tl.bfloat16),
    )


def _compress_pool_warmup_inputs(
    *, head_dim: int, state_width: int, compress_ratio: int, overlap: bool
) -> list[dict[str, object]]:
    # ROCm specializes a pointer on whether its storage is at most 2 GB (see
    # TritonWarmupTensor.ptr_range_bytes). The state cache is a view of the KV
    # pool, whose size depends on the deployment and is usually far above
    # 2 GB, so warm up both variants; the other inputs are small buffers.
    return [
        dict(
            state_cache=TritonWarmupTensor(
                torch.float32,
                shape=(1, 1, 2 * state_width),
                ptr_range_bytes=pool_bytes,
            ),
            token_to_req_indices=TritonWarmupTensor(torch.int32),
            positions=TritonWarmupTensor(torch.int64),
            kv_slot_mapping=TritonWarmupTensor(torch.int64),
            block_table=TritonWarmupTensor(torch.int32, shape=(1, 1)),
            block_size=compress_ratio,
            pooled_k=TritonWarmupTensor(torch.bfloat16, shape=(1, head_dim)),
            state_width=state_width,
            compress_ratio=compress_ratio,
            overlap=overlap,
        )
        for pool_bytes in (0, 1 << 32)
    ]


@triton_kernel_dispatcher_with_warmup(
    kernel=_compress_pool_kernel,
    warmup_inputs=_compress_pool_warmup_inputs,
)
def compress_pool(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    pooled_k: torch.Tensor,
    state_width: int,
    compress_ratio: int,
    overlap: bool,
) -> DispatchSpec:
    """Pool each boundary token's compressor states into a bf16 row of
    `pooled_k`, one program per token. Tensor inputs bind to the kernel's
    `<name>_ptr` arguments; the same launch spec drives the JIT warmup."""
    return (pooled_k.shape[0],), dict(
        state_cache_stride0=state_cache.stride(0),
        state_cache_stride1=state_cache.stride(1),
        block_table_stride=block_table.stride(0),
        pooled_k_stride=pooled_k.stride(0),
        HEAD_SIZE=pooled_k.shape[1],
        STATE_WIDTH=state_width,
        COMPRESS_RATIO=compress_ratio,
        OVERLAP=overlap,
        num_warps=1,
    )


def compute_global_topk_ragged_indices_and_indptr(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    topk_indices = topk_indices.reshape(topk_indices.shape[0], -1).contiguous()
    num_tokens = topk_indices.shape[0]
    topk = topk_indices.shape[1]

    topk_lens = torch.empty(num_tokens, dtype=torch.int32, device=topk_indices.device)
    _compute_topk_lens_kernel[(num_tokens,)](
        topk_lens,
        topk_indices,
        topk_indices.stride(0),
        topk,
        is_valid_token,
        TRITON_BLOCK_SIZE=1024,
    )

    topk_indptr = _build_indptr_from_lengths(topk_lens)
    global_topk_ragged = torch.empty(
        num_tokens * topk,
        dtype=torch.int32,
        device=topk_indices.device,
    )
    if global_topk_ragged.numel() > 0:
        block = min(triton.next_power_of_2(topk), 1024)
        _pack_global_topk_ragged_kernel[(num_tokens,)](
            global_topk_ragged,
            topk_indptr,
            topk_indices,
            topk_indices.stride(0),
            token_to_req_indices,
            block_table,
            block_table.stride(0),
            block_size,
            topk,
            BLOCK_SIZE=block,
        )
    return global_topk_ragged, topk_indptr, topk_lens


def _copy_ragged_to_graph_buffers(
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    ragged_indices_buffer: torch.Tensor,
    ragged_indptr_buffer: torch.Tensor,
    num_rows: int,
    max_entries_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy dynamic ragged metadata into persistent CUDA graph buffers.

    FULL decode graphs capture kernel argument addresses. Keep the returned
    tensors backed by stable storage, while indptr continues to bound reads.
    """
    indptr_out = ragged_indptr_buffer[: num_rows + 1]
    indptr_out.copy_(ragged_indptr, non_blocking=True)

    max_entries = max(num_rows * max_entries_per_row, 1)
    ragged_out = ragged_indices_buffer[:max_entries]
    source_entries = ragged_indices.numel()
    if source_entries > 0:
        ragged_out[:source_entries].copy_(ragged_indices, non_blocking=True)
    if _ON_GFX950:
        # Preserve the graph-stable base pointer while exposing source capacity
        # to the sync-free split selector; indptr still carries the true NNZ.
        ragged_out = ragged_out[: max(source_entries, 1)]
    return ragged_out, indptr_out


@dataclass
class DeepseekV4ROCMAiterMLASparseMetadata(DeepseekV4FlashMLAMetadata):
    """ROCm-specific DeepSeek V4 metadata carrying ragged decode topk."""

    c128a_decode_topk_ragged_indices: torch.Tensor | None = None
    c128a_decode_topk_ragged_indptr: torch.Tensor | None = None
    for_cudagraph_capture: bool = False


@dataclass
class DeepseekV4ROCMAiterSparseSWAMetadata(DeepseekSparseSWAMetadata):
    decode_swa_ragged_indices: torch.Tensor | None = None
    decode_swa_ragged_indptr: torch.Tensor | None = None
    # Built only for the aiter prefill, which reads the SWA cache in place.
    prefill_swa_ragged_indices: torch.Tensor | None = None
    prefill_swa_ragged_indptr: torch.Tensor | None = None


class DeepseekV4ROCMAiterMLASparseMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            # All per-token metadata is built from device query boundaries into
            # persistent buffers, so adaptive verification can replay varlen
            # FULL decode graphs after reallocating drafts across requests.
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.c128a_decode_topk_ragged_indices_buffer: torch.Tensor | None = None
        self.c128a_decode_topk_ragged_indptr_buffer: torch.Tensor | None = None
        if self.compress_ratio == 128:
            max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
            self.c128a_decode_topk_ragged_indices_buffer = torch.empty(
                max_tokens * self.c128a_max_compressed,
                dtype=torch.int32,
                device=self.device,
            )
            self.c128a_decode_topk_ragged_indptr_buffer = torch.empty(
                max_tokens + 1,
                dtype=torch.int32,
                device=self.device,
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV4ROCMAiterMLASparseMetadata:
        base = super().build(
            common_prefix_len=common_prefix_len,
            common_attn_metadata=common_attn_metadata,
            fast_build=fast_build,
        )

        ragged_indices = None
        ragged_indptr = None
        dense_decode = base.c128a_global_decode_topk_indices
        decode_lens = base.c128a_decode_topk_lens
        if dense_decode is not None and decode_lens is not None:
            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
                dense_decode.reshape(dense_decode.shape[0], -1),
                decode_lens,
            )
            assert self.c128a_decode_topk_ragged_indices_buffer is not None
            assert self.c128a_decode_topk_ragged_indptr_buffer is not None
            ragged_indices, ragged_indptr = _copy_ragged_to_graph_buffers(
                ragged_indices,
                ragged_indptr,
                self.c128a_decode_topk_ragged_indices_buffer,
                self.c128a_decode_topk_ragged_indptr_buffer,
                dense_decode.shape[0],
                self.c128a_max_compressed,
            )

        return DeepseekV4ROCMAiterMLASparseMetadata(
            **vars(base),
            c128a_decode_topk_ragged_indices=ragged_indices,
            c128a_decode_topk_ragged_indptr=ragged_indptr,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> DeepseekV4ROCMAiterMLASparseMetadata:
        metadata = cast(
            DeepseekV4ROCMAiterMLASparseMetadata,
            super().build_for_cudagraph_capture(common_attn_metadata),
        )
        metadata.for_cudagraph_capture = _ON_GFX950
        return metadata


class DeepseekV4ROCMAiterSparseSWAMetadataBuilder(DeepseekSparseSWAMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            # SWA indices, lengths, and token-to-request mappings are built from
            # device boundaries into persistent buffers, so adaptive verification
            # can replay varlen FULL decode graphs safely.
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    # Keep fused multi-step decode disabled until update_draft_decode_metadata()
    # also refreshes the ROCm-specific ragged SWA indices and indptrs.
    supports_draft_decode_metadata_update = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        # The non-causal (DSpark draft) path widens each token's SWA index list
        # to ``noncausal_index_width`` (>= window_size), so size the persistent
        # ragged buffer to the wider bound to cover both causal and non-causal.
        swa_index_width = max(self.window_size, self.noncausal_index_width)
        self.decode_swa_ragged_indices_buffer = torch.empty(
            max_tokens * swa_index_width,
            dtype=torch.int32,
            device=self.device,
        )
        self.decode_swa_ragged_indptr_buffer = torch.empty(
            max_tokens + 1,
            dtype=torch.int32,
            device=self.device,
        )
        # The ragged prefill SWA indices are only read by the aiter prefill, so
        # build them under the same head-count gate the attention layer uses.
        self._use_aiter_sparse_mla_prefill = _aiter_sparse_mla_prefill_enabled(
            self.vllm_config.model_config.get_num_attention_heads(
                self.vllm_config.parallel_config
            ),
            kv_connector_may_load_foreign_kv(self.vllm_config),
            self.vllm_config.cache_config.cache_dtype == "fp8_e4m3",
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
    ) -> DeepseekV4ROCMAiterSparseSWAMetadata:
        base = super().build(
            common_prefix_len=common_prefix_len,
            common_attn_metadata=common_attn_metadata,
            fast_build=fast_build,
            replay_start=replay_start,
        )

        prefill_ragged_indices = None
        prefill_ragged_indptr = None
        if (
            self._use_aiter_sparse_mla_prefill
            and base.num_prefill_tokens > 0
            and base.prefill_swa_indices is not None
            and base.prefill_swa_lens is not None
        ):
            # Paged-coordinate rows (image visibility included), so every
            # layer's prefill shares one build.
            prefill_ragged_indices, prefill_ragged_indptr = (
                build_ragged_indices_from_dense(
                    base.prefill_swa_indices.reshape(base.num_prefill_tokens, -1),
                    base.prefill_swa_lens,
                )
            )

        ragged_indices = None
        ragged_indptr = None
        if (
            base.num_decode_tokens > 0
            and base.decode_swa_indices is not None
            and base.decode_swa_lens is not None
        ):
            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
                base.decode_swa_indices.reshape(
                    base.num_decode_tokens, base.decode_swa_width
                ),
                base.decode_swa_lens,
            )
            ragged_indices, ragged_indptr = _copy_ragged_to_graph_buffers(
                ragged_indices,
                ragged_indptr,
                self.decode_swa_ragged_indices_buffer,
                self.decode_swa_ragged_indptr_buffer,
                base.num_decode_tokens,
                base.decode_swa_width,
            )

        return DeepseekV4ROCMAiterSparseSWAMetadata(
            **vars(base),
            decode_swa_ragged_indices=ragged_indices,
            decode_swa_ragged_indptr=ragged_indptr,
            prefill_swa_ragged_indices=prefill_ragged_indices,
            prefill_swa_ragged_indptr=prefill_ragged_indptr,
        )


class DeepseekV4ROCMAiterMLASparseBackend(DeepseekV4SparseMLABackend):
    # fp8_e4m3 selects plain per-tensor fp8 KV rows instead of the UE8M0
    # block-scaled fp8_ds_mla record; aiter sparse MLA only.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        *DeepseekV4SparseMLABackend.supported_kv_cache_dtypes,
        "fp8_e4m3",
    ]

    @staticmethod
    def get_name() -> str:
        return "ROCM_FLASHMLA_SPARSE_DSV4"

    @staticmethod
    def get_builder_cls() -> type["DeepseekV4ROCMAiterMLASparseMetadataBuilder"]:
        return DeepseekV4ROCMAiterMLASparseMetadataBuilder


# dsv4_rowlocal_attention: full (all-head) wq_b / wo_a / wo_b / attn_sink. The
# wq_b and wo_a TP shards become row views of them; wo_b's full copy is extra.
ATTN_ROWLOCAL_LABEL = "dsv4_rowlocal_attention"
# One dispatch line per rank.
_ATTN_ROWLOCAL_LOGGED = [False]
# Compress ratios whose row-local sparse MLA variants are compiled.
_ROWLOCAL_WARMED: set[int] = set()
# Compress ratios whose windowed prefill top-k stream was logged.
_ROWLOCAL_RAGGED_WINDOW_LOGGED: set[int] = set()

# dsv4_rowlocal_input: no layer-input gather; ranks exchange only the rows their
# compressor windows read, then all-gather their per-row projection results.
ROWLOCAL_INPUT_LABEL = "dsv4_rowlocal_input"
_ROWLOCAL_INPUT_LOGGED = [False]
_ROWLOCAL_INPUT_CHECKED: set[int] = set()
# compress ratio -> whether its layers take the compressor shard.
_SP_COMP_SHARD_DECIDED: dict[int, bool] = {}
# One dispatch line per rank for the compressor shard.
_SP_COMP_SHARD_LOGGED = [False]


def _sp_save_states(c, cmd, part, positions, plan, which) -> None:
    """save_partial_states of the plan's slice ('s') or replicated ('r') rows."""
    kv, score = part.split([c.coff * c.head_dim, c.coff * c.head_dim], dim=-1)
    state_cache = c.state_cache.kv_cache
    _SAVE_PARTIAL_STATES_KERNEL(
        kv=kv,
        score=score,
        ape=c.ape,
        positions=plan.sub(positions, which),
        state_cache=state_cache,
        slot_mapping=plan.sub(cmd.slot_mapping, which),
        block_size=cmd.block_size,
        state_width=state_cache.shape[-1] // 2,
        compress_ratio=c.compress_ratio,
        pdl_kwargs={},
    )


def _sp_compress_rows(c, cmd, positions, rot, attn_metadata, plan) -> None:
    """DeepseekCompressor._compress_norm_rope_store on the plan's compress list
    only."""
    state_cache = c.state_cache.kv_cache
    kmd = cast(Any, attn_metadata[c.k_cache_prefix])
    kw: dict[str, Any] = dict(
        state_cache=state_cache,
        num_actual=plan.n_c,
        token_to_req_indices=plan.sub(cmd.token_to_req_indices, "c"),
        positions=plan.sub(positions, "c"),
        slot_mapping=plan.sub(cmd.slot_mapping, "c"),
        block_table=cmd.block_table,
        block_size=cmd.block_size,
        state_width=state_cache.shape[-1] // 2,
        cos_sin_cache=rot.cos_sin_cache,
        kv_cache=c._static_forward_context[c.k_cache_prefix].kv_cache,
        k_cache_metadata=SimpleNamespace(slot_mapping=plan.sub(kmd.slot_mapping, "c")),
        pdl_kwargs={},
        head_dim=c.head_dim,
        rope_head_dim=c.rope_head_dim,
        compress_ratio=c.compress_ratio,
        overlap=c.overlap,
        use_fp4_cache=c.use_fp4_cache,
        rms_norm_weight=c.norm.weight,
        rms_norm_eps=c.rms_norm_eps,
        quant_block=c._quant_block,
        token_stride=c._token_stride,
        scale_dim=c._scale_dim,
    )
    if c._use_two_stage_fused_compressor:
        # Pin the full step's kernel choice and stage-1 split.
        n_all = cmd.slot_mapping.shape[0]
        nd = min(max(cmd.num_decode_tokens or 0, 0), n_all)
        compress_norm_rope_store_two_stage_triton(
            **kw,
            num_decode_tokens=int(np.searchsorted(plan.c_idx_np, nd)),
            compress_scratch=c._compress_scratch,
            num_splits=_pick_compress_num_splits(
                n_all - nd, c.compress_ratio, c.head_dim
            ),
        )
    else:
        compress_norm_rope_store_triton(**kw)


def sp_compressor_shard_run(
    x, positions, plan, weight, split, mods, attn_metadata, comm
) -> None:
    """One layer's compressor shard: slice and replicated GEMMs, state saves,
    compress and row exchange. x [M, H] needs only the rows the plan reads."""
    fs = (
        torch.mm(x[plan.s_lo : plan.s_hi], weight.T, out_dtype=torch.float32)
        if plan.s_hi > plan.s_lo
        else None
    )
    fr = (
        torch.mm(x.index_select(0, plan.r_idx), weight.T, out_dtype=torch.float32)
        if plan.n_r
        else None
    )
    parts_s = fs.split(split, dim=-1) if fs is not None and split else (fs,)
    parts_r = fr.split(split, dim=-1) if fr is not None and split else (fr,)
    for k, (c, cmd, rot) in enumerate(mods):
        # The slice first, the replicated rows last (they win where both write).
        if fs is not None:
            _sp_save_states(c, cmd, parts_s[k], positions, plan, "s")
        if fr is not None:
            _sp_save_states(c, cmd, parts_r[k], positions, plan, "r")
        if plan.n_c:
            _sp_compress_rows(c, cmd, positions, rot, attn_metadata, plan)
    rows = []
    for c, _, _ in mods:
        kmd = cast(Any, attn_metadata[c.k_cache_prefix])
        kv = c._static_forward_context[c.k_cache_prefix].kv_cache
        rows.append((CacheRows(kv, c._token_stride, c._scale_dim), kmd.slot_mapping))
    plan.exchange(comm, rows[0], rows[1] if len(rows) > 1 else None)


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same shape, stride, dtype and bytes."""
    return (
        a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
        and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    )


class DeepseekV4ROCMAiterMLAAttention(DeepseekV4Attention):
    """ROCm sparse MLA attention layer for DeepSeek V4."""

    backend_cls = DeepseekV4ROCMAiterMLASparseBackend
    # Set around an SP step: return wo_b's partial sum for the reduce-scatter.
    _sp_defer_reduce = False
    # Set around a row-local SP step: return this rank's rows, already reduced.
    _sp_rowlocal: SeqParallelStep | None = None
    # The current SP step, set by the decoder layer for the compressor shard.
    _sp_step: SeqParallelStep | None = None
    # forward receives this rank's own input rows instead of all M rows.
    _sp_input_rows = False
    # dsv4_rowlocal_input armed for this layer.
    _sp_rowlocal_input = False

    def _get_indexer_cls(self, vllm_config: VllmConfig) -> type[DeepseekV4Indexer]:
        if dsa_indexer_uses_fp4(vllm_config):
            # aiter's paged MXFP4 kernels write and score the index K cache.
            return DeepseekV4RocmMxfp4Indexer
        return super()._get_indexer_cls(vllm_config)

    def __init__(self, *args, **kwargs):
        vllm_config = args[0] if args else kwargs["vllm_config"]
        super().__init__(*args, **kwargs)
        self._has_foreign_kv_writer = kv_connector_may_load_foreign_kv(vllm_config)
        self._sp_vllm_config = vllm_config
        self._sp_comp_shard: bool | None = None
        # Block scale for the preshuffled weight; None = not preshuffled.
        self._wqa_wkv_scale: torch.Tensor | None = None
        self._wo_b_scale: torch.Tensor | None = None
        self._wo_a_fp8_weight: torch.Tensor | None = None
        self._wo_a_e8m0_scale: torch.Tensor | None = None
        self._wo_a_cos_cache: torch.Tensor | None = None
        self._wo_a_sin_cache: torch.Tensor | None = None
        self._fused_compressor_weight: torch.Tensor | None
        self.register_buffer("_fused_compressor_weight", None, persistent=False)
        self._fused_compressor_split_sizes: tuple[int, int] | None = None

        if self.indexer is None:
            # Dense layers have no compressor work to overlap; HCA layers
            # (compressor, no indexer) keep the streams for the dual-stream
            # fork below.
            if self.compressor is None:
                self.aux_stream_list = None
        else:
            # Disable indexer inner overlap.
            self.indexer.aux_stream = None
            if _indexer_shardq_enabled(vllm_config):
                # The indexer scores this rank's ShardQ tokens, then gathers
                # the top-k back into token order: attention stays head-sharded.
                k_cache = self.indexer.k_cache
                k_cache.use_shardq = k_cache.gather_shardq_topk = True
                # The MXFP4 op gathers the full query itself.
                self.indexer.shardq_compact_query = not self.indexer.use_fp4_kv
        self._use_aiter_sparse_mla_decode = _aiter_sparse_mla_enabled(
            self._has_foreign_kv_writer
        )
        self._plain_fp8_kv = self.kv_cache_torch_dtype == torch.float8_e4m3fn
        self._use_aiter_sparse_mla_prefill = _aiter_sparse_mla_prefill_enabled(
            self.n_local_heads, self._has_foreign_kv_writer, self._plain_fp8_kv
        )
        if self._plain_fp8_kv:
            _register_plain_fp8_kv_scales(self, self._use_aiter_sparse_mla_decode)
        # dsv4_rowlocal_attention: the full-head weights (unset unless loaded).
        self._rowlocal_full = False
        self._rowlocal_ok: bool | None = None
        self._rowlocal_added_bytes = 0
        self._wo_b_full_scale: torch.Tensor | None = None
        self._wo_a_full_fp8_weight: torch.Tensor | None = None
        self._wo_a_full_e8m0_scale: torch.Tensor | None = None
        if vllm_config.attention_config.dsv4_rowlocal_attention:
            self._init_rowlocal_full(vllm_config)
        if vllm_config.attention_config.dsv4_rowlocal_input:
            if not vllm_config.attention_config.dsv4_rowlocal_attention:
                logger.warning_once(
                    "%s ignored: needs dsv4_rowlocal_attention", ROWLOCAL_INPUT_LABEL
                )
            elif self._rowlocal_full:
                self._sp_rowlocal_input = True

    def _init_rowlocal_full(self, vllm_config: VllmConfig) -> None:
        """Register a backbone layer's full wq_b / wo_a / wo_b / attn_sink, only
        if row-local attention can engage (about 15 GiB per GPU)."""
        from vllm.model_executor.layers.linear import ReplicatedLinear
        from vllm.model_executor.model_loader.weight_utils import (
            default_weight_loader,
        )
        from vllm.model_executor.models.utils import extract_layer_index

        config = vllm_config.model_config.hf_config
        if (
            get_tensor_model_parallel_world_size() == 1
            or self.compress_ratio <= 1
            or extract_layer_index(self.prefix) >= config.num_hidden_layers
        ):
            return
        if not vllm_config.attention_config.dsv4_seq_parallel:
            reasons = ["needs dsv4_seq_parallel"]
        else:
            reasons = sp_config_disable_reasons(vllm_config)
        if not (
            self._use_aiter_sparse_mla_decode and self._use_aiter_sparse_mla_prefill
        ):
            reasons.append("the AITER sparse MLA kernel is off")
        if self._plain_fp8_kv:
            reasons.append("--kv-cache-dtype fp8_e4m3")
        if not (_ON_GFX950 and envs.VLLM_ROCM_USE_AITER_FP8BMM):
            reasons.append("no gfx950 FP8 wo_a BMM (VLLM_ROCM_USE_AITER_FP8BMM)")
        if reasons:
            logger.warning_once(
                "%s ignored, full attention weights not loaded: %s",
                ATTN_ROWLOCAL_LABEL,
                ", ".join(reasons),
            )
            return
        quant_config = vllm_config.quant_config
        self.wq_b_full = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{self.prefix}.wq_b_full",
        )
        self.wo_a_full = ReplicatedLinear(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{self.prefix}.wo_a_full",
        )
        self.wo_a_full.is_bmm = True
        self.wo_a_full.bmm_batch_size = self.n_groups
        self.wo_b_full = ReplicatedLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{self.prefix}.wo_b_full",
        )
        sink = torch.nn.Parameter(
            torch.full((self.n_heads,), -float("inf"), dtype=torch.float32),
            requires_grad=False,
        )
        sink.weight_loader = default_weight_loader
        self.attn_sink_full = sink
        self._rowlocal_full = True

    def _prepare_rowlocal_full(self) -> int:
        """Rebind the TP wq_b / wo_a shards as checked row views of the full
        weights; check wo_b. Returns the bytes added."""
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            get_fp8_block_weight_scale,
        )

        rank = get_tensor_model_parallel_rank()
        tp = get_tensor_model_parallel_world_size()
        added = 0
        for name in ("wq_b", "wo_a"):
            part, full = getattr(self, name), getattr(self, f"{name}_full")
            pw, fw = part.weight, full.weight
            ps, fs = get_fp8_block_weight_scale(part), get_fp8_block_weight_scale(full)
            assert ps is not None and fs is not None
            n, ns = pw.shape[0], ps.shape[0]
            assert fw.shape[0] == n * tp and fs.shape[0] == ns * tp
            vw = fw.data[rank * n : (rank + 1) * n]
            vs = fs.data[rank * ns : (rank + 1) * ns]
            if not (_bytes_equal(pw.data, vw) and _bytes_equal(ps.data, vs)):
                raise RuntimeError(
                    f"{ATTN_ROWLOCAL_LABEL}: {self.prefix}.{name} TP shard differs "
                    f"from the full weight's rows on rank {rank}"
                )
            # Rebind (replace_parameter would copy into the shard's storage).
            pw.data = vw
            ps.data = vs
            added += (fw.numel() - vw.numel()) * fw.element_size()
            added += (fs.numel() - vs.numel()) * fs.element_size()
        pw, fw = self.wo_b.weight, self.wo_b_full.weight
        ps = get_fp8_block_weight_scale(self.wo_b)
        fs = get_fp8_block_weight_scale(self.wo_b_full)
        assert ps is not None and fs is not None
        # Shuffled weights: a column slice is not the shard's layout.
        if not is_weights_pre_processed():
            k, ks = pw.shape[1], ps.shape[1]
            if not (
                torch.equal(
                    pw.data.view(torch.uint8),
                    fw.data[:, rank * k : (rank + 1) * k].view(torch.uint8),
                )
                and torch.equal(ps.data, fs.data[:, rank * ks : (rank + 1) * ks])
            ):
                raise RuntimeError(
                    f"{ATTN_ROWLOCAL_LABEL}: {self.prefix}.wo_b TP shard differs "
                    f"from the full weight's columns on rank {rank}"
                )
        added += fw.numel() * fw.element_size() + fs.numel() * fs.element_size()
        return added

    def _uses_fp8_ds_mla_layout(self) -> bool:
        return get_current_vllm_config().cache_config.cache_dtype != "fp8_e4m3"

    def _run_sequential_pipeline(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        o_padded: torch.Tensor,
    ) -> None:
        """Disable ROCm streams when the current execution region cannot overlap."""
        aux_streams = self.aux_stream_list
        self.aux_stream_list = None
        try:
            qr_kv, kv_score, indexer_kv_score, indexer_weights = (
                self._input_projections_sp(hidden_states, positions)
            )
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
            self._prepare_and_attn(
                hidden_states,
                qr,
                kv,
                qr_scale,
                kv_score,
                indexer_kv_score,
                indexer_weights,
                positions,
                o_padded,
            )
        finally:
            self.aux_stream_list = aux_streams

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sp_rowlocal = self._sp_rowlocal
        if sp_rowlocal is not None:
            if self._sp_input_rows:
                return self._forward_rowlocal_input(
                    positions, hidden_states, sp_rowlocal
                )
            return self._forward_rowlocal(positions, hidden_states, sp_rowlocal)
        # Pre-allocate attention output with FlashMLA-padded head count.
        # The op writes into `o_padded`; we slice to n_local_heads after.
        num_tokens = hidden_states.shape[0]
        o_padded = torch.empty(
            (num_tokens, self.padded_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        if current_platform.enable_multi_stream_overlap(
            self.aux_stream_list, get_forward_context().attn_metadata
        ):
            # The ROCm override consumes these sentinels inside the capture
            # boundary, moving the stream fan-out ahead of the projections.
            self._prepare_and_attn(
                hidden_states,
                None,
                None,
                None,
                None,
                None,
                None,
                positions,
                o_padded,
            )
        else:
            self._run_sequential_pipeline(hidden_states, positions, o_padded)

        o = o_padded[:, : self.n_local_heads, :]

        # Inverse-RoPE + wo_a + wo_b output projection (platform-specific).
        return self._o_proj(o, positions)

    def _input_projections_sp(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """_run_parallel_input_projections; compressor scores are None on steps
        the compressor shard runs."""
        sp = self._sp_step
        if sp is None or not self._sp_compressor_shard(hidden_states, positions, sp):
            return self._run_parallel_input_projections(hidden_states)
        qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
        indexer_weights = None
        if self.indexer is not None:
            indexer_weights, _ = self.indexer.weights_proj(hidden_states)
        return qr_kv, None, None, indexer_weights

    def _sp_comp_shard_supported(self) -> bool:
        """Whether this layer's compressors can be window-sharded (cached)."""
        ok = self._sp_comp_shard
        if ok is not None:
            return ok
        comp, idx = self.compressor, self.indexer
        ok = (
            self._sp_rowlocal_input
            and comp is not None
            and type(comp) is DeepseekCompressor
            and comp.head_dim == 512
        )
        if ok and idx is None:
            # HCA layer: C128 main compressor, ROCm two-stage compress.
            ok = comp.compress_ratio == 128 and comp._use_two_stage_fused_compressor
        elif ok:
            # CSA layer: C4 main and C4 indexer compressors, one fused GEMM.
            ic = idx.compressor
            ok = (
                comp.compress_ratio == 4
                and type(ic) is DeepseekCompressor
                and ic.compress_ratio == 4
                and ic.head_dim == 128
                and not ic.use_fp4_cache
                and self._fused_compressor_weight is not None
                and self._fused_compressor_split_sizes is not None
            )
        if ok:
            # Prefix-cache hits must land on compress-ratio multiples, and no KV
            # connector may resume rows elsewhere.
            cfg = self._sp_vllm_config
            ok = (
                int(cfg.cache_config.block_size) % comp.compress_ratio == 0
                and cfg.kv_transfer_config is None
            )
        if ok:
            # fp8_ds_mla paged rows, bound after the memory-profile run.
            kv = comp._static_forward_context[comp.k_cache_prefix].kv_cache
            if not torch.is_tensor(kv) or kv.numel() == 0:
                return False
            ok = kv.dim() == 3 and kv.dtype == torch.uint8
            if ok and idx is not None:
                ikv = idx.compressor._static_forward_context[
                    idx.compressor.k_cache_prefix
                ].kv_cache
                ok = ikv.dim() == 3 and ikv.dtype == torch.uint8
        self._sp_comp_shard = ok
        if self._sp_rowlocal_input and comp is not None:
            ratio = comp.compress_ratio
            if ratio not in _SP_COMP_SHARD_DECIDED:
                _SP_COMP_SHARD_DECIDED[ratio] = ok
                logger.info(
                    "%s: C%d layers %s on rank %d%s",
                    ROWLOCAL_INPUT_LABEL,
                    ratio,
                    "take the compressor shard and row-local input"
                    if ok
                    else "keep the gathered layer input and TP compressors",
                    get_tensor_model_parallel_rank(),
                    ""
                    if ok or idx is None or not idx.compressor.use_fp4_cache
                    else " (MXFP4 indexer cache; use indexer_kv_dtype=fp8)",
                )
        return ok

    def _sp_comp_mods(self, attn_metadata: dict[str, Any]):
        """(GEMM weight, split, [(compressor, metadata, rotary)])."""
        comp = self.compressor
        assert comp is not None
        smd = cast(CompressorMetadata, attn_metadata[comp.state_cache.prefix])
        if self.indexer is None:
            return comp.fused_wkv_wgate.weight, None, [(comp, smd, self.rotary_emb)]
        ic = self.indexer.compressor
        imd = cast(CompressorMetadata, attn_metadata[ic.state_cache.prefix])
        return (
            self._fused_compressor_weight,
            self._fused_compressor_split_sizes,
            [(comp, smd, self.rotary_emb), (ic, imd, self.indexer_rotary_emb)],
        )

    def _sp_comp_plan(
        self, sp: SeqParallelStep, smd: CompressorMetadata, device, sp_aligned: bool
    ) -> CompressorShardPlan:
        """This step's plan for this compress ratio, shared by its layers."""
        comp = self.compressor
        assert comp is not None
        ratio = comp.compress_ratio
        plans = sp.__dict__.setdefault("_comp_plans", {})
        plan = plans.get((ratio, sp_aligned))
        if plan is None:
            cfg = self._sp_vllm_config
            spec = cfg.speculative_config
            max_dec_q = 1 + ((spec.num_speculative_tokens or 0) if spec else 0)
            align = int(cfg.cache_config.block_size)
            assert smd.query_start_loc_cpu is not None
            assert smd.seq_lens_cpu_upper_bound is not None
            qsl = smd.query_start_loc_cpu.numpy()
            ub = smd.seq_lens_cpu_upper_bound.numpy()[: len(qsl) - 1]
            plan = CompressorShardPlan(
                sp, ratio, qsl, ub, sp.m, max_dec_q, align, device, sp_aligned
            )
            plans[(ratio, sp_aligned)] = plan
            if not _SP_COMP_SHARD_LOGGED[0]:
                _SP_COMP_SHARD_LOGGED[0] = True
                logger.info(
                    "%s: compressor window-sharded on rank %d (%s, C%d: %d rows, "
                    "%d replicated, slice [%d, %d), %d of %d prefill boundaries "
                    "owned, hit alignment %d)",
                    SP_COMPRESSOR_SHARD_LABEL,
                    sp.comm.rank,
                    comp.prefix,
                    ratio,
                    sp.m,
                    plan.n_r,
                    plan.s_lo,
                    plan.s_hi,
                    plan.n_own,
                    plan.n_bnd,
                    align,
                )
        return plan

    def _sp_comp_metadata_ok(self, attn_metadata) -> bool:
        if not isinstance(attn_metadata, dict) or not self._sp_comp_shard_supported():
            return False
        comp = self.compressor
        assert comp is not None
        smd = cast(CompressorMetadata, attn_metadata[comp.state_cache.prefix])
        return (
            smd.query_start_loc_cpu is not None
            and smd.seq_lens_cpu_upper_bound is not None
        )

    def _sp_compressor_shard(
        self, x: torch.Tensor, positions: torch.Tensor, sp: SeqParallelStep
    ) -> bool:
        """Run the compressor shard on a gathered SP step; False when not
        eligible (the TP compressors run)."""
        attn_metadata = get_forward_context().attn_metadata
        if not self._sp_comp_metadata_ok(attn_metadata):
            return False
        weight, split, mods = self._sp_comp_mods(attn_metadata)
        plan = self._sp_comp_plan(sp, mods[0][1], x.device, sp_aligned=False)
        sp_compressor_shard_run(
            x, positions, plan, weight, split, mods, attn_metadata, sp.comm
        )
        return True

    # dsv4_rowlocal_attention: from wq_b on, each rank runs all heads on its own
    # rows; caches and top-k lists still cover every row.
    def rowlocal_ready(self) -> bool:
        """Whether this layer runs row-local on the current sequence-parallel
        step. The same answer on every rank."""
        ok = self._rowlocal_ok
        if ok is None:
            ok = (
                self._rowlocal_full
                and self.compressor is not None
                and self._use_aiter_sparse_mla_decode
                and self._use_aiter_sparse_mla_prefill
                and self._wo_a_fp8_weight is not None
                and self._wo_a_full_fp8_weight is not None
                and self._wo_a_full_e8m0_scale is not None
                and self._wo_b_full_scale is not None
                and self._wq_b_uses_aiter_block_scaled
                and self.n_heads % 64 == 0
            )
            if ok:
                # The SWA cache is bound after profiling; cache only a settled answer.
                cache = self.swa_cache_layer.kv_cache
                if not torch.is_tensor(cache) or cache.numel() == 0:
                    return False
                ok = cache.dtype == torch.uint8
            self._rowlocal_ok = ok
        # Dummy runs carry no attention metadata; they take the TP path.
        return ok and isinstance(get_forward_context().attn_metadata, dict)

    def _forward_rowlocal(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        sp: SeqParallelStep,
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        m = hidden_states.shape[0]
        a = min(sp.start, m)
        b = min(sp.start + sp.s, m)
        n = b - a
        # The input side of _run_sequential_pipeline, streams off.
        aux_streams = self.aux_stream_list
        self.aux_stream_list = None
        try:
            qr_kv, kv_score, indexer_kv_score, indexer_weights = (
                self._input_projections_sp(hidden_states, positions)
            )
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
            assert qr_scale is not None, "row-local attention needs the fp8 qr"
            q = None
            if n > 0:
                q = apply_pre_quantized_block_scaled_mm(
                    self.wq_b_full, qr[a:b], qr_scale[a:b]
                ).view(n, self.n_heads, self.head_dim)
            q = self._rowlocal_qnorm_rope_kv_insert(
                q, kv, positions, a, b, attn_metadata
            )
            index_q = index_q_scale = index_weights = None
            if self.indexer is not None:
                assert indexer_weights is not None
                index_q, index_q_scale, index_weights = self.indexer(
                    hidden_states,
                    qr,
                    indexer_kv_score,
                    indexer_weights,
                    positions,
                    self.indexer_rotary_emb,
                    qr_scale,
                )
            assert self.compressor is not None
            self.compressor(kv_score, positions, self.rotary_emb)
            if self.indexer is not None and index_q is not None:
                assert index_weights is not None
                q_quant = (
                    (index_q, index_q_scale) if index_q_scale is not None else index_q
                )
                # Fills the top-k rows of every token; this rank reads [a, b).
                self.indexer.indexer_op(hidden_states, q_quant, None, index_weights)
        finally:
            self.aux_stream_list = aux_streams
        out = hidden_states.new_zeros((sp.s, self.hidden_size)) if n < sp.s else None
        if q is not None:
            y = self._rowlocal_attn_out(q, a, b, attn_metadata, positions)
            if out is None:
                out = y
            else:
                out[:n].copy_(y)
        assert out is not None
        if not _ATTN_ROWLOCAL_LOGGED[0]:
            _ATTN_ROWLOCAL_LOGGED[0] = True
            logger.info(
                "%s: row-local attention dispatched on rank %d (%s: rows [%d, %d) "
                "of %d, %d heads, full wq_b/wo_a/wo_b, no attention "
                "reduce-scatter)",
                ATTN_ROWLOCAL_LABEL,
                get_tensor_model_parallel_rank(),
                self.prefix,
                a,
                b,
                m,
                self.n_heads,
            )
        return out

    def rowlocal_input_ready(self) -> bool:
        """Whether this layer takes its own input rows on this step (host state,
        the same on every rank)."""
        if not self._sp_rowlocal_input:
            return False
        return self._sp_comp_metadata_ok(get_forward_context().attn_metadata)

    def _forward_rowlocal_input(
        self,
        positions: torch.Tensor,
        xs: torch.Tensor,
        sp: SeqParallelStep,
    ) -> torch.Tensor:
        """Row-local attention from this rank's normed input rows xs [Mp/8, H]."""
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        comm = sp.comm
        m = sp.m
        hdim = xs.shape[1]
        a = min(sp.start, m)
        b = min(sp.start + sp.s, m)
        n = b - a
        weight, split, mods = self._sp_comp_mods(attn_metadata)
        plan = self._sp_comp_plan(sp, mods[0][1], xs.device, sp_aligned=True)
        check = sp_self_check_enabled() and (
            self.compress_ratio not in _ROWLOCAL_INPUT_CHECKED
        )
        # Own rows go through the gather's fp8 round trip, as gathered rows do.
        packed = fp8_1x128_quant_pack(xs.contiguous())
        if check:
            x_full = xs.new_full((m, hdim), float("nan"))
        else:
            x_full = xs.new_empty((m, hdim))
        if n > 0:
            fp8_1x128_dequant(packed[:n], hdim, out=x_full[a:b])
        plan.gather_needed(comm, packed, x_full)
        indexer = self.indexer
        aux_streams = self.aux_stream_list
        self.aux_stream_list = None
        try:
            # Per-row projection results travel in one all-gather.
            fp8 = current_platform.fp8_dtype()
            parts: list[tuple[int, torch.dtype]] = [(self.head_dim, xs.dtype)]
            if indexer is not None:
                parts += [
                    (self.q_lora_rank, fp8),
                    (self.q_lora_rank // 128, torch.float32),
                    (indexer.n_head, indexer.weights_proj.weight.dtype),
                ]
            widths = [w * torch.empty(0, dtype=t).element_size() for w, t in parts]
            row_w = (sum(widths) + 15) // 16 * 16
            own = torch.zeros((sp.s, row_w), dtype=torch.uint8, device=xs.device)
            q = qr = qr_scale = None
            if n > 0:
                x_l = x_full[a:b]
                qr, qr_scale, kv = self._split_qkv_and_norm(
                    self._fused_wqa_wkv_gemm(x_l)
                )
                assert qr_scale is not None, "row-local input needs the fp8 qr"
                local = [kv]
                if indexer is not None:
                    weights, _ = indexer.weights_proj(x_l)
                    local += [qr, qr_scale, weights]
                off = 0
                for t, (w, dt), nb in zip(local, parts, widths):
                    assert t.dtype == dt and t.shape == (n, w), (t.shape, t.dtype)
                    own[:n, off : off + nb] = t.contiguous().view(torch.uint8)
                    off += nb
                q = apply_pre_quantized_block_scaled_mm(
                    self.wq_b_full, qr, qr_scale
                ).view(n, self.n_heads, self.head_dim)
            g = sp_all_gather_rows(comm, own)[:m]
            gathered = []
            off = 0
            for (_, dt), nb in zip(parts, widths):
                gathered.append(g[:, off : off + nb].contiguous().view(dt))
                off += nb
            kv_all = gathered[0]
            if check:
                self._rowlocal_input_check(sp, xs, x_full, plan, a, b, gathered)
            sp_compressor_shard_run(
                x_full, positions, plan, weight, split, mods, attn_metadata, comm
            )
            q = self._rowlocal_qnorm_rope_kv_insert(
                q, kv_all, positions, a, b, attn_metadata
            )
            if indexer is not None:
                _, qr_all, qr_scale_all, weights_all = gathered
                # x_full only gives the op the step's row count.
                index_q, index_q_scale, index_weights = indexer(
                    x_full,
                    qr_all,
                    None,
                    weights_all,
                    positions,
                    self.indexer_rotary_emb,
                    qr_scale_all,
                )
                if index_q is not None:
                    assert index_weights is not None
                    q_quant = (
                        (index_q, index_q_scale)
                        if index_q_scale is not None
                        else index_q
                    )
                    indexer.indexer_op(x_full, q_quant, None, index_weights)
        finally:
            self.aux_stream_list = aux_streams
        out = xs.new_zeros((sp.s, self.hidden_size)) if n < sp.s else None
        if q is not None:
            y = self._rowlocal_attn_out(q, a, b, attn_metadata, positions)
            if out is None:
                out = y
            else:
                out[:n].copy_(y)
        assert out is not None
        if not _ROWLOCAL_INPUT_LOGGED[0]:
            _ROWLOCAL_INPUT_LOGGED[0] = True
            logger.info(
                "%s: row-local layer input dispatched on rank %d (%s, C%d: own "
                "rows [%d, %d) of %d; received %d hidden rows, sent %d; "
                "%d-byte per-row results all-gathered; no layer-input gather)",
                ROWLOCAL_INPUT_LABEL,
                comm.rank,
                self.prefix,
                self.compress_ratio,
                a,
                b,
                m,
                plan.n_recv,
                plan.n_send,
                row_w,
            )
        return out

    def _rowlocal_input_check(
        self,
        sp: SeqParallelStep,
        xs: torch.Tensor,
        x_full: torch.Tensor,
        plan: CompressorShardPlan,
        a: int,
        b: int,
        gathered: list[torch.Tensor],
    ) -> None:
        """Debug self-check, once per compress ratio: input rows bitwise equal to
        the gathered input, per-row results equal to the TP path."""
        ratio = self.compress_ratio
        _ROWLOCAL_INPUT_CHECKED.add(ratio)
        ref = sp.gather(xs).clone()
        sp_fp8_handoff_clear()
        dev = xs.device
        idx = torch.unique(
            torch.cat(
                [
                    torch.arange(a, b, device=dev),
                    plan.recv_dst,
                    plan.r_idx,
                    torch.arange(plan.s_lo, plan.s_hi, device=dev),
                ]
            )
        )
        rows = x_full.index_select(0, idx)
        present = bool(torch.isfinite(rows).all().item())
        equal = bool(torch.equal(rows, ref.index_select(0, idx)))
        qr_ref, _, kv_ref = self._split_qkv_and_norm(self._fused_wqa_wkv_gemm(ref))
        kv_all = gathered[0]
        kv_err = float((kv_all.float() - kv_ref.float()).abs().max().item())
        kv_mag = float(kv_ref.float().abs().max().item())
        qr_eq = 1.0
        if self.indexer is not None:
            qr_eq = float(
                (gathered[1].view(torch.uint8) == qr_ref.view(torch.uint8))
                .float()
                .mean()
                .item()
            )
        logger.info(
            "%s self-check on rank %d (%s, C%d: own rows [%d, %d) of %d): input "
            "rows read present %s, bitwise equal to the gathered input %s over "
            "%d rows; gathered kv vs the TP path max abs %.3g (max |kv| %.3g), "
            "q latent fp8 codes equal %.4f",
            ROWLOCAL_INPUT_LABEL,
            sp.comm.rank,
            self.prefix,
            ratio,
            a,
            b,
            sp.m,
            present,
            equal,
            idx.numel(),
            kv_err,
            kv_mag,
            qr_eq,
        )
        # Another M may pick another GEMM kernel: allow bf16 rounding.
        if not (present and equal) or kv_err > kv_mag * 2.0**-6:
            raise RuntimeError(
                f"{ROWLOCAL_INPUT_LABEL}: row-local layer input differs from the "
                f"gathered input (present {present}, bitwise {equal}, kv max abs "
                f"{kv_err})"
            )

    def _rowlocal_qnorm_rope_kv_insert(
        self,
        q: torch.Tensor | None,
        kv: torch.Tensor,
        positions: torch.Tensor,
        a: int,
        b: int,
        attn_metadata: dict[str, Any],
    ) -> torch.Tensor | None:
        """KV insert for all M rows, q norm + RoPE for rows [a, b) only; cache
        bytes match the TP path."""
        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        assert swa_metadata is not None
        assert positions.dtype == torch.int64
        cache = self.swa_cache_layer.kv_cache
        cache_2d = cache.view(cache.shape[0], -1)
        slot = swa_metadata.slot_mapping
        cos_sin = self.rotary_emb.cos_sin_cache
        bs = swa_metadata.block_size
        op = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
        m = kv.shape[0]
        qo = None
        if q is not None:
            qo = op(
                q,
                kv[a:b],
                cache_2d,
                slot[a:b],
                positions[a:b],
                cos_sin,
                self.n_heads,
                self.eps,
                bs,
            )
        for lo, hi in ((0, a), (b, m)):
            if hi > lo:
                no_q = kv.new_empty((hi - lo, 0, self.head_dim))
                op(
                    no_q,
                    kv[lo:hi],
                    cache_2d,
                    slot[lo:hi],
                    positions[lo:hi],
                    cos_sin,
                    0,
                    self.eps,
                    bs,
                )
        return qo

    def _rowlocal_sparse(
        self,
        q: torch.Tensor,
        o: torch.Tensor,
        swa_idx: torch.Tensor,
        swa_ptr: torch.Tensor,
        k_cache: torch.Tensor,
        tk_idx: torch.Tensor,
        tk_ptr: torch.Tensor,
    ) -> None:
        """64-head sparse MLA launches for one decode or prefill row range."""
        from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

        swa_cache = self.swa_cache_layer.kv_cache
        # Aligned copies keep Triton to the pointer specializations warmup compiled.
        swa_ptr = swa_ptr.clone()
        tk_ptr = tk_ptr.clone()
        if self.compress_ratio not in _ROWLOCAL_WARMED:
            _ROWLOCAL_WARMED.add(self.compress_ratio)
            self._rowlocal_warmup(swa_cache, k_cache)
        # Two 64-head launches (one 128-head launch falls back to small programs);
        # one fixed split, as warmed up.
        for h0 in range(0, self.n_heads, 64):
            sparse_mla_fwd(
                q[:, h0 : h0 + 64],
                swa_cache,
                swa_ptr,
                swa_idx,
                self.scale,
                kv_splits=1,
                has_invalid=True,
                out=o[:, h0 : h0 + 64],
                attn_sink=self.attn_sink_full[h0 : h0 + 64],
                extra_kv=k_cache,
                extra_indptr=tk_ptr,
                extra_indices=tk_idx,
            )

    def _rowlocal_warmup(self, swa_cache: torch.Tensor, k_cache: torch.Tensor) -> None:
        """Compile the 64-head, one-split sparse MLA variants for every row count
        up to a rank's largest share of a step."""
        from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

        dev = swa_cache.device
        max_rows = (self.max_num_batched_tokens + 7) // 8 + 128
        q = torch.zeros((max_rows, 64, self.head_dim), dtype=torch.bfloat16, device=dev)
        o = torch.empty_like(q)
        sink = self.attn_sink_full[:64]
        for per_row in (32, 192, 1024):
            swa_per_row = min(per_row, 128)
            idx = torch.zeros(max_rows * per_row, dtype=torch.int32, device=dev)
            ptr = torch.arange(max_rows + 1, dtype=torch.int32, device=dev) * per_row
            sidx = torch.zeros(max_rows * swa_per_row, dtype=torch.int32, device=dev)
            sptr = (
                torch.arange(max_rows + 1, dtype=torch.int32, device=dev) * swa_per_row
            )
            for n in range(1, max_rows + 1):
                sparse_mla_fwd(
                    q[:n],
                    swa_cache,
                    sptr[: n + 1],
                    sidx[: n * swa_per_row],
                    self.scale,
                    kv_splits=1,
                    has_invalid=True,
                    out=o[:n],
                    attn_sink=sink,
                    extra_kv=k_cache,
                    extra_indptr=ptr[: n + 1],
                    extra_indices=idx[: n * per_row],
                )
        torch.accelerator.synchronize(dev)
        logger.info(
            "%s: row-local sparse MLA variants warmed on rank %d (C%d caches, "
            "1..%d rows)",
            ATTN_ROWLOCAL_LABEL,
            get_tensor_model_parallel_rank(),
            self.compress_ratio,
            max_rows,
        )

    def _rowlocal_prefill_topk_window(
        self,
        rocm_metadata: DeepseekV4ROCMAiterMLASparseMetadata,
        swa_metadata: DeepseekV4ROCMAiterSparseSWAMetadata,
        k_cache: torch.Tensor,
        d: int,
        r0: int,
        r1: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill top-k ragged stream for rows [r0, r1); C128's is built once
        per step."""
        assert swa_metadata.token_to_req_indices is not None
        assert swa_metadata.query_start_loc is not None
        assert swa_metadata.seq_lens is not None
        assert swa_metadata.is_valid_token is not None
        num_rows = k_cache.shape[0] * k_cache.shape[1]
        block_size = rocm_metadata.block_size // self.compress_ratio
        num_compressed = (
            self.max_model_len + self.compress_ratio - 1
        ) // self.compress_ratio
        key = None
        if self.compress_ratio == 4:
            assert self.topk_indices_buffer is not None
            topk_indices = self.topk_indices_buffer[d + r0 : d + r1]
        else:
            assert rocm_metadata.c128a_prefill_topk_indices is not None
            topk_indices = rocm_metadata.c128a_prefill_topk_indices[r0:r1]
            # Fresh per step and shared by its C128 layers.
            key = (self.compress_ratio, d, r0, r1, num_rows, block_size, num_compressed)
            hit = rocm_metadata.__dict__.get("_rowlocal_topk_window")
            if hit is not None and hit[0] == key:
                return hit[1], hit[2]
        tk_idx, tk_ptr = build_prefill_topk_ragged_indices(
            topk_indices,
            swa_metadata.token_to_req_indices,
            swa_metadata.query_start_loc,
            swa_metadata.seq_lens,
            swa_metadata.is_valid_token,
            rocm_metadata.block_table,
            block_size=block_size,
            compress_ratio=self.compress_ratio,
            num_compressed=num_compressed,
            token_offset=d + r0,
            num_rows=num_rows,
        )
        if key is not None:
            rocm_metadata.__dict__["_rowlocal_topk_window"] = (key, tk_idx, tk_ptr)
        if self.compress_ratio not in _ROWLOCAL_RAGGED_WINDOW_LOGGED:
            _ROWLOCAL_RAGGED_WINDOW_LOGGED.add(self.compress_ratio)
            logger.info(
                "%s: prefill top-k ragged stream built for the rank's rows only "
                "(C%d%s) on rank %d",
                ATTN_ROWLOCAL_LABEL,
                self.compress_ratio,
                ", once per step" if key is not None else "",
                get_tensor_model_parallel_rank(),
            )
        return tk_idx, tk_ptr

    def _rowlocal_mqa(
        self,
        q: torch.Tensor,
        o: torch.Tensor,
        a: int,
        b: int,
        attn_metadata: dict[str, Any],
    ) -> None:
        """Sparse MLA for rows [a, b), reading slices of the TP decode lists and
        this rank's prefill top-k stream."""
        rocm_metadata = cast(
            DeepseekV4ROCMAiterMLASparseMetadata | None,
            attn_metadata.get(self.prefix),
        )
        swa_metadata = cast(
            DeepseekV4ROCMAiterSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None and rocm_metadata is not None
        k_cache = self.kv_cache
        d = swa_metadata.num_decode_tokens
        p = swa_metadata.num_prefill_tokens
        covered_lo, covered_hi = a, a
        dlo, dhi = a, min(b, d)
        if dhi > dlo:
            assert swa_metadata.decode_swa_ragged_indices is not None
            assert swa_metadata.decode_swa_ragged_indptr is not None
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                assert swa_metadata.token_to_req_indices is not None
                assert swa_metadata.is_valid_token is not None
                tk_idx, tk_ptr, _ = compute_global_topk_ragged_indices_and_indptr(
                    self.topk_indices_buffer[:d],
                    swa_metadata.token_to_req_indices,
                    rocm_metadata.block_table[: swa_metadata.num_decodes],
                    rocm_metadata.block_size // self.compress_ratio,
                    swa_metadata.is_valid_token[:d],
                )
            else:
                assert rocm_metadata.c128a_decode_topk_ragged_indices is not None
                assert rocm_metadata.c128a_decode_topk_ragged_indptr is not None
                tk_idx = rocm_metadata.c128a_decode_topk_ragged_indices
                tk_ptr = rocm_metadata.c128a_decode_topk_ragged_indptr
            self._rowlocal_sparse(
                q[dlo - a : dhi - a],
                o[dlo - a : dhi - a],
                swa_metadata.decode_swa_ragged_indices,
                swa_metadata.decode_swa_ragged_indptr[dlo : dhi + 1],
                k_cache,
                tk_idx,
                tk_ptr[dlo : dhi + 1],
            )
            covered_hi = dhi
        plo, phi = max(a, d), min(b, d + p)
        if phi > plo:
            assert swa_metadata.prefill_swa_ragged_indices is not None
            assert swa_metadata.prefill_swa_ragged_indptr is not None
            r0, r1 = plo - d, phi - d
            tk_idx, tk_ptr = self._rowlocal_prefill_topk_window(
                rocm_metadata, swa_metadata, k_cache, d, r0, r1
            )
            self._rowlocal_sparse(
                q[plo - a : phi - a],
                o[plo - a : phi - a],
                swa_metadata.prefill_swa_ragged_indices,
                swa_metadata.prefill_swa_ragged_indptr[r0 : r1 + 1],
                k_cache,
                tk_idx,
                tk_ptr,
            )
            covered_lo = a if dhi > dlo else plo
            covered_hi = phi
        # Rows with no attention (past the scheduled tokens) stay zero.
        for lo, hi in ((0, covered_lo - a), (covered_hi - a, b - a)):
            if hi > lo:
                o[lo:hi].zero_()

    def _rowlocal_attn_out(
        self,
        q: torch.Tensor,
        a: int,
        b: int,
        attn_metadata: dict[str, Any],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse MLA on rows [a, b) and the output projection (row-local)."""
        o = torch.empty_like(q)
        self._rowlocal_mqa(q, o, a, b, attn_metadata)
        return self._rowlocal_o_proj(o, positions[a:b])

    def _rowlocal_o_proj(
        self, o: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """_o_proj's fp8 wo_a route on all heads, then the full-K wo_b with no
        reduce."""
        from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale
        from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant

        assert self._wo_a_cos_cache is not None
        assert self._wo_a_sin_cache is not None
        assert self._wo_b_full_scale is not None
        o_fp8, o_scale = inverse_rope_group_quant(
            o,
            positions.to(torch.int64),
            self._wo_a_cos_cache,
            self._wo_a_sin_cache,
            num_groups=self.n_groups,
            quant_group_size=128,
        )
        zf = batched_gemm_a8w8_mxscale(
            o_fp8,
            self._wo_a_full_fp8_weight,
            o_scale,
            self._wo_a_full_e8m0_scale,
            dtype=o.dtype,
        ).flatten(1)
        return self._bpre_attn_gemm(
            self.wo_b_full.weight, self._wo_b_full_scale, zf, False
        )

    def _prepare_and_attn(
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor | None,
        kv: torch.Tensor | None,
        qr_scale: torch.Tensor | None,
        kv_score: torch.Tensor | None,
        indexer_kv_score: torch.Tensor | None,
        indexer_weights: torch.Tensor | None,
        positions: torch.Tensor,
        o_padded: torch.Tensor,
    ) -> None:
        """Run the ROCm fork/join (HCA or CSA) inside the capture boundary."""
        aux_streams = self.aux_stream_list
        # The sequential pipeline disables aux_stream_list before calling
        # back with real projection inputs; aux_streams is None ends that
        # recursion here.
        if aux_streams is None:
            saved_streams = self.aux_stream_list
            self.aux_stream_list = None
            try:
                super()._prepare_and_attn(
                    hidden_states,
                    cast(torch.Tensor, qr),
                    cast(torch.Tensor, kv),
                    qr_scale,
                    cast(torch.Tensor, kv_score),
                    cast(torch.Tensor, indexer_kv_score),
                    cast(torch.Tensor, indexer_weights),
                    positions,
                    o_padded,
                )
            finally:
                self.aux_stream_list = saved_streams
            return

        indexer = self.indexer
        compressor = self.compressor
        assert compressor is not None
        # Static per captured graph: each capture size bakes its own order.
        default_first = hidden_states.shape[0] <= _default_first_token_threshold()

        def default_chain():
            qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
            qr_out, qr_scale_out, kv_out = self._split_qkv_and_norm(qr_kv)
            q = self._wq_b_proj(qr_out, qr_scale_out).view(
                -1, self.n_local_heads, self.head_dim
            )
            attn_metadata = get_forward_context().attn_metadata
            q = self._fused_qnorm_rope_kv_insert(q, kv_out, positions, attn_metadata)
            return q, qr_out, qr_scale_out, kv_out

        def main_compressor_chain() -> None:
            score = torch.mm(
                hidden_states,
                compressor.fused_wkv_wgate.weight.T,
                out_dtype=torch.float32,
            )
            compressor(score, positions, self.rotary_emb)

        if indexer is None:
            # HCA dual-stream: the main compressor runs on aux stream 0 while
            # the default stream produces q and inserts KV into the SWA cache.
            # Both branches only read hidden_states, so the join merely has to
            # precede the sparse attention that consumes the compressed KV.
            (q, _qr_out, _qr_scale_out, kv_out), _ = execute_in_parallel(
                default_chain,
                [main_compressor_chain],
                self.ln_events[0],
                [self.ln_events[1]],
                aux_streams[:1],
                enable=True,
                default_first=default_first,
            )
            self._sparse_indexer_and_attn(
                hidden_states, None, None, None, q, kv_out, positions, o_padded
            )
            return

        def indexer_compressor_chain() -> None:
            score = torch.mm(
                hidden_states,
                indexer.compressor.fused_wkv_wgate.weight.T,
                out_dtype=torch.float32,
            )
            indexer.compressor(score, positions, self.indexer_rotary_emb)

        # CSA three-stream: the main and indexer compressors run on aux
        # streams 0 and 1 while the default stream produces q and inserts KV
        # into the SWA cache. Every branch only reads hidden_states plus its
        # own state, so the join merely has to precede the indexer op and the
        # sparse attention, which consume the compressed KV caches.
        (q, qr_out, qr_scale_out, kv_out), _ = execute_in_parallel(
            default_chain,
            [main_compressor_chain, indexer_compressor_chain],
            self.ln_events[0],
            self.ln_events[1:3],
            aux_streams[:2],
            enable=True,
            default_first=default_first,
        )

        indexer_weights_out, _ = indexer.weights_proj(hidden_states)
        # The indexer compressor already ran on aux stream 1; build queries only.
        index_q, index_q_scale, weights = indexer(
            hidden_states,
            qr_out,
            None,
            indexer_weights_out,
            positions,
            self.indexer_rotary_emb,
            qr_scale_out,
            skip_compressor=True,
        )
        self._sparse_indexer_and_attn(
            hidden_states,
            index_q,
            index_q_scale,
            weights,
            q,
            kv_out,
            positions,
            o_padded,
        )

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def prepare_attn_preshuffle(self) -> None:
        from vllm._aiter_ops import rocm_aiter_ops

        if not rocm_aiter_ops.is_enabled():
            return
        # aiter's gemm_a8w8_blockscale_bpreshuffle currently disabled on gfx1250.
        # Leaving the block scales as None -> "not preshuffled"
        # _fused_wqa_wkv_gemm and _o_proj both fall back to the standard linear path
        if on_gfx1250():
            return
        # Before _prep shuffles wo_b and wo_b_full.
        rowlocal_bytes = self._prepare_rowlocal_full() if self._rowlocal_full else 0
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            _upcast_e8m0_to_fp32,
            get_fp8_block_weight_scale,
        )

        def _prep(linear) -> torch.Tensor | None:
            w = getattr(linear, "weight", None)
            if w is None or w.dim() != 2:
                return None
            # K % 128 (group-128 quant) and N % 16 (shuffle_weight) must hold.
            if w.shape[-1] % 128 != 0 or w.shape[0] % 16 != 0:
                return None
            ws = get_fp8_block_weight_scale(linear)
            if ws is None:
                return None
            if ws.dtype == torch.float8_e8m0fnu:
                ws = _upcast_e8m0_to_fp32(ws).contiguous()
            # Shuffle the weight in place (single weight, no unshuffled copy),
            # unless the linear kernel already B-preshuffled it at load time.
            if not (
                getattr(linear, "aiter_bpreshuffled", False)
                or is_weights_pre_processed()
            ):
                replace_parameter(
                    linear,
                    "weight",
                    rocm_aiter_ops.shuffle_weight(w.data, layout=(16, 16)),
                )
            # A plain tensor: assigning the scale Parameter itself would register
            # it a second time on this module, under the name below.
            return ws.detach()

        # Refilled in place on reloads: captured CUDA graphs read them.
        refill_derived(self, "_wqa_wkv_scale", _prep(self.fused_wqa_wkv))
        refill_derived(self, "_wo_b_scale", _prep(self.wo_b))
        if self._rowlocal_full:
            refill_derived(self, "_wo_b_full_scale", _prep(self.wo_b_full))
        if _ON_GFX950 and envs.VLLM_ROCM_USE_AITER_FP8BMM:
            self._prepare_fp8_wo_a()
            if self._rowlocal_full and self._wo_a_fp8_weight is not None:
                self._prepare_rowlocal_fp8_wo_a()
        self._rowlocal_added_bytes = rowlocal_bytes

    def _prepare_rowlocal_fp8_wo_a(self) -> None:
        """The full wo_a as fp8 groups in _prepare_fp8_wo_a's layout."""
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            get_fp8_block_weight_scale,
        )

        weight = self.wo_a_full.weight
        scale = get_fp8_block_weight_scale(self.wo_a_full)
        if scale is None:
            scale = getattr(self.wo_a_full, "weight_scale", None)
        if scale is None:
            return
        out_features, in_features = weight.shape
        groups, per = self.n_groups, self.o_lora_rank
        if out_features != groups * per or scale.shape != (
            out_features // 128,
            in_features // 128,
        ):
            return
        e8m0 = _wo_a_block_scale_to_e8m0(scale)
        if e8m0 is None:
            return
        self._wo_a_full_fp8_weight = weight.view(groups, per, in_features)
        # Refilled in place on reloads, like the TP shard's.
        refill_derived(
            self,
            "_wo_a_full_e8m0_scale",
            e8m0.view(groups, per // 128, in_features // 128),
        )

    def _prepare_fp8_wo_a(self) -> None:
        try:
            from aiter.ops.batched_gemm_op_a8w8 import (
                batched_gemm_a8w8_mxscale as mxscale_op,
            )
            from aiter.ops.inverse_rope_group_quant import (
                inverse_rope_group_quant as inverse_quant_op,
            )
        except ImportError:
            logger.warning_once(
                "The DeepSeek V4 FP8 WO_A path requires AITER >= 0.1.20; "
                "falling back to BF16 WO_A."
            )
            return
        del mxscale_op, inverse_quant_op

        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            get_fp8_block_weight_scale,
            is_fp8,
        )

        weight = getattr(self.wo_a, "weight", None)
        scale = get_fp8_block_weight_scale(self.wo_a)
        if scale is None:
            # ModelOpt MXFP8 stores the multiplicative E8M0 scale without the
            # historical ``_inv`` suffix.
            scale = getattr(self.wo_a, "weight_scale", None)
        if weight is None or scale is None:
            logger.warning_once(
                "DeepSeek V4 FP8 WO_A needs a block-scaled FP8 wo_a weight; "
                "the layer exposes no weight/weight scale. Falling back to "
                "BF16 WO_A."
            )
            return
        if weight.dim() != 2 or scale.dim() != 2 or not is_fp8(weight.dtype):
            logger.warning_once(
                "DeepSeek V4 FP8 WO_A needs a 2-D FP8 wo_a weight with a 2-D "
                "block scale, got weight %s%s and scale %s. Falling back to "
                "BF16 WO_A.",
                weight.dtype,
                tuple(weight.shape),
                tuple(scale.shape),
            )
            return

        groups = self.n_local_groups
        out_per_group = self.o_lora_rank
        out_features, in_features = weight.shape
        if (
            out_features != groups * out_per_group
            or out_per_group % 128 != 0
            or in_features % 128 != 0
            or scale.shape != (out_features // 128, in_features // 128)
        ):
            logger.warning_once(
                "DeepSeek V4 FP8 WO_A needs group-128 blocks for %d groups of "
                "%d outputs, got weight %s and scale %s. Falling back to BF16 "
                "WO_A.",
                groups,
                out_per_group,
                tuple(weight.shape),
                tuple(scale.shape),
            )
            return

        e8m0_scale = _wo_a_block_scale_to_e8m0(scale)
        if e8m0_scale is None:
            logger.warning_once(
                "DeepSeek V4 FP8 WO_A could not losslessly encode the %s wo_a "
                "block scale as OCP E8M0. Falling back to BF16 WO_A.",
                scale.dtype,
            )
            return

        self._wo_a_fp8_weight = weight.view(groups, out_per_group, in_features)
        # Refilled in place on reloads: captured CUDA graphs read them.
        refill_derived(
            self,
            "_wo_a_e8m0_scale",
            e8m0_scale.view(groups, out_per_group // 128, in_features // 128),
        )
        cache = getattr(self.rotary_emb, "cos_sin_cache_bf16", None)
        if cache is None:
            cache = self.rotary_emb.cos_sin_cache.to(dtype=torch.bfloat16)
        cos_cache, sin_cache = cache.chunk(2, dim=-1)
        refill_derived(self, "_wo_a_cos_cache", cos_cache.contiguous())
        refill_derived(self, "_wo_a_sin_cache", sin_cache.contiguous())

    def prepare_compressor_gemm_fusion(self) -> bool:
        if self._fused_compressor_weight is not None:
            return False

        from vllm.model_executor.offloader import NoopOffloader, get_offloader

        if not isinstance(get_offloader(), NoopOffloader):
            logger.warning_once(
                "DeepSeek V4 compressor GEMM fusion is incompatible with "
                "weight offloading and will remain disabled."
            )
            return False

        compressor = self.compressor
        indexer = self.indexer
        if compressor is None or indexer is None:
            return False

        main_weight = compressor.fused_wkv_wgate.weight
        indexer_weight = indexer.compressor.fused_wkv_wgate.weight
        if main_weight.ndim != 2 or indexer_weight.ndim != 2:
            raise ValueError("DeepSeek V4 compressor weights must be matrices")
        if main_weight.shape[1] != indexer_weight.shape[1]:
            raise ValueError("DeepSeek V4 compressor weights must share K")
        if main_weight.dtype != indexer_weight.dtype:
            raise ValueError("DeepSeek V4 compressor weights must share dtype")
        if main_weight.device != indexer_weight.device:
            raise ValueError("DeepSeek V4 compressor weights must share device")

        main_size = main_weight.shape[0]
        indexer_size = indexer_weight.shape[0]
        fused_weight = torch.cat((main_weight, indexer_weight), dim=0)
        with torch.no_grad():
            main_weight.set_(fused_weight[:main_size])
            indexer_weight.set_(fused_weight[main_size:])

        self._fused_compressor_weight = fused_weight
        self._fused_compressor_split_sizes = (main_size, indexer_size)
        return True

    def _bpre_attn_gemm(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        x: torch.Tensor,
        reduce_tp: bool,
    ) -> torch.Tensor:
        from vllm._aiter_ops import rocm_aiter_ops

        x_fp8, x_scale = rocm_aiter_ops.group_fp8_quant(x, transpose_scale=True)
        out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            x_fp8, weight, x_scale, scale, output_dtype=x.dtype
        )
        if reduce_tp and get_tensor_model_parallel_world_size() > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    def _fused_wqa_wkv_gemm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._wqa_wkv_scale is not None and hidden_states.dim() == 2:
            form = sp_fp8_form(hidden_states)
            if form is not None:
                # The gather's fp8 codes, bitwise what _bpre_attn_gemm requantizes.
                from vllm._aiter_ops import rocm_aiter_ops

                out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
                    form[0],
                    self.fused_wqa_wkv.weight,
                    form[1],
                    self._wqa_wkv_scale,
                    output_dtype=hidden_states.dtype,
                )
                sp_fp8_handoff_check(
                    "fused_wqa_wkv",
                    hidden_states,
                    out,
                    lambda x: self._bpre_attn_gemm(
                        self.fused_wqa_wkv.weight, self._wqa_wkv_scale, x, False
                    ),
                )
                return out
            return self._bpre_attn_gemm(
                self.fused_wqa_wkv.weight, self._wqa_wkv_scale, hidden_states, False
            )
        return super()._fused_wqa_wkv_gemm(hidden_states)

    def _run_parallel_input_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        fused_weight = self._fused_compressor_weight
        split_sizes = self._fused_compressor_split_sizes
        if fused_weight is None or split_sizes is None:
            return super()._run_parallel_input_projections(hidden_states)

        indexer = self.indexer
        if indexer is None:
            raise RuntimeError("Fused compressor weight requires a C4 indexer")

        qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
        fused_scores = torch.mm(
            hidden_states,
            fused_weight.T,
            out_dtype=torch.float32,
        )
        kv_score, indexer_kv_score = fused_scores.split(split_sizes, dim=-1)
        indexer_weights, _ = indexer.weights_proj(hidden_states)
        return qr_kv, kv_score, indexer_kv_score, indexer_weights

    @functools.cached_property
    def _wq_b_uses_aiter_block_scaled(self) -> bool:
        """True when both wq_b GEMMs run the aiter block-scaled fp8 kernel.

        Cached: the linear kernels and the aiter env gates are fixed once
        the model is built, so this is evaluated at the first forward
        only.

        The fused norm+quant path is only valid if the quant and GEMM it
        replaces are exactly the aiter ones; otherwise fall back to the
        shared path.
        """
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.kernels.linear.scaled_mm import (
            Fp8BlockScaledMMLinearKernel,
        )

        if not rocm_aiter_ops.is_linear_fp8_enabled():
            return False

        linears = [self.wq_b]
        if self.indexer is not None:
            linears.append(self.indexer.wq_b)
        for linear in linears:
            kernel = getattr(getattr(linear, "quant_method", None), "fp8_linear", None)
            if not isinstance(kernel, Fp8BlockScaledMMLinearKernel):
                return False
        return True

    def _split_qkv_and_norm(
        self, qr_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Fuse q/kv RMSNorm + per-1x128 fp8 q quant into one aiter kernel.

        The shared path norms q and kv in one triton kernel and the wq_b
        linears then re-read the bf16 qr to quantize it. The aiter kernel
        computes both RMSNorms (fp32 accumulate) and the fp8 group quant
        in a single pass, writing fp8 qr + group scales directly; both
        wq_b GEMMs (attention and indexer) then consume that pair and
        skip their own input quant. kv stays bf16: the fused insert
        kernel RoPE/quantizes it itself. Falls back to the shared path
        when the aiter linear path is not active.
        """
        qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)
        if not (
            qr.dim() == 2
            and qr.shape[0] > 0
            and self.q_lora_rank % 128 == 0
            and self._wq_b_uses_aiter_block_scaled
        ):
            return super()._split_qkv_and_norm(qr_kv)

        from vllm._aiter_ops import rocm_aiter_ops

        return rocm_aiter_ops.fused_qk_rmsnorm_group_quant(
            q=qr,
            q_weight=self.q_norm.weight.data,
            q_epsilon=self.eps,
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            kv_epsilon=self.eps,
            group_size=128,
            transpose_scale=False,
        )

    def _o_proj(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self._wo_a_fp8_weight is not None:
            from aiter.ops.batched_gemm_op_a8w8 import (
                batched_gemm_a8w8_mxscale,
            )
            from aiter.ops.inverse_rope_group_quant import (
                inverse_rope_group_quant,
            )

            assert self._wo_a_cos_cache is not None
            assert self._wo_a_sin_cache is not None
            o_fp8, o_scale = inverse_rope_group_quant(
                o.view(o.shape[0], self.n_local_heads, self.head_dim),
                positions.to(torch.int64),
                self._wo_a_cos_cache,
                self._wo_a_sin_cache,
                num_groups=self.n_local_groups,
                quant_group_size=128,
            )
            assert self._wo_a_e8m0_scale is not None
            zf = batched_gemm_a8w8_mxscale(
                o_fp8,
                self._wo_a_fp8_weight,
                o_scale,
                self._wo_a_e8m0_scale,
                dtype=o.dtype,
            ).flatten(1)
        else:
            # ROCm BF16 reference wo_a path (inverse RoPE + einsum) + wo_b.
            z = rocm_inv_rope_einsum(
                self.rotary_emb,
                o,
                positions,
                self.rope_head_dim,
                self.n_local_groups,
                self.o_lora_rank,
                self.wo_a,
                inverse_rope=False,
            )
            zf = z.flatten(1)
        # Sequence-parallel steps reduce-scatter the partial sum themselves.
        reduce_tp = not self._sp_defer_reduce
        if self._wo_b_scale is not None and zf.dim() == 2:
            return self._bpre_attn_gemm(
                self.wo_b.weight, self._wo_b_scale, zf, reduce_tp
            )
        if not reduce_tp:
            raise RuntimeError("sequence-parallel attention needs the preshuffled wo_b")
        return self.wo_b(zf)

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.shape == q.shape, (
            f"output buffer shape {output.shape} must match q shape {q.shape}"
        )
        # A per-tensor fp8 cache comes with an fp8 q; the output stays bf16.
        expected_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        assert output.dtype == expected_dtype, (
            f"output buffer dtype {output.dtype} must be {expected_dtype} "
            f"for q dtype {q.dtype}"
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # Warmup dummy run: no real metadata. Reserve the same bf16
            # gather workspace _forward_prefill would; the dequantize / topk
            # / sparse_fwd kernels are skipped this step. The aiter prefill
            # reads the caches in place and never asks for it.
            if not self._use_aiter_sparse_mla_prefill:
                swa_only = self.compress_ratio <= 1
                N = (
                    0
                    if swa_only
                    else (self.max_model_len + self.compress_ratio - 1)
                    // self.compress_ratio
                )
                M = N + self.window_size + self.max_num_batched_tokens
                current_workspace_manager().get_simultaneous(
                    ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16),
                )
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        rocm_metadata = cast(
            DeepseekV4ROCMAiterMLASparseMetadata | None,
            attn_metadata.get(self.prefix),
        )
        swa_metadata = cast(
            DeepseekV4ROCMAiterSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio <= 1
        self_kv_cache = self.kv_cache if not swa_only else None
        swa_kv_cache = self.swa_cache_layer.kv_cache

        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens

        # The fp8 wo_a path rotates inside inverse_rope_group_quant, so folding
        # the rotation into the decode reduce would apply it twice. Only the
        # BF16 einsum path hands its rotation off to the decode.
        fuse_inv_rope = self._wo_a_fp8_weight is None
        # The aiter store rotates the prefill rows too.
        prefill_rotated = fuse_inv_rope and self._use_aiter_sparse_mla_prefill
        if num_prefills > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                positions=positions[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=rocm_metadata,
                swa_metadata=swa_metadata,
                inv_rope=prefill_rotated,
            )
        rotated = 0
        if num_decodes > 0:
            fuse_decode_inv_rope = fuse_inv_rope and not on_gfx1250() and not on_rdna()
            rotated = self._forward_decode(
                q=q[:num_decode_tokens],
                positions=(
                    positions[:num_decode_tokens] if fuse_decode_inv_rope else None
                ),
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=rocm_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
                adaptive_splits=(
                    _ON_GFX950
                    and not swa_only
                    and self.compress_ratio == 128
                    and rocm_metadata is not None
                    and rocm_metadata.for_cudagraph_capture
                ),
            )
        if fuse_inv_rope:
            # Rows [rotated, end) were not rotated in a kernel's store and owe
            # the standalone pass. Settle that here rather than in _o_proj: the
            # split is batch-dependent and _o_proj runs compiled, where such a
            # value freezes at its trace-time value.
            end = num_decode_tokens if prefill_rotated else output.shape[0]
            rocm_inverse_rope_rows_(
                output[rotated:end, : self.n_local_heads, :],
                positions[rotated:end],
                self.rotary_emb.cos_sin_cache,
                self.rope_head_dim,
            )

    def _forward_decode(
        self,
        q: torch.Tensor,
        positions: torch.Tensor | None,
        kv_cache: torch.Tensor | None,
        swa_metadata: DeepseekV4ROCMAiterSparseSWAMetadata,
        attn_metadata: DeepseekV4ROCMAiterMLASparseMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
        adaptive_splits: bool,
    ) -> int:
        """Returns how many leading rows the decode epilogue inverse-RoPE'd."""
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_indices = None
        topk_lens = None
        topk_ragged_indices = None
        topk_ragged_indptr = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                (
                    topk_ragged_indices,
                    topk_ragged_indptr,
                    topk_lens,
                ) = compute_global_topk_ragged_indices_and_indptr(
                    self.topk_indices_buffer[:num_decode_tokens],
                    swa_metadata.token_to_req_indices,
                    attn_metadata.block_table[:num_decodes],
                    block_size,
                    is_valid,
                )
            else:
                topk_indices = attn_metadata.c128a_global_decode_topk_indices
                topk_lens = attn_metadata.c128a_decode_topk_lens
                topk_ragged_indices = attn_metadata.c128a_decode_topk_ragged_indices
                topk_ragged_indptr = attn_metadata.c128a_decode_topk_ragged_indptr

        if self._use_aiter_sparse_mla_decode:
            assert swa_metadata.decode_swa_ragged_indices is not None
            assert swa_metadata.decode_swa_ragged_indptr is not None
            self._aiter_sparse_mla(
                q,
                output,
                self.swa_cache_layer.kv_cache,
                swa_metadata.decode_swa_ragged_indices,
                swa_metadata.decode_swa_ragged_indptr,
                kv_cache,
                topk_ragged_indices,
                topk_ragged_indptr,
                positions=positions,
            )
            return 0 if positions is None else q.shape[0]

        return rocm_sparse_attn_decode(
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=self.swa_cache_layer.kv_cache,
            swa_only=swa_only,
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            swa_indices=swa_metadata.decode_swa_indices,
            swa_lens=swa_metadata.decode_swa_lens,
            swa_ragged_indices=swa_metadata.decode_swa_ragged_indices,
            swa_ragged_indptr=swa_metadata.decode_swa_ragged_indptr,
            topk_ragged_indices=topk_ragged_indices,
            topk_ragged_indptr=topk_ragged_indptr,
            attn_sink=self.attn_sink,
            scale=self.scale,
            head_dim=self.head_dim,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            output=output,
            adaptive_splits=adaptive_splits,
            inv_rope_positions=positions,
            inv_rope_cos_sin_cache=self.rotary_emb.cos_sin_cache,
            extra_cache_nan_free=_trust_dsv4_extra_cache_nan_free(
                self.kv_cache_dtype,
                self._has_foreign_kv_writer,
                not swa_only and kv_cache is not None,
            ),
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4ROCMAiterMLASparseMetadata | None,
        swa_metadata: DeepseekV4ROCMAiterSparseSWAMetadata,
        inv_rope: bool = False,
    ) -> None:
        if self._use_aiter_sparse_mla_prefill:
            self._forward_prefill_aiter(
                q=q,
                compressed_k_cache=compressed_k_cache,
                swa_k_cache=swa_k_cache,
                output=output,
                attn_metadata=attn_metadata,
                swa_metadata=swa_metadata,
                positions=positions if inv_rope else None,
            )
            return
        assert not inv_rope, "only the aiter prefill rotates its own rows"

        swa_only = attn_metadata is None

        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        assert seq_lens is not None
        assert gather_lens is not None

        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert query_start_loc_cpu is not None
        assert query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]
        left_visible = swa_metadata.prefill_left_visible
        right_visible = swa_metadata.prefill_right_visible
        if left_visible is not None:
            left_visible = left_visible[num_decode_tokens:]
            assert right_visible is not None
            right_visible = right_visible[num_decode_tokens:]

        if not swa_only:
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                topk_indices = self.topk_indices_buffer[num_decode_tokens:]
                topk_indices = topk_indices[:num_prefill_tokens]
            else:
                assert attn_metadata is not None
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            assert topk_indices is not None
            top_k = topk_indices.shape[-1]
        else:
            assert self.topk_indices_buffer is not None
            topk_indices = self.topk_indices_buffer[num_decode_tokens:]
            top_k = 0

        chunk_plan = swa_metadata.get_prefill_chunk_plan(
            compress_ratio=self.compress_ratio,
            prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
        )
        assert chunk_plan, "prefill chunk plan must be non-empty when num_prefills > 0"
        workspace_manager = current_workspace_manager()
        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            chunk_size = chunk_end - chunk_start
            kv = workspace_manager.get_simultaneous(
                ((chunk_size, chunk_M, q.shape[-1]), torch.bfloat16),
            )[0]
            if not swa_only:
                assert attn_metadata is not None
                assert compressed_k_cache is not None
                block_table = attn_metadata.block_table[num_decodes:]
                # compressed_k_cache is OCP on every platform (Triton encoder).
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                    use_fnuz=False,
                )

            swa_block_table = swa_metadata.block_table[num_decodes:]
            dequantize_and_gather_k_cache(
                kv[:chunk_size],
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=chunk_N,
                use_fnuz=current_platform.is_fp8_fnuz(),
            )

            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )

            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
                max_image_tokens=self.max_image_tokens,
                left_visible=(
                    left_visible[query_start:query_end]
                    if left_visible is not None
                    else None
                ),
                right_visible=(
                    right_visible[query_start:query_end]
                    if right_visible is not None
                    else None
                ),
            )
            rocm_sparse_attn_prefill(
                q=q[query_start:query_end],
                kv=kv.view(-1, 1, q.shape[-1]),
                indices=combined_indices,
                topk_length=combined_lens,
                scale=self.scale,
                head_dim=self.head_dim,
                nope_head_dim=self.nope_head_dim,
                rope_head_dim=self.rope_head_dim,
                attn_sink=self.attn_sink,
                output=output[query_start:query_end],
            )

    def _forward_prefill_aiter(
        self,
        q: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4ROCMAiterMLASparseMetadata | None,
        swa_metadata: DeepseekV4ROCMAiterSparseSWAMetadata,
        positions: torch.Tensor | None = None,
    ) -> None:
        """Prefill straight off the paged caches, with no bf16 gather."""
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        assert swa_metadata.prefill_swa_ragged_indices is not None
        assert swa_metadata.prefill_swa_ragged_indptr is not None

        topk_ragged_indices = None
        topk_ragged_indptr = None
        if attn_metadata is None:
            compressed_k_cache = None
        else:
            assert compressed_k_cache is not None
            assert swa_metadata.token_to_req_indices is not None
            assert swa_metadata.query_start_loc is not None
            assert swa_metadata.seq_lens is not None
            assert swa_metadata.is_valid_token is not None
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                topk_indices = self.topk_indices_buffer[
                    num_decode_tokens : num_decode_tokens + num_prefill_tokens
                ]
            else:
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            assert topk_indices is not None
            topk_ragged_indices, topk_ragged_indptr = build_prefill_topk_ragged_indices(
                topk_indices,
                swa_metadata.token_to_req_indices,
                swa_metadata.query_start_loc,
                swa_metadata.seq_lens,
                swa_metadata.is_valid_token,
                attn_metadata.block_table,
                block_size=attn_metadata.block_size // self.compress_ratio,
                compress_ratio=self.compress_ratio,
                num_compressed=(self.max_model_len + self.compress_ratio - 1)
                // self.compress_ratio,
                token_offset=num_decode_tokens,
                num_rows=compressed_k_cache.shape[0] * compressed_k_cache.shape[1],
            )

        self._aiter_sparse_mla(
            q[:num_prefill_tokens],
            output[:num_prefill_tokens],
            swa_k_cache,
            swa_metadata.prefill_swa_ragged_indices,
            swa_metadata.prefill_swa_ragged_indptr,
            compressed_k_cache,
            topk_ragged_indices,
            topk_ragged_indptr,
            positions=None if positions is None else positions[:num_prefill_tokens],
        )

    def _aiter_sparse_mla(
        self,
        q: torch.Tensor,
        output: torch.Tensor,
        swa_k_cache: torch.Tensor,
        swa_indices: torch.Tensor,
        swa_indptr: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        topk_indices: torch.Tensor | None,
        topk_indptr: torch.Tensor | None,
        positions: torch.Tensor | None = None,
    ) -> None:
        from vllm._aiter_ops import rocm_aiter_ops

        if self._plain_fp8_kv:
            _plain_fp8_sparse_mla(
                self,
                q,
                output,
                swa_k_cache,
                swa_indices,
                swa_indptr,
                compressed_k_cache,
                topk_indices,
                topk_indptr,
                positions=positions,
            )
            return
        # Both fp8 caches are read in place: the SWA window as the main segment,
        # the top-k compressed tokens as the extra one. With positions the
        # store applies the inverse RoPE.
        rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            swa_k_cache,
            output,
            self.scale,
            swa_indptr,
            swa_indices,
            attn_sink=self.attn_sink[: q.shape[1]],
            extra_kv_buffer=compressed_k_cache,
            extra_kv_indptr=topk_indptr,
            extra_kv_indices=topk_indices,
            inv_rope_positions=positions,
            inv_rope_cos_sin_cache=(
                None if positions is None else self.rotary_emb.cos_sin_cache
            ),
        )


class DeepseekV4RocmMxfp4Compressor(DeepseekCompressor):
    """The indexer's compressor writing aiter's preshuffled MXFP4 pages: a
    pooling kernel, then aiter's norm + RoPE + MXFP4 cache op, which owns the
    page layout its MQA-logits kernel reads."""

    def __init__(self, vllm_config: VllmConfig, **kwargs: Any) -> None:
        super().__init__(vllm_config, **kwargs)
        assert self.head_dim == 128 and self.use_fp4_cache
        self.num_index_heads = vllm_config.model_config.hf_config.index_n_heads
        if vllm_config.kernel_config.enable_jit_warmup:
            # Compile at startup instead of on the first boundary token.
            compress_pool.register_warmup(
                head_dim=self.head_dim,
                state_width=self.coff * self.head_dim,
                compress_ratio=self.compress_ratio,
                overlap=self.overlap,
            )

    def _pooled_k(self, num_tokens: int) -> torch.Tensor:
        # A persistent buffer rather than the shared scratch: in the CSA fork
        # this runs on an aux stream next to other branches. The indexer
        # layers run one after another, so they can all share it.
        scratch = current_workspace_manager().get_persistent(
            "dsv4_rocm_mxfp4_pooled_k",
            (self.max_num_batched_tokens, self.head_dim),
            torch.bfloat16,
        )
        assert num_tokens <= scratch.shape[0]
        return scratch[:num_tokens]

    def forward(
        self, kv_score: torch.Tensor, positions: torch.Tensor, rotary_emb
    ) -> None:
        # Claim the scratch on the profiling run, before the workspace locks.
        self._pooled_k(0)
        super().forward(kv_score, positions, rotary_emb)

    def _compress_norm_rope_store(
        self,
        state_metadata: CompressorMetadata,
        state_cache: torch.Tensor,
        state_width: int,
        positions: torch.Tensor,
        rotary_emb,
        attn_metadata: dict[str, Any],
        pdl_kwargs: dict,
    ) -> None:
        num_tokens = state_metadata.slot_mapping.shape[0]
        if num_tokens == 0:
            return
        k_cache_metadata = attn_metadata[self.k_cache_prefix]
        kv_slot_mapping = k_cache_metadata.slot_mapping[:num_tokens]
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        pooled_k = self._pooled_k(num_tokens)
        compress_pool(
            state_cache,
            state_metadata.token_to_req_indices,
            positions,
            kv_slot_mapping,
            state_metadata.block_table,
            state_metadata.block_size,
            pooled_k,
            state_width,
            self.compress_ratio,
            self.overlap,
        )
        rocm_mxfp4_indexer_k_store(
            pooled_k,
            positions[:num_tokens],
            rotary_emb.cos_sin_cache,
            self.norm.weight,
            self.rms_norm_eps,
            kv_cache,
            kv_slot_mapping,
            self.compress_ratio,
            self.use_fp4_cache,
            num_heads=self.num_index_heads,
        )


class DeepseekV4RocmMxfp4IndexerCache(DeepseekV4IndexerCache):
    def get_attn_backend(self) -> type[AttentionBackend]:
        return DeepseekV4RocmMxfp4IndexerBackend


class DeepseekV4RocmMxfp4Indexer(DeepseekV4Indexer):
    """`DeepseekV4Indexer` on aiter's paged MXFP4 cache, scoring the whole
    context in place (V4 has no candidate pool)."""

    def _get_cache_cls(self) -> type[DeepseekV4IndexerCache]:
        return DeepseekV4RocmMxfp4IndexerCache

    def _get_compressor_cls(self) -> type[DeepseekCompressor]:
        return DeepseekV4RocmMxfp4Compressor

    def _get_attn_cls(self) -> type[SparseAttnIndexer]:
        return RocmSparseAttnIndexer

    def _register_q_quant_warmup(self) -> None:
        # The shared MXFP4 Q kernel packs FP4 with CUDA PTX; aiter's op runs here.
        pass

    def _q_rope_quant(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        rotary_emb: torch.nn.Module,
        indexer_weights: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        # aiter's MQA-logits kernel takes fp32 weights with both scales folded.
        return rocm_mxfp4_indexer_q_quant(
            positions,
            q,
            rotary_emb.cos_sin_cache,
            indexer_weights,
            self.softmax_scale,
            self.n_head**-0.5,
        )
