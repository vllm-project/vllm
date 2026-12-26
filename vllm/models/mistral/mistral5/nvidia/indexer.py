# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA lightning indexer and self-addressed FP8 key cache for Mistral 5."""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kMxfp8Dynamic,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.models.kimi_k3.common.dsa_cache import (
    KimiK3IndexerBackend,
    SelfAddressedMLASpec,
)
from vllm.models.mistral.common.layer_pattern import get_mistral5_layer_specs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import is_deep_gemm_supported, mqa_logits_use_mx_scales
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.ops.common import pack_ue8m0_x4
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    MLAAttentionSpec,
    SparseCacheRole,
)

# DeepGEMM instantiates its MQA-logits kernels only for these indexer head
# counts (`csrc/apis/attention.hpp` asserts num_heads == 32 or 64).
_DEEP_GEMM_MQA_LOGITS_NUM_HEADS = (32, 64)

DEFAULT_DSA_FP8_INDEXER_Q_AMAX_FLOOR = 1e-10
DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR = 1e-10


def _max_prefill_buffer_size(
    vllm_config: VllmConfig, cache_head_dim: int, cache_dtype: torch.dtype
) -> int:
    """Entry capacity of the indexer's flattened-KV prefill workspace.

    Upstream's `get_max_prefill_buffer_size` assumes DeepSeek-V3.2's 132-byte fp8
    index entry; this sizes the same flashmla_sparse latent budget
    (factor * max_model_len latents) in entries of Mistral 5's cache row
    (`cache_head_dim` elements of `cache_dtype`).
    """
    max_model_len = vllm_config.model_config.max_model_len
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None, "sparse_mla_prefill_workspace_factor must be set"
    hf_text_config = vllm_config.model_config.hf_text_config
    if getattr(hf_text_config, "kv_lora_rank", None) is None:
        return max_model_len * (576 * 2 // 132) * factor
    latent_bytes = (hf_text_config.kv_lora_rank + hf_text_config.qk_rope_head_dim) * 2
    entry_bytes = cache_head_dim * cache_dtype.itemsize
    # A single over-budget request is passed through whole, so the workspace has
    # to hold the longest one no matter how tight the ratio gets.
    return max_model_len * max(1, (latent_bytes // entry_bytes) * factor)


def _padded_indexer_num_heads(num_heads: int) -> int:
    """Pad indexer Q head count up to DeepGEMM's supported MQA-logits counts."""
    if not is_deep_gemm_supported():
        return num_heads
    return next(
        (h for h in sorted(_DEEP_GEMM_MQA_LOGITS_NUM_HEADS) if h >= num_heads),
        num_heads,
    )


@triton.jit
def _ue8m0_scale_from_amax(
    amax: tl.tensor,
    amax_floor: tl.tensor,
    fp8_max: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    """Compute upward power-of-two FP32 scale and zero-safe reciprocal."""
    amax = tl.maximum(amax, amax_floor.to(tl.float32))
    scale = amax / fp8_max
    tl.static_assert(scale.dtype == tl.float32)
    scale_bits = (scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.to(tl.float32, bitcast=True)
    quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    return scale, quant_scale


@triton.jit
def _fused_indexer_q_quant_scale_kernel(
    q_ptr: tl.tensor,
    q_s0: tl.tensor,
    q_s1: tl.tensor,
    weights_ptr: tl.tensor,
    weights_s0: tl.tensor,
    q_fp8_ptr: tl.tensor,
    q_fp8_s0: tl.tensor,
    q_fp8_s1: tl.tensor,
    weights_out_ptr: tl.tensor,
    weights_out_s0: tl.tensor,
    topk_indices_ptr: tl.tensor,
    topk_indices_s0: tl.tensor,
    weights_scale: tl.tensor,
    amax_floor: tl.tensor,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_BLOCK_SIZE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    CLEAR_TOPK: tl.constexpr,
    TOPK_TOKENS: tl.constexpr,
    TOPK_CLEAR_BLOCK_SIZE: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)

    offsets = tl.arange(0, HEAD_BLOCK_SIZE)
    mask = offsets < HEAD_DIM
    out_base = q_fp8_ptr + token * q_fp8_s0 + head * q_fp8_s1

    if head < N_HEADS:
        vals = tl.load(
            q_ptr + token * q_s0 + head * q_s1 + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        q_scale, quant_scale = _ue8m0_scale_from_amax(
            tl.max(tl.abs(vals)), amax_floor, FP8_MAX
        )
        quant = tl.clamp(vals * quant_scale, FP8_MIN, FP8_MAX).to(
            q_fp8_ptr.dtype.element_ty
        )
        tl.store(out_base + offsets, quant, mask=mask)
        weight = tl.load(weights_ptr + token * weights_s0 + head).to(tl.float32)
        tl.store(
            weights_out_ptr + token * weights_out_s0 + head,
            weight * q_scale * weights_scale,
        )
    else:
        zeros = tl.zeros((HEAD_BLOCK_SIZE,), dtype=q_fp8_ptr.dtype.element_ty)
        tl.store(out_base + offsets, zeros, mask=mask)
        tl.store(weights_out_ptr + token * weights_out_s0 + head, 0.0)

    if CLEAR_TOPK and head == 0:
        topk_row = topk_indices_ptr + token * topk_indices_s0
        neg_one = tl.full((TOPK_CLEAR_BLOCK_SIZE,), -1, dtype=tl.int32)
        for start in tl.static_range(0, TOPK_TOKENS, TOPK_CLEAR_BLOCK_SIZE):
            t_offs = start + tl.arange(0, TOPK_CLEAR_BLOCK_SIZE)
            tl.store(topk_row + t_offs, neg_one, mask=t_offs < TOPK_TOKENS)


def _mistral5_indexer_q_quant_scale(
    q: torch.Tensor,
    weights: torch.Tensor,
    n_heads_padded: int,
    weights_scale: float,
    amax_floor: float,
    topk_indices_buffer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q head-pad + UE8M0 FP8 quant + weight scaling + topk buffer clear."""
    assert current_platform.is_cuda()
    if not torch.compiler.is_compiling():
        assert math.isfinite(amax_floor) and amax_floor >= 0.0, (
            f"Expected finite non-negative amax_floor, got {amax_floor!r}"
        )
    assert q.ndim == 3 and q.stride(-1) == 1
    assert weights.ndim == 2 and weights.stride(-1) == 1
    num_tokens, n_heads, head_dim = q.shape
    assert head_dim == 128, f"Expected indexer head_dim=128, got {head_dim}"
    assert weights.shape == (num_tokens, n_heads)
    assert n_heads_padded >= n_heads

    fp8_dtype = current_platform.fp8_dtype()
    q_fp8 = torch.empty(
        (num_tokens, n_heads_padded, head_dim), dtype=fp8_dtype, device=q.device
    )
    weights_out = torch.empty(
        (num_tokens, n_heads_padded), dtype=torch.float32, device=q.device
    )
    if num_tokens == 0:
        return q_fp8, weights_out

    clear_topk = topk_indices_buffer is not None
    if topk_indices_buffer is not None:
        assert topk_indices_buffer.ndim == 2 and topk_indices_buffer.stride(-1) == 1
        assert topk_indices_buffer.shape[0] >= num_tokens
        topk_tokens = topk_indices_buffer.shape[1]
        topk_stride = topk_indices_buffer.stride(0)
        topk_ptr = topk_indices_buffer
    else:
        topk_tokens = 1
        topk_stride = 0
        topk_ptr = q

    fp8_min, fp8_max = get_fp8_min_max()
    _fused_indexer_q_quant_scale_kernel[(num_tokens, n_heads_padded)](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights_out,
        weights_out.stride(0),
        topk_ptr,
        topk_stride,
        float(weights_scale),
        float(amax_floor),
        N_HEADS=n_heads,
        HEAD_DIM=head_dim,
        HEAD_BLOCK_SIZE=triton.next_power_of_2(head_dim),
        FP8_MIN=float(fp8_min),
        FP8_MAX=float(fp8_max),
        CLEAR_TOPK=clear_topk,
        TOPK_TOKENS=topk_tokens,
        TOPK_CLEAR_BLOCK_SIZE=256,
        num_warps=1,
    )
    return q_fp8, weights_out


def _mistral5_indexer_q_quant_scale_fake(
    q: torch.Tensor,
    weights: torch.Tensor,
    n_heads_padded: int,
    weights_scale: float,
    amax_floor: float,
    topk_indices_buffer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weights, weights_scale, amax_floor, topk_indices_buffer
    return (
        torch.empty(
            (q.shape[0], n_heads_padded, q.shape[2]),
            dtype=current_platform.fp8_dtype(),
            device=q.device,
        ),
        torch.empty((q.shape[0], n_heads_padded), dtype=torch.float32, device=q.device),
    )


@triton.jit
def _fp8_quant_and_cache_write(
    vals: tl.tensor,
    mask: tl.tensor,
    slot_idx: tl.tensor,
    kv_cache_ptr: tl.tensor,
    kv_cache_scale_ptr: tl.tensor,
    cache_block_size: tl.tensor,
    cache_block_stride: tl.tensor,
    offsets: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_DIM: tl.constexpr,
    MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
) -> None:
    vals = vals.to(tl.float32)
    scale, quant_scale = _ue8m0_scale_from_amax(
        tl.max(tl.abs(vals)), amax_floor, FP8_MAX
    )
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    k_fp8 = tl.clamp(vals * quant_scale, -FP8_MAX, FP8_MAX).to(fp8_dtype)

    slot_idx = slot_idx.to(tl.int64)
    block_idx = slot_idx // cache_block_size
    block_offset = slot_idx % cache_block_size
    block_start = block_idx * cache_block_stride

    tl.store(
        kv_cache_ptr + block_start + block_offset * HEAD_DIM + offsets,
        k_fp8,
        mask=mask,
    )
    scale_byte_off = block_start + cache_block_size * HEAD_DIM + block_offset * 4
    if MX_SCALE:
        scale = pack_ue8m0_x4(scale)
    tl.store(kv_cache_scale_ptr + scale_byte_off // 4, scale)


@triton.jit
def _fused_indexer_k_norm_cache_kernel(
    index_k_ptr: tl.tensor,
    index_k_stride: tl.tensor,
    layer_norm_w_ptr: tl.tensor,
    layer_norm_b_ptr: tl.tensor,
    layer_norm_eps: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    num_cache_tokens: tl.tensor,
    indexer_cache_ptr: tl.tensor,
    indexer_cache_scale_ptr: tl.tensor,
    indexer_cache_block_size: tl.tensor,
    indexer_cache_block_stride: tl.tensor,
    amax_floor: tl.tensor,
    INDEX_K_DIM: tl.constexpr,
    INDEX_K_BLOCK_SIZE: tl.constexpr,
    INDEXER_CACHE_MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
) -> None:
    tok_idx = tl.program_id(0).to(tl.int64)
    slot_idx = tl.load(
        slot_mapping_ptr + tok_idx, mask=tok_idx < num_cache_tokens, other=-1
    )
    if slot_idx < 0:
        return

    index_k_block = tl.arange(0, INDEX_K_BLOCK_SIZE)
    index_k_mask = index_k_block < INDEX_K_DIM
    index_k = tl.load(
        index_k_ptr + tok_idx * index_k_stride + index_k_block,
        mask=index_k_mask,
        other=0.0,
    ).to(tl.float32)
    index_k_w = tl.load(layer_norm_w_ptr + index_k_block, mask=index_k_mask).to(
        tl.float32
    )
    index_k_b = tl.load(layer_norm_b_ptr + index_k_block, mask=index_k_mask).to(
        tl.float32
    )

    mean = tl.sum(index_k, axis=0) / INDEX_K_DIM
    diff = tl.where(index_k_mask, index_k - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / INDEX_K_DIM
    rstd = tl.rsqrt(var + layer_norm_eps)
    normed = (index_k - mean) * rstd * index_k_w + index_k_b
    normed = normed.to(index_k_ptr.dtype.element_ty).to(tl.float32)

    _fp8_quant_and_cache_write(
        normed,
        index_k_mask,
        slot_idx,
        indexer_cache_ptr,
        indexer_cache_scale_ptr,
        indexer_cache_block_size,
        indexer_cache_block_stride,
        index_k_block,
        amax_floor,
        INDEX_K_DIM,
        INDEXER_CACHE_MX_SCALE,
        FP8_MAX,
        USE_FNUZ,
    )


def _mistral5_indexer_k_norm_cache_write(
    index_k: torch.Tensor,
    layer_norm_weight: torch.Tensor,
    layer_norm_bias: torch.Tensor,
    layer_norm_eps: float,
    indexer_k_cache: torch.Tensor,
    k_cache_prefix: LayerNameType,
    amax_floor: float = DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR,
) -> None:
    """Fused K LayerNorm + FP8 quant + paged indexer K cache write."""
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return
    metadata: Any = attn_metadata[_resolve_layer_name(k_cache_prefix)]
    slot_mapping = metadata.slot_mapping
    num_tokens = index_k.shape[0]
    if num_tokens == 0 or slot_mapping.shape[0] == 0:
        return

    assert indexer_k_cache.numel() > 0, (
        "Expected the indexer cache to be bound before inference"
    )
    assert index_k.ndim == 2 and index_k.stride(-1) == 1
    head_dim = index_k.shape[1]
    assert head_dim == 128, f"Expected indexer head_dim=128, got {head_dim}"
    assert indexer_k_cache.ndim == 3 and indexer_k_cache.stride(-1) == 1
    assert indexer_k_cache.shape[2] == head_dim + 4

    use_mx_scale = mqa_logits_use_mx_scales()
    cache_fp8_ptr = (
        indexer_k_cache.view(current_platform.fp8_dtype())
        if indexer_k_cache.dtype == torch.uint8
        else indexer_k_cache
    )
    cache_scale_view = indexer_k_cache.view(torch.uint8).view(
        torch.int32 if use_mx_scale else torch.float32
    )
    _fused_indexer_k_norm_cache_kernel[(num_tokens,)](
        index_k,
        index_k.stride(0),
        layer_norm_weight,
        layer_norm_bias,
        float(layer_norm_eps),
        slot_mapping,
        slot_mapping.shape[0],
        cache_fp8_ptr,
        cache_scale_view,
        indexer_k_cache.shape[1],
        indexer_k_cache.stride(0),
        float(amax_floor),
        INDEX_K_DIM=head_dim,
        INDEX_K_BLOCK_SIZE=triton.next_power_of_2(head_dim),
        INDEXER_CACHE_MX_SCALE=use_mx_scale,
        FP8_MAX=float(get_fp8_min_max()[1]),
        USE_FNUZ=current_platform.is_fp8_fnuz(),
        num_warps=1,
    )


def _mistral5_indexer_k_norm_cache_write_fake(
    index_k: torch.Tensor,
    layer_norm_weight: torch.Tensor,
    layer_norm_bias: torch.Tensor,
    layer_norm_eps: float,
    indexer_k_cache: torch.Tensor,
    k_cache_prefix: LayerNameType,
    amax_floor: float = DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR,
) -> None:
    del (
        index_k,
        layer_norm_weight,
        layer_norm_bias,
        layer_norm_eps,
        indexer_k_cache,
        k_cache_prefix,
        amax_floor,
    )
    return None


@triton.jit(do_not_specialize=["num_tokens"])
def _fused_layernorm_mxfp8_quant_kernel(
    x_ptr: tl.tensor,
    x_row_stride: tl.tensor,
    w_ptr: tl.tensor,
    b_ptr: tl.tensor,
    q_ptr: tl.tensor,
    scale_ptr: tl.tensor,
    num_tokens: tl.tensor,
    eps: tl.tensor,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    valid = row < num_tokens
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    groups = tl.arange(0, BLOCK_SIZE // 32)
    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * 128 * (HIDDEN_SIZE // 32)
    )
    if not valid:
        tl.store(
            scale_ptr + sf_offs,
            tl.zeros([BLOCK_SIZE // 32], dtype=tl.uint8),
            mask=groups < HIDDEN_SIZE // 32,
        )
        return

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / HIDDEN_SIZE
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / HIDDEN_SIZE
    normed = (
        (x - mean) * tl.rsqrt(var + eps) * w.to(tl.float32) + b.to(tl.float32)
    ).to(w.dtype)

    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    y = tl.reshape(normed.to(tl.float32), (BLOCK_SIZE // 32, 32))
    bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    inv_scale = tl.where(
        e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
    )
    q = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    tl.store(
        q_ptr + row * HIDDEN_SIZE + offs,
        q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=offs < HIDDEN_SIZE,
    )
    tl.store(scale_ptr + sf_offs, e8m0.to(tl.uint8), mask=groups < HIDDEN_SIZE // 32)


def _mistral5_indexer_layernorm_mxfp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, hidden_size = x.shape
    num_rows = (num_tokens + 127) // 128 * 128
    q = x.new_empty((num_tokens, hidden_size), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((num_rows * (hidden_size // 32),), dtype=torch.uint8)
    if num_tokens == 0:
        return q, scales
    block_size = triton.next_power_of_2(hidden_size)
    _fused_layernorm_mxfp8_quant_kernel[(num_rows,)](
        x,
        x.stride(0),
        weight,
        bias,
        q,
        scales,
        num_tokens,
        float(eps),
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=min(max(block_size // 512, 4), 8),
        enable_fp_fusion=False,
    )
    return q, scales


def _mistral5_indexer_layernorm_mxfp8_quant_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weight, bias, eps
    num_tokens, hidden_size = x.shape
    num_rows = (num_tokens + 127) // 128 * 128
    return (
        x.new_empty((num_tokens, hidden_size), dtype=torch.float8_e4m3fn),
        x.new_empty((num_rows * (hidden_size // 32),), dtype=torch.uint8),
    )


direct_register_custom_op(
    op_name="mistral5_indexer_q_quant_scale",
    op_func=_mistral5_indexer_q_quant_scale,
    mutates_args=["topk_indices_buffer"],
    fake_impl=_mistral5_indexer_q_quant_scale_fake,
)

direct_register_custom_op(
    op_name="mistral5_indexer_k_norm_cache_write",
    op_func=_mistral5_indexer_k_norm_cache_write,
    mutates_args=["indexer_k_cache"],
    fake_impl=_mistral5_indexer_k_norm_cache_write_fake,
)

direct_register_custom_op(
    op_name="mistral5_indexer_layernorm_mxfp8_quant",
    op_func=_mistral5_indexer_layernorm_mxfp8_quant,
    fake_impl=_mistral5_indexer_layernorm_mxfp8_quant_fake,
)


def indexer_cache_row(config: PreTrainedConfig) -> tuple[int, torch.dtype]:
    """Elements per token of the indexer key cache and their dtype."""
    head_dim = config.index_head_dim
    if getattr(config, "dsa_fp8_indexer", True):
        return head_dim + head_dim // 128 * 4, torch.uint8
    return head_dim, torch.bfloat16


def _draft_row_bytes_per_token(
    vllm_config: VllmConfig, attn_page_size_1_token: int
) -> int:
    """Extra per-token bytes contributed by a SparseMQA+DSA MTP draft model."""
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None or spec_config.draft_model_config is None:
        return 0
    draft = spec_config.draft_model_config.hf_config.get_text_config()
    if (
        getattr(draft, "model_type", None) != "mistral5_mtp"
        or getattr(draft, "index_topk", None) is None
    ):
        return 0
    draft_layer_types = getattr(draft, "layer_types", None) or ["full_attention"] * int(
        getattr(draft, "num_hidden_layers", 0)
    )
    draft_attn = sum(lt == "full_attention" for lt in draft_layer_types)
    if not draft_attn:
        return 0
    draft_index_width, draft_index_dtype = indexer_cache_row(draft)
    return draft_attn * (
        attn_page_size_1_token + draft_index_width * draft_index_dtype.itemsize
    )


def packed_hybrid_block_size(
    vllm_config: VllmConfig,
    attn_page_size_1_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """Block size of a sparse MQA hybrid whose indexers share the attention blocks."""
    config = vllm_config.model_config.hf_text_config
    if getattr(config, "index_topk", None) is None:
        return None
    specs = get_mistral5_layer_specs(config)
    num_states = sum(spec.is_linear_attention for spec in specs)
    num_attn = sum(not spec.is_linear_attention for spec in specs)
    num_indexers = sum(spec.has_indexer for spec in specs)
    if not (num_attn and num_states and num_indexers):
        return None
    index_width, index_dtype = indexer_cache_row(config)
    row_bytes_per_token = (
        num_attn * attn_page_size_1_token
        + num_indexers * index_width * index_dtype.itemsize
        + _draft_row_bytes_per_token(vllm_config, attn_page_size_1_token)
    )
    states_per_row = cdiv(num_states, cdiv(num_states, num_attn))
    block_size = alignment * cdiv(
        states_per_row * state_bytes, alignment * row_bytes_per_token
    )
    user_block_size = alignment * cdiv(vllm_config.cache_config.block_size, alignment)
    return max(block_size, user_block_size)


class MistralIndexerCache(nn.Module, AttentionLayerBase):
    """Self-addressed FP8/BF16 key cache of the Mistral 5 DSA indexer."""

    def __init__(
        self,
        *,
        head_dim: int,
        dtype: torch.dtype,
        prefix: str,
        self_addressed: bool = True,
    ) -> None:
        super().__init__()
        self.self_addressed = self_addressed
        self.kv_cache = torch.tensor([], dtype=dtype)
        self.head_dim = head_dim
        self.dtype = dtype
        self.prefix = prefix
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate sparse-indexer layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [B, H=1, N, C] -> [B, N, C] as expected by the indexer kernels.
        self.kv_cache = kv_cache.squeeze(1)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            cache_role=SparseCacheRole.INDEXER,
        )
        if self.self_addressed:
            spec = SelfAddressedMLASpec.from_spec(spec)
        return FullAttentionManager.layer_config(spec)

    def forward(self) -> None:
        return None

    def get_attn_backend(self) -> type[AttentionBackend]:
        if self.self_addressed:
            return KimiK3IndexerBackend
        return DeepseekV32IndexerBackend


class Mistral5Indexer(nn.Module):
    """DSA lightning indexer for Mistral 5 (NoPE, no SSMax, 8 heads padded to 32)."""

    quant_block_size = 128

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk_tokens = config.index_topk
        self.is_fp8 = getattr(config, "dsa_fp8_indexer", True)
        self.n_heads_padded = (
            _padded_indexer_num_heads(self.n_heads) if self.is_fp8 else self.n_heads
        )
        self.q_amax_floor = float(
            getattr(
                config,
                "dsa_fp8_indexer_q_amax_floor",
                DEFAULT_DSA_FP8_INDEXER_Q_AMAX_FLOOR,
            )
        )
        self.k_amax_floor = float(
            getattr(
                config,
                "dsa_fp8_indexer_k_amax_floor",
                DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR,
            )
        )
        eps = getattr(config, "indexer_norm_eps", 1e-6)

        self.q_input_norm = LayerNorm(hidden_size, eps=eps)
        self.wq_b = ReplicatedLinear(
            hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.head_dim, self.n_heads],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=eps)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        self.topk_indices_buffer = topk_indices_buffer
        self.use_fused_fp8 = (
            self.is_fp8
            and current_platform.is_cuda()
            and self.head_dim == 128
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )

        cache_head_dim, cache_dtype = indexer_cache_row(config)
        self.k_cache = MistralIndexerCache(
            head_dim=cache_head_dim,
            dtype=cache_dtype,
            prefix=f"{prefix}.k_cache",
            self_addressed=True,
        )
        max_total_seq_len = _max_prefill_buffer_size(
            vllm_config, cache_head_dim, cache_dtype
        )
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            self.quant_block_size,
            "ue8m0",
            self.topk_tokens,
            self.head_dim,
            vllm_config.model_config.max_model_len,
            max_total_seq_len,
            topk_indices_buffer,
            skip_k_cache_insert=self.use_fused_fp8,
            skip_topk_buffer_clear=self.use_fused_fp8,
        )
        self.use_fused_q_norm_mxfp8 = (
            current_platform.is_cuda()
            and not envs.VLLM_BATCH_INVARIANT
            and hidden_size % 128 == 0
            and get_input_quant_key(self.wq_b) == kMxfp8Dynamic
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self.use_fused_q_norm_mxfp8
            and hidden_states.dtype == torch.bfloat16
            and self.q_input_norm.weight is not None
            and self.q_input_norm.bias is not None
        ):
            q_data, q_scale = torch.ops.vllm.mistral5_indexer_layernorm_mxfp8_quant(
                hidden_states,
                self.q_input_norm.weight,
                self.q_input_norm.bias,
                float(self.q_input_norm.eps),
            )
            q_in: torch.Tensor | QuantizedActivation = QuantizedActivation(
                data=q_data,
                scale=q_scale,
                orig_dtype=self.q_input_norm.weight.dtype,
                orig_shape=q_data.shape,
                quant_key=kMxfp8Dynamic,
            )
        else:
            q_in = self.q_input_norm(hidden_states)
        q, _ = self.wq_b(q_in)
        q = q.view(-1, self.n_heads, self.head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_heads], dim=-1)

        if self.use_fused_fp8:
            q_fp8, weights = torch.ops.vllm.mistral5_indexer_q_quant_scale(
                q,
                weights,
                self.n_heads_padded,
                self.weights_scale,
                self.q_amax_floor,
                self.topk_indices_buffer,
            )
            assert self.k_norm.weight is not None and self.k_norm.bias is not None
            torch.ops.vllm.mistral5_indexer_k_norm_cache_write(
                k,
                self.k_norm.weight,
                self.k_norm.bias,
                float(self.k_norm.eps),
                self.k_cache.kv_cache,
                _encode_layer_name(self.k_cache.prefix),
                self.k_amax_floor,
            )
            return self.indexer_op(hidden_states, q_fp8, None, weights)

        k = self.k_norm(k)
        if self.n_heads_padded != self.n_heads:
            pad_heads = self.n_heads_padded - self.n_heads
            q = F.pad(q, (0, 0, 0, pad_heads))
            weights = F.pad(weights, (0, pad_heads))

        if not self.is_fp8:
            weights = weights * self.weights_scale
            return self.indexer_op(hidden_states, q, k, weights)

        q_fp8, q_scale = per_token_group_quant_fp8(
            q.reshape(-1, self.head_dim),
            self.quant_block_size,
            column_major_scales=False,
            use_ue8m0=True,
        )
        q_fp8 = q_fp8.view(-1, self.n_heads_padded, self.head_dim)
        q_scale = q_scale.view(-1, self.n_heads_padded)
        weights = weights * q_scale * self.weights_scale
        return self.indexer_op(hidden_states, q_fp8, k, weights)
