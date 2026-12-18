# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 DSA indexer and its self-addressed KV cache on ROCm."""

import math
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.models.kimi_k3.common.dsa_cache import (
    KimiK3IndexerBackend,
    SelfAddressedMLASpec,
)
from vllm.models.mistral.common.layer_pattern import get_ml5_layer_specs
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import _pow2_scale
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadata,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.worker.workspace import current_workspace_manager

DEFAULT_DSA_FP8_INDEXER_Q_AMAX_FLOOR = 1e-10
DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR = 1e-10
_INDEX_HEAD_DIM = 128


def indexer_cache_row(config: PreTrainedConfig) -> tuple[int, torch.dtype]:
    """Elements and dtype per token; scales are stored after each page's keys."""
    head_dim = config.index_head_dim
    if getattr(config, "dsa_fp8_indexer", True):
        return head_dim + head_dim // 128 * 4, torch.uint8
    return head_dim, torch.bfloat16


def _max_prefill_buffer_size(
    vllm_config: VllmConfig, cache_head_dim: int, cache_dtype: torch.dtype
) -> int:
    max_model_len = vllm_config.model_config.max_model_len
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None, "sparse_mla_prefill_workspace_factor must be set"
    text_config = vllm_config.model_config.hf_text_config
    if getattr(text_config, "kv_lora_rank", None) is None:
        return max_model_len * (576 * 2 // 132) * factor
    latent_bytes = (text_config.kv_lora_rank + text_config.qk_rope_head_dim) * 2
    entry_bytes = cache_head_dim * cache_dtype.itemsize
    return max_model_len * max(1, (latent_bytes // entry_bytes) * factor)


def _draft_row_bytes_per_token(vllm_config: VllmConfig, attn_bytes: int) -> int:
    spec_config = vllm_config.speculative_config
    if spec_config is None or spec_config.draft_model_config is None:
        return 0
    draft = spec_config.draft_model_config.hf_config.get_text_config()
    if (
        getattr(draft, "model_type", None) != "mistral_large5_mtp"
        or getattr(draft, "index_topk", None) is None
    ):
        return 0
    types = getattr(draft, "layer_types", None) or ["full_attention"] * int(
        getattr(draft, "num_hidden_layers", 0)
    )
    index_width, index_dtype = indexer_cache_row(draft)
    return types.count("full_attention") * (
        attn_bytes + index_width * index_dtype.itemsize
    )


def packed_hybrid_block_size(
    vllm_config: VllmConfig,
    attn_page_size_1_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """Size a packed hybrid row including self-addressed indexer keys."""
    config = vllm_config.model_config.hf_text_config
    if getattr(config, "index_topk", None) is None:
        return None
    specs = get_ml5_layer_specs(config)
    num_states = sum(spec.is_linear_attention for spec in specs)
    num_attn = sum(not spec.is_linear_attention for spec in specs)
    num_indexers = sum(spec.has_indexer for spec in specs)
    if not (num_attn and num_states and num_indexers):
        return None
    width, dtype = indexer_cache_row(config)
    row_bytes = (
        num_attn * attn_page_size_1_token
        + num_indexers * width * dtype.itemsize
        + _draft_row_bytes_per_token(vllm_config, attn_page_size_1_token)
    )
    states_per_row = cdiv(num_states, cdiv(num_states, num_attn))
    return alignment * max(
        cdiv(states_per_row * state_bytes, alignment * row_bytes),
        cdiv(vllm_config.cache_config.block_size, alignment),
    )


@triton.jit
def _quantize_q(
    q,
    weights,
    q_out,
    weight_out,
    q_token_stride,
    q_head_stride,
    weight_stride,
    weight_scale,
    amax_floor,
    HEADS: tl.constexpr,
    PADDED: tl.constexpr,
    DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, DIM)
    vals = tl.load(
        q + token * q_token_stride + head * q_head_stride + cols,
        head < HEADS,
        0,
    ).to(tl.float32)
    s, inv = _pow2_scale(tl.max(tl.abs(vals), 0), amax_floor, 448.0)
    quant = tl.clamp(vals * inv, -448.0, 448.0).to(tl.float8e4nv)
    w = tl.load(weights + token * weight_stride + head, head < HEADS, 0).to(tl.float32)
    row = token * PADDED + head
    tl.store(q_out + row * DIM + cols, quant)
    tl.store(weight_out + row, w * (s * weight_scale))


def _indexer_q_quant_scale(
    q: torch.Tensor,
    weights: torch.Tensor,
    padded_heads: int,
    weight_scale: float,
    amax_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_fp8, scaled = _indexer_q_quant_scale_fake(
        q, weights, padded_heads, weight_scale, amax_floor
    )
    assert q.stride(-1) == weights.stride(-1) == 1
    if q.shape[0]:
        _quantize_q[(q.shape[0], padded_heads)](
            q,
            weights,
            q_fp8,
            scaled,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            weight_scale,
            amax_floor,
            HEADS=q.shape[1],
            PADDED=padded_heads,
            DIM=_INDEX_HEAD_DIM,
            num_warps=1,
        )
    return q_fp8, scaled


def _indexer_q_quant_scale_fake(
    q: torch.Tensor,
    weights: torch.Tensor,
    padded_heads: int,
    weight_scale: float,
    amax_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        q.new_empty((q.shape[0], padded_heads, q.shape[2]), dtype=torch.float8_e4m3fn),
        q.new_empty((q.shape[0], padded_heads), dtype=torch.float32),
    )


@triton.jit
def _cache_indexer_k(
    k,
    cache,
    slots,
    k_stride,
    block_stride,
    amax_floor,
    PAGE_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    FP8: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + token).to(tl.int64)
    if slot < 0:
        return
    cols = tl.arange(0, DIM)
    block = cache + slot // PAGE_SIZE * block_stride
    pos = slot % PAGE_SIZE
    vals = tl.load(k + token * k_stride + cols)
    if FP8:
        vals = vals.to(tl.float32)
        scale, inv = _pow2_scale(tl.max(tl.abs(vals), 0), amax_floor, 448.0)
        quant = tl.clamp(vals * inv, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(block + pos * DIM + cols, quant.to(tl.uint8, bitcast=True))
        scale_ptr = (block + PAGE_SIZE * DIM).to(tl.pointer_type(tl.float32))
        tl.store(scale_ptr + pos, scale)
    else:
        tl.store(block + pos * DIM + cols, vals)


def _write_indexer_k(
    k: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    amax_floor: float,
) -> None:
    dim = k.shape[-1]
    fp8 = cache.dtype == torch.uint8
    assert cache.shape[-1] == dim + (4 if fp8 else 0)
    assert k.stride(-1) == cache.stride(-1) == slots.stride(0) == 1
    assert cache.stride(1) == cache.shape[-1]
    if n := min(k.shape[0], slots.numel()):
        _cache_indexer_k[(n,)](
            k,
            cache,
            slots,
            k.stride(0),
            cache.stride(0),
            amax_floor,
            PAGE_SIZE=cache.shape[1],
            DIM=dim,
            FP8=fp8,
            num_warps=1,
        )


def _indexer_k_cache_write(
    k: torch.Tensor,
    cache: torch.Tensor,
    prefix: LayerNameType,
    amax_floor: float,
) -> None:
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, dict):
        indexer_metadata = cast(
            DeepseekV32IndexerMetadata, metadata[_resolve_layer_name(prefix)]
        )
        _write_indexer_k(k, cache, indexer_metadata.slot_mapping, amax_floor)


def _indexer_k_cache_write_fake(
    k: torch.Tensor,
    cache: torch.Tensor,
    prefix: LayerNameType,
    amax_floor: float,
) -> None:
    pass


direct_register_custom_op(
    op_name="mistral_large5_amd_indexer_q_quant_scale",
    op_func=_indexer_q_quant_scale,
    fake_impl=_indexer_q_quant_scale_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_amd_indexer_k_cache_write",
    op_func=_indexer_k_cache_write,
    mutates_args=["cache"],
    fake_impl=_indexer_k_cache_write_fake,
)


@dataclass
class _BF16IndexerMetadata(AttentionMetadata):
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    query_start: torch.Tensor
    token_to_req: torch.Tensor


class _BF16IndexerMetadataBuilder(AttentionMetadataBuilder[_BF16IndexerMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: MLAAttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        capacity = vllm_config.scheduler_config.max_num_batched_tokens
        self.slots = torch.empty(capacity, dtype=torch.int64, device=device)
        self.requests = torch.empty(capacity, dtype=torch.int32, device=device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> _BF16IndexerMetadata:
        cm = common_attn_metadata
        slots = get_compressed_slot_mapping(
            cm.num_actual_tokens,
            cm.slot_mapping,
            cm.query_start_loc,
            cm.seq_lens,
            cm.block_table_tensor,
            self.kv_cache_spec.block_size,
            compress_ratio=1,
            out=self.slots,
        )
        return _BF16IndexerMetadata(
            slots,
            cm.block_table_tensor,
            cm.seq_lens,
            cm.query_start_loc,
            cm.token_to_req_indices(self.requests),
        )


class _BF16IndexerBackend(KimiK3IndexerBackend):
    @staticmethod
    def get_builder_cls() -> type[  # ty: ignore[incompatible-method-override]
        _BF16IndexerMetadataBuilder
    ]:
        # Reuse the cache layout, but build BF16 metadata instead of FP8 metadata.
        return _BF16IndexerMetadataBuilder


@triton.jit
def _bf16_indexer_logits(
    q,
    weights,
    cache,
    requests,
    q_start,
    seq_lens,
    table,
    logits,
    token_start,
    q_stride,
    q_head_stride,
    w_stride,
    cache_stride,
    table_stride,
    table_width,
    logit_stride,
    weight_scale,
    HEADS: tl.constexpr,
    PADDED: tl.constexpr,
    DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    token = token_start + row
    req = tl.load(requests + token)
    if req < 0:
        return
    end = tl.load(q_start + req + 1)
    ctx = tl.load(seq_lens + req) - (end - token - 1)
    ctx = tl.minimum(ctx, logit_stride)
    heads = tl.arange(0, PADDED)
    cols = tl.arange(0, DIM)
    query = tl.load(
        q + token * q_stride + heads[:, None] * q_head_stride + cols[None, :],
        heads[:, None] < HEADS,
        0,
    )
    w = tl.load(weights + token * w_stride + heads, heads < HEADS, 0).to(tl.float32)
    for start in range(tl.program_id(1) * TILE, ctx, SPLITS * TILE):
        logical_page = start // PAGE_SIZE
        page = tl.load(
            table + req * table_stride + logical_page,
            logical_page < table_width,
            -1,
        ).to(tl.int64)
        pos = start + tl.arange(0, TILE)
        valid = (pos < ctx) & (page >= 0)
        key = tl.load(
            cache
            + page * cache_stride
            + (pos % PAGE_SIZE)[:, None] * DIM
            + cols[None, :],
            valid[:, None],
            0,
        )
        score = tl.maximum(tl.dot(key, tl.trans(query)), 0.0)
        score = tl.sum(score * w[None, :], 1) * weight_scale
        tl.store(logits + row * logit_stride + pos, score, valid)


def _bf16_indexer(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    topk: torch.Tensor,
    prefix: LayerNameType,
    context_len: int,
    chunk_tokens: int,
    weight_scale: float,
) -> None:
    # Reserve the bounded score workspace even during the dummy memory profile.
    (workspace,) = current_workspace_manager().get_simultaneous(
        ((chunk_tokens, context_len), torch.float32)
    )
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return
    md = metadata[_resolve_layer_name(prefix)]
    assert isinstance(md, _BF16IndexerMetadata)
    _write_indexer_k(k, cache, md.slot_mapping, 0.0)
    topk[: q.shape[0]].fill_(-1)
    num_tokens = min(q.shape[0], md.token_to_req.numel())
    keep = min(topk.shape[1], context_len)
    for start in range(0, num_tokens, chunk_tokens):
        size = min(chunk_tokens, num_tokens - start)
        logits = workspace[:size].fill_(-float("inf"))
        splits = min(32, triton.cdiv(context_len, 32))
        _bf16_indexer_logits[(size, splits)](
            q,
            weights,
            cache,
            md.token_to_req,
            md.query_start,
            md.seq_lens,
            md.block_table,
            logits,
            start,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            cache.stride(0),
            md.block_table.stride(0),
            md.block_table.shape[1],
            context_len,
            weight_scale,
            HEADS=q.shape[1],
            PADDED=max(16, triton.next_power_of_2(q.shape[1])),
            DIM=_INDEX_HEAD_DIM,
            PAGE_SIZE=cache.shape[1],
            TILE=32,
            SPLITS=splits,
            num_warps=4,
            matrix_instr_nonkdim=16,
        )
        values, idx = torch.topk(logits, keep, dim=-1, sorted=False)
        topk[start : start + size, :keep].copy_(
            torch.where(values == -float("inf"), -1, idx)
        )


def _bf16_indexer_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    topk: torch.Tensor,
    prefix: LayerNameType,
    context_len: int,
    chunk_tokens: int,
    weight_scale: float,
) -> None:
    pass


direct_register_custom_op(
    op_name="mistral_large5_amd_bf16_indexer",
    op_func=_bf16_indexer,
    mutates_args=["cache", "topk"],
    fake_impl=_bf16_indexer_fake,
)


class MistralIndexerCache(nn.Module, AttentionLayerBase):
    """Index keys use 64-token self-addressed pages, not manager slots."""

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
        context = get_current_vllm_config().compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate sparse-indexer layer name: {prefix}")
        context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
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
        if self.self_addressed and self.dtype == torch.bfloat16:
            return _BF16IndexerBackend
        return (
            KimiK3IndexerBackend if self.self_addressed else DeepseekV32IndexerBackend
        )


class MistralLarge5Indexer(nn.Module):
    """Replicated NoPE lightning indexer producing request-relative top-k."""

    quant_block_size = _INDEX_HEAD_DIM

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk_tokens = config.index_topk
        self.is_fp8 = getattr(config, "dsa_fp8_indexer", True)
        if self.head_dim != _INDEX_HEAD_DIM:
            raise NotImplementedError("AMD ML5 indexer requires index_head_dim=128")
        parallel = vllm_config.parallel_config
        if parallel.prefill_context_parallel_size != 1 or (
            not self.is_fp8 and parallel.decode_context_parallel_size != 1
        ):
            raise NotImplementedError(
                "AMD ML5 does not support PCP or DCP with BF16 indexer keys"
            )
        # The paged FP8 logits kernel needs a power-of-two MFMA head tile.
        self.n_heads_padded = max(32, triton.next_power_of_2(self.n_heads))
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
        for floor in (self.q_amax_floor, self.k_amax_floor):
            if not math.isfinite(floor) or floor < 0:
                raise ValueError(
                    f"Expected a finite nonnegative indexer amax floor: {floor}"
                )
        eps = getattr(config, "indexer_norm_eps", 1e-6)
        self.q_input_norm = LayerNorm(config.hidden_size, eps=eps)
        self.wq_b = ReplicatedLinear(
            config.hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.head_dim, self.n_heads],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=eps)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        self.topk_indices_buffer = topk_indices_buffer
        cache_dim, cache_dtype = indexer_cache_row(config)
        self.k_cache = MistralIndexerCache(
            head_dim=cache_dim, dtype=cache_dtype, prefix=f"{prefix}.k_cache"
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        # Bound BF16 scoring workspace to 16 MiB (or one context row).
        self.bf16_chunk_tokens = min(
            topk_indices_buffer.shape[0], max(1, (4 << 20) // self.max_model_len)
        )
        self.indexer_op = None
        if self.is_fp8:
            self.indexer_op = SparseAttnIndexer(
                self.k_cache,
                self.quant_block_size,
                "ue8m0",
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                _max_prefill_buffer_size(vllm_config, cache_dim, cache_dtype),
                topk_indices_buffer,
                skip_k_cache_insert=True,
                cache_layout="NORMAL",
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q, _ = self.wq_b(self.q_input_norm(hidden_states))
        q = q.view(-1, self.n_heads, self.head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_heads], dim=-1)
        k = self.k_norm(k)
        prefix = _encode_layer_name(self.k_cache.prefix)
        if self.indexer_op is None:
            torch.ops.vllm.mistral_large5_amd_bf16_indexer(
                q,
                k,
                weights,
                self.k_cache.kv_cache,
                self.topk_indices_buffer,
                prefix,
                self.max_model_len,
                self.bf16_chunk_tokens,
                self.weights_scale,
            )
            return self.topk_indices_buffer
        torch.ops.vllm.mistral_large5_amd_indexer_k_cache_write(
            k,
            self.k_cache.kv_cache,
            prefix,
            self.k_amax_floor,
        )
        q_fp8, scaled_weights = torch.ops.vllm.mistral_large5_amd_indexer_q_quant_scale(
            q,
            weights,
            self.n_heads_padded,
            self.weights_scale,
            self.q_amax_floor,
        )
        return self.indexer_op.forward_hip(hidden_states, q_fp8, None, scaled_weights)
