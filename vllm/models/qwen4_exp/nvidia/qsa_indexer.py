# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp weight-free QSA indexer."""

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.platforms import current_platform

from ..common.qsa_indexer import (
    QSACompressedKeyCache,
    QSAIndexerMetadata,
    QSARawKeyCache,
    canonical_qsa_rope_positions,
)
from .ops.qsa_prepare import qsa_prepare

if TYPE_CHECKING:
    from .ops.qsa_grouped_prefill import QSALocalTopK
    from .qsa import Qwen4ExpQSAAttention


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply the main attention's exact 1D/MRoPE composition to QSA heads."""
    num_tokens, _, head_dim = tensor.shape
    rotary_dim = rotary_emb.rotary_dim
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        shape = tensor.shape
        tensor, _ = triton_mrope(
            tensor.reshape(num_tokens, -1),
            tensor.new_empty((num_tokens, head_dim)),
            cos,
            sin,
            rotary_emb.mrope_section,
            head_dim,
            rotary_dim,
            rotary_emb.mrope_interleaved,
            rotary_emb.is_neox_style,
        )
        return tensor.reshape(shape)

    rotated = rotary_emb.apply_rotary_emb.forward_cuda(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


def _supports_fused_pre_indexer(
    rotary_emb: nn.Module,
    head_dim: int,
    num_kv_heads: int,
    compress_ratio: int,
) -> bool:
    rotary_dim = int(rotary_emb.rotary_dim)
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    return (
        bool(getattr(rotary_emb, "is_neox_style", False))
        and (
            not mrope_section
            or (
                len(mrope_section) == 3
                and sum(mrope_section) == rotary_dim // 2
                and bool(getattr(rotary_emb, "mrope_interleaved", False))
            )
        )
        and head_dim == 128
        and rotary_dim == 64
        and num_kv_heads == 1
        and compress_ratio > 1
        and compress_ratio & (compress_ratio - 1) == 0
    )


def supports_qsa_prefill_tp(tp_size: int, *, early: bool = False) -> bool:
    return (
        current_platform.is_cuda()
        and tp_size in (4, 8)
        and (
            current_platform.is_device_capability(89)
            or (
                current_platform.is_device_capability(90)
                and (not early or tp_size == 8)
            )
        )
    )


def _tp_prefill_sharding_supported(
    vllm_config: VllmConfig, *, automatic: bool = False
) -> bool:
    parallel = vllm_config.parallel_config
    graph = vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
    return (
        (automatic or vllm_config.attention_config.qsa_prefill_indexer_sharding is True)
        and (
            supports_qsa_prefill_tp(parallel.tensor_parallel_size)
            or (
                parallel.tensor_parallel_size == 2
                and not automatic
                and current_platform.is_cuda()
                and (
                    (
                        current_platform.is_device_capability(89)
                        and "L20" in current_platform.get_device_name().split()
                    )
                    or (
                        current_platform.is_device_capability(90)
                        and "H20" in current_platform.get_device_name().split()
                    )
                )
            )
        )
        and parallel.nnodes == 1
        and parallel.distributed_executor_backend == "mp"
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and not envs.VLLM_DISABLE_PYNCCL
        and not envs.VLLM_USE_NCCL_SYMM_MEM
        and not envs.VLLM_BATCH_INVARIANT
        and graph.mixed_mode() != CUDAGraphMode.FULL
    )


def _supports_tp_prefill_layout(
    dtype: torch.dtype,
    shape: tuple[int, ...],
    token_topk: int,
    compress_ratio: int,
) -> bool:
    return (
        dtype == torch.bfloat16
        and shape == (4, 128)
        and token_topk == 2048
        and compress_ratio == 4
    )


class QSAPrefillThresholds(NamedTuple):
    short_context: int
    regular: int
    long_context: int
    min_context: int
    long_during_decode: int
    mixed_floor: int = 0

    @classmethod
    def for_h20(cls, tp_size: int, heads: int) -> "QSAPrefillThresholds":
        # Measured crossovers for the two per-rank Q widths and TP groups.
        # Only the wider TP4 layout benefits below the split-K boundary.
        assert tp_size in (4, 8) and heads in (16, 24)
        if tp_size == 4:
            if heads == 16:
                return cls(3072, 2688, 2560, 448, 2944, mixed_floor=2688)
            return cls(2688, 1920, 1920, 640, 2176, mixed_floor=3328)
        if heads == 16:
            return cls(3584, 3328, 3072, 320, 3328)
        return cls(2560, 2304, 2176, 320, 2432)


def auto_qsa_prefill_min_rows(
    vllm_config: VllmConfig, config: Qwen4ExpTextConfig
) -> QSAPrefillThresholds | None:
    """Return the jointly supported H20 prefill thresholds, if any."""
    attn = vllm_config.attention_config
    parallel = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    if not (
        attn.qsa_prefill_indexer_sharding is None
        and attn.qsa_prefill_token_sharding is None
        and attn.hisparse_config is None
        and parallel.tensor_parallel_size in (4, 8)
        and parallel.data_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and not parallel.use_ubatching
        and vllm_config.lora_config is None
        and _tp_prefill_sharding_supported(vllm_config, automatic=True)
        and current_platform.is_device_capability(90)
        # Do not extend H20 crossover points to H100 or H200.
        and "H20" in current_platform.get_device_name().split()
        and (
            spec is None
            or (
                spec.method == "mtp"
                and spec.num_speculative_tokens == 3
                and not spec.enable_adaptive_verification
                and not spec.uses_dynamic_speculative_decoding()
            )
        )
        and vllm_config.scheduler_config.max_num_batched_tokens >= 4096
        and config.num_attention_heads in (16, 24)
        and config.num_key_value_heads == 2
        and config.head_dim == 256
        and config.indexer_kv_heads == 1
        and attn.resolve_indexer_kv_dtype("bf16") == "bf16"
        and _supports_tp_prefill_layout(
            torch.bfloat16,
            (config.indexer_n_heads, config.indexer_head_dim),
            config.indexer_budget,
            config.indexer_compress_ratio,
        )
    ):
        return None
    # Reuse the TP group's topology check. The two exchanges require NVLink.
    device = get_tp_group().device_communicator
    comm = getattr(device, "ca_comm", None)
    symmetric = getattr(device, "symm_mem_comm", None)
    if (
        comm is None
        or comm.disabled
        or not comm.fully_connected
        or symmetric is None
        or symmetric.disabled
        or symmetric.symm_mem_group is not symmetric.group
        or symmetric.dtype != torch.bfloat16
    ):
        return None
    return QSAPrefillThresholds.for_h20(
        parallel.tensor_parallel_size, config.num_attention_heads
    )


def _use_tp_prefill_sharding(
    enabled: bool,
    q: torch.Tensor,
    max_seq_len: int,
    token_topk: int,
    compress_ratio: int,
    *,
    early: bool = False,
    automatic: bool = False,
) -> bool:
    return (
        enabled
        and _supports_tp_prefill_layout(
            q.dtype, q.shape[1:], token_topk, compress_ratio
        )
        and (automatic or (q.shape[0] >= 4096 and (max_seq_len >= 65536 or early)))
    )


class QSAIndexer(nn.Module):
    """QSA projection weights, indexer caches, and paged, weight-free selection.

    `prefix` must be the checkpoint's indexer prefix, normally
    `model.layers.N.self_attn.indexer`.  Consequently the trainable names are
    `index_qk_proj`, `q_layernorm` and `k_layernorm` under that prefix.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        grouped_prefill: bool = False,
        automatic: bool = False,
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")

        self.automatic_prefill = automatic
        self.tp2_indexer = vllm_config.parallel_config.tensor_parallel_size == 2
        self.tp_prefill_sharding = _tp_prefill_sharding_supported(
            vllm_config, automatic=automatic
        )
        # A long cached sequence can make a batch of short queries look large.
        self.min_prefill_query_len = (
            4096
            if vllm_config.parallel_config.tensor_parallel_size == 4
            and current_platform.is_device_capability(89)
            else 0
        )
        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        from .ops.qsa_indexer import (
            QSA_TOPK_BACKENDS,
            init_gvr2,
            use_gvr2_topk,
        )

        self.topk_backend = vllm_config.kernel_config.sparse_indexer_topk_backend
        if self.topk_backend not in QSA_TOPK_BACKENDS:
            raise ValueError(
                f"sparse_indexer_topk_backend={self.topk_backend!r} is not "
                f"supported by Qwen4Exp QSA; use one of {QSA_TOPK_BACKENDS}"
            )
        # Width 64 is float4-aligned, so this only checks platform and k.
        if use_gvr2_topk(self.topk_backend, self.token_topk // self.compress_ratio, 64):
            init_gvr2(vllm_config.scheduler_config.max_num_batched_tokens)
        self.rotary_emb = rotary_emb
        self.use_fused_pre_indexer = _supports_fused_pre_indexer(
            rotary_emb,
            self.index_head_dim,
            self.index_kv_heads,
            self.compress_ratio,
        )
        self.prefix = prefix
        # MTP step 0 selects the target-aligned rows; later steps reuse them
        # while continuing to update the QSA indexer cache.
        self.skip_topk = False

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        # Plain e4m3 without scales: Q and the compressed K are RMSNormed
        # before quantization, and the logits kernels dot fp8 x fp8 directly.
        self.indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype(
            "bf16"
        )
        if self.indexer_kv_dtype == "fp8":
            # The indexer's Triton kernels use e4m3 (fp8e4nv), which needs SM89+.
            if not current_platform.supports_fp8():
                raise ValueError(
                    "indexer_kv_dtype='fp8' requires SM89+ for the Qwen4Exp QSA "
                    "indexer; use indexer_kv_dtype='bf16' or 'auto'."
                )
            indexer_dtype = torch.float8_e4m3fn
        elif self.indexer_kv_dtype == "bf16":
            indexer_dtype = torch.bfloat16
        else:
            raise NotImplementedError(
                f"indexer_kv_dtype={self.indexer_kv_dtype!r} is not supported "
                "by the Qwen4Exp QSA indexer (only 'bf16' or 'fp8')."
            )
        self.indexer_dtype = indexer_dtype
        self.early_prefill = (
            self.tp_prefill_sharding
            and (
                automatic
                or supports_qsa_prefill_tp(
                    vllm_config.parallel_config.tensor_parallel_size, early=True
                )
            )
            and grouped_prefill
            and _supports_tp_prefill_layout(
                indexer_dtype,
                (self.index_n_heads, self.index_head_dim),
                self.token_topk,
                self.compress_ratio,
            )
        )
        self.raw_key_cache = QSARawKeyCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            cache_rope_positions=vllm_config.model_config.uses_mrope,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=indexer_dtype,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )

    @property
    def block_topk(self) -> int:
        """Compressed blocks selected per row (the top-k buffer width)."""
        return self.token_topk // self.compress_ratio

    def should_shard_early(self, rows: int, max_seq_len: int) -> bool:
        # Smaller chunks can still have enough indexer work late in prefill.
        # Use the same CPU metadata for index selection and grouped attention.
        min_rows = 12288
        return (
            self.early_prefill
            and not self.skip_topk
            and (rows >= min_rows or rows * max_seq_len >= min_rows**2)
        )

    def _metadata(
        self,
    ) -> tuple[QSAIndexerMetadata, QSAIndexerMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAIndexerMetadata, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAIndexerMetadata, metadata[self.compressed_key_cache.prefix]
        )
        return raw, compressed

    def forward(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        attn: "Qwen4ExpQSAAttention",
        qkv: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        main_kv_cache: torch.Tensor | None = None,
        on_main_q_ready: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        allow_auto_sharding: bool = False,
        local_topk: "QSALocalTopK | None" = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Update indexer caches and select compressed blocks from pre-projected Q/K.

        Returns the selection `[num_tokens, block_topk]`: each row's top-k
        compressed block IDs (request-relative, valid entries first, -1
        padded). Attention covers those blocks' tokens plus the open group's
        causal tail, which follows from the row's query position.

        With `attn.use_fused_qsa_prepare`, the same launch also writes
        `attn`'s K/V into `main_kv_cache` at `slot_mapping` and prepares
        its Q and gate from `qkv`, returned as the second element (None
        otherwise). `qkv`, `slot_mapping` and `main_kv_cache` are only
        read in that mode. `on_main_q_ready` can start transferring those
        queries and gates before Top-K selection. With a local Top-K shard,
        only its rows and any leading decode rows have valid indices.
        """
        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out, None
            result = torch.full(
                (projected_qk.shape[0], self.block_topk),
                -1,
                dtype=torch.int32,
                device=projected_qk.device,
            )
            if out is not None:
                out.copy_(result)
                return out, None
            return result, None

        from .ops.qsa import qsa_compress_groups_with_ratio, qsa_store_cache_rows
        from .ops.qsa_indexer import (
            qsa_select_paged_decode,
            qsa_select_paged_prefill,
        )

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        projected_qk = projected_qk[:num_tokens]
        positions = positions[..., :num_tokens]

        projected_q, raw_keys = projected_qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        raw_key_state_cache = self.raw_key_cache
        compressed_key_cache = self.compressed_key_cache.kv_cache

        main_outputs: tuple[torch.Tensor, torch.Tensor] | None = None
        if attn.use_fused_qsa_prepare:
            if qkv is None or slot_mapping is None or main_kv_cache is None:
                raise ValueError(
                    "fused QSA prepare requires qkv, slot_mapping and main_kv_cache"
                )
            q = projected_q.new_empty(
                num_tokens,
                self.index_n_heads,
                self.index_head_dim,
                dtype=self.indexer_dtype,
            )
            main_kv_cache = main_kv_cache.transpose(1, 2)
            if attn.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                main_kv_cache = main_kv_cache.view(torch.float8_e4m3fn)
            main_outputs = qsa_prepare(
                projected_q,
                raw_keys,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q,
                raw_key_state_cache.kv_cache,
                raw_metadata.slot_mapping,
                raw_metadata.block_table,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_metadata.k_work_metadata,
                compress_ratio=self.compress_ratio,
                mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                rope_pos_offset=(
                    raw_key_state_cache.rope_position_offset
                    if raw_key_state_cache.rope_position_cache is not None
                    else None
                ),
                main_qkv=qkv[:num_tokens],
                main_q_norm_weight=attn.q_norm.weight,
                main_k_norm_weight=attn.k_norm.weight,
                main_eps=attn.q_norm.variance_epsilon,
                main_kv_cache=main_kv_cache,
                main_slot_mapping=slot_mapping[:num_tokens],
                main_k_scale=attn._k_scale_float,
                main_v_scale=attn._v_scale_float,
                main_nvfp4=attn.kv_cache_dtype == "nvfp4",
            )
        else:
            # Unfused reference path
            q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
            q = self.q_layernorm(q.reshape(-1, self.index_head_dim)).reshape_as(q)
            q = apply_qsa_rope(self.rotary_emb, positions, q)
            q = q.to(self.indexer_dtype)

            raw_key_cache = raw_key_state_cache.key_cache
            rope_position_cache = raw_key_state_cache.rope_position_cache
            if rope_position_cache is None:
                position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                    -1, 1, 3
                )
            else:
                position_rows = canonical_qsa_rope_positions(positions).to(
                    device=raw_key_cache.device
                )
            pooled, first_positions = qsa_compress_groups_with_ratio(
                raw_keys.reshape(-1, 1, self.index_head_dim),
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            compressed_keys = self.k_layernorm(
                pooled.reshape(-1, self.index_head_dim)
            ).reshape(-1, 1, self.index_head_dim)
            if getattr(self.rotary_emb, "mrope_section", None):
                first_positions = first_positions.transpose(0, 1)
            else:
                first_positions = first_positions[:, 0]
            compressed_keys = apply_qsa_rope(
                self.rotary_emb,
                first_positions,
                compressed_keys,
            )
            qsa_store_cache_rows(
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_keys,
            )
            qsa_store_cache_rows(
                raw_key_cache,
                raw_metadata.slot_mapping,
                raw_keys,
            )
            if rope_position_cache is not None:
                qsa_store_cache_rows(
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    position_rows,
                )

        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out, main_outputs

        if on_main_q_ready is not None and main_outputs is not None:
            on_main_q_ready(*main_outputs)

        if out is None:
            out = torch.empty(
                num_tokens, self.block_topk, dtype=torch.int32, device=q.device
            )
        elif out.shape != (num_tokens, self.block_topk):
            raise ValueError("QSA selection output has an invalid shape")

        num_decode_tokens = compressed_metadata.num_decode_tokens
        decode_query_len = compressed_metadata.decode_query_len
        visible_blocks = compressed_metadata.visible_blocks[:num_tokens]
        block_indices = out
        # Decode requests occupy the leading rows and share one query length.
        if num_decode_tokens:
            num_decodes = compressed_metadata.num_decodes
            if num_decodes * decode_query_len != num_decode_tokens:
                raise ValueError("QSA decode rows must form a uniform request batch")
            decode_slice = slice(0, num_decode_tokens)
            qsa_select_paged_decode(
                q[decode_slice],
                compressed_key_cache,
                compressed_metadata.block_table[:num_decodes],
                visible_blocks[decode_slice],
                self.token_topk,
                self.compress_ratio,
                decode_query_len,
                block_indices[decode_slice],
                self.topk_backend,
            )

        # Prefill requests follow the leading decode rows in the reordered batch.
        if num_decode_tokens < num_tokens:
            num_decodes = compressed_metadata.num_decodes
            prefill_slice = slice(num_decode_tokens, num_tokens)
            prefill_q = q[prefill_slice]
            tp_group = None
            if _use_tp_prefill_sharding(
                self.tp_prefill_sharding
                and (
                    not self.tp2_indexer
                    or (not num_decodes and compressed_metadata.num_prefills == 1)
                )
                and compressed_metadata.max_query_len >= self.min_prefill_query_len
                and (not self.automatic_prefill or allow_auto_sharding),
                prefill_q,
                compressed_metadata.max_seq_len,
                self.token_topk,
                self.compress_ratio,
                automatic=self.automatic_prefill,
                early=self.should_shard_early(
                    prefill_q.shape[0], compressed_metadata.max_seq_len
                ),
            ):
                tp_group = get_tp_group()
            qsa_select_paged_prefill(
                prefill_q,
                compressed_key_cache,
                compressed_metadata.block_table[num_decodes:],
                compressed_metadata.query_start_loc[num_decodes:],
                visible_blocks[prefill_slice],
                self.token_topk,
                self.compress_ratio,
                compressed_metadata.max_query_len,
                block_indices[prefill_slice],
                compressed_metadata.max_seq_len,
                self.topk_backend,
                tp_group=tp_group,
                local_topk=local_topk,
            )
        return out, main_outputs


__all__ = ["QSAIndexer", "apply_qsa_rope"]
