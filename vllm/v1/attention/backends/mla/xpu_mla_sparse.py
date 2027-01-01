# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Any, ClassVar

import torch

from vllm._xpu_ops import xpu_ops
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.kv_cache_interface import AttentionSpec, is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer

# Unscaled e4m3 latent, 512 B/token (NoPE-only MLA, DeepKLOX V32_NO_ROPE_RAW).
_RAW_FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")
_SUPPORTED_FP8_KV_CACHE_DTYPES = ("fp8_ds_mla", *_RAW_FP8_KV_CACHE_DTYPES)


class XPUMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8_ds_mla",
        "fp8",
        "fp8_e4m3",
    ]

    @staticmethod
    def get_name() -> str:
        return "XPU_MLA_SPARSE"

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return align_blocks_to_rows(spec)

    @staticmethod
    def get_builder_cls() -> type["XPUMLASparseMetadataBuilder"]:
        return XPUMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["XPUMLASparseImpl"]:
        return XPUMLASparseImpl

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # 576 = 512 NoPE latent + 64 RoPE; 512 = NoPE-only MLA (qk_rope_head_dim=0).
        return [512, 576]


class XPUMLASparseMetadata(SparseMLACommonMetadata):
    pass


class XPUMLASparseMetadataBuilder(SparseMLACommonMetadataBuilder[XPUMLASparseMetadata]):
    metadata_cls = XPUMLASparseMetadata
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1)


class XPUMLASparseImpl(SparseMLACommonImpl[XPUMLASparseMetadata]):
    # No dense-MHA prefill on XPU yet: prefills run the top-k sparse MQA path,
    # like decodes.
    supports_dense_mha_prefill = False
    # Layers with their own indexer convert their top-k directly; only
    # multi-layer index groups share one conversion across layers.
    group_conversion_decode_only: ClassVar[bool] = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        **mla_args: Any,
    ) -> None:
        if (
            is_quantized_kv_cache(kv_cache_dtype)
            and kv_cache_dtype not in _SUPPORTED_FP8_KV_CACHE_DTYPES
        ):
            raise NotImplementedError(
                "XPU MLA Sparse supports the fp8_ds_mla, fp8 and fp8_e4m3 KV "
                f"caches, got {kv_cache_dtype}"
            )
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        if (
            kv_cache_dtype in _RAW_FP8_KV_CACHE_DTYPES
            and head_size != self.kv_lora_rank
        ):
            raise NotImplementedError(
                "The XPU MLA Sparse fp8 KV cache is the NoPE-only layout "
                f"(head_size == kv_lora_rank), got head_size={head_size}, "
                f"kv_lora_rank={self.kv_lora_rank}"
            )
        assert self.topk_indices_buffer is not None, (
            "Indexer or topk_indices_buffer required for sparse MLA"
        )
        self.supports_quant_query_input = False

    def _sparse_fp8_kvcache(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        k_cache = kv_c_and_k_pe_cache.view(torch.float8_e4m3fn).unsqueeze(-2)
        attn_out = xpu_ops.sparse_mla_fp8_kvcache(
            q=q.unsqueeze(1),
            k_cache=k_cache,
            indices=topk_indices.view(num_tokens, 1, -1),
            softmax_scale=self.scale,
            head_dim_v=self.kv_lora_rank,
            topk_length=topk_length,
            out=None if out is None else out.unsqueeze(1),
            is_prefill=is_prefill,
        )
        return attn_out.squeeze(1)

    def _forward_fp8_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor,
        num_decode_tokens: int,
    ) -> torch.Tensor:
        num_mqa_tokens, num_heads = q.shape[0], q.shape[1]
        if num_decode_tokens == num_mqa_tokens:
            return self._sparse_fp8_kvcache(q, kv_c_and_k_pe_cache, topk_indices)[
                :, :num_heads, :
            ]
        attn_out = q.new_empty((num_mqa_tokens, num_heads, self.kv_lora_rank))
        if num_decode_tokens > 0:
            attn_out[:num_decode_tokens] = self._sparse_fp8_kvcache(
                q[:num_decode_tokens],
                kv_c_and_k_pe_cache,
                topk_indices[:num_decode_tokens],
            )
        self._sparse_fp8_kvcache(
            q[num_decode_tokens:],
            kv_c_and_k_pe_cache,
            topk_indices[num_decode_tokens:],
            topk_length[num_decode_tokens:],
            out=attn_out[num_decode_tokens:],
            is_prefill=True,
        )
        return attn_out

    def _forward_fp8_raw_kv(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        req_id_per_token: torch.Tensor,
        attn_metadata: XPUMLASparseMetadata,
        row_start: int,
    ) -> torch.Tensor:
        num_rows = q.shape[0]
        num_decode_tokens = min(
            max(attn_metadata.num_decode_tokens - row_start, 0), num_rows
        )
        block_size = kv_cache.shape[1]

        def decode(rows: slice) -> torch.Tensor:
            indices = triton_convert_req_index_to_global_index(
                req_id_per_token[rows],
                attn_metadata.block_table,
                topk_indices[rows],
                BLOCK_SIZE=block_size,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
            )
            return self._sparse_fp8_kvcache(q[rows], kv_cache, indices)

        if num_decode_tokens == num_rows:
            return decode(slice(None))

        attn_out = q.new_empty((num_rows, q.shape[1], self.kv_lora_rank))
        if num_decode_tokens > 0:
            attn_out[:num_decode_tokens] = decode(slice(None, num_decode_tokens))
        kv_rows, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
        prefill = slice(num_decode_tokens, None)
        indices, topk_length = triton_convert_req_index_to_global_index(
            req_id_per_token[prefill],
            attn_metadata.block_table,
            topk_indices[prefill],
            BLOCK_SIZE=block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            return_valid_counts=True,
        )
        self._sparse_fp8_kvcache(
            q[prefill],
            kv_rows.unsqueeze(1),
            indices,
            topk_length,
            out=attn_out[prefill],
            is_prefill=True,
        )
        return attn_out

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        num_tokens = q.shape[0]
        if self.kv_cache_dtype == "fp8_ds_mla":
            return (
                self._forward_fp8_kv(
                    q,
                    kv_cache,
                    topk_indices,
                    valid_counts,
                    num_tokens if is_decode else 0,
                ),
                None,
            )
        if self.kv_cache_dtype in _RAW_FP8_KV_CACHE_DTYPES:
            if layer._k_scale_float != 1.0:
                raise NotImplementedError(
                    "The XPU MLA Sparse fp8 KV cache stores unscaled values; the "
                    "checkpoint's k_scale must be 1.0"
                )
            kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
            out = self._sparse_fp8_kvcache(
                q,
                kv_cache if is_decode else kv_rows.unsqueeze(1),
                topk_indices,
                None if is_decode else valid_counts,
                is_prefill=not is_decode,
            )
            return out[:, : q.shape[1], :], None

        kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
        output = xpu_ops.sparse_mla_prefill(
            q=q,
            kv=kv_rows.view(-1, 1, kv_rows.shape[-1]),
            indices=topk_indices.view(num_tokens, 1, -1),
            sm_scale=self.scale,
            d_v=self.kv_lora_rank,
            topk_length=valid_counts,
        )
        return output[:, : q.shape[1], :], None

    def forward_mqa_rows(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: XPUMLASparseMetadata,
        row_start: int,
    ) -> torch.Tensor:
        """Sparse MQA for batch rows `[row_start, row_start + q.shape[0])`."""
        row_end = row_start + q.shape[0]
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[row_start:row_end]
        req_id_per_token = attn_metadata.req_id_per_token[row_start:row_end]

        if self.kv_cache_dtype == "fp8_ds_mla":
            topk_indices_global, topk_length = triton_convert_req_index_to_global_index(
                req_id_per_token,
                attn_metadata.block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                return_valid_counts=True,
            )
            num_decode_tokens = min(
                max(attn_metadata.num_decode_tokens - row_start, 0), q.shape[0]
            )
            return self._forward_fp8_kv(
                q,
                kv_c_and_k_pe_cache,
                topk_indices_global,
                topk_length,
                num_decode_tokens,
            )
        if self.kv_cache_dtype in _RAW_FP8_KV_CACHE_DTYPES:
            return self._forward_fp8_raw_kv(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                req_id_per_token,
                attn_metadata,
                row_start,
            )

        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        topk_indices_global, topk_length = triton_convert_req_index_to_global_index(
            req_id_per_token,
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            return_valid_counts=True,
        )
        output = xpu_ops.sparse_mla_prefill(
            q=q,
            kv=kv_rows.view(-1, 1, kv_rows.shape[-1]),
            indices=topk_indices_global.view(q.shape[0], 1, -1),
            sm_scale=self.scale,
            d_v=self.kv_lora_rank,
            topk_length=topk_length,
        )
        return output[:, : q.shape[1], :]
