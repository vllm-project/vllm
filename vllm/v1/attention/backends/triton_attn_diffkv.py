# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton attention backend with different K/V head dimensions (DiffKV).

The KV cache layout is identical to `FlashAttentionDiffKVBackend`: K and V
are packed along the last dim in the logical shape
`[num_blocks, num_kv_heads, block_size, head_size_qk + head_size_v]`.
"""

from typing import ClassVar

import torch

from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_diffkv,
)
from vllm.v1.attention.ops.triton_unified_attention_diffkv import (
    unified_attention_diffkv,
)
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

logger = init_logger(__name__)


class TritonAttentionDiffKVBackend(TritonAttentionBackend):
    # V head dim — set per layer via ``set_head_size_v`` before instantiation.
    head_size_v: int = 128

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        return True

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]

    @classmethod
    def set_head_size_v(cls, head_size_v: int) -> None:
        cls.head_size_v = head_size_v

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN_DIFFKV"

    @staticmethod
    def get_impl_cls() -> type["TritonAttentionDiffKVImpl"]:
        return TritonAttentionDiffKVImpl

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        # DiffKV K head sizes (e.g. 192 for MiMo-V2.5) need to be allowed.
        return head_size >= 32

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        # DiffKV only implements decoder self-attention.  Unlike the parent
        # TritonAttentionBackend (which advertises all types), encoder
        # attention is not supported, so gate it here at backend selection.
        return attn_type == AttentionType.DECODER

    def _softmax_segm_head_size(self) -> int:
        # The accumulator and per-segment partial outputs are V-shaped.
        return TritonAttentionDiffKVBackend.head_size_v

    def forward(
        self,
        layer: torch.nn.Module,
        impl: TritonAttentionImpl,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> None:
        """Run attention for `layer`, whose value head size differs from its
        key head size.

        The KV cache packs K and V along the last dim:
        [num_blocks, num_kv_heads, block_size, head_size_qk + head_size_v].
        """
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not supported for "
                "TritonAttentionDiffKVImpl"
            )

        num_actual_tokens = self.num_actual_tokens
        head_size_qk = impl.head_size
        head_size_v = TritonAttentionDiffKVBackend.head_size_v

        # Triton DiffKV kernels consume (B, N, H, D) cache views.
        kv_cache = layer.kv_cache.transpose(1, 2)
        quantized = is_quantized_kv_cache(impl.kv_cache_dtype)
        if quantized:
            kv_cache = kv_cache.view(impl.fp8_dtype)
        key_cache = kv_cache[..., :head_size_qk]
        value_cache = kv_cache[..., head_size_qk : head_size_qk + head_size_v]

        unified_attention_diffkv(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=self.query_start_loc,
            seqused_k=self.seq_lens,
            softmax_scale=impl.scale,
            q_descale=(
                layer._q_scale if quantized and query.dtype == impl.fp8_dtype else None
            ),
            k_descale=layer._k_scale if quantized else None,
            v_descale=layer._v_scale if quantized else None,
            causal=True,
            alibi_slopes=impl.alibi_slopes,
            use_alibi_sqrt=impl.use_alibi_sqrt,
            window_size=impl.sliding_window,
            block_table=self.block_table,
            softcap=impl.logits_soft_cap,
            sinks=impl.sinks,
            max_seqlen_q=self.max_query_len,
            seq_threshold_3D=self.seq_threshold_3D,
            num_par_softmax_segments=self.num_par_softmax_segments,
            softmax_segm_output=self.softmax_segm_output,
            softmax_segm_max=self.softmax_segm_max,
            softmax_segm_expsum=self.softmax_segm_expsum,
        )


class TritonAttentionDiffKVImpl(TritonAttentionImpl):
    """Triton attention impl for the DiffKV packed KV cache layout."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (
            is_quantized_kv_cache(self.kv_cache_dtype)
            and self.kv_cache_dtype
            not in TritonAttentionDiffKVBackend.supported_kv_cache_dtypes
        ):
            raise NotImplementedError(
                "TritonAttentionDiffKVBackend supports only fp8/fp8_e4m3 quantized "
                f"KV cache (got kv_cache_dtype={self.kv_cache_dtype!r})."
            )
        if self.chunk_lookback > -1:
            raise NotImplementedError(
                "TritonAttentionDiffKVBackend does not support chunked "
                "attention with lookback."
            )

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        # Cache is logical (B, H, N, C); the diffkv reshape kernel expects
        # (B, N, H, C).
        triton_reshape_and_cache_flash_diffkv(
            key,
            value,
            kv_cache.transpose(1, 2),
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def fused_rope_kvcache_supported(self):
        # The fused rope+cache path assumes the standard 2-tensor layout.
        return False
