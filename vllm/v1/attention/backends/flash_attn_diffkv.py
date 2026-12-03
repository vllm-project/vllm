# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with FlashAttention."""

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_supports_kv_cache_dtype,
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_diffkv,
)
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if is_flash_attn_varlen_func_available():
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

from .flash_attn import FlashAttentionBackend, FlashAttentionImpl

logger = init_logger(__name__)


class FlashAttentionDiffKVBackend(FlashAttentionBackend):
    # Default to 128 for this backend
    head_size_v: int = 128

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        return True

    @classmethod
    def set_head_size_v(cls, head_size_v: int) -> None:
        cls.head_size_v = head_size_v

    @classmethod
    def is_supported_on_current_device(
        cls,
        head_size: int,
        head_size_v: int,
        has_sinks: bool,
    ) -> bool:
        """Check whether FA3/4 with this DiffKV config is usable here.

        DiffKV (hdim_qk != hdim_v) requires FA3 or FA4
        """
        if not is_flash_attn_varlen_func_available():
            return False
        try:
            version = get_flash_attn_version(
                requires_alibi=False,
                head_size=head_size,
                head_size_v=head_size_v,
                has_sinks=has_sinks,
            )
        except Exception:
            return False
        return version in (3, 4)

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN_DIFFKV"

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionDiffKVImpl

    def forward(
        self,
        layer: torch.nn.Module,
        impl: "FlashAttentionImpl",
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
        [num_blocks, block_size, num_kv_heads, head_size + head_size_v].
        """
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for FlashAttentionImpl"
            )

        num_actual_tokens = self.num_actual_tokens
        if impl.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            self._forward_encoder(
                impl,
                layer,
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
            )
            return

        key_cache, value_cache = impl.split_kv_cache(layer.kv_cache)
        descale_shape = (self.query_start_loc.shape[0] - 1, impl.num_kv_heads)
        q_descale = layer._q_scale.expand(descale_shape)
        k_descale = layer._k_scale.expand(descale_shape)
        v_descale = layer._v_scale.expand(descale_shape)

        if self.dcp_world_size > 1:
            self._forward_dcp(
                impl,
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                key_cache,
                value_cache,
                output[:num_actual_tokens],
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
            return

        assert impl.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )
        flash_attn_varlen_func(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=self.query_start_loc,
            max_seqlen_q=self.max_query_len,
            seqused_k=self.seq_lens,
            max_seqlen_k=self.max_seq_len,
            softmax_scale=impl.scale,
            causal=self.causal,
            alibi_slopes=impl.alibi_slopes,
            window_size=list(impl.sliding_window),
            block_table=self.block_table,
            softcap=impl.logits_soft_cap,
            scheduler_metadata=self.scheduler_metadata,
            fa_version=impl.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits=self.max_num_splits,
            s_aux=impl.sinks,
        )


class FlashAttentionDiffKVImpl(FlashAttentionImpl):
    vllm_flash_attn_version: int | None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Re-derive the FA version with diff-kv context so that
        # get_flash_attn_version can apply the FA3 -> FA4 upgrade rule
        # for sinks + hdim != hdim_v.
        self.vllm_flash_attn_version = get_flash_attn_version(
            requires_alibi=self.alibi_slopes is not None,
            head_size=self.head_size,
            head_size_v=FlashAttentionDiffKVBackend.head_size_v,
            has_sinks=self.sinks is not None,
        )
        # An explicitly requested backend can bypass automatic selection.
        if is_quantized_kv_cache(
            self.kv_cache_dtype
        ) and not flash_attn_supports_kv_cache_dtype(
            self.kv_cache_dtype,
            requires_alibi=self.alibi_slopes is not None,
            head_size=self.head_size,
            head_size_v=FlashAttentionDiffKVBackend.head_size_v,
            has_sinks=self.sinks is not None,
        ):
            raise NotImplementedError(
                "Unsupported FP8 Diff-KV configuration; use an unquantized KV cache."
            )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return

        # DiffKV packs K and V into a single tensor along the last dim:
        #   kv_cache shape: [num_blocks, block_size, num_kv_heads,
        #                    head_size_k + head_size_v]
        # (B, H, N, C) -> (B, N, H, C) for kernel compatibility.
        triton_reshape_and_cache_flash_diffkv(
            key,
            value,
            kv_cache.transpose(1, 2),
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )
