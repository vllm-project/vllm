# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with PagedAttention and Triton prefix prefill."""

from typing import ClassVar

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import IS_AITER_FOUND, rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.platforms.rocm import on_gfx1250
from vllm.v1.attention.backend import (
    AttentionLayer,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.rocm_attn import (
    RocmAttentionBackend,
    RocmAttentionImpl,
    RocmAttentionMetadata,
    RocmAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import set_triton_ptr_range
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)


def _kv_connector_enabled() -> bool:
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return False
    kv_transfer_config = vllm_config.kv_transfer_config
    return kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance


class RocmAiterUnifiedAttentionMetadataBuilder(RocmAttentionMetadataBuilder):
    # Step-dependent fields reference persistent input buffers directly.
    supports_draft_decode_metadata_update = True

    def update_draft_decode_metadata(self, _metadata: RocmAttentionMetadata) -> None:
        pass

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> RocmAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        # Avoid capturing the real maximum sequence length while preserving
        # query_start_loc, which unified attention consumes during replay.
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata


class RocmAiterUnifiedAttentionBackend(RocmAttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 64

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        # The cache is split with `split(head_size)` over a 2*head_size page, so
        # V can be narrower than K but not wider.
        return head_size_v <= head_size

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        # Not implemented
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return False

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True

    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "ROCM_AITER_UNIFIED_ATTN"

    @staticmethod
    def get_impl_cls() -> type["RocmAiterUnifiedAttentionImpl"]:
        return RocmAiterUnifiedAttentionImpl

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Keep K and V packed in the content dim, unlike the native HIP
        kernels the base class targets."""
        # block_size == 1 is the per-token page-size probe (see
        # Platform.get_page_size_bytes); real blocks must be gatherable in
        # 16-token units by the ROCm kernel.
        if spec.block_size != 1 and spec.block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return spec

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # K and V come out of the content dim as transposed views rather than
        # copies, so the head dim may sit on either side of the block dim, but
        # the layer must stay outermost.
        if _kv_connector_enabled():
            # Connectors like MoRI assume contiguous blocks
            return (KVCacheLayout.LBHNC,)
        return (KVCacheLayout.LBHNC, KVCacheLayout.LHBNC)

    @staticmethod
    def get_builder_cls() -> type["RocmAiterUnifiedAttentionMetadataBuilder"]:
        return RocmAiterUnifiedAttentionMetadataBuilder

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """RocmAiterUnifiedAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )


class RocmAiterUnifiedAttentionImpl(RocmAttentionImpl):
    def fused_output_quant_supported(self, quant_key: QuantKey):
        return quant_key == kFp8StaticTensorSym

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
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
            sinks,
        )
        logger.info_once(
            "Using aiter unified attention for RocmAiterUnifiedAttentionImpl"
        )
        from aiter.ops.triton.unified_attention import unified_attention

        from vllm.platforms.rocm import on_gfx11

        self.unified_attention = unified_attention
        # RDNA3 has no low precision MMA, preserve query precision
        self.supports_quant_query_input = not on_gfx11()

        # Layout flag: must mirror get_kv_cache_shape, which is attn_type
        # agnostic because the allocation is shared across layers.
        self._shuffle_kv_layout = (
            rocm_aiter_ops.is_shuffle_kv_cache_enabled() and on_gfx1250()
        )
        # Kernel flag: the shuffled reader/writer is causal decoder only.
        self._use_shuffle_kv = (
            self._shuffle_kv_layout and self.attn_type != AttentionType.ENCODER_DECODER
        )

    def _split_kv_cache(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._shuffle_kv_layout:
            # (2, B, N, H, hs) -> ((B, N, H, hs), (B, N, H, hs))
            return kv_cache.unbind(0)
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        return kv_cache.transpose(1, 2).split(self.head_size, dim=-1)

    def _shuffle_kv_views(
        self, key_cache: torch.Tensor, value_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nb, bs, nkv, hd = key_cache.shape
        x = 16 // key_cache.element_size()
        kc = key_cache.reshape(nb, nkv, hd // x, bs, x)
        vc = value_cache.reshape(nb, nkv, bs // x, hd, x)
        return kc, vc

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: RocmAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with FlashAttention.

        Args:
            layer: The attention layer, providing the q/k/v quantization scales.
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, 2, block_size, num_kv_heads, head_size]
            attn_metadata: Metadata for attention.
            output: Tensor that the attention result is written into.
            output_scale: Scale for fused output quantization.
            output_block_scale: Block scale for fused output quantization;
                not supported by this backend.

        Returns:
            shape = [num_tokens, num_heads * head_size]

        """
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not yet supported"
                " for RocmAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        key_cache, value_cache = self._split_kv_cache(kv_cache)

        softmax_scale = self.scale
        if is_quantized_kv_cache(self.kv_cache_dtype):
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)

        if self._use_shuffle_kv:
            key_cache, value_cache = self._shuffle_kv_views(key_cache, value_cache)

        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len
        block_table = attn_metadata.block_table

        if attn_metadata.causal and self._run_cascade_decode(
            layer, query, output, key_cache, value_cache, attn_metadata
        ):
            return output

        if attn_metadata.causal:
            self.unified_attention(
                q=query[:num_actual_tokens],
                k=key_cache,
                v=value_cache,
                out=output[:num_actual_tokens],
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=True,
                alibi_slopes=self.alibi_slopes,
                window_size=self.sliding_window,
                block_table=block_table,
                softcap=self.logits_soft_cap,
                q_descale=layer._q_scale if query.dtype == self.fp8_dtype else None,
                k_descale=layer._k_scale,
                v_descale=layer._v_scale,
                sinks=self.sinks,
                output_scale=output_scale,
                shuffled_kv_cache=self._use_shuffle_kv,
            )
        else:
            # The aiter kernel is causal-only. Non-causal cross-attention
            # (ENCODER_DECODER, e.g. Whisper) falls back to the vLLM Triton
            # unified kernel, which shares this layout and honors the flag.
            from vllm.v1.attention.ops.triton_unified_attention import (
                unified_attention as triton_unified_attention,
            )

            set_triton_ptr_range(kv_cache, key_cache, value_cache)
            descale_shape = (cu_seqlens_q.shape[0] - 1, key_cache.shape[2])
            triton_unified_attention(
                q=query[:num_actual_tokens],
                k=key_cache,
                v=value_cache,
                out=output[:num_actual_tokens],
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=attn_metadata.causal,
                alibi_slopes=self.alibi_slopes,
                window_size=self.sliding_window,
                block_table=block_table,
                softcap=self.logits_soft_cap,
                q_descale=layer._q_scale if query.dtype == self.fp8_dtype else None,
                k_descale=layer._k_scale.expand(descale_shape),
                v_descale=layer._v_scale.expand(descale_shape),
                sinks=self.sinks,
                output_scale=output_scale,
            )

        return output

    def _run_cascade_decode(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        output: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attn_metadata: RocmAttentionMetadata,
    ) -> bool:
        """Cascade (shared-prefix) decode attention for decode rows.

        Returns True when the cascade op handled the step's decode
        attention: pure-decode steps entirely, and the decode rows of
        mixed steps when VLLM_ROCM_CASCADE_MIXED is set (chunk rows then
        still go through the unified kernel, below). Everything it runs
        is device-side and buffer-owned, so pure-decode steps stay
        CUDA-graph safe.
        """
        from vllm.v1.attention.ops import rocm_cascade_decode as cascade

        m = attn_metadata
        num_tokens = m.num_actual_tokens
        pure = m.max_query_len == 1
        if pure:
            if not cascade.eligible(self, m, mixed=False):
                return False
        else:
            if not cascade.eligible(self, m, mixed=True):
                return False
            if torch.cuda.is_current_stream_capturing():
                # Map-building uses dynamic-shape torch ops; skip mixed
                # steps while capturing.
                return False
        device = output.device
        st = cascade._state_for(
            (id(self),),
            device,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            m.block_table.shape[1],
            max(m.block_table.shape[0], m.seq_lens.shape[0]),
        )
        k_cache = key_cache
        v_cache = value_cache
        if pure:
            st.run(
                output[:num_tokens],
                query[:num_tokens],
                key_cache,
                value_cache,
                m.seq_lens[:num_tokens],
                m.block_table,
                self.scale,
                self.sinks,
            )
            return True
        dec_req, dec_q_map, chk_req, chk_tok, chk_cu, chk_len_k = (
            cascade.decode_rows_maps(m.query_start_loc, m.seq_lens, m.num_actual_tokens)
        )
        if dec_req.numel() == 0:
            return False
        dec_tables = m.block_table.index_select(0, dec_req.long())
        dec_lens = m.seq_lens.index_select(0, dec_req.long())
        st.fill(st.ws, st.pl, dec_tables, dec_lens, q_map_of_req=dec_q_map)
        st.pa_decode_cascade(
            output[:num_tokens],
            query[:num_tokens],
            key_cache,
            value_cache,
            dec_lens,
            dec_tables,
            self.scale,
            sinks=self.sinks,
            workspace=st.ws,
        )
        if chk_req.numel() == 0:
            return True
        # Chunk rows keep the unified kernel, on their token subset.
        chk_q = query.index_select(0, chk_tok.long())
        chk_out = st.chunk_out(chk_q.shape[0], chk_q.shape, chk_q.dtype, chk_q.device)
        self.unified_attention(
            q=chk_q,
            k=k_cache,
            v=v_cache,
            out=chk_out,
            cu_seqlens_q=chk_cu,
            max_seqlen_q=m.max_query_len,
            seqused_k=chk_len_k,
            max_seqlen_k=m.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            block_table=m.block_table.index_select(0, chk_req.long()),
            softcap=self.logits_soft_cap,
            q_descale=None,
            k_descale=layer._k_scale,
            v_descale=layer._v_scale,
            sinks=self.sinks,
            output_scale=None,
            shuffled_kv_cache=self._use_shuffle_kv,
        )
        output[:num_tokens].index_copy_(0, chk_tok.long(), chk_out)
        return True

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return
        key_cache, value_cache = self._split_kv_cache(kv_cache)

        if self._use_shuffle_kv:
            from vllm.v1.attention.backends.rocm_aiter_fa import (
                reshape_and_cache_shuffle_triton,
            )

            if get_kv_quant_mode(self.kv_cache_dtype) == KVQuantMode.FP8_PER_TENSOR:
                key_cache = key_cache.view(self.fp8_dtype)
                value_cache = value_cache.view(self.fp8_dtype)
            _dummy = torch.empty(1, dtype=torch.float32, device=key.device)
            reshape_and_cache_shuffle_triton(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                _dummy,
                _dummy,
            )
            return

        # Reshape the input keys and values and store them in the cache.
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def fused_rope_kvcache_supported(self):
        return rocm_aiter_ops.is_enabled()

    def fused_qk_norm_rope_kvcache_supported(self):
        return rocm_aiter_ops.is_enabled()

    def fused_qk_norm_mrope_kvcache_supported(self) -> bool:
        return IS_AITER_FOUND

    def fused_v_norm_kvcache_supported(self) -> bool:
        # Decoder attention reads V only from the cache, never the V argument.
        return self.attn_type == AttentionType.DECODER

    def set_interleaved_v_cache(self):
        # No-op override of RocmAttentionImpl: this backend
        # decodes with the AITER triton unified-attention kernel
        pass

    def do_qk_norm_rope_kvcache_update(
        self,
        layer: AttentionLayer,
        qkv: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        positions: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        rms_norm_eps: float,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
        q_out_fp8: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        v_norm: bool = False,
    ):
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        rocm_aiter_ops.do_qk_norm_rope_kvcache_update(
            qkv=qkv,
            q_weight=q_weight,
            k_weight=k_weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            num_heads_q=self.num_heads,
            num_heads_k=self.num_kv_heads,
            head_dim=self.head_size,
            is_neox=is_neox,
            rms_norm_eps=rms_norm_eps,
            q_out=q_out,
            k_out=k_out,
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=layer_slot_mapping,
            k_scale=layer._k_scale_cpu,
            v_scale=layer._v_scale_cpu,
            kv_cache_dtype=self.kv_cache_dtype,
            use_shuffle_layout=self._use_shuffle_kv,
            return_kv=False,
            q_out_fp8=q_out_fp8,
            q_scale=q_scale,
            v_norm=v_norm,
        )

    def do_qk_norm_mrope_kvcache_update(
        self,
        layer: AttentionLayer,
        qkv: torch.Tensor,
        q_out: torch.Tensor,
        positions: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        rms_norm_eps: float,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        mrope_section: tuple[int, int, int],
        is_interleaved: bool,
        rotary_dim: int,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
    ):
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        rocm_aiter_ops.do_qk_norm_mrope_kvcache_update(
            qkv=qkv,
            q_weight=q_weight,
            k_weight=k_weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            num_heads_q=self.num_heads,
            num_heads_k=self.num_kv_heads,
            head_dim=self.head_size,
            is_neox=is_neox,
            mrope_section=list(mrope_section),
            is_interleaved=is_interleaved,
            rms_norm_eps=rms_norm_eps,
            q_out=q_out,
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=layer_slot_mapping,
            k_scale=layer._k_scale_cpu,
            v_scale=layer._v_scale_cpu,
            kv_cache_dtype=self.kv_cache_dtype,
            rotary_dim=rotary_dim,
        )

    def do_rope_and_kv_cache_update(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
        query_out: torch.Tensor | None = None,
        key_out: torch.Tensor | None = None,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            if query_out is not None and key_out is not None:
                query_out.copy_(query)
                key_out.copy_(key)
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return
        key_cache, value_cache = self._split_kv_cache(kv_cache)

        is_fp8_kv_cache = is_quantized_kv_cache(self.kv_cache_dtype)
        if is_fp8_kv_cache:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)

        if self._use_shuffle_kv:
            key_cache, value_cache = self._shuffle_kv_views(key_cache, value_cache)
        flash_layout = not self._use_shuffle_kv

        rocm_aiter_ops.triton_rope_and_cache(
            query,
            key,
            value,
            positions,
            cos_sin_cache,
            is_neox,
            key_cache,
            value_cache,
            layer_slot_mapping,
            layer._k_scale,
            layer._v_scale,
            flash_layout,
            is_fp8_kv_cache,
            query_out=query_out,
            key_out=key_out,
        )
