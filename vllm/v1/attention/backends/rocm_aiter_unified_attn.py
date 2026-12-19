# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with PagedAttention and Triton prefix prefill."""

import os
from dataclasses import dataclass, fields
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

# In a mixed decode+prefill batch, sequences with query_len <= this threshold
# are split into their own attention call so they stay on the decode/verify
# kernel instead of falling into the prefill path.
_MIXED_DECODE_MAX_Q_LEN = int(
    os.environ.get("VLLM_ROCM_AITER_MIXED_DECODE_MAX_Q_LEN", "16")
)


@dataclass
class RocmAiterUnifiedAttentionMetadata(RocmAttentionMetadata):
    # Split mixed decode+prefill batches (leading decode rows <= 16 q_len,
    # followed by prefill rows > 16 q_len) into two causal attention calls.
    mixed_decode_num_reqs: int = 0
    mixed_decode_num_tokens: int = 0
    mixed_decode_max_q_len: int = 0
    mixed_decode_max_seq_len: int = 0
    mixed_prefill_cu_seqlens_q: torch.Tensor | None = None
    mixed_prefill_max_seq_len: int = 0
    # Cached per-step length-balanced workgroup maps shared across global
    # full-attention layers using FlyDSL gqa_verify_hd128, keyed by
    # (is_capturing, max_seqlen_q, num_kv_heads, num_seqs).
    verify_hd128_maps: (
        dict[tuple[bool, int, int, int], tuple[int, int, torch.Tensor, torch.Tensor]]
        | None
    ) = None


def _kv_connector_enabled() -> bool:
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return False
    kv_transfer_config = vllm_config.kv_transfer_config
    return kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance


class RocmAiterUnifiedAttentionMetadataBuilder(RocmAttentionMetadataBuilder):
    # Step-dependent fields reference persistent input buffers directly.
    supports_draft_decode_metadata_update = True
    _in_cudagraph_capture: bool = False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        spec_config = vllm_config.speculative_config
        self._adaptive_verification = bool(
            spec_config is not None and spec_config.enable_adaptive_verification
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> RocmAiterUnifiedAttentionMetadata:
        base = super().build(common_prefix_len, common_attn_metadata, fast_build)
        metadata = RocmAiterUnifiedAttentionMetadata(
            **{f.name: getattr(base, f.name) for f in fields(RocmAttentionMetadata)}
        )
        if (
            not self._in_cudagraph_capture
            and not fast_build
            and not self._adaptive_verification
            and _MIXED_DECODE_MAX_Q_LEN > 0
            and base.max_query_len > _MIXED_DECODE_MAX_Q_LEN
        ):
            num_reqs = common_attn_metadata.num_reqs
            starts = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
            q_lens = starts.diff()
            num_dec = 0
            while (
                num_dec < num_reqs and int(q_lens[num_dec]) <= _MIXED_DECODE_MAX_Q_LEN
            ):
                num_dec += 1
            if 0 < num_dec < num_reqs:
                dec_toks = int(starts[num_dec])
                metadata.mixed_decode_num_reqs = num_dec
                metadata.mixed_decode_num_tokens = dec_toks
                metadata.mixed_decode_max_q_len = int(q_lens[:num_dec].max())
                metadata.mixed_prefill_cu_seqlens_q = (
                    base.query_start_loc[num_dec : num_reqs + 1] - dec_toks
                )
                sl_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
                if sl_cpu is not None:
                    sl_req = sl_cpu[:num_reqs]
                    metadata.mixed_decode_max_seq_len = int(sl_req[:num_dec].max())
                    metadata.mixed_prefill_max_seq_len = int(sl_req[num_dec:].max())
                else:
                    metadata.mixed_decode_max_seq_len = base.max_seq_len
                    metadata.mixed_prefill_max_seq_len = base.max_seq_len
        return metadata

    def update_draft_decode_metadata(self, _metadata: RocmAttentionMetadata) -> None:
        if isinstance(_metadata, RocmAiterUnifiedAttentionMetadata):
            _metadata.verify_hd128_maps = None

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> RocmAiterUnifiedAttentionMetadata:
        prev = self._in_cudagraph_capture
        self._in_cudagraph_capture = True
        try:
            attn_metadata = self.build(0, common_attn_metadata)
        finally:
            self._in_cudagraph_capture = prev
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
        vllm_config = get_current_vllm_config_or_none()
        disable_q_quant = (
            vllm_config is not None
            and vllm_config.attention_config.disable_flashinfer_q_quantization
        )
        # RDNA3 has no low precision MMA; also honor explicit BF16-Q config.
        self.supports_quant_query_input = not on_gfx11() and not disable_q_quant

        # Layout flag: must mirror get_kv_cache_shape, which is attn_type
        # agnostic because the allocation is shared across layers.
        self._shuffle_kv_layout = (
            rocm_aiter_ops.is_shuffle_kv_cache_enabled() and on_gfx1250()
        )
        # Kernel flag: the shuffled reader/writer is causal decoder only.
        self._use_shuffle_kv = (
            self._shuffle_kv_layout and self.attn_type != AttentionType.ENCODER_DECODER
        )
        from vllm.v1.attention.ops.flydsl_kernels import gqa_verify_hd128

        self._use_gqa_verify_hd128 = (
            not self._use_shuffle_kv
            and self.attn_type == AttentionType.DECODER
            and gqa_verify_hd128.supports_layer(
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                sliding_window=self.sliding_window,
                alibi_slopes=self.alibi_slopes,
                sinks=self.sinks,
                logits_soft_cap=self.logits_soft_cap,
                kv_cache_dtype=kv_cache_dtype,
            )
        )

    def _causal_attention(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        block_table: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        attn_metadata: RocmAttentionMetadata | None = None,
    ) -> None:
        if (
            self._use_gqa_verify_hd128
            and output_scale is None
            and 1 <= max_seqlen_q <= 9
            and query.shape[0] > 0
            and layer._k_scale is not None
            and layer._v_scale is not None
        ):
            from vllm.v1.attention.ops.flydsl_kernels.gqa_verify_hd128 import (
                fast_verify_hd128,
            )

            capturing = torch.cuda.is_current_stream_capturing()
            map_key = (
                capturing,
                int(max_seqlen_q),
                int(key_cache.shape[2]),
                int(seqused_k.shape[0]),
            )
            maps = (
                attn_metadata.verify_hd128_maps
                if isinstance(attn_metadata, RocmAiterUnifiedAttentionMetadata)
                else None
            )
            cached_map = maps.get(map_key) if maps is not None else None
            res = fast_verify_hd128(
                q=query,
                k=key_cache,
                v=value_cache,
                out=output,
                seq_lens=seqused_k,
                block_table=block_table,
                scale=self.scale,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
                query_len=max_seqlen_q,
                cached_map=cached_map,
                cu_seqlens_q=cu_seqlens_q,
            )
            if res is not None:
                logger.info_once(
                    "Using FlyDSL length-balanced gqa_verify_hd128 for "
                    "global FP8-KV verify"
                )
                if (
                    isinstance(attn_metadata, RocmAiterUnifiedAttentionMetadata)
                    and cached_map is None
                ):
                    if attn_metadata.verify_hd128_maps is None:
                        attn_metadata.verify_hd128_maps = {}
                    attn_metadata.verify_hd128_maps[map_key] = res
                return

        self.unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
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

        if attn_metadata.causal:
            if (
                isinstance(attn_metadata, RocmAiterUnifiedAttentionMetadata)
                and attn_metadata.mixed_decode_num_reqs > 0
                and attn_metadata.mixed_prefill_cu_seqlens_q is not None
            ):
                num_dec = attn_metadata.mixed_decode_num_reqs
                dec_toks = attn_metadata.mixed_decode_num_tokens
                pref_cu_q = attn_metadata.mixed_prefill_cu_seqlens_q
                num_reqs = num_dec + pref_cu_q.shape[0] - 1
                self._causal_attention(
                    layer,
                    query[:dec_toks],
                    key_cache,
                    value_cache,
                    output[:dec_toks],
                    cu_seqlens_q[: num_dec + 1],
                    attn_metadata.mixed_decode_max_q_len,
                    seqused_k[:num_dec],
                    attn_metadata.mixed_decode_max_seq_len,
                    block_table[:num_dec],
                    output_scale,
                    attn_metadata=attn_metadata,
                )
                self._causal_attention(
                    layer,
                    query[dec_toks:num_actual_tokens],
                    key_cache,
                    value_cache,
                    output[dec_toks:num_actual_tokens],
                    pref_cu_q,
                    max_seqlen_q,
                    seqused_k[num_dec:num_reqs],
                    attn_metadata.mixed_prefill_max_seq_len,
                    block_table[num_dec:num_reqs],
                    output_scale,
                )
            else:
                self._causal_attention(
                    layer,
                    query[:num_actual_tokens],
                    key_cache,
                    value_cache,
                    output[:num_actual_tokens],
                    cu_seqlens_q,
                    max_seqlen_q,
                    seqused_k,
                    max_seqlen_k,
                    block_table,
                    output_scale,
                    attn_metadata=attn_metadata,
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
