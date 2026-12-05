# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-Performance Triton-only Attention layer."""

from dataclasses import replace
from typing import Any, ClassVar, Final

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    compute_mm_prefix_range_tensor,
    get_num_attention_heads_from_layers,
    set_triton_ptr_range,
)
from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    unified_attention,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)


# constants
MIN_LAUNCH_GRID_SIZE_2D = 128  # Minimum launch grid size of 2D kernel
NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments


def _max_seqs_64_segments(num_heads_kv: int) -> int:
    """Largest batch whose decode uses 64 softmax segments instead of 16."""
    # On SM120, batches whose 16-segment decode grid under-fills the SMs use
    # 64. This counts requests, not Q blocks, on purpose: for 1..11 verify
    # requests (K=3/5, 8 q / 1 KV head, 2k-128k context) 64 segments were
    # faster or within 6% at 2k, and 1.1-3.6x faster from 8k up.
    if current_platform.is_cuda() and current_platform.is_device_capability((12, 0)):
        programs = current_platform.num_compute_units()
    elif current_platform.is_rocm():
        from vllm.platforms.rocm import get_cdna_version

        # 64 segments stay faster until the 16-segment grid has about two
        # programs per CU (measured on MI325X, 304 CUs).
        if get_cdna_version() != 3:
            return 0
        programs = 2 * current_platform.num_compute_units()
    else:
        return 0
    return (programs - 1) // (NUM_PAR_SOFTMAX_SEGMENTS * num_heads_kv)


class TritonAttentionBackend(AttentionBackend):
    @classmethod
    def customize_spec(cls, spec: "AttentionSpec") -> "AttentionSpec":
        """Per-token-head modes pack inline fp32 scales after each head's
        data, so the content is (data + one scale) per K/V side."""
        mode = spec.kv_quant_mode
        if spec.state_content_bytes is not None or not mode.is_per_token_head:
            return spec
        hs_k, hs_v = spec.head_size, spec.head_size_v
        if mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            hs_k, hs_v = hs_k // 2, hs_v // 2
        scale_bytes = get_dtype_size(torch.float32)
        content = (hs_k + hs_v) * get_dtype_size(spec.dtype) + 2 * scale_bytes
        return replace(spec, state_content_bytes=content)

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
        "int4_per_token_head",
        "int8_per_token_head",
        "fp8_per_token_head",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"

    @classmethod
    def supports_rswa(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["TritonAttentionImpl"]:
        return TritonAttentionImpl

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """TritonAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        model_config = vllm_config.model_config
        compilation_config = vllm_config.compilation_config
        num_heads_kv = kv_cache_spec.num_kv_heads
        # Compatible with models with non-uniform per-layer head counts.
        self.num_heads_q: Final = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or model_config.get_num_attention_heads(vllm_config.parallel_config)

        # The 2D kernel's launch grid is (num_q_blocks, num_heads_kv), and
        # num_q_blocks is at least the number of sequences. Smaller batches than
        # this threshold cannot reach the minimum grid size and use the 3D
        # kernel instead.
        seq_threshold_3D = MIN_LAUNCH_GRID_SIZE_2D // num_heads_kv
        if compilation_config.cudagraph_mode in (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL,
        ):
            capture_sizes = compilation_config.cudagraph_capture_sizes
            assert capture_sizes, "CUDA Graphs enabled but no capture sizes specified."
            # Snap to the closest capture size so that each captured graph
            # covers the correct execution path.
            seq_threshold_3D = min(
                capture_sizes, key=lambda x: abs(x - seq_threshold_3D)
            )
        self.seq_threshold_3D: Final = seq_threshold_3D

        self.max_seqs_64_segments: Final = _max_seqs_64_segments(num_heads_kv)
        max_query_len_3d = 1
        speculative_config = vllm_config.speculative_config
        # The INT4 launcher runs multi-query batches in 2D only.
        if (
            speculative_config is not None
            and kv_cache_spec.kv_quant_mode != KVQuantMode.INT4_PER_TOKEN_HEAD
        ):
            num_speculative_tokens = speculative_config.num_speculative_tokens or 0
            query_len = 1 + num_speculative_tokens * (
                2 if speculative_config.speculator_config.parallel_drafting else 1
            )
            max_query_len_3d = min(query_len, MAX_3D_QUERY_LEN)
        # Scratch is indexed by query token, including verification tokens.
        max_num_seqs_3d = min(
            self.seq_threshold_3D, vllm_config.scheduler_config.max_num_seqs
        )
        max_num_tokens_3d = max_num_seqs_3d * max_query_len_3d
        num_segments = NUM_PAR_SOFTMAX_SEGMENTS
        if self.max_seqs_64_segments > 0:
            num_segments = 64
            # prepare() reuses this scratch at 16 segments with proportionally
            # more rows.
            max_num_tokens_3d = max(
                min(self.max_seqs_64_segments, max_num_seqs_3d) * max_query_len_3d,
                cdiv(max_num_tokens_3d, num_segments // NUM_PAR_SOFTMAX_SEGMENTS),
            )
        scratch_shape = (max_num_tokens_3d, self.num_heads_q, num_segments)
        self._softmax_segm_output_buf: Final = torch.empty(
            (*scratch_shape, next_power_of_2(self._softmax_segm_head_size())),
            dtype=torch.float32,
            device=device,
        )
        self._softmax_segm_max_buf: Final = torch.empty(
            scratch_shape, dtype=torch.float32, device=device
        )
        self._softmax_segm_expsum_buf: Final = torch.empty(
            scratch_shape, dtype=torch.float32, device=device
        )

        self.rswa_window: Final = model_config.rswa_window
        self._rswa_prefix_lens_buf: Final = (
            torch.empty(
                vllm_config.scheduler_config.max_num_seqs,
                dtype=torch.int32,
                device=device,
            )
            if self.rswa_window is not None
            else None
        )

    def _softmax_segm_head_size(self) -> int:
        """The head size of the split-K partial outputs."""
        spec = self.kv_cache_spec
        assert isinstance(spec, AttentionSpec)
        return spec.head_size

    def get_cudagraph_support(self) -> AttentionCGSupport:
        return AttentionCGSupport.ALWAYS

    @property
    def supports_draft_decode_update(self) -> bool:
        # The update is a no-op: the step state references the persistent input
        # buffers directly, except R-SWA's prefix lengths, restaged by prepare().
        return self.rswa_window is None

    def update_draft_decode(self) -> None:
        pass

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        cm = common_attn_metadata
        num_reqs = cm.num_reqs
        self.num_actual_tokens = cm.num_actual_tokens
        self.max_query_len = cm.max_query_len
        self.query_start_loc = cm.query_start_loc
        self.max_seq_len = cm.max_seq_len
        self.seq_lens = cm.seq_lens
        self.block_table = cm.block_table_tensor
        self.slot_mapping = cm.slot_mapping
        self.causal = cm.causal

        output = self._softmax_segm_output_buf
        segm_max = self._softmax_segm_max_buf
        expsum = self._softmax_segm_expsum_buf
        if self.max_seqs_64_segments > 0 and (
            self.max_seqs_64_segments < cm.seq_lens.shape[0]
            or segm_max.shape[0] < self.num_actual_tokens
        ):
            # The 16-segment grid fills the SMs, or the 64-segment rows cannot
            # hold every query token: same scratch, 16-segment layout.
            segments = NUM_PAR_SOFTMAX_SEGMENTS
            output = output.view(-1, self.num_heads_q, segments, output.shape[-1])
            segm_max = segm_max.view(-1, self.num_heads_q, segments)
            expsum = expsum.view(-1, self.num_heads_q, segments)
        self.num_par_softmax_segments = segm_max.shape[2]
        self.softmax_segm_output = output
        self.softmax_segm_max = segm_max
        self.softmax_segm_expsum = expsum

        self.mm_prefix_range = cm.mm_req_doc_ranges
        self.mm_prefix_range_tensor = compute_mm_prefix_range_tensor(
            cm.mm_req_doc_ranges, num_reqs, cm.seq_lens.device
        )

        self.rswa_prefix_lens = None
        if self._rswa_prefix_lens_buf is not None and cm.rswa_prefix_lens is not None:
            prefix_lens = cm.rswa_prefix_lens.to(
                device=self.device, dtype=torch.int32, non_blocking=True
            )
            self.rswa_prefix_lens = self._rswa_prefix_lens_buf[:num_reqs]
            self.rswa_prefix_lens.copy_(prefix_lens[:num_reqs])

        if for_cudagraph_capture:
            # Capturing with seq_lens at max_model_len is extremely slow.
            self.seq_lens.fill_(1)

    def forward(
        self,
        layer: torch.nn.Module,
        impl: "TritonAttentionImpl",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> None:
        # NOTE(woosuk): With piecewise CUDA graphs this runs in eager mode, where
        # even views and slices cost measurable CPU time. Keep the op count low
        # and benchmark any change.
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not yet supported"
                " for TritonAttentionImpl"
            )
        num_actual_tokens = self.num_actual_tokens
        if impl.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            self._forward_encoder(
                impl,
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
            )
            return

        # The KV cache arrives in logical (B, H, N, 2*hs) order. Per-token-head
        # quantized caches are dequantized inline by the unified kernel.
        kv_cache = layer.kv_cache
        if impl._is_per_token_head_quant:
            key_cache, value_cache = impl._pth_key_value_caches(kv_cache)
            k_scale_cache = impl._k_scale_cache
            v_scale_cache = impl._v_scale_cache
            q_descale = k_descale = v_descale = None
        else:
            kv_cache = kv_cache.transpose(1, 2)
            key_cache, value_cache = kv_cache.split(impl.head_size, dim=-1)
            if (
                is_quantized_kv_cache(impl.kv_cache_dtype)
                and key_cache.dtype != impl.fp8_dtype
            ):
                key_cache = key_cache.view(impl.fp8_dtype)
                value_cache = value_cache.view(impl.fp8_dtype)
            if impl._set_kv_ptr_range:
                set_triton_ptr_range(kv_cache, key_cache, value_cache)
            descale_shape = (self.query_start_loc.shape[0] - 1, key_cache.shape[2])
            q_descale = (
                layer._q_scale
                if (
                    impl._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
                    and query.dtype == impl.fp8_dtype
                )
                else None
            )
            k_descale = layer._k_scale.expand(descale_shape)
            v_descale = layer._v_scale.expand(descale_shape)
            k_scale_cache = None
            v_scale_cache = None

        unified_attention(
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
            use_alibi_sqrt=impl.use_alibi_sqrt,
            window_size=impl.sliding_window,
            block_table=self.block_table,
            softcap=impl.logits_soft_cap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=self.seq_threshold_3D,
            num_par_softmax_segments=self.num_par_softmax_segments,
            softmax_segm_output=self.softmax_segm_output,
            softmax_segm_max=self.softmax_segm_max,
            softmax_segm_expsum=self.softmax_segm_expsum,
            sinks=impl.sinks,
            output_scale=output_scale,
            mm_prefix_range=self.mm_prefix_range_tensor,
            rswa_prefix_lens=self.rswa_prefix_lens,
            rswa_window=self.rswa_window if self.rswa_prefix_lens is not None else None,
            kv_quant_mode=impl._kv_quant_mode,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            chunk_lookback=impl.chunk_lookback,
            use_td=impl.use_td,
            mm_prefix_clamp_sliding_window=getattr(
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )

    def _forward_encoder(
        self,
        impl: "TritonAttentionImpl",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Bidirectional attention over the step's Q, K and V, without a KV
        cache."""
        if is_quantized_kv_cache(impl.kv_cache_dtype):
            raise NotImplementedError(
                "quantized KV cache is not supported for encoder attention"
            )
        query_start_loc = self.query_start_loc
        context_attention_fwd(
            q=query,
            k=key,
            v=value,
            o=output,
            b_start_loc=query_start_loc,
            # No KV cache: K/V length is the query length, not seq_lens.
            b_seq_len=query_start_loc[1:] - query_start_loc[:-1],
            max_input_len=self.max_query_len,
            is_causal=False,
            softmax_scale=impl.scale,
            sliding_window_q=impl.sliding_window[0],
            sliding_window_k=impl.sliding_window[1],
            sinks=impl.sinks,
        )


class TritonAttentionImpl(AttentionImpl):
    # Per-token-head quant: scale views carved from inline head padding.
    _k_scale_cache: torch.Tensor | None = None
    _v_scale_cache: torch.Tensor | None = None

    def _ensure_scale_caches(self, kv_cache: torch.Tensor) -> None:
        """Extract per-head scale views from the padded content dimension.

        The KV cache is packed as logical shape
        `(num_blocks, nkv, block_size, 2 * (hs + pad))` where
        `pad = sizeof(float32) / sizeof(cache_dtype)`.  The content dim holds
        `[K(hs) | K_scale(pad) | V(hs) | V_scale(pad)]` per (head, slot); the
        last `pad` elements of each half hold one float32 scale.  We create
        strided float32 views over those bytes.  `kv_cache` must be the
        packed logical tensor (call before any transpose), but may have HND or
        NHD physical strides.

        Scale shape: `(num_blocks, block_size, num_kv_heads)`
        """
        if self._k_scale_cache is not None:
            return
        from vllm.utils.torch_utils import get_dtype_size

        num_blocks, nkv, block_size, content = kv_cache.shape
        dtype_sz = kv_cache.element_size()
        scale_pad = get_dtype_size(torch.float32) // dtype_sz  # e.g. 4
        padded_hs = content // 2
        hs = padded_hs - scale_pad

        raw = kv_cache.untyped_storage()
        base_f32 = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(
            raw
        )

        def to_f32_units(elements: int) -> int:
            nbytes = elements * dtype_sz
            assert nbytes % 4 == 0
            return nbytes // 4

        # Actual strides (in float32 units) from the tensor. The logical cache
        # may be physically NHD, so do not assume C-contiguous HND layout.
        strides = kv_cache.stride()
        block_f32 = to_f32_units(strides[0])
        head_f32 = to_f32_units(strides[1])
        slot_f32 = to_f32_units(strides[2])
        # Scale sits at byte offset hs within each (K, then V) content half.
        base_off_f32 = to_f32_units(kv_cache.storage_offset())
        k_scale_off_f32 = base_off_f32 + to_f32_units(hs)
        v_scale_off_f32 = base_off_f32 + to_f32_units(padded_hs + hs)

        # Not initialized: each scale is written with its token before any
        # unmasked read, and an extensible KV cache backs only a prefix of
        # num_blocks during warmup.
        # K scales (first content half)
        self._k_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=k_scale_off_f32,
        )

        # V scales (second content half)
        self._v_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=v_scale_off_f32,
        )
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, self._k_scale_cache, self._v_scale_cache)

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
        use_alibi_sqrt: bool = False,
        chunk_lookback: int = -1,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if current_platform.is_cuda():
            cap = current_platform.get_device_capability()
            cap_str = cap.as_version_str() if cap is not None else "unknown"
            dev = current_platform.get_device_name()
            if self.kv_cache_dtype.startswith("fp8") and not (
                current_platform.has_device_capability(89)
            ):
                suggested = (
                    "float16" if (cap is None or cap.to_int() < 80) else "bfloat16"
                )
                raise ValueError(
                    f"FP8 KV cache is not supported by the Triton attention backend "
                    f"on {dev} (compute capability {cap_str}); native FP8 (fp8e4nv) "
                    f"requires SM89+. Re-run with --kv-cache-dtype {suggested}."
                )
            if self.kv_cache_dtype == "bfloat16" and not (
                current_platform.has_device_capability(80)
            ):
                raise ValueError(
                    f"bfloat16 KV cache is not supported on {dev} (compute capability "
                    f"{cap_str}); bfloat16 requires SM80+. Re-run with "
                    f"--kv-cache-dtype float16."
                )
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.fp8_dtype = current_platform.fp8_dtype()

        self.sinks = sinks
        if sinks is not None:
            assert sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                f"heads in the layer. Sinks shape: {sinks.shape}, "
                f"num_heads: {num_heads}."
            )
        self.use_alibi_sqrt = use_alibi_sqrt
        self.chunk_lookback = chunk_lookback
        self.supports_quant_query_input = current_platform.is_cuda()
        if current_platform.is_rocm():
            # Enable GPUs with fp8 MMA support
            from vllm.platforms.rocm import on_gfx11, on_gfx90a

            self.supports_quant_query_input = not (on_gfx90a() or on_gfx11())

        self._kv_quant_mode = get_kv_quant_mode(kv_cache_dtype)
        self._is_per_token_head_quant = self._kv_quant_mode.is_per_token_head
        if self._kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            from vllm.v1.attention.ops.int4_per_token_head import init_rht_signs

            init_rht_signs(
                head_size,
                torch.device(
                    current_platform.device_type,
                    torch.accelerator.current_device_index(),
                ),
            )

        # Enable tensor descriptors for Q/K/V load/store on platforms that
        # benefit from HW 2D block reads (Intel XPU).  The dead branch
        # is eliminated at Triton compile time, so other platforms see
        # zero cost when TD is off.
        #
        # ``VLLM_TRITON_USE_TD``:
        #   - unset or ``1``: on for XPU, off elsewhere,
        #   - ``0``: force TD off regardless of platform (useful for A/B).
        td_override = envs.VLLM_TRITON_USE_TD
        if td_override is None:
            self.use_td = current_platform.is_xpu()
        else:
            self.use_td = td_override and current_platform.is_xpu()
            if td_override and not self.use_td:
                logger.warning_once(
                    "VLLM_TRITON_USE_TD=1 is ignored by TRITON_ATTN: its "
                    "tensor-descriptor path is XPU-only."
                )
        self._set_kv_ptr_range = current_platform.is_rocm()

    def _pth_key_value_caches(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token-head K/V cache views (ensures scale caches; FP8 retyped)."""
        self._ensure_scale_caches(kv_cache)
        padded_hs = kv_cache.shape[-1] // 2
        key_cache, value_cache = kv_cache.transpose(1, 2).split(padded_hs, dim=-1)
        if self._kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        return key_cache, value_cache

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
        # Reshape the input keys and values and store them in the cache.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            triton_reshape_and_cache_flash_per_token_head_quant(
                key,
                value,
                key_cache,
                value_cache,
                k_scale_cache,
                v_scale_cache,
                slot_mapping,
                kv_quant_mode=self._kv_quant_mode,
            )
            return
        # For decoder and cross-attention, use KV cache as before.
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if is_quantized_kv_cache(self.kv_cache_dtype):
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        triton_reshape_and_cache_flash(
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
        if self._is_per_token_head_quant:
            return False
        return rocm_aiter_ops.is_enabled()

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
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        flash_layout = True

        is_fp8_kv_cache = is_quantized_kv_cache(self.kv_cache_dtype)
        if is_fp8_kv_cache:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)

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
