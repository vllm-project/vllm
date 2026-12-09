# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention backend for Intel XPU, backed by vllm_xpu_kernels.

Batches are ordered decode-first, and a batch holding both decodes and prefills
runs as a decode-only and a prefill-only kernel call: the paged decode kernel
then picks KV splits for the exact decode count, and chunk prefill launches no
work-groups for decode rows.
"""

from typing import Any, ClassVar, Final

import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
    decode_threshold,
)
from vllm.v1.attention.backends.utils import (
    get_dcp_local_seq_lens,
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.dcp import cp_lse_ag_out_rs, dcp_a2a_lse_reduce
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    is_quantized_kv_cache,
)
from vllm.v1.worker.cp_utils import (
    run_split_fa2_dcp_context_attention,
    should_skip_dcp_context_attention,
    should_split_fa2_dcp_context_attention,
    split_dcp_context_queries,
)
from vllm.v1.worker.workspace import current_workspace_manager

if current_platform.is_xpu():
    from vllm._xpu_ops import xpu_ops

    xpu_flash_attn_varlen_func = xpu_ops.flash_attn_varlen_func
else:

    def xpu_flash_attn_varlen_func(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("XPU_ATTN requires an Intel XPU platform.")


# vllm_xpu_kernels implements the FlashAttention 2 interface.
_FA_VERSION = 2


class XpuAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def get_supported_kernel_block_sizes(
        cls, kv_cache_spec: KVCacheSpec | None = None
    ) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return max(default_block_size, 64)

    @staticmethod
    def get_name() -> str:
        return "XPU_ATTN"

    @staticmethod
    def get_impl_cls() -> type["XpuAttentionImpl"]:
        return XpuAttentionImpl

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size % 8 == 0 and head_size <= 256

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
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
        try:
            dcp_world_size = get_dcp_group().world_size
            dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:
            # DCP might not be initialized in testing
            dcp_world_size = 1
            dcp_rank = 0
        self.dcp_world_size: Final = dcp_world_size
        self.dcp_rank: Final = dcp_rank
        self.cp_kv_cache_interleave_size: Final = (
            vllm_config.parallel_config.cp_kv_cache_interleave_size
        )
        self._dcp_context_kv_lens_buf: Final = (
            torch.zeros(
                vllm_config.scheduler_config.max_num_seqs,
                dtype=torch.int32,
                device=device,
            )
            if dcp_world_size > 1
            else None
        )
        # Decodes, including speculative verification rows, come first.
        self.decode_threshold: Final = decode_threshold(
            vllm_config, kv_cache_spec, supports_spec_as_decode=True
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        # The decode/prefill split is chosen on the host every step, so only
        # uniform batches, which always run as one kernel call, are captured in
        # full graphs.
        return AttentionCGSupport.UNIFORM_BATCH

    @property
    def supports_draft_decode_update(self) -> bool:
        # Draft decode batches are uniform single-token batches: one kernel call
        # with no host-side state to refresh between draft steps. DCP makes
        # host-side choices per step that are not refreshed in place.
        return self.dcp_world_size == 1

    def update_draft_decode(self) -> None:
        pass

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        cm = common_attn_metadata
        self.num_actual_tokens = cm.num_actual_tokens
        self.max_query_len = cm.max_query_len
        self.query_start_loc = cm.query_start_loc
        self.max_seq_len = cm.max_seq_len
        self.seq_lens = cm.seq_lens
        self.block_table = cm.block_table_tensor
        self.slot_mapping = cm.slot_mapping
        self.causal = cm.causal

        # Decode-first split: requests [0, num_decodes) have query lengths up to
        # the decode threshold. The decode_*/prefill_* views are set only when
        # the batch holds both kinds, which then run as two kernel calls.
        self.num_decodes = 0
        self.num_decode_tokens = 0
        self.num_prefills = 0
        self.num_prefill_tokens = 0
        self.decode_max_query_len = 1
        self.decode_query_start_loc: torch.Tensor | None = None
        self.decode_seq_lens: torch.Tensor | None = None
        self.decode_block_table: torch.Tensor | None = None
        self.prefill_query_start_loc: torch.Tensor | None = None
        self.prefill_seq_lens: torch.Tensor | None = None
        self.prefill_block_table: torch.Tensor | None = None

        # For GQA DCP. Context attention splits into decode rows and
        # context-bearing extend rows; pure prefills do not attend to DCP context.
        self.max_dcp_context_kv_len: int | None = None
        self.dcp_context_kv_lens: torch.Tensor | None = None
        self.num_dcp_decode_reqs = 0
        self.num_dcp_extend_reqs = 0
        self.num_dcp_decode_tokens = 0
        self.num_dcp_extend_tokens = 0

        if self.dcp_world_size > 1:
            self._prepare_dcp(cm)
        else:
            self._split_decodes_and_prefills(cm)

    def _split_decodes_and_prefills(self, cm: CommonAttentionMetadata) -> None:
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(cm, decode_threshold=self.decode_threshold)
        )
        self.num_decodes = num_decodes
        self.num_prefills = num_prefills
        self.num_decode_tokens = num_decode_tokens
        self.num_prefill_tokens = num_prefill_tokens
        if num_decodes == 0 or num_prefills == 0:
            return

        query_start_loc_cpu = cm.query_start_loc_cpu
        decode_query_lens = (
            query_start_loc_cpu[1 : num_decodes + 1] - query_start_loc_cpu[:num_decodes]
        )
        if int(decode_query_lens.max()) > 1:
            # Adaptive verification may trim drafts on the device only, so bound
            # verification rows by the threshold, not by the host query lengths.
            self.decode_max_query_len = min(self.decode_threshold, self.max_query_len)

        # Sliced once per step here, not once per layer in forward().
        num_reqs = cm.num_reqs
        query_start_loc = self.query_start_loc
        self.decode_query_start_loc = query_start_loc[: num_decodes + 1]
        self.decode_seq_lens = self.seq_lens[:num_decodes]
        self.decode_block_table = self.block_table[:num_decodes]
        self.prefill_query_start_loc = (
            query_start_loc[num_decodes : num_reqs + 1] - num_decode_tokens
        )
        self.prefill_seq_lens = self.seq_lens[num_decodes:num_reqs]
        self.prefill_block_table = self.block_table[num_decodes:num_reqs]

    def _prepare_dcp(self, cm: CommonAttentionMetadata) -> None:
        num_reqs = cm.num_reqs
        query_start_loc = cm.query_start_loc
        query_lens = query_start_loc[1:] - query_start_loc[:-1]
        context_kv_lens = cm.seq_lens - query_lens
        local_context_kv_lens = get_dcp_local_seq_lens(
            context_kv_lens,
            self.dcp_world_size,
            self.dcp_rank,
            self.cp_kv_cache_interleave_size,
        )
        dcp_context_kv_lens = self._dcp_context_kv_lens_buf
        assert dcp_context_kv_lens is not None
        dcp_context_kv_lens[:num_reqs] = local_context_kv_lens
        dcp_context_kv_lens[num_reqs:] = 0
        self.dcp_context_kv_lens = dcp_context_kv_lens[:num_reqs]

        skip_dcp_context_attention = False
        if cm.seq_lens_cpu_upper_bound is not None:
            query_start_loc_cpu = cm.query_start_loc_cpu
            query_lens_cpu = (
                query_start_loc_cpu[1 : num_reqs + 1] - query_start_loc_cpu[:num_reqs]
            )
            context_kv_lens_cpu = (
                cm.seq_lens_cpu_upper_bound[:num_reqs] - query_lens_cpu
            )
            skip_dcp_context_attention = should_skip_dcp_context_attention(
                context_kv_lens_cpu
            )

        if cm.max_query_len > 1:
            (
                self.num_dcp_decode_reqs,
                self.num_dcp_extend_reqs,
                self.num_dcp_decode_tokens,
                self.num_dcp_extend_tokens,
            ) = split_dcp_context_queries(
                cm.query_start_loc_cpu,
                cm.seq_lens_cpu_upper_bound,
                cm.max_query_len,
                cm.num_actual_tokens,
            )

        if skip_dcp_context_attention:
            self.max_dcp_context_kv_len = 0
        else:
            # After DCP distribution a rank holds at most ceil(L / (N * I)) * I
            # context tokens, where L is max_seq_len, N is dcp_world_size and I
            # is cp_kv_cache_interleave_size. This avoids a GPU->CPU sync.
            num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
            self.max_dcp_context_kv_len = (
                cdiv(cm.max_seq_len, num_partitions) * self.cp_kv_cache_interleave_size
            )

    def forward(
        self,
        layer: torch.nn.Module,
        impl: "XpuAttentionImpl",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> None:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for "
                f"{type(impl).__name__}"
            )

        num_actual_tokens = self.num_actual_tokens

        if impl.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # Encoder attention reads Q, K and V directly, without a KV cache.
            self._forward_encoder(
                impl,
                layer,
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
            )
            return

        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = layer.kv_cache.transpose(1, 2).split(
            impl.head_size, dim=-1
        )
        if is_quantized_kv_cache(impl.kv_cache_dtype):
            key_cache = key_cache.view(current_platform.fp8_dtype())
            value_cache = value_cache.view(current_platform.fp8_dtype())

        # key and value keep their padding: only DCP reads them.
        self._forward_decoder(
            impl,
            layer,
            query[:num_actual_tokens],
            key,
            value,
            key_cache,
            value_cache,
            output[:num_actual_tokens],
        )

    def _forward_decoder(
        self,
        impl: "XpuAttentionImpl",
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if isinstance(self.causal, torch.Tensor):
            raise NotImplementedError(
                "Per-request causal masks are not supported by XPU_ATTN."
            )
        # Fix degenerate strides on size-1 dims (e.g. num_kv_heads=1 with TP).
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)

        if self.dcp_world_size > 1:
            num_actual_tokens = self.num_actual_tokens
            self._forward_dcp(
                impl,
                layer,
                query,
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                key_cache,
                value_cache,
                output,
            )
            return

        if self.decode_query_start_loc is None:
            impl._paged_attention(
                layer,
                query,
                key_cache,
                value_cache,
                output,
                cu_seqlens_q=self.query_start_loc,
                max_seqlen_q=self.max_query_len,
                seq_lens=self.seq_lens,
                block_table=self.block_table,
                max_seqlen_k=self.max_seq_len,
                causal=self.causal,
                has_decodes=self.num_prefills == 0,
            )
            return

        num_decode_tokens = self.num_decode_tokens
        assert self.decode_seq_lens is not None
        assert self.decode_block_table is not None
        impl._paged_attention(
            layer,
            query[:num_decode_tokens],
            key_cache,
            value_cache,
            output[:num_decode_tokens],
            cu_seqlens_q=self.decode_query_start_loc,
            max_seqlen_q=self.decode_max_query_len,
            seq_lens=self.decode_seq_lens,
            block_table=self.decode_block_table,
            max_seqlen_k=self.max_seq_len,
            causal=self.causal,
            has_decodes=True,
        )
        assert self.prefill_query_start_loc is not None
        assert self.prefill_seq_lens is not None
        assert self.prefill_block_table is not None
        impl._paged_attention(
            layer,
            query[num_decode_tokens:],
            key_cache,
            value_cache,
            output[num_decode_tokens:],
            cu_seqlens_q=self.prefill_query_start_loc,
            max_seqlen_q=self.max_query_len,
            seq_lens=self.prefill_seq_lens,
            block_table=self.prefill_block_table,
            max_seqlen_k=self.max_seq_len,
            causal=self.causal,
            has_decodes=False,
        )

    def _forward_dcp(
        self,
        impl: "XpuAttentionImpl",
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        cu_seqlens_q = self.query_start_loc
        max_seqlen_q = self.max_query_len
        block_table = self.block_table
        num_reqs = cu_seqlens_q.shape[0] - 1
        q_descale, k_descale, v_descale = impl._descales(layer, num_reqs)
        sliding_window_size = list(impl.sliding_window)

        query = query.contiguous()
        if self.max_dcp_context_kv_len == 0:
            xpu_flash_attn_varlen_func(
                q=query,
                k=key,
                v=value,
                out=output,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                cu_seqlens_k=cu_seqlens_q,
                max_seqlen_k=max_seqlen_q,
                softmax_scale=impl.scale,
                causal=self.causal,
                window_size=sliding_window_size,
                softcap=impl.logits_soft_cap,
                return_softmax_lse=True,
                fa_version=_FA_VERSION,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
            return

        assert self.dcp_context_kv_lens is not None
        assert self.max_dcp_context_kv_len is not None
        query_across_dcp = get_dcp_group().all_gather(query, dim=1)
        n = query_across_dcp.shape[0]
        split_dcp_context = should_split_fa2_dcp_context_attention(
            _FA_VERSION,
            max_seqlen_q,
            num_reqs,
            self.num_dcp_decode_reqs,
            self.num_dcp_extend_reqs,
        )
        dcp_context_out_spec = (
            (
                max(n, impl._dcp_max_num_tokens),
                impl.num_heads * self.dcp_world_size,
                impl.head_size,
            ),
            impl._dcp_dtype,
        )
        (dcp_context_out_workspace,) = current_workspace_manager().get_simultaneous(
            dcp_context_out_spec,
        )
        dcp_context_out = dcp_context_out_workspace[:n]

        if split_dcp_context:
            # The paged-varlen kernel can fail on DCP mixed batches that submit
            # decode, context-bearing extend and pure prefill rows together.
            context_attn_out, context_lse = run_split_fa2_dcp_context_attention(
                xpu_flash_attn_varlen_func,
                query_across_dcp,
                key_cache,
                value_cache,
                dcp_context_out,
                cu_seqlens_q,
                max_seqlen_q,
                self.dcp_context_kv_lens,
                self.max_dcp_context_kv_len,
                impl.scale,
                impl.alibi_slopes,
                sliding_window_size,
                block_table,
                impl.logits_soft_cap,
                _FA_VERSION,
                q_descale,
                k_descale,
                v_descale,
                0,
                impl.num_heads,
                self.dcp_world_size,
                self.num_dcp_decode_reqs,
                self.num_dcp_extend_reqs,
                self.num_dcp_decode_tokens,
                self.num_dcp_extend_tokens,
            )
        else:
            context_attn_out, context_lse = xpu_flash_attn_varlen_func(
                q=query_across_dcp,
                k=key_cache,
                v=value_cache,
                out=dcp_context_out,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=self.dcp_context_kv_lens,
                max_seqlen_k=self.max_dcp_context_kv_len,
                softmax_scale=impl.scale,
                causal=False,
                window_size=sliding_window_size,
                block_table=block_table,
                softcap=impl.logits_soft_cap,
                return_softmax_lse=True,
                fa_version=_FA_VERSION,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        # The kernels return the LSE as [H, B]; the DCP combine wants [B, H].
        context_attn_out_cor, context_lse_cor = impl.dcp_combine(
            context_attn_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        context_lse_cor = context_lse_cor.transpose(0, 1).contiguous()

        query_attn_out, query_lse = xpu_flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=impl.scale,
            causal=self.causal,
            window_size=sliding_window_size,
            softcap=impl.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=_FA_VERSION,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        assert context_attn_out_cor.shape == query_attn_out.shape
        assert context_lse_cor.shape == query_lse.shape
        merge_attn_states(
            output,
            context_attn_out_cor,
            context_lse_cor,
            query_attn_out,
            query_lse,
        )

    def _forward_encoder(
        self,
        impl: "XpuAttentionImpl",
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if is_quantized_kv_cache(impl.kv_cache_dtype):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )
        q_descale, k_descale, v_descale = impl._descales(
            layer, self.query_start_loc.shape[0] - 1
        )
        xpu_flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=self.query_start_loc,
            cu_seqlens_k=self.query_start_loc,
            max_seqlen_q=self.max_query_len,
            max_seqlen_k=self.max_query_len,
            softmax_scale=impl.scale,
            causal=False,
            window_size=list(impl.sliding_window),
            softcap=impl.logits_soft_cap,
            fa_version=_FA_VERSION,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            s_aux=impl.sinks,
        )


class XpuAttentionImpl(AttentionImpl):
    """Per-layer state of XPU_ATTN on vllm_xpu_kernels."""

    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True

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
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        # The kernels apply neither ALiBi nor a logits soft cap: fail instead
        # of silently computing other attention.
        if alibi_slopes is not None:
            raise NotImplementedError("XPU_ATTN does not support ALiBi.")
        if logits_soft_cap:
            raise NotImplementedError("XPU_ATTN does not support a logits soft cap.")
        if sinks is not None:
            assert sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                "heads in the layer"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.alibi_slopes = None
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = 0
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.attn_type = attn_type
        self.sinks = sinks
        # Queries are then quantized in the attention layer.
        self.supports_quant_query_input = (
            current_platform.is_xpu() and current_platform.support_fp8_query()
        )
        # Kernel window per causal flag: non-causal attention makes a causal
        # window (w, 0) symmetric (w, w), so bidirectional queries attend in
        # both directions.
        left, right = self.sliding_window
        self._window_size = {
            True: [left, right],
            False: [left, left] if left >= 0 and right == 0 else [left, right],
        }

        vllm_config = get_current_vllm_config_or_none()
        dcp_a2a = (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.parallel_config.dcp_comm_backend == "a2a"
        )
        self.dcp_combine = dcp_a2a_lse_reduce if dcp_a2a else cp_lse_ag_out_rs
        self._dcp_dtype: torch.dtype | None = None
        self._dcp_max_num_tokens: int = 0
        if vllm_config is not None and self.dcp_world_size > 1:
            self._dcp_dtype = vllm_config.model_config.dtype
            self._dcp_max_num_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )

    def _descales(
        self, layer: torch.nn.Module, num_seqs: int
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Per-tensor Q/K/V descales, expanded to (num_seqs, num_kv_heads)."""
        shape = (num_seqs, self.num_kv_heads)
        q_descale = (
            layer._q_scale.expand(shape) if self.supports_quant_query_input else None
        )
        return q_descale, layer._k_scale.expand(shape), layer._v_scale.expand(shape)

    def _paged_attention(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        max_seqlen_k: int,
        causal: bool | torch.Tensor,
        has_decodes: bool,
    ) -> None:
        """max_seqlen_q == 1 runs the paged decode kernel. Decode rows of more
        than one token (speculative verification) run as a mixed batch, so that
        the single-token rows among them still take the paged decode kernel (or
        all take the split-K decode kernel when uniform). A prefill-only batch
        runs chunk prefill alone."""
        assert isinstance(causal, bool)
        q_descale, k_descale, v_descale = self._descales(
            layer, cu_seqlens_q.shape[0] - 1
        )
        xpu_flash_attn_varlen_func(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seq_lens,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=causal,
            window_size=self._window_size[causal],
            block_table=block_table,
            softcap=self.logits_soft_cap,
            fa_version=_FA_VERSION,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            s_aux=self.sinks,
            is_mix_batch=has_decodes and max_seqlen_q > 1,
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
            return

        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        # key and value may be padded; reshape_and_cache_flash takes the number
        # of tokens from slot_mapping.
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
