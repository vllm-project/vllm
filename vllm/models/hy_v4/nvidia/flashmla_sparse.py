# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashMLA sparse backend for HY V4 (NVIDIA): BF16 decode rows on SM100 run on
FlashInfer's trtllm-gen sparse MLA kernel, and DFly's adaptive verification decodes
requests of different lengths.

The subclass intentionally keeps the inherited `get_name()`
(`"FLASHMLA_SPARSE"`). Several shared code paths key off that exact string —
`_canonicalize_sparse_mla_kv_cache_dtype` promotes a quantized KV cache to
`fp8_ds_mla` for it, and `FlashMLASparseImpl` asserts that layout — so a new
name would silently change KV cache behaviour.
"""

import math

import torch

from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
    FlashMLASparseImpl,
    FlashMLASparseMetadata,
    FlashMLASparseMetadataBuilder,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup


class HYV4FlashMLASparseMetadataBuilder(FlashMLASparseMetadataBuilder):
    require_uniform_decodes = False

    @classmethod
    def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_cache_spec):
        return max_decode_query_len(vllm_config)


class HYV4FlashMLASparseImpl(FlashMLASparseImpl):
    def _compute_fp8_mixed_batch(
        self, num_heads: int, vllm_config: VllmConfig, sliding_window: int | None
    ) -> bool:
        spec = vllm_config.speculative_config
        if spec is not None and spec.enable_adaptive_verification:
            # The separate FP8 decode path reshapes queries using uniform lengths.
            return True
        return super()._compute_fp8_mixed_batch(num_heads, vllm_config, sliding_window)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # FlashMLA's BF16 sparse kernel is a prefill kernel (one CTA per query
        # row), so on SM100 decode rows go to FlashInfer's trtllm-gen sparse
        # MLA decode, which splits each row's top-k across CTAs.
        self._flashinfer_decode = (
            current_platform.is_device_capability_family(100)
            and has_flashinfer()
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 64
            and self.qk_nope_head_dim in (128, 192)
        )
        # Leading decode rows of the batch in flight, and the KV page height
        # (set per step by `_forward_bf16_kv`).
        self._decode_rows = 0
        self._decode_page_rows = 64

    def reserve_workspace(self) -> None:
        super().reserve_workspace()
        if not self._flashinfer_decode:
            return
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
            _get_workspace_buffer,
            _reserve_kv_counters,
            trtllm_gen_query_heads,
        )

        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        _get_workspace_buffer(device)
        max_tokens = get_current_vllm_config().scheduler_config.max_num_batched_tokens
        _reserve_kv_counters(device, max_tokens, trtllm_gen_query_heads(self.num_heads))

    def _forward_bf16_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        actual_num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # The parent hands decode rows, which lead the batch, to
        # `_bf16_flash_mla_kernel` together with any prefill rows.
        if self._flashinfer_decode and not isinstance(
            self.index_group, HiSparseMLAIndexGroup
        ):
            self._decode_rows = attn_metadata.num_decode_tokens
            # Whole pages never cut off a block's rows.
            self._decode_page_rows = math.gcd(attn_metadata.block_size, 64)
        try:
            return super()._forward_bf16_kv(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata, actual_num_heads
            )
        finally:
            self._decode_rows = 0

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
        actual_num_heads: int | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        decode_rows = min(self._decode_rows, q.shape[0]) if out is None else 0
        if decode_rows == 0:
            return super()._bf16_flash_mla_kernel(
                q, kv_c_and_k_pe_cache, topk_indices, topk_length, actual_num_heads, out
            )
        if actual_num_heads is None:
            actual_num_heads = q.shape[1]
        if topk_length is None:
            topk_length = topk_indices.new_full((q.shape[0],), topk_indices.shape[-1])
        # No caller reads the LSE without DCP, which sinks exclude.
        decode_out = self._flashinfer_decode_kernel(
            q[:decode_rows, :actual_num_heads],
            kv_c_and_k_pe_cache,
            topk_indices[:decode_rows],
            topk_length[:decode_rows],
        )
        if decode_rows == q.shape[0]:
            return decode_out, None
        prefill_out, _ = super()._bf16_flash_mla_kernel(
            q[decode_rows:],
            kv_c_and_k_pe_cache,
            topk_indices[decode_rows:],
            topk_length[decode_rows:],
            actual_num_heads,
        )
        return torch.cat([decode_out, prefill_out]), None

    def _flashinfer_decode_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse MLA decode through FlashInfer's trtllm-gen kernel.

        Args:
            q: `[T, heads, 576]` decode queries.
            kv_c_and_k_pe_cache: `[rows, 576]` flat BF16 KV rows.
            topk_indices: `[T, topk]` flat KV row per selected token (-1 unused).
            topk_length: `[T]` valid entries per row.

        Returns:
            `[T, heads, 512]` outputs with the sink applied.

        """
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
            _get_workspace_buffer,
            _kv_counters,
            _pad_query_heads,
            trtllm_gen_query_heads,
        )

        num_tokens, num_heads, _ = q.shape
        heads = trtllm_gen_query_heads(num_heads)
        attn_sink = self._sinks_for_query(num_heads, heads)
        q = _pad_query_heads(q, heads) if heads != num_heads else q.contiguous()
        kv_rows = kv_c_and_k_pe_cache.view(-1, kv_c_and_k_pe_cache.shape[-1])
        page = self._decode_page_rows
        kv_pages = kv_rows[: kv_rows.shape[0] // page * page].view(
            -1, 1, page, kv_rows.shape[-1]
        )
        out = q.new_empty((num_tokens, 1, heads, self.kv_lora_rank))
        topk = topk_indices.shape[-1]
        trtllm_batch_decode_with_kv_cache_mla(
            query=q.unsqueeze(1),
            kv_cache=kv_pages,
            workspace_buffer=_get_workspace_buffer(q.device),
            qk_nope_head_dim=self.qk_nope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            block_tables=topk_indices.unsqueeze(1),
            seq_lens=topk_length,
            max_seq_len=topk,
            sparse_mla_top_k=topk,
            out=out,
            bmm1_scale=self.softmax_scale,
            bmm2_scale=1.0,
            sinks=attn_sink,
            **_kv_counters(num_tokens, heads),
        )
        return out[:, 0, :num_heads]


class HYV4FlashMLASparseBackend(FlashMLASparseBackend):
    """Keeps the parent's name on purpose, see the module docstring."""

    @staticmethod
    def get_builder_cls():
        config = get_current_vllm_config_or_none()
        if (
            config is not None
            and config.speculative_config is not None
            and config.speculative_config.method == "dfly"
            and config.speculative_config.enable_adaptive_verification
        ):
            return HYV4FlashMLASparseMetadataBuilder
        return FlashMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[HYV4FlashMLASparseImpl]:
        return HYV4FlashMLASparseImpl
