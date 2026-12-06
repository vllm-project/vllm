# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec draft blocks on the trtllm-gen decode kernel of FlashInfer.

SoloSpec drafts through the target's own layers. A draft block is the
`1 + num_speculative_tokens` rows of one request, and its attention is
non-causal: every row sees the request's committed context and every row of
its block. On compute capability 10.x the stock FlashInfer backend runs such a
batch on a prefill kernel, which is slower than the decode kernel, and reports
no FULL CUDA graph support for it.

The trtllm-gen decode kernel takes no mask. But a row that runs as a request of
its own, with the block table and the sequence length of its request, sees
exactly the committed context and its whole block. So the builder here turns a
uniform non-causal batch of draft blocks into a batch of single-token decode
requests ("rows as requests") and lets the stock builder plan it. The repeated
block tables and sequence lengths live in persistent buffers, which `build`
fills at each step and a FULL CUDA graph reads on replay. Every other batch,
and every GPU without the trtllm-gen decode kernel, takes the stock path
unchanged.

The Nemotron-H model selects this backend when it builds its attention layers
for SoloSpec (`Attention(..., attn_backend=SoloSpecFlashInferBackend)`), so
the shared FlashInfer backend and the other models that use it stay as they
are.
"""

import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.utils.flashinfer import force_use_trtllm_attention, supports_trtllm_attention
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferDecodeKernel,
    FlashInferMetadata,
    FlashInferMetadataBuilder,
    FlashInferTrtllmAPIDecode,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec


class SoloSpecFlashInferMetadataBuilder(FlashInferMetadataBuilder):
    """FlashInfer metadata builder that runs the rows of a uniform non-causal
    batch of draft blocks as single-token trtllm-gen decode requests."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Only `build` copies the rows' block tables and sequence lengths, so
        # no caller may skip it and update the metadata in place.
        self.supports_draft_decode_metadata_update = False
        self.runs_rows_as_requests = (
            self.flashinfer_trtllm_api_decode_kernel
            == FlashInferDecodeKernel.TRTLLM_GEN
            and not self.use_dcp
        )
        if self.runs_rows_as_requests and self.sliding_window_lefts:
            # The decode kernel would place each row's window at the block's end.
            raise ValueError(
                "SoloSpecFlashInferBackend does not support sliding-window "
                f"attention (layers {layer_names})."
            )
        self.rows_per_block = 1 + self._num_speculative_tokens
        # A batch of draft blocks holds at most max_num_batched_tokens rows.
        self.max_num_rows = min(
            self.max_num_reqs * self.rows_per_block, self.max_num_batched_tokens
        )
        # The block tables, sequence lengths and query offsets (GPU and CPU) of
        # the rows, made at the first batch of draft blocks.
        self._rows: tuple[torch.Tensor, ...] | None = None

    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        """The stock level, raised to UNIFORM_BATCH for non-causal batches
        where `build` runs their rows as requests."""
        support = super().get_cudagraph_support(vllm_config, kv_cache_spec)
        if (
            support == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
            and vllm_config.attention_config.use_non_causal
            and force_use_trtllm_attention() is not False
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and current_platform.is_device_capability_family(100)
            and supports_trtllm_attention(is_prefill=False)
        ):
            return AttentionCGSupport.UNIFORM_BATCH
        return support

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashInferMetadata:
        """Plans a uniform non-causal batch of at most `rows_per_block` rows per
        request as rows as requests, and every other batch as the stock
        builder does."""
        num_reqs = common_attn_metadata.num_reqs
        rows = common_attn_metadata.max_query_len
        causal = common_attn_metadata.causal
        if not (
            self.runs_rows_as_requests
            and not isinstance(causal, torch.Tensor)
            and not causal
            and 0 < rows <= self.rows_per_block
            and 0 < num_reqs * rows <= self.max_num_rows
            and common_attn_metadata.num_actual_tokens == num_reqs * rows
        ):
            return super().build(common_prefix_len, common_attn_metadata, fast_build)

        if self._rows is None:
            capacity = self.max_num_rows
            width = cdiv(self.model_config.max_model_len, self.page_size)
            int32 = {"dtype": torch.int32, "device": self.device}
            self._rows = (
                torch.zeros(capacity, width, **int32),
                torch.zeros(capacity, **int32),
                torch.arange(capacity + 1, **int32),
                torch.arange(capacity + 1, dtype=torch.int32),
            )
        block_tables, seq_lens, query_start_loc, query_start_loc_cpu = self._rows
        num_rows = num_reqs * rows
        # Each row reads the block table and the sequence length of its
        # request. A row reads at most the pages of max_model_len, the
        # buffer's width.
        request_block_tables = common_attn_metadata.block_table_tensor[:num_reqs]
        width = min(request_block_tables.shape[1], block_tables.shape[1])
        block_tables[:num_rows].view(num_reqs, rows, -1)[:, :, :width].copy_(
            request_block_tables[:, None, :width]
        )
        seq_lens[:num_rows].view(num_reqs, rows).copy_(
            common_attn_metadata.seq_lens[:num_reqs, None]
        )
        upper_bound = common_attn_metadata.seq_lens_cpu_upper_bound
        metadata = super().build(
            common_prefix_len,
            CommonAttentionMetadata(
                query_start_loc=query_start_loc[: num_rows + 1],
                query_start_loc_cpu=query_start_loc_cpu[: num_rows + 1],
                seq_lens=seq_lens[:num_rows],
                num_reqs=num_rows,
                num_actual_tokens=num_rows,
                max_query_len=1,
                max_seq_len=common_attn_metadata.max_seq_len,
                block_table_tensor=block_tables[:num_rows],
                slot_mapping=common_attn_metadata.slot_mapping,
                positions=common_attn_metadata.positions,
                seq_lens_cpu_upper_bound=(
                    None
                    if upper_bound is None
                    else upper_bound[:num_reqs].repeat_interleave(rows)
                ),
            ),
            fast_build,
        )
        assert isinstance(metadata.decode, FlashInferTrtllmAPIDecode)
        assert metadata.num_prefills == 0 and metadata.num_decodes == num_rows
        return metadata


class SoloSpecFlashInferBackend(FlashInferBackend):
    """The FlashInfer backend of the attention layers of a Nemotron-H model
    that drafts with SoloSpec. Only its metadata builder differs."""

    @staticmethod
    def get_builder_cls() -> type[SoloSpecFlashInferMetadataBuilder]:
        """The builder that runs the rows of draft blocks as requests."""
        return SoloSpecFlashInferMetadataBuilder
