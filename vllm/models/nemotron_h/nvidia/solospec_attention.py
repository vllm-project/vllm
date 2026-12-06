# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec draft blocks on the trtllm-gen decode kernel of FlashInfer.

SoloSpec drafts through the target's own layers. A draft block is the
`1 + num_speculative_tokens` rows of one request, and its attention is
non-causal: every row sees the request's committed context and every row of
its block. On compute capability 10.x the stock FlashInfer backend runs such a
batch on a prefill kernel (about 206 us per layer on GB200 for a block of 8
rows over a long context, against 15 to 18 us on the decode kernel) and
reports no FULL CUDA graph support for it.

The trtllm-gen decode kernel takes no mask. But a row that runs as a request of
its own, with the block table and the sequence length of its request, sees
exactly the committed context and its whole block. So the builder here turns a
uniform non-causal batch of draft blocks into a batch of single-token decode
requests ("rows as requests") and lets the stock builder plan it. The repeated
block tables and sequence lengths live in persistent buffers, which a FULL
CUDA graph reads on replay. The in-place update hook copies them again from the
requests' block tables and sequence lengths, so a replay that skips `build`
reads the pages and lengths of its own step. Every other batch, and every GPU
without the trtllm-gen decode kernel, takes the stock path unchanged.

The Nemotron-H model selects this backend when it builds its attention layers
for SoloSpec (`Attention(..., attn_backend=SoloSpecFlashInferBackend)`), so
the shared FlashInfer backend and the other models that use it stay as they
are.
"""

from dataclasses import dataclass, fields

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


@dataclass(slots=True, kw_only=True)
class RowsAsRequestsDecode(FlashInferTrtllmAPIDecode):
    """trtllm-gen decode metadata of a batch of draft blocks whose rows run as
    requests. `block_tables` and `seq_lens` hold the block table and the
    sequence length of each row's request, in the builder's persistent
    buffers."""

    request_block_tables: torch.Tensor
    """[num_reqs, max_num_blocks_per_seq] block table of each request."""

    request_seq_lens: torch.Tensor
    """[num_reqs] sequence length of each request, its whole block included."""

    rows_per_request: int
    """The rows of a draft block."""

    def copy_rows(self) -> None:
        """Repeats each request's block table and sequence length for each of
        its rows. A CUDA graph that records this call copies the values the
        request tensors hold at each replay."""
        num_reqs, width = self.request_block_tables.shape
        # A row reads at most the pages of max_model_len, the buffer's width.
        width = min(width, self.block_tables.shape[1])
        rows = self.rows_per_request
        self.block_tables.view(num_reqs, rows, -1)[:, :, :width].copy_(
            self.request_block_tables[:, None, :width]
        )
        self.seq_lens.view(num_reqs, rows).copy_(self.request_seq_lens[:, None])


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
        stock = metadata.decode
        assert isinstance(stock, FlashInferTrtllmAPIDecode)
        assert metadata.num_prefills == 0 and metadata.num_decodes == num_rows
        decode = RowsAsRequestsDecode(
            **{field.name: getattr(stock, field.name) for field in fields(stock)},
            request_block_tables=common_attn_metadata.block_table_tensor[:num_reqs],
            request_seq_lens=common_attn_metadata.seq_lens[:num_reqs],
            rows_per_request=rows,
        )
        decode.copy_rows()
        metadata.decode = decode
        return metadata

    def update_draft_decode_metadata(self, metadata: FlashInferMetadata) -> None:
        """Copies the rows of a batch of draft blocks again from their
        requests, so that a FULL CUDA graph that records this hook and skips
        `build` reads the block tables and sequence lengths of its step."""
        if isinstance(metadata.decode, RowsAsRequestsDecode):
            metadata.decode.copy_rows()
        super().update_draft_decode_metadata(metadata)


class SoloSpecFlashInferBackend(FlashInferBackend):
    """The FlashInfer backend of the attention layers of a Nemotron-H model
    that drafts with SoloSpec. Only its metadata builder differs."""

    @staticmethod
    def get_builder_cls() -> type[SoloSpecFlashInferMetadataBuilder]:
        """The builder that runs the rows of draft blocks as requests."""
        return SoloSpecFlashInferMetadataBuilder
