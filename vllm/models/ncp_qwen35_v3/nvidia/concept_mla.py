# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention backend and metadata builder for multi-rate latent MLA caches.

Purpose and Design
------------------
``NCPConceptMLABackend`` serves both the text-clock MLA group
(``tokens_per_state == 1``) and the concept-clock MLA group
(``tokens_per_state == concept_stride``). It declares
``UNIFORM_SINGLE_TOKEN_DECODE`` CUDA graph support so decode steps run as FULL
per-phase graphs while prefill and mixed steps execute without graph replay.

On pure decode steps:
- Text-clock groups (``rate == 1``) wrap ``CommonAttentionMetadata`` tensors
  directly with zero host loops or device copies.
- Concept-clock groups (``rate > 1``) upload ``request_slots`` once, skip
  ``in_rows`` on non-closing phases outside graph capture, and never build
  ``ConceptRowPlan`` (which is only consumed by mixed/prefill pooling).

Public Classes
--------------
- ``NCPConceptMLAMetadata``: Per-step attention and clock metadata consumed by
  ``latent_mla.attend`` and ``NCPQwen35V3ForCausalLM``.
- ``NCPConceptMLAMetadataBuilder(kv_cache_spec, layer_names, vllm_config, device)``:
  - Interface: ``build(common_prefix_len, common_attn_metadata, fast_build=False) -> NCPConceptMLAMetadata``.
  - Principles: Uses a 4-slot pinned staging ring for asynchronous H2D uploads
    of prefill cumulative sequence lengths and clock buffers so async batch
    preparation never races in-flight DMA transfers.
- ``NCPConceptMLABackend``:
  - Interface: ``get_name() -> str``, ``get_builder_cls()``, and
    ``customize_spec(spec) -> AttentionSpec`` pricing absorbed MLA rows so
    hybrid Mamba/attention page sizing aligns cleanly.

Usage
-----
::

    AttentionBackendEnum.register(
        "NCP_CONCEPT_MLA",
        "vllm.models.ncp_qwen35_v3.nvidia.concept_mla.NCPConceptMLABackend",
    )
    step = get_forward_context().attn_metadata[layer_name]
"""

from dataclasses import dataclass, replace
from typing import ClassVar

import torch

from vllm.config import get_current_vllm_config
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

from . import latent_mla
from .clock_metadata import (
    ClockLayout,
    ConceptRowPlan,
    GroupBuffers,
    clock_layout,
    in_rows,
    presented_rows,
    shared_buffers,
)
from .latent_mla import (
    PREFILL_GROUP_TOKENS,
    PrefillPlan,
    plan_mixed_prefill,
)


@dataclass
class NCPConceptMLAMetadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    max_seq_len: int
    pure_decode: bool
    padded_tokens: int
    concept_rows: int
    request_slots: torch.Tensor
    seq_lens_cpu: torch.Tensor | None
    query_start_loc_cpu: torch.Tensor | None
    text_query_start_loc_cpu: torch.Tensor | None
    layout: ClockLayout | None
    rows: ConceptRowPlan | None
    prefill: PrefillPlan | None


class NCPConceptMLAMetadataBuilder(AttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def __init__(
        self,
        kv_cache_spec,
        layer_names: list[str],
        vllm_config,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.rate = getattr(kv_cache_spec, "tokens_per_state", 1) or 1
        self.block_size = kv_cache_spec.block_size
        scheduler = vllm_config.scheduler_config
        width = 2 * scheduler.max_num_seqs
        self._cu_ring = []
        for _ in range(4):
            host = torch.zeros((4, width), dtype=torch.int32, pin_memory=True)
            self._cu_ring.append(
                (host, [host[axis].numpy() for axis in range(4)])
            )
        self._cu_at = -1
        self.cu_device = torch.zeros(
            (4, width), dtype=torch.int32, device=device
        )
        rows = max(scheduler.max_num_batched_tokens // self.rate, 1)
        self.buffers = shared_buffers(
            max_reqs=scheduler.max_num_seqs,
            max_rows=rows,
            rate=self.rate,
            text_rows=scheduler.max_num_batched_tokens,
            device=device,
        )
        self.group = GroupBuffers(
            max_reqs=scheduler.max_num_seqs, max_rows=rows, device=device
        )
        self._capturing = False

    def build_for_cudagraph_capture(
        self, common_attn_metadata
    ) -> NCPConceptMLAMetadata:
        self._capturing = True
        try:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        finally:
            self._capturing = False

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
    ) -> NCPConceptMLAMetadata:
        pure_decode = common_attn_metadata.max_query_len == 1
        padded_tokens = common_attn_metadata.num_actual_tokens

        if pure_decode and self.rate == 1:
            return NCPConceptMLAMetadata(
                block_table=common_attn_metadata.block_table_tensor,
                slot_mapping=common_attn_metadata.slot_mapping,
                seq_lens=common_attn_metadata.seq_lens,
                max_seq_len=common_attn_metadata.max_seq_len,
                pure_decode=True,
                padded_tokens=padded_tokens,
                concept_rows=padded_tokens,
                request_slots=self.buffers.requests[:0],
                seq_lens_cpu=None,
                query_start_loc_cpu=None,
                text_query_start_loc_cpu=None,
                layout=None,
                rows=None,
                prefill=None,
            )

        layout = clock_layout(common_attn_metadata, self.rate)
        req_slots = (
            self.buffers.request_slots(
                common_attn_metadata.num_reqs,
                common_attn_metadata.req_idx,
            )
            if self.rate > 1
            else self.buffers.requests[:0]
        )

        if (
            pure_decode
            and not self._capturing
            and not layout.carrying
        ):
            return NCPConceptMLAMetadata(
                block_table=common_attn_metadata.block_table_tensor[:1],
                slot_mapping=common_attn_metadata.slot_mapping[:1],
                seq_lens=self.buffers.seq_lens[:1],
                max_seq_len=1,
                pure_decode=True,
                padded_tokens=padded_tokens,
                concept_rows=0,
                request_slots=req_slots,
                seq_lens_cpu=None,
                query_start_loc_cpu=None,
                text_query_start_loc_cpu=None,
                layout=layout,
                rows=None,
                prefill=None,
            )

        common = in_rows(
            common_attn_metadata,
            layout,
            self.rate,
            self.buffers,
            self.group,
            self.block_size,
        )
        presented = presented_rows(common_attn_metadata, layout, self.rate)
        build_rows = not pure_decode and self.rate > 1 and layout is not None

        return NCPConceptMLAMetadata(
            block_table=common.block_table_tensor,
            slot_mapping=common.slot_mapping,
            seq_lens=common.seq_lens,
            max_seq_len=common.max_seq_len,
            pure_decode=pure_decode,
            padded_tokens=padded_tokens,
            concept_rows=presented,
            request_slots=req_slots,
            seq_lens_cpu=(
                None
                if pure_decode
                else torch.tensor(
                    self.buffers.written_lengths, dtype=torch.int32
                )
            ),
            query_start_loc_cpu=(
                None
                if pure_decode
                else common.query_start_loc_cpu[: common.num_reqs + 1]
            ),
            text_query_start_loc_cpu=(
                None
                if pure_decode
                else common_attn_metadata.query_start_loc_cpu[
                    : common_attn_metadata.num_reqs + 1
                ]
            ),
            layout=layout,
            rows=(
                self.buffers.row_plan(
                    bounds=common_attn_metadata.query_start_loc_cpu[
                        : common_attn_metadata.num_reqs + 1
                    ].tolist(),
                    layout_offsets=layout.offsets,
                    before=layout.before,
                    contexts=layout.contexts,
                    decoding=layout.decoding,
                    rows=padded_tokens,
                    presented=presented,
                    stride=self.rate,
                    request_slots=req_slots,
                    opening=layout.decode_phase == 0,
                    closing=any(
                        layout.offsets[request + 1] > layout.offsets[request]
                        for request in layout.decoding
                    ),
                )
                if build_rows
                else None
            ),
            prefill=(
                None
                if pure_decode
                else self._plan(
                    common.query_start_loc_cpu[: common.num_reqs + 1].tolist()
                )
            ),
        )

    def _plan(self, starts: list[int]) -> PrefillPlan:
        lengths = self.buffers.written_lengths
        groups, cu, decode_reqs, decode_tokens = plan_mixed_prefill(
            starts, lengths, PREFILL_GROUP_TOKENS
        )
        count = len(cu[0])
        n_dec = len(decode_reqs)
        decode_identity = (
            n_dec > 0
            and decode_reqs == list(range(n_dec))
            and decode_tokens == list(range(n_dec))
        )
        self._cu_at = (self._cu_at + 1) % len(self._cu_ring)
        cu_host, cu_rows = self._cu_ring[self._cu_at]
        if count > 0:
            for axis, values in enumerate(cu):
                cu_rows[axis][:count] = values
                self.cu_device[axis, :count].copy_(
                    cu_host[axis, :count], non_blocking=True
                )
        if n_dec > 0 and not decode_identity:
            cu_rows[2][:n_dec] = decode_reqs
            cu_rows[3][:n_dec] = decode_tokens
            self.cu_device[2, :n_dec].copy_(
                cu_host[2, :n_dec], non_blocking=True
            )
            self.cu_device[3, :n_dec].copy_(
                cu_host[3, :n_dec], non_blocking=True
            )
        return PrefillPlan(
            groups=groups,
            cu=self.cu_device[:2, :count],
            empty_rows=any(
                length == 0 and starts[row] != starts[row + 1]
                for row, length in enumerate(lengths)
            ),
            decode_count=n_dec,
            decode_identity=decode_identity,
            decode_batch_rows=(
                None
                if (n_dec == 0 or decode_identity)
                else self.cu_device[2, :n_dec]
            ),
            decode_token_rows=(
                None
                if (n_dec == 0 or decode_identity)
                else self.cu_device[3, :n_dec]
            ),
        )


class NCPConceptMLABackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "NCP_CONCEPT_MLA"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(64)]

    @staticmethod
    def get_builder_cls() -> type[NCPConceptMLAMetadataBuilder]:
        return NCPConceptMLAMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if isinstance(spec, MLAAttentionSpec):
            return spec
        config = get_current_vllm_config().model_config.hf_text_config
        row = latent_mla.page_row_slots(
            config.kv_lora_rank,
            config.qk_pos_emb_head_dim,
            config.num_attention_heads,
        )
        return replace(
            spec,
            num_head_slots=1,
            state_content_bytes=row * get_dtype_size(spec.dtype),
        )
