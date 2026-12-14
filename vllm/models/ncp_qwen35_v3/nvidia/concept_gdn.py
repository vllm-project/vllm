# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concept-clock Gated Delta Network attention backend and metadata builder.

Purpose and Design
------------------
Concept-clock GDN layers store the same per-request ``conv_state`` and
``ssm_state`` tensors and execute the same kernels as text-clock GDN layers,
differing only in how a step's rows and sequence lengths are counted.
``NCPConceptGDNMetadataBuilder`` restates ``CommonAttentionMetadata`` from text
positions into concept rows via ``clock_metadata.in_rows``, preserves aligned
state block IDs (including ``NULL_BLOCK_ID`` padding slots during FULL decode
CUDA graph replay), requires ``mamba_aligned_state_indices`` and
``num_prefill_checkpoint_blocks == 0`` in ``"align"`` cache mode so text-indexed
block tables are never addressed with concept-row lengths, zeros newly allocated
state pages for short prompts that close zero concept chunks during prefill, and
short-circuits metadata building outside graph capture whenever a step closes
zero concept chunks.

Public Classes
--------------
- ``NCPConceptGDNMetadataBuilder(*args, **kwargs)``:
  - Interface:
    - ``build_for_cudagraph_capture(common_attn_metadata) -> GDNAttentionMetadata``
    - ``build(common_prefix_len, common_attn_metadata, ...) -> GDNAttentionMetadata | None``
- ``NCPConceptGDNBackend``:
  - Interface: ``get_name() -> str`` (``"NCP_CONCEPT_GDN"``) and
    ``get_builder_cls() -> type[NCPConceptGDNMetadataBuilder]``.

Usage
-----
::

    class NCPGatedDeltaNet(QwenGatedDeltaNetAttention):
        def get_attn_backend(self):
            return NCPConceptGDNBackend if self.concept_clock else super().get_attn_backend()
"""

import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)

from .clock_metadata import (
    GroupBuffers,
    carried_requests,
    clock_layout,
    in_rows,
    shared_buffers,
)


class NCPConceptGDNMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        rate = self.vllm_config.model_config.concept_stride or 1
        scheduler = self.vllm_config.scheduler_config
        rows = max(scheduler.max_num_batched_tokens // rate, 1)
        self.buffers = shared_buffers(
            max_reqs=scheduler.max_num_seqs,
            max_rows=rows,
            rate=rate,
            text_rows=scheduler.max_num_batched_tokens,
            device=self.device,
        )
        self.group = GroupBuffers(
            max_reqs=scheduler.max_num_seqs, max_rows=rows, device=self.device
        )
        self.mamba_aligned_state_indices: torch.Tensor | None = None
        context = self.vllm_config.compilation_config.static_forward_context
        self._layers = [
            context[name] for name in self.layer_names if name in context
        ]
        self._capturing = False

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> GDNAttentionMetadata:
        self._capturing = True
        try:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        finally:
            self._capturing = False

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata | None:
        rate = self.vllm_config.model_config.concept_stride or 1
        layout = clock_layout(common_attn_metadata, rate)
        indices = getattr(self, "mamba_aligned_state_indices", None)
        align_mode = self.kv_cache_spec.mamba_cache_mode == "align"
        capturing = self._capturing
        if align_mode:
            if self.kv_cache_spec.num_prefill_checkpoint_blocks != 0:
                raise ValueError(
                    "concept-clock GDN does not support internal prefill "
                    "checkpoints against text-indexed block tables"
                )
            if indices is None and not capturing:
                raise RuntimeError(
                    "concept-clock GDN requires mamba_aligned_state_indices "
                    "in 'align' cache mode"
                )
        page_table = (
            indices if align_mode else common_attn_metadata.block_table_tensor
        )

        if (
            not capturing
            and page_table is not None
            and common_attn_metadata.is_prefilling is not None
        ):
            prefilling = common_attn_metadata.is_prefilling
            unseeded = [
                r
                for r, ctx in enumerate(layout.contexts)
                if ctx == 0 and r < prefilling.shape[0] and bool(prefilling[r])
            ]
            if unseeded:
                req_rows = self.group.upload_indices(unseeded)
                pages = page_table.index_select(0, req_rows)[:, 0].long()
                for layer in self._layers:
                    for state in layer.kv_cache:
                        state.index_fill_(0, pages, 0)

        if not capturing and not layout.carrying:
            return None

        restated = in_rows(
            common_attn_metadata,
            layout,
            rate,
            self.buffers,
            self.group,
        )
        if align_mode and indices is not None:
            if not layout.carrying:
                self.mamba_aligned_state_indices = indices[:1]
            elif restated.num_reqs == common_attn_metadata.num_reqs:
                self.mamba_aligned_state_indices = indices[: restated.num_reqs]
            else:
                self.mamba_aligned_state_indices = self.group.follow(
                    "aligned_state_indices",
                    indices,
                    carried_requests(),
                )

        if not torch.compiler.is_compiling():
            held = (
                getattr(self, "mamba_aligned_state_indices", None)
                if align_mode
                else None
            )
            rows = (
                restated.block_table_tensor.shape[0]
                if held is None
                else held.shape[0]
            )
            if rows != restated.num_reqs:
                raise ValueError(
                    f"concept clock states {restated.num_reqs} requests of "
                    f"{restated.num_actual_tokens} rows but provides {rows} "
                    f"state pages"
                )
        return super().build(
            common_prefix_len,
            restated,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )


class NCPConceptGDNBackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "NCP_CONCEPT_GDN"

    @staticmethod
    def get_builder_cls() -> type[NCPConceptGDNMetadataBuilder]:
        return NCPConceptGDNMetadataBuilder
