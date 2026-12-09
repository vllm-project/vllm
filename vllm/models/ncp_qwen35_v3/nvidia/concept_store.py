# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-owned paged storage for per-request concept vectors and predictor banks.

Purpose and Design
------------------
Registers ``NCP_CONCEPT_STATE`` as a Mamba-style state backend and exposes
``NCPConceptStore`` as a zero-compute ``MambaBase`` module declaring two per-page
state tensors: ``(hidden,)`` for the latest closed concept and ``(bank, hidden)``
for the predictor bank. Because the engine owns these pages under
``mamba_cache_mode="align"``, block-boundary checkpoints and prefix-cache hits
automatically share and migrate stored concepts alongside KV and GDN state.

Partial chunk accumulators remain per-request-seat in ``ChunkAccumulator``
because every Mamba block boundary is a multiple of ``concept_stride`` (phase 0),
where any carried partial sum is discarded on the next token.

Public Components
-----------------
- ``CONCEPT_STATE``: Backend registration name (``"NCP_CONCEPT_STATE"``).
- ``NCPConceptStateMetadataBuilder``: Copies ``mamba_aligned_state_indices`` for
  live requests into ``store.pages`` (leaving padded rows on null page ``0``) and
  declares ``AttentionCGSupport.ALWAYS``.
- ``NCPConceptStateBackend``: Registered Mamba backend returning
  ``NCPConceptStateMetadataBuilder``.
- ``NCPConceptStore(hidden, bank, dtype, prefix="")``: ``MambaBase`` layer
  holding ``kv_cache`` ``(concept_pages, bank_pages)`` and ``pages`` ``[max_seqs + 1]``.
- ``concept_state_copy_funcs()``: Returns ``(get_temporal_copy_spec, get_temporal_copy_spec)``
  for aligned Mamba block-boundary state copies.

Usage
-----
::

    store = NCPConceptStore(hidden=4096, bank=5, dtype=torch.bfloat16, prefix="concept_store")
    concept_pages, bank_pages = store.kv_cache
    active_pages = store.pages[:num_rows]
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.registry import (
    MambaAttentionBackendEnum,
    register_backend,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

logger = init_logger(__name__)

CONCEPT_STATE = "NCP_CONCEPT_STATE"


class NCPConceptStateMetadataBuilder(AttentionMetadataBuilder):
    """Populates ``NCPConceptStore.pages`` with each live request's aligned page."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
    mamba_aligned_state_indices: torch.Tensor | None = None

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        context = vllm_config.compilation_config.static_forward_context
        self.store: NCPConceptStore = context[layer_names[0]]

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> None:
        indices = self.mamba_aligned_state_indices
        if indices is None:
            if self.kv_cache_spec.mamba_cache_mode == "align":
                raise RuntimeError(
                    "concept store requires mamba_aligned_state_indices in "
                    f"'align' cache mode (got {self.kv_cache_spec.mamba_cache_mode})"
                )
            indices = common_attn_metadata.block_table_tensor
        live = len(common_attn_metadata.req_idx)
        if indices.shape[0] < live:
            raise ValueError(
                f"received {indices.shape[0]} state indices for {live} live requests"
            )
        self.store.pages.zero_()
        self.store.pages[:live].copy_(indices[:live, 0])

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> None:
        """Point all dummy capture rows at null page 0."""
        self.store.pages.zero_()


@register_backend(CONCEPT_STATE, is_mamba=True)
class NCPConceptStateBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return CONCEPT_STATE

    @staticmethod
    def get_builder_cls() -> type[NCPConceptStateMetadataBuilder]:
        return NCPConceptStateMetadataBuilder


class NCPConceptStore(nn.Module, MambaBase):
    """Zero-compute Mamba layer declaring engine-managed concept and bank pages."""

    def __init__(
        self,
        hidden: int,
        bank: int,
        dtype: torch.dtype,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.bank = bank
        self.dtype = dtype
        self.prefix = prefix
        config = get_current_vllm_config()
        device = config.device_config.device
        self.cache_mode = config.cache_config.mamba_cache_mode
        self.stride = config.model_config.concept_stride
        self.kv_cache: tuple[torch.Tensor, ...] = (
            torch.zeros((1, hidden), dtype=dtype, device=device),
            torch.zeros((1, bank, hidden), dtype=dtype, device=device),
        )
        self.pages = torch.zeros(
            config.scheduler_config.max_num_seqs + 1,
            dtype=torch.long,
            device=device,
        )
        context = config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        logger.info(
            "concept store bound to %d pages of %s and %s",
            self.kv_cache[0].shape[0],
            tuple(self.kv_cache[0].shape[1:]),
            tuple(self.kv_cache[1].shape[1:]),
        )

    def get_state_shape(self) -> Iterable[tuple[int, ...]]:
        return ((self.hidden,), (self.bank, self.hidden))

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return (self.dtype, self.dtype)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum[CONCEPT_STATE]

    def get_prefill_checkpoint_alignment(self) -> int | None:
        """Export checkpoints only at chunk boundaries (multiples of stride)."""
        return self.stride if self.cache_mode == "align" else None

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        stride = vllm_config.model_config.concept_stride
        block = vllm_config.cache_config.mamba_block_size
        if (
            vllm_config.cache_config.mamba_cache_mode == "align"
            and block is not None
            and block % stride
        ):
            raise ValueError(
                f"mamba_block_size {block} must be a multiple of concept_stride {stride}"
            )
        return super().get_kv_cache_spec(vllm_config)

    def forward(self, *args, **kwargs):
        raise AssertionError("NCPConceptStore declares state only and has no forward pass")


def concept_state_copy_funcs():
    """Return temporal copy specs for the concept and bank state tensors."""
    return (get_temporal_copy_spec,) * 2
