# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core hooks of the Kimi K3 `sm107_specialized` prefill backend.

`vllm.v1.specialized_backend.selection` imports this module (and reads `PLUGIN`)
only when `prefill_backend=sm107_specialized` is selected."""

from __future__ import annotations

from typing import Any

from vllm.v1.specialized_backend.plugin import SpecializedBackendPlugin
from vllm.v1.specialized_backend.selection import SM107_SPECIALIZED

OWNER = f"kimi_k3.{SM107_SPECIALIZED}.prefill"


class KimiK3SpecializedPrefillPlugin(SpecializedBackendPlugin):
    name = OWNER

    def register_attention_impls(self, vllm_config: Any) -> None:
        """Fill the prefill registration slots. Each implementation decides per
        layer and per call; every layer, shape and dtype it declines keeps the
        stock kernel.

        - FlashInferMLASparseBackend's prefill KV insert: the HBM-rate FP8 MLA
          insert (`kv_insert.layer_covered`).
        - FlashInferMLASparseBackend's prefill sparse MLA: the sm_107 96-head
          kernel on calls of `mla.MIN_ROWS` rows and more
          (`mla.bind_prefill_sparse_mla`).
        - MLAAttention's fused W_UK query: those calls' FP8 query in one GEMM
          pass (`mla.fused_uk_query`).
        - SparseAttnIndexer's prefill step: the fused MXFP4 selective indexer
          with exact top-k (`indexer_step`).
        """
        from vllm.model_executor.layers.attention.mla_attention import MLAAttention
        from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
        from vllm.models.kimi_k3.nvidia.specialized_prefill import (
            indexer_step,
            kv_insert,
            mla,
        )
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
            FlashInferMLASparseTRTLLMBackend,
        )

        FlashInferMLASparseTRTLLMBackend.register_prefill_kv_insert(
            kv_insert.make_slot_impl(vllm_config), owner=OWNER
        )
        FlashInferMLASparseTRTLLMBackend.register_prefill_impl(
            mla.bind_prefill_sparse_mla, owner=OWNER
        )
        MLAAttention.register_fused_uk_query(mla.fused_uk_query, owner=OWNER)
        SparseAttnIndexer.register_prefill_indexer_step(
            indexer_step.make_slot_impl(), owner=OWNER
        )


PLUGIN = KimiK3SpecializedPrefillPlugin()
