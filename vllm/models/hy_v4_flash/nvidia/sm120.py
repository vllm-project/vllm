# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4-flash sparse and sliding MLA through FlashInfer's SM120 kernels.

Capability 12 (RTX 50, RTX PRO Blackwell, DGX Spark) has no FlashMLA. FlashInfer's
SM120 sparse MLA decode kernel has the same layout Hy4-flash uses (latent 512 +
rotary 64, packed fp8_ds_mla rows, top-k 512 and 2048) and takes a per-head sink.
"""

from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
)


class FlashSM120Impl(FlashInferMLASparseSM120Impl):
    # The causal window comes from FlashWindowIndexer's indices, not the kernel.
    supports_indexed_sliding_window = True


class FlashSM120SparseBackend(FlashInferMLASparseSM120Backend):
    @staticmethod
    def get_impl_cls():
        return FlashSM120Impl

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False


class FlashSM120SWABackend(FlashSM120SparseBackend):
    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True
