# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3's specialized GQA DSpark drafter with this package's collectives
(`comm.build`) and sharded Markov sampling (`markov.sample_sequential`)."""

from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import linears
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.gqa import (
    DRAFT_ARCH,
    SpecializedQwen3DSparkForCausalLM,
)

from . import comm, markov

__all__ = ["DRAFT_ARCH", "ErgoQwen3DSparkForCausalLM"]


class ErgoQwen3DSparkForCausalLM(SpecializedQwen3DSparkForCausalLM):
    def sample_sequential(self, speculator, num_reqs, head_hidden) -> bool:
        return markov.sample_sequential(speculator, self, num_reqs, head_hidden)

    def process_weights_after_loading(self) -> None:
        """K3's `_after_loading` with this package's collectives."""
        from vllm.distributed import get_tp_group
        from vllm.logger import init_logger

        Qwen3DSparkForCausalLM.process_weights_after_loading(self)
        backbone = self.model
        n = linears.install(backbone)
        weight = backbone._fused_kv_weight
        if weight is not None and backbone._fused_kv_bias is None:
            gemm = linears.DraftGemm(weight)
            if gemm.eligible:
                backbone._context_kv_gemm = gemm
                n += 1
        tp = get_tp_group()
        drafter_comm = comm.build(self, tp)
        if drafter_comm is not None:
            if hasattr(type(backbone.fc), "comm"):
                backbone.fc.comm = drafter_comm
            self._drafter_comm = drafter_comm
            backbone._comm, backbone._tp = drafter_comm, tp
        init_logger(__name__).info_once(
            "Ergo GQA DSpark drafter: %d linears on DraftGemm, collectives %s",
            n,
            "mailbox" if drafter_comm is not None else "stock",
        )
