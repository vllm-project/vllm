# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.pcp_manager import PCPManager


class ZayaModelState(MambaHybridModelState):
    """Starts the single-forward draft-head prefetch right after the
    verify logits, so that it overlaps rejection sampling, and captures the
    FULL graphs of single-forward mixed steps (`ZayaMixedGraphs`)."""

    _num_verify_reqs = 0

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        self._num_verify_reqs = (
            input_batch.num_reqs if input_batch.num_draft_tokens else 0
        )
        return super().prepare_inputs(input_batch, req_states)

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = super().compute_sample_logits(hidden_states)
        prefetch = cast(Any, self.model).start_sf_draft_prefetch
        if prefetch is not None and self._num_verify_reqs:
            prefetch(self._num_verify_reqs)
        return logits

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        mixed_graphs = cast(Any, self.model).mixed_graphs
        if mixed_graphs is not None:
            # Captured against the previous KV cache (e.g. memory profiling's)
            mixed_graphs.release()

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
        pcp_manager: "PCPManager | None" = None,
    ) -> None:
        super().capture_inner_cudagraphs(
            input_buffers,
            block_tables,
            attn_groups,
            kv_cache_config,
            stream,
            pcp_manager=pcp_manager,
        )
        mixed_graphs = cast(Any, self.model).mixed_graphs
        if mixed_graphs is not None:
            mixed_graphs.capture(
                self, input_buffers, block_tables, attn_groups, kv_cache_config, stream
            )
