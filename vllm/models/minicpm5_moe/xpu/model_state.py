# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniCPM5's model-owned runner state."""

from functools import partial
from typing import TYPE_CHECKING

import torch

from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from .specialized_decode.config import configure

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator


def _active_xpu_capture_stream(
    microbatch_stream: torch.xpu.Stream | None, desc: BatchExecutionDescriptor
) -> torch.xpu.Stream:
    if desc.num_ubatches > 1:
        assert microbatch_stream is not None
        return microbatch_stream
    return torch.xpu.current_stream()


def _bind_capture_stream(manager: CudaGraphManager) -> None:
    # Both profiling and serving create fresh graph managers. The XPU stream
    # context does not maintain the CUDA thread-local stream cache.
    ubatches = manager.ubatch_runner
    manager._capture_stream = partial(  # type: ignore[method-assign]
        _active_xpu_capture_stream,
        ubatches.capture_stream if ubatches is not None else None,
    )


def _filter_mono_cudagraph(
    batch: "BatchReqState",
    descriptor: BatchExecutionDescriptor,
    max_mono_rows: int,
) -> BatchExecutionDescriptor:
    if (
        batch.has_prefill
        and descriptor.cg_mode == CUDAGraphMode.FULL
        and descriptor.num_tokens <= max_mono_rows
    ):
        # One-token prefill can select a decode graph. A small token-keyed
        # FULL graph can also contain mono, bypassing the forward guard.
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=batch.num_tokens,
            num_reqs=len(batch.req_ids),
            num_active_loras=descriptor.num_active_loras,
            num_ubatches=descriptor.num_ubatches,
        )
    return descriptor


class MiniCPM5XpuModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.dspark_draft = None
        config = configure(vllm_config)
        assert config is not None
        from .specialized_decode.decode import SpecializedDecode

        spec = vllm_config.speculative_config
        draft_slots = 0
        if (
            spec is not None
            and spec.method == "dspark"
            and spec.num_speculative_tokens == 7
            and spec.draft_parallel_config.tensor_parallel_size == config.tp
        ):
            draft_slots = spec.draft_model_config.hf_config.num_hidden_layers
        self.decode = SpecializedDecode(model.model, config, draft_slots)
        self.decode.attach(model.model)
        self.filters_local_cudagraphs = True
        self._max_mono_graph_rows = max(self.decode.rows)

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self.decode.bind_caches()
        if self.dspark_draft is not None:
            self.dspark_draft.bind_caches()

    def configure_cudagraphs(
        self,
        manager: "ModelCudaGraphManager",
        speculator: "BaseSpeculator | None",
    ) -> None:
        _bind_capture_stream(manager)
        if not self.decode.draft_slots:
            return

        from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

        from .specialized_decode.draft import DraftMono
        from .specialized_decode.markov import PrunedMarkovSampler

        if not isinstance(speculator, DSparkSpeculator):
            return
        draft_manager = speculator.query_cudagraph_manager
        if draft_manager is not None:
            _bind_capture_stream(draft_manager)
        draft_model = speculator.model
        if self.dspark_draft is not None or not isinstance(
            draft_model, Qwen3DSparkForCausalLM
        ):
            return

        self.dspark_draft = DraftMono(
            draft_model.model,
            self.decode,
            self.decode.config.max_context_len,
            self.max_num_reqs,
            tp=self.decode.config.tp,
        )
        self.dspark_draft.attach(draft_model.model)
        sampler = PrunedMarkovSampler.from_model(draft_model)
        if sampler is not None:
            draft_model.sample_sequential = sampler

    def filter_local_cudagraph(
        self,
        batch: "BatchReqState",
        descriptor: BatchExecutionDescriptor,
    ) -> BatchExecutionDescriptor:
        return _filter_mono_cudagraph(batch, descriptor, self._max_mono_graph_rows)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        draft_tokens = self.decode.config.speculative_tokens
        eligible = not input_batch.has_prefill and bool(
            (
                (input_batch.num_scheduled_tokens >= 1)
                & (input_batch.num_scheduled_tokens <= 1 + draft_tokens)
            ).all()
        )
        for item in metadata.values():
            item.minicpm5_decode_eligible = eligible
            item.minicpm5_verify_eligible = eligible and draft_tokens > 0
        return metadata

    def compute_sample_logits(self, hidden_states):
        logits = super().compute_sample_logits(hidden_states)
        self.decode.after_step()
        return logits
