# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import build_dynamic_sd_schedule_lookup
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.utils import AttentionGroup


@dataclass(frozen=True)
class SpeculatorBatchDescriptor(BatchExecutionDescriptor):
    num_speculative_tokens: int = 0


class SpeculatorCudaGraphManager(CudaGraphManager):
    """CudaGraphManager for draft prefill and decode.

    Builds fresh dummy inputs and attention metadata for every warmup and
    capture pass so that the contents of the shared persistent buffers
    (e.g. query_start_loc, seq_lens, FA3 scheduler metadata) always match
    the batch descriptor being captured. Reusing metadata built during an
    earlier capture would execute kernels with stale buffer contents.
    """

    def specialize_spec_tokens(
        self, desc: BatchExecutionDescriptor, num_speculative_tokens: int
    ) -> BatchExecutionDescriptor:
        if desc.cg_mode != CUDAGraphMode.FULL or desc in self.graphs:
            return desc
        desc = SpeculatorBatchDescriptor(
            **vars(desc), num_speculative_tokens=num_speculative_tokens
        )
        return (
            desc if desc in self.graphs else replace(desc, cg_mode=CUDAGraphMode.NONE)
        )

    def capture(
        self,
        forward_fn: Callable,
        model_state: ModelState,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        progress_bar_desc: str = "Capturing CUDA graphs",
        specialize_spec_tokens: bool | None = None,
        slot_mappings_buffer: torch.Tensor | None = None,
    ) -> None:
        capture_descs = None
        # Only draft decode sets this flag. False means no per-K graphs,
        # while prefill and multi-module MTP leave it unset.
        spec = (
            self.vllm_config.speculative_config
            if specialize_spec_tokens is not None
            else None
        )
        if (
            spec is not None
            and spec.uses_dynamic_speculative_decoding()
            # Adaptive verification profiles dummy batches at the maximum K.
            and (specialize_spec_tokens or not spec.enable_adaptive_verification)
        ):
            dense_schedule = build_dynamic_sd_schedule_lookup(
                spec.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=self.max_num_reqs,
                vllm_num_speculative_tokens=self.vllm_config.num_speculative_tokens,
            )
            # K follows the unpadded scheduled request count, so one graph
            # size can need several widths.
            reachable = {
                (desc, k)
                for table in self._decode_descs.values()
                for desc, k in zip(table, dense_schedule)
                if k > 1
            }
            if specialize_spec_tokens:
                widths = sorted(set(dense_schedule), reverse=True)
                capture_descs = {
                    mode: [
                        SpeculatorBatchDescriptor(
                            **vars(desc), num_speculative_tokens=k
                        )
                        for desc in descs
                        for k in widths
                        if (desc, k) in reachable
                    ]
                    for mode, descs in self._capture_descs.items()
                }
            else:
                # Prefill produces the first draft. Larger K values all
                # replay the same single-step graph for this padded size.
                needed = {desc for desc, _ in reachable}
                capture_descs = {
                    mode: [desc for desc in descs if desc in needed]
                    for mode, descs in self._capture_descs.items()
                }

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.dummy_num_reqs(self.max_num_reqs)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                if self.dp_size > 1
                else None
            )
            attn_metadata, slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,
                max_query_len=desc.max_query_len or desc.uniform_token_count,
                slot_mappings_buffer=slot_mappings_buffer,
            )

            forward_kwargs = {}
            if specialize_spec_tokens is not None:
                forward_kwargs["num_speculative_steps"] = (
                    desc.num_speculative_tokens
                    if isinstance(desc, SpeculatorBatchDescriptor)
                    else self.vllm_config.num_speculative_tokens
                )
            return lambda cg_mode: forward_fn(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cg_mode,
                **forward_kwargs,
            )

        super().capture(
            create_forward_fn, progress_bar_desc, capture_descs=capture_descs
        )
