# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import (
    build_dynamic_prefill_schedule_lookup,
    build_dynamic_sd_schedule_lookup,
)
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
        specialize_spec_tokens: bool = False,
        slot_mappings_buffer: torch.Tensor | None = None,
    ) -> None:
        capture_descs = None
        if specialize_spec_tokens:
            plan = self.prepare_capture()
            speculative_config = self.vllm_config.speculative_config
            assert speculative_config is not None
            max_k = self.vllm_config.num_speculative_tokens
            if speculative_config.num_speculative_tokens_per_batch_size is not None:
                batch_schedule = build_dynamic_sd_schedule_lookup(
                    speculative_config.num_speculative_tokens_per_batch_size,
                    vllm_max_batch_size=self.max_num_reqs,
                    vllm_num_speculative_tokens=max_k,
                )
            else:
                batch_schedule = [0] + [max_k] * self.max_num_reqs

            if speculative_config.num_speculative_tokens_per_prefill_tokens is not None:
                scheduler_config = self.vllm_config.scheduler_config
                max_num_batched_tokens = (
                    scheduler_config.max_num_scheduled_tokens
                    if scheduler_config.max_num_scheduled_tokens is not None
                    else scheduler_config.max_num_batched_tokens
                )
                prefill_caps = set(
                    build_dynamic_prefill_schedule_lookup(
                        speculative_config.num_speculative_tokens_per_prefill_tokens,
                        vllm_num_speculative_tokens=max_k,
                        max_num_batched_tokens=max_num_batched_tokens,
                    ).caps
                )
            else:
                prefill_caps = {max_k}

            # K follows the unpadded scheduled request count and step prefill
            # tokens (min(k_batch, k_prefill)), so one graph size can need
            # several widths.
            reachable = {
                (
                    plan.match(n, n, uniform_token_count=1, effective_num_loras=0),
                    k_eff,
                )
                for n, k_batch in enumerate(batch_schedule)
                for k_prefill in prefill_caps
                if (k_eff := min(k_batch, k_prefill)) > 1
            }
            widths = sorted({k for _, k in reachable}, reverse=True)
            capture_descs = {
                mode: [
                    SpeculatorBatchDescriptor(**vars(desc), num_speculative_tokens=k)
                    for desc in descs
                    for k in widths
                    if (desc, k) in reachable
                ]
                for mode, descs in plan.capture_descs.items()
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
            # Only draft decode takes num_speculative_steps. Draft prefill can also
            # have query length 1 when verification is disabled.
            if (
                self.decode_query_len == 1
                and self.vllm_config.num_spec_tokens_for_verification > 0
            ):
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
