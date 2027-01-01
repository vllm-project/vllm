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

    kv_only_map: dict[BatchExecutionDescriptor, SpeculatorBatchDescriptor] | None = None

    def _dynamic_schedule(self) -> list[int]:
        spec = self.vllm_config.speculative_config
        assert spec is not None
        return build_dynamic_sd_schedule_lookup(
            spec.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=self.max_num_reqs,
            vllm_num_speculative_tokens=self.vllm_config.num_speculative_tokens,
        )

    def add_kv_only_graphs(self) -> None:
        """Register one-token draft prefill variants without changing dispatch."""
        if self.kv_only_map is not None or 1 not in self.decode_max_reqs:
            return
        spec = self.vllm_config.speculative_config
        if not self.vllm_config.num_spec_tokens_for_verification or spec is None:
            return

        # DP padding and runtime fallback can select K=0 outside the local tier.
        schedule = None
        if (
            self.dp_size == 1
            and spec.uses_dynamic_speculative_decoding()
            and getattr(spec, "enable_realized_tau_fallback", False) is not True
        ):
            schedule = self._dynamic_schedule()
        # Look up the padded descriptor for each actual batch size. A bucket
        # can straddle a tier boundary even if its upper endpoint has K > 0.
        reachable = {
            desc
            for (q, _, _), table in self._decode_descs.items()
            if q == 1
            for n, desc in enumerate(table)
            if n and (schedule is None or schedule[n] == 0)
        }
        full = self._capture_descs.get(CUDAGraphMode.FULL, [])
        self.kv_only_map = {
            desc: SpeculatorBatchDescriptor(**vars(desc), num_speculative_tokens=0)
            for desc in full
            if desc in reachable
        }
        if self.kv_only_map:
            full.extend(self.kv_only_map.values())
            full.sort(key=lambda desc: desc.num_tokens, reverse=True)

    def run_prefill_graph(
        self, desc: BatchExecutionDescriptor, num_speculative_tokens: int
    ) -> None:
        # The first step back into drafting can also have one input token.
        if num_speculative_tokens == 0 and self.kv_only_map:
            desc = self.kv_only_map.get(desc, desc)
        self.run_fullgraph(desc)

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
        if specialize_spec_tokens:
            dense_schedule = self._dynamic_schedule()
            # K follows the unpadded scheduled request count, so one graph
            # size can need several widths.
            reachable = {
                (desc, k)
                for table in self._decode_descs.values()
                for desc, k in zip(table, dense_schedule)
                if k > 1
            }
            widths = sorted(set(dense_schedule), reverse=True)
            self._capture_descs = {
                mode: [
                    SpeculatorBatchDescriptor(**vars(desc), num_speculative_tokens=k)
                    for desc in descs
                    for k in widths
                    if (desc, k) in reachable
                ]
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

            forward_kwargs: dict[str, int | bool] = {}
            if isinstance(desc, SpeculatorBatchDescriptor):
                k = desc.num_speculative_tokens
                if k == 0:
                    forward_kwargs["skip_sample"] = True
                else:
                    forward_kwargs["num_speculative_steps"] = k
            return lambda cg_mode: forward_fn(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cg_mode,
                **forward_kwargs,
            )

        super().capture(create_forward_fn, progress_bar_desc)
