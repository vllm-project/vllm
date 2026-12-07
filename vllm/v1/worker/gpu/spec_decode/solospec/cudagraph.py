# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.utils import AttentionGroup


class SoloSpecCudaGraphManager(CudaGraphManager):
    """Captures the draft block forward, which runs the target's own layers
    with the draft's attention metadata."""

    def capture_draft(
        self,
        forward_fn: Callable,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        # [max_num_reqs]
        is_prefilling: torch.Tensor,
    ) -> None:
        """Captures `forward_fn`, the draft pass, for each uniform batch size,
        with dummy metadata of non-causal blocks."""

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
            if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                # Attention and Mamba run eagerly between the pieces, so the
                # capture needs no metadata, and a size need not hold blocks.
                return lambda cg_mode: forward_fn(
                    num_reqs, num_tokens, None, None, cg_mode
                )

            input_batch = InputBatch.make_dummy(num_reqs, num_tokens, input_buffers)
            # Dummy slots are padding, so the capture writes no KV.
            slot_mappings = block_tables.get_dummy_slot_mappings(num_tokens)
            attn_metadata = build_attn_metadata(
                attn_groups=attn_groups,
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                query_start_loc_gpu=input_batch.query_start_loc,
                query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np),
                max_query_len=num_tokens // num_reqs,
                seq_lens=input_batch.seq_lens,
                max_seq_len=max_model_len,
                block_tables=block_tables.get_dummy_block_tables(num_reqs),
                slot_mappings=slot_mappings,
                kv_cache_config=kv_cache_config,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                positions=input_buffers.positions[:num_tokens],
                is_prefilling=is_prefilling[:num_reqs],
                for_cudagraph_capture=True,
                causal=False,
            )
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, kv_cache_config
            )

            def forward(cg_mode: CUDAGraphMode) -> None:
                forward_fn(
                    num_reqs, num_tokens, attn_metadata, slot_mappings_by_layer, cg_mode
                )

            return forward

        self.capture(create_forward_fn, "Capturing SoloSpec CUDA graphs")
