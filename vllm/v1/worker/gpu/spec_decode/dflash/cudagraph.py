# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Mapping
from typing import Any

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import graph_capture
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    AttentionState,
    BatchExecutionDescriptor,
    CudaGraphManager,
    capture_pool,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.utils import AttentionGroup


def _prepare_dflash_inputs_to_capture(
    num_reqs: int,
    num_tokens: int,
    input_buffers: InputBuffers,
    block_tables: BlockTables,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    skip_attn: bool,
    causal: bool | Mapping[int, bool],
) -> AttentionState:
    input_batch = InputBatch.make_dummy(num_reqs, num_tokens, input_buffers)
    input_block_tables = block_tables.get_dummy_block_tables(num_reqs)
    slot_mappings = block_tables.get_dummy_slot_mappings(num_tokens)
    slot_mappings_by_layer = build_slot_mappings_by_layer(
        slot_mappings, kv_cache_config
    )

    attn_metadata = None
    if not skip_attn:
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        if block_tables.cp_size > 1:
            input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
                input_buffers.dcp_local_seq_lens,
                input_batch.seq_lens,
                input_batch.num_reqs,
                block_tables.cp_size,
                block_tables.cp_rank,
                block_tables.cp_interleave,
                num_reqs_padded=input_batch.num_reqs_after_padding,
            )
        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=num_tokens // num_reqs,
            seq_lens=input_batch.seq_lens,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            max_seq_len=max_model_len,
            block_tables=input_block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            for_cudagraph_capture=True,
            causal=causal,
        )
    return AttentionState(attn_metadata, slot_mappings_by_layer)


class DFlashCudaGraphManager(CudaGraphManager):
    """DFlash CudaGraphManager for the parallel-drafting query forward,
    building its own attention metadata from scratch."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Optional lightweight head graphs owned alongside the shared backbone
        # graphs so profiling teardown, elastic EP release, and shutdown drop
        # every graph in the pool together.
        self.tree_head_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.chain_head_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def clear_head_graphs(self) -> None:
        self.tree_head_graphs.clear()
        self.chain_head_graphs.clear()

    def release_graphs(self) -> None:
        self.clear_head_graphs()
        super().release_graphs()

    def _capture_single_head(
        self,
        fn: Callable[[int], None],
        num_reqs: int,
        cap_stream: torch.cuda.Stream,
    ) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        with (
            capture_pool(self.pool, self.vllm_config) as pool,
            torch.cuda.graph(graph, pool, stream=cap_stream),
        ):
            fn(num_reqs)
        return graph

    def capture_head_graphs(
        self,
        req_buckets: list[int],
        run_tree_fn: Callable[[int], None],
        run_chain_fn: Callable[[int], None],
    ) -> None:
        """Warm up and capture lightweight TREE and CHAIN head subgraphs on
        this manager's stream and memory pool so graph-manager subclasses can
        wrap both warmup and capture in their own graph/communicator context."""
        self.clear_head_graphs()
        if not req_buckets:
            return
        # Warm up both heads eagerly at the largest and smallest request
        # buckets so kernels and GEMM workspaces initialize outside capture.
        max_reqs = max(req_buckets)
        min_reqs = min(req_buckets)
        run_tree_fn(max_reqs)
        run_chain_fn(max_reqs)
        if min_reqs != max_reqs:
            run_tree_fn(min_reqs)
            run_chain_fn(min_reqs)
        torch.accelerator.synchronize()

        new_tree: dict[int, torch.cuda.CUDAGraph] = {}
        new_chain: dict[int, torch.cuda.CUDAGraph] = {}
        with graph_capture(self.device, self.capture_stream) as context:
            cap_stream = context.stream
            for num_reqs in req_buckets:
                new_tree[num_reqs] = self._capture_single_head(
                    run_tree_fn, num_reqs, cap_stream
                )
                new_chain[num_reqs] = self._capture_single_head(
                    run_chain_fn, num_reqs, cap_stream
                )
        self.tree_head_graphs = new_tree
        self.chain_head_graphs = new_chain

    def replay_head_graph(self, is_chain: bool, num_graph_reqs: int) -> bool:
        """Replay a captured head subgraph if present; return True if replayed."""
        graphs = self.chain_head_graphs if is_chain else self.tree_head_graphs
        if (g := graphs.get(num_graph_reqs)) is not None:
            g.replay()
            return True
        return False

    def capture(
        self,
        forward_fn: Callable,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        causal: bool | Mapping[int, bool],
        prepare_forward: Callable[[int, dict[str, Any] | None], None],
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
        """`prepare_forward(num_reqs, attn_metadata)` is captured ahead of the
        query forward."""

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
            attn_state = _prepare_dflash_inputs_to_capture(
                num_reqs,
                num_tokens,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                max_model_len,
                skip_attn=(desc.cg_mode == CUDAGraphMode.PIECEWISE),
                causal=causal,
            )
            attn_metadata, slot_mappings = attn_state

            def forward(cg_mode: CUDAGraphMode) -> None:
                prepare_forward(num_reqs, attn_metadata)
                forward_fn(
                    num_reqs,
                    num_tokens,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cg_mode,
                )

            return forward

        super().capture(create_forward_fn, progress_bar_desc)
