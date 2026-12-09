# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs of the attention metadata builds of FULL decode steps.

A FULL CUDA graph replays the forward only: before every replay the runner
still builds the attention metadata on the host, which refreshes the persistent
buffers the graph reads. For small decode batches that build costs about as
much as the replay. `AttnMetadataCudaGraphs` records, during CUDA graph
capture, the build of every uniform decode batch shape that a FULL decode graph
serves, and replays it on the steps of that shape, restoring the backend
instances' step state captured with it. A step of a shape without a recording builds its
metadata eagerly.

The specialized decode records the builds of its FlashInfer backends; SM80 and
SM90 record those of their own SWA and indexer backends and of the stock
FlashMLA and indexer backends they keep (`DeepseekV41MetadataGraphModelState`).
"""

from collections.abc import Callable, Sequence
from functools import cache
from typing import Any

import torch

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.compilation import (
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.logger import init_logger
from vllm.models.deepseek_v41.compressor import CompressorBackend
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekSparseSWAFlashInferBackend,
    DeepseekV4FlashInferMLASparseBackend,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLABackend,
    FlashMLAMegaAttnBackend,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.mla.indexer import DeepseekV41IndexerBackend
from vllm.v1.attention.backends.mla.sparse_indexer import (
    DeepseekV41SparseIndexerBackend,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


@cache
def _recordable_backends() -> frozenset[type[AttentionBackend]]:
    """Backends whose prepare() of a uniform decode batch launches only
    capture-safe work (no device-to-host reads, no pageable host-to-device
    copies) into persistent buffers, with host arguments set by the batch shape.

    The SM80 and SM90 backends are imported here, not at module load: their
    modules load CuTe DSL kernels, which need `cuda.bindings` and `cutlass`.
    """
    from ..ampere.attention import AmpereSparseMLABackend, AmpereSWABackend
    from ..ampere.indexer_metadata import AmpereIndexerBackend
    from ..hopper.attention import HopperSWABackend
    from ..hopper.indexer_metadata import HopperIndexerBackend

    return frozenset(
        {
            AmpereIndexerBackend,
            AmpereSparseMLABackend,
            AmpereSWABackend,
            CompressorBackend,
            DeepseekSparseSWAFlashInferBackend,
            DeepseekV41IndexerBackend,
            DeepseekV41SparseIndexerBackend,
            DeepseekV4FlashInferMLASparseBackend,
            DeepseekV4FlashMLABackend,
            FlashMLAMegaAttnBackend,
            HopperIndexerBackend,
            HopperSWABackend,
        }
    )


# Recordable backends that only read their block table: on a table that other
# backends clamp in place, they build on branches of their own once those have.
_BLOCK_TABLE_READERS = frozenset({DeepseekV41SparseIndexerBackend})

GraphKey = tuple[int, int, int, int]
# A metadata build branch: (KV-cache group index, attention group) pairs.
Branch = list[tuple[int, AttentionGroup]]
# Builds the metadata of the attention groups it is given.
BuildFn = Callable[[list[list[AttentionGroup]]], dict[str, AttentionBackend]]
# The step state a recorded build left on each backend instance.
InstanceStates = list[tuple[AttentionBackend, dict[str, Any]]]


class AttnMetadataCudaGraphs:
    """Records attention metadata builds by graph key during CUDA graph
    capture, and replays them.

    Each key is built once eagerly, warming lazy allocations, kernel
    compilation and per-stream library state, then recorded with the metadata
    it returns and the step state it leaves on the backend instances, which
    later builds overwrite and a replay restores. The graphs write the
    backends' buffers at their capture-time addresses: every capture releases
    and records them again.
    """

    def __init__(self, vllm_config: VllmConfig, decode_query_len: int) -> None:
        self._vllm_config = vllm_config
        self._decode_query_len = decode_query_len
        self._graphs: dict[
            GraphKey,
            tuple[torch.cuda.CUDAGraph, dict[str, AttentionBackend], InstanceStates],
        ] = {}
        self._side_streams: list[torch.cuda.Stream] = []
        self._recordable: bool | None = None

    @staticmethod
    def key(input_batch: InputBatch, cudagraph_mode: CUDAGraphMode) -> GraphKey | None:
        """The graph key of a step whose metadata build can be recorded, or None.

        Only FULL steps of uniform decodes qualify; their key fixes every host
        value the build reads. Under adaptive verification (`max_query_len`
        set) the device splits the drafts, so the host query lengths are only
        bounds.
        """
        if (
            cudagraph_mode != CUDAGraphMode.FULL
            or input_batch.has_prefill
            or input_batch.max_query_len is not None
        ):
            return None
        query_lens = input_batch.num_scheduled_tokens[: input_batch.num_reqs]
        if not (query_lens == query_lens[0]).all():
            return None
        return (
            input_batch.num_reqs,
            input_batch.num_reqs_after_padding,
            input_batch.num_tokens,
            input_batch.num_tokens_after_padding,
        )

    def capture_keys(self) -> list[GraphKey]:
        """The keys of the decode steps the FULL decode graphs serve, largest
        first.

        The graphs are the ones `CudaGraphManager` captures, and a step runs
        the smallest graph that holds its requests. Under dynamic speculative
        decoding only the widest query length is recorded; steps of the
        narrower tiers build their metadata eagerly.
        """
        config = self._vllm_config.compilation_config
        query_len = self._decode_query_len
        max_reqs = self._vllm_config.get_decode_cudagraph_query_lens(query_len).get(
            query_len, 0
        )
        graph_reqs = [
            n
            for n, _ in decode_cudagraph_capture_shapes(
                config.decode_cudagraph_capture_request_sizes or (),
                {query_len: max_reqs},
                decode_cudagraph_capture_max_tokens(config),
            )
        ]
        keys: list[GraphKey] = []
        num_reqs = 1
        for padded in graph_reqs:
            keys += [
                (n, padded, n * query_len, padded * query_len)
                for n in range(num_reqs, padded + 1)
            ]
            num_reqs = padded + 1
        return keys[::-1]

    def can_record(self, attn_groups: list[list[AttentionGroup]]) -> bool:
        """Whether every backend of `attn_groups` is recordable."""
        if self._recordable is None:
            self._recordable = all(
                type(group.instances[0]) in _recordable_backends()
                for groups in attn_groups
                for group in groups
            )
        return self._recordable

    def capture(
        self,
        key: GraphKey,
        attn_groups: list[list[AttentionGroup]],
        block_tables: Sequence[torch.Tensor],
        build_fn: BuildFn,
    ) -> dict[str, AttentionBackend]:
        """Record the build of `key` in the global CUDA graph pool, which the
        FULL forward graphs and memory profiling use; returns its backends."""
        self._forked_build(attn_groups, block_tables, build_fn)
        graph = torch.cuda.CUDAGraph()
        with (
            capture_pool(
                current_platform.get_global_graph_pool(), self._vllm_config
            ) as pool,
            torch.cuda.graph(graph, pool),
        ):
            attn_backends = self._forked_build(attn_groups, block_tables, build_fn)
        instances = {id(backend): backend for backend in attn_backends.values()}
        states = [(backend, dict(vars(backend))) for backend in instances.values()]
        self._graphs[key] = (graph, attn_backends, states)
        return attn_backends

    def replay(self, key: GraphKey) -> dict[str, AttentionBackend] | None:
        """Replay the build of `key` and return its backends, or None if the
        key was not recorded."""
        entry = self._graphs.get(key)
        if entry is None:
            logger.warning_once(
                "DeepSeek-V4.1: a FULL decode step has no recorded "
                "attention-metadata build; building it eagerly."
            )
            return None
        graph, attn_backends, states = entry
        graph.replay()
        for instance, state in states:
            vars(instance).update(state)
        return attn_backends

    def _forked_build(
        self,
        attn_groups: list[list[AttentionGroup]],
        block_tables: Sequence[torch.Tensor],
        build_fn: BuildFn,
    ) -> dict[str, AttentionBackend]:
        """Build the attention groups as concurrent branches on side streams.

        The groups share only read-only inputs, with two exceptions. The sparse
        MLA and compressor backends clamp their block table in place, so the
        groups of one block table storage build on one branch, in serial order;
        the groups that only read the table (`_BLOCK_TABLE_READERS`) then
        build on branches of their own, each started after that branch. And
        the first group that needs the token-to-request map builds it into its
        own buffer, which later groups reuse. Each branch builds its own map;
        the serial build's producer is also the first of its branch to need
        one, so it fills the buffer that the FULL forward graphs read.
        """
        tables: dict[int, tuple[Branch, Branch]] = {}
        for i, groups in enumerate(attn_groups):
            if groups:
                storage = block_tables[i].untyped_storage().data_ptr()
                writers, readers = tables.setdefault(storage, ([], []))
                for group in groups:
                    reads = type(group.instances[0]) in _BLOCK_TABLE_READERS
                    (readers if reads else writers).append((i, group))
        # Each branch with the index of the branch it starts after, if any.
        branches: list[tuple[Branch, int | None]] = []
        for writers, readers in tables.values():
            after = None
            if writers:
                after = len(branches)
                branches.append((writers, None))
            branches += [([reader], after) for reader in readers]
        if len(branches) < 2:
            return build_fn(attn_groups)
        # Reused, so a warm-up creates per-stream state (e.g. DeepGEMM's) on the
        # streams its capture records.
        while len(self._side_streams) < len(branches):
            self._side_streams.append(torch.cuda.Stream())
        main_stream = current_stream()
        built: dict[str, AttentionBackend] = {}
        for stream, (branch, after) in zip(self._side_streams, branches):
            stream.wait_stream(
                main_stream if after is None else self._side_streams[after]
            )
            with torch.cuda.stream(stream):
                built.update(
                    build_fn(
                        [
                            [group for j, group in branch if j == i]
                            for i in range(len(attn_groups))
                        ]
                    )
                )
        for stream in self._side_streams[: len(branches)]:
            main_stream.wait_stream(stream)
        # The serial build's layer order.
        return {
            name: built[name]
            for groups in attn_groups
            for group in groups
            for name in group.layer_names
        }

    def release(self) -> None:
        """Drop the recorded builds."""
        self._graphs.clear()
        self._recordable = None
