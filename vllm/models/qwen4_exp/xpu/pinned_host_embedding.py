# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

from ..common.ngram_embedding import (
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)


@triton.jit
def _lookup_ple_host_chunks(
    chunks,
    ids,
    output,
    start,
    end,
    CHUNK_ROWS: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    local_id = tl.load(ids + row) - start
    valid = (local_id >= 0) & (local_id < end - start)
    local_id = tl.maximum(local_id, 0)
    chunk = local_id // CHUNK_ROWS
    chunk_row = local_id % CHUNK_ROWS
    base = chunks[0]
    for i in tl.static_range(1, len(chunks)):
        base = tl.where(chunk == i, chunks[i], base)
    cols = tl.arange(0, BLOCK_D)
    values = tl.load(
        base + chunk_row * EMBEDDING_DIM + cols,
        mask=valid & (cols < EMBEDDING_DIM),
        other=0,
    )
    tl.store(output + row * EMBEDDING_DIM + cols, values, cols < EMBEDDING_DIM)


class Qwen4ExpPLEChunkedPinnedHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    """Keep an ETP shard in pinned allocations that fit the XPU host allocator."""

    # XPU rounds a pinned allocation up to a power of two.
    MAX_CHUNK_BYTES = 16 << 30

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._loaded_intervals: list[tuple[int, int]] = []
        self._uva_chunks: tuple[torch.Tensor, ...] = ()
        if not self.weight.is_meta:
            self._uva_chunks = (
                self._uva_weight,
                *(get_accelerator_view_from_cpu_tensor(w) for w in self.extra_weights),
            )

    def allocate_embedding_weight(
        self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        row_bytes = embedding_dim * dtype.itemsize
        self._chunk_rows = max(1, self.MAX_CHUNK_BYTES // row_bytes)
        allocate = super().allocate_embedding_weight
        self.extra_weights = nn.ParameterList(
            nn.Parameter(
                allocate(
                    min(self._chunk_rows, num_embeddings - start), embedding_dim, dtype
                ),
                requires_grad=False,
            )
            for start in range(self._chunk_rows, num_embeddings, self._chunk_rows)
        )
        return allocate(min(self._chunk_rows, num_embeddings), embedding_dim, dtype)

    def weight_loader(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        checkpoint_start: int | None = None,
    ) -> None:
        if param is not self.weight:
            super().weight_loader(param, loaded_weight, checkpoint_start)
            return
        if checkpoint_start is None:
            if loaded_weight.shape != (self.org_vocab_size, self.embedding_dim):
                raise ValueError("Incorrect full PLE table shape")
            checkpoint_start = 0
        overlap = self._compute_shard_overlap(
            checkpoint_start=checkpoint_start,
            checkpoint_rows=loaded_weight.size(0),
        )
        if overlap is None:
            return

        first = overlap.destination_start
        end = first + overlap.row_count
        chunks = (self.weight, *self.extra_weights)
        with torch.no_grad():
            for chunk_id in range(
                first // self._chunk_rows, (end - 1) // self._chunk_rows + 1
            ):
                chunk_start = chunk_id * self._chunk_rows
                start = max(first, chunk_start)
                stop = min(end, chunk_start + chunks[chunk_id].size(0))
                source = overlap.source_start + start - first
                chunks[chunk_id][start - chunk_start : stop - chunk_start].copy_(
                    loaded_weight[source : source + stop - start]
                )
        self._loaded_intervals.append((first, end))

    def validate_checkpoint_coverage(self) -> None:
        loaded_rows = 0
        for start, end in sorted(self._loaded_intervals):
            if start > loaded_rows:
                break
            loaded_rows = max(loaded_rows, end)
        expected = (
            self.shard_indices.org_vocab_end_index
            - self.shard_indices.org_vocab_start_index
        )
        if loaded_rows != expected:
            raise RuntimeError("The PLE checkpoint is missing local ETP table rows")


class Qwen4ExpPLEChunkedEmbeddingMethod(Qwen4ExpPLEUnquantizedEmbeddingMethod):
    supports_pre_processed_weights = False

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        super().process_weights_after_loading(layer)
        assert isinstance(layer, Qwen4ExpPLEChunkedPinnedHostEmbedding)
        layer.validate_checkpoint_coverage()

    def lookup_from_pinned(
        self,
        layer: Qwen4ExpPLEPinnedHostEmbedding,
        ids: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert isinstance(layer, Qwen4ExpPLEChunkedPinnedHostEmbedding)
        if len(layer._uva_chunks) == 1:
            super().lookup_from_pinned(layer, ids, output)
            return
        _lookup_ple_host_chunks[(ids.numel(),)](
            layer._uva_chunks,
            ids,
            output,
            layer.shard_indices.org_vocab_start_index,
            layer.shard_indices.org_vocab_end_index,
            CHUNK_ROWS=layer._chunk_rows,
            EMBEDDING_DIM=layer.embedding_dim,
            BLOCK_D=triton.next_power_of_2(layer.embedding_dim),
        )
