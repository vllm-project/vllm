# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU Engram with NV's CPU-offloaded table.

The table lives in pinned host memory and is read through a UVA view, as on
NVIDIA (`engram_config.cpu_offload`, default on). When that flag is on and
the node-local Engram DP group is larger than one, each rank pins only its
hash heads and the forward exchanges ids and rows. Device-resident tables
(`cpu_offload=False`) remain replicated across DP ranks. CPU-offloaded
lookups run on a side stream joined before the layer consumes the rows,
matching NVIDIA. NVIDIA's cudaHostRegister (THP / DP-shared) paths are not
available on XPU. `nvidia/engram.py` itself cannot be imported in XPU workers
(CUDA-typed class annotations).
"""

import contextlib
import types
from collections.abc import Generator

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.utils import get_runtime_scratch_device
from vllm.models.deepseek_v41.common import engram as common_engram
from vllm.models.deepseek_v41.common.engram import Engram as BaseEngram
from vllm.models.deepseek_v41.common.engram import EngramLayout
from vllm.models.deepseek_v41.common.engram import (
    ParallelEngramEmbedding as BaseParallelEngramEmbedding,
)


@contextlib.contextmanager
def _xpu_engram_init(cpu_offload: bool) -> Generator[None, None, None]:
    # The embedding sizes its lookup grid from CUDA's SM count, and
    # device-resident XPU tables stay replicated across DP ranks.
    orig_props = torch.cuda.get_device_properties
    orig_dp_size = common_engram.get_engram_dp_size

    def props(device=None):
        p = torch.xpu.get_device_properties(device)
        count = getattr(p, "gpu_subslice_count", None) or p.max_compute_units
        return types.SimpleNamespace(multi_processor_count=count)

    torch.cuda.get_device_properties = props  # type: ignore[assignment]
    if not cpu_offload:
        common_engram.get_engram_dp_size = lambda: 1  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        torch.cuda.get_device_properties = orig_props  # type: ignore[assignment]
        common_engram.get_engram_dp_size = orig_dp_size


class ParallelEngramEmbedding(BaseParallelEngramEmbedding):
    """TP-sharded table, optionally in pinned host memory read through UVA
    (the CPU-offload subset of `nvidia/engram.py`)."""

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        head_sizes: tuple[int, ...],
        block_size: int = 32,
        cpu_offload: bool = False,
        packed_fp4: bool = False,
    ) -> None:
        with _xpu_engram_init(cpu_offload):
            super().__init__(
                num_embeddings,
                dim,
                head_sizes,
                block_size,
                cpu_offload=cpu_offload,
                packed_fp4=packed_fp4,
            )

    def uses_engram_dp(self) -> bool:
        """Shard and exchange only the pinned-host table."""
        return self.cpu_offload and self.dp_size > 1


class Engram(BaseEngram):
    _prefetch_stream: torch.Stream | None = None

    def _create_embedding(
        self, layout: EngramLayout, layer_hash_index: int
    ) -> ParallelEngramEmbedding:
        engram_config = get_current_vllm_config().engram_config
        assert engram_config is not None
        return ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=engram_config.cpu_offload,
            packed_fp4=layout.packed_fp4,
        )

    def _init_staging(self, max_tokens: int, head_dim: int) -> None:
        device = get_runtime_scratch_device()
        self.staged_rows = torch.empty(
            max_tokens * self.embed_tokens.dp_size,
            self.embed_tokens.part_n_hash_cols,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        if self.embed_tokens.cpu_offload:
            self._prefetch_stream = torch.xpu.Stream(device=self.staged_rows.device)
            # Module-owned so the side stream never reads freed or graph-pool
            # storage reused by the main stream.
            self._prefetch_ids = torch.empty(
                max_tokens * self.embed_tokens.dp_size,
                self.embed_tokens.n_hash_cols,
                dtype=torch.int32,
                device=device,
            )

    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        stream = self._prefetch_stream
        if stream is None:
            return super().prepare_embeddings(hash_ids)
        num_tokens = hash_ids.shape[0]
        rows = self.staged_rows[:num_tokens]
        ids = self._prefetch_ids[:num_tokens]
        assert rows.shape[0] == num_tokens, "engram staging buffer too small"
        ids.copy_(hash_ids)
        stream.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(stream):
            # XPU has no SM partition to leave free, so keep the full grid.
            self.embed_tokens.lookup(ids, rows)

    def _ready_rows(self, num_tokens: int) -> torch.Tensor:
        if self._prefetch_stream is not None:
            torch.xpu.current_stream().wait_stream(self._prefetch_stream)
        return super()._ready_rows(num_tokens)
