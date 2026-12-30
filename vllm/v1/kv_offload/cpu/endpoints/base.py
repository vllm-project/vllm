# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract for the CPU side of a worker's transfers.

An endpoint owns where one worker's CPU KV rows live, how to copy to and from
them, and the memory behind them. It also owns the registration of the memory
it addresses: its host rows here, and the device ranges when the rows
themselves live elsewhere. It owns the layout the copy plans are built from
(`blocks_per_chunk` and `layer_refs_per_group`), so the worker never receives a
second copy of it. The endpoint outlives the engines it creates: the worker shuts
every engine down before `cleanup()`.
"""

from abc import ABC, abstractmethod

from vllm.v1.kv_offload.base import CanonicalKVCacheRef
from vllm.v1.kv_offload.cpu.engines.base import CopyEngine
from vllm.v1.kv_offload.cpu.rows import HostBufferRegion, TensorRows


class CPUEndpoint(ABC):
    """Where one worker's CPU KV rows live and how to copy to and from them."""

    @property
    @abstractmethod
    def cpu_rows(self) -> list[TensorRows]:
        """Rows of each CPU KV tensor, one CPU chunk each."""

    @property
    @abstractmethod
    def canonical_layout(self) -> bool:
        """Whether the rows use the canonical layout."""

    @property
    @abstractmethod
    def rank(self) -> int:
        """Worker index selecting this worker's CPU slot IDs."""

    @property
    @abstractmethod
    def blocks_per_chunk(self) -> int:
        """Device blocks per CPU chunk the rows were built for."""

    @property
    @abstractmethod
    def layer_refs_per_group(self) -> list[list[CanonicalKVCacheRef]]:
        """The data refs the rows were built for, per group."""

    @property
    @abstractmethod
    def store_layer_refs_per_group(self) -> list[list[CanonicalKVCacheRef]]:
        """The refs this worker writes, excluding replicated groups it only reads."""

    @property
    def registration_boundaries(self) -> tuple[int, ...]:
        """Sorted interior host-memory registration boundary addresses that
        coalesced copy descriptors must not cross."""
        return ()

    @abstractmethod
    def create_engine(self, device_to_cpu: bool) -> CopyEngine:
        """Create the copy engine for one direction."""

    @abstractmethod
    def start(self) -> None:
        """Begin deferred host setup."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Whether the rows can be used; false until deferred setup finishes."""

    @abstractmethod
    def stop(self) -> None:
        """Stop deferred setup and wait for it."""

    @abstractmethod
    def cleanup(self) -> None:
        """Stop deferred setup, then release the rows and the memory behind them."""

    def host_buffer_regions(
        self, max_chunk_bytes: int | None = None
    ) -> tuple[HostBufferRegion, ...]:
        """Contiguous host memory spans a peer engine can register for RDMA."""
        return ()
