# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side handler for SimpleCPUOffloadConnector."""

import mmap
from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.host_memory import (
    host_registration_ranges,
    pin_tensor,
    unpin_tensor,
)
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.disk_backend import DiskBackend
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.simple_kv_offload.sizing import (
    num_offload_blocks,
    offload_capacity_blocks,
    rank_shared_layer_bytes,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class SimpleCPUOffloadWorker:
    """Worker-side handler for CPU offloading transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int,
        kv_offload_backend: str = "cpu",
        disk_path: str | None = None,
        disk_capacity_bytes: int = 0,
        disk_buffer_slots: int = 2,
        use_page_cache: bool = False,
        num_cpu_blocks: int | None = None,
        cpu_hugepage_size: int | None = None,
        share_replicated_regions: bool = False,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self._num_cpu_blocks_override = num_cpu_blocks
        self.disk_path = disk_path
        self.disk_capacity_bytes = disk_capacity_bytes
        self.disk_buffer_slots = disk_buffer_slots
        self.use_page_cache = use_page_cache
        self.disk_mode = kv_offload_backend == "disk"
        self.cpu_hugepage_size = cpu_hugepage_size
        self.share_replicated_regions = share_replicated_regions
        self._shared_region: SharedOffloadRegion | None = None

        self.gpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.cpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.device: torch.device | None = None
        self.num_cpu_blocks: int = 0

        # CUDA streams for the async transfers
        self.load_stream: torch.cuda.Stream | None = None
        self.store_stream: torch.cuda.Stream | None = None

        self._backend: DmaCopyBackend | DiskBackend | None = None
        self._pinned_host_ranges: list[torch.Tensor] = []

        # Ordered (event_idx, Event). Events pre-allocated on main thread.
        self._load_events: list[tuple[int, torch.Event]] = []
        self._store_events: list[tuple[int, torch.Event]] = []
        # High-water marks: highest event_idx completed per stream.
        # When the event list is empty, the hwm covers all prior events.
        self._load_hwm: int = -1
        self._store_hwm: int = -1

        # Metadata for the current step
        self._connector_metadata: SimpleCPUOffloadMetadata | None = None
        # Pending load event -> request IDs, from the latest metadata. Kept
        # after the metadata is cleared, for get_finished() between steps.
        self._load_event_to_reqs: dict[int, list[str]] = {}

        # Compute-done event recorded before each store; reused across steps
        # (get_finished runs once per step, copy queue is FIFO).
        self._store_compute_done: torch.Event | None = None

        # Pending event index sets, populated in bind_connector_metadata
        self._pending_load_event_indices: set[int] = set()
        self._pending_store_event_indices: set[int] = set()
        # Completed store events to report via build_connector_worker_meta
        self._completed_store_events: dict[int, int] = {}

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ) -> None:
        """Register GPU KV caches and allocate pinned CPU tensors.
        The worker will infer the underlying raw storage from the kv_caches.

        Args:
            kv_caches: Per-layer GPU KV caches. Values are either a single
                tensor (attention layers) or a list of tensors (Mamba layers
                in hybrid models). All values are included for offloading
                by resolving to their underlying raw storage.

        """
        if not kv_caches:
            logger.warning("No KV caches to offload.")
            return

        self.device = next(iter(kv_caches.values())).device

        assert self.kv_cache_config is not None
        num_blocks = self.kv_cache_config.num_blocks
        assert self.kv_cache_config.kv_cache_tensors

        # The DMA backend copies blocks as base + block_id * stride(0), so every
        # region is a [num_blocks, block_bytes] view. Block bytes come from each
        # tensor's placement -- layers in one allocation can differ in page size.
        unique_gpu_caches: dict[str, torch.Tensor] = {}
        seen: set[tuple[torch.device, int]] = set()
        shared_layers = (
            rank_shared_layer_bytes(self.kv_cache_config, self.vllm_config)
            if self.share_replicated_regions
            else {}
        )
        shared_names: list[str] = []
        for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors:
            name = next((n for n in kv_cache_tensor.layers if n in kv_caches), None)
            if name is None:
                continue
            num_layers = len(kv_cache_tensor.layers)
            block_bytes = kv_cache_tensor.block_stride
            blocks_span = num_blocks * block_bytes
            layer_outermost = kv_cache_tensor.layer_stride >= blocks_span
            if layer_outermost:
                # One region per layer, or per KV head group under LHBNC.
                start = kv_cache_tensor.offset
                span = num_layers * kv_cache_tensor.layer_stride
                layer_names = kv_cache_tensor.layers
            else:
                start = 0
                span = blocks_span
                layer_names = kv_cache_tensor.layers[:1]

            cache = kv_caches[name]
            raw = torch.empty(0, dtype=torch.int8, device=cache.device).set_(
                cache.untyped_storage()
            )
            assert raw.numel() >= start + span, (
                f"KV cache {name!r} storage has {raw.numel()} bytes, smaller than "
                f"the {span} bytes it places at offset {start}"
            )
            regions = raw[start : start + span].view(-1, num_blocks, block_bytes)
            groups_per_layer, remainder = divmod(len(regions), len(layer_names))
            assert remainder == 0, (
                f"KV cache {name!r} places {len(layer_names)} layers in "
                f"{len(regions)} block-strided regions"
            )
            for idx, region in enumerate(regions):
                key = (region.device, region.data_ptr())
                if key in seen:
                    continue
                seen.add(key)
                layer_name = layer_names[idx // groups_per_layer]
                key_name = (
                    layer_name
                    if groups_per_layer == 1
                    else f"{layer_name}.{idx % groups_per_layer}"
                )
                unique_gpu_caches[key_name] = region
                if layer_name in shared_layers:
                    shared_names.append(key_name)

        # Compute per-tensor bytes_per_block. Tensors may have different
        # page_size_bytes (e.g., layers of one group with varying head_size).
        per_tensor_bpb = [
            t.stride(0) * t.element_size() for t in unique_gpu_caches.values()
        ]
        total_bytes_per_block = sum(per_tensor_bpb)
        shared_bytes_per_block = sum(shared_layers.values())
        world_size = self.vllm_config.parallel_config.world_size if shared_layers else 1

        self.num_cpu_blocks = self._resolve_num_cpu_blocks(
            self.disk_capacity_bytes if self.disk_mode else self.cpu_capacity_bytes,
            total_bytes_per_block,
            shared_bytes_per_block,
            world_size,
        )

        # Use lowest priority so KV cache I/O yields to compute streams.
        low_pri, _ = torch.cuda.Stream.priority_range()
        self.load_stream = torch.cuda.Stream(priority=low_pri)
        self.store_stream = torch.cuda.Stream(priority=low_pri)

        self.gpu_kv_caches = unique_gpu_caches

        if self.disk_mode:
            self._init_disk_mode(unique_gpu_caches, total_bytes_per_block, self.device)
        else:
            self._init_cpu_mode(
                unique_gpu_caches,
                total_bytes_per_block,
                self.device,
                shared_names,
                shared_bytes_per_block,
            )

    def _resolve_num_cpu_blocks(
        self,
        capacity_bytes: int,
        bytes_per_block: int,
        shared_bytes_per_block: int = 0,
        world_size: int = 1,
    ) -> int:
        local_capacity = offload_capacity_blocks(
            capacity_bytes, bytes_per_block, shared_bytes_per_block, world_size
        )
        requested = self._num_cpu_blocks_override
        if requested is None:
            assert self.kv_cache_config is not None
            return num_offload_blocks(
                self.kv_cache_config,
                capacity_bytes,
                bytes_per_block,
                shared_bytes_per_block,
                world_size,
            )
        if type(requested) is not int or not 0 < requested <= local_capacity:
            raise ValueError(
                f"num_cpu_blocks={requested!r} must be between 1 and "
                f"local offload capacity {local_capacity}"
            )
        return requested

    def _init_disk_mode(
        self,
        unique_gpu_caches: dict[str, torch.Tensor],
        total_bytes_per_block: int,
        device: torch.device,
    ) -> None:
        logger.info(
            "SimpleCPUOffloadWorker [DISK]: %d tensors, %d disk slots (%.2f GB)",
            len(unique_gpu_caches),
            self.num_cpu_blocks,
            (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
        )

        assert self.disk_path is not None
        rank_path = f"{self.disk_path}.rank_{device.index or 0}"
        self._backend = DiskBackend()
        self._backend.init(
            unique_gpu_caches,
            device,
            self.load_stream,
            self.store_stream,
            rank_path,
            self.num_cpu_blocks,
            total_bytes_per_block,
            self.disk_buffer_slots,
            self.use_page_cache,
        )

    def _init_cpu_mode(
        self,
        unique_gpu_caches: dict[str, torch.Tensor],
        total_bytes_per_block: int,
        device: torch.device,
        shared_names: list[str],
        shared_bytes_per_block: int,
    ) -> None:
        rank = 0
        if shared_names:
            parallel_config = self.vllm_config.parallel_config
            rank = parallel_config.rank
            private_bytes_per_block = total_bytes_per_block - shared_bytes_per_block
            logger.info(
                "SimpleCPUOffloadWorker [CPU]: %d tensors, %d CPU blocks "
                "(%.2f GB private per rank, %.2f GB in %d regions shared by "
                "%d ranks)",
                len(unique_gpu_caches),
                self.num_cpu_blocks,
                self.num_cpu_blocks * private_bytes_per_block / (1024**3),
                self.num_cpu_blocks * shared_bytes_per_block / (1024**3),
                len(shared_names),
                parallel_config.world_size,
            )
        else:
            logger.info(
                "SimpleCPUOffloadWorker [CPU]: %d tensors, %d CPU blocks (%.2f GB)",
                len(unique_gpu_caches),
                self.num_cpu_blocks,
                (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
            )

        pin_memory = PIN_MEMORY
        if not pin_memory:
            logger.warning(
                "Pinned memory not available. CPU offload performance may be degraded."
            )

        cpu_kv_caches: dict[str, torch.Tensor] = {}
        for shared in (False, True):
            gpu_caches = {
                name: region
                for name, region in unique_gpu_caches.items()
                if (name in shared_names) == shared
            }
            if gpu_caches:
                cpu_kv_caches.update(
                    self._alloc_cpu_caches(gpu_caches, pin_memory, shared)
                )
        self.cpu_kv_caches = {name: cpu_kv_caches[name] for name in unique_gpu_caches}

        # Shared regions need no cross-rank sync: the scheduler caches a block
        # only after every rank reported its store, and reuses it only after
        # every rank finished loading it.
        self._backend = DmaCopyBackend()
        self._backend.init(
            unique_gpu_caches,
            self.cpu_kv_caches,
            device,
            self.load_stream,
            self.store_stream,
            skip_store=frozenset(shared_names) if rank else frozenset(),
        )

    def _alloc_cpu_caches(
        self,
        unique_gpu_caches: dict[str, torch.Tensor],
        pin_memory: bool,
        shared: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Carve per-layer caches out of one mapping, pinned in bounded chunks."""
        layer_bytes = [
            self.num_cpu_blocks * t[0].nbytes for t in unique_gpu_caches.values()
        ]
        if shared:
            buf = self._map_shared_buffer(sum(layer_bytes))
        else:
            buf = alloc_host_buffer(sum(layer_bytes), self.cpu_hugepage_size)

        cpu_kv_caches = {}
        offset = 0
        for size, (name, gpu_tensor) in zip(layer_bytes, unique_gpu_caches.items()):
            cpu_shape = (self.num_cpu_blocks,) + gpu_tensor.shape[1:]
            view = buf[offset : offset + size].view(gpu_tensor.dtype)
            cpu_kv_caches[name] = view.view(cpu_shape)
            offset += size
        if pin_memory:
            registered = []
            try:
                for start, end in host_registration_ranges(
                    layer_bytes,
                    self.num_cpu_blocks,
                    buf.nbytes,
                    page_size=self.cpu_hugepage_size or mmap.PAGESIZE,
                ):
                    tensor = buf[start:end]
                    pin_tensor(tensor)
                    registered.append(tensor)
            except Exception:
                for tensor in reversed(registered):
                    unpin_tensor(tensor)
                raise
            self._pinned_host_ranges += registered
        return cpu_kv_caches

    def _map_shared_buffer(self, nbytes: int) -> torch.Tensor:
        parallel_config = self.vllm_config.parallel_config
        kv_transfer_config = self.vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        nbytes = round_up(nbytes, mmap.PAGESIZE)
        self._shared_region = SharedOffloadRegion(
            engine_id=f"{kv_transfer_config.engine_id}_simple",
            num_chunks=1,
            rank=None,
            kv_bytes_per_chunk=nbytes,
            cpu_page_size=nbytes,
            barrier=lambda: get_tp_group().barrier(),
            populate_shard=(parallel_config.rank, parallel_config.world_size),
        )
        return self._shared_region.base_tensor

    def shutdown(self) -> None:
        """Stop the copy thread and unregister the pinned CPU caches.

        An in-process engine frees the host mapping without exiting, so a
        later registration can land on the same addresses. Never raises: it
        runs on the worker teardown path.
        """
        if self._backend is not None:
            self._backend.shutdown()
        self._flush_and_sync_all()
        for tensor in reversed(self._pinned_host_ranges):
            try:
                unpin_tensor(tensor)
            except RuntimeError as e:
                logger.warning("Failed to unpin a CPU KV cache range: %s", e)
        self._pinned_host_ranges = []
        if self._shared_region is not None:
            # The mapping can only be closed once no tensor views it.
            self.cpu_kv_caches = None
            self._shared_region.cleanup()
            self._shared_region = None

    def bind_connector_metadata(self, metadata: SimpleCPUOffloadMetadata) -> None:
        self._connector_metadata = metadata
        self._load_event_to_reqs = metadata.load_event_to_reqs
        if metadata.load_event >= 0:
            self._pending_load_event_indices.add(metadata.load_event)
        if metadata.store_event >= 0:
            self._pending_store_event_indices.add(metadata.store_event)

    def clear_connector_metadata(self) -> None:
        self._connector_metadata = None

    def start_load_kv(self) -> None:
        # Invoked after the forward launch on steps without sync loads
        # (SchedulerOutput.has_sync_kv_loads), so the CPU-side block copy
        # op overhead (~5ms) stays hidden behind GPU compute. Stores are
        # issued in wait_for_save().
        metadata = self._connector_metadata
        if metadata is not None and metadata.load_cpu_blocks:
            backend = self._backend
            assert backend is not None
            backend.launch_copy(
                metadata.load_cpu_blocks,
                metadata.load_gpu_blocks,
                is_store=False,
                event_idx=metadata.load_event,
                events_list=self._load_events,
            )

    def wait_for_save(self) -> None:
        """Submit async stores.

        Stores (GPU->CPU) read the live KV cache, which the compute stream may
        still be writing under v1 overlapped execution, so they are ordered
        after a compute-done event recorded on the current stream. See
        #45704 for the bug and #39306 for the srcAccessOrder rationale.
        """
        metadata = self._connector_metadata
        if metadata is not None and metadata.store_gpu_blocks:
            backend = self._backend
            assert backend is not None
            if self._store_compute_done is None:
                self._store_compute_done = torch.Event()
            self._store_compute_done.record(torch.cuda.current_stream())
            backend.launch_copy(
                metadata.store_gpu_blocks,
                metadata.store_cpu_blocks,
                is_store=True,
                event_idx=metadata.store_event,
                events_list=self._store_events,
                wait_event=self._store_compute_done,
            )

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report completed transfer events to the scheduler.

        Loads are submitted in start_load_kv() and stores in wait_for_save().

        Returns:
            `(finished_sending, finished_recving)`, where `finished_sending` is
                always `None` (stores are reported by
                `build_connector_worker_meta()`) and `finished_recving` holds the
                req_ids whose loads have completed.

        """
        finished_recving: set[str] = set()

        if self._pending_load_event_indices:
            load_wm = self._poll_stream_events(is_store=False)
            for j in [j for j in self._pending_load_event_indices if j <= load_wm]:
                self._pending_load_event_indices.discard(j)
                if req_ids := self._load_event_to_reqs.get(j):
                    finished_recving.update(req_ids)

        return None, finished_recving or None

    def build_connector_worker_meta(self) -> SimpleCPUOffloadWorkerMetadata | None:
        """Return completed store events since the last call."""
        if self._pending_store_event_indices:
            store_wm = self._poll_stream_events(is_store=True)
            for j in [j for j in self._pending_store_event_indices if j <= store_wm]:
                self._pending_store_event_indices.discard(j)
                self._completed_store_events[j] = 1
        if not self._completed_store_events:
            return None
        meta = SimpleCPUOffloadWorkerMetadata(
            completed_store_events=self._completed_store_events,
        )
        self._completed_store_events = {}
        return meta

    def handle_preemptions(
        self, kv_connector_metadata: SimpleCPUOffloadMetadata
    ) -> None:
        """Sync all in-flight transfers before preempted blocks are reused."""
        if not kv_connector_metadata.need_flush:
            return
        self._flush_and_sync_all()

    def _flush_and_sync_all(self) -> None:
        """Synchronize all in-flight transfer events."""
        for event_idx, event in self._load_events:
            event.synchronize()
            self._load_hwm = event_idx
        self._load_events.clear()

        for event_idx, event in self._store_events:
            event.synchronize()
            self._store_hwm = event_idx
        self._store_events.clear()

    def _poll_stream_events(self, is_store: bool) -> int:
        """Non-blocking poll for completed events and return the high-water mark."""
        events = self._store_events if is_store else self._load_events
        hwm = self._store_hwm if is_store else self._load_hwm
        while events:
            event_idx, event = events[0]
            if not event.query():
                break
            hwm = event_idx
            events.pop(0)
        if is_store:
            self._store_hwm = hwm
        else:
            self._load_hwm = hwm
        return hwm
