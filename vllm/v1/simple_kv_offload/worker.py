# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side handler for SimpleCPUOffloadConnector."""

import mmap
from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import (
    host_registration_ranges,
    pin_tensor,
    unpin_tensor,
)
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.simple_kv_offload.copy_backend import (
    CopyEvent,
    DmaCopyBackend,
    TorchCopyBackend,
    _PendingCopyEvent,
)
from vllm.v1.simple_kv_offload.disk_backend import DiskBackend
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.simple_kv_offload.sizing import num_offload_blocks

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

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
        pin_memory: bool | None = None,
        torch_copy_staging_bytes: int | None = None,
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
        # None keeps the platform default (PIN_MEMORY); False forces
        # pageable host caches with the generic copy backend.
        self._pin_memory = pin_memory
        self._torch_copy_staging_bytes = torch_copy_staging_bytes

        self.gpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.cpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.device: torch.device | None = None
        self.num_cpu_blocks: int = 0

        # CUDA streams for the async transfers
        self.load_stream: torch.cuda.Stream | None = None
        self.store_stream: torch.cuda.Stream | None = None

        self._backend: DmaCopyBackend | DiskBackend | TorchCopyBackend | None = None
        self._pinned_host_ranges: list[torch.Tensor] = []

        # Ordered (event_idx, Event). Events pre-allocated on main thread.
        self._load_events: list[tuple[int, CopyEvent]] = []
        self._store_events: list[tuple[int, CopyEvent]] = []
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
        # Per-transfer failures observed by poll/flush: the transfer is
        # done (its requests/blocks are routed as failed), but the
        # backend itself is still alive.
        self._failed_load_event_indices: set[int] = set()
        self._failed_store_event_indices: set[int] = set()
        self._failed_store_events: dict[int, int] = {}
        self._pending_failed_recving: set[str] = set()
        # CPU source blocks dropped by partial loads since the last
        # build_connector_worker_meta(); reported there for eviction.
        self._dropped_load_cpu_blocks: set[int] = set()

    def register_kv_caches(self, kv_caches: "KVCacheViews") -> None:
        """Register GPU KV caches and allocate pinned CPU tensors.

        Args:
            kv_caches: Per-layer GPU KV caches, offloaded whole: every segment
                of the device pool, whichever layers it holds.

        """
        memory = kv_caches.memory
        if not memory.base_tensors:
            logger.warning("No KV caches to offload.")
            return

        self.device = memory.base_tensors[0].device

        # The DMA backend copies blocks as base + block_id * stride(0), so every
        # entry is a [num_blocks, block_bytes] view of one segment.
        assert self.kv_cache_config is not None
        num_blocks = self.kv_cache_config.pool_num_blocks(0)
        device_segments = [s for s in memory.segments if s.pool == 0]
        unique_gpu_caches = {
            str(index): memory.span_view(segment, num_blocks)
            for index, segment in enumerate(device_segments)
        }

        total_bytes_per_block = sum(s.block_stride for s in device_segments)

        self.num_cpu_blocks = self._resolve_num_cpu_blocks(
            self.disk_capacity_bytes if self.disk_mode else self.cpu_capacity_bytes,
            total_bytes_per_block,
        )

        if current_platform.is_cuda_alike():
            # Use lowest priority so KV cache I/O yields to compute streams.
            # Streams serve the DMA/disk backends on CUDA-alike platforms;
            # the generic torch copy backend blocks on its own thread
            # instead and does not use them.
            low_pri, _ = torch.cuda.Stream.priority_range()
            self.load_stream = torch.cuda.Stream(priority=low_pri)
            self.store_stream = torch.cuda.Stream(priority=low_pri)

        self.gpu_kv_caches = unique_gpu_caches

        if self.disk_mode:
            self._init_disk_mode(unique_gpu_caches, total_bytes_per_block, self.device)
        else:
            self._init_cpu_mode(unique_gpu_caches, total_bytes_per_block, self.device)

    def _resolve_num_cpu_blocks(self, capacity_bytes: int, bytes_per_block: int) -> int:
        local_capacity = capacity_bytes // bytes_per_block
        requested = self._num_cpu_blocks_override
        if requested is None:
            assert self.kv_cache_config is not None
            return num_offload_blocks(self.kv_cache_config, capacity_bytes)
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
        # Disk mode stages every transfer through cudaHostRegister'd
        # buffers and torch.cuda copy streams, which this implementation
        # only wires up for CUDA-alike platforms (CUDA or ROCm).
        if not current_platform.is_cuda_alike():
            raise RuntimeError(
                "kv_offload_backend='disk' requires pinned staging "
                "buffers and copy streams (CUDA or ROCm); this platform "
                "has neither. Use kv_offload_backend='cpu'."
            )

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
    ) -> None:
        logger.info(
            "SimpleCPUOffloadWorker [CPU]: %d tensors, %d CPU blocks (%.2f GB)",
            len(unique_gpu_caches),
            self.num_cpu_blocks,
            (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
        )

        # pin_memory is an opt-out only: False forces pageable caches;
        # anything else keeps the platform PIN_MEMORY default.
        pin_memory = PIN_MEMORY and self._pin_memory is not False
        if self._pin_memory is False:
            logger.warning(
                "Pinned memory disabled by connector config "
                "(pin_memory=false). CPU offload performance may be degraded."
            )
        elif not pin_memory:
            logger.warning(
                "Pinned memory not available. CPU offload performance may be degraded."
            )

        self.cpu_kv_caches = self._alloc_cpu_caches(unique_gpu_caches, pin_memory)

        # CUDA-alike platforms use the DMA backend, as before this
        # backend existed, unless the user explicitly opted out of
        # pinning with pin_memory=false. The platform PIN_MEMORY gate
        # above only controls host registration in _alloc_cpu_caches;
        # it must not select the generic backend on its own. Non-
        # CUDA-alike platforms have no DMA backend and always use the
        # generic torch copy backend, which needs no registration.
        if self._pin_memory is not False and current_platform.is_cuda_alike():
            self._backend = DmaCopyBackend()
            self._backend.init(
                unique_gpu_caches,
                self.cpu_kv_caches,
                device,
                self.load_stream,
                self.store_stream,
            )
        else:
            if self._torch_copy_staging_bytes is not None:
                self._backend = TorchCopyBackend(
                    staging_bytes=self._torch_copy_staging_bytes
                )
            else:
                self._backend = TorchCopyBackend()
            self._backend.init(unique_gpu_caches, self.cpu_kv_caches, device)

    def _alloc_cpu_caches(
        self, unique_gpu_caches: dict[str, torch.Tensor], pin_memory: bool
    ) -> dict[str, torch.Tensor]:
        """Carve per-layer caches out of one mapping, pinned in bounded chunks."""
        layer_bytes = [
            self.num_cpu_blocks * t[0].nbytes for t in unique_gpu_caches.values()
        ]
        buf = alloc_host_buffer(sum(layer_bytes), self.cpu_hugepage_size)

        cpu_kv_caches = {}
        offset = 0
        for size, (name, gpu_tensor) in zip(layer_bytes, unique_gpu_caches.items()):
            cpu_shape = (self.num_cpu_blocks,) + gpu_tensor.shape[1:]
            view = buf[offset : offset + size].view(gpu_tensor.dtype)
            cpu_kv_caches[name] = view.view(cpu_shape)
            offset += size
        if pin_memory and current_platform.is_cuda_alike():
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
            self._pinned_host_ranges = registered
            logger.info(
                "SimpleCPUOffloadWorker [CPU]: host caches pinned in %d registrations.",
                len(registered),
            )
        elif pin_memory:
            logger.info(
                "SimpleCPUOffloadWorker [CPU]: host caches are pageable; "
                "no CUDA-alike host registration on this platform, using "
                "the torch copy backend."
            )
        return cpu_kv_caches

    def shutdown(self) -> None:
        """Stop the copy thread and unregister the pinned CPU caches.

        An in-process engine frees the host mapping without exiting, so a
        later registration can land on the same addresses. Never raises: it
        runs on the worker teardown path.
        """
        if self._backend is not None:
            try:
                self._backend.shutdown()
            except Exception:
                logger.exception("Copy backend failed during shutdown")
        try:
            self._flush_and_sync_all()
        except Exception:
            logger.exception("KV flush failed during shutdown")
        for tensor in reversed(self._pinned_host_ranges):
            try:
                unpin_tensor(tensor)
            except RuntimeError as e:
                logger.warning("Failed to unpin a CPU KV cache range: %s", e)
        self._pinned_host_ranges = []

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
            compute_done = self._store_compute_done
            if compute_done is None:
                compute_done = torch.Event()
                self._store_compute_done = compute_done
            compute_stream = (
                torch.cuda.current_stream()
                if current_platform.is_cuda_alike()
                else torch.accelerator.current_stream()
            )
            compute_done.record(compute_stream)
            backend.launch_copy(
                metadata.store_gpu_blocks,
                metadata.store_cpu_blocks,
                is_store=True,
                event_idx=metadata.store_event,
                events_list=self._store_events,
                wait_event=self._store_compute_done,
            )

    def _collect_finished_loads(self) -> tuple[set[str], set[str]]:
        finished_recving: set[str] = set()
        failed_recving: set[str] = set()
        if self._pending_load_event_indices:
            load_wm = self._poll_stream_events(is_store=False)
            for j in [j for j in self._pending_load_event_indices if j <= load_wm]:
                self._pending_load_event_indices.discard(j)
                req_ids = self._load_event_to_reqs.get(j)
                if req_ids:
                    finished_recving.update(req_ids)
                    if j in self._failed_load_event_indices:
                        failed_recving.update(req_ids)
                self._failed_load_event_indices.discard(j)
        return finished_recving, failed_recving

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report completed transfer events to the scheduler.

        Loads are submitted in start_load_kv() and stores in wait_for_save().

        Returns:
            `(finished_sending, finished_recving)`, where `finished_sending` is
                always `None` (stores are reported by
                `build_connector_worker_meta()`) and `finished_recving` holds the
                req_ids whose loads have completed. Requests whose load
                transfer failed are also buffered for
                `get_transfer_results()` as `failed_recving`.

        """
        finished_recving, failed_recving = self._collect_finished_loads()
        self._pending_failed_recving.update(failed_recving)
        return None, finished_recving or None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        """Finished loads, with per-transfer failures in `failed_recving`.

        A failed load's requests appear in both `finished_recving` (so
        the scheduler releases them from the transfer wait) and
        `failed_recving` (so the load-failure policy applies).
        """
        finished_recving, failed_recving = self._collect_finished_loads()
        failed_recving.update(self._pending_failed_recving)
        self._pending_failed_recving = set()
        return KVConnectorTransferResults(
            finished_recving=finished_recving,
            failed_recving=failed_recving,
        )

    def build_connector_worker_meta(self) -> SimpleCPUOffloadWorkerMetadata | None:
        """Return completed store events since the last call."""
        if self._pending_store_event_indices:
            store_wm = self._poll_stream_events(is_store=True)
            for j in [j for j in self._pending_store_event_indices if j <= store_wm]:
                self._pending_store_event_indices.discard(j)
                if j in self._failed_store_event_indices:
                    self._failed_store_events[j] = 1
                else:
                    self._completed_store_events[j] = 1
                self._failed_store_event_indices.discard(j)
        if (
            not self._completed_store_events
            and not self._failed_store_events
            and not self._dropped_load_cpu_blocks
        ):
            return None
        meta = SimpleCPUOffloadWorkerMetadata(
            completed_store_events=self._completed_store_events,
            failed_store_events=self._failed_store_events,
            dropped_load_cpu_blocks=set(self._dropped_load_cpu_blocks),
        )
        self._completed_store_events = {}
        self._failed_store_events = {}
        self._dropped_load_cpu_blocks = set()
        return meta

    def handle_preemptions(
        self, kv_connector_metadata: SimpleCPUOffloadMetadata
    ) -> None:
        """Sync all in-flight transfers before preempted blocks are reused."""
        if not kv_connector_metadata.need_flush:
            return
        self._flush_and_sync_all()

    def _flush_and_sync_all(self) -> None:
        """Synchronize all in-flight transfer events.

        Per-transfer failures are recorded for later reporting instead
        of raising; a sticky backend error still raises.
        """
        for event_idx, event in self._load_events:
            try:
                event.synchronize()
            except RuntimeError:
                if not self._record_per_transfer_error(event, event_idx):
                    raise
            if isinstance(event, _PendingCopyEvent) and event.error is None:
                self._record_dropped_blocks(event, event_idx)
            self._load_hwm = event_idx
        self._load_events.clear()

        for event_idx, event in self._store_events:
            try:
                event.synchronize()
            except RuntimeError:
                if not self._record_per_transfer_error(event, event_idx, is_store=True):
                    raise
            if isinstance(event, _PendingCopyEvent) and event.error is None:
                self._record_dropped_blocks(event, event_idx, is_store=True)
            self._store_hwm = event_idx
        self._store_events.clear()

    def _record_dropped_blocks(
        self, event: _PendingCopyEvent, event_idx: int, is_store: bool = False
    ) -> bool:
        """Record a partial transfer's dropped blocks; False if none.

        A partial load/store completes without an error, so poll/flush
        routing keys off the dropped sets the backend wrote before
        signalling: loads buffer their dropped CPU sources for the
        scheduler-side eviction, stores fail whole via the failed
        store-event plumbing.
        """
        if not event.dropped_dst_blocks:
            return False
        logger.warning(
            "KV offload %s transfer %d dropped %d block(s): %s",
            "store" if is_store else "load",
            event_idx,
            len(event.dropped_dst_blocks),
            sorted(event.dropped_dst_blocks),
        )
        if is_store:
            self._failed_store_event_indices.add(event_idx)
        else:
            self._failed_load_event_indices.add(event_idx)
            self._dropped_load_cpu_blocks.update(event.dropped_src_blocks)
        return True

    def _record_per_transfer_error(
        self, event: CopyEvent, event_idx: int, is_store: bool = False
    ) -> bool:
        """Record a per-transfer failure; False if sticky/not ours."""
        if not isinstance(event, _PendingCopyEvent):
            return False
        if event.error is None or event.is_sticky:
            return False
        logger.warning(
            "KV offload %s transfer %d failed: %s",
            "store" if is_store else "load",
            event_idx,
            event.error,
        )
        if is_store:
            self._failed_store_event_indices.add(event_idx)
        else:
            self._failed_load_event_indices.add(event_idx)
            self._dropped_load_cpu_blocks.update(event.dropped_src_blocks)
        return True

    def _poll_stream_events(self, is_store: bool) -> int:
        """Non-blocking poll for completed events and return the high-water mark."""
        events = self._store_events if is_store else self._load_events
        hwm = self._store_hwm if is_store else self._load_hwm
        while events:
            event_idx, event = events[0]
            if isinstance(event, _PendingCopyEvent) and event.error is not None:
                if event.is_sticky:
                    raise RuntimeError("TorchCopyBackend copy failed") from event.error
                self._record_per_transfer_error(event, event_idx, is_store=is_store)
                hwm = event_idx
                events.pop(0)
                continue
            try:
                queried = event.query()
            except Exception:
                if not isinstance(event, _PendingCopyEvent) or event.error is None:
                    raise
                if event.is_sticky:
                    raise RuntimeError("TorchCopyBackend copy failed") from event.error
                self._record_per_transfer_error(event, event_idx, is_store=is_store)
                hwm = event_idx
                events.pop(0)
                continue
            if not queried:
                break
            if isinstance(event, _PendingCopyEvent):
                self._record_dropped_blocks(event, event_idx, is_store=is_store)
            hwm = event_idx
            events.pop(0)
        if is_store:
            self._store_hwm = hwm
        else:
            self._load_hwm = hwm
        return hwm
