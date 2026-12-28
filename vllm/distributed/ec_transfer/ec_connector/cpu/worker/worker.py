# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side of the ECCPUConnector.

Thin, stateless across steps: opens the shared mmap region and uses the
per-step connector metadata (`ECCPUConnectorMetadata`) to decide which
blocks to copy in each direction.
"""

import logging
from collections import deque
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm._custom_ops import swap_blocks_batch
from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
    create_ec_shared_region,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.metadata import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import (
    ECCPUConnectorStats,
    ECCPUMetricName,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.worker.descriptor_buffers import (
    DescriptorBufferPool,
    DescriptorBuffers,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_pin_memory_available

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class ECCPUTransferDirection(Enum):
    HOST_TO_DEVICE = auto()
    DEVICE_TO_HOST = auto()


def _coalesce_runs(
    block_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split block ids into runs that are consecutive in the region.

    Returns `(slots, first_blocks, num_blocks)`, one element per run, where
    `slots` is the run's offset in the flat block sequence. Per-descriptor
    overhead dominates these copies, so describing a run with one descriptor
    rather than one per block is worth an order of magnitude.

    Both callers derive the non-region side of a run from its slot, so that
    side advances in lockstep with the region and only the region has to be
    split. `EmbeddingCache` hands out ascending ids, which is what makes runs
    findable at all.
    """
    ids = np.fromiter(block_ids, dtype=np.int64, count=len(block_ids))
    breaks = np.flatnonzero(np.diff(ids) != 1) + 1
    slots = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [ids.size]))
    return slots, ids[slots], ends - slots


@dataclass(slots=True)
class Transfer:
    """A batched copy in flight on a dedicated GPU stream.

    Its descriptor buffers and stream are held until `end_event` fires; only
    then are the buffers and stream safe to recycle and the `completions` safe
    to report. `start_event`/`end_event` bracket the copy so its elapsed time
    can be measured on completion.

    `completions` is what the scheduler is told about this copy: mm_hashes for
    saves, transfer ids for loads.
    """

    start_event: torch.Event | None
    end_event: torch.Event
    completions: list[str] | list[int]
    bufs: DescriptorBuffers
    stream: torch.Stream
    num_bytes: int


class ECCPUWorker:
    """Worker-side delegate for the ECCPUConnector.

    - Producer role: copies `encoder_cache[mm_hash]` → `mmap[block_ids]`
      for each entry in `metadata.saves`. Descriptor buffers are filled
      directly in `save_caches`; the actual DMA is issued as a single
      batched call in `flush_saves`.
    - Consumer role: copies `mmap[block_ids]` → `encoder_cache[mm_hash]`
      for all entries in `metadata.loads` via a single `swap_blocks_batch`
      call on a dedicated stream.
    - On `ec_both` nodes both paths run back-to-back in a single step.

    Every batched copy runs on a stream drawn from a pool so it overlaps the
    compute stream, bracketed by a start/end event pair. The stream, events,
    and descriptor buffers are recycled once the end event fires.

    Both paths move memory between the two streams, so each buffer is registered
    against the stream that is not its own: save sources against the save stream,
    load destinations against the compute stream. Without that, the caching
    allocator would be free to reissue memory a copy or a queued read still
    needs, since it only tracks the stream a buffer was allocated on.
    """

    def __init__(self, vllm_config: "VllmConfig") -> None:
        self._region = create_ec_shared_region(vllm_config)
        # Model dtype; used to reinterpret raw int8 blocks on load.
        self._dtype = vllm_config.model_config.dtype

        self._pin_shared_region()

        # All TP/PCP ranks hold identical encoder output. Only one rank
        # per mmap needs to write — saves host memory bandwidth.
        # DCP is a subdivision of TP, so tp_rank==0 covers it.
        self._is_save_rank = (
            get_tensor_model_parallel_rank() == 0 and get_pcp_group().rank_in_group == 0
        )

        # Descriptor buffer pool (recycled across steps, shared by both paths).
        self._buf_pool = DescriptorBufferPool()

        # Active save buffer being filled during save_caches calls this step.
        self._save_bufs: DescriptorBuffers | None = None
        self._save_count: int = 0
        # Bytes accumulated into the active save buffer this step, for logging.
        self._save_bytes: int = 0
        # mm_hashes accumulated into the active save buffer this step.
        self._save_mm_hashes: list[str] = []
        # Stream the active save buffer's copy will run on, held from the moment
        # the buffer opens so `save_caches` can register its sources against it.
        self._save_stream: torch.Stream | None = None

        # Batched copies whose end event has not yet fired. Buffers and stream
        # stay held until the event fires; the completions are reported to the
        # scheduler only then. Separate per direction because saves and loads
        # can be in flight concurrently.
        self._inflight_saves: deque[Transfer] = deque()
        self._inflight_loads: deque[Transfer] = deque()

        # Streams and events recycled across steps to avoid per-step
        # create/destroy churn. Shared by both directions.
        self._stream_pool: list[torch.Stream] = []
        self._event_pool: list[torch.Event] = []
        self._sync_event_pool: list[torch.Event] = []

        self._collect_stats = True
        self._stats = ECCPUConnectorStats()
        self._encoder_events: deque[tuple[torch.Event, torch.Event]] = deque()

    def set_collect_stats(self, collect_stats: bool) -> None:
        if self._collect_stats == collect_stats:
            return
        self._collect_stats = collect_stats
        if not collect_stats:
            self._stats.reset()
            self._encoder_events.clear()

    def _should_record_timing(self) -> bool:
        return self._collect_stats or logger.isEnabledFor(logging.DEBUG)

    def _acquire_stream(self) -> torch.Stream:
        if self._stream_pool:
            return self._stream_pool.pop()
        return current_platform.Stream()

    def _acquire_event(self, *, enable_timing: bool = True) -> torch.Event:
        pool = self._event_pool if enable_timing else self._sync_event_pool
        return pool.pop() if pool else torch.Event(enable_timing=enable_timing)

    def _collect_finished(
        self,
        inflight: deque[Transfer],
        direction: str,
        metrics: tuple[str, str, str],
    ) -> list:
        """Pop transfers whose end event has fired, recycle their stream,
        events, and buffers, and return their completions.

        The front check is conservative: a transfer is reported only once its
        own end event fires, so completions are always genuinely done, and each
        is reported exactly once because the transfer is popped as it is
        reported. A later transfer that happens to finish first simply waits
        behind the front and is reported on a subsequent poll.

        `metrics` is the (bytes, time, size) metric name triple to record the
        transfer's byte count and elapsed time under.
        """
        bytes_metric, time_metric, size_metric = metrics
        done: list = []
        while inflight and inflight[0].end_event.query():
            transfer = inflight.popleft()
            done.extend(transfer.completions)
            if transfer.start_event is not None:
                elapsed_ms = transfer.start_event.elapsed_time(transfer.end_event)
                logger.debug(
                    "EC %s: %d entr%s (%d bytes) took %.3f ms",
                    direction,
                    len(transfer.completions),
                    "y" if len(transfer.completions) == 1 else "ies",
                    transfer.num_bytes,
                    elapsed_ms,
                )
                if self._collect_stats:
                    self._stats.increase_counter(bytes_metric, transfer.num_bytes)
                    self._stats.increase_counter(time_metric, elapsed_ms / 1000)
                    self._stats.observe_histogram(size_metric, transfer.num_bytes)
                self._event_pool.append(transfer.start_event)
                self._event_pool.append(transfer.end_event)
            else:
                self._sync_event_pool.append(transfer.end_event)

            self._buf_pool.release(transfer.bufs)
            self._stream_pool.append(transfer.stream)
        return done

    def _pin_shared_region(self) -> None:
        """Prepare the shared region for device transfers."""
        if is_pin_memory_available():
            self._region.pin_memory()

    def _submit_transfer(
        self,
        bufs: DescriptorBuffers,
        count: int,
        direction: ECCPUTransferDirection,
    ) -> None:
        """Submit a transfer on the current backend stream."""
        src_ptrs = bufs.src_ptrs[:count]
        dst_ptrs = bufs.dst_ptrs[:count]
        sizes = bufs.sizes[:count]
        if direction == ECCPUTransferDirection.HOST_TO_DEVICE:
            swap_blocks_batch(
                src_ptrs,
                dst_ptrs,
                sizes,
                is_src_access_order_any=True,
            )
        else:
            swap_blocks_batch(src_ptrs, dst_ptrs, sizes)

    def _shutdown_transfer_backend(self) -> None:
        """Release backend-specific transfer resources."""

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        connector_metadata: ECCPUConnectorMetadata,
    ) -> None:
        """Fill descriptor buffers directly for batched flush.

        Registers `encoder_cache[mm_hash]` against the stream the copy will run
        on, so the caching allocator will not hand that memory to another
        allocation before the copy has read it. The descriptor buffers hold raw
        addresses, and the caller is free to evict the entry as soon as this
        step's saves are dispatched.
        """
        if not self._is_save_rank:
            return
        block_ids = connector_metadata.saves.get(mm_hash)
        if block_ids is None:
            return

        src = encoder_cache[mm_hash]
        total_bytes = src.numel() * src.element_size()
        block_size = self._region.block_size_bytes
        allocated_bytes = len(block_ids) * block_size
        assert total_bytes <= allocated_bytes, (
            f"EC: encoder output exceeds allocated blocks for mm_hash={mm_hash}: "
            f"{total_bytes} bytes but only {allocated_bytes} allocated "
            f"({len(block_ids)} blocks × {block_size}). "
            f"shape={list(src.shape)}"
        )

        if self._save_bufs is None:
            total = sum(len(v) for v in connector_metadata.saves.values())
            self._save_bufs = self._buf_pool.acquire(total)
            self._save_stream = self._acquire_stream()
            self._save_mm_hashes = []

        assert self._save_count + len(block_ids) <= self._save_bufs.src_ptrs.numel()

        bufs = self._save_bufs
        assert self._save_stream is not None
        src.record_stream(self._save_stream)
        # Device addresses are unsigned and can have the high bit set (XPU USM),
        # so they are added up in uint64; signed arithmetic rejects them.
        src_base = np.uint64(src.view(-1).view(torch.uint8).data_ptr())
        dst_base = self._region.blocks.data_ptr()
        # Copy only the tensor bytes, excluding any block padding.
        n_used = -(-total_bytes // block_size)
        if n_used:
            slots, first_blocks, num_blocks = _coalesce_runs(block_ids[:n_used])
            run_bytes = num_blocks * block_size
            # The output can stop partway into the final run.
            run_bytes[-1] = total_bytes - slots[-1] * block_size
            bufs.add_copies(
                self._save_count,
                src_base + slots.astype(np.uint64) * np.uint64(block_size),
                dst_base + first_blocks * block_size,
                run_bytes,
            )
            self._save_count += slots.size

        self._save_bytes += total_bytes
        self._save_mm_hashes.append(mm_hash)

    def flush_saves(self) -> None:
        """Flush all accumulated saves in a single swap_blocks_batch call.

        Runs the copy on the stream the batch acquired when it opened, gated
        behind the compute stream that produced the encoder outputs, brackets it
        with start/end events, and enqueues the batch as in-flight. The stream,
        events, and descriptor buffers are recycled once the end event fires (see
        `_collect_finished`), which is also when the saved mm_hashes become
        safe to mark ready.
        """
        if self._save_count == 0:
            return

        bufs = self._save_bufs
        stream = self._save_stream
        assert bufs is not None and stream is not None
        n = self._save_count
        num_bytes = self._save_bytes

        # Gate the GPU→CPU copy behind the compute stream: it reads the encoder
        # outputs the model just produced there.
        stream.wait_stream(current_platform.current_stream())
        record_timing = self._should_record_timing()
        start_event = self._acquire_event(enable_timing=True) if record_timing else None
        end_event = self._acquire_event(enable_timing=record_timing)
        with current_platform.stream(stream):
            if start_event is not None:
                start_event.record(stream)
            self._submit_transfer(
                bufs,
                n,
                ECCPUTransferDirection.DEVICE_TO_HOST,
            )
            end_event.record(stream)

        self._inflight_saves.append(
            Transfer(
                start_event=start_event,
                end_event=end_event,
                completions=self._save_mm_hashes,
                bufs=bufs,
                stream=stream,
                num_bytes=num_bytes,
            )
        )

        self._save_bufs = None
        self._save_stream = None
        self._save_count = 0
        self._save_bytes = 0
        self._save_mm_hashes = []

    def start_load_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        connector_metadata: ECCPUConnectorMetadata,
    ) -> None:
        """Consumer path: single batched copy of all loads from mmap→GPU.

        The destination is registered against the compute stream that consumes
        it, so the caching allocator will not hand that memory to a later load
        while reads of it are still queued there.
        """
        if not connector_metadata.loads:
            return

        block_size = self._region.block_size_bytes
        blocks = self._region.blocks
        dtype = self._dtype
        device_type = current_platform.device_type
        src_base = blocks.data_ptr()

        # Copy every dispatched load. The scheduler routes an input here only
        # after missing the GPU encoder cache, so a resident hit is not expected;
        # copying unconditionally means every participating rank reports each
        # transfer exactly once, which is what the scheduler counts to release
        # the pin.
        load_items = connector_metadata.loads.items()
        total_blocks = sum(len(block_ids) for _, (_, block_ids, _) in load_items)

        stream = self._acquire_stream()
        compute_stream = current_platform.current_stream()
        record_timing = self._should_record_timing()
        start_event = self._acquire_event(enable_timing=True) if record_timing else None
        end_event = self._acquire_event(enable_timing=record_timing)
        with current_platform.stream(stream):
            # Cache entries are evicted independently. A view into a batch-wide
            # allocation would keep every other entry alive until the last eviction.
            bufs = self._buf_pool.acquire(total_blocks)
            loaded: dict[str, torch.Tensor] = {}
            op_idx = 0
            num_bytes = 0
            for mm_hash, (_, block_ids, shape) in load_items:
                dst = torch.empty(shape, dtype=dtype, device=device_type)
                assert len(block_ids) == -(-dst.nbytes // block_size)
                dst.record_stream(compute_stream)
                loaded[mm_hash] = dst
                num_bytes += dst.nbytes

                # A contiguous embedding needs only one descriptor.
                first = block_ids[0]
                if connector_metadata.load_blocks_sorted and block_ids[
                    -1
                ] - first + 1 == len(block_ids):
                    bufs.src_np[op_idx] = src_base + first * block_size
                    bufs.dst_np[op_idx] = dst.data_ptr()
                    bufs.sizes_np[op_idx] = dst.nbytes
                    op_idx += 1
                    continue

                slots, first_blocks, num_blocks = _coalesce_runs(block_ids)
                run_bytes = num_blocks * block_size
                # Exclude padding in the final block, as in save_caches.
                run_bytes[-1] = dst.nbytes - slots[-1] * block_size
                bufs.add_copies(
                    op_idx,
                    src_base + first_blocks * block_size,
                    np.uint64(dst.data_ptr())
                    + slots.astype(np.uint64) * np.uint64(block_size),
                    run_bytes,
                )
                op_idx += slots.size

            if start_event is not None:
                start_event.record(stream)
            self._submit_transfer(
                bufs,
                op_idx,
                ECCPUTransferDirection.HOST_TO_DEVICE,
            )
            end_event.record(stream)
            self._inflight_loads.append(
                Transfer(
                    start_event=start_event,
                    end_event=end_event,
                    completions=[tid for _, (tid, _, _) in load_items],
                    bufs=bufs,
                    stream=stream,
                    num_bytes=num_bytes,
                )
            )

            encoder_cache.update(loaded)

        current_platform.current_stream().wait_stream(stream)

    def build_connector_worker_meta(self) -> ECCPUWorkerMetadata | None:
        """Report the GPU copies that completed on this rank this step: saved
        mm_hashes and loaded transfer ids.

        Returns None when nothing finished, so the scheduler sees no payload.
        """
        completed_saves = self._collect_finished(
            self._inflight_saves,
            "save",
            (
                ECCPUMetricName.SAVE_BYTES,
                ECCPUMetricName.SAVE_TIME,
                ECCPUMetricName.SAVE_SIZE,
            ),
        )
        completed_loads = self._collect_finished(
            self._inflight_loads,
            "load",
            (
                ECCPUMetricName.LOAD_BYTES,
                ECCPUMetricName.LOAD_TIME,
                ECCPUMetricName.LOAD_SIZE,
            ),
        )
        if not completed_saves and not completed_loads:
            return None
        return ECCPUWorkerMetadata(
            completed_saves=completed_saves,
            completed_loads=completed_loads,
        )

    @contextmanager
    def time_encoder_forward(self) -> Generator[None, None, None]:
        if not self._is_save_rank or not self._collect_stats:
            yield
            return
        start = self._acquire_event()
        end = self._acquire_event()
        start.record()
        yield
        end.record()
        self._encoder_events.append((start, end))

    def get_ec_connector_stats(self) -> ECCPUConnectorStats | None:
        """Return and clear the stats accumulated since the last call."""
        if not self._collect_stats:
            return None
        # Drain only completed batches; never synchronize the forward stream.
        while self._encoder_events and self._encoder_events[0][1].query():
            start, end = self._encoder_events.popleft()
            self._stats.observe_histogram(
                ECCPUMetricName.ENCODER_TIME, start.elapsed_time(end) / 1000
            )
            self._event_pool.extend((start, end))
        if self._stats.is_empty():
            return None
        stats, self._stats = self._stats, ECCPUConnectorStats()
        return stats

    def shutdown(self) -> None:
        for transfer in (*self._inflight_saves, *self._inflight_loads):
            transfer.end_event.synchronize()
        self._shutdown_transfer_backend()
        self._save_bufs = None
        self._save_stream = None
        self._save_count = 0
        self._save_bytes = 0
        self._save_mm_hashes = []
        self._inflight_saves.clear()
        self._inflight_loads.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        if hasattr(self, "_sync_event_pool"):
            self._sync_event_pool.clear()
        if hasattr(self, "_encoder_events"):
            self._encoder_events.clear()
        try:
            self._region.cleanup()
        except Exception:
            logger.debug("EC: worker region cleanup failed", exc_info=True)
